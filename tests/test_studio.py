"""Real-execution, anti-exploit quota, CSRF, SSRF, XML fallback & sandbox verify tests for Varmaan Studio."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from varmaan_agent.studio_server import (  # noqa: E402
    MAX_FILES_PER_RUN,
    STARTER_WORKSPACES,
    DailyQuotaTracker,
    create_studio_handler,
    execute_studio_chat,
    execute_studio_run,
    execute_workspace_verify,
    resolve_welcome_greeting,
    validate_remote_endpoint_url,
)


def _start_test_llm_server(reject_native_tools: bool = False):
    """Test-only local OpenAI-compatible HTTP server verifying real network calls & tool fallback."""
    state = {"calls": 0}

    class _LLMHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def do_GET(self):
            if self.path == "/api/tags":
                raw = json.dumps({"models": [{"name": "test-coder:latest"}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self):
            ln = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(ln).decode("utf-8"))
            if reject_native_tools and body.get("tools"):
                err = json.dumps({"error": {"message": "registry model does not support tools"}}).encode("utf-8")
                self.send_response(400)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(err)))
                self.end_headers()
                self.wfile.write(err)
                return

            state["calls"] += 1
            msgs = body.get("messages") or []
            if not body.get("tools") and state["calls"] == 1 and any("patch_file" in str(m.get("content")) for m in msgs):
                msg = {
                    "role": "assistant",
                    "content": '<tool_call>{"name":"patch_file","arguments":{"path":"cache.py","target":"return self.data[key]","replacement":"self.data.move_to_end(key)\\n        return self.data[key]"}}</tool_call>',
                }
            elif any(m.get("role") == "tool" or "<tool_result" in str(m.get("content")) for m in msgs):
                msg = {"role": "assistant", "content": "Fixed LRUCache.get and verified tests pass."}
            else:
                msg = {"role": "assistant", "content": "Real HTTP LLM reply OK."}
            out = json.dumps({"choices": [{"message": msg}]}).encode("utf-8")
            if body.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for piece in ("## Summary\n\n", "**LRUCache** ", "uses `move_to_end()`."):
                    chunk = json.dumps({"choices": [{"delta": {"content": piece}}]}).encode("utf-8")
                    self.wfile.write(b"data: " + chunk + b"\n\n")
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _LLMHandler)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    return srv, th


class TestVarmaanStudioReal(unittest.TestCase):
    def test_ssrf_and_rolling_24h_quota(self) -> None:
        self.assertEqual(validate_remote_endpoint_url("http://127.0.0.1:11434/v1/", allow_private_targets=True), "http://127.0.0.1:11434/v1")
        for bad_local in ("http://169.254.169.254/latest/meta-data", "http://admin:pass@127.0.0.1:11434/v1", "file:///etc/passwd"):
            with self.assertRaises(ValueError):
                validate_remote_endpoint_url(bad_local, allow_private_targets=True)
        for bad_public in ("http://127.0.0.1:11434/v1", "http://10.0.0.5:8000/v1", "http://[::1]:11434/v1"):
            with self.assertRaises(ValueError):
                validate_remote_endpoint_url(bad_public, allow_private_targets=False)

        with tempfile.TemporaryDirectory() as tmp:
            q_file = Path(tmp) / "quota.json"
            tracker = DailyQuotaTracker(limit=2, ip_limit=3, window_seconds=86_400, storage_path=q_file)
            t0 = 1_700_000_000.0
            self.assertTrue(tracker.consume("sid_1", client_ip="203.0.113.5", now=t0)[0])
            self.assertTrue(tracker.consume("sid_1", client_ip="203.0.113.5", now=t0 + 10)[0])
            self.assertFalse(tracker.consume("sid_1", client_ip="203.0.113.5", now=t0 + 20)[0])
            reloaded = DailyQuotaTracker(limit=2, ip_limit=3, window_seconds=86_400, storage_path=q_file)
            self.assertTrue(reloaded.consume("sid_1", client_ip="203.0.113.5", now=t0 + 86_401.0)[0])

    def test_real_verify_endpoint_and_no_fake_fallback(self) -> None:
        preset = STARTER_WORKSPACES[0]
        # Before fix: test_cache.py genuinely fails with AssertionError!
        code_fail, body_fail = execute_workspace_verify({"files": preset["files"], "verify_command": preset["verify_command"]})
        self.assertEqual(code_fail, HTTPStatus.OK)
        self.assertFalse(body_fail["passed"])
        self.assertIn("Expected b to be evicted", body_fail["output"])

        # After real fix: passes EXIT=0!
        fixed_files = dict(preset["files"])
        fixed_files["cache.py"] = fixed_files["cache.py"].replace(
            "return self.data[key]",
            "self.data.move_to_end(key)\n        return self.data[key]",
        )
        code_ok, body_ok = execute_workspace_verify({"files": fixed_files, "verify_command": preset["verify_command"]})
        self.assertEqual(code_ok, HTTPStatus.OK)
        self.assertTrue(body_ok["passed"])
        self.assertIn("LRU_TESTS_PASSED", body_ok["output"])

        # Beta mode without VARMAAN_BETA_BASE_URL returns 503 honestly instead of faking an AI response!
        with tempfile.TemporaryDirectory() as tmp:
            tracker = DailyQuotaTracker(limit=5, storage_path=Path(tmp) / "q.json")
            old_beta = os.environ.pop("VARMAAN_BETA_BASE_URL", None)
            try:
                c_err, b_err = execute_studio_chat({"mode": "beta", "messages": [{"role": "user", "content": "hi"}]}, tracker, "s1")
                self.assertEqual(c_err, HTTPStatus.SERVICE_UNAVAILABLE)
                self.assertIn("VARMAAN_BETA_BASE_URL", b_err["error"])
                # Quota NOT deducted when beta endpoint is unconfigured!
                self.assertEqual(tracker.status("s1")["remaining"], 5)
            finally:
                if old_beta is not None:
                    os.environ["VARMAAN_BETA_BASE_URL"] = old_beta

        with tempfile.TemporaryDirectory() as tmp:
            tr = DailyQuotaTracker(limit=5, storage_path=Path(tmp) / "q.json")
            too_many = {f"f{i}.py": "x=1" for i in range(MAX_FILES_PER_RUN + 1)}
            self.assertEqual(execute_studio_run({"mode": "local", "prompt": "Fix", "files": too_many}, tr, "t")[0], HTTPStatus.BAD_REQUEST)
            self.assertEqual(execute_studio_run({"mode": "local", "prompt": "Fix", "files": {"/etc/passwd": "x"}}, tr, "t")[0], HTTPStatus.BAD_REQUEST)
            self.assertEqual(execute_studio_run({"mode": "local", "prompt": "Fix", "files": {"a.py": "x"}, "max_steps": "abc"}, tr, "t")[0], HTTPStatus.BAD_REQUEST)

    def test_live_http_ollama_xml_fallback_and_beta_quota(self) -> None:
        llm_srv, llm_th = _start_test_llm_server(reject_native_tools=True)
        llm_port = llm_srv.server_address[1]
        old_beta = os.environ.get("VARMAAN_BETA_BASE_URL")
        old_bmodel = os.environ.get("VARMAAN_BETA_MODEL")
        try:
            os.environ["VARMAAN_BETA_BASE_URL"] = f"http://127.0.0.1:{llm_port}/v1"
            os.environ["VARMAAN_BETA_MODEL"] = "test-coder:latest"
            with tempfile.TemporaryDirectory() as tmp:
                tracker = DailyQuotaTracker(limit=2, ip_limit=2, storage_path=Path(tmp) / "q.json")
                handler = create_studio_handler(
                    tracker,
                    default_ollama_url=f"http://127.0.0.1:{llm_port}/v1",
                    allow_private_targets=True,
                    allow_geo_lookup=False,
                )
                srv = ThreadingHTTPServer(("127.0.0.1", 0), handler)
                port = srv.server_address[1]
                th = threading.Thread(target=srv.serve_forever, daemon=True)
                th.start()
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/favicon.svg", timeout=5) as r_fav:
                        self.assertIn("image/svg+xml", r_fav.headers.get("Content-Type") or "")
                        self.assertIn("#ea8c3c", r_fav.read().decode("utf-8"))

                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/status", timeout=5) as r_stat:
                        st = json.loads(r_stat.read().decode("utf-8"))
                        csrf = st["csrf_token"]
                        cookie = (r_stat.headers.get("Set-Cookie") or "").split(";", 1)[0]
                        self.assertTrue(st["ollama"]["reachable"])
                        self.assertIn("test-coder:latest", [m["id"] for m in st["models"]])
                        self.assertEqual(st["welcome"]["greeting"], "Namaste")

                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/status?country=JP", timeout=5) as r_jp:
                        st_jp = json.loads(r_jp.read().decode("utf-8"))
                        self.assertEqual(st_jp["welcome"]["greeting"], "こんにちは")
                        self.assertEqual(st_jp["welcome"]["country_code"], "JP")

                    req_fr = urllib.request.Request(f"http://127.0.0.1:{port}/api/status", headers={"CF-IPCountry": "FR"})
                    with urllib.request.urlopen(req_fr, timeout=5) as r_fr:
                        st_fr = json.loads(r_fr.read().decode("utf-8"))
                        self.assertEqual(st_fr["welcome"]["greeting"], "Bonjour")
                        self.assertEqual(st_fr["welcome"]["country_code"], "FR")

                    # Missing CSRF blocked with 403.
                    with self.assertRaises(urllib.error.HTTPError) as e_csrf:
                        urllib.request.urlopen(
                            urllib.request.Request(
                                f"http://127.0.0.1:{port}/api/chat",
                                data=json.dumps({"mode": "beta", "messages": [{"role": "user", "content": "hi"}]}).encode("utf-8"),
                                headers={"Content-Type": "application/json", "Cookie": cookie},
                                method="POST",
                            ),
                            timeout=5,
                        )
                    self.assertEqual(e_csrf.exception.code, HTTPStatus.FORBIDDEN)

                    # Run real Repo Agent with XML fallback (model rejects native tools -> retries with XML -> fixes cache.py -> passes!).
                    preset = STARTER_WORKSPACES[0]
                    run_req = urllib.request.Request(
                        f"http://127.0.0.1:{port}/api/run",
                        data=json.dumps(
                            {
                                "mode": "beta",
                                "prompt": preset["prompt"],
                                "verify_command": preset["verify_command"],
                                "files": preset["files"],
                            }
                        ).encode("utf-8"),
                        headers={"Content-Type": "application/json", "Cookie": cookie, "X-Varmaan-CSRF": csrf},
                        method="POST",
                    )
                    with urllib.request.urlopen(run_req, timeout=15) as r_run:
                        res = json.loads(r_run.read().decode("utf-8"))
                        self.assertTrue(res["success"])
                        self.assertGreaterEqual(len(res["diffs"]), 1)
                        self.assertEqual(res["quota"]["remaining"], 1)

                    # 2nd Beta chat call leaves 0 -> 3rd attempt even without cookie hits IP 429!
                    chat_req = urllib.request.Request(
                        f"http://127.0.0.1:{port}/api/chat",
                        data=json.dumps({"mode": "beta", "messages": [{"role": "user", "content": "hello"}]}).encode("utf-8"),
                        headers={"Content-Type": "application/json", "Cookie": cookie, "X-Varmaan-CSRF": csrf},
                        method="POST",
                    )
                    with urllib.request.urlopen(chat_req, timeout=10) as r_c:
                        self.assertEqual(json.loads(r_c.read().decode("utf-8"))["quota"]["remaining"], 0)

                    # Also verify real SSE /api/chat/stream + memory_graph in local Unlimited mode.
                    stream_req = urllib.request.Request(
                        f"http://127.0.0.1:{port}/api/chat/stream",
                        data=json.dumps(
                            {
                                "mode": "local",
                                "messages": [{"role": "user", "content": "Explain cache.py"}],
                                "memory_graph": {"pinned": "Always keep O(1)", "nodes": [{"kind": "file", "label": "cache.py"}]},
                            }
                        ).encode("utf-8"),
                        headers={"Content-Type": "application/json", "Cookie": cookie, "X-Varmaan-CSRF": csrf},
                        method="POST",
                    )
                    with urllib.request.urlopen(stream_req, timeout=10) as r_st:
                        sse_body = r_st.read().decode("utf-8")
                        self.assertIn('"type": "delta"', sse_body)
                        self.assertIn("## Summary", sse_body)
                        self.assertIn('"type": "done"', sse_body)

                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/status", timeout=5) as r_s2:
                        d2 = json.loads(r_s2.read().decode("utf-8"))
                        c2 = (r_s2.headers.get("Set-Cookie") or "").split(";", 1)[0]
                        csrf2 = d2["csrf_token"]
                    with self.assertRaises(urllib.error.HTTPError) as e_429:
                        urllib.request.urlopen(
                            urllib.request.Request(
                                f"http://127.0.0.1:{port}/api/chat",
                                data=json.dumps({"mode": "beta", "messages": [{"role": "user", "content": "bypass"}]}).encode("utf-8"),
                                headers={"Content-Type": "application/json", "Cookie": c2, "X-Varmaan-CSRF": csrf2, "X-Forwarded-For": "1.2.3.4"},
                                method="POST",
                            ),
                            timeout=5,
                        )
                    self.assertEqual(e_429.exception.code, HTTPStatus.TOO_MANY_REQUESTS)
                finally:
                    srv.shutdown()
                    srv.server_close()
                    th.join(timeout=2)
        finally:
            llm_srv.shutdown()
            llm_srv.server_close()
            llm_th.join(timeout=2)
            if old_beta is None:
                os.environ.pop("VARMAAN_BETA_BASE_URL", None)
            else:
                os.environ["VARMAAN_BETA_BASE_URL"] = old_beta
            if old_bmodel is None:
                os.environ.pop("VARMAAN_BETA_MODEL", None)
            else:
                os.environ["VARMAAN_BETA_MODEL"] = old_bmodel

    def test_ip_country_welcome_greeting(self) -> None:
        self.assertEqual(resolve_welcome_greeting({}, "127.0.0.1", allow_external_lookup=False)["greeting"], "Namaste")
        self.assertEqual(resolve_welcome_greeting({"CF-IPCountry": "DE"}, "8.8.8.8", allow_external_lookup=False)["greeting"], "Hallo")
        self.assertEqual(resolve_welcome_greeting({"X-Vercel-IP-Country": "ES"}, "8.8.8.8", allow_external_lookup=False)["greeting"], "Hola")
        self.assertEqual(resolve_welcome_greeting({"Accept-Language": "ja-JP,ja;q=0.9"}, "127.0.0.1", allow_external_lookup=False)["greeting"], "こんにちは")
        self.assertEqual(resolve_welcome_greeting({"CF-IPCountry": "XX"}, "127.0.0.1", query="country=BR", allow_external_lookup=False)["greeting"], "Olá")


if __name__ == "__main__":
    unittest.main()
