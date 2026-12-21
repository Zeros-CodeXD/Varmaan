"""Tests for SSRF-hardened web_search, web_fetch, redirect guards, HTML parsing, and Studio/Agent web wiring."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import unittest
import urllib.request
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from varmaan_agent.agent import VarmaanAgent  # noqa: E402
from varmaan_agent.studio_server import DailyQuotaTracker, create_studio_handler  # noqa: E402
from varmaan_agent.tools import ALL_TOOL_DEFINITIONS, TOOL_DEFINITIONS, WorkspaceTools  # noqa: E402
from varmaan_agent.web_tools import (  # noqa: E402
    _NoPrivateRedirectHandler,
    fetch_web_document,
    format_search_results,
    html_to_readable_text,
    search_web_live,
    validate_public_http_url,
)


class TestWebToolsSecurityAndIntegration(unittest.TestCase):
    def test_ssrf_and_redirect_blocking(self) -> None:
        for bad in (
            "file:///etc/passwd",
            "ftp://example.com/a",
            "http://169.254.169.254/latest/meta-data",
            "http://metadata.google.internal/computeMetadata/v1/",
            "http://user:pass@example.com/",
            "https://example.com/#frag",
            "http://127.0.0.1:7860/api/status",
            "http://localhost:11434/v1",
            "http://10.0.0.5/secret",
            "http://192.168.1.1/",
            "http://0177.0.0.1/",
            "http://2130706433/",
            "http://0x7f000001/",
            "http://0x7f.0.0.1/",
            "http://127.1/",
        ):
            with self.assertRaises(ValueError, msg=bad):
                validate_public_http_url(bad, allow_private_targets=False)

        self.assertEqual(validate_public_http_url("https://docs.python.org/3/", allow_private_targets=False), "https://docs.python.org/3")

        handler = _NoPrivateRedirectHandler()
        dummy_req = urllib.request.Request("https://example.com/docs")
        with self.assertRaises(ValueError):
            handler.redirect_request(dummy_req, None, 302, "Found", {}, "http://169.254.169.254/latest/meta-data/")
        with self.assertRaises(ValueError):
            handler.redirect_request(dummy_req, None, 301, "Moved", {}, "http://127.0.0.1:7860/api/status")

    def test_html_extractor_and_offline_sandbox_guard(self) -> None:
        sample = (
            "<html><head><title>FastAPI Lifespan</title><style>.x{color:red}</style>"
            "<script>alert(1)</script></head><body><nav>Menu</nav>"
            "<main><h1>Lifespan Events</h1><p>Use <code>@asynccontextmanager</code>.</p>"
            "<pre>async def lifespan(app):\n    yield</pre><ul><li>Startup</li><li>Shutdown</li></ul>"
            "</main><footer>Copyright</footer></body></html>"
        )
        text = html_to_readable_text(sample)
        self.assertIn("# FastAPI Lifespan", text)
        self.assertIn("`@asynccontextmanager`", text)
        self.assertIn("async def lifespan(app):", text)
        self.assertNotIn("alert(1)", text)
        self.assertNotIn("Menu", text)
        self.assertNotIn("Copyright", text)

        with tempfile.TemporaryDirectory() as tmp:
            off = WorkspaceTools(tmp, allow_web=False)
            self.assertIn("disabled", off.web_search("fastapi").lower())
            self.assertIn("disabled", off.web_fetch("https://example.com").lower())
            with self.assertRaises(ValueError):
                fetch_web_document("http://127.0.0.1:11434/api/tags")

    def test_agent_and_studio_web_search_integration(self) -> None:
        self.assertEqual(len(TOOL_DEFINITIONS), 6)
        self.assertEqual(len(ALL_TOOL_DEFINITIONS), 9)
        self.assertEqual([t["function"]["name"] for t in ALL_TOOL_DEFINITIONS[-3:]], ["web_search", "web_fetch", "inspect_ui"])

        fake_search = {
            "query": "python lru ordereddict",
            "provider": "stackoverflow+github",
            "results": [
                {
                    "source": "stackoverflow",
                    "title": "OrderedDict move_to_end in Python",
                    "url": "https://stackoverflow.com/questions/21062781",
                    "snippet": "score=42, answered, tags=[python]",
                }
            ],
        }
        fake_doc = {
            "url": "https://docs.python.org/3/library/collections.html",
            "content_type": "text/html",
            "text": "# collections — OrderedDict\nCall move_to_end(key) on hit.",
        }

        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            (ws / "note.txt").write_text("init\n", encoding="utf-8")
            seen_tools: list[str] = []
            turn = {"n": 0}

            def mock_chat(msgs, tools):
                seen_tools[:] = [t["function"]["name"] for t in (tools or [])]
                turn["n"] += 1
                if turn["n"] == 1:
                    return {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {"id": "w1", "type": "function", "function": {"name": "web_search", "arguments": {"query": "python lru ordereddict"}}}
                        ],
                    }
                if turn["n"] == 2:
                    return {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {"id": "w2", "type": "function", "function": {"name": "web_fetch", "arguments": {"url": "https://docs.python.org/3/library/collections.html"}}}
                        ],
                    }
                return {"role": "assistant", "content": "Verified OrderedDict.move_to_end docs cleanly."}

            with (
                patch("varmaan_agent.tools.search_web_live", return_value=fake_search),
                patch("varmaan_agent.tools.fetch_web_document", return_value=fake_doc),
            ):
                ag = VarmaanAgent(ws, mock_chat, max_steps=6, allow_web=True)
                res = ag.run("Check OrderedDict move_to_end docs")

            self.assertTrue(res.success)
            self.assertIn("web_search", seen_tools)
            self.assertIn("web_fetch", seen_tools)
            tool_obs = [m["content"] for m in res.messages if m.get("role") == "tool"]
            self.assertTrue(any("stackoverflow.com/questions/21062781" in o for o in tool_obs))
            self.assertTrue(any("move_to_end(key)" in o for o in tool_obs))

        # Test Studio SSE stream emits {"type": "web", "sources": ...} when web_search=True
        captured_msgs: list[dict] = []

        class _MockLLM(BaseHTTPRequestHandler):
            def log_message(self, *args):
                return

            def do_GET(self):
                raw = json.dumps({"models": [{"name": "test-coder:latest"}]}).encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                captured_msgs[:] = body.get("messages") or []
                if body.get("stream"):
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    for chunk in ({"choices": [{"delta": {"content": "Cited response."}}]},):
                        self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()

        llm_srv = ThreadingHTTPServer(("127.0.0.1", 0), _MockLLM)
        llm_th = threading.Thread(target=llm_srv.serve_forever, daemon=True)
        llm_th.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                tracker = DailyQuotaTracker(limit=5, storage_path=Path(tmp) / "q.json")
                handler = create_studio_handler(
                    tracker,
                    default_ollama_url=f"http://127.0.0.1:{llm_srv.server_address[1]}/v1",
                    allow_private_targets=True,
                    allow_geo_lookup=False,
                )
                srv = ThreadingHTTPServer(("127.0.0.1", 0), handler)
                th = threading.Thread(target=srv.serve_forever, daemon=True)
                th.start()
                port = srv.server_address[1]
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/status", timeout=5) as r_stat:
                        st = json.loads(r_stat.read().decode("utf-8"))
                        self.assertTrue(st["web_tools_enabled"])
                        csrf = st["csrf_token"]
                        cookie = (r_stat.headers.get("Set-Cookie") or "").split(";", 1)[0]

                    with patch("varmaan_agent.studio_server.search_web_live", return_value=fake_search):
                        req = urllib.request.Request(
                            f"http://127.0.0.1:{port}/api/chat/stream",
                            data=json.dumps(
                                {
                                    "mode": "local",
                                    "web_search": True,
                                    "messages": [{"role": "user", "content": "OrderedDict move_to_end"}],
                                }
                            ).encode("utf-8"),
                            headers={"Content-Type": "application/json", "Cookie": cookie, "X-Varmaan-CSRF": csrf},
                            method="POST",
                        )
                        with urllib.request.urlopen(req, timeout=8) as r_sse:
                            sse_out = r_sse.read().decode("utf-8")
                    self.assertIn('"type": "web"', sse_out)
                    self.assertIn("stackoverflow.com/questions/21062781", sse_out)
                    self.assertIn("<LIVE_WEB_RESULTS>", captured_msgs[0]["content"])
                finally:
                    srv.shutdown()
                    srv.server_close()
                    th.join(timeout=2)
        finally:
            llm_srv.shutdown()
            llm_srv.server_close()
            llm_th.join(timeout=2)

        self.assertIn("stackoverflow", format_search_results(fake_search))
        self.assertEqual(search_web_live("", max_results=3)["results"], [])

    def test_null_optional_tool_args_and_secure_cookies_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            (ws / "note.txt").write_text("line1\nline2\n", encoding="utf-8")
            wt = WorkspaceTools(ws, allow_web=True)
            out = wt.dispatch("read_file", {"path": "note.txt", "start_line": None, "end_line": None})
            self.assertIn("1: line1", out)
            with patch("varmaan_agent.tools.search_web_live", return_value={"query": "q", "provider": "p", "results": []}):
                w_out = wt.dispatch("web_search", {"query": "q", "scope": None, "max_results": None})
            self.assertIn("No live search results", w_out)

        from varmaan_agent.studio_server import main as studio_main
        import io
        from contextlib import redirect_stdout

        buf = io.StringIO()
        with self.assertRaises(SystemExit) as e, redirect_stdout(buf):
            studio_main(["--help"])
        self.assertEqual(e.exception.code, 0)
        self.assertIn("--secure-cookies", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
