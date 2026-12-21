"""Real-execution Varmaan Studio backend: Live Ollama / Cloud Beta, 5/24h anti-exploit quota, CSRF, SSRF & Sandbox Verify."""

from __future__ import annotations

import argparse
import difflib
import hashlib
import hmac
import ipaddress
import json
import os
import re
import secrets
import socket
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from http import HTTPStatus
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from varmaan_agent.agent import OpenAICompatClient, SYSTEM_PROMPT, VarmaanAgent  # noqa: E402
from varmaan_agent.tools import WorkspaceSecurityError, WorkspaceTools  # noqa: E402
from varmaan_agent.web_tools import format_search_results, search_web_live, validate_public_http_url  # noqa: E402

STUDIO_HTML = Path(__file__).resolve().parent / "studio" / "index.html"
DEFAULT_BETA_LIMIT = 5
ROLLING_WINDOW_SECONDS = 86_400
MAX_REQUEST_BYTES = 192_000
MAX_FILES_PER_RUN = 24
MAX_FILE_BYTES = 48_000
MAX_PROMPT_CHARS = 8_000
MAX_HISTORY_CHARS = 24_000
MAX_CONCURRENT_RUNS = 4

COUNTRY_GREETINGS: dict[str, tuple[str, str]] = {
    "IN": ("Namaste", "India"),
    "NP": ("Namaste", "Nepal"),
    "US": ("Hello", "United States"),
    "GB": ("Hello", "United Kingdom"),
    "CA": ("Hello", "Canada"),
    "AU": ("G'day", "Australia"),
    "NZ": ("Kia ora", "New Zealand"),
    "IE": ("Dia duit", "Ireland"),
    "SG": ("Hello", "Singapore"),
    "FR": ("Bonjour", "France"),
    "BE": ("Bonjour", "Belgium"),
    "CH": ("Grüezi", "Switzerland"),
    "DE": ("Hallo", "Germany"),
    "AT": ("Servus", "Austria"),
    "ES": ("Hola", "Spain"),
    "MX": ("Hola", "Mexico"),
    "AR": ("Hola", "Argentina"),
    "CO": ("Hola", "Colombia"),
    "CL": ("Hola", "Chile"),
    "PE": ("Hola", "Peru"),
    "BR": ("Olá", "Brazil"),
    "PT": ("Olá", "Portugal"),
    "IT": ("Ciao", "Italy"),
    "JP": ("こんにちは", "Japan"),
    "KR": ("안녕하세요", "South Korea"),
    "CN": ("你好", "China"),
    "TW": ("你好", "Taiwan"),
    "RU": ("Привет", "Russia"),
    "UA": ("Привіт", "Ukraine"),
    "PL": ("Cześć", "Poland"),
    "NL": ("Hallo", "Netherlands"),
    "SE": ("Hej", "Sweden"),
    "NO": ("Hei", "Norway"),
    "DK": ("Hej", "Denmark"),
    "FI": ("Hei", "Finland"),
    "GR": ("Γεια σας", "Greece"),
    "TR": ("Merhaba", "Turkey"),
    "AE": ("مرحبا", "United Arab Emirates"),
    "SA": ("مرحبا", "Saudi Arabia"),
    "EG": ("مرحبا", "Egypt"),
    "IL": ("שלום", "Israel"),
    "ID": ("Halo", "Indonesia"),
    "MY": ("Selamat datang", "Malaysia"),
    "TH": ("สวัสดี", "Thailand"),
    "VN": ("Xin chào", "Vietnam"),
    "PH": ("Kumusta", "Philippines"),
    "BD": ("নমস্কার", "Bangladesh"),
    "PK": ("Assalam-o-Alaikum", "Pakistan"),
    "LK": ("ආයුබෝවන්", "Sri Lanka"),
}
_LANG_TO_COUNTRY: dict[str, str] = {
    "hi": "IN",
    "bn": "BD",
    "ja": "JP",
    "ko": "KR",
    "fr": "FR",
    "de": "DE",
    "es": "ES",
    "pt": "BR",
    "it": "IT",
    "ru": "RU",
    "zh": "CN",
    "ar": "AE",
    "tr": "TR",
    "nl": "NL",
    "pl": "PL",
    "uk": "UA",
    "vi": "VN",
    "th": "TH",
    "id": "ID",
    "ms": "MY",
    "sv": "SE",
    "no": "NO",
    "da": "DK",
    "fi": "FI",
    "el": "GR",
    "he": "IL",
}
_GEO_CACHE: dict[str, tuple[float, tuple[str, str] | None]] = {}
_GEO_LOCK = threading.Lock()
_GEO_CACHE_TTL_SEC = 3600.0
FAVICON_SVG = (
    b'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">'
    b'<rect width="64" height="64" rx="16" fill="#131314"/>'
    b'<path d="M14 16L32 49L50 16" fill="none" stroke="#ea8c3c" stroke-width="6.5" stroke-linecap="round" stroke-linejoin="round"/>'
    b'<path d="M23.5 16L32 31.5L40.5 16" fill="none" stroke="#e3e3e3" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"/>'
    b"</svg>"
)

# Real buggy repositories + real test suites (no canned AI patches; executed by live model or Run Tests).
STARTER_WORKSPACES: list[dict[str, Any]] = [
    {
        "id": "py_lru_eviction",
        "title": "Fix LRU Cache Eviction",
        "subtitle": "Python OrderedDict recency bug in get()",
        "language": "python",
        "prompt": "Fix LRUCache in cache.py so reading an existing key refreshes recency before capacity eviction.",
        "verify_command": "python test_cache.py",
        "target_file": "cache.py",
        "files": {
            "cache.py": (
                "from collections import OrderedDict\n\n"
                "class LRUCache:\n"
                "    def __init__(self, cap: int) -> None:\n"
                "        self.cap = cap\n"
                "        self.data = OrderedDict()\n\n"
                "    def get(self, key: str):\n"
                "        if key not in self.data:\n"
                "            return -1\n"
                "        return self.data[key]\n\n"
                "    def put(self, key: str, val: int) -> None:\n"
                "        if key in self.data:\n"
                "            self.data.move_to_end(key)\n"
                "        self.data[key] = val\n"
                "        if len(self.data) > self.cap:\n"
                "            self.data.popitem(last=False)\n"
            ),
            "test_cache.py": (
                "from cache import LRUCache\n\n"
                "c = LRUCache(2)\n"
                "c.put('a', 1)\n"
                "c.put('b', 2)\n"
                "assert c.get('a') == 1\n"
                "c.put('c', 3)\n"
                "assert c.get('b') == -1, 'Expected b to be evicted after reading a'\n"
                "assert c.get('a') == 1\n"
                "assert c.get('c') == 3\n"
                "print('LRU_TESTS_PASSED')\n"
            ),
        },
    },
    {
        "id": "js_xss_escape",
        "title": "Patch JS XSS Vulnerability",
        "subtitle": "Escape quotes and ampersands in HTML attributes",
        "language": "javascript",
        "prompt": "Fix escapeHtml in render.js so tags, quotes, and ampersands cannot inject raw HTML attributes.",
        "verify_command": "node test_render.js",
        "target_file": "render.js",
        "files": {
            "render.js": (
                "function escapeHtml(text) {\n"
                "  return String(text)\n"
                "    .replace(/</g, '&lt;')\n"
                "    .replace(/>/g, '&gt;');\n"
                "}\n\n"
                "function renderGreeting(name) {\n"
                "  return `<p data-user=\"${escapeHtml(name)}\">Hello ${escapeHtml(name)}</p>`;\n"
                "}\n\n"
                "module.exports = { escapeHtml, renderGreeting };\n"
            ),
            "test_render.js": (
                "const assert = require('assert');\n"
                "const { escapeHtml, renderGreeting } = require('./render');\n"
                "assert.strictEqual(escapeHtml('<b>\"Tom\" & \\'Jerry\\'</b>'), '&lt;b&gt;&quot;Tom&quot; &amp; &#39;Jerry&#39;&lt;/b&gt;');\n"
                "const html = renderGreeting('\" onclick=\"alert(1)');\n"
                "assert.ok(!html.includes('onclick=\"alert'), 'Attribute injection must be escaped');\n"
                "console.log('XSS_TESTS_PASSED');\n"
            ),
        },
    },
    {
        "id": "py_multifile_merge",
        "title": "Repair Multi-File Config Loader",
        "subtitle": "Recursive dict merge without mutating defaults",
        "language": "python",
        "prompt": "Fix deep_merge in pkg/config_loader.py so nested dicts merge recursively without mutating defaults.",
        "verify_command": "python test_config.py",
        "target_file": "pkg/config_loader.py",
        "files": {
            "pkg/__init__.py": "",
            "pkg/config_loader.py": (
                "def deep_merge(base: dict, override: dict) -> dict:\n"
                "    merged = dict(base)\n"
                "    for k, v in override.items():\n"
                "        merged[k] = v\n"
                "    return merged\n"
            ),
            "test_config.py": (
                "from pkg.config_loader import deep_merge\n\n"
                "defaults = {'db': {'host': 'localhost', 'port': 5432}, 'debug': False}\n"
                "env = {'db': {'port': 6432}}\n"
                "res = deep_merge(defaults, env)\n"
                "assert res == {'db': {'host': 'localhost', 'port': 6432}, 'debug': False}, res\n"
                "assert defaults['db']['port'] == 5432, 'Original defaults mutated'\n"
                "print('CONFIG_TESTS_PASSED')\n"
            ),
        },
    },
]


validate_remote_endpoint_url = validate_public_http_url


class DailyQuotaTracker:
    """Rolling 24-hour multi-key quota tracker (HMAC session + IP) persisted on disk."""

    def __init__(
        self,
        limit: int = DEFAULT_BETA_LIMIT,
        ip_limit: int | None = None,
        window_seconds: int = ROLLING_WINDOW_SECONDS,
        storage_path: str | Path | None = None,
        secret_key: bytes | None = None,
    ) -> None:
        self.limit = max(1, int(limit))
        self.ip_limit = max(self.limit, int(ip_limit)) if ip_limit is not None else self.limit
        self.window_seconds = max(60, int(window_seconds))
        self.storage_path = Path(storage_path) if storage_path else None
        self._lock = threading.Lock()
        self._secret: bytes = secret_key or secrets.token_bytes(32)
        self._events: dict[str, list[float]] = {}
        self._load(preserve_secret=secret_key is not None)
        if self.storage_path and not self.storage_path.exists():
            self._save()

    def _load(self, preserve_secret: bool) -> None:
        if not self.storage_path or not self.storage_path.exists():
            return
        try:
            data = json.loads(self.storage_path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                return
            if not preserve_secret and isinstance(data.get("secret_hex"), str) and len(data["secret_hex"]) == 64:
                self._secret = bytes.fromhex(data["secret_hex"])
            raw_ev = data.get("events")
            if isinstance(raw_ev, dict):
                self._events = {str(k): [float(t) for t in v if isinstance(t, (int, float))] for k, v in raw_ev.items() if isinstance(v, list)}
        except (OSError, json.JSONDecodeError, ValueError):
            self._events = {}

    def _save(self) -> None:
        if not self.storage_path:
            return
        self.storage_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.storage_path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"secret_hex": self._secret.hex(), "events": self._events}, indent=2), encoding="utf-8")
        tmp.replace(self.storage_path)

    def sign_session(self, sid: str) -> str:
        sig = hmac.new(self._secret, sid.encode("utf-8"), hashlib.sha256).hexdigest()[:24]
        return f"{sid}.{sig}"

    def verify_session(self, token: str | None) -> str | None:
        if not token or "." not in token:
            return None
        sid, sig = token.rsplit(".", 1)
        expected = hmac.new(self._secret, sid.encode("utf-8"), hashlib.sha256).hexdigest()[:24]
        return sid if hmac.compare_digest(sig, expected) else None

    def make_csrf_token(self, sid: str) -> str:
        return hmac.new(self._secret, f"csrf:{sid}".encode("utf-8"), hashlib.sha256).hexdigest()[:32]

    def verify_csrf_token(self, sid: str, token: str | None) -> bool:
        if not token:
            return False
        return hmac.compare_digest(str(token).strip(), self.make_csrf_token(sid))

    def _hash_key(self, prefix: str, raw: str) -> str:
        digest = hmac.new(self._secret, f"{prefix}:{raw}".encode("utf-8"), hashlib.sha256).hexdigest()[:20]
        return f"{prefix}_{digest}"

    def _prune(self, key: str, now: float) -> list[float]:
        cutoff = now - self.window_seconds
        kept = [ts for ts in self._events.get(key, []) if ts > cutoff]
        if kept:
            self._events[key] = kept
        else:
            self._events.pop(key, None)
        return kept

    def _build_status(self, sid: str, client_ip: str, now: float) -> dict[str, Any]:
        sid_ts = self._prune(self._hash_key("sid", sid), now)
        checks: list[tuple[int, list[float]]] = [(self.limit, sid_ts)]
        if client_ip:
            checks.append((self.ip_limit, self._prune(self._hash_key("ip", client_ip), now)))

        min_rem = min(max(0, cap - len(ts_list)) for cap, ts_list in checks)
        max_used = min(self.limit, max(len(ts_list) for _, ts_list in checks))
        oldest_active = min((ts_list[0] for _, ts_list in checks if ts_list), default=None)
        resets_in = int(max(0.0, (oldest_active + self.window_seconds) - now)) if oldest_active else 0
        return {
            "window_hours": round(self.window_seconds / 3600.0, 1),
            "used": max_used,
            "limit": self.limit,
            "remaining": min_rem,
            "resets_in_sec": resets_in,
        }

    def status(self, sid: str, client_ip: str = "", now: float | None = None) -> dict[str, Any]:
        ts_now = float(now if now is not None else time.time())
        with self._lock:
            return self._build_status(sid, client_ip, ts_now)

    def consume(self, sid: str, client_ip: str = "", now: float | None = None) -> tuple[bool, dict[str, Any]]:
        ts_now = float(now if now is not None else time.time())
        with self._lock:
            st = self._build_status(sid, client_ip, ts_now)
            if st["remaining"] <= 0:
                return False, st
            keys = [self._hash_key("sid", sid)]
            if client_ip:
                keys.append(self._hash_key("ip", client_ip))
            for k in keys:
                self._events.setdefault(k, []).append(ts_now)
            self._save()
            return True, self._build_status(sid, client_ip, ts_now)


def _materialize_workspace_files(ws: Path, files: dict[str, str]) -> dict[str, str]:
    """Safely write bounded user-provided files inside TemporaryDirectory via WorkspaceTools."""
    if len(files) > MAX_FILES_PER_RUN:
        raise WorkspaceSecurityError(f"Too many workspace files (max {MAX_FILES_PER_RUN}).")
    wt = WorkspaceTools(ws)
    saved: dict[str, str] = {}
    for rel_path, content in files.items():
        if not isinstance(rel_path, str) or not isinstance(content, str):
            raise WorkspaceSecurityError("Workspace file keys and contents must be strings.")
        norm = rel_path.strip().replace("\\", "/")
        if not norm or norm.startswith("/") or (len(norm) >= 2 and norm[1] == ":"):
            raise WorkspaceSecurityError(f"Blocked unsafe non-relative path: {rel_path}")
        if len(content.encode("utf-8", errors="ignore")) > MAX_FILE_BYTES:
            raise WorkspaceSecurityError(f"File exceeds {MAX_FILE_BYTES} bytes limit: {rel_path}")
        wt.write_file(norm, content)
        saved[norm] = content
    return saved


def _collect_diffs(ws: Path, before_files: dict[str, str]) -> list[dict[str, str]]:
    """Compute unified before/after diffs and updated file contents across the workspace."""
    diffs: list[dict[str, str]] = []
    seen_paths: set[str] = set(before_files.keys())
    for p in sorted(ws.rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts:
            seen_paths.add(p.relative_to(ws).as_posix())

    for rel in sorted(seen_paths):
        old_text = before_files.get(rel, "")
        target = (ws / rel).resolve()
        new_text = target.read_text(encoding="utf-8", errors="replace") if (target.is_file() and ws.resolve() in target.parents) else ""
        if old_text == new_text:
            continue
        udiff = "\n".join(
            difflib.unified_diff(
                old_text.splitlines(),
                new_text.splitlines(),
                fromfile=f"a/{rel}",
                tofile=f"b/{rel}",
                lineterm="",
            )
        )
        diffs.append({"path": rel, "diff": udiff, "updated_content": new_text})
    return diffs


def _resolve_real_client(
    mode: str,
    payload: dict[str, Any],
    allow_private_targets: bool,
    default_ollama_url: str,
) -> OpenAICompatClient:
    """Resolve ONLY a real live OpenAI-compatible client (Ollama / Cloud Beta URL); never fake AI."""
    if mode == "local":
        raw_url = str(payload.get("base_url") or default_ollama_url)
        safe_url = validate_remote_endpoint_url(raw_url, allow_private_targets=allow_private_targets)
        model_name = str(payload.get("model") or "").strip()[:120]
        if not model_name:
            probe = _probe_ollama(safe_url, allow_private_targets=allow_private_targets)
            model_name = probe["models"][0] if probe["models"] else "varmaan-devstral-24b"
        api_key = str(payload.get("api_key") or "ollama")[:256]
        return OpenAICompatClient(base_url=safe_url, model=model_name, api_key=api_key, timeout=120)

    if mode == "beta":
        beta_url = os.getenv("VARMAAN_BETA_BASE_URL", "").strip()
        if not beta_url:
            raise LookupError(
                "Cloud Beta GPU endpoint is not configured on this host (VARMAAN_BETA_BASE_URL unset). "
                "Select 'Local Ollama' to run real models installed on your machine."
            )
        safe_url = validate_remote_endpoint_url(beta_url, allow_private_targets=True)
        beta_model = os.getenv("VARMAAN_BETA_MODEL", "varmaan-devstral-24b")
        beta_key = os.getenv("VARMAAN_BETA_API_KEY", "beta")
        return OpenAICompatClient(base_url=safe_url, model=beta_model, api_key=beta_key, timeout=120)

    raise ValueError(f"Unsupported mode: {mode} (use 'local' or 'beta')")


def execute_workspace_verify(
    payload: dict[str, Any],
    semaphore: threading.Semaphore | None = None,
) -> tuple[int, dict[str, Any]]:
    """Run real test/verification commands inside an isolated temp sandbox (zero AI mocking)."""
    t_start = time.time()
    files = payload.get("files")
    cmd = str(payload.get("verify_command") or "").strip()[:240]
    if not isinstance(files, dict) or not files:
        return HTTPStatus.BAD_REQUEST, {"error": "Workspace files must be a non-empty object."}
    if not cmd:
        return HTTPStatus.BAD_REQUEST, {"error": "verify_command must not be empty."}

    acquired = semaphore.acquire(blocking=False) if semaphore else True
    if not acquired:
        return HTTPStatus.SERVICE_UNAVAILABLE, {"error": "Sandbox runner busy. Retry shortly."}
    try:
        with tempfile.TemporaryDirectory(prefix="varmaan_verify_") as tmp:
            ws = Path(tmp)
            _materialize_workspace_files(ws, files)
            wt = WorkspaceTools(ws, command_timeout=20)
            out = wt.run_command(cmd)
    except WorkspaceSecurityError as exc:
        return HTTPStatus.BAD_REQUEST, {"error": str(exc)}
    finally:
        if semaphore and acquired:
            semaphore.release()

    return HTTPStatus.OK, {
        "passed": out.startswith("EXIT=0"),
        "output": out,
        "elapsed_ms": int((time.time() - t_start) * 1000),
    }


def _format_memory_context(memory_graph: Any) -> str:
    """Serialize session memory graph nodes, edges, and pinned goals into compact system context."""
    if not isinstance(memory_graph, dict):
        return ""
    parts: list[str] = []
    pinned = str(memory_graph.get("pinned") or "").strip()
    if pinned:
        parts.append(f"Pinned instructions: {pinned[:800]}")
    nodes = memory_graph.get("nodes") or []
    if isinstance(nodes, list) and nodes:
        summary_nodes = [
            f"- [{n.get('kind', 'topic')}] {str(n.get('label', ''))[:160]}"
            for n in nodes[-18:]
            if isinstance(n, dict) and n.get("label")
        ]
        if summary_nodes:
            parts.append("Tracked topics & goals:\n" + "\n".join(summary_nodes))
    if not parts:
        return ""
    return "\n\n<SESSION_MEMORY_GRAPH>\n" + "\n".join(parts) + "\n</SESSION_MEMORY_GRAPH>"


def _prepare_chat_messages(raw_msgs: Any, memory_graph: Any = None) -> list[dict[str, str]]:
    """Keep up to 40 recent turns within MAX_HISTORY_CHARS plus persistent session memory graph."""
    if not isinstance(raw_msgs, list) or not raw_msgs:
        return []
    mem_suffix = _format_memory_context(memory_graph)
    sys_msg = {"role": "system", "content": SYSTEM_PROMPT + mem_suffix}
    collected: list[dict[str, str]] = []
    total_chars = 0
    for item in reversed(raw_msgs[-40:]):
        if not isinstance(item, dict):
            continue
        role = str(item.get("role") or "user")
        if role not in {"user", "assistant"}:
            continue
        content = str(item.get("content") or "").strip()
        if not content:
            continue
        clipped = content[:MAX_PROMPT_CHARS]
        if total_chars + len(clipped) > MAX_HISTORY_CHARS and collected:
            break
        total_chars += len(clipped)
        collected.append({"role": role, "content": clipped})
    collected.reverse()
    return [sys_msg, *collected]


def _augment_chat_with_web(clean_msgs: list[dict[str, str]], payload: dict[str, Any]) -> list[dict[str, str]]:
    """If web_search is enabled, run live search on the latest user turn and inject cited context."""
    if not bool(payload.get("web_search")) or not clean_msgs or clean_msgs[-1].get("role") != "user":
        return []
    query = str(clean_msgs[-1].get("content") or "").strip()[:300]
    if not query:
        return []
    try:
        web_res = search_web_live(query, max_results=5, scope="auto")
    except Exception:
        return []
    items = web_res.get("results") or []
    if not items:
        return []
    block = format_search_results(web_res)
    clean_msgs[0]["content"] = (
        f"{clean_msgs[0]['content']}\n\n<LIVE_WEB_RESULTS>\n{block}\n"
        "Cite exact URLs from LIVE_WEB_RESULTS when helpful.\n</LIVE_WEB_RESULTS>"
    )
    return items


def _extract_agent_web_sources(messages: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Collect public URLs inspected via web_search or web_fetch during an agent run."""
    sources: list[dict[str, str]] = []
    seen: set[str] = set()
    for m in messages:
        if m.get("role") != "tool" or m.get("name") not in {"web_search", "web_fetch"}:
            continue
        txt = str(m.get("content") or "")
        for match in re.findall(r"https?://[^\s)\]>]+", txt):
            clean = match.rstrip(".,;:")
            if clean not in seen:
                seen.add(clean)
                sources.append({"source": m["name"], "title": clean.split("/", 3)[2] if "/" in clean else clean, "url": clean})
    return sources[:8]


def execute_studio_run(
    payload: dict[str, Any],
    quota: DailyQuotaTracker,
    client_id: str,
    client_ip: str = "",
    allow_private_targets: bool = True,
    semaphore: threading.Semaphore | None = None,
    default_ollama_url: str = "http://127.0.0.1:11434/v1",
) -> tuple[int, dict[str, Any]]:
    """Run VarmaanAgent against a real LLM backend inside an isolated temp sandbox."""
    t_start = time.time()
    mode = str(payload.get("mode") or "local").lower()
    prompt = str(payload.get("prompt") or "").strip()
    if not prompt or len(prompt) > MAX_PROMPT_CHARS:
        return HTTPStatus.BAD_REQUEST, {"error": f"Prompt must be 1..{MAX_PROMPT_CHARS} chars."}

    files = payload.get("files")
    if not isinstance(files, dict) or not files:
        return HTTPStatus.BAD_REQUEST, {"error": "Workspace files must be a non-empty object."}

    verify_command = str(payload.get("verify_command") or "").strip()[:240] or None
    try:
        max_steps = max(2, min(16, int(payload.get("max_steps") or 12)))
    except (TypeError, ValueError):
        return HTTPStatus.BAD_REQUEST, {"error": "max_steps must be an integer between 2 and 16."}
    q_stat = quota.status(client_id, client_ip=client_ip)

    try:
        client = _resolve_real_client(mode, payload, allow_private_targets=allow_private_targets, default_ollama_url=default_ollama_url)
    except LookupError as exc:
        return HTTPStatus.SERVICE_UNAVAILABLE, {"error": str(exc), "quota": q_stat}
    except ValueError as exc:
        return HTTPStatus.BAD_REQUEST, {"error": str(exc), "quota": q_stat}

    if mode == "beta":
        allowed, q_stat = quota.consume(client_id, client_ip=client_ip)
        if not allowed:
            mins = max(1, (q_stat["resets_in_sec"] + 59) // 60)
            return HTTPStatus.TOO_MANY_REQUESTS, {
                "error": f"Rolling 24h limit reached ({q_stat['limit']} uses max). Next slot opens in ~{mins}m, or switch to Local Ollama.",
                "quota": q_stat,
            }

    acquired = semaphore.acquire(blocking=False) if semaphore else True
    if not acquired:
        return HTTPStatus.SERVICE_UNAVAILABLE, {"error": "Server busy with active sandboxes. Retry shortly.", "quota": q_stat}

    try:
        mem_ctx = _format_memory_context(payload.get("memory_graph"))
        full_prompt = f"{prompt}{mem_ctx}" if mem_ctx else prompt
        allow_web = bool(payload.get("web_search"))
        with tempfile.TemporaryDirectory(prefix="varmaan_studio_") as tmp:
            ws = Path(tmp)
            before_files = _materialize_workspace_files(ws, files)
            agent = VarmaanAgent(
                ws,
                lambda msgs, tools: client.chat(msgs, tools=tools),
                max_steps=max_steps,
                review_passes=0,
                allow_web=allow_web,
            )
            res = agent.run(full_prompt, verify_command=verify_command)
            diffs = _collect_diffs(ws, before_files)
            web_sources = _extract_agent_web_sources(res.messages) if allow_web else []
    except WorkspaceSecurityError as exc:
        return HTTPStatus.BAD_REQUEST, {"error": str(exc), "quota": q_stat}
    except Exception as exc:
        return HTTPStatus.BAD_GATEWAY, {"error": f"Live model error: {exc}", "quota": q_stat}
    finally:
        if semaphore and acquired:
            semaphore.release()

    return HTTPStatus.OK, {
        "mode": mode,
        "model": client.model,
        "success": res.success,
        "steps_used": res.steps_used,
        "tool_calls_made": res.tool_calls_made,
        "elapsed_ms": int((time.time() - t_start) * 1000),
        "final_message": res.final_message,
        "messages": res.messages,
        "diffs": diffs,
        "web_sources": web_sources,
        "quota": q_stat,
    }


def execute_studio_chat(
    payload: dict[str, Any],
    quota: DailyQuotaTracker,
    client_id: str,
    client_ip: str = "",
    allow_private_targets: bool = True,
    default_ollama_url: str = "http://127.0.0.1:11434/v1",
) -> tuple[int, dict[str, Any]]:
    """Run direct multi-turn chat against a real LLM backend (Ollama or Cloud Beta)."""
    t_start = time.time()
    mode = str(payload.get("mode") or "local").lower()
    raw_msgs = payload.get("messages")
    clean_msgs = _prepare_chat_messages(raw_msgs, payload.get("memory_graph"))
    if len(clean_msgs) < 2 or clean_msgs[-1]["role"] != "user":
        return HTTPStatus.BAD_REQUEST, {"error": "Latest chat turn must be a non-empty user message."}

    q_stat = quota.status(client_id, client_ip=client_ip)
    try:
        client = _resolve_real_client(mode, payload, allow_private_targets=allow_private_targets, default_ollama_url=default_ollama_url)
    except LookupError as exc:
        return HTTPStatus.SERVICE_UNAVAILABLE, {"error": str(exc), "quota": q_stat}
    except ValueError as exc:
        return HTTPStatus.BAD_REQUEST, {"error": str(exc), "quota": q_stat}

    if mode == "beta":
        allowed, q_stat = quota.consume(client_id, client_ip=client_ip)
        if not allowed:
            mins = max(1, (q_stat["resets_in_sec"] + 59) // 60)
            return HTTPStatus.TOO_MANY_REQUESTS, {
                "error": f"Rolling 24h limit reached ({q_stat['limit']} uses max). Next slot opens in ~{mins}m.",
                "quota": q_stat,
            }

    try:
        web_sources = _augment_chat_with_web(clean_msgs, payload)
        reply_msg = client.chat(clean_msgs, tools=None)
        reply_text = str(reply_msg.get("content") or "").strip()
    except Exception as exc:
        return HTTPStatus.BAD_GATEWAY, {"error": f"Live model error: {exc}", "quota": q_stat}

    return HTTPStatus.OK, {
        "mode": mode,
        "model": client.model,
        "reply": reply_text,
        "web_sources": web_sources,
        "elapsed_ms": int((time.time() - t_start) * 1000),
        "quota": q_stat,
    }


def _greeting_payload(code: str, source: str, country_name: str = "") -> dict[str, str]:
    cc = code.strip().upper()
    if cc in COUNTRY_GREETINGS:
        greeting, known_name = COUNTRY_GREETINGS[cc]
        return {"greeting": greeting, "country_code": cc, "country_name": country_name or known_name, "source": source}
    return {"greeting": "Hello", "country_code": cc or "UN", "country_name": country_name or cc or "Global", "source": source}


def _lookup_country_from_ip(client_ip: str, timeout: float = 1.2) -> tuple[str, str] | None:
    """Resolve country code/name from client IP (or WAN IP when accessed over localhost)."""
    use_self = True
    clean_ip = (client_ip or "").strip()
    if clean_ip:
        try:
            addr = ipaddress.ip_address(clean_ip)
            use_self = addr.is_loopback or addr.is_private or addr.is_link_local or addr.is_unspecified
        except ValueError:
            use_self = True
    cache_key = "__self__" if use_self else clean_ip
    now = time.time()
    with _GEO_LOCK:
        cached = _GEO_CACHE.get(cache_key)
        if cached and now - cached[0] < _GEO_CACHE_TTL_SEC:
            return cached[1]

    url = "http://ip-api.com/json/?fields=status,countryCode,country" if use_self else (
        f"http://ip-api.com/json/{urllib.parse.quote(clean_ip)}?fields=status,countryCode,country"
    )
    resolved: tuple[str, str] | None = None
    try:
        req = urllib.request.Request(url, method="GET", headers={"User-Agent": "VarmaanStudio/1.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        if isinstance(data, dict) and data.get("status") == "success":
            cc = str(data.get("countryCode") or "").strip().upper()
            cname = str(data.get("country") or "").strip()
            if len(cc) == 2 and cc.isalpha():
                resolved = (cc, cname)
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, ValueError, OSError):
        resolved = None

    with _GEO_LOCK:
        _GEO_CACHE[cache_key] = (now, resolved)
    return resolved


def resolve_welcome_greeting(
    headers: Any,
    client_ip: str,
    query: str = "",
    default_country: str | None = None,
    allow_external_lookup: bool = True,
) -> dict[str, str]:
    """Select localized welcome word by query override, proxy geo-header, client IP geolocation, or Accept-Language."""
    if query:
        qs = urllib.parse.parse_qs(query, keep_blank_values=False)
        q_cc = (qs.get("country") or [""])[0].strip().upper()
        if len(q_cc) == 2 and q_cc.isalpha():
            return _greeting_payload(q_cc, "query")

    for hdr in ("CF-IPCountry", "X-Vercel-IP-Country", "CloudFront-Viewer-Country", "X-AppEngine-Country", "X-Country-Code"):
        val = (headers.get(hdr) if headers else None) or ""
        cc = val.strip().upper()
        if len(cc) == 2 and cc.isalpha() and cc not in {"XX", "T1"}:
            return _greeting_payload(cc, f"header:{hdr}")

    if allow_external_lookup:
        geo = _lookup_country_from_ip(client_ip)
        if geo:
            return _greeting_payload(geo[0], "ip", country_name=geo[1])

    accept_lang = ((headers.get("Accept-Language") if headers else None) or "").strip()
    if accept_lang:
        for item in accept_lang.split(","):
            tag = item.split(";", 1)[0].strip()
            if not tag:
                continue
            parts = [p for p in tag.replace("_", "-").split("-") if p]
            if len(parts) >= 2 and len(parts[1]) == 2 and parts[1].isalpha():
                return _greeting_payload(parts[1].upper(), "accept-language")
            lang = parts[0].lower()
            if lang in _LANG_TO_COUNTRY:
                return _greeting_payload(_LANG_TO_COUNTRY[lang], "accept-language")

    fallback_cc = (default_country or os.getenv("VARMAAN_DEFAULT_COUNTRY") or "IN").strip().upper()
    return _greeting_payload(fallback_cc, "default")


def _probe_ollama(base_url: str, allow_private_targets: bool = True) -> dict[str, Any]:
    try:
        safe = validate_remote_endpoint_url(base_url, allow_private_targets=allow_private_targets)
    except ValueError:
        return {"reachable": False, "models": []}
    tags_url = safe[:-3] + "/api/tags" if safe.endswith("/v1") else f"{safe}/models"
    try:
        req = urllib.request.Request(tags_url, method="GET")
        with urllib.request.urlopen(req, timeout=2) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        models = [m.get("name") or m.get("id") for m in (data.get("models") or data.get("data") or []) if isinstance(m, dict)]
        return {"reachable": True, "models": [str(m) for m in models[:25] if m]}
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, ValueError):
        return {"reachable": False, "models": []}


def create_studio_handler(
    quota: DailyQuotaTracker,
    default_ollama_url: str = "http://127.0.0.1:11434/v1",
    allow_private_targets: bool = True,
    trust_proxy: bool = False,
    secure_cookies: bool = False,
    allow_geo_lookup: bool = True,
):
    """Build hardened ThreadingHTTPServer handler backed strictly by live runtimes and real sandbox execution."""
    run_semaphore = threading.Semaphore(MAX_CONCURRENT_RUNS)

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _client_ip(self) -> str:
            if trust_proxy:
                xff = (self.headers.get("X-Forwarded-For") or "").split(",")[0].strip()
                if xff:
                    try:
                        ipaddress.ip_address(xff)
                        return xff
                    except ValueError:
                        pass
            return str(self.client_address[0] or "127.0.0.1")

        def _resolve_session(self) -> tuple[str, str | None]:
            raw_cookie = self.headers.get("Cookie") or ""
            cookie = SimpleCookie()
            try:
                cookie.load(raw_cookie)
            except Exception:
                pass
            morsel = cookie.get("varmaan_sid")
            verified = quota.verify_session(morsel.value if morsel else None)
            if verified:
                return verified, None
            new_sid = secrets.token_urlsafe(12)
            signed = quota.sign_session(new_sid)
            sec_attr = "; Secure" if secure_cookies else ""
            cookie_hdr = f"varmaan_sid={signed}; Path=/; HttpOnly; SameSite=Strict; Max-Age=2592000{sec_attr}"
            return new_sid, cookie_hdr

        def _check_same_origin(self) -> bool:
            origin = (self.headers.get("Origin") or "").strip()
            host = (self.headers.get("Host") or "").strip().lower()
            if not origin or not host:
                return True
            parsed = urllib.parse.urlsplit(origin)
            return parsed.netloc.lower() == host

        def _write_security_headers(self, is_api: bool) -> None:
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; "
                "img-src 'self' data:; connect-src 'self'; object-src 'none'; frame-ancestors 'none'; base-uri 'self'",
            )
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Referrer-Policy", "no-referrer")
            if is_api:
                self.send_header("Cache-Control", "no-store")

        def _send_json(self, code: int, body: dict[str, Any], set_cookie: str | None = None) -> None:
            raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self._write_security_headers(is_api=True)
            if set_cookie:
                self.send_header("Set-Cookie", set_cookie)
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            path_only = self.path.split("?", 1)[0]
            if path_only in {"/favicon.ico", "/favicon.svg"}:
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "image/svg+xml; charset=utf-8")
                self.send_header("Content-Length", str(len(FAVICON_SVG)))
                self.send_header("Cache-Control", "public, max-age=86400")
                self._write_security_headers(is_api=False)
                self.end_headers()
                self.wfile.write(FAVICON_SVG)
                return

            sid, new_cookie = self._resolve_session()
            if path_only in {"/", "/index.html"}:
                if not STUDIO_HTML.exists():
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Studio HTML missing"}, new_cookie)
                    return
                html_bytes = STUDIO_HTML.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html_bytes)))
                self._write_security_headers(is_api=False)
                if new_cookie:
                    self.send_header("Set-Cookie", new_cookie)
                self.end_headers()
                self.wfile.write(html_bytes)
                return

            if path_only == "/api/status":
                query_str = self.path.split("?", 1)[1] if "?" in self.path else ""
                client_ip = self._client_ip()
                welcome = resolve_welcome_greeting(
                    self.headers,
                    client_ip,
                    query=query_str,
                    allow_external_lookup=allow_geo_lookup,
                )
                ollama = _probe_ollama(default_ollama_url, allow_private_targets=allow_private_targets)
                beta_configured = bool(os.getenv("VARMAAN_BETA_BASE_URL", "").strip())
                live_models: list[dict[str, str]] = [
                    {"id": m, "name": m, "source": "ollama"}
                    for m in ollama["models"]
                ]
                if beta_configured:
                    bm = os.getenv("VARMAAN_BETA_MODEL", "varmaan-devstral-24b")
                    live_models.insert(0, {"id": bm, "name": f"{bm} (Cloud Beta)", "source": "beta"})

                self._send_json(
                    HTTPStatus.OK,
                    {
                        "service": "Varmaan Studio",
                        "csrf_token": quota.make_csrf_token(sid),
                        "quota": quota.status(sid, client_ip=client_ip),
                        "welcome": welcome,
                        "beta_endpoint_configured": beta_configured,
                        "web_tools_enabled": True,
                        "default_ollama_url": default_ollama_url,
                        "allow_private_targets": allow_private_targets,
                        "ollama": ollama,
                        "models": live_models,
                        "presets": STARTER_WORKSPACES,
                    },
                    set_cookie=new_cookie,
                )
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"}, new_cookie)

        def do_POST(self) -> None:
            sid, new_cookie = self._resolve_session()
            if not self._check_same_origin():
                self._send_json(HTTPStatus.FORBIDDEN, {"error": "Cross-origin POST blocked by CSRF policy."}, new_cookie)
                return
            if not quota.verify_csrf_token(sid, self.headers.get("X-Varmaan-CSRF")):
                self._send_json(HTTPStatus.FORBIDDEN, {"error": "Invalid or missing X-Varmaan-CSRF token. Refresh /api/status."}, new_cookie)
                return
            if self.path not in {"/api/run", "/api/chat", "/api/chat/stream", "/api/verify"}:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"}, new_cookie)
                return

            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid Content-Length"}, new_cookie)
                return
            if length <= 0 or length > MAX_REQUEST_BYTES:
                self._send_json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": f"Payload must be 1..{MAX_REQUEST_BYTES} bytes"}, new_cookie)
                return
            try:
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
            except json.JSONDecodeError:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Malformed JSON body"}, new_cookie)
                return
            if not isinstance(payload, dict):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "JSON body must be an object"}, new_cookie)
                return

            if self.path == "/api/chat/stream":
                self._handle_chat_stream(payload, quota, sid, new_cookie)
                return

            if self.path == "/api/verify":
                code, res_body = execute_workspace_verify(payload, semaphore=run_semaphore)
            elif self.path == "/api/chat":
                code, res_body = execute_studio_chat(
                    payload,
                    quota,
                    sid,
                    client_ip=self._client_ip(),
                    allow_private_targets=allow_private_targets,
                    default_ollama_url=default_ollama_url,
                )
            else:
                code, res_body = execute_studio_run(
                    payload,
                    quota,
                    sid,
                    client_ip=self._client_ip(),
                    allow_private_targets=allow_private_targets,
                    semaphore=run_semaphore,
                    default_ollama_url=default_ollama_url,
                )
            self._send_json(code, res_body, set_cookie=new_cookie)

        def _handle_chat_stream(self, payload: dict[str, Any], quota: DailyQuotaTracker, sid: str, new_cookie: str | None) -> None:
            t_start = time.time()
            mode = str(payload.get("mode") or "local").lower()
            clean_msgs = _prepare_chat_messages(payload.get("messages"), payload.get("memory_graph"))
            if len(clean_msgs) < 2 or clean_msgs[-1]["role"] != "user":
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Latest chat turn must be a non-empty user message."}, new_cookie)
                return

            client_ip = self._client_ip()
            q_stat = quota.status(sid, client_ip=client_ip)
            try:
                client = _resolve_real_client(mode, payload, allow_private_targets=allow_private_targets, default_ollama_url=default_ollama_url)
            except LookupError as exc:
                self._send_json(HTTPStatus.SERVICE_UNAVAILABLE, {"error": str(exc), "quota": q_stat}, new_cookie)
                return
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc), "quota": q_stat}, new_cookie)
                return

            if mode == "beta":
                allowed, q_stat = quota.consume(sid, client_ip=client_ip)
                if not allowed:
                    mins = max(1, (q_stat["resets_in_sec"] + 59) // 60)
                    self._send_json(
                        HTTPStatus.TOO_MANY_REQUESTS,
                        {"error": f"Rolling 24h limit reached ({q_stat['limit']} uses max). Resets in ~{mins}m.", "quota": q_stat},
                        new_cookie,
                    )
                    return

            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self._write_security_headers(is_api=True)
            if new_cookie:
                self.send_header("Set-Cookie", new_cookie)
            self.end_headers()

            def _emit(ev: dict[str, Any]) -> None:
                chunk = f"data: {json.dumps(ev, ensure_ascii=False)}\n\n".encode("utf-8")
                self.wfile.write(chunk)
                self.wfile.flush()

            try:
                web_sources = _augment_chat_with_web(clean_msgs, payload)
                _emit({"type": "start", "model": client.model, "quota": q_stat})
                if web_sources:
                    _emit({"type": "web", "sources": web_sources})
                chunks_count = 0
                for delta in client.chat_stream(clean_msgs):
                    chunks_count += 1
                    _emit({"type": "delta", "content": delta})
                _emit({"type": "done", "model": client.model, "elapsed_ms": int((time.time() - t_start) * 1000), "chunks": chunks_count, "quota": q_stat})
            except Exception as exc:
                try:
                    _emit({"type": "error", "error": f"Live model error: {exc}", "quota": q_stat})
                except OSError:
                    pass

    return _Handler


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Launch Real-Execution Varmaan Studio Web App")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--beta-limit", type=int, default=DEFAULT_BETA_LIMIT)
    parser.add_argument("--ip-limit", type=int, default=DEFAULT_BETA_LIMIT, help="Max Cloud Beta uses per IP per 24h")
    parser.add_argument("--public", action="store_true", help="Harden for internet exposure (disables SSRF to private targets)")
    parser.add_argument("--trust-proxy", action="store_true", help="Trust X-Forwarded-For only behind a trusted reverse proxy")
    parser.add_argument("--secure-cookies", action="store_true", help="Set Secure flag on session cookies (for HTTPS deployments)")
    parser.add_argument("--quota-file", default=str(Path(tempfile.gettempdir()) / "varmaan_studio_quota_v2.json"))
    parser.add_argument("--ollama-url", default=os.getenv("VARMAAN_BASE_URL", "http://127.0.0.1:11434/v1"))
    args = parser.parse_args(argv)

    allow_private = (not args.public) and args.host in {"127.0.0.1", "localhost", "::1"}
    quota = DailyQuotaTracker(limit=args.beta_limit, ip_limit=args.ip_limit, storage_path=args.quota_file)
    handler = create_studio_handler(
        quota,
        default_ollama_url=args.ollama_url,
        allow_private_targets=allow_private,
        trust_proxy=args.trust_proxy,
        secure_cookies=args.secure_cookies,
    )
    server = ThreadingHTTPServer((args.host, args.port), handler)
    print(
        f"VARMAAN_STUDIO_READY http://{args.host}:{args.port} "
        f"(Beta={args.beta_limit}/24h rolling, allow_private_ssrf={allow_private}, trust_proxy={args.trust_proxy})"
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Varmaan Studio.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
