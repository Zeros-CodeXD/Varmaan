"""SSRF-hardened live web search (StackOverflow, GitHub, PyPI, npm, Wikipedia, optional Brave/Tavily/SearXNG) and docs fetcher."""

from __future__ import annotations

import concurrent.futures
import gzip
import html
import ipaddress
import json
import os
import re
import socket
import urllib.error
import urllib.parse
import urllib.request
from html.parser import HTMLParser
from typing import Any

MAX_FETCH_BYTES = 262_144  # 256 KB ceiling to guard against huge binary payloads
_USER_AGENT = "VarmaanAgent/1.0 (+https://github.com/varmaan-ai/varmaan)"


def validate_public_http_url(raw_url: str, allow_private_targets: bool = False) -> str:
    """Validate http/https URL and block SSRF against metadata, link-local, userinfo, and private targets."""
    url = (raw_url or "").strip().rstrip("/")
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme not in {"http", "https"}:
        raise ValueError(f"Unsupported URL scheme (expected http or https): {url}")
    if not parsed.hostname:
        raise ValueError(f"Missing hostname in URL: {url}")
    if parsed.username or parsed.password or parsed.fragment:
        raise ValueError("Credentials and URL fragments are not permitted in URLs.")

    host = parsed.hostname.lower().rstrip(".")
    if host in {"metadata.google.internal", "169.254.169.254", "metadata.azure.com"}:
        raise ValueError("Blocked cloud metadata endpoint in URL.")
    if not allow_private_targets and host in {"localhost", "localhost.localdomain", "0.0.0.0"}:
        raise ValueError("Loopback targets are disabled in public/web mode.")

    ips: list[ipaddress._BaseAddress] = []
    try:
        ips.append(ipaddress.ip_address(host))
    except ValueError:
        parts = [p for p in host.split(".") if p]
        if parts and all(re.fullmatch(r"(?:0x[0-9a-f]+|0[0-7]*|\d+)", p) for p in parts):
            raise ValueError(f"Blocked non-canonical numeric IP encoding in URL: {host}")
        try:
            infos = socket.getaddrinfo(
                host,
                parsed.port or (443 if parsed.scheme == "https" else 80),
                type=socket.SOCK_STREAM,
            )
            for info in infos:
                addr = str(info[4][0]).split("%", 1)[0]
                ips.append(ipaddress.ip_address(addr))
        except OSError:
            if not allow_private_targets and host.endswith((".local", ".internal")):
                raise ValueError(f"Internal hostname blocked in public/web mode: {host}")

    for ip in ips:
        if ip.is_link_local or ip.is_multicast or ip.is_unspecified:
            raise ValueError(f"Blocked link-local/reserved IP target: {ip}")
        if not allow_private_targets and (ip.is_private or ip.is_loopback or ip.is_reserved):
            raise ValueError(f"Blocked private/loopback IP target: {ip}")
    return url


class _NoPrivateRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Re-validate every redirect target URL so external servers cannot 302 into localhost or cloud metadata."""

    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> Any:
        resolved = urllib.parse.urljoin(req.full_url, newurl)
        validate_public_http_url(resolved, allow_private_targets=False)
        return super().redirect_request(req, fp, code, msg, headers, resolved)


def _read_http_bytes(
    url: str,
    timeout: float = 8.0,
    headers: dict[str, str] | None = None,
    data: bytes | None = None,
    method: str | None = None,
    allow_private_targets: bool = False,
) -> tuple[str, str, bytes]:
    """Fetch bounded response bytes with strict SSRF and redirect protection."""
    safe_url = validate_public_http_url(url, allow_private_targets=allow_private_targets)
    req_headers = {
        "User-Agent": _USER_AGENT,
        "Accept": "text/html,application/json,text/plain,text/markdown,*/*;q=0.8",
        "Accept-Encoding": "gzip",
    }
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(safe_url, data=data, headers=req_headers, method=method or ("POST" if data else "GET"))
    opener = urllib.request.build_opener() if allow_private_targets else urllib.request.build_opener(_NoPrivateRedirectHandler())
    with opener.open(req, timeout=timeout) as resp:
        final_url = resp.geturl() or safe_url
        if not allow_private_targets:
            validate_public_http_url(final_url, allow_private_targets=False)
        content_type = str(resp.headers.get("Content-Type") or "").lower()
        raw = resp.read(MAX_FETCH_BYTES + 1)
        if len(raw) > MAX_FETCH_BYTES:
            raw = raw[:MAX_FETCH_BYTES]
        encoding = str(resp.headers.get("Content-Encoding") or "").lower()
        if "gzip" in encoding or raw[:2] == b"\x1f\x8b":
            try:
                raw = gzip.decompress(raw)
            except OSError:
                pass
        return final_url, content_type, raw


class _HtmlReadableExtractor(HTMLParser):
    """Zero-dependency HTML-to-readable-text extractor preserving headings, code blocks, and list items."""

    _SKIP_TAGS = {"script", "style", "noscript", "svg", "nav", "footer", "aside"}
    _BLOCK_TAGS = {"p", "div", "section", "article", "h1", "h2", "h3", "h4", "li", "tr", "blockquote", "br", "hr"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._in_pre = False
        self.title = ""
        self._in_title = False
        self._parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t in self._SKIP_TAGS:
            self._skip_depth += 1
            return
        if self._skip_depth > 0:
            return
        if t == "title":
            self._in_title = True
        elif t in {"h1", "h2", "h3"}:
            self._parts.append(f"\n\n{'#' * int(t[1])} ")
        elif t == "li":
            self._parts.append("\n- ")
        elif t == "pre":
            self._in_pre = True
            self._parts.append("\n```\n")
        elif t == "code" and not self._in_pre:
            self._parts.append("`")
        elif t in self._BLOCK_TAGS:
            self._parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in self._SKIP_TAGS:
            self._skip_depth = max(0, self._skip_depth - 1)
            return
        if self._skip_depth > 0:
            return
        if t == "title":
            self._in_title = False
        elif t == "pre":
            self._in_pre = False
            self._parts.append("\n```\n")
        elif t == "code" and not self._in_pre:
            self._parts.append("`")
        elif t in {"h1", "h2", "h3", "p", "div", "section"}:
            self._parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0:
            return
        if self._in_title:
            self.title += data
            return
        text = data if self._in_pre else re.sub(r"\s+", " ", data)
        if text:
            self._parts.append(text)

    def extracted_text(self) -> str:
        joined = "".join(self._parts)
        joined = re.sub(r"\n{3,}", "\n\n", joined).strip()
        title = re.sub(r"\s+", " ", self.title).strip()
        return f"# {title}\n\n{joined}" if title and not joined.startswith(f"# {title}") else (joined or title)


def html_to_readable_text(raw_html: str) -> str:
    """Convert an HTML document into clean, compact text/Markdown."""
    parser = _HtmlReadableExtractor()
    parser.feed(raw_html)
    parser.close()
    return parser.extracted_text()


def fetch_web_document(url: str, timeout: float = 8.0, max_chars: int = 4000) -> dict[str, Any]:
    """Fetch and parse a public HTTP/HTTPS web page, JSON API, or docs file safely."""
    final_url, content_type, raw = _read_http_bytes(url, timeout=timeout, allow_private_targets=False)
    is_text = (
        not content_type
        or any(tok in content_type for tok in ("text/", "json", "xml", "javascript", "yaml", "toml", "svg"))
    )
    if not is_text:
        return {
            "url": final_url,
            "content_type": content_type,
            "text": f"[Skipped non-text binary response: {content_type} ({len(raw)} bytes)]",
        }

    decoded = raw.decode("utf-8", errors="replace")
    if "html" in content_type or "<html" in decoded[:400].lower():
        text = html_to_readable_text(decoded)
    elif "json" in content_type:
        try:
            text = json.dumps(json.loads(decoded), indent=2, ensure_ascii=False)
        except json.JSONDecodeError:
            text = decoded
    else:
        text = decoded.strip()

    if len(text) > max_chars:
        text = text[:max_chars].rstrip() + f"\n... [TRUNCATED web_fetch at {max_chars} chars]"
    return {"url": final_url, "content_type": content_type or "text/plain", "text": text}


def _strip_html_tags(text: str) -> str:
    return html.unescape(re.sub(r"<[^>]+>", "", text or "")).strip()


def _search_tavily(query: str, max_results: int, api_key: str) -> list[dict[str, str]]:
    payload = json.dumps({"api_key": api_key, "query": query, "max_results": max_results, "include_answer": False}).encode("utf-8")
    _, _, raw = _read_http_bytes(
        "https://api.tavily.com/search",
        timeout=6.0,
        headers={"Content-Type": "application/json"},
        data=payload,
        method="POST",
    )
    data = json.loads(raw.decode("utf-8"))
    return [
        {
            "source": "web",
            "title": str(it.get("title") or "").strip(),
            "url": str(it.get("url") or "").strip(),
            "snippet": str(it.get("content") or "").strip()[:320],
        }
        for it in (data.get("results") or [])[:max_results]
        if it.get("url")
    ]


def _search_brave(query: str, max_results: int, api_key: str) -> list[dict[str, str]]:
    url = f"https://api.search.brave.com/res/v1/web/search?q={urllib.parse.quote_plus(query)}&count={max_results}"
    _, _, raw = _read_http_bytes(url, timeout=6.0, headers={"X-Subscription-Token": api_key, "Accept": "application/json"})
    data = json.loads(raw.decode("utf-8"))
    results = (data.get("web") or {}).get("results") or []
    return [
        {
            "source": "web",
            "title": str(it.get("title") or "").strip(),
            "url": str(it.get("url") or "").strip(),
            "snippet": _strip_html_tags(str(it.get("description") or ""))[:320],
        }
        for it in results[:max_results]
        if it.get("url")
    ]


def _search_searxng(query: str, max_results: int, base_url: str) -> list[dict[str, str]]:
    url = f"{base_url.rstrip('/')}/search?q={urllib.parse.quote_plus(query)}&format=json"
    _, _, raw = _read_http_bytes(url, timeout=6.0, allow_private_targets=True)
    data = json.loads(raw.decode("utf-8"))
    return [
        {
            "source": "web",
            "title": str(it.get("title") or "").strip(),
            "url": str(it.get("url") or "").strip(),
            "snippet": _strip_html_tags(str(it.get("content") or ""))[:320],
        }
        for it in (data.get("results") or [])[:max_results]
        if it.get("url")
    ]


def _search_stackoverflow(query: str, limit: int = 4) -> list[dict[str, str]]:
    url = (
        "https://api.stackexchange.com/2.3/search/advanced"
        f"?order=desc&sort=relevance&pagesize={limit}&q={urllib.parse.quote_plus(query)}&site=stackoverflow"
    )
    _, _, raw = _read_http_bytes(url, timeout=5.0)
    data = json.loads(raw.decode("utf-8"))
    out: list[dict[str, str]] = []
    for it in (data.get("items") or [])[:limit]:
        link = str(it.get("link") or "").strip()
        if not link:
            continue
        tags = ", ".join(str(t) for t in (it.get("tags") or [])[:4])
        answered = "answered" if it.get("is_answered") else "open"
        out.append(
            {
                "source": "stackoverflow",
                "title": _strip_html_tags(str(it.get("title") or "")),
                "url": link,
                "snippet": f"score={it.get('score', 0)}, {answered}, tags=[{tags}]",
            }
        )
    return out


def _search_github_repos(query: str, limit: int = 3) -> list[dict[str, str]]:
    url = f"https://api.github.com/search/repositories?per_page={limit}&q={urllib.parse.quote_plus(query)}"
    _, _, raw = _read_http_bytes(url, timeout=5.0, headers={"Accept": "application/vnd.github+json"})
    data = json.loads(raw.decode("utf-8"))
    out: list[dict[str, str]] = []
    for it in (data.get("items") or [])[:limit]:
        link = str(it.get("html_url") or "").strip()
        if not link:
            continue
        desc = str(it.get("description") or "").strip()
        lang = str(it.get("language") or "multi")
        stars = it.get("stargazers_count", 0)
        out.append(
            {
                "source": "github",
                "title": str(it.get("full_name") or link),
                "url": link,
                "snippet": f"[{lang}, {stars} stars] {desc[:240]}".strip(),
            }
        )
    return out


def _search_wikipedia(query: str, limit: int = 3) -> list[dict[str, str]]:
    url = (
        "https://en.wikipedia.org/w/api.php"
        f"?action=query&list=search&srlimit={limit}&format=json&srsearch={urllib.parse.quote_plus(query)}"
    )
    _, _, raw = _read_http_bytes(url, timeout=5.0)
    data = json.loads(raw.decode("utf-8"))
    out: list[dict[str, str]] = []
    for it in ((data.get("query") or {}).get("search") or [])[:limit]:
        title = str(it.get("title") or "").strip()
        if not title:
            continue
        slug = urllib.parse.quote(title.replace(" ", "_"))
        out.append(
            {
                "source": "wikipedia",
                "title": title,
                "url": f"https://en.wikipedia.org/wiki/{slug}",
                "snippet": _strip_html_tags(str(it.get("snippet") or ""))[:260],
            }
        )
    return out


def _search_pypi_exact(query: str) -> list[dict[str, str]]:
    tokens = [t for t in re.findall(r"[A-Za-z0-9_.-]{2,40}", query) if t.lower() not in {"python", "install", "pip", "docs", "api", "how", "use"}]
    if not tokens:
        return []
    pkg = tokens[0].lower()
    try:
        _, _, raw = _read_http_bytes(f"https://pypi.org/pypi/{urllib.parse.quote(pkg)}/json", timeout=3.5)
        info = (json.loads(raw.decode("utf-8")).get("info") or {})
        name = str(info.get("name") or pkg)
        ver = str(info.get("version") or "")
        summary = str(info.get("summary") or "").strip()
        home = str(info.get("home_page") or info.get("project_url") or f"https://pypi.org/project/{name}/").strip()
        return [
            {
                "source": "pypi",
                "title": f"{name} {ver}".strip(),
                "url": home if home.startswith(("http://", "https://")) else f"https://pypi.org/project/{name}/",
                "snippet": summary[:260],
            }
        ]
    except Exception:
        return []


def search_web_live(query: str, max_results: int = 6, scope: str = "auto") -> dict[str, Any]:
    """Execute live multi-source web search using configured search keys or public StackOverflow/GitHub/PyPI/Wikipedia APIs."""
    q = (query or "").strip()
    if not q:
        return {"query": "", "provider": "none", "results": []}

    limit = max(1, min(10, int(max_results)))
    tavily_key = os.getenv("TAVILY_API_KEY", "").strip()
    brave_key = os.getenv("BRAVE_API_KEY", "").strip()
    searx_url = os.getenv("SEARXNG_URL", "").strip()

    if tavily_key:
        try:
            items = _search_tavily(q, limit, tavily_key)
            if items:
                return {"query": q, "provider": "tavily", "results": items}
        except Exception:
            pass
    if brave_key:
        try:
            items = _search_brave(q, limit, brave_key)
            if items:
                return {"query": q, "provider": "brave", "results": items}
        except Exception:
            pass
    if searx_url:
        try:
            items = _search_searxng(q, limit, searx_url)
            if items:
                return {"query": q, "provider": "searxng", "results": items}
        except Exception:
            pass

    sc = (scope or "auto").lower()
    tasks: list[tuple[str, Any]] = []
    if sc in {"auto", "code", "docs"}:
        tasks.append(("stackoverflow", lambda: _search_stackoverflow(q, limit=4)))
        tasks.append(("github", lambda: _search_github_repos(q, limit=3)))
        if sc in {"auto", "docs"}:
            tasks.append(("pypi", lambda: _search_pypi_exact(q)))
    if sc in {"auto", "web"}:
        tasks.append(("wikipedia", lambda: _search_wikipedia(q, limit=2)))

    combined: list[dict[str, str]] = []
    seen_urls: set[str] = set()
    providers_used: list[str] = []

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(tasks))) as pool:
        future_map = {pool.submit(fn): name for name, fn in tasks}
        done, _ = concurrent.futures.wait(future_map.keys(), timeout=6.0)
        for fut in done:
            name = future_map[fut]
            try:
                rows = fut.result()
            except Exception:
                rows = []
            if rows:
                providers_used.append(name)
            for row in rows:
                u = row.get("url") or ""
                if u and u not in seen_urls:
                    seen_urls.add(u)
                    combined.append(row)

    return {
        "query": q,
        "provider": "+".join(sorted(set(providers_used))) or "offline",
        "results": combined[:limit],
    }


def format_search_results(res: dict[str, Any]) -> str:
    """Format structured search results into a concise agent observation string."""
    items = res.get("results") or []
    if not items:
        return f"No live search results found for {res.get('query', '')!r} (provider={res.get('provider', 'none')})."
    lines = [f"Search results for {res['query']!r} (via {res['provider']}):"]
    for i, item in enumerate(items, 1):
        lines.append(f"{i}. [{item['source']}] {item['title']}\n   URL: {item['url']}\n   {item['snippet']}")
    return "\n".join(lines)
