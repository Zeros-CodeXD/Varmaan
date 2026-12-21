"""Workspace-confined file, search, patch, and command execution tools."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from dataset.sandbox import run_sandboxed_subprocess
from .repo_map import SKIP_DIRS, iter_repo_files
from .ui_inspect import inspect_ui_target
from .web_tools import fetch_web_document, format_search_results, search_web_live

MAX_TOOL_OUTPUT_LINES = 150
MAX_TOOL_OUTPUT_CHARS = 4000


def truncate_tool_output(
    text: str,
    max_lines: int = MAX_TOOL_OUTPUT_LINES,
    max_chars: int = MAX_TOOL_OUTPUT_CHARS,
    hint: str = "Use read_file with start_line/end_line or a narrower search.",
) -> str:
    """Apply the canonical 150-line / 4,000-char ceiling shared between training traces and inference."""
    raw = text or ""
    lines = raw.splitlines()
    if len(lines) <= max_lines and len(raw) <= max_chars:
        return raw

    clipped_lines = lines[:max_lines]
    joined = "\n".join(clipped_lines)
    if len(joined) > max_chars:
        joined = joined[:max_chars].rstrip("\n")
        shown = len(joined.splitlines())
    else:
        shown = len(clipped_lines)
    return (
        f"{joined}\n"
        f"... [TRUNCATED: showing lines 1-{shown} of {len(lines)} ({len(raw)} chars). {hint}]"
    )


class WorkspaceSecurityError(ValueError):
    """Raised when a tool attempts to access paths outside the workspace."""


class WorkspaceTools:
    """Deterministic local tools sandboxed strictly inside a repository root."""

    def __init__(self, workspace: str | Path, command_timeout: int = 30, allow_web: bool = False) -> None:
        self.root = Path(workspace).resolve()
        self.command_timeout = command_timeout
        self.allow_web = bool(allow_web)
        if not self.root.exists() or not self.root.is_dir():
            raise FileNotFoundError(f"Workspace directory not found: {self.root}")

    def _safe_path(self, rel_path: str, allow_root: bool = True, write_mode: bool = False) -> Path:
        raw = (rel_path or ".").strip()
        if "\x00" in raw:
            raise WorkspaceSecurityError("Null byte blocked in path.")
        if not allow_root and raw in ("", ".", "./"):
            raise WorkspaceSecurityError("File path cannot be workspace root.")
        target = (self.root / raw).resolve()
        if target != self.root and self.root not in target.parents:
            raise WorkspaceSecurityError(f"Blocked path outside workspace: {rel_path}")
        if write_mode:
            rel_parts = target.relative_to(self.root).parts if target != self.root else ()
            if any(part == ".git" for part in rel_parts):
                raise WorkspaceSecurityError(f"Blocked write inside protected .git directory: {rel_path}")
        return target

    def list_files(self, subdir: str = ".", limit: int = 120) -> str:
        base = self._safe_path(subdir)
        if not base.exists():
            return f"Directory not found: {subdir}"
        rels = [p.relative_to(self.root).as_posix() for p in iter_repo_files(base)]
        if len(rels) > limit:
            rels = rels[:limit] + [f"... ({len(rels) - limit} more)"]
        out = "\n".join(rels) if rels else "(empty directory)"
        return truncate_tool_output(out, hint="Pass a narrower subdir to list_files.")

    def search_code(self, pattern: str, subdir: str = ".", max_hits: int = 40) -> str:
        if not pattern:
            return "Pattern must not be empty."
        base = self._safe_path(subdir)
        try:
            regex = re.compile(pattern)
            use_regex = True
        except re.error:
            use_regex = False

        hits: list[str] = []
        for path in iter_repo_files(base, SKIP_DIRS):
            if path.stat().st_size > 512_000:
                continue
            try:
                text = path.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            rel = path.relative_to(self.root).as_posix()
            for idx, line in enumerate(text.splitlines(), 1):
                matched = bool(regex.search(line)) if use_regex else (pattern in line)
                if matched:
                    hits.append(f"{rel}:{idx}: {line.strip()[:160]}")
                    if len(hits) >= max_hits:
                        return truncate_tool_output("\n".join(hits), hint="Narrow pattern or subdir in search_code.")
        out = "\n".join(hits) if hits else "No matches found."
        return truncate_tool_output(out, hint="Narrow pattern or subdir in search_code.")

    def read_file(self, path: str, start_line: int = 1, end_line: int = 150) -> str:
        target = self._safe_path(path, allow_root=False)
        if not target.is_file():
            return f"File not found: {path}"
        lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
        start = max(1, int(start_line))
        requested_end = max(start, int(end_line))
        capped_end = min(len(lines), start + MAX_TOOL_OUTPUT_LINES - 1, requested_end)
        numbered = [f"{i}: {lines[i - 1]}" for i in range(start, capped_end + 1)]
        header = f"{path} (lines {start}-{capped_end} of {len(lines)})"
        body = header + "\n" + "\n".join(numbered)
        if capped_end < len(lines) and requested_end >= len(lines):
            body += f"\n... [TRUNCATED: showing lines {start}-{capped_end} of {len(lines)}. Call read_file with start_line={capped_end + 1}.]"
        return truncate_tool_output(body, max_lines=MAX_TOOL_OUTPUT_LINES + 5, hint=f"Call read_file on {path} with a smaller line range.")

    def write_file(self, path: str, content: str) -> str:
        target = self._safe_path(path, allow_root=False, write_mode=True)
        if target == self.root:
            raise WorkspaceSecurityError("Cannot overwrite workspace root directory.")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return f"Wrote {path} ({len(content)} chars)."

    def patch_file(self, path: str, target_text: str, replacement_text: str) -> str:
        target = self._safe_path(path, allow_root=False, write_mode=True)
        if not target_text:
            return "Patch failed: target snippet must not be empty."
        if not target.is_file():
            return f"File not found: {path}"
        body = target.read_text(encoding="utf-8", errors="replace")
        count = body.count(target_text)
        if count == 0:
            return f"Patch failed: target snippet not found in {path}."
        if count > 1:
            return f"Patch failed: target snippet matched {count} times in {path}; include more context."
        updated = body.replace(target_text, replacement_text, 1)
        target.write_text(updated, encoding="utf-8")
        return f"Patched {path} cleanly."

    def run_command(self, command: str) -> str:
        if not command or not command.strip():
            return "Command must not be empty."
        sb = run_sandboxed_subprocess(command, cwd=self.root, timeout=self.command_timeout)
        output = sb.combined_output
        return truncate_tool_output(
            f"EXIT={sb.exit_code}\n{output}".strip(),
            hint="Filter command output with targeted test flags or head/tail.",
        )

    def web_search(self, query: str, scope: str = "auto", max_results: int = 5) -> str:
        if not self.allow_web:
            return "Web search is disabled in offline sandbox mode."
        res = search_web_live(query, max_results=max_results, scope=scope)
        return truncate_tool_output(
            format_search_results(res),
            hint="Use web_fetch(url) on one specific result URL or refine the query.",
        )

    def web_fetch(self, url: str, max_chars: int = 3800) -> str:
        if not self.allow_web:
            return "Web fetch is disabled in offline sandbox mode."
        doc = fetch_web_document(url, max_chars=max(500, min(MAX_TOOL_OUTPUT_CHARS, int(max_chars))))
        body = f"URL: {doc['url']} ({doc['content_type']})\n\n{doc['text']}"
        return truncate_tool_output(body, hint="Read a narrower URL or docs page.")

    def inspect_ui(self, path: str, save_screenshots: bool = False) -> str:
        target = self._safe_path(path, allow_root=False)
        if not target.is_file():
            return f"File not found: {path}"
        ss_dir = (self.root / ".varmaan_ui_shots") if save_screenshots else None
        report = inspect_ui_target(target, screenshot_dir=ss_dir, stem=target.stem)
        return truncate_tool_output(report.to_observation(), hint="Fix reported UI/UX issues and re-run inspect_ui.")

    def dispatch(self, name: str, args: dict[str, Any]) -> str:
        """Execute a named tool safely and return a compact observation string."""
        try:
            if name == "list_files":
                return self.list_files(str(args.get("subdir", ".")))
            if name == "search_code":
                return self.search_code(str(args.get("pattern", "")), str(args.get("subdir", ".")))
            if name == "read_file":
                return self.read_file(
                    str(args.get("path", "")),
                    int(args.get("start_line") or 1),
                    int(args.get("end_line") or 150),
                )
            if name == "write_file":
                return self.write_file(str(args.get("path", "")), str(args.get("content", "")))
            if name == "patch_file":
                return self.patch_file(
                    str(args.get("path", "")),
                    str(args.get("target", "")),
                    str(args.get("replacement", "")),
                )
            if name == "run_command":
                return self.run_command(str(args.get("command", "")))
            if name == "web_search":
                return self.web_search(
                    str(args.get("query", "")),
                    scope=str(args.get("scope") or "auto"),
                    max_results=int(args.get("max_results") or 5),
                )
            if name == "web_fetch":
                return self.web_fetch(str(args.get("url", "")))
            if name == "inspect_ui":
                return self.inspect_ui(
                    str(args.get("path", "")),
                    save_screenshots=bool(args.get("save_screenshots", False)),
                )
            return f"Unknown tool: {name}"
        except Exception as exc:
            return f"Tool error ({name}): {exc}"


TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List files inside the workspace.",
            "parameters": {
                "type": "object",
                "properties": {"subdir": {"type": "string"}},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_code",
            "description": "Search code lines using text or regex.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string"},
                    "subdir": {"type": "string"},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a line range from a file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "start_line": {"type": "integer"},
                    "end_line": {"type": "integer"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "patch_file",
            "description": "Replace an exact unique snippet inside an existing file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "target": {"type": "string"},
                    "replacement": {"type": "string"},
                },
                "required": ["path", "target", "replacement"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Create or overwrite a file in the workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_command",
            "description": "Run a shell/compiler/test command inside the workspace.",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string"}},
                "required": ["command"],
            },
        },
    },
]

WEB_TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search live technical sources (StackOverflow, GitHub, PyPI, Wikipedia, or configured web search).",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "scope": {"type": "string", "enum": ["auto", "code", "docs", "web"]},
                    "max_results": {"type": "integer"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_fetch",
            "description": "Fetch and extract readable text/docs from a public https:// or http:// URL.",
            "parameters": {
                "type": "object",
                "properties": {"url": {"type": "string"}},
                "required": ["url"],
            },
        },
    },
]

UI_TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "inspect_ui",
            "description": "Audit a local HTML file for console errors, desktop/mobile overflow, WCAG contrast, accessibility, motion, and anti-AI-slop quality (uses Playwright Chromium when installed, else static HTML/CSS audit).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "save_screenshots": {"type": "boolean"},
                },
                "required": ["path"],
            },
        },
    },
]

ALL_TOOL_DEFINITIONS: list[dict[str, Any]] = [*TOOL_DEFINITIONS, *WEB_TOOL_DEFINITIONS, *UI_TOOL_DEFINITIONS]
