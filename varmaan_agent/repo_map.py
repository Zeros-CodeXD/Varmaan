"""Lightweight multi-language repository symbol mapper."""

from __future__ import annotations

import ast
import os
import re
from pathlib import Path
from typing import Iterable

SKIP_DIRS = {
    ".git",
    ".hg",
    ".svn",
    "node_modules",
    "__pycache__",
    ".venv",
    "venv",
    "dist",
    "build",
    ".dart_tool",
    "coverage",
    ".next",
}

CODE_EXTS = {
    ".py",
    ".js",
    ".mjs",
    ".cjs",
    ".ts",
    ".tsx",
    ".dart",
    ".c",
    ".cpp",
    ".h",
    ".java",
    ".go",
    ".rs",
    ".sql",
}

_PATTERNS: dict[str, list[re.Pattern[str]]] = {
    "js": [
        re.compile(r"^\s*(?:export\s+)?(?:async\s+)?function\s+([A-Za-z_]\w*)\s*\("),
        re.compile(r"^\s*(?:export\s+)?class\s+([A-Za-z_]\w*)"),
        re.compile(r"^\s*(?:const|let|var)\s+([A-Za-z_]\w*)\s*=\s*(?:async\s+)?\("),
    ],
    "dart": [
        re.compile(r"^\s*(?:abstract\s+)?class\s+([A-Za-z_]\w*)"),
        re.compile(r"^\s*(?:Future<[^>]+>|void|String|int|double|bool|dynamic|Widget)\s+([A-Za-z_]\w*)\s*\("),
    ],
    "c_family": [
        re.compile(r"^\s*(?:public|private|protected)?\s*(?:static\s+)?(?:class|struct|interface|enum)\s+([A-Za-z_]\w*)"),
        re.compile(r"^\s*(?:[A-Za-z_][\w:<>\[\]\*\s]*)\s+([A-Za-z_]\w*)\s*\([^;]*\)\s*\{"),
    ],
    "sql": [
        re.compile(r"^\s*CREATE\s+(?:OR\s+REPLACE\s+)?(?:TABLE|VIEW|PROCEDURE|FUNCTION)\s+(?:IF\s+NOT\s+EXISTS\s+)?([A-Za-z_][\w.]*)", re.I),
    ],
}


def _extract_python_symbols(text: str) -> list[str]:
    """Parse Python classes and top-level/method definitions via AST."""
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return [
            f"L{idx}: {line.strip()}"
            for idx, line in enumerate(text.splitlines(), 1)
            if line.lstrip().startswith(("def ", "async def ", "class "))
        ][:25]

    out: list[str] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            out.append(f"L{node.lineno}: def {node.name}()")
        elif isinstance(node, ast.ClassDef):
            methods = [
                m.name
                for m in node.body
                if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))
            ][:8]
            suffix = f" [{', '.join(methods)}]" if methods else ""
            out.append(f"L{node.lineno}: class {node.name}{suffix}")
    return out


def _extract_regex_symbols(ext: str, text: str) -> list[str]:
    if ext in {".js", ".mjs", ".cjs", ".ts", ".tsx"}:
        pats = _PATTERNS["js"]
    elif ext == ".dart":
        pats = _PATTERNS["dart"]
    elif ext == ".sql":
        pats = _PATTERNS["sql"]
    else:
        pats = _PATTERNS["c_family"]

    out: list[str] = []
    for idx, line in enumerate(text.splitlines(), 1):
        for pat in pats:
            m = pat.match(line)
            if m:
                out.append(f"L{idx}: {m.group(1)}")
                break
        if len(out) >= 25:
            break
    return out


def iter_repo_files(root: Path, skip_dirs: Iterable[str] = SKIP_DIRS) -> list[Path]:
    """Return sorted relative-safe workspace file paths."""
    skip = set(skip_dirs)
    files: list[Path] = []
    for cur_root, dirs, names in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d not in skip and not d.startswith("."))
        for name in sorted(names):
            files.append(Path(cur_root) / name)
    return files


def build_repo_map(workspace: str | Path, max_files: int = 80) -> str:
    """Create a compact symbol index of the repository for low-token grounding."""
    root = Path(workspace).resolve()
    lines: list[str] = [f"WORKSPACE: {root.name}"]
    shown = 0

    for path in iter_repo_files(root):
        if shown >= max_files:
            lines.append("... (truncated additional files; use list_files/search_code)")
            break
        ext = path.suffix.lower()
        rel = path.relative_to(root).as_posix()
        if ext not in CODE_EXTS:
            lines.append(f"- {rel}")
            shown += 1
            continue

        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        syms = _extract_python_symbols(text) if ext == ".py" else _extract_regex_symbols(ext, text)
        if syms:
            lines.append(f"- {rel}: " + " | ".join(syms[:12]))
        else:
            lines.append(f"- {rel}")
        shown += 1

    return "\n".join(lines)
