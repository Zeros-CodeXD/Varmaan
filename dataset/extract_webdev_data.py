"""Build v20 UI/UX SFT, human-preference DPO, and held-out eval prompts from 2026 WebDev Arena + shadcn/React."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from varmaan_agent.design_system import DESIGN_SYSTEM_PROMPT_BLOCK  # noqa: E402

_OLD_TW_RE = re.compile(r"tailwindcss@2(?:\.\d+)*", re.I)
_LOREM_RE = re.compile(r"\blorem\s+ipsum\b", re.I)
_UI_SYSTEM_PROMPT = (
    "You are Varmaan, a principal frontend engineer and UI/UX designer. "
    "Build crisp, modern, responsive, accessible websites and components tailored to each prompt's domain.\n\n"
    f"{DESIGN_SYSTEM_PROMPT_BLOCK}"
)
_SKIP_FILENAMES = {
    "package.json",
    "package-lock.json",
    "tsconfig.json",
    "tsconfig.node.json",
    "tsconfig.app.json",
    "vite.config.ts",
    "vite.config.js",
    "postcss.config.js",
    "tailwind.config.js",
    "tailwind.config.ts",
    "vite-env.d.ts",
    "eslint.config.js",
    "main.tsx",
    "main.jsx",
    "index.tsx",
    ".gitignore",
    "README.md",
}
_PREFERRED_EXTS = (".html", ".css", ".tsx", ".jsx")


def _prompt_hash(text: str) -> str:
    norm = re.sub(r"\s+", " ", (text or "").strip().lower())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]


_JSX_RETURN_RE = re.compile(r"\breturn\s*[\(\n<]|=>\s*\(\s*<")


def _is_quality_ui_code(path: str, content: str, min_chars: int = 240, max_chars: int = 6200) -> bool:
    """Filter out boilerplate, legacy Tailwind v2, Lorem ipsum, stubs, and oversized files that truncate."""
    name = Path(path).name
    if name in _SKIP_FILENAMES or not any(path.lower().endswith(ext) for ext in _PREFERRED_EXTS):
        return False
    body = (content or "").strip()
    if len(body) < min_chars or len(body) > max_chars:
        return False
    if _OLD_TW_RE.search(body) or _LOREM_RE.search(body):
        return False
    low = body.lower()
    if path.lower().endswith(".html"):
        if "<body" not in low or ("<style" not in low and "class=" not in low and "tailwind" not in low):
            return False
    if path.lower().endswith((".tsx", ".jsx")):
        if not _JSX_RETURN_RE.search(body):
            return False
    return True


def _parse_website_files(raw_site: Any) -> dict[str, str]:
    """Parse WebDev Arena website JSON ({'files': [{'path': ..., 'content': ...}]}) into a path->content map."""
    if not raw_site:
        return {}
    obj = raw_site
    if isinstance(raw_site, str):
        try:
            obj = json.loads(raw_site)
        except json.JSONDecodeError:
            return {}
    if not isinstance(obj, dict):
        return {}
    files = obj.get("files") or []
    out: dict[str, str] = {}
    if isinstance(files, list):
        for entry in files:
            if not isinstance(entry, dict):
                continue
            p = str(entry.get("path") or "").strip().lstrip("./")
            c = str(entry.get("content") or "")
            if p and c:
                out[p] = c
    elif isinstance(files, dict):
        for p, c in files.items():
            if isinstance(c, str) and p:
                out[str(p).strip().lstrip("./")] = c
    return out


def _rank_ui_files(files: dict[str, str], preferred_paths: set[str] | None = None, min_chars: int = 240, max_chars: int = 6200) -> list[tuple[str, str]]:
    """Return ranked high-value UI/component files (prioritizing components/layouts over bare CSS tokens)."""
    candidates: list[tuple[int, str, str]] = []
    for path, content in files.items():
        if not _is_quality_ui_code(path, content, min_chars=min_chars, max_chars=max_chars):
            continue
        p_low = path.lower()
        score = 0
        if preferred_paths and path in preferred_paths:
            score += 40
        if "components/" in p_low and p_low.endswith((".tsx", ".jsx")):
            score += 34
        elif "pages/" in p_low and p_low.endswith((".tsx", ".jsx")):
            score += 30
        elif p_low.endswith(("app.tsx", "app.jsx")):
            score += 28
        elif p_low.endswith("index.html"):
            score += 24
        elif p_low.endswith("index.css") or "globals.css" in p_low or "@theme" in content:
            score += 20
        # Reward modern design signals (semantic HTML, responsive, transitions, tokens)
        if any(k in content for k in ("@theme", "--color-", "tabular-nums", "aria-label", "focus-visible")):
            score += 10
        if any(k in content for k in ("md:", "lg:", "@media", "clamp(")):
            score += 8
        if any(k in content for k in ("transition", "framer-motion", "motion.", "@keyframes")):
            score += 6
        candidates.append((score, path, content.strip()))
    candidates.sort(key=lambda t: (-t[0], -len(t[2])))
    return [(p, c) for _, p, c in candidates]


def _pick_best_ui_file(files: dict[str, str], preferred_paths: set[str] | None = None, min_chars: int = 240, max_chars: int = 6200) -> tuple[str, str] | None:
    """Select the highest-value design/UI file within the T4 token budget."""
    ranked = _rank_ui_files(files, preferred_paths=preferred_paths, min_chars=min_chars, max_chars=max_chars)
    return ranked[0] if ranked else None


def _trim_losing_css(code: str, max_chars: int = 4800) -> str:
    """Trim an oversized losing stylesheet at a clean rule boundary (never mid-line) for DPO."""
    if len(code) <= max_chars:
        return code
    cut = code.rfind("}", 0, max_chars)
    return code[: cut + 1].strip() if cut > 0 else code[:max_chars].strip()


def _lang_for_path(path: str) -> str:
    low = path.lower()
    if low.endswith(".html"):
        return "html"
    if low.endswith(".css"):
        return "css"
    if low.endswith(".tsx"):
        return "tsx"
    if low.endswith(".jsx"):
        return "jsx"
    return "html"


def _make_sft_record(task_id: str, prompt: str, path: str, code: str, source: str, category: str = "ui") -> dict[str, Any]:
    lang = _lang_for_path(path)
    return {
        "task_id": task_id,
        "language": lang,
        "source": source,
        "category": category,
        "messages": [
            {"role": "system", "content": _UI_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"{prompt.strip()}\n\nWrite a clean, modern, production-grade `{path}` in a single ```{lang} code block.",
            },
            {
                "role": "assistant",
                "content": f"```{lang}\n{code.strip()}\n```",
            },
        ],
    }


def _make_dpo_record(task_id: str, prompt: str, path: str, chosen_code: str, rejected_code: str, category: str = "ui") -> dict[str, Any] | None:
    lang = _lang_for_path(path)
    chosen_txt = f"```{lang}\n{chosen_code.strip()}\n```"
    rejected_txt = f"```{lang}\n{rejected_code.strip()}\n```"
    if chosen_txt == rejected_txt or chosen_txt[:1800] == rejected_txt[:1800]:
        return None
    return {
        "task_id": task_id,
        "language": lang,
        "use_tools": False,
        "category": category,
        "prompt": [
            {"role": "system", "content": _UI_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"{prompt.strip()}\n\nWrite a clean, modern, production-grade `{path}` in a single ```{lang} code block.",
            },
        ],
        "chosen": [{"role": "assistant", "content": chosen_txt}],
        "rejected": [{"role": "assistant", "content": rejected_txt}],
    }


def _mock_arena_rows() -> list[dict[str, Any]]:
    """Offline mock fixtures for deterministic unit testing."""
    rows: list[dict[str, Any]] = []
    for i in range(12):
        cat = ["saas", "editorial", "dashboard", "fintech"][i % 4]
        prompt = f"Build a modern {cat} landing hero and pricing card #{i} with clean typography and responsive layout."
        good_css = (
            ":root { --color-canvas: #09090b; --color-surface: #111114; --color-accent: #10b981; }\n"
            ".hero { display: grid; gap: 1.5rem; padding: clamp(2rem, 5vw, 5rem); background: var(--color-canvas); color: #f4f4f5; }\n"
            ".card { border: 1px solid rgba(255,255,255,0.1); border-radius: 14px; padding: 1.5rem; transition: transform 200ms ease; }\n"
            ".card:hover { transform: translateY(-2px); }\n"
            ".cta:focus-visible { outline: 2px solid var(--color-accent); }\n"
            f"/* theme={cat}-{i} */\n"
            "@media (min-width: 768px) { .hero { grid-template-columns: 1.2fr 0.8fr; } }\n"
        )
        bad_css = (
            ".hero { background: purple; color: gray; padding: 10px; }\n"
            ".card { border: 1px solid red; padding: 5px; width: 1200px; }\n"
            f"/* basic-{cat}-{i} */\n"
            ".cta { background: blue; color: black; margin: 2px; padding: 4px; font-size: 10px; }\n"
            ".note { color: #555; font-size: 9px; margin: 1px; line-height: 1; text-align: center; }\n"
        )
        rows.append({
            "id": f"mock_arena_{i}",
            "session_id": f"sess_{i}",
            "category": cat,
            "language": "en",
            "prompt": prompt,
            "model_a": "model_strong" if i % 2 == 0 else "model_weak",
            "model_b": "model_weak" if i % 2 == 0 else "model_strong",
            "website_a": json.dumps({"files": [{"path": "src/index.css", "content": good_css if i % 2 == 0 else bad_css}]}),
            "website_b": json.dumps({"files": [{"path": "src/index.css", "content": bad_css if i % 2 == 0 else good_css}]}),
            "winner": "model_a" if i % 2 == 0 else "model_b",
        })
    return rows


def _mock_shadcn_rows() -> list[dict[str, Any]]:
    return [
        {
            "component": "@/components/ui/card",
            "prompt": f"Create a clean responsive metric KPI card #{i} using Tailwind CSS and tabular numerals.",
            "content": (
                f"export function MetricCard{i}({{ label, value, delta }}: {{ label: string; value: string; delta: string }}) {{\n"
                "  return (\n"
                "    <section className=\"rounded-2xl border border-zinc-200 bg-white p-5 transition hover:border-zinc-300 dark:border-zinc-800 dark:bg-zinc-950\">\n"
                "      <p className=\"text-xs font-medium uppercase tracking-wide text-zinc-500\">{label}</p>\n"
                "      <p className=\"mt-2 text-3xl font-semibold tabular-nums text-zinc-900 dark:text-zinc-50\">{value}</p>\n"
                "      <p className=\"mt-1 text-xs font-medium text-emerald-600\">{delta}</p>\n"
                "    </section>\n"
                "  );\n"
                "}\n"
            ),
        }
        for i in range(4)
    ]


def build_v20_ui_datasets(
    out_dir: str | Path,
    arena_limit: int = 320,
    shadcn_limit: int = 120,
    eval_holdout: int = 25,
    replay_jsonl: str | Path | None = None,
    replay_ratio: float = 0.35,
    mock: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Extract clean SFT, human-voted DPO, and strictly held-out eval prompts for Varmaan-24B v20 UI."""
    rng = random.Random(seed)
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    sft_path = dest / "v20_ui_sft.jsonl"
    dpo_path = dest / "v20_ui_dpo.jsonl"
    eval_path = dest / "v20_ui_eval_prompts.jsonl"

    if mock:
        arena_rows = _mock_arena_rows()
        shadcn_rows = _mock_shadcn_rows()
    else:
        from datasets import load_dataset  # type: ignore

        arena_ds = load_dataset("lmarena-ai/arena-webdev-preferences", split="train", streaming=True)
        arena_rows = []
        scan_cap = max(arena_limit * 8, 1200)
        keep_cap = arena_limit * 2 + eval_holdout + 40
        for idx, row in enumerate(arena_ds):
            if idx >= scan_cap:
                break
            if str(row.get("language") or "en").lower() != "en":
                continue
            if str(row.get("winner") or "") not in {"model_a", "model_b"}:
                continue
            # Drop huge generation_trace_a/b blobs immediately to keep RAM lean on Kaggle.
            arena_rows.append({
                "id": row.get("id"),
                "session_id": row.get("session_id"),
                "category": row.get("category"),
                "language": row.get("language"),
                "prompt": row.get("prompt"),
                "winner": row.get("winner"),
                "website_a": row.get("website_a"),
                "website_b": row.get("website_b"),
            })
            if len(arena_rows) >= keep_cap:
                break

        shadcn_ds = load_dataset("valentin-marquez/react-shadcn-codex", split="train", streaming=True)
        shadcn_rows = []
        for idx, row in enumerate(shadcn_ds):
            if idx >= shadcn_limit * 6:
                break
            shadcn_rows.append({
                "component": row.get("component"),
                "prompt": row.get("prompt"),
                "content": row.get("content"),
            })
            if len(shadcn_rows) >= shadcn_limit * 3:
                break

    rng.shuffle(arena_rows)
    eval_records: list[dict[str, Any]] = []
    held_out_sessions: set[str] = set()
    held_out_hashes: set[str] = set()

    for row in arena_rows:
        if len(eval_records) >= eval_holdout:
            break
        prompt = str(row.get("prompt") or "").strip()
        if len(prompt) < 25 or len(prompt) > 1200:
            continue
        ph = _prompt_hash(prompt)
        sid = str(row.get("session_id") or row.get("id") or "")
        if ph in held_out_hashes:
            continue
        held_out_hashes.add(ph)
        if sid:
            held_out_sessions.add(sid)
        eval_records.append({
            "task_id": f"ui_eval_{row.get('id') or len(eval_records)}",
            "category": str(row.get("category") or "general_web"),
            "prompt": prompt,
        })

    ui_sft: list[dict[str, Any]] = []
    ui_dpo: list[dict[str, Any]] = []
    seen_sft_hashes: set[str] = set()

    for row in arena_rows:
        if len(ui_sft) >= arena_limit:
            break
        prompt = str(row.get("prompt") or "").strip()
        sid = str(row.get("session_id") or row.get("id") or "")
        ph = _prompt_hash(prompt)
        if not prompt or ph in held_out_hashes or (sid and sid in held_out_sessions) or ph in seen_sft_hashes:
            continue
        winner = str(row.get("winner") or "")
        if winner == "model_a":
            win_files = _parse_website_files(row.get("website_a"))
            lose_files = _parse_website_files(row.get("website_b"))
        elif winner == "model_b":
            win_files = _parse_website_files(row.get("website_b"))
            lose_files = _parse_website_files(row.get("website_a"))
        else:
            continue

        shared_paths = set(win_files.keys()) & set(lose_files.keys())
        ranked_win = _rank_ui_files(win_files, preferred_paths=shared_paths or None)
        if not ranked_win:
            continue
        best_path, best_code = ranked_win[0]
        seen_sft_hashes.add(ph)
        tid = f"arena_ui_{row.get('id') or len(ui_sft)}"
        cat = str(row.get("category") or "ui")
        ui_sft.append(_make_sft_record(tid, prompt, best_path, best_code, "lmarena-ai/arena-webdev-preferences", category=cat))

        # Match same file path for clean human-preference DPO signal (try ranked candidates until one pairs cleanly).
        for cand_path, cand_win in ranked_win:
            if cand_path not in lose_files:
                continue
            cand_lose = lose_files[cand_path].strip()
            if cand_path.lower().endswith(".css") and len(cand_lose) > 6200:
                cand_lose = _trim_losing_css(cand_lose, max_chars=4800)
            min_lose = 16 if cand_path.lower().endswith(".css") else 80
            if not _is_quality_ui_code(cand_path, cand_lose, min_chars=min_lose, max_chars=6200):
                continue
            pair = _make_dpo_record(tid, prompt, cand_path, cand_win, cand_lose, category=cat)
            if pair is not None:
                ui_dpo.append(pair)
                break

    shadcn_added = 0
    for idx, row in enumerate(shadcn_rows):
        if shadcn_added >= shadcn_limit:
            break
        prompt = str(row.get("prompt") or "").strip()
        code = str(row.get("content") or "").strip()
        ph = _prompt_hash(prompt)
        if not prompt or ph in held_out_hashes or ph in seen_sft_hashes:
            continue
        comp_name = Path(str(row.get("component") or "Component")).stem or "Component"
        rel_path = f"src/components/{comp_name}.tsx"
        if not _is_quality_ui_code(rel_path, code, min_chars=220, max_chars=6200):
            continue
        seen_sft_hashes.add(ph)
        ui_sft.append(_make_sft_record(f"shadcn_{idx}", prompt, rel_path, code, "valentin-marquez/react-shadcn-codex", category="react_shadcn"))
        shadcn_added += 1

    replay_added = 0
    replay_rows: list[dict[str, Any]] = []
    if replay_jsonl and Path(replay_jsonl).is_file() and ui_sft and replay_ratio > 0:
        raw_replay: list[dict[str, Any]] = []
        for ln in Path(replay_jsonl).read_text(encoding="utf-8", errors="replace").splitlines():
            if not ln.strip():
                continue
            try:
                rec = json.loads(ln)
            except json.JSONDecodeError:
                continue
            if isinstance(rec, dict) and rec.get("messages"):
                raw_replay.append(rec)
        rng.shuffle(raw_replay)
        target_replay = max(1, int(len(ui_sft) * (replay_ratio / max(0.05, 1.0 - replay_ratio))))
        replay_rows = raw_replay[:target_replay]
        replay_added = len(replay_rows)

    all_sft = ui_sft + replay_rows
    rng.shuffle(all_sft)
    rng.shuffle(ui_dpo)

    sft_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in all_sft) + ("\n" if all_sft else ""), encoding="utf-8")
    dpo_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in ui_dpo) + ("\n" if ui_dpo else ""), encoding="utf-8")
    eval_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in eval_records) + ("\n" if eval_records else ""), encoding="utf-8")

    summary = {
        "sft_path": str(sft_path),
        "dpo_path": str(dpo_path),
        "eval_prompts_path": str(eval_path),
        "ui_sft_total": len(ui_sft),
        "shadcn_sft": shadcn_added,
        "replay_sft": replay_added,
        "all_sft_total": len(all_sft),
        "dpo_pairs": len(ui_dpo),
        "held_out_eval_prompts": len(eval_records),
    }
    print("V20_UI_DATA_DONE", json.dumps(summary))
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build Varmaan-24B v20 UI/UX SFT, DPO, and held-out eval datasets")
    parser.add_argument("--out-dir", default=str(ROOT_DIR / "data" / "v20_ui"))
    parser.add_argument("--arena-limit", type=int, default=320)
    parser.add_argument("--shadcn-limit", type=int, default=120)
    parser.add_argument("--eval-holdout", type=int, default=25)
    parser.add_argument("--replay-jsonl", default=str(ROOT_DIR / "data" / "varmaan_train.jsonl"))
    parser.add_argument("--replay-ratio", type=float, default=0.35)
    parser.add_argument("--mock", action="store_true")
    args = parser.parse_args(argv)
    build_v20_ui_datasets(
        out_dir=args.out_dir,
        arena_limit=args.arena_limit,
        shadcn_limit=args.shadcn_limit,
        eval_holdout=args.eval_holdout,
        replay_jsonl=args.replay_jsonl,
        replay_ratio=args.replay_ratio,
        mock=args.mock,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
