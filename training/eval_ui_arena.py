"""Blind side-by-side UI/UX Arena evaluator: Base Devstral-24B vs Varmaan-24B v20 UI."""

from __future__ import annotations

import argparse
import gc
import html as html_lib
import json
import random
import re
import sys
import time
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from training.eval_compare import (  # noqa: E402
    _find_kaggle_adapter,
    _load_base_model,
    _normalize_messages,
    _stabilize_inference_dtypes,
    verify_adapter_base_model,
)
from training.train_varmaan import DEFAULT_MODEL, detect_hardware_plan  # noqa: E402
from varmaan_agent.design_system import DESIGN_SYSTEM_PROMPT_BLOCK  # noqa: E402
from varmaan_agent.ui_inspect import inspect_ui_target  # noqa: E402

_HTML_EXPLICIT_BLOCK_RE = re.compile(r"```(?:html|htm)\s*(.*?)```", re.S | re.I)
_HTML_GENERIC_BLOCK_RE = re.compile(r"```\s*(<!doctype.*?</html>|<html.*?</html>)```", re.S | re.I)
_HEX_RE = re.compile(r"#(?:[0-9a-fA-F]{6}|[0-9a-fA-F]{3})\b")
_ACCENT_HEX_RE = re.compile(r"--(?:accent|primary|brand)[\w-]*\s*:\s*(#(?:[0-9a-fA-F]{6}|[0-9a-fA-F]{3}))\b", re.I)
_FONT_RE = re.compile(r"font-family\s*:\s*['\"]?([A-Za-z][A-Za-z0-9\s-]{1,32})", re.I)
_NON_FONT_NAMES = {
    "sans-serif",
    "serif",
    "monospace",
    "system-ui",
    "inherit",
    "initial",
    "unset",
    "revert",
    "auto",
    "var",
    "ui-sans-serif",
    "ui-serif",
    "ui-monospace",
    "-apple-system",
    "blinkmacsystemfont",
    "cursive",
    "fantasy",
}
_NEUTRAL_HEXES = {"#fff", "#ffffff", "#000", "#000000"}

DIVERSE_FALLBACK_PROMPTS: list[dict[str, str]] = [
    {
        "task_id": "ui_div_dev_cli",
        "category": "dev_tool",
        "prompt": "Build a modern single-file HTML landing page for a fast local CLI coding agent called 'Forge'. Include a crisp interactive terminal demo toggle, feature bento grid, pricing comparison, and responsive mobile nav.",
    },
    {
        "task_id": "ui_div_bakery_editorial",
        "category": "editorial_food",
        "prompt": "Build a warm, editorial single-file HTML website for 'Sora Sourdough', an artisan neighborhood bakery in Kyoto. Include a seasonal menu filter, story section with serif typography, hours/location footer, and refined hover motion.",
    },
    {
        "task_id": "ui_div_fintech_light",
        "category": "fintech",
        "prompt": "Build a bright, trustworthy single-file HTML marketing site for 'LedgerFlow', an automated invoice & cashflow platform for small businesses. Include a monthly/annual pricing switch, interactive ROI calculator, and clean elevated cards.",
    },
    {
        "task_id": "ui_div_analytics_dash",
        "category": "dashboard",
        "prompt": "Build a production-grade single-file HTML analytics dashboard for a SaaS team with a collapsible sidebar, 4 tabular-nums KPI cards, interactive timeframe selector, clean inline SVG bar/area chart, and searchable/sortable customer table.",
    },
    {
        "task_id": "ui_div_swiss_studio",
        "category": "creative_studio",
        "prompt": "Build a bold Swiss/brutalist single-file HTML portfolio site for 'KRAFT LAB', an industrial design studio. Use exposed grid borders, sharp typography, category filter chips, and an interactive project detail modal.",
    },
    {
        "task_id": "ui_div_job_board",
        "category": "web_app",
        "prompt": "Build a clean, responsive single-file HTML job discovery web app called 'RolePulse' with live search, remote/salary filter pills, saved-jobs bookmark counter persisted in localStorage, and a slide-over job detail drawer.",
    },
]


def _extract_html_document(raw: str) -> str:
    """Extract a standalone HTML document from a model completion (preferring html fences and handling truncation)."""
    text = (raw or "").strip()
    match = _HTML_EXPLICIT_BLOCK_RE.search(text) or _HTML_GENERIC_BLOCK_RE.search(text)
    if match:
        body = match.group(1).strip()
    else:
        body = text
        fence = re.search(r"```(?:html|htm)\s*", body, re.I)
        if fence:
            body = body[fence.end() :].replace("```", "").strip()
        else:
            doc_start = re.search(r"(<!doctype\s+html|<html\b)", body, re.I)
            if doc_start:
                body = body[doc_start.start() :].replace("```", "").strip()
    if "<html" not in body.lower() and "<body" not in body.lower():
        body = (
            "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
            "<meta name='viewport' content='width=device-width, initial-scale=1.0'>"
            "<title>Generated Page</title></head><body>"
            f"{body}</body></html>"
        )
    elif "<!doctype html" not in body.lower():
        body = "<!doctype html>\n" + body
    return body


def _page_completeness(html_text: str) -> tuple[bool, bool]:
    """Return (has_body, is_complete_html)."""
    lower = (html_text or "").lower()
    has_body = bool(re.search(r"<body\b", lower))
    is_complete = has_body and ("</body>" in lower) and ("</html>" in lower)
    return has_body, is_complete


def compute_diversity_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Quantify cross-prompt visual diversity, completion rate, and scores."""
    if not records:
        return {
            "pages": 0,
            "complete_count": 0,
            "truncated_count": 0,
            "valid_body_count": 0,
            "complete_rate_pct": 0.0,
            "unique_primary_colors": 0,
            "unique_color_ratio": 0.0,
            "unique_fonts": 0,
            "fonts_list": [],
            "avg_score": 0.0,
            "avg_complete_score": 0.0,
            "pass_rate_pct": 0.0,
        }
    primary_colors: set[str] = set()
    fonts_seen: set[str] = set()
    scores: list[int] = []
    complete_scores: list[int] = []
    passed = 0
    complete_count = 0
    valid_body_count = 0
    for rec in records:
        html_txt = str(rec.get("html") or "")
        accent_hexes = [h.lower() for h in _ACCENT_HEX_RE.findall(html_txt)]
        hexes = [h.lower() for h in _HEX_RE.findall(html_txt)]
        non_neutral = [h for h in hexes if h not in _NEUTRAL_HEXES]
        if accent_hexes:
            primary_colors.add(accent_hexes[0])
        elif non_neutral:
            primary_colors.add(non_neutral[0])
        elif hexes:
            primary_colors.add(hexes[0])
        for fm in _FONT_RE.findall(html_txt):
            clean = fm.strip().lower()
            if clean and clean not in _NON_FONT_NAMES:
                fonts_seen.add(clean)
        sc = int(rec.get("score", 0))
        scores.append(sc)
        has_body, is_complete = _page_completeness(html_txt) if html_txt else (bool(rec.get("has_body", False)), not bool(rec.get("truncated", False)))
        if has_body:
            valid_body_count += 1
        if is_complete:
            complete_count += 1
            complete_scores.append(sc)
        if rec.get("passed"):
            passed += 1
    return {
        "pages": len(records),
        "complete_count": complete_count,
        "truncated_count": len(records) - complete_count,
        "valid_body_count": valid_body_count,
        "complete_rate_pct": round(100.0 * complete_count / max(1, len(records)), 1),
        "unique_primary_colors": len(primary_colors),
        "unique_color_ratio": round(len(primary_colors) / max(1, len(records)), 2),
        "unique_fonts": len(fonts_seen),
        "fonts_list": sorted(fonts_seen)[:15],
        "avg_score": round(sum(scores) / max(1, len(scores)), 1),
        "avg_complete_score": round(sum(complete_scores) / max(1, len(complete_scores)), 1) if complete_scores else 0.0,
        "pass_rate_pct": round(100.0 * passed / max(1, len(records)), 1),
    }


def build_blind_gallery_html(
    items: list[dict[str, Any]],
    base_summary: dict[str, Any],
    varmaan_summary: dict[str, Any],
    seed: int = 42,
) -> str:
    """Build a self-contained blind A/B HTML voting gallery with live previews, screenshots, and reveal."""
    rng = random.Random(seed)
    cards_data: list[dict[str, Any]] = []
    for item in items:
        swap = rng.random() < 0.5
        a_key, b_key = ("varmaan", "base") if swap else ("base", "varmaan")
        cards_data.append({
            "task_id": item["task_id"],
            "category": item["category"],
            "prompt": item["prompt"],
            "a_is": a_key,
            "b_is": b_key,
            "a_file": item[f"{a_key}_file"],
            "b_file": item[f"{b_key}_file"],
            "a_score": item[f"{a_key}_score"],
            "b_score": item[f"{b_key}_score"],
            "a_issues": item[f"{a_key}_issues"],
            "b_issues": item[f"{b_key}_issues"],
            "a_truncated": bool(item.get(f"{a_key}_truncated", False)),
            "b_truncated": bool(item.get(f"{b_key}_truncated", False)),
            "a_shot": item.get(f"{a_key}_shot", ""),
            "b_shot": item.get(f"{b_key}_shot", ""),
        })

    data_json = json.dumps(cards_data, ensure_ascii=False).replace("</", "<\\/")
    b_div = json.dumps(base_summary, ensure_ascii=False).replace("</", "<\\/")
    v_div = json.dumps(varmaan_summary, ensure_ascii=False).replace("</", "<\\/")
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Varmaan-24B UI Arena — Blind Side-by-Side Comparison</title>
  <style>
    :root {{ --bg:#fafaf9; --card:#ffffff; --border:#e7e5e4; --ink:#18181b; --muted:#57534e; --accent:#0f766e; --accent-soft:#ccfbf1; }}
    * {{ box-sizing: border-box; }}
    body {{ margin:0; font-family: system-ui, -apple-system, 'Segoe UI', sans-serif; background:var(--bg); color:var(--ink); line-height:1.5; }}
    header {{ position:sticky; top:0; z-index:20; background:rgba(250,250,249,.92); backdrop-filter:blur(8px); border-bottom:1px solid var(--border); padding:1rem 1.5rem; display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:.75rem; }}
    h1 {{ margin:0; font-size:1.15rem; letter-spacing:-.02em; }}
    .sub {{ color:var(--muted); font-size:.875rem; }}
    .btn {{ border:1px solid var(--border); background:var(--card); color:var(--ink); border-radius:10px; padding:.5rem .9rem; font-weight:600; font-size:.85rem; cursor:pointer; transition:transform .15s ease, background .15s ease, border-color .15s ease; }}
    .btn:hover {{ border-color:#a8a29e; transform:translateY(-1px); }}
    .btn.primary {{ background:var(--accent); color:#fff; border-color:var(--accent); }}
    .btn.active {{ background:var(--accent-soft); color:#115e59; border-color:var(--accent); }}
    .btn:focus-visible {{ outline:2px solid var(--accent); outline-offset:2px; }}
    main {{ max-width:1400px; margin:0 auto; padding:1.5rem; display:grid; gap:1.75rem; }}
    .summary {{ display:none; background:var(--card); border:1px solid var(--border); border-radius:16px; padding:1.25rem; }}
    .summary.show {{ display:block; }}
    .stats-grid {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(180px, 1fr)); gap:.85rem; margin-top:.75rem; }}
    .stat {{ border:1px solid var(--border); border-radius:12px; padding:.8rem; background:var(--bg); }}
    .stat .k {{ font-size:.75rem; text-transform:uppercase; color:var(--muted); font-weight:600; }}
    .stat .v {{ font-size:1.45rem; font-weight:700; font-variant-numeric:tabular-nums; margin-top:.2rem; }}
    .battle {{ background:var(--card); border:1px solid var(--border); border-radius:16px; overflow:hidden; }}
    .battle-head {{ padding:1rem 1.25rem; border-bottom:1px solid var(--border); display:flex; flex-wrap:wrap; justify-content:space-between; align-items:flex-start; gap:1rem; }}
    .tag {{ display:inline-block; font-size:.72rem; text-transform:uppercase; letter-spacing:.04em; background:#f5f5f4; color:var(--muted); padding:.2rem .55rem; border-radius:999px; font-weight:600; }}
    .cols {{ display:grid; grid-template-columns:1fr; gap:1px; background:var(--border); }}
    @media (min-width:960px) {{ .cols {{ grid-template-columns:1fr 1fr; }} }}
    .pane {{ background:var(--card); padding:.9rem; display:flex; flex-direction:column; gap:.65rem; min-width:0; }}
    .pane-head {{ display:flex; justify-content:space-between; align-items:center; gap:.5rem; }}
    iframe {{ width:100%; height:460px; border:1px solid var(--border); border-radius:10px; background:#fff; }}
    .meta {{ display:none; font-size:.8rem; color:var(--muted); background:var(--bg); border:1px solid var(--border); border-radius:8px; padding:.55rem .7rem; }}
    .meta.show {{ display:block; }}
    .vote-row {{ display:flex; gap:.5rem; flex-wrap:wrap; align-items:center; }}
  </style>
</head>
<body>
  <header>
    <div>
      <h1>Varmaan-24B UI Arena — Blind Evaluation</h1>
      <div class="sub">Vote between Option A and Option B before revealing which model built each page.</div>
    </div>
    <div class="vote-row">
      <button class="btn active" id="vpDesktop">Desktop</button>
      <button class="btn" id="vpMobile">Mobile 390px</button>
      <span class="sub" id="progress">0 / {len(cards_data)} voted</span>
      <button class="btn primary" id="revealBtn">Reveal Results</button>
    </div>
  </header>
  <main>
    <section class="summary" id="summaryBox"></section>
    <div id="battles"></div>
  </main>
  <script>
    const DATA = {data_json};
    const BASE_SUM = {b_div};
    const VARM_SUM = {v_div};
    const votes = {{}};
    let revealed = false;
    let mobileMode = false;

    function esc(s) {{ return String(s || '').replace(/[&<>"']/g, c => ({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}}[c])); }}

    function render() {{
      const root = document.getElementById('battles');
      root.innerHTML = '';
      DATA.forEach((it, idx) => {{
        const cur = votes[it.task_id];
        const card = document.createElement('section');
        card.className = 'battle';
        const truncA = it.a_truncated ? ' [TRUNCATED]' : '';
        const truncB = it.b_truncated ? ' [TRUNCATED]' : '';
        const labelA = revealed ? `Option A — ${{it.a_is === 'varmaan' ? 'Varmaan-24B v20 UI' : 'Base Devstral-24B'}} (Score ${{it.a_score}}/100)${{truncA}}` : 'Option A';
        const labelB = revealed ? `Option B — ${{it.b_is === 'varmaan' ? 'Varmaan-24B v20 UI' : 'Base Devstral-24B'}} (Score ${{it.b_score}}/100)${{truncB}}` : 'Option B';
        card.innerHTML = `
          <div class="battle-head">
            <div>
              <span class="tag">${{esc(it.category)}}</span>
              <p style="margin:.45rem 0 0; max-width:72ch; font-weight:500;">${{esc(it.prompt)}}</p>
            </div>
            <div class="vote-row">
              <button class="btn ${{cur === 'A' ? 'active' : ''}}" data-t="${{esc(it.task_id)}}" data-v="A">Pick A</button>
              <button class="btn ${{cur === 'tie' ? 'active' : ''}}" data-t="${{esc(it.task_id)}}" data-v="tie">Tie</button>
              <button class="btn ${{cur === 'B' ? 'active' : ''}}" data-t="${{esc(it.task_id)}}" data-v="B">Pick B</button>
            </div>
          </div>
          <div class="cols">
            <div class="pane">
              <div class="pane-head"><strong>${{esc(labelA)}}</strong><a class="btn" href="${{esc(it.a_file)}}" target="_blank" rel="noopener">Open</a></div>
              <iframe sandbox="allow-scripts" src="${{esc(it.a_file)}}" style="width:${{mobileMode ? '390px' : '100%'}};margin:0 auto;display:block;" loading="lazy" title="${{esc(it.task_id)}} A"></iframe>
              <div class="meta ${{revealed ? 'show' : ''}}">Issues: ${{esc((it.a_issues || []).slice(0, 4).join(' · ') || 'None')}}</div>
            </div>
            <div class="pane">
              <div class="pane-head"><strong>${{esc(labelB)}}</strong><a class="btn" href="${{esc(it.b_file)}}" target="_blank" rel="noopener">Open</a></div>
              <iframe sandbox="allow-scripts" src="${{esc(it.b_file)}}" style="width:${{mobileMode ? '390px' : '100%'}};margin:0 auto;display:block;" loading="lazy" title="${{esc(it.task_id)}} B"></iframe>
              <div class="meta ${{revealed ? 'show' : ''}}">Issues: ${{esc((it.b_issues || []).slice(0, 4).join(' · ') || 'None')}}</div>
            </div>
          </div>`;
        root.appendChild(card);
      }});
      root.querySelectorAll('button[data-t]').forEach(btn => {{
        btn.addEventListener('click', () => {{
          votes[btn.dataset.t] = btn.dataset.v;
          document.getElementById('progress').textContent = `${{Object.keys(votes).length}} / ${{DATA.length}} voted`;
          render();
        }});
      }});
      if (revealed) showSummary();
    }}

    function showSummary() {{
      let vw = 0, bw = 0, ties = 0;
      DATA.forEach(it => {{
        const v = votes[it.task_id];
        if (v === 'tie') ties++;
        else if (v === 'A') it.a_is === 'varmaan' ? vw++ : bw++;
        else if (v === 'B') it.b_is === 'varmaan' ? vw++ : bw++;
      }});
      const box = document.getElementById('summaryBox');
      box.className = 'summary show';
      box.innerHTML = `
        <strong>Blind Vote & Diversity Scorecard</strong>
        <div class="stats-grid">
          <div class="stat"><div class="k">Varmaan Wins</div><div class="v">${{vw}}</div></div>
          <div class="stat"><div class="k">Base Wins</div><div class="v">${{bw}}</div></div>
          <div class="stat"><div class="k">Ties</div><div class="v">${{ties}}</div></div>
          <div class="stat"><div class="k">Avg UI Score (V / B)</div><div class="v">${{VARM_SUM.avg_score}} / ${{BASE_SUM.avg_score}}</div></div>
          <div class="stat"><div class="k">Complete HTML (V / B)</div><div class="v">${{VARM_SUM.complete_count ?? '-'}} / ${{BASE_SUM.complete_count ?? '-'}}</div></div>
          <div class="stat"><div class="k">Unique Palettes (V / B)</div><div class="v">${{VARM_SUM.unique_primary_colors}} / ${{BASE_SUM.unique_primary_colors}}</div></div>
          <div class="stat"><div class="k">Unique Fonts (V / B)</div><div class="v">${{VARM_SUM.unique_fonts}} / ${{BASE_SUM.unique_fonts}}</div></div>
        </div>`;
    }}

    document.getElementById('vpDesktop').addEventListener('click', () => {{ mobileMode = false; document.getElementById('vpDesktop').classList.add('active'); document.getElementById('vpMobile').classList.remove('active'); render(); }});
    document.getElementById('vpMobile').addEventListener('click', () => {{ mobileMode = true; document.getElementById('vpMobile').classList.add('active'); document.getElementById('vpDesktop').classList.remove('active'); render(); }});
    document.getElementById('revealBtn').addEventListener('click', () => {{ revealed = true; render(); }});
    render();
  </script>
</body>
</html>
"""


def _generate_one_page(model: Any, tokenizer: Any, prompt: str, max_new_tokens: int = 4096) -> str:
    import torch  # type: ignore

    in_emb = model.get_input_embeddings() if hasattr(model, "get_input_embeddings") else None
    in_param = next(in_emb.parameters(), None) if in_emb is not None else None
    input_device = in_param.device if in_param is not None else torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    sys_msg = (
        "You are an expert frontend engineer and UI/UX designer. Output ONLY ONE complete standalone HTML file "
        "in a ```html code block (embedded CSS + JS, responsive, accessible, no placeholders). Keep CSS and JS clean "
        "and concise so the document finishes cleanly with </body></html>. Do not use dead external image URLs "
        "(such as source.unsplash.com); use inline SVG illustrations or CSS gradients instead.\n\n"
        f"{DESIGN_SYSTEM_PROMPT_BLOCK}"
    )
    user_msg = f"{prompt.strip()}\n\nOutput ONLY one complete, concise standalone ```html document ending with </html>."
    msgs = _normalize_messages([{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}])
    prompt_text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    prev_trunc = getattr(tokenizer, "truncation_side", "right")
    tokenizer.truncation_side = "left"
    try:
        enc = tokenizer(prompt_text, return_tensors="pt", truncation=True, max_length=2048)
    finally:
        tokenizer.truncation_side = prev_trunc
    enc = {k: v.to(input_device) for k, v in enc.items()}
    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": False,
    }
    if tokenizer.pad_token_id is not None:
        gen_kwargs["pad_token_id"] = tokenizer.pad_token_id
    if tokenizer.eos_token_id is not None:
        gen_kwargs["eos_token_id"] = tokenizer.eos_token_id
    with torch.inference_mode():
        if torch.cuda.is_available():
            with torch.amp.autocast("cuda", dtype=torch.float16):
                out_ids = model.generate(**enc, **gen_kwargs)
        else:
            out_ids = model.generate(**enc, **gen_kwargs)
    gen_tokens = out_ids[0, enc["input_ids"].shape[1] :]
    raw = tokenizer.decode(gen_tokens, skip_special_tokens=True)
    return _extract_html_document(raw)


def _load_eval_prompts(eval_jsonl: str | None, count: int) -> list[dict[str, str]]:
    prompts: list[dict[str, str]] = list(DIVERSE_FALLBACK_PROMPTS)
    if eval_jsonl and Path(eval_jsonl).is_file():
        extra: list[dict[str, str]] = []
        for ln in Path(eval_jsonl).read_text(encoding="utf-8", errors="replace").splitlines():
            if not ln.strip():
                continue
            try:
                obj = json.loads(ln)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict) and obj.get("prompt"):
                extra.append({
                    "task_id": str(obj.get("task_id") or f"ui_eval_{len(extra)}"),
                    "category": str(obj.get("category") or "arena_holdout"),
                    "prompt": str(obj["prompt"]),
                })
        # Mix curated diverse archetypes with held-out Arena prompts
        prompts = prompts[:4] + extra
    return prompts[: max(1, count)]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Blind UI/UX Arena evaluator (Base vs Varmaan-24B v20 UI)")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--adapter-dir", default=None)
    parser.add_argument("--eval-prompts", default=None)
    parser.add_argument("--count", type=int, default=8)
    parser.add_argument("--output-dir", default=str(ROOT_DIR / "eval_ui_out"))
    parser.add_argument("--max-new-tokens", type=int, default=4096)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    adapter_dir = Path(args.adapter_dir) if args.adapter_dir else _find_kaggle_adapter(args.model)
    if adapter_dir is not None and adapter_dir.exists():
        ok_ad, detail = verify_adapter_base_model(adapter_dir, args.model)
        if not ok_ad:
            raise RuntimeError(f"Adapter guardrail rejected {adapter_dir}: {detail}")
    plan = detect_hardware_plan(args.model, 2048)
    prompts = _load_eval_prompts(args.eval_prompts, args.count)

    if args.dry_run:
        print(json.dumps({
            "dry_run": True,
            "model": args.model,
            "adapter_dir": str(adapter_dir) if adapter_dir else None,
            "prompt_count": len(prompts),
            "categories": [p["category"] for p in prompts],
            "plan": plan,
        }, indent=2))
        return 0

    import torch  # type: ignore
    from peft import PeftModel  # type: ignore

    out_dir = Path(args.output_dir)
    pages_dir = out_dir / "pages"
    shots_dir = out_dir / "shots"
    pages_dir.mkdir(parents=True, exist_ok=True)
    shots_dir.mkdir(parents=True, exist_ok=True)

    base_model, tokenizer = _load_base_model(args.model, plan)
    base_records: list[dict[str, Any]] = []
    print(f"\n=== UI Arena ({len(prompts)} prompts): Base Devstral-24B ===")
    for p in prompts:
        t0 = time.time()
        page_html = _generate_one_page(base_model, tokenizer, p["prompt"], max_new_tokens=args.max_new_tokens)
        fname = f"base_{p['task_id']}.html"
        fpath = pages_dir / fname
        fpath.write_text(page_html, encoding="utf-8")
        rep = inspect_ui_target(fpath, screenshot_dir=shots_dir, stem=f"base_{p['task_id']}")
        has_body, is_complete = _page_completeness(page_html)
        base_records.append({
            **p,
            "file": f"pages/{fname}",
            "html": page_html,
            "html_bytes": len(page_html.encode("utf-8")),
            "has_body": has_body,
            "is_complete": is_complete,
            "truncated": not is_complete,
            "score": rep.score,
            "passed": rep.passed,
            "mode": rep.mode,
            "issues": rep.issues,
            "shots": rep.screenshots,
            "seconds": round(time.time() - t0, 1),
        })
        print(f"[UI][Base] {p['task_id']} score={rep.score}/100 complete={is_complete} mode={rep.mode} ({time.time() - t0:.1f}s)")
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    varm_records: list[dict[str, Any]] = []
    if adapter_dir and adapter_dir.exists():
        print(f"\n=== UI Arena ({len(prompts)} prompts): Varmaan-24B v20 UI ({adapter_dir}) ===")
        varm_model = PeftModel.from_pretrained(base_model, str(adapter_dir), is_trainable=False)
        varm_model.eval()
        low_gpu = bool(plan.get("vram_gb")) and max(plan["vram_gb"]) < 20.0
        for name, param in varm_model.named_parameters():
            if low_gpu and (param.dtype == torch.bfloat16 or ("lora_" in name and param.dtype == torch.float32)):
                param.data = param.data.to(torch.float16)
        _stabilize_inference_dtypes(varm_model, low_gpu=low_gpu)

        for p in prompts:
            t0 = time.time()
            page_html = _generate_one_page(varm_model, tokenizer, p["prompt"], max_new_tokens=args.max_new_tokens)
            fname = f"varmaan_{p['task_id']}.html"
            fpath = pages_dir / fname
            fpath.write_text(page_html, encoding="utf-8")
            rep = inspect_ui_target(fpath, screenshot_dir=shots_dir, stem=f"varmaan_{p['task_id']}")
            has_body, is_complete = _page_completeness(page_html)
            varm_records.append({
                **p,
                "file": f"pages/{fname}",
                "html": page_html,
                "html_bytes": len(page_html.encode("utf-8")),
                "has_body": has_body,
                "is_complete": is_complete,
                "truncated": not is_complete,
                "score": rep.score,
                "passed": rep.passed,
                "mode": rep.mode,
                "issues": rep.issues,
                "shots": rep.screenshots,
                "seconds": round(time.time() - t0, 1),
            })
            print(f"[UI][Varmaan] {p['task_id']} score={rep.score}/100 complete={is_complete} mode={rep.mode} ({time.time() - t0:.1f}s)")
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    base_sum = compute_diversity_metrics(base_records)
    varm_sum = compute_diversity_metrics(varm_records)

    gallery_items: list[dict[str, Any]] = []
    if not varm_records:
        print("WARNING: No Varmaan adapter was loaded; skipping blind comparison against Base self-copy.")
    else:
        for i, b in enumerate(base_records):
            if i >= len(varm_records):
                break
            v = varm_records[i]
            gallery_items.append({
                "task_id": b["task_id"],
                "category": b["category"],
                "prompt": b["prompt"],
                "base_file": b["file"],
                "varmaan_file": v["file"],
                "base_score": b["score"],
                "varmaan_score": v["score"],
                "base_issues": b["issues"],
                "varmaan_issues": v["issues"],
                "base_truncated": bool(b.get("truncated", False)),
                "varmaan_truncated": bool(v.get("truncated", False)),
                "base_shot": Path(b["shots"][0]).name if b["shots"] else "",
                "varmaan_shot": Path(v["shots"][0]).name if v["shots"] else "",
            })

    gallery_html = build_blind_gallery_html(gallery_items, base_sum, varm_sum)
    (out_dir / "ui_arena_compare.html").write_text(gallery_html, encoding="utf-8")

    # Save report without raw HTML bloat
    clean_b = [{k: v for k, v in r.items() if k != "html"} for r in base_records]
    clean_v = [{k: v for k, v in r.items() if k != "html"} for r in varm_records]
    (out_dir / "ui_arena_report.json").write_text(json.dumps({
        "base_summary": base_sum,
        "varmaan_summary": varm_sum,
        "base_pages": clean_b,
        "varmaan_pages": clean_v,
    }, indent=2), encoding="utf-8")
    print(f"UI_ARENA_DONE base={base_sum} varmaan={varm_sum}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
