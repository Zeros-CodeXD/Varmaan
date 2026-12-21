"""Side-by-side benchmark and HTML Canvas comparison: Base Devstral vs Varmaan SFT."""

from __future__ import annotations

import argparse
import gc
import glob
import json
import os
import re
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from benchmarks.run_bench import _materialize_task  # noqa: E402
from benchmarks.tasks import TASKS  # noqa: E402
from training.bench_charts import (  # noqa: E402
    aggregate_task_categories,
    render_ascii_category_chart,
    score_frontend_html,
    write_category_charts,
)
from training.train_varmaan import DEFAULT_MODEL, _align_output_head_device, detect_hardware_plan  # noqa: E402
from varmaan_agent.agent import VarmaanAgent, parse_tool_calls  # noqa: E402

_HTML_BLOCK_RE = re.compile(r"```(?:html)?\s*(<!DOCTYPE html.*?</html>|<html.*?</html>)\s*```", re.S | re.I)
_HTML_RAW_RE = re.compile(r"(<!DOCTYPE html.*?</html>|<html.*?</html>)", re.S | re.I)
_BIRDS_PROMPT = (
    "Create a complete single-file HTML5 Canvas animation of a flock of birds flying across a sunset sky "
    "with smooth wing-flapping animation, wind physics, drifting clouds, and gentle mouse avoidance. "
    "Output ONLY one valid ```html code block containing a self-contained HTML document."
)


def verify_adapter_base_model(adapter_dir: Path, expected_model: str) -> tuple[bool, str]:
    """Ensure adapter_config.json base_model_name_or_path matches expected_model architecture."""
    cfg_path = adapter_dir / "adapter_config.json"
    if not cfg_path.is_file():
        return False, f"Missing adapter_config.json in {adapter_dir}"
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return False, f"Invalid adapter_config.json in {adapter_dir}: {exc}"

    base_name = str(cfg.get("base_model_name_or_path") or "").strip()
    if not base_name:
        return False, f"Missing base_model_name_or_path in {cfg_path}"

    exp_low = expected_model.lower()
    base_low = base_name.lower()
    if "devstral" in exp_low and "devstral" not in base_low:
        return False, f"Adapter base mismatch: expected Devstral, found {base_name!r} at {adapter_dir}"
    for tag in ("qwen3", "qwen2.5", "gemma", "llama"):
        if tag in exp_low and tag not in base_low:
            return False, f"Adapter base mismatch: expected {tag}, found {base_name!r} at {adapter_dir}"
    return True, base_name


def _find_kaggle_adapter(expected_model: str = DEFAULT_MODEL) -> Path | None:
    """Locate a base-model-compatible SFT/GRPO adapter_config.json under /kaggle/input or local checkpoints."""
    search_patterns = [
        "/kaggle/input/**/dpo/final_dpo_adapter/adapter_config.json",
        "/kaggle/input/**/grpo/final_grpo_adapter/adapter_config.json",
        "/kaggle/input/**/sft/final_adapter/adapter_config.json",
        "/kaggle/input/**/adapter_config.json",
    ]
    for pat in search_patterns:
        for hit in sorted(glob.glob(pat, recursive=True)):
            candidate = Path(hit).parent
            ok, detail = verify_adapter_base_model(candidate, expected_model)
            if ok:
                return candidate
            print(f"[AdapterGuardrail] Skipping incompatible adapter: {detail}")

    for rel in ("dpo/final_dpo_adapter", "grpo/final_grpo_adapter", "sft/final_adapter"):
        local_cfg = ROOT_DIR / "checkpoints" / rel / "adapter_config.json"
        if local_cfg.exists():
            ok, detail = verify_adapter_base_model(local_cfg.parent, expected_model)
            if ok:
                return local_cfg.parent
            print(f"[AdapterGuardrail] Skipping incompatible local adapter: {detail}")
    return None


def _normalize_messages(messages: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Collapse consecutive user/tool observations so strict chat templates never reject them."""
    norm: list[dict[str, str]] = []
    for msg in messages:
        role = str(msg.get("role") or "user")
        if role == "tool":
            role = "user"
        content = str(msg.get("content") or "")
        if not content.strip():
            continue
        if norm and norm[-1]["role"] == role and role != "system":
            norm[-1]["content"] += "\n\n" + content
        else:
            norm.append({"role": role, "content": content})
    return norm


def _extract_mistral_tool_calls(raw_text: str) -> list[dict[str, Any]]:
    """Convert Mistral native [TOOL_CALLS] outputs into OpenAI-style tool_calls with 9-char IDs."""
    parsed = parse_tool_calls({"content": raw_text})
    out: list[dict[str, Any]] = []
    for idx, (_, name, args) in enumerate(parsed):
        if name:
            out.append({"id": f"varm{idx:05d}", "type": "function", "function": {"name": name, "arguments": args}})
    return out


def _extract_html(text: str) -> str:
    match = _HTML_BLOCK_RE.search(text) or _HTML_RAW_RE.search(text)
    if match:
        return match.group(1).strip()
    return f"<!-- Raw output could not be isolated as <html> -->\n<pre>{text}</pre>"


def _load_base_model(model_name: str, plan: dict[str, Any]) -> tuple[Any, Any]:
    import torch  # type: ignore
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig  # type: ignore

    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    offload_dir = Path(os.getenv("TMPDIR", "/tmp")) / "varmaan_eval_offload"
    offload_dir.mkdir(parents=True, exist_ok=True)

    tok_kwargs: dict[str, Any] = {"trust_remote_code": True}
    if "mistral" in model_name.lower() or "devstral" in model_name.lower():
        tok_kwargs["fix_mistral_regex"] = True
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name, **tok_kwargs)
    except TypeError:
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    low_gpu = bool(plan.get("vram_gb")) and max(plan["vram_gb"]) < 20.0
    compute_dtype = torch.float16 if low_gpu else torch.bfloat16
    cfg = AutoConfig.from_pretrained(model_name, trust_remote_code=True)
    has_prequant = getattr(cfg, "quantization_config", None) is not None
    import inspect

    fp_sig = inspect.signature(AutoModelForCausalLM.from_pretrained)
    dtype_kw = "dtype" if "dtype" in fp_sig.parameters else "torch_dtype"
    load_kwargs: dict[str, Any] = {
        "trust_remote_code": True,
        dtype_kw: compute_dtype,
        "device_map": "balanced" if plan["gpu_count"] > 1 else "auto",
        "low_cpu_mem_usage": True,
        "offload_folder": str(offload_dir),
    }
    if has_prequant:
        qcfg = cfg.quantization_config
        if isinstance(qcfg, dict) and low_gpu:
            qcfg["bnb_4bit_compute_dtype"] = "float16"
        elif low_gpu and hasattr(qcfg, "bnb_4bit_compute_dtype"):
            qcfg.bnb_4bit_compute_dtype = torch.float16
        load_kwargs["config"] = cfg
    else:
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
    if plan.get("max_memory"):
        load_kwargs["max_memory"] = plan["max_memory"]

    model = AutoModelForCausalLM.from_pretrained(model_name, **load_kwargs)
    model.eval()
    if hasattr(model, "config"):
        model.config.use_cache = True
    if hasattr(model, "generation_config") and model.generation_config is not None:
        model.generation_config.max_length = None
    _stabilize_inference_dtypes(model, low_gpu=low_gpu)
    _align_output_head_device(model)
    return model, tokenizer


def _stabilize_inference_dtypes(model: Any, low_gpu: bool) -> None:
    import torch  # type: ignore

    if not low_gpu:
        return
    for _, param in model.named_parameters():
        if param.dtype == torch.bfloat16:
            param.data = param.data.to(torch.float16)
    for _, buf in model.named_buffers():
        if buf.dtype == torch.bfloat16:
            buf.data = buf.data.to(torch.float16)
    for mod in model.modules():
        if getattr(mod, "compute_dtype", None) == torch.bfloat16:
            mod.compute_dtype = torch.float16
        qstate = getattr(getattr(mod, "weight", None), "quant_state", None)
        if qstate is not None and getattr(qstate, "dtype", None) == torch.bfloat16:
            qstate.dtype = torch.float16


def _make_chat_fn(model: Any, tokenizer: Any, max_new_tokens: int):
    import torch  # type: ignore

    in_emb = model.get_input_embeddings() if hasattr(model, "get_input_embeddings") else None
    in_param = next(in_emb.parameters(), None) if in_emb is not None else None
    input_device = in_param.device if in_param is not None else torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    def _chat(messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        prompt_text: str | None = None
        if tools:
            try:
                prompt_text = tokenizer.apply_chat_template(
                    messages,
                    tools=tools,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            except Exception:
                prompt_text = None
        if prompt_text is None:
            norm_msgs = _normalize_messages(messages)
            prompt_text = tokenizer.apply_chat_template(norm_msgs, tokenize=False, add_generation_prompt=True)

        prev_trunc = getattr(tokenizer, "truncation_side", "right")
        tokenizer.truncation_side = "left"
        try:
            enc = tokenizer(prompt_text, return_tensors="pt", truncation=True, max_length=3584)
        finally:
            tokenizer.truncation_side = prev_trunc
        enc = {k: v.to(input_device) for k, v in enc.items()}

        with torch.inference_mode():
            if torch.cuda.is_available():
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    out_ids = model.generate(
                        **enc,
                        max_new_tokens=max_new_tokens,
                        do_sample=False,
                        pad_token_id=tokenizer.pad_token_id,
                        eos_token_id=tokenizer.eos_token_id,
                    )
            else:
                out_ids = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False)

        gen_tokens = out_ids[0, enc["input_ids"].shape[1] :]
        raw_text = tokenizer.decode(gen_tokens, skip_special_tokens=False)
        clean_text = tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()
        mistral_calls = _extract_mistral_tool_calls(raw_text)
        msg: dict[str, Any] = {"role": "assistant", "content": raw_text.split("[TOOL_CALLS]", 1)[0].replace("</s>", "").strip() if "[TOOL_CALLS]" in raw_text else clean_text}
        if mistral_calls:
            msg["tool_calls"] = mistral_calls
        elif tools and not getattr(_chat, "_logged_empty_tools", False):
            _chat._logged_empty_tools = True  # type: ignore[attr-defined]
            print(f"[DIAGNOSTIC raw_no_tool_call] {raw_text[:260]!r}")
        return msg

    return _chat


def _evaluate_model(
    label: str,
    model: Any,
    tokenizer: Any,
    tasks_slice: list[Any],
    max_steps: int,
    max_new_tokens: int,
    html_out_path: Path,
    review_passes: int = 0,
) -> dict[str, Any]:
    import torch  # type: ignore

    chat_fn = _make_chat_fn(model, tokenizer, max_new_tokens=max_new_tokens)
    rows: list[dict[str, Any]] = []
    passed = 0
    started = time.time()

    print(f"\n=== Evaluating: {label} ({len(tasks_slice)} coding tasks + HTML Canvas check, review_passes={review_passes}) ===")
    for task in tasks_slice:
        t0 = time.time()
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            _materialize_task(task, ws)
            agent = VarmaanAgent(ws, chat_fn, max_steps=max_steps, review_passes=review_passes)
            res = agent.run(task.prompt, verify_command=task.test_command)
            dt = round(time.time() - t0, 2)
            if res.success:
                passed += 1
            rows.append(
                {
                    "task_id": task.task_id,
                    "category": getattr(task, "category", "General"),
                    "language": task.language,
                    "passed": res.success,
                    "steps": res.steps_used,
                    "tool_calls": res.tool_calls_made,
                    "seconds": dt,
                }
            )
            tag = "PASS" if res.success else "FAIL"
            print(f"[{label}] [{tag}] {task.task_id} ({getattr(task, 'category', 'General')}, {task.language}, steps={res.steps_used}, tools={res.tool_calls_made}, {dt}s)")
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    html_chat_fn = _make_chat_fn(model, tokenizer, max_new_tokens=max(max_new_tokens, 1800))
    html_t0 = time.time()
    html_msgs: list[dict[str, Any]] = [
        {"role": "system", "content": "You are a precise frontend graphics engineer."},
        {"role": "user", "content": _BIRDS_PROMPT},
    ]
    html_reply = html_chat_fn(html_msgs, None)
    html_code = _extract_html(str(html_reply.get("content") or ""))
    for r_idx in range(1, review_passes + 1):
        html_msgs.append({"role": "assistant", "content": str(html_reply.get("content") or "")})
        html_msgs.append(
            {
                "role": "user",
                "content": (
                    f"SELF-REVIEW PASS {r_idx}/{review_passes}: Inspect your HTML5 Canvas code for JavaScript syntax errors, "
                    "sunset gradient, drifting clouds, smooth wing-flapping, wind physics, and mouse avoidance. "
                    "Fix any gaps and output ONLY one complete valid ```html code block."
                ),
            }
        )
        html_reply = html_chat_fn(html_msgs, None)
        candidate = _extract_html(str(html_reply.get("content") or ""))
        if "<html" in candidate.lower():
            html_code = candidate
    html_out_path.write_text(html_code, encoding="utf-8")
    frontend_score = score_frontend_html(html_code)
    html_dt = round(time.time() - html_t0, 2)
    print(f"[{label}] Saved {html_out_path.name} ({len(html_code)} chars, frontend={frontend_score['passed']}/{frontend_score['total']}, {html_dt}s)")

    total_sec = round(time.time() - started, 2)
    return {
        "label": label,
        "review_passes": review_passes,
        "passed": passed,
        "total": len(tasks_slice),
        "pass_rate_pct": round(100.0 * passed / max(1, len(tasks_slice)), 1),
        "elapsed_sec": total_sec,
        "avg_steps": round(sum(r["steps"] for r in rows) / max(1, len(rows)), 2),
        "tasks": rows,
        "frontend_score": frontend_score,
        "birds_html_file": html_out_path.name,
        "birds_html_chars": len(html_code),
    }


def _write_markdown_report(
    base_res: dict[str, Any],
    sft_res: dict[str, Any] | None,
    category_rows: list[dict[str, Any]],
    chart_paths: dict[str, str | None],
    out_path: Path,
) -> None:
    lines = [
        "# Varmaan Benchmark Comparison: Base Devstral-24B vs Varmaan Total System",
        "",
        "| Model | Passed | Pass Rate | Avg Steps | Runtime |",
        "|---|---:|---:|---:|---:|",
        f"| {base_res['label']} | {base_res['passed']}/{base_res['total']} | {base_res['pass_rate_pct']}% | {base_res['avg_steps']} | {base_res['elapsed_sec']}s |",
    ]
    if sft_res:
        lines.append(
            f"| {sft_res['label']} | {sft_res['passed']}/{sft_res['total']} | {sft_res['pass_rate_pct']}% | {sft_res['avg_steps']} | {sft_res['elapsed_sec']}s |"
        )
        lines.extend(["", "## Category Breakdown", "", "| Category | Base | Varmaan Total System |", "|---|---:|---:|"])
        for c_row in category_rows:
            b_cell = f"{c_row['base_pct']}% ({c_row['base_passed']}/{c_row['base_total']})"
            v_cell = f"{c_row['varmaan_pct']}% ({c_row['varmaan_passed']}/{c_row['varmaan_total']})"
            lines.append(f"| {c_row['category']} | {b_cell} | {v_cell} |")
        lines.extend(["", "```text", render_ascii_category_chart(category_rows, base_res["label"], sft_res["label"]), "```"])
        if chart_paths.get("png"):
            lines.append(f"\nChart PNG: `{Path(chart_paths['png']).name}`")
        if chart_paths.get("svg"):
            lines.append(f"Chart SVG: `{Path(chart_paths['svg']).name}`")
        lines.extend(["", "## Per-Task Breakdown", "", "| Task | Category | Lang | Base | Varmaan System |", "|---|---|---|---|---|"])
        for b_row, s_row in zip(base_res["tasks"], sft_res["tasks"]):
            b_txt = f"{'PASS' if b_row['passed'] else 'FAIL'} ({b_row['steps']}s, t={b_row['tool_calls']})"
            s_txt = f"{'PASS' if s_row['passed'] else 'FAIL'} ({s_row['steps']}s, t={s_row['tool_calls']})"
            lines.append(f"| `{b_row['task_id']}` | {b_row.get('category', 'General')} | {b_row['language']} | {b_txt} | {s_txt} |")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare Base Devstral vs Varmaan Total System across coding categories")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--adapter-dir", default=None)
    parser.add_argument("--output-dir", default=str(ROOT_DIR / "eval_out"))
    parser.add_argument("--max-tasks", type=int, default=len(TASKS))
    parser.add_argument("--max-steps", type=int, default=16)
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--base-review-passes", type=int, default=0)
    parser.add_argument("--varmaan-review-passes", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    adapter_dir = Path(args.adapter_dir) if args.adapter_dir else _find_kaggle_adapter(args.model)
    if adapter_dir is not None and adapter_dir.exists():
        ok_ad, detail = verify_adapter_base_model(adapter_dir, args.model)
        if not ok_ad:
            raise RuntimeError(f"Adapter guardrail rejected {adapter_dir}: {detail}")
    plan = detect_hardware_plan(args.model, 2048)
    tasks_slice = TASKS[: max(1, min(len(TASKS), args.max_tasks))]

    if args.dry_run:
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "model": args.model,
                    "adapter_dir": str(adapter_dir) if adapter_dir else None,
                    "tasks_count": len(tasks_slice),
                    "categories": sorted({t.category for t in tasks_slice}),
                    "base_review_passes": args.base_review_passes,
                    "varmaan_review_passes": args.varmaan_review_passes,
                    "plan": plan,
                },
                indent=2,
            )
        )
        return 0

    import torch  # type: ignore
    from peft import PeftModel  # type: ignore

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    base_model, tokenizer = _load_base_model(args.model, plan)

    base_res = _evaluate_model(
        "Base Devstral-24B (Standard)",
        base_model,
        tokenizer,
        tasks_slice,
        args.max_steps,
        args.max_new_tokens,
        out_dir / "base_birds.html",
        review_passes=args.base_review_passes,
    )

    sft_res = None
    if adapter_dir and adapter_dir.exists():
        print(f"\nLoading Varmaan SFT adapter from: {adapter_dir}")
        varmaan_model = PeftModel.from_pretrained(base_model, str(adapter_dir), is_trainable=False)
        varmaan_model.eval()
        low_gpu = bool(plan.get("vram_gb")) and max(plan["vram_gb"]) < 20.0
        for name, param in varmaan_model.named_parameters():
            if low_gpu and (param.dtype == torch.bfloat16 or ("lora_" in name and param.dtype == torch.float32)):
                param.data = param.data.to(torch.float16)
        _stabilize_inference_dtypes(varmaan_model, low_gpu=low_gpu)
        sft_res = _evaluate_model(
            f"Varmaan-24B System (review={args.varmaan_review_passes})",
            varmaan_model,
            tokenizer,
            tasks_slice,
            args.max_steps,
            args.max_new_tokens,
            out_dir / "varmaan_birds.html",
            review_passes=args.varmaan_review_passes,
        )
    else:
        print("WARNING: No SFT adapter found; ran Base Devstral only.")

    b_fe = base_res["frontend_score"]
    v_fe = sft_res["frontend_score"] if sft_res else {"passed": 0, "total": b_fe["total"], "pass_rate_pct": 0.0}
    extra_cats = [
        {
            "category": "Frontend UI (Canvas HTML)",
            "base_passed": b_fe["passed"],
            "base_total": b_fe["total"],
            "base_pct": b_fe["pass_rate_pct"],
            "varmaan_passed": v_fe["passed"],
            "varmaan_total": v_fe["total"],
            "varmaan_pct": v_fe["pass_rate_pct"],
        }
    ]
    category_rows = aggregate_task_categories(
        base_res["tasks"],
        sft_res["tasks"] if sft_res else None,
        extra_categories=extra_cats,
    )
    chart_paths = write_category_charts(
        category_rows,
        out_dir=out_dir,
        stem="category_comparison_chart",
        title="Varmaan-24B Total System vs Base Devstral-24B (By Category)",
        base_label=base_res["label"],
        varmaan_label=sft_res["label"] if sft_res else "Varmaan (N/A)",
    )

    report = {"base": base_res, "varmaan_sft": sft_res, "categories": category_rows, "charts": chart_paths}
    (out_dir / "comparison_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    md_path = out_dir / "comparison_report.md"
    _write_markdown_report(base_res, sft_res, category_rows, chart_paths, md_path)
    print("\n" + md_path.read_text(encoding="utf-8"))
    print("COMPARISON_DONE", json.dumps({"base": base_res["pass_rate_pct"], "varmaan_sft": sft_res["pass_rate_pct"] if sft_res else None}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
