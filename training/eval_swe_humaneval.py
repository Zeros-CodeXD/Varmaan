"""Independent benchmark: HumanEval + preflight-verified pure-Python SWE-bench Lite (Base vs Varmaan v13)."""

from __future__ import annotations

import argparse
import gc
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from training.bench_charts import render_ascii_category_chart, write_category_charts  # noqa: E402
from training.eval_compare import (  # noqa: E402
    _extract_mistral_tool_calls,
    _find_kaggle_adapter,
    _load_base_model,
    _normalize_messages,
    _stabilize_inference_dtypes,
    verify_adapter_base_model,
)
from training.train_varmaan import DEFAULT_MODEL, detect_hardware_plan  # noqa: E402
from varmaan_agent.agent import VarmaanAgent  # noqa: E402
from varmaan_agent.tools import TOOL_DEFINITIONS  # noqa: E402

_PY_BLOCK_RE = re.compile(r"```(?:python|py)?\s*(.*?)```", re.S | re.I)
_PATCH_FILE_RE = re.compile(r"^\+\+\+\s+b/(.+)$", re.M)
_PURE_PY_REPOS = ("psf/requests", "pallets/flask", "pytest-dev/pytest", "sympy/sympy")


def _extract_python_code(text: str) -> str:
    match = _PY_BLOCK_RE.search(text)
    return (match.group(1) if match else text).strip()


def _grade_humaneval_sample(prompt: str, completion: str, test_code: str, entry_point: str) -> bool:
    code = _extract_python_code(completion)
    if f"def {entry_point}" in code:
        prefix_end = prompt.find(f"def {entry_point}")
        header = prompt[:prefix_end] if prefix_end > 0 else ""
        full_src = header + code
    else:
        indented = "\n".join(("    " + ln if ln.strip() and not ln.startswith((" ", "\t")) else ln) for ln in code.splitlines())
        full_src = prompt + indented

    script = f"{full_src}\n\n{test_code}\n\ncheck({entry_point})\n"
    with tempfile.TemporaryDirectory() as tmp:
        test_file = Path(tmp) / "run_eval.py"
        test_file.write_text(script, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, str(test_file)],
                cwd=tmp,
                capture_output=True,
                text=True,
                timeout=8,
            )
            return proc.returncode == 0
        except subprocess.TimeoutExpired:
            return False


def _make_generation_fn(model: Any, tokenizer: Any, max_new_tokens: int, max_length: int = 3800, use_native_tools: bool = False):
    import torch  # type: ignore

    in_emb = model.get_input_embeddings() if hasattr(model, "get_input_embeddings") else None
    in_param = next(in_emb.parameters(), None) if in_emb is not None else None
    input_device = in_param.device if in_param is not None else torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    def _chat(messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        prompt_text: str | None = None
        if use_native_tools and tools:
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
            enc = tokenizer(prompt_text, return_tensors="pt", truncation=True, max_length=max_length)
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
        mistral_calls = _extract_mistral_tool_calls(raw_text) if use_native_tools else []
        content = raw_text.split("[TOOL_CALLS]", 1)[0].replace("</s>", "").strip() if ("[TOOL_CALLS]" in raw_text and use_native_tools) else clean_text
        msg: dict[str, Any] = {"role": "assistant", "content": content}
        if mistral_calls:
            msg["tool_calls"] = mistral_calls
        elif use_native_tools and tools and not getattr(_chat, "_logged_empty_tools", False):
            _chat._logged_empty_tools = True  # type: ignore[attr-defined]
            print(f"[DIAGNOSTIC raw_no_tool_call] {raw_text[:260]!r}")
        return msg

    return _chat


def _run_humaneval(
    label: str,
    model: Any,
    tokenizer: Any,
    rows: list[dict[str, Any]],
    review_passes: int = 0,
) -> dict[str, Any]:
    import torch  # type: ignore

    chat_fn = _make_generation_fn(model, tokenizer, max_new_tokens=1024, max_length=3072, use_native_tools=False)
    passed = 0
    details: list[dict[str, Any]] = []
    started = time.time()
    print(f"\n=== HumanEval ({len(rows)} tasks, review_passes={review_passes}): {label} ===")

    for row in rows:
        t0 = time.time()
        prompt_msg = (
            "Complete the Python function below. Output ONLY one valid ```python code block "
            "containing the complete working implementation (keep the signature and imports).\n\n"
            f"```python\n{row['prompt']}```"
        )
        msgs: list[dict[str, Any]] = [
            {"role": "system", "content": "You are a precise Python software engineer."},
            {"role": "user", "content": prompt_msg},
        ]
        reply = chat_fn(msgs, None)
        for r_idx in range(1, review_passes + 1):
            msgs.append({"role": "assistant", "content": str(reply.get("content") or "")})
            msgs.append(
                {
                    "role": "user",
                    "content": (
                        f"VARMAAN SELF-REVIEW PASS {r_idx}/{review_passes}: Double-check your Python function "
                        "for edge cases (empty inputs, negative numbers, floating-point precision, off-by-one bounds, "
                        "and time complexity). Output ONLY one complete corrected ```python code block."
                    ),
                }
            )
            reply = chat_fn(msgs, None)
        ok = _grade_humaneval_sample(row["prompt"], str(reply.get("content") or ""), row["test"], row["entry_point"])
        if ok:
            passed += 1
        dt = round(time.time() - t0, 2)
        details.append({"task_id": row["task_id"], "passed": ok, "seconds": dt})
        print(f"[HumanEval][{label}] [{'PASS' if ok else 'FAIL'}] {row['task_id']} ({dt}s)")
        if len(details) % 10 == 0:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    elapsed = round(time.time() - started, 2)
    pct = round(100.0 * passed / max(1, len(rows)), 1)
    print(f"HUMANEVAL_SCORE label={label} passed={passed}/{len(rows)} ({pct}%) elapsed={elapsed}s")
    return {"label": label, "review_passes": review_passes, "passed": passed, "total": len(rows), "pass_rate_pct": pct, "elapsed_sec": elapsed, "tasks": details}


def _git(cmd: list[str], cwd: Path, input_text: str | None = None, timeout: int = 180) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["GIT_TERMINAL_PROMPT"] = "0"
    return subprocess.run(["git", *cmd], cwd=str(cwd), env=env, input=input_text, capture_output=True, text=True, timeout=timeout)


def _ensure_repo_clone(repo: str, cache_root: Path) -> Path:
    dest = cache_root / repo.replace("/", "__")
    if (dest / ".git").exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["GIT_TERMINAL_PROMPT"] = "0"
    proc = subprocess.run(
        ["git", "clone", "--filter=blob:none", "--no-checkout", "--quiet", f"https://github.com/{repo}.git", str(dest)],
        env=env,
        capture_output=True,
        text=True,
        timeout=240,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"git clone failed for {repo}: {proc.stderr[:300]}")
    return dest


def _resolve_swe_python() -> str:
    """Prefer Python 3.10/3.11 if available on host for legacy SWE-bench repos blocked on 3.13 (cgi)."""
    if sys.version_info < (3, 13):
        return sys.executable
    for candidate in ("python3.11", "python3.10"):
        found = shutil.which(candidate)
        if found:
            return found
    for conda_py in sorted(Path("/opt/conda/envs").glob("*/bin/python")) if Path("/opt/conda/envs").exists() else []:
        try:
            ver = subprocess.run([str(conda_py), "-c", "import sys;print(sys.version_info[:2])"], capture_output=True, text=True, timeout=5)
            if "(3, 10)" in ver.stdout or "(3, 11)" in ver.stdout:
                return str(conda_py)
        except Exception:
            continue
    return sys.executable


def _extract_test_command(row: dict[str, Any]) -> tuple[list[str], str] | None:
    test_files = [f for f in _PATCH_FILE_RE.findall(row.get("test_patch") or "") if f.endswith(".py")]
    raw_f2p = row.get("FAIL_TO_PASS") or "[]"
    try:
        f2p = json.loads(raw_f2p) if isinstance(raw_f2p, str) else list(raw_f2p)
    except json.JSONDecodeError:
        return None
    if not test_files or not f2p:
        return None
    clean_names = [re.sub(r"\[.*\]$", "", str(t)).split("::")[-1] for t in f2p if str(t).strip()]
    unique_names = list(dict.fromkeys(clean_names))[:6]
    if not unique_names:
        return None
    k_expr = " or ".join(unique_names)
    files_arg = " ".join(test_files[:4])
    py_bin = _resolve_swe_python()
    return test_files, f'{py_bin} -m pytest {files_arg} -k "{k_expr}" -q --tb=short'


def _run_swe_pytest(ws: Path, cmd: str, timeout: int = 60) -> tuple[bool, str]:
    env = os.environ.copy()
    py_paths = [str(ws / "src")] if (ws / "src").is_dir() else []
    py_paths.append(str(ws))
    env["PYTHONPATH"] = os.pathsep.join(py_paths)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    try:
        proc = subprocess.run(cmd, cwd=str(ws), shell=True, env=env, capture_output=True, text=True, timeout=timeout)
        return proc.returncode == 0, (proc.stdout + "\n" + proc.stderr).strip()
    except subprocess.TimeoutExpired:
        return False, f"Timed out after {timeout}s"


def _checkout_worktree(repo_dir: Path, commit: str, ws_dir: Path) -> None:
    _git(["fetch", "--quiet", "origin", commit], cwd=repo_dir)
    proc = _git(["worktree", "add", "--detach", str(ws_dir), commit], cwd=repo_dir)
    if proc.returncode != 0:
        raise RuntimeError(f"git worktree failed for {commit}: {proc.stderr[:250]}")


def _cleanup_worktree(repo_dir: Path, ws_dir: Path) -> None:
    _git(["worktree", "remove", "--force", str(ws_dir)], cwd=repo_dir)
    shutil.rmtree(ws_dir, ignore_errors=True)


def _preflight_swe_tasks(swe_rows: list[dict[str, Any]], target_count: int, cache_root: Path) -> list[dict[str, Any]]:
    """Select pure-Python SWE-bench Lite tasks whose gold patch flips FAIL_TO_PASS locally without Docker."""
    buckets = [
        sorted([r for r in swe_rows if r.get("repo") == repo], key=lambda r: str(r.get("created_at") or ""), reverse=True)
        for repo in _PURE_PY_REPOS
    ]
    ordered: list[dict[str, Any]] = []
    idx = 0
    while len(ordered) < 45 and any(idx < len(b) for b in buckets):
        for b in buckets:
            if idx < len(b) and len(ordered) < 45:
                ordered.append(b[idx])
        idx += 1

    verified: list[dict[str, Any]] = []
    print(f"\n=== Preflight-checking up to {target_count} pure-Python SWE-bench Lite tasks (no Docker) ===")
    for row in ordered:
        if len(verified) >= target_count:
            break
        extracted = _extract_test_command(row)
        if not extracted:
            continue
        test_files, pytest_cmd = extracted
        iid = row["instance_id"]
        try:
            repo_dir = _ensure_repo_clone(row["repo"], cache_root)
        except Exception as exc:
            print(f"[Preflight] SKIP {iid}: clone error: {exc}")
            continue

        ws = Path(tempfile.mkdtemp(prefix=f"swe_pre_{iid}_"))
        shutil.rmtree(ws, ignore_errors=True)
        try:
            _checkout_worktree(repo_dir, row["base_commit"], ws)
            if _git(["apply", "-"], cwd=ws, input_text=row["test_patch"]).returncode != 0:
                print(f"[Preflight] SKIP {iid}: test_patch apply failed")
                continue
            pre_ok, _ = _run_swe_pytest(ws, pytest_cmd, timeout=45)
            if pre_ok:
                print(f"[Preflight] SKIP {iid}: FAIL_TO_PASS already passed before fix")
                continue
            if _git(["apply", "-"], cwd=ws, input_text=row["patch"]).returncode != 0:
                print(f"[Preflight] SKIP {iid}: gold patch apply failed")
                continue
            post_ok, post_out = _run_swe_pytest(ws, pytest_cmd, timeout=60)
            if not post_ok:
                print(f"[Preflight] SKIP {iid}: gold patch did not pass pytest ({post_out.splitlines()[-1:]})")
                continue
            item = dict(row)
            item["_test_files"] = test_files
            item["_pytest_cmd"] = pytest_cmd
            item["_repo_dir"] = str(repo_dir)
            verified.append(item)
            print(f"[Preflight] READY ({len(verified)}/{target_count}): {iid}")
        finally:
            _cleanup_worktree(repo_dir, ws)
    return verified


def _run_swe_eval(
    label: str,
    model: Any,
    tokenizer: Any,
    verified_tasks: list[dict[str, Any]],
    use_native_tools: bool,
    max_steps: int,
    review_passes: int = 0,
) -> dict[str, Any]:
    import torch  # type: ignore

    chat_fn = _make_generation_fn(model, tokenizer, max_new_tokens=2048, max_length=3800, use_native_tools=use_native_tools)
    passed = 0
    rows_out: list[dict[str, Any]] = []
    started = time.time()
    print(f"\n=== SWE-bench Lite Subset ({len(verified_tasks)} tasks): {label} (native_tools={use_native_tools}, review_passes={review_passes}) ===")

    for row in verified_tasks:
        t0 = time.time()
        iid = row["instance_id"]
        repo_dir = Path(row["_repo_dir"])
        ws = Path(tempfile.mkdtemp(prefix=f"swe_eval_{iid}_"))
        shutil.rmtree(ws, ignore_errors=True)
        ok = False
        steps = 0
        tools_used = 0
        try:
            _checkout_worktree(repo_dir, row["base_commit"], ws)
            task_prompt = (
                f"Solve this real GitHub issue in repository `{row['repo']}`.\n"
                "Find the relevant module with search_code/read_file, fix the root cause using patch_file, "
                "and test your change with run_command (using `python -m pytest ...`). Do NOT skip verification.\n\n"
                f"ISSUE DESCRIPTION:\n{str(row['problem_statement'])[:3200]}"
            )
            agent = VarmaanAgent(ws, chat_fn, max_steps=max_steps, review_passes=review_passes)
            res = agent.run(task_prompt, verify_command=None)
            steps = res.steps_used
            tools_used = res.tool_calls_made

            diff_proc = _git(["diff", "--name-only"], cwd=ws)
            edited = [ln.strip() for ln in diff_proc.stdout.splitlines() if ln.strip()]
            if edited:
                # Reset any edits to test files before applying hidden SWE-bench test_patch.
                for tf in row["_test_files"]:
                    _git(["checkout", "--", tf], cwd=ws)
                if _git(["apply", "-"], cwd=ws, input_text=row["test_patch"]).returncode == 0:
                    ok, _ = _run_swe_pytest(ws, row["_pytest_cmd"], timeout=60)
        finally:
            _cleanup_worktree(repo_dir, ws)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        if ok:
            passed += 1
        dt = round(time.time() - t0, 2)
        rows_out.append({"instance_id": iid, "passed": ok, "steps": steps, "tool_calls": tools_used, "seconds": dt})
        print(f"[SWE-Lite][{label}] [{'PASS' if ok else 'FAIL'}] {iid} (steps={steps}, tools={tools_used}, {dt}s)")

    elapsed = round(time.time() - started, 2)
    pct = round(100.0 * passed / max(1, len(verified_tasks)), 1)
    print(f"SWE_LITE_SCORE label={label} passed={passed}/{len(verified_tasks)} ({pct}%) elapsed={elapsed}s")
    return {"label": label, "passed": passed, "total": len(verified_tasks), "pass_rate_pct": pct, "elapsed_sec": elapsed, "tasks": rows_out}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Independent HumanEval + SWE-bench Lite comparison")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--adapter-dir", default=None)
    parser.add_argument("--output-dir", default=str(ROOT_DIR / "eval_swe_out"))
    parser.add_argument("--humaneval-count", type=int, default=40)
    parser.add_argument("--swe-count", type=int, default=10)
    parser.add_argument("--max-steps", type=int, default=16)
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

    if args.dry_run:
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "model": args.model,
                    "adapter_dir": str(adapter_dir) if adapter_dir else None,
                    "humaneval_count": args.humaneval_count,
                    "swe_count": args.swe_count,
                    "base_review_passes": args.base_review_passes,
                    "varmaan_review_passes": args.varmaan_review_passes,
                    "pure_py_repos": list(_PURE_PY_REPOS),
                    "plan": plan,
                },
                indent=2,
            )
        )
        return 0

    import torch  # type: ignore
    from datasets import load_dataset  # type: ignore
    from peft import PeftModel  # type: ignore

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_root = Path(os.getenv("TMPDIR", "/tmp")) / "swe_repo_cache"

    he_ds = load_dataset("openai/openai_humaneval", split="test")
    he_rows = [dict(he_ds[i]) for i in range(min(args.humaneval_count, len(he_ds)))]

    swe_ds = load_dataset("princeton-nlp/SWE-bench_Lite", split="test")
    swe_all = [dict(r) for r in swe_ds]
    verified_swe = _preflight_swe_tasks(swe_all, args.swe_count, cache_root)

    base_model, tokenizer = _load_base_model(args.model, plan)

    base_label = "Base Devstral-24B (Standard)"
    base_he = _run_humaneval(base_label, base_model, tokenizer, he_rows, review_passes=args.base_review_passes)
    base_swe = _run_swe_eval(base_label, base_model, tokenizer, verified_swe, use_native_tools=True, max_steps=args.max_steps, review_passes=args.base_review_passes)

    sft_he = None
    sft_swe = None
    sft_label = f"Varmaan-24B System (review={args.varmaan_review_passes})"
    if adapter_dir and adapter_dir.exists():
        print(f"\nLoading Varmaan SFT adapter from: {adapter_dir}")
        varmaan_model = PeftModel.from_pretrained(base_model, str(adapter_dir), is_trainable=False)
        varmaan_model.eval()
        low_gpu = bool(plan.get("vram_gb")) and max(plan["vram_gb"]) < 20.0
        for name, param in varmaan_model.named_parameters():
            if low_gpu and (param.dtype == torch.bfloat16 or ("lora_" in name and param.dtype == torch.float32)):
                param.data = param.data.to(torch.float16)
        _stabilize_inference_dtypes(varmaan_model, low_gpu=low_gpu)

        sft_he = _run_humaneval(sft_label, varmaan_model, tokenizer, he_rows, review_passes=args.varmaan_review_passes)
        sft_swe = _run_swe_eval(sft_label, varmaan_model, tokenizer, verified_swe, use_native_tools=True, max_steps=args.max_steps, review_passes=args.varmaan_review_passes)
    else:
        print("WARNING: No SFT adapter found; evaluated Base only.")

    cat_rows = [
        {
            "category": "Code Generation (HumanEval)",
            "base_passed": base_he["passed"],
            "base_total": base_he["total"],
            "base_pct": base_he["pass_rate_pct"],
            "varmaan_passed": sft_he["passed"] if sft_he else 0,
            "varmaan_total": sft_he["total"] if sft_he else base_he["total"],
            "varmaan_pct": sft_he["pass_rate_pct"] if sft_he else 0.0,
        },
        {
            "category": "Real Repo Repair (SWE-bench Lite)",
            "base_passed": base_swe["passed"],
            "base_total": base_swe["total"],
            "base_pct": base_swe["pass_rate_pct"],
            "varmaan_passed": sft_swe["passed"] if sft_swe else 0,
            "varmaan_total": sft_swe["total"] if sft_swe else base_swe["total"],
            "varmaan_pct": sft_swe["pass_rate_pct"] if sft_swe else 0.0,
        },
    ]
    chart_paths = write_category_charts(
        cat_rows,
        out_dir=out_dir,
        stem="swe_humaneval_chart",
        title="Varmaan-24B Total System vs Base Devstral-24B (HumanEval + SWE-bench Lite)",
        base_label=base_label,
        varmaan_label=sft_label if sft_he else "Varmaan (N/A)",
    )

    report = {
        "humaneval": {"base": base_he, "varmaan_sft": sft_he},
        "swe_bench_lite_subset": {"base": base_swe, "varmaan_sft": sft_swe},
        "categories": cat_rows,
        "charts": chart_paths,
    }
    (out_dir / "swe_humaneval_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    md_lines = [
        "# Independent Benchmark: Base Devstral-24B vs Varmaan Total System",
        "",
        "## 1. HumanEval (Python Code Generation)",
        "| Model | Passed | Pass Rate | Runtime |",
        "|---|---:|---:|---:|",
        f"| {base_he['label']} | {base_he['passed']}/{base_he['total']} | {base_he['pass_rate_pct']}% | {base_he['elapsed_sec']}s |",
    ]
    if sft_he:
        md_lines.append(f"| {sft_he['label']} | {sft_he['passed']}/{sft_he['total']} | {sft_he['pass_rate_pct']}% | {sft_he['elapsed_sec']}s |")
    md_lines.extend([
        "",
        "## 2. SWE-bench Lite Pure-Python Subset (Preflight-Verified, Native Tools)",
        "| Model | Passed | Pass Rate | Runtime |",
        "|---|---:|---:|---:|",
        f"| {base_swe['label']} | {base_swe['passed']}/{base_swe['total']} | {base_swe['pass_rate_pct']}% | {base_swe['elapsed_sec']}s |",
    ])
    if sft_swe:
        md_lines.append(f"| {sft_swe['label']} | {sft_swe['passed']}/{sft_swe['total']} | {sft_swe['pass_rate_pct']}% | {sft_swe['elapsed_sec']}s |")
    md_lines.extend(["", "```text", render_ascii_category_chart(cat_rows, base_label, sft_label), "```"])
    if chart_paths.get("png"):
        md_lines.append(f"Chart PNG: `{Path(chart_paths['png']).name}`")
    if chart_paths.get("svg"):
        md_lines.append(f"Chart SVG: `{Path(chart_paths['svg']).name}`")
    md_text = "\n".join(md_lines) + "\n"
    (out_dir / "swe_humaneval_report.md").write_text(md_text, encoding="utf-8")
    print("\n" + md_text)
    print("INDEPENDENT_BENCH_DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
