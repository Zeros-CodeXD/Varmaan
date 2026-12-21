"""Independent fast benchmark: HumanEval + MBPP+ (EvalPlus) + Uncontaminated Agent Suite (+ opt-in non-sympy SWE-bench Lite)."""

from __future__ import annotations

import argparse
import gc
import hashlib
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

from benchmarks.tasks import TASKS  # noqa: E402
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

_PY_BLOCK_RE = re.compile(r"```(?:python|py)?\s*(.*?)```", re.S | re.I)
_PATCH_FILE_RE = re.compile(r"^\+\+\+\s+b/(.+)$", re.M)
_DEFAULT_FAST_REPOS = ("psf/requests", "pallets/flask", "pytest-dev/pytest")
_ALL_PURE_PY_REPOS = ("psf/requests", "pallets/flask", "pytest-dev/pytest", "sympy/sympy")


def _extract_python_code(text: str) -> str:
    match = _PY_BLOCK_RE.search(text)
    return (match.group(1) if match else text).strip()


def _prompt_hash(text: str) -> str:
    norm = re.sub(r"\s+", " ", (text or "").strip().lower())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]


def _load_training_exclusions(train_jsonl: str | None) -> tuple[set[str], set[str]]:
    """Collect task_ids and user prompt hashes from training JSONL(s) to guarantee zero eval leakage."""
    ids: set[str] = set()
    hashes: set[str] = set()
    candidates: list[Path] = []
    if train_jsonl:
        candidates.append(Path(train_jsonl))
    else:
        default_local = ROOT_DIR / "data" / "varmaan_train.jsonl"
        if default_local.exists():
            candidates.append(default_local)
        kaggle_root = Path("/kaggle/input")
        if kaggle_root.exists():
            candidates.extend(sorted(kaggle_root.glob("**/varmaan_train.jsonl"))[:4])

    for path in candidates:
        if not path.is_file():
            continue
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(rec, dict):
                    continue
                tid = str(rec.get("task_id") or "").strip()
                if tid:
                    ids.add(tid)
                    ids.add(tid.lower())
                msgs = rec.get("messages") or []
                for m in msgs:
                    if isinstance(m, dict) and m.get("role") == "user":
                        hashes.add(_prompt_hash(str(m.get("content") or "")))
                        break
    return ids, hashes


def _filter_held_out(rows: list[dict[str, Any]], excluded_ids: set[str], excluded_hashes: set[str], prompt_key: str = "prompt") -> tuple[list[dict[str, Any]], int]:
    """Drop any eval row whose task_id or normalized prompt matches the training corpus."""
    kept: list[dict[str, Any]] = []
    skipped = 0
    for row in rows:
        tid = str(row.get("task_id") or row.get("instance_id") or "").strip()
        # Catch prefixed MBPP training IDs such as mbpp_test_602 vs 602 or Mbpp/602
        num_tail = re.search(r"(\d+)$", tid)
        alt_ids = {tid, tid.lower()}
        if num_tail and (tid.isdigit() or "mbpp" in tid.lower()):
            n = num_tail.group(1)
            alt_ids.update({f"mbpp_test_{n}", f"mbpp_train_{n}", f"mbpp_validation_{n}", f"mbpp_prompt_{n}", f"Mbpp/{n}", f"mbpp/{n}"})
        p_hash = _prompt_hash(str(row.get(prompt_key) or ""))
        if (alt_ids & excluded_ids) or (p_hash in excluded_hashes):
            skipped += 1
            continue
        kept.append(row)
    return kept, skipped


def _compute_paired_metrics(base_tasks: list[dict[str, Any]] | None, varmaan_tasks: list[dict[str, Any]] | None, id_key: str = "task_id") -> dict[str, Any]:
    """Compute exact paired flip matrix (Base FAIL -> Varmaan PASS vs regressions) on identical task IDs."""
    if not base_tasks or not varmaan_tasks:
        return {"paired_total": 0, "both_pass": 0, "both_fail": 0, "flipped_win": 0, "flipped_loss": 0, "net_gain": 0, "wins": [], "losses": []}
    b_map = {str(t.get(id_key)): bool(t.get("passed")) for t in base_tasks}
    v_map = {str(t.get(id_key)): bool(t.get("passed")) for t in varmaan_tasks}
    common = [k for k in b_map if k in v_map]
    both_pass = both_fail = 0
    wins: list[str] = []
    losses: list[str] = []
    for k in common:
        b_ok, v_ok = b_map[k], v_map[k]
        if b_ok and v_ok:
            both_pass += 1
        elif not b_ok and not v_ok:
            both_fail += 1
        elif not b_ok and v_ok:
            wins.append(k)
        else:
            losses.append(k)
    return {
        "paired_total": len(common),
        "both_pass": both_pass,
        "both_fail": both_fail,
        "flipped_win": len(wins),
        "flipped_loss": len(losses),
        "net_gain": len(wins) - len(losses),
        "wins": wins[:20],
        "losses": losses[:20],
    }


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


def _grade_mbpp_sample(completion: str, test_code: str, setup_code: str = "") -> tuple[bool, str]:
    code = _extract_python_code(completion)
    script = f"{setup_code}\n\n{code}\n\n{test_code}\n" if setup_code else f"{code}\n\n{test_code}\n"
    with tempfile.TemporaryDirectory() as tmp:
        test_file = Path(tmp) / "run_mbpp_eval.py"
        test_file.write_text(script, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, str(test_file)],
                cwd=tmp,
                capture_output=True,
                text=True,
                timeout=8,
            )
            if proc.returncode == 0:
                return True, ""
            err_lines = (proc.stderr or proc.stdout).strip().splitlines()
            return False, (err_lines[-1] if err_lines else f"exit={proc.returncode}")
        except subprocess.TimeoutExpired:
            return False, "timeout"


def _extract_mbpp_example_assertion(row: dict[str, Any], test_script: str) -> str:
    """Extract canonical example assertion (gives exact function name & signature format without leaking hidden tests)."""
    test_list = row.get("test_list") or []
    for item in test_list:
        s = str(item).strip()
        if s.startswith("assert "):
            return s
    return next((ln.strip() for ln in test_script.splitlines() if ln.strip().startswith("assert ")), "")


def _extract_mbpp_test_script(row: dict[str, Any]) -> str:
    """Build runnable assertion script from either EvalPlus mbppplus or sanitized MBPP rows."""
    imports = [str(x).strip() for x in (row.get("test_imports") or []) if str(x).strip()]
    raw_test = row.get("test")
    if isinstance(raw_test, str) and raw_test.strip():
        body = raw_test.strip()
        return ("\n".join(imports) + "\n\n" + body) if imports else body
    tests = [str(x).strip() for x in (row.get("test_list") or []) if str(x).strip()]
    return "\n".join(imports + tests)


def _load_mbpp_eval_rows(count: int) -> tuple[str, list[dict[str, Any]]]:
    """Load held-out EvalPlus MBPP+ (preferred strict edge-case suite) or sanitized MBPP fallback."""
    from datasets import load_dataset  # type: ignore

    if count <= 0:
        return "disabled", []
    try:
        ds = load_dataset("evalplus/mbppplus", split="test")
        rows = [dict(ds[i]) for i in range(min(count, len(ds)))]
        return "evalplus/mbppplus", rows
    except Exception as exc:
        print(f"[MBPP+] Could not load evalplus/mbppplus ({exc}); falling back to google-research-datasets/mbpp (sanitized/test).")
        ds = load_dataset("google-research-datasets/mbpp", "sanitized", split="test")
        rows = [dict(ds[i]) for i in range(min(count, len(ds)))]
        return "google-research-datasets/mbpp:sanitized", rows


def _make_generation_fn(model: Any, tokenizer: Any, max_new_tokens: int, max_length: int = 3800, use_native_tools: bool = False):
    import torch  # type: ignore

    in_emb = model.get_input_embeddings() if hasattr(model, "get_input_embeddings") else None
    in_param = next(in_emb.parameters(), None) if in_emb is not None else None
    input_device = in_param.device if in_param is not None else torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    stats = {"raw_no_tool_call_count": 0}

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
        elif use_native_tools and tools:
            stats["raw_no_tool_call_count"] += 1
            if stats["raw_no_tool_call_count"] == 1:
                print(f"[DIAGNOSTIC raw_no_tool_call] {raw_text[:260]!r}")
        return msg

    _chat.stats = stats  # type: ignore[attr-defined]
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


def _run_mbpp_plus(
    label: str,
    model: Any,
    tokenizer: Any,
    rows: list[dict[str, Any]],
    source_name: str,
    review_passes: int = 0,
) -> dict[str, Any]:
    import torch  # type: ignore

    if not rows:
        return {"label": label, "source": source_name, "passed": 0, "total": 0, "pass_rate_pct": 0.0, "elapsed_sec": 0.0, "tasks": []}

    chat_fn = _make_generation_fn(model, tokenizer, max_new_tokens=1024, max_length=3072, use_native_tools=False)
    passed = 0
    logged_first_fail = False
    details: list[dict[str, Any]] = []
    started = time.time()
    print(f"\n=== MBPP+ [{source_name}] ({len(rows)} tasks, review_passes={review_passes}): {label} ===")

    for row in rows:
        t0 = time.time()
        tid = str(row.get("task_id"))
        desc = str(row.get("prompt") or row.get("text") or "").strip()
        test_script = _extract_mbpp_test_script(row)
        setup_code = str(row.get("test_setup_code") or "").strip()
        first_assert = _extract_mbpp_example_assertion(row, test_script)
        hint = f"\nYour function must satisfy this example call (keep the EXACT function name and argument/return format):\n```python\n{first_assert}\n```" if first_assert else ""
        prompt_msg = (
            f"{desc}{hint}\n\n"
            "Output ONLY one valid ```python code block containing the complete working Python implementation."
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
                        f"VARMAAN SELF-REVIEW PASS {r_idx}/{review_passes}: Double-check edge cases "
                        "(empty inputs, duplicates, negative values, types, off-by-one bounds). "
                        "Output ONLY one complete corrected ```python code block."
                    ),
                }
            )
            reply = chat_fn(msgs, None)
        ok, err_msg = _grade_mbpp_sample(str(reply.get("content") or ""), test_script, setup_code=setup_code)
        if not ok and not logged_first_fail and err_msg:
            logged_first_fail = True
            print(f"[DIAGNOSTIC mbpp_first_fail] {tid}: {err_msg[:180]}")
        if ok:
            passed += 1
        dt = round(time.time() - t0, 2)
        details.append({"task_id": tid, "passed": ok, "seconds": dt})
        print(f"[MBPP+][{label}] [{'PASS' if ok else 'FAIL'}] {tid} ({dt}s)")
        if len(details) % 10 == 0:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    elapsed = round(time.time() - started, 2)
    pct = round(100.0 * passed / max(1, len(rows)), 1)
    print(f"MBPP_PLUS_SCORE label={label} passed={passed}/{len(rows)} ({pct}%) elapsed={elapsed}s")
    return {"label": label, "source": source_name, "passed": passed, "total": len(rows), "pass_rate_pct": pct, "elapsed_sec": elapsed, "tasks": details}


def _run_agent_suite(
    label: str,
    model: Any,
    tokenizer: Any,
    max_steps: int = 12,
    review_passes: int = 0,
) -> dict[str, Any]:
    """Run the uncontaminated 11-task multi-language/security/multi-file agent suite with reliability metrics."""
    import torch  # type: ignore

    chat_fn = _make_generation_fn(model, tokenizer, max_new_tokens=1536, max_length=3584, use_native_tools=True)
    passed = 0
    loop_hits = 0
    rows_out: list[dict[str, Any]] = []
    started = time.time()
    print(f"\n=== Uncontaminated Agent Suite ({len(TASKS)} tasks, max_steps={max_steps}): {label} ===")

    for task in TASKS:
        t0 = time.time()
        with tempfile.TemporaryDirectory(prefix=f"v_agent_{task.task_id}_") as tmp:
            ws = Path(tmp)
            for rel, body in task.starter_files.items():
                dest = ws / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(body, encoding="utf-8")
            agent = VarmaanAgent(ws, chat_fn, max_steps=max_steps, review_passes=review_passes)
            res = agent.run(task.prompt, verify_command=task.test_command)
            ok = bool(res.success)
            steps = res.steps_used
            tools_used = res.tool_calls_made
            task_loops = sum(1 for m in res.messages if "[LOOP_GUARD]" in str(m.get("content") or ""))
            loop_hits += task_loops
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        if ok:
            passed += 1
        dt = round(time.time() - t0, 2)
        rows_out.append({
            "task_id": task.task_id,
            "category": task.category,
            "language": task.language,
            "passed": ok,
            "steps": steps,
            "tool_calls": tools_used,
            "loop_guard_hits": task_loops,
            "seconds": dt,
        })
        print(f"[Agent][{label}] [{'PASS' if ok else 'FAIL'}] {task.task_id} (steps={steps}, tools={tools_used}, loops={task_loops}, {dt}s)")

    elapsed = round(time.time() - started, 2)
    pct = round(100.0 * passed / max(1, len(TASKS)), 1)
    passed_rows = [r for r in rows_out if r["passed"]]
    avg_steps_pass = round(sum(r["steps"] for r in passed_rows) / max(1, len(passed_rows)), 2) if passed_rows else None
    avg_sec_pass = round(sum(r["seconds"] for r in passed_rows) / max(1, len(passed_rows)), 2) if passed_rows else None
    no_tool_cnt = int(getattr(chat_fn, "stats", {}).get("raw_no_tool_call_count", 0))
    print(f"AGENT_SUITE_SCORE label={label} passed={passed}/{len(TASKS)} ({pct}%) avg_steps_pass={avg_steps_pass} no_tool={no_tool_cnt} loops={loop_hits} elapsed={elapsed}s")
    return {
        "label": label,
        "passed": passed,
        "total": len(TASKS),
        "pass_rate_pct": pct,
        "elapsed_sec": elapsed,
        "avg_steps_on_pass": avg_steps_pass,
        "avg_sec_on_pass": avg_sec_pass,
        "raw_no_tool_call_count": no_tool_cnt,
        "loop_guard_hits": loop_hits,
        "tasks": rows_out,
    }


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


def _preflight_swe_tasks(
    swe_rows: list[dict[str, Any]],
    target_count: int,
    cache_root: Path,
    include_sympy: bool = False,
) -> list[dict[str, Any]]:
    """Select fast pure-Python SWE-bench Lite tasks (excluding slow sympy by default)."""
    if target_count <= 0:
        return []
    repos = _ALL_PURE_PY_REPOS if include_sympy else _DEFAULT_FAST_REPOS
    buckets = [
        sorted([r for r in swe_rows if r.get("repo") == repo], key=lambda r: str(r.get("created_at") or ""), reverse=True)
        for repo in repos
    ]
    ordered: list[dict[str, Any]] = []
    idx = 0
    while len(ordered) < 45 and any(idx < len(b) for b in buckets):
        for b in buckets:
            if idx < len(b) and len(ordered) < 45:
                ordered.append(b[idx])
        idx += 1

    verified: list[dict[str, Any]] = []
    print(f"\n=== Preflight-checking up to {target_count} SWE-bench Lite tasks (repos={list(repos)}) ===")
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
                continue
            pre_ok, _ = _run_swe_pytest(ws, pytest_cmd, timeout=45)
            if pre_ok:
                continue
            if _git(["apply", "-"], cwd=ws, input_text=row["patch"]).returncode != 0:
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

    if not verified_tasks:
        return {"label": label, "passed": 0, "total": 0, "pass_rate_pct": 0.0, "elapsed_sec": 0.0, "tasks": []}

    chat_fn = _make_generation_fn(model, tokenizer, max_new_tokens=2048, max_length=3800, use_native_tools=use_native_tools)
    passed = 0
    rows_out: list[dict[str, Any]] = []
    started = time.time()
    print(f"\n=== SWE-bench Lite Subset ({len(verified_tasks)} tasks): {label} ===")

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
    parser = argparse.ArgumentParser(description="Fast uncontaminated evaluation: HumanEval + MBPP+ + Agent Suite (+ opt-in non-sympy SWE-bench Lite)")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--adapter-dir", default=None)
    parser.add_argument("--output-dir", default=str(ROOT_DIR / "eval_swe_out"))
    parser.add_argument("--humaneval-count", type=int, default=40)
    parser.add_argument("--mbpp-count", type=int, default=50)
    parser.add_argument("--no-agent-suite", action="store_true", help="Skip the 11-task multi-file agentic suite")
    parser.add_argument("--agent-max-steps", type=int, default=12)
    parser.add_argument("--swe-count", type=int, default=0, help="Opt-in non-sympy SWE-bench Lite tasks (default: 0)")
    parser.add_argument("--include-sympy", action="store_true", help="Include slow sympy/sympy tasks when --swe-count > 0")
    parser.add_argument("--train-jsonl", default=None, help="Training JSONL used to enforce zero eval leakage")
    parser.add_argument("--max-steps", type=int, default=12)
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
        ex_ids, ex_hashes = _load_training_exclusions(args.train_jsonl)
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "model": args.model,
                    "adapter_dir": str(adapter_dir) if adapter_dir else None,
                    "humaneval_count": args.humaneval_count,
                    "mbpp_count": args.mbpp_count,
                    "agent_suite_enabled": not args.no_agent_suite,
                    "agent_suite_tasks": 0 if args.no_agent_suite else len(TASKS),
                    "swe_count": args.swe_count,
                    "include_sympy": bool(args.include_sympy),
                    "swe_repos": list(_ALL_PURE_PY_REPOS if args.include_sympy else _DEFAULT_FAST_REPOS),
                    "exclusion_ids_loaded": len(ex_ids),
                    "exclusion_hashes_loaded": len(ex_hashes),
                    "base_review_passes": args.base_review_passes,
                    "varmaan_review_passes": args.varmaan_review_passes,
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

    ex_ids, ex_hashes = _load_training_exclusions(args.train_jsonl)
    print(f"Leakage guard active: loaded {len(ex_ids)} train task IDs and {len(ex_hashes)} prompt hashes.")

    he_rows: list[dict[str, Any]] = []
    he_skipped = 0
    if args.humaneval_count > 0:
        he_ds = load_dataset("openai/openai_humaneval", split="test")
        he_raw = [dict(he_ds[i]) for i in range(min(args.humaneval_count + 20, len(he_ds)))]
        he_clean, he_skipped = _filter_held_out(he_raw, ex_ids, ex_hashes, prompt_key="prompt")
        he_rows = he_clean[: args.humaneval_count]

    mbpp_source = "disabled"
    mbpp_rows: list[dict[str, Any]] = []
    mbpp_skipped = 0
    if args.mbpp_count > 0:
        mbpp_source, mbpp_raw = _load_mbpp_eval_rows(args.mbpp_count + 40)
        mbpp_clean, mbpp_skipped = _filter_held_out(mbpp_raw, ex_ids, ex_hashes, prompt_key="prompt")
        mbpp_rows = mbpp_clean[: args.mbpp_count]

    verified_swe: list[dict[str, Any]] = []
    if args.swe_count > 0:
        swe_ds = load_dataset("princeton-nlp/SWE-bench_Lite", split="test")
        swe_all = [dict(r) for r in swe_ds]
        swe_clean, _ = _filter_held_out(swe_all, ex_ids, ex_hashes, prompt_key="problem_statement")
        verified_swe = _preflight_swe_tasks(swe_clean, args.swe_count, cache_root, include_sympy=args.include_sympy)

    base_model, tokenizer = _load_base_model(args.model, plan)

    base_label = "Base Devstral-24B (Standard)"
    base_he = _run_humaneval(base_label, base_model, tokenizer, he_rows, review_passes=args.base_review_passes) if he_rows else {"label": base_label, "passed": 0, "total": 0, "pass_rate_pct": 0.0, "elapsed_sec": 0.0, "tasks": []}
    base_mbpp = _run_mbpp_plus(base_label, base_model, tokenizer, mbpp_rows, mbpp_source, review_passes=args.base_review_passes)
    base_agent = None if args.no_agent_suite else _run_agent_suite(base_label, base_model, tokenizer, max_steps=args.agent_max_steps, review_passes=args.base_review_passes)
    base_swe = _run_swe_eval(base_label, base_model, tokenizer, verified_swe, use_native_tools=True, max_steps=args.max_steps, review_passes=args.base_review_passes)

    sft_he = None
    sft_mbpp = None
    sft_agent = None
    sft_swe = None
    sft_label = f"Varmaan-24B System (review={args.varmaan_review_passes})"
    if adapter_dir and adapter_dir.exists():
        print(f"\nLoading Varmaan adapter from: {adapter_dir}")
        varmaan_model = PeftModel.from_pretrained(base_model, str(adapter_dir), is_trainable=False)
        varmaan_model.eval()
        low_gpu = bool(plan.get("vram_gb")) and max(plan["vram_gb"]) < 20.0
        for name, param in varmaan_model.named_parameters():
            if low_gpu and (param.dtype == torch.bfloat16 or ("lora_" in name and param.dtype == torch.float32)):
                param.data = param.data.to(torch.float16)
        _stabilize_inference_dtypes(varmaan_model, low_gpu=low_gpu)

        if he_rows:
            sft_he = _run_humaneval(sft_label, varmaan_model, tokenizer, he_rows, review_passes=args.varmaan_review_passes)
        sft_mbpp = _run_mbpp_plus(sft_label, varmaan_model, tokenizer, mbpp_rows, mbpp_source, review_passes=args.varmaan_review_passes)
        if not args.no_agent_suite:
            sft_agent = _run_agent_suite(sft_label, varmaan_model, tokenizer, max_steps=args.agent_max_steps, review_passes=args.varmaan_review_passes)
        sft_swe = _run_swe_eval(sft_label, varmaan_model, tokenizer, verified_swe, use_native_tools=True, max_steps=args.max_steps, review_passes=args.varmaan_review_passes)
    else:
        print("WARNING: No adapter found; evaluated Base only.")

    paired = {
        "humaneval": _compute_paired_metrics(base_he.get("tasks"), sft_he.get("tasks") if sft_he else None),
        "mbpp_plus": _compute_paired_metrics(base_mbpp.get("tasks"), sft_mbpp.get("tasks") if sft_mbpp else None),
        "agent_suite": _compute_paired_metrics(base_agent.get("tasks") if base_agent else None, sft_agent.get("tasks") if sft_agent else None),
        "swe_bench_lite": _compute_paired_metrics(base_swe.get("tasks"), sft_swe.get("tasks") if sft_swe else None, id_key="instance_id"),
    }

    cat_rows: list[dict[str, Any]] = []
    if he_rows:
        cat_rows.append({
            "category": "Code Gen (HumanEval)",
            "base_passed": base_he["passed"],
            "base_total": base_he["total"],
            "base_pct": base_he["pass_rate_pct"],
            "varmaan_passed": sft_he["passed"] if sft_he else 0,
            "varmaan_total": sft_he["total"] if sft_he else base_he["total"],
            "varmaan_pct": sft_he["pass_rate_pct"] if sft_he else 0.0,
        })
    if mbpp_rows:
        cat_rows.append({
            "category": "Hard Python (MBPP+)",
            "base_passed": base_mbpp["passed"],
            "base_total": base_mbpp["total"],
            "base_pct": base_mbpp["pass_rate_pct"],
            "varmaan_passed": sft_mbpp["passed"] if sft_mbpp else 0,
            "varmaan_total": sft_mbpp["total"] if sft_mbpp else base_mbpp["total"],
            "varmaan_pct": sft_mbpp["pass_rate_pct"] if sft_mbpp else 0.0,
        })
    if base_agent is not None:
        cat_rows.append({
            "category": "Agentic Tools (11-task Clean)",
            "base_passed": base_agent["passed"],
            "base_total": base_agent["total"],
            "base_pct": base_agent["pass_rate_pct"],
            "varmaan_passed": sft_agent["passed"] if sft_agent else 0,
            "varmaan_total": sft_agent["total"] if sft_agent else base_agent["total"],
            "varmaan_pct": sft_agent["pass_rate_pct"] if sft_agent else 0.0,
        })
    if verified_swe:
        cat_rows.append({
            "category": "SWE-bench Lite (Non-sympy)",
            "base_passed": base_swe["passed"],
            "base_total": base_swe["total"],
            "base_pct": base_swe["pass_rate_pct"],
            "varmaan_passed": sft_swe["passed"] if sft_swe else 0,
            "varmaan_total": sft_swe["total"] if sft_swe else base_swe["total"],
            "varmaan_pct": sft_swe["pass_rate_pct"] if sft_swe else 0.0,
        })

    chart_paths = write_category_charts(
        cat_rows,
        out_dir=out_dir,
        stem="swe_humaneval_chart",
        title="Varmaan-24B vs Base Devstral-24B (HumanEval + MBPP+ + Clean Agent Suite)",
        base_label=base_label,
        varmaan_label=sft_label if adapter_dir else "Varmaan (N/A)",
    )

    report = {
        "leakage_guard": {
            "train_ids_loaded": len(ex_ids),
            "humaneval_excluded": he_skipped,
            "mbpp_excluded": mbpp_skipped,
        },
        "humaneval": {"base": base_he, "varmaan_sft": sft_he},
        "mbpp_plus": {"source": mbpp_source, "base": base_mbpp, "varmaan_sft": sft_mbpp},
        "agent_suite": {"base": base_agent, "varmaan_sft": sft_agent},
        "swe_bench_lite_subset": {"base": base_swe, "varmaan_sft": sft_swe},
        "paired_flips": paired,
        "categories": cat_rows,
        "charts": chart_paths,
    }
    (out_dir / "swe_humaneval_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    md_lines = [
        "# Independent Uncontaminated Benchmark: Base Devstral-24B vs Varmaan-24B",
        "",
        f"Leakage guard: excluded `{he_skipped}` HumanEval and `{mbpp_skipped}` MBPP+ overlap items (`{len(ex_ids)}` training IDs checked).",
        "",
        "| Suite | Base Passed | Varmaan Passed | Net Flip (W/L) | Runtime (B / V) |",
        "|---|---:|---:|---:|---:|",
    ]
    for key, label_txt, b_obj, v_obj in [
        ("humaneval", "HumanEval", base_he, sft_he),
        ("mbpp_plus", f"MBPP+ ({mbpp_source})", base_mbpp, sft_mbpp),
        ("agent_suite", "Agent Suite (Clean 11)", base_agent, sft_agent),
        ("swe_bench_lite", "SWE-bench Lite", base_swe, sft_swe),
    ]:
        if not b_obj or b_obj.get("total", 0) == 0:
            continue
        pf = paired[key]
        v_txt = f"{v_obj['passed']}/{v_obj['total']} ({v_obj['pass_rate_pct']}%)" if v_obj else "N/A"
        v_sec = f"{v_obj['elapsed_sec']}s" if v_obj else "N/A"
        flip_txt = f"{pf['net_gain']:+d} ({pf['flipped_win']}W/{pf['flipped_loss']}L)" if v_obj else "N/A"
        md_lines.append(
            f"| {label_txt} | {b_obj['passed']}/{b_obj['total']} ({b_obj['pass_rate_pct']}%) | {v_txt} | {flip_txt} | {b_obj['elapsed_sec']}s / {v_sec} |"
        )

    if base_agent is not None:
        md_lines.extend(["", "## Agentic Tool Reliability", "| Model | Avg Steps (Pass) | Raw No-Tool Calls | Loop Guard Hits |", "|---|---:|---:|---:|"])
        for obj in [base_agent, sft_agent]:
            if obj:
                md_lines.append(f"| {obj['label']} | {obj.get('avg_steps_on_pass')} | {obj.get('raw_no_tool_call_count', 0)} | {obj.get('loop_guard_hits', 0)} |")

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
