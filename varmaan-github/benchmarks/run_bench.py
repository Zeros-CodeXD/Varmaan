"""Benchmark runner comparing single-shot vs Varmaan test-verified agent loop."""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from benchmarks.tasks import TASKS, BenchTask  # noqa: E402
from varmaan_agent.agent import OpenAICompatClient, VarmaanAgent  # noqa: E402

_CODE_BLOCK_RE = re.compile(r"```(?:\w+)?\n(.*?)```", re.S)


def _materialize_task(task: BenchTask, dest: Path) -> None:
    for rel, body in task.starter_files.items():
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(body, encoding="utf-8")


def _extract_code_block(text: str) -> str:
    match = _CODE_BLOCK_RE.search(text)
    return match.group(1) if match else text


def _run_verify(workspace: Path, command: str) -> tuple[bool, str]:
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    proc = subprocess.run(command, cwd=str(workspace), shell=True, env=env, capture_output=True, text=True, timeout=25)
    return proc.returncode == 0, (proc.stdout + "\n" + proc.stderr).strip()


def _reference_solutions() -> dict[str, str]:
    """Deterministic reference solutions used strictly for offline --self-test harness verification."""
    return {
        "py_csv_quoted_parser": (
            "import csv, io\n"
            "def parse_csv_line(line: str) -> list[str]:\n"
            "    return [c.strip() for c in next(csv.reader(io.StringIO(line), skipinitialspace=True))]\n"
        ),
        "py_lru_cache_ttl": (
            "from collections import OrderedDict\n"
            "class MiniLRU:\n"
            "    def __init__(self, capacity: int):\n"
            "        self.capacity = capacity\n"
            "        self.cache = OrderedDict()\n"
            "    def get(self, key):\n"
            "        if key not in self.cache:\n"
            "            return None\n"
            "        self.cache.move_to_end(key)\n"
            "        return self.cache[key]\n"
            "    def put(self, key, value):\n"
            "        if key in self.cache:\n"
            "            self.cache.move_to_end(key)\n"
            "        self.cache[key] = value\n"
            "        if len(self.cache) > self.capacity:\n"
            "            self.cache.popitem(last=False)\n"
        ),
        "js_rate_limiter": (
            "function createLimiter(limit, windowMs) {\n"
            "  const hits = new Map();\n"
            "  return function allowRequest(key, nowMs) {\n"
            "    const cutoff = nowMs - windowMs;\n"
            "    const arr = (hits.get(key) || []).filter((t) => t >= cutoff);\n"
            "    if (arr.length >= limit) { hits.set(key, arr); return false; }\n"
            "    arr.push(nowMs);\n"
            "    hits.set(key, arr);\n"
            "    return true;\n"
            "  };\n"
            "}\n"
            "module.exports = { createLimiter };\n"
        ),
        "py_merge_intervals": (
            "def merge_intervals(intervals: list[list[int]]) -> list[list[int]]:\n"
            "    if not intervals:\n"
            "        return []\n"
            "    ordered = sorted(intervals, key=lambda x: (x[0], x[1]))\n"
            "    merged = [list(ordered[0])]\n"
            "    for s, e in ordered[1:]:\n"
            "        if s <= merged[-1][1]:\n"
            "            merged[-1][1] = max(merged[-1][1], e)\n"
            "        else:\n"
            "            merged.append([s, e])\n"
            "    return merged\n"
        ),
        "js_top_n_formula": (
            "function sumTopN(scores, n) {\n"
            "  return scores\n"
            "    .filter((v) => typeof v === 'number' && Number.isFinite(v))\n"
            "    .sort((a, b) => b - a)\n"
            "    .slice(0, n)\n"
            "    .reduce((a, b) => a + b, 0);\n"
            "}\n"
            "function assignGrade(pct) {\n"
            "  if (pct >= 91) return 'A1';\n"
            "  if (pct >= 81) return 'A2';\n"
            "  if (pct >= 71) return 'B1';\n"
            "  if (pct >= 61) return 'B2';\n"
            "  if (pct >= 51) return 'C1';\n"
            "  if (pct >= 41) return 'C2';\n"
            "  if (pct >= 33) return 'D';\n"
            "  return 'E';\n"
            "}\n"
            "module.exports = { sumTopN, assignGrade };\n"
        ),
        "py_safe_path_join": (
            "from pathlib import Path\n\n"
            "def resolve_inside(root_dir: str, user_path: str) -> Path:\n"
            "    root = Path(root_dir).resolve()\n"
            "    raw = Path(user_path)\n"
            "    if raw.is_absolute():\n"
            "        raise ValueError('Absolute paths are not allowed')\n"
            "    target = (root / raw).resolve()\n"
            "    if target != root and root not in target.parents:\n"
            "        raise ValueError('Path escapes root')\n"
            "    return target\n"
        ),
        "py_multifile_expr_eval": (
            "from tokenizer import tokenize\n\n"
            "def eval_expr(expr: str) -> float:\n"
            "    tokens = tokenize(expr)\n"
            "    pos = [0]\n\n"
            "    def parse_expr() -> float:\n"
            "        val = parse_term()\n"
            "        while pos[0] < len(tokens) and tokens[pos[0]] in ('+', '-'):\n"
            "            op = tokens[pos[0]]; pos[0] += 1\n"
            "            rhs = parse_term()\n"
            "            val = val + rhs if op == '+' else val - rhs\n"
            "        return val\n\n"
            "    def parse_term() -> float:\n"
            "        val = parse_factor()\n"
            "        while pos[0] < len(tokens) and tokens[pos[0]] in ('*', '/'):\n"
            "            op = tokens[pos[0]]; pos[0] += 1\n"
            "            rhs = parse_factor()\n"
            "            if op == '*':\n"
            "                val *= rhs\n"
            "            else:\n"
            "                if rhs == 0:\n"
            "                    raise ZeroDivisionError('division by zero')\n"
            "                val /= rhs\n"
            "        return val\n\n"
            "    def parse_factor() -> float:\n"
            "        tok = tokens[pos[0]]\n"
            "        if tok == '-':\n"
            "            pos[0] += 1\n"
            "            return -parse_factor()\n"
            "        if tok == '+':\n"
            "            pos[0] += 1\n"
            "            return parse_factor()\n"
            "        if tok == '(':\n"
            "            pos[0] += 1\n"
            "            val = parse_expr()\n"
            "            pos[0] += 1\n"
            "            return val\n"
            "        pos[0] += 1\n"
            "        return float(tok)\n\n"
            "    return parse_expr() if tokens else 0.0\n"
        ),
        "js_multifile_async_queue": (
            "const { withRetry } = require('./retry');\n\n"
            "async function runQueue(tasks, concurrency, maxRetries) {\n"
            "  const results = new Array(tasks.length);\n"
            "  let nextIdx = 0;\n"
            "  async function worker() {\n"
            "    while (nextIdx < tasks.length) {\n"
            "      const cur = nextIdx++;\n"
            "      results[cur] = await withRetry(tasks[cur], maxRetries);\n"
            "    }\n"
            "  }\n"
            "  const workers = Array.from({ length: Math.min(concurrency, tasks.length) }, () => worker());\n"
            "  await Promise.all(workers);\n"
            "  return results;\n"
            "}\n"
            "module.exports = { runQueue };\n"
        ),
        "py_min_window_sub": (
            "from collections import Counter\n\n"
            "def min_window(s: str, t: str) -> str:\n"
            "    if not t or not s or len(t) > len(s):\n"
            "        return ''\n"
            "    need = Counter(t)\n"
            "    missing = len(t)\n"
            "    best = (float('inf'), 0, 0)\n"
            "    left = 0\n"
            "    for right, ch in enumerate(s):\n"
            "        if need[ch] > 0:\n"
            "            missing -= 1\n"
            "        need[ch] -= 1\n"
            "        while missing == 0:\n"
            "            if right - left + 1 < best[0]:\n"
            "                best = (right - left + 1, left, right + 1)\n"
            "            lch = s[left]\n"
            "            need[lch] += 1\n"
            "            if need[lch] > 0:\n"
            "                missing += 1\n"
            "            left += 1\n"
            "    return '' if best[0] == float('inf') else s[best[1]:best[2]]\n"
        ),
        "py_multifile_config_merge": (
            "import copy\n"
            "from defaults import BASE_CONFIG\n\n"
            "def _deep_merge(dst: dict, src: dict) -> dict:\n"
            "    for key, val in src.items():\n"
            "        if isinstance(val, dict) and isinstance(dst.get(key), dict):\n"
            "            _deep_merge(dst[key], val)\n"
            "        else:\n"
            "            dst[key] = copy.deepcopy(val)\n"
            "    return dst\n\n"
            "def build_config(override: dict | None = None, env_vars: dict[str, str] | None = None) -> dict:\n"
            "    cfg = copy.deepcopy(BASE_CONFIG)\n"
            "    if override:\n"
            "        _deep_merge(cfg, override)\n"
            "    if env_vars:\n"
            "        if 'APP_PORT' in env_vars:\n"
            "            cfg['server']['port'] = int(env_vars['APP_PORT'])\n"
            "        if 'APP_DEBUG' in env_vars:\n"
            "            cfg['server']['debug'] = str(env_vars['APP_DEBUG']).strip().lower() in {'1', 'true', 'yes'}\n"
            "    return cfg\n"
        ),
        "js_safe_html_render": (
            "function escapeHtml(text) {\n"
            "  return String(text)\n"
            "    .replace(/&/g, '&amp;')\n"
            "    .replace(/</g, '&lt;')\n"
            "    .replace(/>/g, '&gt;')\n"
            "    .replace(/\"/g, '&quot;')\n"
            "    .replace(/'/g, '&#39;');\n"
            "}\n"
            "function renderSafeLink(label, url) {\n"
            "  const cleanUrl = String(url || '').trim();\n"
            "  if (!/^https?:\\/\\//i.test(cleanUrl)) {\n"
            "    throw new Error('Unsafe URL scheme');\n"
            "  }\n"
            "  return `<a href=\"${escapeHtml(cleanUrl)}\">${escapeHtml(label)}</a>`;\n"
            "}\n"
            "module.exports = { escapeHtml, renderSafeLink };\n"
        ),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Varmaan Phase 1 coding benchmarks")
    parser.add_argument("--mode", choices=["single", "agent"], default="agent")
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--self-test", "--mock", dest="self_test", action="store_true", help="Run deterministic offline harness verification")
    args = parser.parse_args(argv)

    client = None if args.self_test else OpenAICompatClient(base_url=args.base_url, model=args.model, api_key=args.api_key)
    ref_map = _reference_solutions()
    passed = 0
    cat_stats: dict[str, list[int]] = {}
    started = time.time()

    for task in TASKS:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            _materialize_task(task, ws)

            if args.self_test:
                state = {"calls": 0}

                def ref_chat(msgs, tools=None, _t=task, _s=state):
                    _s["calls"] += 1
                    if _s["calls"] == 1:
                        return {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "m1",
                                    "function": {
                                        "name": "write_file",
                                        "arguments": {"path": _t.target_file, "content": ref_map[_t.task_id]},
                                    },
                                }
                            ],
                        }
                    if _s["calls"] == 2:
                        return {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {"id": "m2", "function": {"name": "run_command", "arguments": {"command": _t.test_command}}}
                            ],
                        }
                    return {"role": "assistant", "content": "Verified passing."}

                agent = VarmaanAgent(ws, ref_chat, max_steps=6)
                res = agent.run(task.prompt, verify_command=task.test_command)
                ok = res.success
                steps = res.steps_used
            elif args.mode == "single":
                assert client is not None
                code_now = (ws / task.target_file).read_text(encoding="utf-8")
                reply = client.chat(
                    [
                        {
                            "role": "system",
                            "content": f"Return ONLY the complete fixed content of {task.target_file} in one code block.",
                        },
                        {"role": "user", "content": f"{task.prompt}\n\nCurrent {task.target_file}:\n```\n{code_now}\n```"},
                    ]
                )
                (ws / task.target_file).write_text(_extract_code_block(str(reply.get("content") or "")), encoding="utf-8")
                ok, _ = _run_verify(ws, task.test_command)
                steps = 1
            else:
                assert client is not None
                agent = VarmaanAgent(
                    ws,
                    lambda msgs, tools: client.chat(msgs, tools=tools),
                    max_steps=10,
                    trajectory_path=ROOT_DIR / "trajectories" / "bench_runs.jsonl",
                )
                res = agent.run(task.prompt, verify_command=task.test_command)
                ok = res.success
                steps = res.steps_used

            if ok:
                passed += 1
            cat_stats.setdefault(task.category, [0, 0])
            cat_stats[task.category][1] += 1
            if ok:
                cat_stats[task.category][0] += 1
            status = "PASS" if ok else "FAIL"
            print(f"[{status}] {task.task_id} ({task.category}, {task.language}, steps={steps})")

    elapsed = round(time.time() - started, 2)
    pct = round(100.0 * passed / len(TASKS), 1)
    cat_line = ", ".join(f"{cat}: {v[0]}/{v[1]}" for cat, v in cat_stats.items())
    print(f"\nCATEGORIES: {cat_line}")
    print(f"BENCHMARK_SUMMARY mode={args.mode} passed={passed}/{len(TASKS)} ({pct}%) elapsed={elapsed}s")
    return 0 if passed == len(TASKS) else 1


if __name__ == "__main__":
    sys.exit(main())
