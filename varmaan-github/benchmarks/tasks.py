"""Multi-language coding and bug-repair benchmark tasks for Varmaan."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class BenchTask:
    task_id: str
    language: str
    prompt: str
    starter_files: dict[str, str]
    test_command: str
    target_file: str
    category: str = "Bug Repair & Edge Cases"


TASKS: list[BenchTask] = [
    BenchTask(
        task_id="py_csv_quoted_parser",
        language="python",
        category="Bug Repair & Edge Cases",
        target_file="csv_utils.py",
        prompt=(
            "Fix parse_csv_line(line) in csv_utils.py so quoted fields containing commas and "
            "escaped double quotes (\"\") are parsed accurately without breaking simple rows."
        ),
        starter_files={
            "csv_utils.py": (
                "def parse_csv_line(line: str) -> list[str]:\n"
                "    return [c.strip() for c in line.split(',')]\n"
            ),
            "test_csv_utils.py": (
                "import unittest\n"
                "from csv_utils import parse_csv_line\n\n"
                "class TestCsv(unittest.TestCase):\n"
                "    def test_basic(self):\n"
                "        self.assertEqual(parse_csv_line('a, b, c'), ['a', 'b', 'c'])\n"
                "    def test_quoted_commas(self):\n"
                "        self.assertEqual(parse_csv_line('1,\"Sharma, Rahul\",\"Indore, MP\"'), ['1', 'Sharma, Rahul', 'Indore, MP'])\n"
                "    def test_escaped_quotes(self):\n"
                "        self.assertEqual(parse_csv_line('\"He said \"\"Hi\"\"\",ok'), ['He said \"Hi\"', 'ok'])\n\n"
                "if __name__ == '__main__':\n"
                "    unittest.main()\n"
            ),
        },
        test_command="python test_csv_utils.py",
    ),
    BenchTask(
        task_id="py_lru_cache_ttl",
        language="python",
        category="Algorithms & DSA",
        target_file="lru.py",
        prompt=(
            "Fix MiniLRU in lru.py so accessing an existing key refreshes its recency order "
            "and inserting past capacity evicts the true least-recently-used key."
        ),
        starter_files={
            "lru.py": (
                "class MiniLRU:\n"
                "    def __init__(self, capacity: int):\n"
                "        self.capacity = capacity\n"
                "        self.data = {}\n"
                "        self.order = []\n\n"
                "    def get(self, key):\n"
                "        return self.data.get(key)\n\n"
                "    def put(self, key, value):\n"
                "        if key not in self.data and len(self.order) >= self.capacity:\n"
                "            old = self.order.pop(0)\n"
                "            self.data.pop(old, None)\n"
                "        if key not in self.order:\n"
                "            self.order.append(key)\n"
                "        self.data[key] = value\n"
            ),
            "test_lru.py": (
                "import unittest\n"
                "from lru import MiniLRU\n\n"
                "class TestLRU(unittest.TestCase):\n"
                "    def test_eviction_order(self):\n"
                "        c = MiniLRU(2)\n"
                "        c.put('a', 1)\n"
                "        c.put('b', 2)\n"
                "        self.assertEqual(c.get('a'), 1)\n"
                "        c.put('c', 3)\n"
                "        self.assertIsNone(c.get('b'))\n"
                "        self.assertEqual(c.get('a'), 1)\n"
                "        self.assertEqual(c.get('c'), 3)\n\n"
                "if __name__ == '__main__':\n"
                "    unittest.main()\n"
            ),
        },
        test_command="python test_lru.py",
    ),
    BenchTask(
        task_id="js_rate_limiter",
        language="javascript",
        category="Bug Repair & Edge Cases",
        target_file="limiter.js",
        prompt=(
            "Fix allowRequest(key, nowMs, limit, windowMs) in limiter.js so timestamps older than "
            "nowMs - windowMs (t < nowMs - windowMs) are pruned and requests within limit are allowed."
        ),
        starter_files={
            "limiter.js": (
                "function createLimiter(limit, windowMs) {\n"
                "  const hits = new Map();\n"
                "  return function allowRequest(key, nowMs) {\n"
                "    const arr = hits.get(key) || [];\n"
                "    if (arr.length >= limit) return false;\n"
                "    arr.push(nowMs);\n"
                "    hits.set(key, arr);\n"
                "    return true;\n"
                "  };\n"
                "}\n"
                "module.exports = { createLimiter };\n"
            ),
            "test_limiter.js": (
                "const assert = require('assert');\n"
                "const { createLimiter } = require('./limiter');\n\n"
                "const allow = createLimiter(2, 1000);\n"
                "assert.strictEqual(allow('u1', 100), true);\n"
                "assert.strictEqual(allow('u1', 200), true);\n"
                "assert.strictEqual(allow('u1', 300), false);\n"
                "assert.strictEqual(allow('u1', 1101), true);\n"
                "assert.strictEqual(allow('u1', 1200), false);\n"
                "assert.strictEqual(allow('u1', 1201), true);\n"
                "console.log('JS_LIMITER_OK');\n"
            ),
        },
        test_command="node test_limiter.js",
    ),
    BenchTask(
        task_id="py_merge_intervals",
        language="python",
        category="Algorithms & DSA",
        target_file="intervals.py",
        prompt=(
            "Fix merge_intervals(intervals) in intervals.py so unsorted and touching/overlapping "
            "intervals like [[5,7],[1,3],[2,5]] merge cleanly into [[1,7]]."
        ),
        starter_files={
            "intervals.py": (
                "def merge_intervals(intervals: list[list[int]]) -> list[list[int]]:\n"
                "    return intervals\n"
            ),
            "test_intervals.py": (
                "import unittest\n"
                "from intervals import merge_intervals\n\n"
                "class TestIntervals(unittest.TestCase):\n"
                "    def test_merge(self):\n"
                "        self.assertEqual(merge_intervals([]), [])\n"
                "        self.assertEqual(merge_intervals([[5, 7], [1, 3], [2, 5]]), [[1, 7]])\n"
                "        self.assertEqual(merge_intervals([[8, 10], [1, 2], [2, 4]]), [[1, 4], [8, 10]])\n\n"
                "if __name__ == '__main__':\n"
                "    unittest.main()\n"
            ),
        },
        test_command="python test_intervals.py",
    ),
    BenchTask(
        task_id="js_top_n_formula",
        language="javascript",
        category="Bug Repair & Edge Cases",
        target_file="grading.js",
        prompt=(
            "Fix sumTopN(scores, n) and assignGrade(pct) in grading.js: sumTopN must ignore null/undefined/"
            "NaN entries and sum the highest n numeric values; assignGrade follows 91+:A1, 81+:A2, 71+:B1, "
            "61+:B2, 51+:C1, 41+:C2, 33+:D, <33:E."
        ),
        starter_files={
            "grading.js": (
                "function sumTopN(scores, n) {\n"
                "  return scores.slice(0, n).reduce((a, b) => a + b, 0);\n"
                "}\n"
                "function assignGrade(pct) {\n"
                "  return pct >= 33 ? 'D' : 'E';\n"
                "}\n"
                "module.exports = { sumTopN, assignGrade };\n"
            ),
            "test_grading.js": (
                "const assert = require('assert');\n"
                "const { sumTopN, assignGrade } = require('./grading');\n\n"
                "assert.strictEqual(sumTopN([7, null, 10, 9, 'x'], 2), 19);\n"
                "assert.strictEqual(sumTopN([5, 8], 5), 13);\n"
                "assert.strictEqual(assignGrade(91), 'A1');\n"
                "assert.strictEqual(assignGrade(80), 'B1');\n"
                "assert.strictEqual(assignGrade(33), 'D');\n"
                "assert.strictEqual(assignGrade(32), 'E');\n"
                "console.log('JS_GRADING_OK');\n"
            ),
        },
        test_command="node test_grading.js",
    ),
    BenchTask(
        task_id="py_safe_path_join",
        language="python",
        category="Security & Defensive Code",
        target_file="path_guard.py",
        prompt=(
            "Fix resolve_inside(root_dir, user_path) in path_guard.py so absolute paths or '../' "
            "traversals escaping root_dir raise ValueError, while safe nested paths resolve cleanly."
        ),
        starter_files={
            "path_guard.py": (
                "from pathlib import Path\n\n"
                "def resolve_inside(root_dir: str, user_path: str) -> Path:\n"
                "    return Path(root_dir) / user_path\n"
            ),
            "test_path_guard.py": (
                "import tempfile, unittest\n"
                "from pathlib import Path\n"
                "from path_guard import resolve_inside\n\n"
                "class TestGuard(unittest.TestCase):\n"
                "    def test_guard(self):\n"
                "        with tempfile.TemporaryDirectory() as tmp:\n"
                "            ok = resolve_inside(tmp, 'sub/file.txt')\n"
                "            self.assertEqual(ok, Path(tmp).resolve() / 'sub' / 'file.txt')\n"
                "            with self.assertRaises(ValueError):\n"
                "                resolve_inside(tmp, '../secret.txt')\n"
                "            with self.assertRaises(ValueError):\n"
                "                resolve_inside(tmp, '/etc/passwd')\n\n"
                "if __name__ == '__main__':\n"
                "    unittest.main()\n"
            ),
        },
        test_command="python test_path_guard.py",
    ),
    BenchTask(
        task_id="py_multifile_expr_eval",
        language="python",
        category="Multi-File Engineering",
        target_file="evaluator.py",
        prompt=(
            "Fix eval_expr(expr) in evaluator.py (using tokenize from tokenizer.py) so operator precedence "
            "(*, / before +, -), parentheses, unary minus (e.g. -3 + 5, 2 * -4), and integer/float division work accurately."
        ),
        starter_files={
            "tokenizer.py": (
                "def tokenize(expr: str) -> list[str]:\n"
                "    tokens, i = [], 0\n"
                "    while i < len(expr):\n"
                "        ch = expr[i]\n"
                "        if ch.isspace():\n"
                "            i += 1\n"
                "        elif ch in '+-*/()':\n"
                "            tokens.append(ch)\n"
                "            i += 1\n"
                "        elif ch.isdigit() or ch == '.':\n"
                "            j = i\n"
                "            while j < len(expr) and (expr[j].isdigit() or expr[j] == '.'):\n"
                "                j += 1\n"
                "            tokens.append(expr[i:j])\n"
                "            i = j\n"
                "        else:\n"
                "            raise ValueError(f'Bad char: {ch}')\n"
                "    return tokens\n"
            ),
            "evaluator.py": (
                "from tokenizer import tokenize\n\n"
                "def eval_expr(expr: str) -> float:\n"
                "    tokens = tokenize(expr)\n"
                "    return float(tokens[0]) if tokens else 0.0\n"
            ),
            "test_eval.py": (
                "import unittest\n"
                "from evaluator import eval_expr\n\n"
                "class TestEval(unittest.TestCase):\n"
                "    def test_ops(self):\n"
                "        self.assertAlmostEqual(eval_expr('2 + 3 * 4'), 14.0)\n"
                "        self.assertAlmostEqual(eval_expr('((2 + 3) * 4) - 6 / 2'), 17.0)\n"
                "        self.assertAlmostEqual(eval_expr('-3 + 5 * -2'), -13.0)\n"
                "        with self.assertRaises(ZeroDivisionError):\n"
                "            eval_expr('5 / (2 - 2)')\n\n"
                "if __name__ == '__main__':\n"
                "    unittest.main()\n"
            ),
        },
        test_command="python test_eval.py",
    ),
    BenchTask(
        task_id="js_multifile_async_queue",
        language="javascript",
        category="Multi-File Engineering",
        target_file="queue.js",
        prompt=(
            "Fix runQueue(tasks, concurrency, maxRetries) in queue.js using withRetry from retry.js "
            "so at most `concurrency` tasks run simultaneously, transient rejections retry up to maxRetries, "
            "and resolved results preserve the original task index order."
        ),
        starter_files={
            "retry.js": (
                "async function withRetry(fn, maxRetries) {\n"
                "  let lastErr;\n"
                "  for (let attempt = 0; attempt <= maxRetries; attempt++) {\n"
                "    try { return await fn(); } catch (err) { lastErr = err; }\n"
                "  }\n"
                "  throw lastErr;\n"
                "}\n"
                "module.exports = { withRetry };\n"
            ),
            "queue.js": (
                "const { withRetry } = require('./retry');\n\n"
                "async function runQueue(tasks, concurrency, maxRetries) {\n"
                "  return Promise.all(tasks.map((fn) => fn()));\n"
                "}\n"
                "module.exports = { runQueue };\n"
            ),
            "test_queue.js": (
                "const assert = require('assert');\n"
                "const { runQueue } = require('./queue');\n\n"
                "(async () => {\n"
                "  let active = 0, peak = 0, tries = 0;\n"
                "  const tasks = [\n"
                "    async () => { active++; peak = Math.max(peak, active); await new Promise(r => setTimeout(r, 25)); active--; return 'a'; },\n"
                "    async () => { active++; peak = Math.max(peak, active); tries++; await new Promise(r => setTimeout(r, 15)); active--; if (tries < 2) throw new Error('flaky'); return 'b'; },\n"
                "    async () => { active++; peak = Math.max(peak, active); await new Promise(r => setTimeout(r, 10)); active--; return 'c'; }\n"
                "  ];\n"
                "  const out = await runQueue(tasks, 2, 2);\n"
                "  assert.deepStrictEqual(out, ['a', 'b', 'c']);\n"
                "  assert(peak <= 2, 'Concurrency exceeded: ' + peak);\n"
                "  console.log('JS_QUEUE_OK');\n"
                "})();\n"
            ),
        },
        test_command="node test_queue.js",
    ),
    BenchTask(
        task_id="py_min_window_sub",
        language="python",
        category="Algorithms & DSA",
        target_file="window.py",
        prompt=(
            "Fix min_window(s, t) in window.py to return the shortest contiguous substring of s containing "
            "all characters of t (with multiplicities) in O(len(s) + len(t)) time, or '' if impossible."
        ),
        starter_files={
            "window.py": "def min_window(s: str, t: str) -> str:\n    return ''\n",
            "test_window.py": (
                "import unittest\n"
                "from window import min_window\n\n"
                "class TestWindow(unittest.TestCase):\n"
                "    def test_cases(self):\n"
                "        self.assertEqual(min_window('ADOBECODEBANC', 'ABC'), 'BANC')\n"
                "        self.assertEqual(min_window('a', 'aa'), '')\n"
                "        self.assertEqual(min_window('aaflslflsldkalskaaa', 'aaa'), 'aaa')\n\n"
                "if __name__ == '__main__':\n"
                "    unittest.main()\n"
            ),
        },
        test_command="python test_window.py",
    ),
    BenchTask(
        task_id="py_multifile_config_merge",
        language="python",
        category="Multi-File Engineering",
        target_file="loader.py",
        prompt=(
            "Fix build_config(override, env_vars) in loader.py using BASE_CONFIG from defaults.py so "
            "nested dicts are deep-merged without mutating BASE_CONFIG or override, and string env vars "
            "APP_PORT (int) and APP_DEBUG ('1'/'true' -> True, '0'/'false' -> False) apply cleanly."
        ),
        starter_files={
            "defaults.py": (
                "BASE_CONFIG = {\n"
                "    'server': {'host': '127.0.0.1', 'port': 8000, 'debug': False},\n"
                "    'limits': {'max_steps': 8, 'timeout_sec': 30},\n"
                "}\n"
            ),
            "loader.py": (
                "from defaults import BASE_CONFIG\n\n"
                "def build_config(override: dict | None = None, env_vars: dict[str, str] | None = None) -> dict:\n"
                "    cfg = dict(BASE_CONFIG)\n"
                "    if override:\n"
                "        cfg.update(override)\n"
                "    return cfg\n"
            ),
            "test_loader.py": (
                "import copy, unittest\n"
                "from defaults import BASE_CONFIG\n"
                "from loader import build_config\n\n"
                "class TestConfigLoader(unittest.TestCase):\n"
                "    def test_deep_merge_and_immutability(self):\n"
                "        orig = copy.deepcopy(BASE_CONFIG)\n"
                "        cfg = build_config({'server': {'port': 9000}}, {'APP_DEBUG': 'true', 'APP_PORT': '9123'})\n"
                "        self.assertEqual(BASE_CONFIG, orig)\n"
                "        self.assertEqual(cfg['server']['host'], '127.0.0.1')\n"
                "        self.assertEqual(cfg['server']['port'], 9123)\n"
                "        self.assertIs(cfg['server']['debug'], True)\n"
                "        self.assertEqual(cfg['limits']['max_steps'], 8)\n\n"
                "if __name__ == '__main__':\n"
                "    unittest.main()\n"
            ),
        },
        test_command="python test_loader.py",
    ),
    BenchTask(
        task_id="js_safe_html_render",
        language="javascript",
        category="Security & Defensive Code",
        target_file="sanitizer.js",
        prompt=(
            "Fix escapeHtml(text) and renderSafeLink(label, url) in sanitizer.js so HTML special chars "
            "(& < > \" ') are escaped and only http:// or https:// URLs render as <a href=\"...\">label</a> "
            "(throwing Error on javascript:, data:, or unsafe schemes)."
        ),
        starter_files={
            "sanitizer.js": (
                "function escapeHtml(text) {\n"
                "  return String(text);\n"
                "}\n"
                "function renderSafeLink(label, url) {\n"
                "  return `<a href=\"${url}\">${label}</a>`;\n"
                "}\n"
                "module.exports = { escapeHtml, renderSafeLink };\n"
            ),
            "test_sanitizer.js": (
                "const assert = require('assert');\n"
                "const { escapeHtml, renderSafeLink } = require('./sanitizer');\n\n"
                "assert.strictEqual(escapeHtml('<script>alert(\"x\" & \\'y\\')</script>'), '&lt;script&gt;alert(&quot;x&quot; &amp; &#39;y&#39;)&lt;/script&gt;');\n"
                "assert.strictEqual(renderSafeLink('<b>Docs</b>', 'https://example.com?a=1&b=2'), '<a href=\"https://example.com?a=1&amp;b=2\">&lt;b&gt;Docs&lt;/b&gt;</a>');\n"
                "assert.throws(() => renderSafeLink('Click', 'javascript:alert(1)'));\n"
                "assert.throws(() => renderSafeLink('Click', 'data:text/html,hi'));\n"
                "console.log('JS_SANITIZER_OK');\n"
            ),
        },
        test_command="node test_sanitizer.js",
    ),
]
