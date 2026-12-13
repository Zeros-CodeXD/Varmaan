"""Phase 2: Verified multi-language agentic coding dataset builder with checkpoint resume."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
import warnings
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from dataset.sandbox import run_tests_in_workspace  # noqa: E402
from varmaan_agent.agent import OpenAICompatClient, VarmaanAgent, parse_tool_calls  # noqa: E402
from varmaan_agent.tools import truncate_tool_output  # noqa: E402

VARMAAN_SYSTEM_PROMPT = """You are Varmaan, a helpful agentic software engineering model built for multi-language coding, repository navigation, and test-verified code repair.
<ROLE>
Your primary role is to solve software engineering tasks by inspecting files, locating root causes, applying clean minimal edits, and verifying every fix with unit tests or compilers.
* Never guess file paths, symbols, or test results—always verify with tools first.
</ROLE>
<EFFICIENCY>
* Plan concise multi-step inspections: locate symbols with search_code or list_files, inspect targeted ranges with read_file, edit cleanly with patch_file (or write_file for new/full modules), and verify with run_command.
</EFFICIENCY>
<CODE_QUALITY>
* Make minimal, surgical changes that preserve existing APIs and handle edge cases cleanly.
* Always re-run tests after your final edit and finish only after verification passes."""

PERSONA_EXAMPLES: list[dict[str, Any]] = [
    {
        "task_id": "persona_identity_1",
        "language": "meta",
        "source": "persona",
        "messages": [
            {"role": "system", "content": VARMAAN_SYSTEM_PROMPT},
            {"role": "user", "content": "Who are you and what are you specialized for?"},
            {
                "role": "assistant",
                "content": (
                    "I am Varmaan, an agentic coding assistant specialized in reading repositories, "
                    "writing clean patches across Python, JavaScript/TypeScript, C++, Dart, and SQL, "
                    "and verifying fixes through automated test loops."
                ),
            },
        ],
    },
    {
        "task_id": "persona_identity_2",
        "language": "meta",
        "source": "persona",
        "messages": [
            {"role": "system", "content": VARMAAN_SYSTEM_PROMPT},
            {"role": "user", "content": "How do you fix failing code reliably?"},
            {
                "role": "assistant",
                "content": (
                    "As Varmaan, I explore the repository structure with list_files and search_code, "
                    "read exact source lines with read_file, apply surgical edits using patch_file, "
                    "verify with run_command, and iterate from real tracebacks until tests pass."
                ),
            },
        ],
    },
]

_CURATED_AGENTIC_PROBS: list[dict[str, Any]] = [
    {
        "task_id": "curated_js_sliding_rate_limiter",
        "language": "javascript",
        "style": "bugfix",
        "target_file": "src/limiter.js",
        "test_file": "tests/limiter.test.js",
        "test_command": "node tests/limiter.test.js",
        "prompt": (
            "Explore the workspace, fix createLimiter(limit, windowMs) in src/limiter.js so timestamps older than "
            "nowMs - windowMs (ts < nowMs - windowMs) are pruned per key before checking the limit, and verify with node tests/limiter.test.js."
        ),
        "files": {
            "src/limiter.js": (
                "function createLimiter(limit, windowMs) {\n"
                "  const hits = new Map();\n"
                "  return function allowRequest(key, nowMs) {\n"
                "    const arr = hits.get(key) || [];\n"
                "    if (arr.length >= limit) return false;\n"
                "    arr.push(nowMs);\n"
                "    hits.set(key, arr);\n"
                "    return true;\n"
                "  };\n"
                "}\nmodule.exports = { createLimiter };\n"
            ),
            "tests/limiter.test.js": (
                "const assert = require('assert');\n"
                "const { createLimiter } = require('../src/limiter');\n"
                "const allow = createLimiter(2, 1000);\n"
                "assert.strictEqual(allow('u1', 100), true);\n"
                "assert.strictEqual(allow('u1', 200), true);\n"
                "assert.strictEqual(allow('u1', 300), false);\n"
                "assert.strictEqual(allow('u1', 1101), true);\n"
                "assert.strictEqual(allow('u1', 1200), false);\n"
                "assert.strictEqual(allow('u1', 1201), true);\n"
                "console.log('OK');\n"
            ),
        },
        "reference_code": (
            "function createLimiter(limit, windowMs) {\n"
            "  const hits = new Map();\n"
            "  return function allowRequest(key, nowMs) {\n"
            "    const cutoff = nowMs - windowMs;\n"
            "    const recent = (hits.get(key) || []).filter((ts) => ts >= cutoff);\n"
            "    if (recent.length >= limit) {\n"
            "      hits.set(key, recent);\n"
            "      return false;\n"
            "    }\n"
            "    recent.push(nowMs);\n"
            "    hits.set(key, recent);\n"
            "    return true;\n"
            "  };\n"
            "}\nmodule.exports = { createLimiter };\n"
        ),
        "tests_code": (
            "const assert = require('assert');\n"
            "const allow = createLimiter(2, 1000);\n"
            "assert.strictEqual(allow('u1', 100), true);\n"
            "assert.strictEqual(allow('u1', 200), true);\n"
            "assert.strictEqual(allow('u1', 300), false);\n"
            "assert.strictEqual(allow('u1', 1101), true);\n"
            "console.log('OK');"
        ),
    },
    {
        "task_id": "curated_py_multifile_ast_eval",
        "language": "python",
        "style": "multifile",
        "target_file": "pkg/evaluator.py",
        "test_file": "tests/test_evaluator.py",
        "test_command": "python tests/test_evaluator.py",
        "prompt": (
            "Explore the multi-file package under pkg/, implement safe arithmetic expression evaluation "
            "in pkg/evaluator.py supporting +, -, *, /, **, parentheses, unary minus, and variable lookup, "
            "and verify with python tests/test_evaluator.py."
        ),
        "files": {
            "pkg/__init__.py": "",
            "pkg/errors.py": "class EvalError(ValueError):\n    pass\n",
            "pkg/evaluator.py": "from pkg.errors import EvalError\n\ndef eval_expr(expr: str, env: dict[str, float] | None = None) -> float:\n    raise EvalError('Not implemented')\n",
            "tests/test_evaluator.py": (
                "import sys, pathlib\n"
                "sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))\n"
                "from pkg.evaluator import eval_expr\n"
                "from pkg.errors import EvalError\n"
                "assert eval_expr('2 + 3 * 4') == 14\n"
                "assert eval_expr('-(x + 2) ** 2', {'x': 3}) == -25\n"
                "try:\n"
                "    eval_expr('__import__(\"os\")')\n"
                "    raise AssertionError('Expected EvalError')\n"
                "except EvalError:\n"
                "    pass\n"
                "print('OK')\n"
            ),
        },
        "reference_code": (
            "import ast\nimport operator\nfrom pkg.errors import EvalError\n\n"
            "_BIN_OPS = {\n"
            "    ast.Add: operator.add,\n    ast.Sub: operator.sub,\n"
            "    ast.Mult: operator.mul,\n    ast.Div: operator.truediv,\n    ast.Pow: operator.pow,\n"
            "}\n"
            "_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}\n\n"
            "def eval_expr(expr: str, env: dict[str, float] | None = None) -> float:\n"
            "    scope = env or {}\n"
            "    try:\n        node = ast.parse(expr, mode='eval').body\n"
            "    except SyntaxError as exc:\n        raise EvalError(str(exc)) from exc\n"
            "    def _walk(cur):\n"
            "        if isinstance(cur, ast.Constant) and isinstance(cur.value, (int, float)):\n"
            "            return cur.value\n"
            "        if isinstance(cur, ast.Name) and cur.id in scope:\n"
            "            return scope[cur.id]\n"
            "        if isinstance(cur, ast.BinOp) and type(cur.op) in _BIN_OPS:\n"
            "            return _BIN_OPS[type(cur.op)](_walk(cur.left), _walk(cur.right))\n"
            "        if isinstance(cur, ast.UnaryOp) and type(cur.op) in _UNARY_OPS:\n"
            "            return _UNARY_OPS[type(cur.op)](_walk(cur.operand))\n"
            "        raise EvalError(f'Unsupported expression node: {type(cur).__name__}')\n"
            "    return _walk(node)\n"
        ),
    },
    {
        "task_id": "curated_js_async_queue",
        "language": "javascript",
        "style": "multifile",
        "target_file": "lib/queue.js",
        "test_file": "tests/queue.test.js",
        "test_command": "node tests/queue.test.js",
        "prompt": (
            "Explore lib/ and tests/, fix ConcurrentQueue(concurrency) in lib/queue.js so at most "
            "`concurrency` async tasks run simultaneously and returned promises resolve/reject properly, "
            "then verify with node tests/queue.test.js."
        ),
        "files": {
            "lib/queue.js": "class ConcurrentQueue {\n  constructor(concurrency) { this.concurrency = concurrency; }\n  enqueue(fn) { return fn(); }\n}\nmodule.exports = { ConcurrentQueue };\n",
            "tests/queue.test.js": (
                "const assert = require('assert');\n"
                "const { ConcurrentQueue } = require('../lib/queue');\n"
                "(async () => {\n"
                "  const q = new ConcurrentQueue(2);\n"
                "  let active = 0, peak = 0;\n"
                "  const job = (v) => q.enqueue(async () => {\n"
                "    active++; peak = Math.max(peak, active);\n"
                "    await new Promise((r) => setTimeout(r, 15));\n"
                "    active--; return v * 2;\n"
                "  });\n"
                "  const res = await Promise.all([job(1), job(2), job(3), job(4)]);\n"
                "  assert.deepStrictEqual(res, [2, 4, 6, 8]);\n"
                "  assert.ok(peak <= 2, `peak=${peak}`);\n"
                "  console.log('OK');\n"
                "})();\n"
            ),
        },
        "reference_code": (
            "class ConcurrentQueue {\n"
            "  constructor(concurrency = 1) {\n"
            "    this.concurrency = Math.max(1, concurrency);\n"
            "    this.active = 0;\n"
            "    this.pending = [];\n"
            "  }\n"
            "  enqueue(fn) {\n"
            "    return new Promise((resolve, reject) => {\n"
            "      this.pending.push({ fn, resolve, reject });\n"
            "      this._drain();\n"
            "    });\n"
            "  }\n"
            "  _drain() {\n"
            "    while (this.active < this.concurrency && this.pending.length > 0) {\n"
            "      const { fn, resolve, reject } = this.pending.shift();\n"
            "      this.active++;\n"
            "      Promise.resolve().then(fn).then(resolve, reject).finally(() => {\n"
            "        this.active--;\n"
            "        this._drain();\n"
            "      });\n"
            "    }\n"
            "  }\n"
            "}\nmodule.exports = { ConcurrentQueue };\n"
        ),
        "tests_code": (
            "const assert = require('assert');\n"
            "(async () => {\n"
            "  const q = new ConcurrentQueue(2);\n"
            "  const res = await Promise.all([q.enqueue(async () => 2), q.enqueue(async () => 4)]);\n"
            "  assert.deepStrictEqual(res, [2, 4]);\n"
            "  console.log('OK');\n"
            "})();"
        ),
    },
    {
        "task_id": "curated_py_safe_path",
        "language": "python",
        "style": "bugfix",
        "target_file": "sec_paths.py",
        "test_file": "test_sec_paths.py",
        "test_command": "python test_sec_paths.py",
        "prompt": (
            "Fix safe_join(root, rel_path) in sec_paths.py to resolve symlinks/dot-segments safely and "
            "raise ValueError if the resolved target escapes root, verifying with python test_sec_paths.py."
        ),
        "files": {
            "sec_paths.py": (
                "from pathlib import Path\n\n"
                "def safe_join(root: str | Path, rel_path: str) -> Path:\n"
                "    return Path(root) / rel_path\n"
            ),
            "test_sec_paths.py": (
                "import tempfile\nfrom pathlib import Path\nfrom sec_paths import safe_join\n"
                "with tempfile.TemporaryDirectory() as d:\n"
                "    p = safe_join(d, 'sub/file.txt')\n"
                "    assert p == Path(d).resolve() / 'sub' / 'file.txt'\n"
                "    for bad in ('../etc/passwd', '/abs/path', 'a/../../outside'):\n"
                "        try:\n            safe_join(d, bad)\n            raise AssertionError(bad)\n"
                "        except ValueError:\n            pass\n"
                "print('OK')\n"
            ),
        },
        "reference_code": (
            "from pathlib import Path\n\n"
            "def safe_join(root: str | Path, rel_path: str) -> Path:\n"
            "    if Path(rel_path).is_absolute():\n"
            "        raise ValueError(f'Absolute path blocked: {rel_path}')\n"
            "    base = Path(root).resolve()\n"
            "    target = (base / rel_path).resolve()\n"
            "    if target != base and base not in target.parents:\n"
            "        raise ValueError(f'Path traversal blocked: {rel_path}')\n"
            "    return target\n"
        ),
        "tests_code": (
            "import tempfile\n"
            "from pathlib import Path\n"
            "with tempfile.TemporaryDirectory() as d:\n"
            "    assert safe_join(d, 'sub/file.txt') == Path(d).resolve() / 'sub' / 'file.txt'\n"
            "    try:\n        safe_join(d, '../etc/passwd')\n        raise AssertionError('Expected ValueError')\n"
            "    except ValueError:\n        pass\n"
        ),
    },
    {
        "task_id": "curated_py_lru_eviction",
        "language": "python",
        "style": "bugfix",
        "target_file": "lru_cache.py",
        "test_file": "test_lru_cache.py",
        "test_command": "python test_lru_cache.py",
        "prompt": (
            "Fix LRUCache(capacity) in lru_cache.py so get() refreshes recency order and put() evicts "
            "the true least-recently-used key, verifying with python test_lru_cache.py."
        ),
        "files": {
            "lru_cache.py": (
                "from collections import OrderedDict\n\n"
                "class LRUCache:\n"
                "    def __init__(self, capacity: int):\n"
                "        self.capacity = capacity\n"
                "        self.cache = OrderedDict()\n"
                "    def get(self, key):\n"
                "        return self.cache.get(key)\n"
                "    def put(self, key, value) -> None:\n"
                "        self.cache[key] = value\n"
                "        if len(self.cache) > self.capacity:\n"
                "            self.cache.popitem(last=False)\n"
            ),
            "test_lru_cache.py": (
                "from lru_cache import LRUCache\n"
                "c = LRUCache(2)\n"
                "c.put('a', 1)\nc.put('b', 2)\n"
                "assert c.get('a') == 1\n"
                "c.put('c', 3)\n"
                "assert c.get('b') is None\n"
                "assert c.get('a') == 1 and c.get('c') == 3\n"
                "print('OK')\n"
            ),
        },
        "reference_code": (
            "from collections import OrderedDict\n\n"
            "class LRUCache:\n"
            "    def __init__(self, capacity: int):\n"
            "        self.capacity = max(1, capacity)\n"
            "        self.cache = OrderedDict()\n"
            "    def get(self, key):\n"
            "        if key not in self.cache:\n"
            "            return None\n"
            "        self.cache.move_to_end(key)\n"
            "        return self.cache[key]\n"
            "    def put(self, key, value) -> None:\n"
            "        if key in self.cache:\n"
            "            self.cache.move_to_end(key)\n"
            "        self.cache[key] = value\n"
            "        if len(self.cache) > self.capacity:\n"
            "            self.cache.popitem(last=False)\n"
        ),
        "tests_code": (
            "c = LRUCache(2)\nc.put('a', 1)\nc.put('b', 2)\n"
            "assert c.get('a') == 1\nc.put('c', 3)\n"
            "assert c.get('b') is None\nassert c.get('c') == 3\n"
        ),
    },
    {
        "task_id": "curated_js_html_sanitizer",
        "language": "javascript",
        "style": "bugfix",
        "target_file": "src/sanitize.js",
        "test_file": "tests/sanitize.test.js",
        "test_command": "node tests/sanitize.test.js",
        "prompt": (
            "Fix escapeHtml(text) and buildSafeAnchor(label, url) in src/sanitize.js to escape HTML entities "
            "and allow only http:// or https:// URLs, then verify with node tests/sanitize.test.js."
        ),
        "files": {
            "src/sanitize.js": (
                "function escapeHtml(text) { return String(text); }\n"
                "function buildSafeAnchor(label, url) { return `<a href=\"${url}\">${label}</a>`; }\n"
                "module.exports = { escapeHtml, buildSafeAnchor };\n"
            ),
            "tests/sanitize.test.js": (
                "const assert = require('assert');\n"
                "const { escapeHtml, buildSafeAnchor } = require('../src/sanitize');\n"
                "assert.strictEqual(escapeHtml('<b>\"a\" & \\'b\\'</b>'), '&lt;b&gt;&quot;a&quot; &amp; &#39;b&#39;&lt;/b&gt;');\n"
                "assert.strictEqual(buildSafeAnchor('<i>Go</i>', 'https://example.com'), '<a href=\"https://example.com\">&lt;i&gt;Go&lt;/i&gt;</a>');\n"
                "assert.throws(() => buildSafeAnchor('x', 'javascript:alert(1)'));\n"
                "console.log('OK');\n"
            ),
        },
        "reference_code": (
            "function escapeHtml(text) {\n"
            "  return String(text)\n"
            "    .replace(/&/g, '&amp;')\n"
            "    .replace(/</g, '&lt;')\n"
            "    .replace(/>/g, '&gt;')\n"
            "    .replace(/\"/g, '&quot;')\n"
            "    .replace(/'/g, '&#39;');\n"
            "}\n"
            "function buildSafeAnchor(label, url) {\n"
            "  const clean = String(url || '').trim();\n"
            "  if (!/^https?:\\/\\//i.test(clean)) throw new Error('Unsafe URL');\n"
            "  return `<a href=\"${escapeHtml(clean)}\">${escapeHtml(label)}</a>`;\n"
            "}\nmodule.exports = { escapeHtml, buildSafeAnchor };\n"
        ),
        "tests_code": (
            "const assert = require('assert');\n"
            "assert.strictEqual(escapeHtml('<a>'), '&lt;a&gt;');\n"
            "assert.throws(() => buildSafeAnchor('x', 'javascript:alert(1)'));\n"
            "console.log('OK');"
        ),
    },
    {
        "task_id": "curated_py_quoted_splitter",
        "language": "python",
        "style": "bugfix",
        "target_file": "parser_fields.py",
        "test_file": "test_parser_fields.py",
        "test_command": "python test_parser_fields.py",
        "prompt": (
            "Fix split_quoted_record(line) in parser_fields.py so quoted fields containing delimiters and doubled quotes (\"\") "
            "parse accurately as a stateful character parser, then verify with python test_parser_fields.py."
        ),
        "files": {
            "parser_fields.py": "def split_quoted_record(line: str, sep: str = ',') -> list[str]:\n    return line.split(sep)\n",
            "test_parser_fields.py": (
                "from parser_fields import split_quoted_record\n"
                "assert split_quoted_record('a,\"b,c\",d') == ['a', 'b,c', 'd']\n"
                "assert split_quoted_record('\"say \"\"hi\"\"\",x') == ['say \"hi\"', 'x']\n"
                "assert split_quoted_record('k,') == ['k', '']\n"
                "print('OK')\n"
            ),
        },
        "reference_code": (
            "def split_quoted_record(line: str, sep: str = ',') -> list[str]:\n"
            "    out: list[str] = []\n"
            "    buf: list[str] = []\n"
            "    in_quotes = False\n"
            "    i = 0\n"
            "    while i < len(line):\n"
            "        ch = line[i]\n"
            "        if ch == '\"':\n"
            "            if in_quotes and i + 1 < len(line) and line[i + 1] == '\"':\n"
            "                buf.append('\"')\n"
            "                i += 1\n"
            "            else:\n"
            "                in_quotes = not in_quotes\n"
            "        elif ch == sep and not in_quotes:\n"
            "            out.append(''.join(buf))\n"
            "            buf.clear()\n"
            "        else:\n"
            "            buf.append(ch)\n"
            "        i += 1\n"
            "    out.append(''.join(buf))\n"
            "    return out\n"
        ),
        "tests_code": (
            "assert split_quoted_record('a,\"b,c\",d') == ['a', 'b,c', 'd']\n"
            "assert split_quoted_record('\"say \"\"hi\"\"\",x') == ['say \"hi\"', 'x']\n"
        ),
    },
    {
        "task_id": "curated_py_deep_merge",
        "language": "python",
        "style": "multifile",
        "target_file": "cfg/merge.py",
        "test_file": "tests/test_merge.py",
        "test_command": "python tests/test_merge.py",
        "prompt": (
            "Explore cfg/ and tests/, fix merge_dicts(base, override) in cfg/merge.py to recursively merge nested dicts "
            "without mutating inputs, and verify with python tests/test_merge.py."
        ),
        "files": {
            "cfg/__init__.py": "",
            "cfg/merge.py": (
                "def merge_dicts(base: dict, override: dict) -> dict:\n"
                "    out = dict(base)\n"
                "    out.update(override)\n"
                "    return out\n"
            ),
            "tests/test_merge.py": (
                "from cfg.merge import merge_dicts\n"
                "a = {'db': {'host': 'localhost', 'port': 5432}, 'tags': ['x']}\n"
                "b = {'db': {'port': 6432}, 'debug': True}\n"
                "res = merge_dicts(a, b)\n"
                "assert res == {'db': {'host': 'localhost', 'port': 6432}, 'tags': ['x'], 'debug': True}\n"
                "assert a['db']['port'] == 5432\n"
                "print('OK')\n"
            ),
        },
        "reference_code": (
            "from copy import deepcopy\n\n"
            "def merge_dicts(base: dict, override: dict) -> dict:\n"
            "    out = deepcopy(base)\n"
            "    for k, v in override.items():\n"
            "        if k in out and isinstance(out[k], dict) and isinstance(v, dict):\n"
            "            out[k] = merge_dicts(out[k], v)\n"
            "        else:\n"
            "            out[k] = deepcopy(v)\n"
            "    return out\n"
        ),
        "tests_code": (
            "a = {'db': {'host': 'localhost', 'port': 5432}}\n"
            "assert merge_dicts(a, {'db': {'port': 6432}})['db'] == {'host': 'localhost', 'port': 6432}\n"
            "assert a['db']['port'] == 5432\n"
        ),
    },
]

_MOCK_PROBS: list[dict[str, Any]] = [
    {
        "task_id": "mock_py_bracket_balance",
        "language": "python",
        "prompt": "Fix is_balanced(expr) in brackets.py so nested (), [], {} validate accurately including empty strings and mismatched closers.",
        "files": {
            "brackets.py": "def is_balanced(expr: str) -> bool:\n    return expr.count('(') == expr.count(')')\n",
            "test_brackets.py": (
                "from brackets import is_balanced\n"
                "assert is_balanced('') is True\n"
                "assert is_balanced('{[()]}') is True\n"
                "assert is_balanced('([)]') is False\n"
                "assert is_balanced('((]') is False\n"
                "print('OK')\n"
            ),
        },
        "target_file": "brackets.py",
        "bad_fix": "def is_balanced(expr: str) -> bool:\n    return len(expr) % 2 == 0\n",
        "good_fix": (
            "def is_balanced(expr: str) -> bool:\n"
            "    pairs = {')': '(', ']': '[', '}': '{'}\n"
            "    stack = []\n"
            "    for ch in expr:\n"
            "        if ch in '([{':\n"
            "            stack.append(ch)\n"
            "        elif ch in pairs:\n"
            "            if not stack or stack.pop() != pairs[ch]:\n"
            "                return False\n"
            "    return not stack\n"
        ),
        "test_command": "python test_brackets.py",
    },
    {
        "task_id": "mock_js_flatten_unique",
        "language": "javascript",
        "prompt": "Fix flattenUnique(arr) in array_utils.js to deeply flatten nested arrays and preserve first-seen unique order.",
        "files": {
            "array_utils.js": "function flattenUnique(arr) {\n  return arr;\n}\nmodule.exports = { flattenUnique };\n",
            "test_array.js": (
                "const assert = require('assert');\n"
                "const { flattenUnique } = require('./array_utils');\n"
                "assert.deepStrictEqual(flattenUnique([1, [2, [1, 3]], 2, [4]]), [1, 2, 3, 4]);\n"
                "console.log('OK');\n"
            ),
        },
        "target_file": "array_utils.js",
        "bad_fix": "function flattenUnique(arr) {\n  return [...new Set(arr.flat())];\n}\nmodule.exports = { flattenUnique };\n",
        "good_fix": (
            "function flattenUnique(arr) {\n"
            "  const seen = new Set();\n"
            "  const out = [];\n"
            "  function walk(x) {\n"
            "    if (Array.isArray(x)) { x.forEach(walk); return; }\n"
            "    if (!seen.has(x)) { seen.add(x); out.push(x); }\n"
            "  }\n"
            "  walk(arr);\n"
            "  return out;\n"
            "}\n"
            "module.exports = { flattenUnique };\n"
        ),
        "test_command": "node test_array.js",
    },
    {
        "task_id": "mock_py_topological_order",
        "language": "python",
        "prompt": "Fix topo_sort(num_nodes, edges) in graph.py so DAG dependencies return a valid topological order and cycles raise ValueError.",
        "files": {
            "graph.py": "def topo_sort(num_nodes: int, edges: list[tuple[int, int]]) -> list[int]:\n    return list(range(num_nodes))\n",
            "test_graph.py": (
                "from graph import topo_sort\n"
                "order = topo_sort(4, [(0, 1), (0, 2), (1, 3), (2, 3)])\n"
                "pos = {v: i for i, v in enumerate(order)}\n"
                "assert len(order) == 4 and pos[0] < pos[1] < pos[3] and pos[0] < pos[2] < pos[3]\n"
                "try:\n"
                "    topo_sort(2, [(0, 1), (1, 0)])\n"
                "    raise AssertionError('Expected ValueError')\n"
                "except ValueError:\n"
                "    pass\n"
                "print('OK')\n"
            ),
        },
        "target_file": "graph.py",
        "bad_fix": "def topo_sort(num_nodes: int, edges: list[tuple[int, int]]) -> list[int]:\n    return list(range(num_nodes - 1, -1, -1))\n",
        "good_fix": (
            "from collections import deque\n\n"
            "def topo_sort(num_nodes: int, edges: list[tuple[int, int]]) -> list[int]:\n"
            "    adj = [[] for _ in range(num_nodes)]\n"
            "    indeg = [0] * num_nodes\n"
            "    for u, v in edges:\n"
            "        adj[u].append(v)\n"
            "        indeg[v] += 1\n"
            "    q = deque(i for i in range(num_nodes) if indeg[i] == 0)\n"
            "    out = []\n"
            "    while q:\n"
            "        cur = q.popleft()\n"
            "        out.append(cur)\n"
            "        for nxt in adj[cur]:\n"
            "            indeg[nxt] -= 1\n"
            "            if indeg[nxt] == 0:\n"
            "                q.append(nxt)\n"
            "    if len(out) != num_nodes:\n"
            "        raise ValueError('Cycle detected')\n"
            "    return out\n"
        ),
        "test_command": "python test_graph.py",
    },
]


def _load_checkpoint(ckpt_path: Path) -> set[str]:
    if not ckpt_path.exists():
        return set()
    try:
        data = json.loads(ckpt_path.read_text(encoding="utf-8"))
        return set(data.get("completed_ids") or [])
    except (OSError, json.JSONDecodeError):
        return set()


def _save_checkpoint(ckpt_path: Path, completed_ids: set[str], stats: dict[str, int]) -> None:
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = ckpt_path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps({"completed_ids": sorted(completed_ids), "stats": stats}, indent=2),
        encoding="utf-8",
    )
    tmp.replace(ckpt_path)


def _make_mistral_call_id(seq: int) -> str:
    """Return a strict 9-char alphanumeric tool_call_id required by Mistral Tekken templates."""
    return f"varm{seq % 100000:05d}"


def _coerce_args_dict(raw_args: Any) -> dict[str, Any]:
    if isinstance(raw_args, dict):
        return raw_args
    if isinstance(raw_args, str) and raw_args.strip():
        try:
            parsed = json.loads(raw_args)
            return parsed if isinstance(parsed, dict) else {}
        except json.JSONDecodeError:
            return {}
    return {}


def _normalize_message(msg: dict[str, Any], tool_format: str = "native", id_map: dict[str, str] | None = None, counter: list[int] | None = None) -> dict[str, Any]:
    """Normalize tool calls into Mistral-native tool_calls/tool turns or Qwen3 XML format."""
    role = str(msg.get("role") or "user")
    mapping = id_map if id_map is not None else {}
    seq = counter if counter is not None else [0]

    if role == "tool":
        name = str(msg.get("name") or "tool")
        content = truncate_tool_output(
            str(msg.get("content") or ""),
            hint="Use read_file with start_line/end_line or a narrower search.",
        )
        if tool_format == "xml":
            return {"role": "user", "content": f'<tool_result name="{name}">\n{content}\n</tool_result>'}
        raw_tid = str(msg.get("tool_call_id") or "")
        tid = mapping.get(raw_tid)
        if not tid:
            seq[0] += 1
            tid = _make_mistral_call_id(seq[0])
        return {"role": "tool", "tool_call_id": tid, "name": name, "content": content}

    content = str(msg.get("content") or "").strip()
    if role == "assistant" and msg.get("tool_calls"):
        calls = parse_tool_calls(msg)
        if tool_format == "xml":
            xml_parts = [
                f'<tool_call>{json.dumps({"name": name, "arguments": args}, ensure_ascii=False)}</tool_call>'
                for _, name, args in calls
            ]
            joined = "\n".join(xml_parts)
            content = f"{content}\n{joined}".strip() if content else joined
            return {"role": role, "content": content}
        native_calls: list[dict[str, Any]] = []
        for raw_id, name, args in calls:
            seq[0] += 1
            norm_id = _make_mistral_call_id(seq[0])
            if raw_id:
                mapping[str(raw_id)] = norm_id
            native_calls.append(
                {
                    "id": norm_id,
                    "type": "function",
                    "function": {"name": name, "arguments": _coerce_args_dict(args)},
                }
            )
        return {"role": "assistant", "content": content, "tool_calls": native_calls}

    return {"role": role, "content": content}


def format_agent_messages(messages: list[dict[str, Any]], tool_format: str = "native") -> list[dict[str, Any]]:
    """Convert raw agent loop trace into validated Devstral native or Qwen3 XML turns."""
    out: list[dict[str, Any]] = [{"role": "system", "content": VARMAAN_SYSTEM_PROMPT}]
    id_map: dict[str, str] = {}
    counter = [0]
    for msg in messages:
        if msg.get("role") == "system":
            continue
        norm = _normalize_message(msg, tool_format=tool_format, id_map=id_map, counter=counter)
        if norm.get("content") or norm.get("tool_calls"):
            out.append(norm)
    return out


def format_qwen3_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Backward-compatible helper returning Qwen3 XML chat turns."""
    return format_agent_messages(messages, tool_format="xml")


def is_valid_training_record(messages: list[dict[str, Any]], min_assistant_chars: int = 30) -> bool:
    """Reject trivial, empty, or malformed native/XML tool-call traces."""
    if len(messages) < 3:
        return False
    assistant_msgs = [m for m in messages if m.get("role") == "assistant"]
    if not assistant_msgs:
        return False
    total_chars = 0
    for m in assistant_msgs:
        txt = str(m.get("content") or "")
        if "<tool_call>" in txt and "</tool_call>" not in txt:
            return False
        tcalls = m.get("tool_calls") or []
        total_chars += len(txt)
        for call in tcalls:
            fn = call.get("function") if isinstance(call, dict) else None
            if not isinstance(fn, dict) or not fn.get("name"):
                return False
            total_chars += len(json.dumps(fn, ensure_ascii=False))
    if total_chars < min_assistant_chars:
        return False
    return str(messages[-1].get("role") or "") == "assistant"


def _inject_realistic_bug(ref_code: str) -> str | None:
    """Create a plausible defective copy of reference code for real traceback repair traces."""
    has_while = "while " in ref_code
    swaps = [
        (" == ", " != "),
        ("return True", "return False"),
        ("return False", "return True"),
        (".append(", ".insert(0, "),
        ("range(len(", "range(1, len("),
    ]
    if not has_while:
        swaps = [(" >= ", " > "), (" <= ", " < "), (" + 1", " - 1"), (" - 1", " + 1")] + swaps
    for old, new in swaps:
        if old in ref_code:
            return ref_code.replace(old, new, 1)
    lines = ref_code.splitlines()
    for idx, line in enumerate(lines):
        if line.lstrip().startswith("return ") and len(lines) >= 2:
            lines[idx] = line[: len(line) - len(line.lstrip())] + "return None"
            return "\n".join(lines) + ("\n" if ref_code.endswith("\n") else "")
    return None


def _load_mbpp_all_splits(limit: int) -> list[dict[str, Any]]:
    """Load all non-HumanEval MBPP splits (train, validation, test, prompt) cleanly."""
    from datasets import load_dataset  # type: ignore

    problems: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for split_name in ("train", "validation", "test", "prompt"):
        if len(problems) >= limit:
            break
        try:
            ds = load_dataset("google-research-datasets/mbpp", "full", split=split_name, streaming=True)
        except Exception:
            ds = load_dataset("google-research-datasets/mbpp", split=split_name, streaming=True)
        for idx, row in enumerate(ds):
            if len(problems) >= limit:
                break
            prompt = str(row.get("prompt") or row.get("text") or "").strip()
            test_list = row.get("test_list") or []
            ref_code = str(row.get("code") or "").strip()
            setup_code = str(row.get("test_setup_code") or "").strip()
            tid = f"mbpp_{split_name}_{row.get('task_id') or idx}"
            if not prompt or not ref_code or not test_list or tid in seen_ids:
                continue
            seen_ids.add(tid)
            test_body = "\n".join(str(t) for t in test_list)
            prefix = f"{setup_code}\n" if setup_code else ""
            mod_name = "pkg_solution" if len(problems) % 4 == 3 else "solution"
            test_rel = "tests/test_pkg.py" if mod_name == "pkg_solution" else "test_solution.py"
            sol_rel = "src/pkg_solution.py" if mod_name == "pkg_solution" else "solution.py"
            entry_test = (
                f"{prefix}import sys, pathlib\nsys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'src'))\n"
                f"from {mod_name} import *\n{test_body}\nprint('OK')\n"
                if mod_name == "pkg_solution"
                else f"{prefix}from solution import *\n{test_body}\nprint('OK')\n"
            )
            test_cmd = f"python {test_rel}"
            problems.append(
                {
                    "task_id": tid,
                    "language": "python",
                    "prompt": (
                        f"{prompt}\nLocate the repository files, implement or repair the code cleanly, and verify with {test_cmd}."
                        if mod_name == "pkg_solution"
                        else f"{prompt}\nImplement/fix the required code in solution.py and verify with python test_solution.py."
                    ),
                    "files": {sol_rel: "# Implement solution here\n", test_rel: entry_test},
                    "target_file": sol_rel,
                    "test_file": test_rel,
                    "test_command": test_cmd,
                    "reference_code": ref_code,
                    "tests_code": f"{prefix}{test_body}",
                    "style": "multifile" if mod_name == "pkg_solution" else ("bugfix" if len(problems) % 3 == 1 else "direct"),
                }
            )
    return problems


def _extract_msg_text(raw: Any) -> str:
    """Extract clean text from either string or OpenAI/Anthropic multi-part content blocks."""
    if isinstance(raw, list):
        parts = []
        for item in raw:
            if isinstance(item, dict):
                parts.append(str(item.get("text") or item.get("content") or ""))
            else:
                parts.append(str(item or ""))
        return "\n".join(p for p in parts if p).strip()
    return str(raw or "").strip()


def _convert_swe_smith_trajectory(raw_msgs: Any) -> list[dict[str, Any]] | None:
    """Map and condense a resolved SWE-smith / OpenHands trajectory into Varmaan's Tekken tool schema."""
    if isinstance(raw_msgs, str):
        try:
            raw_msgs = json.loads(raw_msgs)
        except json.JSONDecodeError:
            return None
    if not isinstance(raw_msgs, list) or len(raw_msgs) < 4:
        return None

    user_issue = ""
    steps: list[dict[str, Any]] = []
    idx = 0
    total_len = len(raw_msgs)

    while idx < total_len:
        msg = raw_msgs[idx]
        idx += 1
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role") or "")
        if role == "system":
            continue
        if role == "user":
            txt = _extract_msg_text(msg.get("content"))
            if txt and not user_issue:
                user_issue = txt[:1100] + ("\n... [issue truncated] ..." if len(txt) > 1100 else "")
            continue
        if role != "assistant" or not user_issue:
            continue

        txt = _extract_msg_text(msg.get("content")) or _extract_msg_text(msg.get("thought"))
        if len(txt) > 600:
            txt = txt[:580] + "..."
        tcalls = msg.get("tool_calls") or []
        mapped_calls: list[dict[str, Any]] = []
        cid_to_name: dict[str, str] = {}
        is_edit = False
        is_verify = False
        unsupported = False

        for c_idx, call in enumerate(tcalls):
            fn = (call.get("function") or {}) if isinstance(call, dict) else {}
            cname = str(fn.get("name") or "")
            cargs = _coerce_args_dict(fn.get("arguments"))
            cid = str(call.get("id") or f"swe_{len(steps)}_{c_idx}")
            if cname in {"submit", "finish", "think"}:
                continue
            if cname in {"bash", "execute_bash"} and isinstance(cargs.get("command"), str):
                cmd = cargs["command"].strip()
                if not cmd or len(cmd) > 900:
                    unsupported = True
                    break
                mapped_name, mapped_args = "run_command", {"command": cmd}
                if any(k in cmd.lower() for k in ("pytest", "unittest", "python -m", "test", "git diff")):
                    is_verify = True
            elif cname in {"str_replace_editor", "str_replace_based_edit_tool"}:
                sub = str(cargs.get("command") or "")
                path = str(cargs.get("path") or "")
                if not path:
                    unsupported = True
                    break
                if sub == "view":
                    rng = cargs.get("view_range")
                    s_line = int(rng[0]) if isinstance(rng, list) and len(rng) >= 1 else 1
                    e_line = int(rng[1]) if isinstance(rng, list) and len(rng) >= 2 and int(rng[1]) > 0 else s_line + 119
                    mapped_name, mapped_args = "read_file", {"path": path, "start_line": max(1, s_line), "end_line": max(1, e_line)}
                elif sub == "create" and isinstance(cargs.get("file_text"), str):
                    if len(cargs["file_text"]) > 2200:
                        unsupported = True
                        break
                    mapped_name, mapped_args = "write_file", {"path": path, "content": cargs["file_text"]}
                    is_edit = True
                elif sub == "str_replace" and isinstance(cargs.get("old_str"), str) and isinstance(cargs.get("new_str"), str):
                    if len(cargs["old_str"]) > 1500 or len(cargs["new_str"]) > 1500:
                        unsupported = True
                        break
                    mapped_name, mapped_args = "patch_file", {"path": path, "target": cargs["old_str"], "replacement": cargs["new_str"]}
                    is_edit = True
                else:
                    unsupported = True
                    break
            else:
                unsupported = True
                break

            cid_to_name[cid] = mapped_name
            mapped_calls.append({"id": cid, "type": "function", "function": {"name": mapped_name, "arguments": mapped_args}})

        # Consume matching consecutive tool responses for this assistant step.
        tool_msgs: list[dict[str, Any]] = []
        matched_ids: set[str] = set()
        while idx < total_len and isinstance(raw_msgs[idx], dict) and str(raw_msgs[idx].get("role") or "") == "tool":
            tmsg = raw_msgs[idx]
            idx += 1
            raw_tcid = tmsg.get("tool_call_id")
            if not raw_tcid and isinstance(tmsg.get("tool_call_ids"), list) and tmsg["tool_call_ids"]:
                raw_tcid = tmsg["tool_call_ids"][0]
            tcid = str(raw_tcid or "")
            if tcid in cid_to_name and tcid not in matched_ids:
                matched_ids.add(tcid)
                obs = truncate_tool_output(
                    _extract_msg_text(tmsg.get("content")) or "(no output)",
                    max_lines=32,
                    max_chars=900,
                    hint="Use read_file with start_line/end_line or a narrower search.",
                )
                tool_msgs.append({"role": "tool", "tool_call_id": tcid, "name": cid_to_name[tcid], "content": obs})

        if unsupported or not mapped_calls or len(tool_msgs) != len(mapped_calls):
            continue
        steps.append(
            {
                "assistant": {"role": "assistant", "content": txt, "tool_calls": mapped_calls},
                "tools": tool_msgs,
                "is_edit": is_edit,
                "is_verify": is_verify,
            }
        )

    if not user_issue or len(steps) < 2 or not any(s["is_edit"] for s in steps):
        return None

    # Keep highest-signal chronological slice: early explore + all edits + final verify (capped at 7 steps).
    chosen: list[int] = []
    for k in range(min(2, len(steps))):
        chosen.append(k)
    for k, st in enumerate(steps):
        if st["is_edit"] and k not in chosen:
            chosen.append(k)
    if (len(steps) - 1) not in chosen:
        chosen.append(len(steps) - 1)
    chosen = sorted(set(chosen))

    # If still > 7 steps or too many chars, keep all edit steps + final verify, trimming non-edit explores.
    if len(chosen) > 7:
        must = [k for k in chosen if steps[k]["is_edit"] or k == len(steps) - 1]
        opt = [k for k in chosen if k not in must]
        chosen = sorted((must + opt[: max(0, 7 - len(must))])[-7:])

    def _materialize(indices: list[int], issue_text: str) -> list[dict[str, Any]]:
        seq: list[dict[str, Any]] = [{"role": "user", "content": issue_text}]
        for k in indices:
            seq.append(steps[k]["assistant"])
            seq.extend(steps[k]["tools"])
        seq.append({"role": "assistant", "content": "Applied the verified fix and confirmed the test suite passes."})
        return seq

    cleaned = _materialize(chosen, user_issue)
    while sum(len(json.dumps(m, ensure_ascii=False)) for m in cleaned) > 10500 and len(chosen) > 2:
        drop_candidates = [k for k in chosen[:-1] if not steps[k]["is_edit"]]
        if not drop_candidates:
            drop_candidates = [chosen[0]]
        chosen.remove(drop_candidates[0])
        cleaned = _materialize(chosen, user_issue[:800])

    if sum(len(json.dumps(m, ensure_ascii=False)) for m in cleaned) > 10500:
        return None
    if not any(m.get("role") == "assistant" and m.get("tool_calls") for m in cleaned):
        return None
    return cleaned


def _load_swe_smith_resolved(limit: int) -> list[dict[str, Any]]:
    """Load strictly resolved real-repo SWE-smith and SWE-Gym trajectories."""
    if limit <= 0:
        return []
    from datasets import load_dataset  # type: ignore

    out: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    sources = [
        ("SWE-bench/SWE-smith-trajectories", "tool", True),
    ]
    for repo_id, split_name, require_resolved in sources:
        if len(out) >= limit:
            break
        try:
            ds = load_dataset(repo_id, split=split_name, streaming=True)
        except Exception:
            continue
        seen = 0
        for idx, row in enumerate(ds):
            seen += 1
            if len(out) >= limit or seen > max(limit * 4, 1500):
                break
            if require_resolved and row.get("resolved") is not True:
                continue
            if not require_resolved and row.get("resolved") is False:
                continue
            raw_msgs = row.get("messages") or row.get("history")
            msgs = _convert_swe_smith_trajectory(raw_msgs)
            if not msgs:
                continue
            tid = f"swe_{repo_id.split('/')[0].lower()}_{row.get('instance_id') or idx}"
            if tid in seen_ids:
                continue
            seen_ids.add(tid)
            out.append(
                {
                    "task_id": str(tid),
                    "language": "python",
                    "source": repo_id,
                    "prebuilt_messages": msgs,
                    "tests_code": "assert True",
                }
            )
    return out


def _build_stdin_stdout_harness(cases: list[tuple[str, str]]) -> str:
    """Wrap competitive-programming stdin/stdout cases into a standalone test_solution.py."""
    encoded = json.dumps(cases[:8], ensure_ascii=False)
    return (
        "import json, subprocess, sys\n\n"
        f"_CASES = json.loads({encoded!r})\n"
        "for idx, (inp, exp) in enumerate(_CASES):\n"
        "    proc = subprocess.run([sys.executable, 'solution.py'], input=inp, text=True, capture_output=True, timeout=4)\n"
        "    assert proc.returncode == 0, f'Case {idx} exited {proc.returncode}: {proc.stderr[:240]}'\n"
        "    got = '\\n'.join(ln.rstrip() for ln in proc.stdout.strip().splitlines())\n"
        "    want = '\\n'.join(ln.rstrip() for ln in str(exp).strip().splitlines())\n"
        "    assert got == want, f'Case {idx} mismatch: got={got[:120]!r} want={want[:120]!r}'\n"
        "print('OK')\n"
    )


def _load_bigcodebench_hard(limit: int) -> list[dict[str, Any]]:
    """Stream hard library/multi-constraint tasks from bigcode/bigcodebench."""
    if limit <= 0:
        return []
    import ast
    from datasets import load_dataset  # type: ignore

    ds = None
    for split_name in ("v0.1.2", "v0.1.1", "v0.1.0_hf", "train"):
        try:
            ds = load_dataset("bigcode/bigcodebench", split=split_name, streaming=True)
            break
        except Exception:
            continue
    if ds is None:
        return []

    out: list[dict[str, Any]] = []
    for idx, row in enumerate(ds):
        if len(out) >= limit:
            break
        prompt = str(row.get("complete_prompt") or row.get("instruct_prompt") or "").strip()
        ref = str(row.get("canonical_solution") or "").strip()
        test_code = str(row.get("test") or "").strip()
        code_prompt = str(row.get("code_prompt") or "").strip()
        if not prompt or not ref or not test_code:
            continue
        if code_prompt and not ref.lstrip().startswith(("def ", "import ", "from ")):
            indented_ref = ref if ref.startswith((" ", "\t")) else "\n".join(("    " + ln if ln.strip() else ln) for ln in ref.splitlines())
            full_ref = f"{code_prompt}\n{indented_ref}".strip()
        else:
            full_ref = ref
        try:
            ast.parse(full_ref)
        except SyntaxError:
            continue

        test_body = (
            f"from solution import *\n\n{test_code}\n\n"
            "if __name__ == '__main__':\n"
            "    import unittest\n"
            "    res = unittest.main(exit=False, verbosity=1)\n"
            "    assert res.result.wasSuccessful()\n"
            "    print('OK')\n"
        )
        tid = f"bcb_{row.get('task_id') or idx}".replace("/", "_")
        out.append(
            {
                "task_id": tid,
                "language": "python",
                "source": "bigcode/bigcodebench",
                "prompt": f"{prompt}\n\nImplement the full solution in `solution.py` and verify it passes `python test_solution.py`.",
                "files": {"solution.py": f"{code_prompt}\n    pass\n" if code_prompt else "# Implement solution here\n", "test_solution.py": test_body},
                "target_file": "solution.py",
                "test_file": "test_solution.py",
                "test_command": "python test_solution.py",
                "reference_code": full_ref,
                "tests_code": test_body,
                "style": "bugfix" if len(out) % 3 == 1 else "direct",
            }
        )
    return out


def _extract_prime_cases(raw_verif: Any) -> list[tuple[str, str]]:
    """Extract stdin/stdout test pairs from PrimeIntellect/open-r1 verification_info."""
    obj = raw_verif
    if isinstance(obj, str):
        try:
            obj = json.loads(obj)
        except json.JSONDecodeError:
            return []
    if not isinstance(obj, dict):
        return []
    raw_cases = obj.get("test_cases") or obj.get("inputs_outputs") or []
    if isinstance(raw_cases, dict):
        inps = raw_cases.get("inputs") or []
        outs = raw_cases.get("outputs") or []
        return [(str(i), str(o)) for i, o in zip(inps, outs) if len(str(i)) <= 6000 and len(str(o)) <= 6000]
    pairs: list[tuple[str, str]] = []
    if isinstance(raw_cases, list):
        for tc in raw_cases:
            if not isinstance(tc, dict):
                continue
            tc_type = str(tc.get("type") or "stdin_stdout").lower()
            if "stdin" not in tc_type and "std" not in tc_type and tc_type:
                continue
            inp = tc.get("input")
            out = tc.get("output")
            if inp is not None and out is not None and len(str(inp)) <= 6000 and len(str(out)) <= 6000:
                pairs.append((str(inp), str(out)))
    return pairs


def _load_codecontests_hard(limit: int) -> list[dict[str, Any]]:
    """Stream hard algorithmic tasks with real public+hidden stdin/stdout test suites (Parquet-safe)."""
    if limit <= 0:
        return []
    import ast
    from datasets import load_dataset  # type: ignore

    out: list[dict[str, Any]] = []
    # Pure Parquet datasets first (avoids legacy loading scripts broken on datasets>=3.2).
    candidates = [
        ("open-r1/verifiable-coding-problems-python", "train", "prime"),
        ("PrimeIntellect/verifiable-coding-problems", "train", "prime"),
        ("deepmind/code_contests", "train", "code_contests"),
    ]
    for ds_name, split_name, fmt in candidates:
        if len(out) >= limit:
            break
        try:
            ds = load_dataset(ds_name, split=split_name, streaming=True)
        except Exception:
            continue
        seen = 0
        for idx, row in enumerate(ds):
            seen += 1
            if len(out) >= limit or seen > max(limit * 4, 1500):
                break
            prompt = str(row.get("prompt") or row.get("question") or row.get("description") or "").strip()
            if not prompt or len(prompt) > 2600:
                continue
            ref = ""
            cases: list[tuple[str, str]] = []
            if fmt == "prime":
                ref = str(row.get("gold_standard_solution") or "").strip()
                cases = _extract_prime_cases(row.get("verification_info"))
            else:
                sols = row.get("solutions") or {}
                langs = sols.get("language") or []
                codes = sols.get("solution") or []
                for lg, cd in zip(langs, codes):
                    try:
                        lg_id = int(lg)
                    except (TypeError, ValueError):
                        continue
                    if lg_id in (1, 3) and len(str(cd).strip()) >= 60:
                        ref = str(cd).strip()
                        break
                for bucket_key in ("public_tests", "private_tests"):
                    tb = row.get(bucket_key) or {}
                    for i, o in zip(tb.get("input") or [], tb.get("output") or []):
                        if len(str(i)) <= 6000 and len(str(o)) <= 6000:
                            cases.append((str(i), str(o)))
            if not ref or len(cases) < 2 or ("input(" not in ref and "sys.stdin" not in ref):
                continue
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", SyntaxWarning)
                    ast.parse(ref)
            except SyntaxError:
                continue
            harness = _build_stdin_stdout_harness(cases)
            tid = f"hard_{ds_name.split('/')[-1].lower()}_{idx}"
            out.append(
                {
                    "task_id": tid,
                    "language": "python",
                    "source": ds_name,
                    "prompt": f"{prompt}\n\nWrite a complete Python 3 CLI program in `solution.py` reading from stdin and verify with `python test_solution.py`.",
                    "files": {"solution.py": "# Implement stdin/stdout solution here\n", "test_solution.py": harness},
                    "target_file": "solution.py",
                    "test_file": "test_solution.py",
                    "test_command": "python test_solution.py",
                    "reference_code": ref,
                    "tests_code": harness,
                    "style": "bugfix" if len(out) % 3 == 1 else "direct",
                }
            )
    return out


def _load_hf_problems(
    dataset_name: str,
    split: str,
    limit: int,
    v2_mix: bool = False,
    include_mbpp: bool = False,
) -> list[dict[str, Any]]:
    """Load strictly hard test-verified coding problems and resolved SWE trajectories from Hugging Face."""
    try:
        from datasets import load_dataset  # type: ignore
    except ImportError as exc:
        raise RuntimeError("Install requirements.cloud.txt (`datasets`) or run with --self-test.") from exc

    if v2_mix:
        curated = list(_CURATED_AGENTIC_PROBS)
        pool_target = max(limit, int(limit * 1.6))
        remaining = max(0, pool_target - len(curated))
        swe_cap = int(remaining * 0.30)
        swe_probs = _load_swe_smith_resolved(swe_cap)
        hard_need = max(0, remaining - len(swe_probs))
        bcb_cap = int(hard_need * 0.60)
        bcb_probs = _load_bigcodebench_hard(bcb_cap)
        cc_probs = _load_codecontests_hard(max(0, hard_need - len(bcb_probs)))
        # Tag ~30% of direct-generation coding problems as pure no-tool completions to preserve zero-shot coding precision.
        code_pool = bcb_probs + cc_probs
        for idx, item in enumerate(code_pool):
            if idx % 3 == 0 and item.get("style") != "bugfix":
                item["style"] = "direct_no_tools"
        # Interleave sources round-robin so every prefix slice matches the target ratio.
        interleaved: list[dict[str, Any]] = []
        streams = [s for s in (bcb_probs, swe_probs, cc_probs) if s]
        max_len = max((len(s) for s in streams), default=0)
        for pos in range(max_len):
            for s in streams:
                if pos < len(s):
                    interleaved.append(s[pos])
        combined = curated + interleaved
        if include_mbpp and len(combined) < pool_target:
            combined.extend(_load_mbpp_all_splits(pool_target - len(combined)))
        return combined

    ds = load_dataset(dataset_name, split=split, streaming=True)
    problems: list[dict[str, Any]] = []
    for idx, row in enumerate(ds):
        if len(problems) >= limit:
            break
        prompt = str(row.get("prompt") or row.get("text") or row.get("question") or row.get("query") or "").strip()
        test_list = row.get("test_list") or []
        test_code = str(row.get("test") or "").strip()
        ref_code = str(row.get("code") or row.get("canonical_solution") or row.get("answer") or "").strip()
        setup_code = str(row.get("test_setup_code") or "").strip()

        if not prompt:
            continue

        if (isinstance(test_list, list) and test_list) or test_code:
            test_body = "\n".join(str(t) for t in test_list) if isinstance(test_list, list) and test_list else test_code
            prefix = f"{setup_code}\n" if setup_code else ""
            entry_test = f"{prefix}from solution import *\n{test_body}\nprint('OK')\n"
            problems.append(
                {
                    "task_id": str(row.get("task_id") or f"hf_{idx}"),
                    "language": "python",
                    "prompt": f"{prompt}\nImplement/fix the required code in solution.py and verify with python test_solution.py.",
                    "files": {
                        "solution.py": "# Implement solution here\n",
                        "test_solution.py": entry_test,
                    },
                    "target_file": "solution.py",
                    "test_file": "test_solution.py",
                    "test_command": "python test_solution.py",
                    "reference_code": ref_code,
                    "tests_code": f"{prefix}{test_body}",
                    "style": "direct",
                }
            )
        elif ref_code and len(ref_code) >= 80:
            problems.append(
                {
                    "task_id": str(row.get("task_id") or f"hf_qa_{idx}"),
                    "language": str(row.get("lang") or "multi"),
                    "prompt": prompt,
                    "reference_answer": ref_code,
                }
            )
    return problems


def build_bugfix_hf_trace(prob: dict[str, Any], workspace: Path) -> tuple[bool, list[dict[str, Any]]]:
    """Build an authentic fail-with-traceback -> patch/write fix -> verify-pass trajectory."""
    ref = str(prob.get("reference_code") or "").strip()
    target_rel = str(prob.get("target_file") or "solution.py")
    test_rel = str(prob.get("test_file") or "test_solution.py")
    buggy = _inject_realistic_bug(ref)
    if not buggy or buggy == ref:
        return build_direct_hf_trace(prob, workspace)

    # Confirm the injected bug genuinely fails in the sandbox before recording a repair trace.
    target_path = workspace / target_rel
    target_path.parent.mkdir(parents=True, exist_ok=True)
    target_path.write_text(buggy, encoding="utf-8")
    pre_sb = run_tests_in_workspace(workspace, prob["test_command"], timeout=12)
    if pre_sb.passed:
        target_path.write_text("# Implement solution here\n", encoding="utf-8")
        return build_direct_hf_trace(prob, workspace)

    # Use patch_file when a unique changed block exists, else clean write_file repair.
    bug_lines = buggy.splitlines()
    ref_lines = ref.splitlines()
    diff_idx = [i for i in range(min(len(bug_lines), len(ref_lines))) if bug_lines[i] != ref_lines[i]]
    can_patch = (
        len(diff_idx) == 1
        and len(bug_lines) == len(ref_lines)
        and buggy.count(bug_lines[diff_idx[0]]) == 1
    )
    state = {"turn": 0}

    def repair_chat(messages: list[dict[str, Any]], tools: Any = None) -> dict[str, Any]:
        del messages, tools
        state["turn"] += 1
        t = state["turn"]
        if t == 1:
            return {
                "role": "assistant",
                "content": f"Let me inspect `{target_rel}` and `{test_rel}` first.",
                "tool_calls": [
                    {"id": "r1", "function": {"name": "read_file", "arguments": {"path": target_rel, "start_line": 1, "end_line": 120}}}
                ],
            }
        if t == 2:
            return {
                "role": "assistant",
                "content": "Let me run the test suite to see the exact failing traceback.",
                "tool_calls": [
                    {"id": "r2", "function": {"name": "run_command", "arguments": {"command": prob["test_command"]}}}
                ],
            }
        if t == 3:
            if can_patch:
                idx0 = diff_idx[0]
                return {
                    "role": "assistant",
                    "content": f"The test traceback points to `{bug_lines[idx0].strip()}`. Let me patch that line cleanly.",
                    "tool_calls": [
                        {
                            "id": "r3",
                            "function": {
                                "name": "patch_file",
                                "arguments": {"path": target_rel, "target": bug_lines[idx0], "replacement": ref_lines[idx0]},
                            },
                        }
                    ],
                }
            return {
                "role": "assistant",
                "content": f"The failing test reveals a logic bug in `{target_rel}`. Let me update it and re-verify.",
                "tool_calls": [
                    {"id": "r3", "function": {"name": "write_file", "arguments": {"path": target_rel, "content": ref}}}
                ],
            }
        if t == 4:
            return {
                "role": "assistant",
                "content": "Re-running the test suite to verify the fix passes.",
                "tool_calls": [
                    {"id": "r4", "function": {"name": "run_command", "arguments": {"command": prob["test_command"]}}}
                ],
            }
        return {"role": "assistant", "content": f"Fixed the defect in `{target_rel}` and verified `{prob['test_command']}` passes."}

    agent = VarmaanAgent(workspace, repair_chat, max_steps=7)
    res = agent.run(prob["prompt"], verify_command=prob["test_command"])
    return res.success, res.messages


def build_direct_code_completion_trace(prob: dict[str, Any], workspace: Path) -> tuple[bool, list[dict[str, Any]]]:
    """Build a verified pure-coding completion example (no tools) to prevent HumanEval/direct-code drift."""
    ref = str(prob.get("reference_code") or "").strip()
    if not ref:
        return False, []
    target_rel = str(prob.get("target_file") or "solution.py")
    target = workspace / target_rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(ref, encoding="utf-8")
    lang = "javascript" if str(prob.get("language") or "python").lower() in {"javascript", "js", "node"} else "python"
    raw_task = str(prob.get("prompt") or "").split("\nImplement/fix the required code")[0].strip()
    user_msg = (
        f"{raw_task}\n\nOutput ONLY one valid ```{lang} code block containing the complete working implementation."
    )
    msgs = [
        {"role": "system", "content": f"You are a precise {lang} software engineer."},
        {"role": "user", "content": user_msg},
        {"role": "assistant", "content": f"```{lang}\n{ref}\n```"},
    ]
    return True, msgs


def build_direct_hf_trace(prob: dict[str, Any], workspace: Path) -> tuple[bool, list[dict[str, Any]]]:
    """Build a test-verified Varmaan agent trajectory from a Hugging Face reference solution."""
    ref = str(prob.get("reference_code") or "").strip()
    if not ref:
        return False, []
    target_rel = str(prob.get("target_file") or "solution.py")
    test_rel = str(prob.get("test_file") or "test_solution.py")
    use_discovery = prob.get("style") == "multifile"
    state = {"turn": 0}

    def direct_chat(messages: list[dict[str, Any]], tools: Any = None) -> dict[str, Any]:
        del messages, tools
        state["turn"] += 1
        t = state["turn"]
        if t == 1 and use_discovery:
            return {
                "role": "assistant",
                "content": "Let me list the workspace files to find the implementation and test paths.",
                "tool_calls": [{"id": "d0", "function": {"name": "list_files", "arguments": {"subdir": "."}}}],
            }
        step = t - 1 if use_discovery else t
        if step == 1:
            return {
                "role": "assistant",
                "content": f"Inspecting `{test_rel}` to check the expected interface and assertions.",
                "tool_calls": [
                    {"id": "d1", "function": {"name": "read_file", "arguments": {"path": test_rel, "start_line": 1, "end_line": 80}}}
                ],
            }
        if step == 2:
            return {
                "role": "assistant",
                "content": f"Writing the complete implementation into `{target_rel}`.",
                "tool_calls": [
                    {"id": "d2", "function": {"name": "write_file", "arguments": {"path": target_rel, "content": ref}}}
                ],
            }
        if step == 3:
            return {
                "role": "assistant",
                "content": "Running the test suite to verify the implementation.",
                "tool_calls": [
                    {"id": "d3", "function": {"name": "run_command", "arguments": {"command": prob["test_command"]}}}
                ],
            }
        return {"role": "assistant", "content": f"Implemented solution in `{target_rel}` and verified `{prob['test_command']}` passed."}

    agent = VarmaanAgent(workspace, direct_chat, max_steps=7)
    res = agent.run(prob["prompt"], verify_command=prob["test_command"])
    return res.success, res.messages


def _run_mock_trace(prob: dict[str, Any], workspace: Path) -> tuple[bool, list[dict[str, Any]]]:
    """Synthesize a deterministic multi-turn error-recovery trace for offline validation."""
    state = {"turn": 0}

    def sim_chat(messages: list[dict[str, Any]], tools: Any = None) -> dict[str, Any]:
        state["turn"] += 1
        t = state["turn"]
        if t == 1:
            return {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "c1",
                        "function": {"name": "read_file", "arguments": {"path": prob["target_file"], "start_line": 1, "end_line": 60}},
                    }
                ],
            }
        if t == 2:
            return {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "c2",
                        "function": {"name": "write_file", "arguments": {"path": prob["target_file"], "content": prob["bad_fix"]}},
                    }
                ],
            }
        if t == 3:
            return {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "c3", "function": {"name": "run_command", "arguments": {"command": prob["test_command"]}}}
                ],
            }
        if t == 4:
            return {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "c4",
                        "function": {"name": "write_file", "arguments": {"path": prob["target_file"], "content": prob["good_fix"]}},
                    }
                ],
            }
        if t == 5:
            return {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "c5", "function": {"name": "run_command", "arguments": {"command": prob["test_command"]}}}
                ],
            }
        return {"role": "assistant", "content": f"Fixed {prob['target_file']} and verified {prob['test_command']} passed."}

    agent = VarmaanAgent(workspace, sim_chat, max_steps=8)
    res = agent.run(prob["prompt"], verify_command=prob["test_command"])
    return res.success, res.messages


def build_dataset(
    output_path: str | Path,
    checkpoint_path: str | Path,
    mock: bool = False,
    direct_hf: bool = False,
    v2_mix: bool = False,
    include_mbpp: bool = False,
    hf_dataset: str = "bigcode/bigcodebench",
    hf_split: str = "v0.1.2",
    limit: int = 1000,
    checkpoint_every: int = 25,
    tool_format: str = "native",
    base_url: str | None = None,
    model: str | None = None,
    api_key: str | None = None,
    dpo_output_path: str | Path | None = None,
) -> dict[str, int]:
    """Generate, sandbox-verify, deduplicate, and save Devstral-native / Qwen3 JSONL traces."""
    out_file = Path(output_path)
    ckpt_file = Path(checkpoint_path)
    dpo_file = Path(dpo_output_path) if dpo_output_path else None
    out_file.parent.mkdir(parents=True, exist_ok=True)
    if dpo_file is not None:
        dpo_file.parent.mkdir(parents=True, exist_ok=True)

    completed = _load_checkpoint(ckpt_file)
    seen_hashes: set[str] = set()
    seen_dpo_hashes: set[str] = set()
    if out_file.exists():
        for line in out_file.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.strip():
                seen_hashes.add(hashlib.sha256(line.encode("utf-8")).hexdigest())
    if dpo_file is not None and dpo_file.exists():
        for line in dpo_file.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.strip():
                seen_dpo_hashes.add(hashlib.sha256(line.encode("utf-8")).hexdigest())

    problems = _MOCK_PROBS[:limit] if mock else _load_hf_problems(hf_dataset, hf_split, limit, v2_mix=v2_mix, include_mbpp=include_mbpp)
    client = None if (mock or direct_hf or v2_mix) else OpenAICompatClient(base_url=base_url, model=model, api_key=api_key)

    stats = {"processed": 0, "kept": 0, "rejected": 0, "skipped_resume": 0, "dpo_pairs": 0}

    def _append_record(rec: dict[str, Any]) -> None:
        raw_line = json.dumps(rec, ensure_ascii=False)
        digest = hashlib.sha256(raw_line.encode("utf-8")).hexdigest()
        if digest in seen_hashes:
            return
        seen_hashes.add(digest)
        with out_file.open("a", encoding="utf-8") as fh:
            fh.write(raw_line + "\n")
        stats["kept"] += 1

    # Seed Varmaan coding identity examples once
    for persona in PERSONA_EXAMPLES:
        if persona["task_id"] not in completed:
            _append_record(persona)
            completed.add(persona["task_id"])

    for prob in problems:
        if (stats["kept"] + stats["skipped_resume"]) >= limit + len(PERSONA_EXAMPLES):
            break
        tid = str(prob["task_id"])
        if tid in completed:
            stats["skipped_resume"] += 1
            continue

        stats["processed"] += 1
        if "prebuilt_messages" in prob:
            formatted = format_agent_messages(prob["prebuilt_messages"], tool_format=tool_format)
            if is_valid_training_record(formatted):
                _append_record(
                    {
                        "task_id": tid,
                        "language": prob["language"],
                        "source": prob.get("source") or "SWE-bench/SWE-smith-trajectories",
                        "messages": formatted,
                    }
                )
            else:
                stats["rejected"] += 1
        else:
            with tempfile.TemporaryDirectory(prefix="varmaan_ds_") as tmp:
                ws = Path(tmp)
                for rel, body in prob["files"].items():
                    target = ws / rel
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_text(body, encoding="utf-8")

                if mock:
                    ok, raw_msgs = _run_mock_trace(prob, ws)
                elif direct_hf or v2_mix:
                    if prob.get("style") == "bugfix":
                        ok, raw_msgs = build_bugfix_hf_trace(prob, ws)
                    elif prob.get("style") == "direct_no_tools":
                        ok, raw_msgs = build_direct_code_completion_trace(prob, ws)
                    else:
                        ok, raw_msgs = build_direct_hf_trace(prob, ws)
                else:
                    assert client is not None
                    agent = VarmaanAgent(ws, lambda msgs, tools: client.chat(msgs, tools=tools), max_steps=8)
                    res = agent.run(prob["prompt"], verify_command=prob["test_command"])
                    ok = res.success
                    raw_msgs = res.messages

                sb = run_tests_in_workspace(ws, prob["test_command"], timeout=20)
                formatted = format_agent_messages(raw_msgs, tool_format=tool_format)
                if ok and sb.passed and is_valid_training_record(formatted):
                    rec: dict[str, Any] = {
                        "task_id": tid,
                        "language": prob["language"],
                        "source": prob.get("source") or ("mock" if mock else hf_dataset),
                        "messages": formatted,
                    }
                    if prob.get("tests_code"):
                        rec["tests"] = prob["tests_code"]
                    _append_record(rec)
                    if dpo_file is not None:
                        ref_code = str(prob.get("good_fix") or prob.get("reference_code") or "").strip()
                        bad_code = str(prob.get("bad_fix") or "").strip() or (
                            _inject_realistic_bug(ref_code) if ref_code else None
                        )
                        target_rel = str(prob.get("target_file") or "solution.py")
                        if ref_code and bad_code and bad_code != ref_code:
                            (ws / target_rel).write_text(bad_code, encoding="utf-8")
                            bad_sb = run_tests_in_workspace(ws, prob["test_command"], timeout=10)
                            if not bad_sb.passed:
                                lang_tag = "javascript" if str(prob["language"]).lower() in {"javascript", "js", "node"} else "python"
                                pair = {
                                    "task_id": tid,
                                    "language": lang_tag,
                                    "prompt": [
                                        {"role": "system", "content": f"You are a precise {lang_tag} software engineer."},
                                        {"role": "user", "content": f"{prob['prompt']}\n\nOutput ONLY one valid ```{lang_tag} code block containing the complete working implementation."},
                                    ],
                                    "chosen": [{"role": "assistant", "content": f"```{lang_tag}\n{ref_code}\n```"}],
                                    "rejected": [{"role": "assistant", "content": f"```{lang_tag}\n{bad_code}\n```"}],
                                }
                                raw_pair = json.dumps(pair, ensure_ascii=False)
                                pair_digest = hashlib.sha256(raw_pair.encode("utf-8")).hexdigest()
                                if pair_digest not in seen_dpo_hashes:
                                    seen_dpo_hashes.add(pair_digest)
                                    with dpo_file.open("a", encoding="utf-8") as dfh:
                                        dfh.write(raw_pair + "\n")
                                    stats["dpo_pairs"] += 1
                else:
                    stats["rejected"] += 1

        completed.add(tid)
        if stats["processed"] % max(1, checkpoint_every) == 0:
            _save_checkpoint(ckpt_file, completed, stats)

    _save_checkpoint(ckpt_file, completed, stats)
    return stats


def validate_dataset(dataset_path: str | Path) -> dict[str, Any]:
    """Verify every JSONL row is well-formed Devstral/Qwen tool JSON with non-empty assistant completions."""
    path = Path(dataset_path)
    if not path.exists():
        return {"ok": False, "error": f"Dataset not found: {path}", "total": 0, "valid": 0, "invalid": 0}
    total = 0
    valid = 0
    invalid_lines: list[int] = []
    sources: dict[str, int] = {}
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for line_no, raw in enumerate(fh, 1):
            if not raw.strip():
                continue
            total += 1
            try:
                rec = json.loads(raw)
            except json.JSONDecodeError:
                invalid_lines.append(line_no)
                continue
            if not isinstance(rec, dict):
                invalid_lines.append(line_no)
                continue
            msgs = rec.get("messages")
            if not isinstance(msgs, list) or not is_valid_training_record(msgs):
                invalid_lines.append(line_no)
                continue
            valid += 1
            src = str(rec.get("source") or "unknown")
            sources[src] = sources.get(src, 0) + 1
    return {
        "ok": total > 0 and not invalid_lines,
        "total": total,
        "valid": valid,
        "invalid": len(invalid_lines),
        "invalid_sample_lines": invalid_lines[:10],
        "sources": sources,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build verified Phase 2 agentic coding dataset for Varmaan")
    parser.add_argument("--output", default=str(ROOT_DIR / "data" / "varmaan_train.jsonl"))
    parser.add_argument("--checkpoint", default=str(ROOT_DIR / "data" / "checkpoint_state.json"))
    parser.add_argument("--dpo-output", default=None, help="Optional JSONL path to emit execution-verified (chosen, rejected) DPO pairs")
    parser.add_argument("--self-test", "--mock", dest="self_test", action="store_true", help="Run offline harness self-test synthesis")
    parser.add_argument("--direct-hf", action="store_true", help="Verify Hugging Face reference solutions in sandbox without external teacher API")
    parser.add_argument("--v2-mix", action="store_true", help="Build verified hard agentic mix (curated + SWE-smith + BigCodeBench + CodeContests)")
    parser.add_argument("--v3-devstral", action="store_true", help="Alias for --v2-mix (Devstral-native verified hard trajectory mix)")
    parser.add_argument("--include-mbpp", action="store_true", help="Optionally backfill remaining budget with easy MBPP tasks")
    parser.add_argument("--validate", action="store_true", help="Validate --output JSONL without building")
    parser.add_argument("--tool-format", choices=["native", "xml"], default="native", help="Emit Mistral-native tool_calls or Qwen XML <tool_call>")
    parser.add_argument("--hf-dataset", default="bigcode/bigcodebench")
    parser.add_argument("--hf-split", default="v0.1.2")
    parser.add_argument("--limit", type=int, default=1000)
    parser.add_argument("--checkpoint-every", type=int, default=25)
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--api-key", default=None)
    args = parser.parse_args(argv)

    if args.validate:
        report = validate_dataset(args.output)
        print("DATASET_VALIDATE", json.dumps(report))
        return 0 if report["ok"] else 1

    stats = build_dataset(
        output_path=args.output,
        checkpoint_path=args.checkpoint,
        mock=args.self_test,
        direct_hf=args.direct_hf,
        v2_mix=bool(args.v2_mix or args.v3_devstral),
        include_mbpp=args.include_mbpp,
        hf_dataset=args.hf_dataset,
        hf_split=args.hf_split,
        limit=args.limit,
        checkpoint_every=args.checkpoint_every,
        tool_format=args.tool_format,
        base_url=args.base_url,
        model=args.model,
        api_key=args.api_key,
        dpo_output_path=args.dpo_output,
    )
    print("DATASET_BUILD_DONE", json.dumps(stats))
    val = validate_dataset(args.output)
    print("DATASET_VALIDATE", json.dumps(val))
    return 0 if val["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
