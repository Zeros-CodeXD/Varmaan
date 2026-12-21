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
        "task_id": "curated_py_sqlite_param_query",
        "language": "python",
        "style": "bugfix",
        "target_file": "db/users.py",
        "test_file": "tests/test_users.py",
        "test_command": "python tests/test_users.py",
        "prompt": (
            "Explore db/ and tests/. Fix find_users_by_role(conn, role) in db/users.py to eliminate SQL injection "
            "using parameterized queries and return matching (id, name) tuples sorted by id, then verify with python tests/test_users.py."
        ),
        "files": {
            "db/__init__.py": "",
            "db/users.py": (
                "import sqlite3\n\n"
                "def find_users_by_role(conn: sqlite3.Connection, role: str) -> list[tuple[int, str]]:\n"
                "    query = f\"SELECT id, name FROM users WHERE role = '{role}' ORDER BY id\"\n"
                "    return conn.execute(query).fetchall()\n"
            ),
            "tests/test_users.py": (
                "import sqlite3, sys, pathlib\n"
                "sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))\n"
                "from db.users import find_users_by_role\n"
                "conn = sqlite3.connect(':memory:')\n"
                "conn.execute('CREATE TABLE users (id INTEGER, name TEXT, role TEXT)')\n"
                "conn.executemany('INSERT INTO users VALUES (?, ?, ?)', [(1, 'Asha', 'admin'), (2, 'Dev', 'member'), (3, 'Riya', 'admin')])\n"
                "assert find_users_by_role(conn, 'admin') == [(1, 'Asha'), (3, 'Riya')]\n"
                "assert find_users_by_role(conn, \"' OR '1'='1\") == []\n"
                "print('OK')\n"
            ),
        },
        "reference_code": (
            "import sqlite3\n\n"
            "def find_users_by_role(conn: sqlite3.Connection, role: str) -> list[tuple[int, str]]:\n"
            "    return conn.execute(\n"
            "        'SELECT id, name FROM users WHERE role = ? ORDER BY id',\n"
            "        (role,),\n"
            "    ).fetchall()\n"
        ),
    },
    {
        "task_id": "curated_py_apache_log_stats",
        "language": "python",
        "style": "bugfix",
        "target_file": "logs/stats.py",
        "test_file": "tests/test_stats.py",
        "test_command": "python tests/test_stats.py",
        "prompt": (
            "Fix summarize_access_logs(lines) in logs/stats.py so malformed lines are skipped and the returned dict "
            "contains accurate status_counts (grouped by HTTP status class like '2xx', '4xx', '5xx') and top_path, "
            "then verify with python tests/test_stats.py."
        ),
        "files": {
            "logs/__init__.py": "",
            "logs/stats.py": (
                "def summarize_access_logs(lines: list[str]) -> dict:\n"
                "    return {'status_counts': {}, 'top_path': None}\n"
            ),
            "tests/test_stats.py": (
                "import sys, pathlib\n"
                "sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))\n"
                "from logs.stats import summarize_access_logs\n"
                "sample = [\n"
                "    '127.0.0.1 - - [10/Oct/2026:13:55:36 +0000] \"GET /api/items HTTP/1.1\" 200 512',\n"
                "    '127.0.0.1 - - [10/Oct/2026:13:55:37 +0000] \"POST /api/items HTTP/1.1\" 201 128',\n"
                "    '127.0.0.1 - - [10/Oct/2026:13:55:38 +0000] \"GET /missing HTTP/1.1\" 404 64',\n"
                "    'corrupt line without format',\n"
                "    '127.0.0.1 - - [10/Oct/2026:13:55:39 +0000] \"GET /api/items HTTP/1.1\" 502 0',\n"
                "]\n"
                "res = summarize_access_logs(sample)\n"
                "assert res['status_counts'] == {'2xx': 2, '4xx': 1, '5xx': 1}, res\n"
                "assert res['top_path'] == '/api/items', res\n"
                "assert summarize_access_logs(['bad']) == {'status_counts': {}, 'top_path': None}\n"
                "print('OK')\n"
            ),
        },
        "reference_code": (
            "import re\n"
            "from collections import Counter\n\n"
            "_LOG_RE = re.compile(r'\"\w+\s+([^\s?]+)[^\"]*\"\s+(\d{3})\s+\d+')\n\n"
            "def summarize_access_logs(lines: list[str]) -> dict:\n"
            "    status_counts: Counter[str] = Counter()\n"
            "    path_counts: Counter[str] = Counter()\n"
            "    for raw in lines:\n"
            "        m = _LOG_RE.search(raw)\n"
            "        if not m:\n"
            "            continue\n"
            "        path, code = m.group(1), m.group(2)\n"
            "        status_counts[f'{code[0]}xx'] += 1\n"
            "        path_counts[path] += 1\n"
            "    top_path = path_counts.most_common(1)[0][0] if path_counts else None\n"
            "    return {'status_counts': dict(sorted(status_counts.items())), 'top_path': top_path}\n"
        ),
    },
    {
        "task_id": "curated_js_hmac_verify",
        "language": "javascript",
        "style": "bugfix",
        "target_file": "src/webhook.js",
        "test_file": "tests/webhook.test.js",
        "test_command": "node tests/webhook.test.js",
        "prompt": (
            "Explore src/ and tests/. Fix verifySignature(payload, headerSig, secret) in src/webhook.js to compute "
            "the HMAC-SHA256 hex digest with prefix 'sha256=' and compare using crypto.timingSafeEqual safely on "
            "equal-length Buffers, returning false on malformed or mismatched signatures. Verify with node tests/webhook.test.js."
        ),
        "files": {
            "src/webhook.js": (
                "const crypto = require('crypto');\n\n"
                "function verifySignature(payload, headerSig, secret) {\n"
                "  return headerSig === `sha256=${crypto.createHash('sha256').update(payload).digest('hex')}`;\n"
                "}\nmodule.exports = { verifySignature };\n"
            ),
            "tests/webhook.test.js": (
                "const assert = require('assert');\n"
                "const crypto = require('crypto');\n"
                "const { verifySignature } = require('../src/webhook');\n"
                "const payload = JSON.stringify({ event: 'invoice.paid', id: 42 });\n"
                "const secret = 'whsec_test_99';\n"
                "const good = 'sha256=' + crypto.createHmac('sha256', secret).update(payload).digest('hex');\n"
                "assert.strictEqual(verifySignature(payload, good, secret), true);\n"
                "assert.strictEqual(verifySignature(payload, good, 'wrong'), false);\n"
                "assert.strictEqual(verifySignature(payload, 'sha256=deadbeef', secret), false);\n"
                "assert.strictEqual(verifySignature(payload, '', secret), false);\n"
                "assert.strictEqual(verifySignature(payload, null, secret), false);\n"
                "console.log('OK');\n"
            ),
        },
        "reference_code": (
            "const crypto = require('crypto');\n\n"
            "function verifySignature(payload, headerSig, secret) {\n"
            "  if (typeof headerSig !== 'string' || typeof secret !== 'string' || !secret) return false;\n"
            "  const expected = 'sha256=' + crypto.createHmac('sha256', secret).update(String(payload)).digest('hex');\n"
            "  const a = Buffer.from(headerSig, 'utf8');\n"
            "  const b = Buffer.from(expected, 'utf8');\n"
            "  if (a.length !== b.length) return false;\n"
            "  return crypto.timingSafeEqual(a, b);\n"
            "}\nmodule.exports = { verifySignature };\n"
        ),
    },
    {
        "task_id": "curated_js_event_bus",
        "language": "javascript",
        "style": "multifile",
        "target_file": "lib/bus.js",
        "test_file": "tests/bus.test.js",
        "test_command": "node tests/bus.test.js",
        "prompt": (
            "Explore lib/ and tests/. Fix EventBus in lib/bus.js so on(), once(), off(), and emit() work reliably, "
            "once() handlers fire exactly once even if they throw or re-emit, and off() removes matching listeners. "
            "Verify with node tests/bus.test.js."
        ),
        "files": {
            "lib/bus.js": (
                "class EventBus {\n"
                "  constructor() { this.map = new Map(); }\n"
                "  on(event, fn) {}\n"
                "  once(event, fn) {}\n"
                "  off(event, fn) {}\n"
                "  emit(event, payload) {}\n"
                "}\nmodule.exports = { EventBus };\n"
            ),
            "tests/bus.test.js": (
                "const assert = require('assert');\n"
                "const { EventBus } = require('../lib/bus');\n"
                "const bus = new EventBus();\n"
                "const log = [];\n"
                "const h1 = (v) => log.push('on:' + v);\n"
                "bus.on('msg', h1);\n"
                "bus.once('msg', (v) => log.push('once:' + v));\n"
                "bus.emit('msg', 1);\n"
                "bus.emit('msg', 2);\n"
                "bus.off('msg', h1);\n"
                "bus.emit('msg', 3);\n"
                "assert.deepStrictEqual(log, ['on:1', 'once:1', 'on:2']);\n"
                "const removable = () => log.push('rem');\n"
                "bus.once('tick', removable);\n"
                "bus.off('tick', removable);\n"
                "bus.emit('tick', 0);\n"
                "assert.strictEqual(log.includes('rem'), false);\n"
                "console.log('OK');\n"
            ),
        },
        "reference_code": (
            "class EventBus {\n"
            "  constructor() {\n"
            "    this.map = new Map();\n"
            "  }\n"
            "  on(event, fn) {\n"
            "    const list = this.map.get(event) || [];\n"
            "    list.push({ fn, once: false });\n"
            "    this.map.set(event, list);\n"
            "  }\n"
            "  once(event, fn) {\n"
            "    const list = this.map.get(event) || [];\n"
            "    list.push({ fn, once: true });\n"
            "    this.map.set(event, list);\n"
            "  }\n"
            "  off(event, fn) {\n"
            "    const list = this.map.get(event);\n"
            "    if (!list) return;\n"
            "    this.map.set(event, list.filter((entry) => entry.fn !== fn));\n"
            "  }\n"
            "  emit(event, payload) {\n"
            "    const snapshot = (this.map.get(event) || []).slice();\n"
            "    if (!snapshot.length) return;\n"
            "    this.map.set(event, snapshot.filter((entry) => !entry.once));\n"
            "    for (const entry of snapshot) {\n"
            "      entry.fn(payload);\n"
            "    }\n"
            "  }\n"
            "}\nmodule.exports = { EventBus };\n"
        ),
    },
    {
        "task_id": "curated_py_semver_matcher",
        "language": "python",
        "style": "bugfix",
        "target_file": "pkg/semver.py",
        "test_file": "tests/test_semver.py",
        "test_command": "python tests/test_semver.py",
        "prompt": (
            "Fix parse_semver(raw) and compare_semver(a, b) in pkg/semver.py so numeric core parts compare as ints "
            "(not strings), stable releases rank higher than prereleases of the same core version, and invalid input "
            "raises ValueError. Verify with python tests/test_semver.py."
        ),
        "files": {
            "pkg/__init__.py": "",
            "pkg/semver.py": (
                "def parse_semver(raw: str) -> tuple[int, int, int, str]:\n"
                "    parts = raw.split('.')\n"
                "    return (int(parts[0]), int(parts[1]), int(parts[2]), '')\n\n"
                "def compare_semver(a: str, b: str) -> int:\n"
                "    return -1 if a < b else (1 if a > b else 0)\n"
            ),
            "tests/test_semver.py": (
                "import sys, pathlib\n"
                "sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))\n"
                "from pkg.semver import parse_semver, compare_semver\n"
                "assert parse_semver('1.10.2-alpha.1') == (1, 10, 2, 'alpha.1')\n"
                "assert compare_semver('1.10.0', '1.2.0') == 1\n"
                "assert compare_semver('2.0.0-rc.1', '2.0.0') == -1\n"
                "assert compare_semver('2.0.0-alpha.2', '2.0.0-alpha.10') == -1\n"
                "assert compare_semver('1.2.3', '1.2.3') == 0\n"
                "try:\n"
                "    parse_semver('1.2')\n"
                "    raise AssertionError('Expected ValueError')\n"
                "except ValueError:\n"
                "    pass\n"
                "print('OK')\n"
            ),
        },
        "reference_code": (
            "import re\n\n"
            "_SEMVER_RE = re.compile(r'^(\d+)\.(\d+)\.(\d+)(?:-([0-9A-Za-z.-]+))?$')\n\n"
            "def parse_semver(raw: str) -> tuple[int, int, int, str]:\n"
            "    m = _SEMVER_RE.match(raw.strip())\n"
            "    if not m:\n"
            "        raise ValueError(f'Invalid semver: {raw!r}')\n"
            "    return (int(m.group(1)), int(m.group(2)), int(m.group(3)), m.group(4) or '')\n\n"
            "def _pre_key(pre: str) -> list[tuple[int, object]]:\n"
            "    return [(0, int(tok)) if tok.isdigit() else (1, tok) for tok in pre.split('.')]\n\n"
            "def compare_semver(a: str, b: str) -> int:\n"
            "    pa, pb = parse_semver(a), parse_semver(b)\n"
            "    if pa[:3] != pb[:3]:\n"
            "        return -1 if pa[:3] < pb[:3] else 1\n"
            "    if pa[3] == pb[3]:\n"
            "        return 0\n"
            "    if not pa[3]:\n"
            "        return 1\n"
            "    if not pb[3]:\n"
            "        return -1\n"
            "    ka, kb = _pre_key(pa[3]), _pre_key(pb[3])\n"
            "    return -1 if ka < kb else (1 if ka > kb else 0)\n"
        ),
    },
    {
        "task_id": "curated_py_schema_validator",
        "language": "python",
        "style": "multifile",
        "target_file": "api/validator.py",
        "test_file": "tests/test_validator.py",
        "test_command": "python tests/test_validator.py",
        "prompt": (
            "Explore api/ and tests/. Implement validate_payload(payload, rules) in api/validator.py using "
            "ValidationError from api/errors.py to verify required fields, exact types (rejecting bool for int), "
            "and optional min/max bounds. Verify with python tests/test_validator.py."
        ),
        "files": {
            "api/__init__.py": "",
            "api/errors.py": "class ValidationError(ValueError):\n    pass\n",
            "api/validator.py": (
                "from api.errors import ValidationError\n\n"
                "def validate_payload(payload: dict, rules: dict) -> dict:\n"
                "    return payload\n"
            ),
            "tests/test_validator.py": (
                "import sys, pathlib\n"
                "sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))\n"
                "from api.errors import ValidationError\n"
                "from api.validator import validate_payload\n"
                "rules = {\n"
                "    'name': {'type': str, 'required': True},\n"
                "    'age': {'type': int, 'required': True, 'min': 13, 'max': 120},\n"
                "    'active': {'type': bool, 'required': False},\n"
                "}\n"
                "assert validate_payload({'name': 'Kabir', 'age': 18}, rules) == {'name': 'Kabir', 'age': 18}\n"
                "for bad in ({'age': 18}, {'name': 'K', 'age': True}, {'name': 'K', 'age': 10}, {'name': 'K', 'age': 150}):\n"
                "    try:\n"
                "        validate_payload(bad, rules)\n"
                "        raise AssertionError(f'Expected ValidationError for {bad}')\n"
                "    except ValidationError:\n"
                "        pass\n"
                "print('OK')\n"
            ),
        },
        "reference_code": (
            "from api.errors import ValidationError\n\n"
            "def validate_payload(payload: dict, rules: dict) -> dict:\n"
            "    if not isinstance(payload, dict):\n"
            "        raise ValidationError('Payload must be a dict')\n"
            "    for field, spec in rules.items():\n"
            "        if field not in payload:\n"
            "            if spec.get('required', False):\n"
            "                raise ValidationError(f'Missing required field: {field}')\n"
            "            continue\n"
            "        val = payload[field]\n"
            "        expected = spec.get('type')\n"
            "        if expected is int and (isinstance(val, bool) or not isinstance(val, int)):\n"
            "            raise ValidationError(f'Field {field} must be int')\n"
            "        if expected is not None and expected is not int and not isinstance(val, expected):\n"
            "            raise ValidationError(f'Field {field} must be {expected.__name__}')\n"
            "        if 'min' in spec and val < spec['min']:\n"
            "            lo = spec['min']\n"
            "            raise ValidationError(f'Field {field} below min {lo}')\n"
            "        if 'max' in spec and val > spec['max']:\n"
            "            hi = spec['max']\n"
            "            raise ValidationError(f'Field {field} above max {hi}')\n"
            "    return payload\n"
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


def _iter_realistic_bugs(ref_code: str) -> list[str]:
    """Generate multiple plausible defective copies of reference code for sandbox-verified repair/DPO pairs."""
    has_while = "while " in ref_code
    swaps = [
        (" == ", " != "),
        ("return True", "return False"),
        ("return False", "return True"),
        (" is None", " is not None"),
        (" not in ", " in "),
        (".append(", ".insert(0, "),
        ("range(len(", "range(1, len("),
        ("max(", "min("),
    ]
    if not has_while:
        swaps = [(" >= ", " > "), (" <= ", " < "), (" + 1", " - 1"), (" - 1", " + 1")] + swaps
    candidates: list[str] = []
    seen: set[str] = {ref_code}
    for old, new in swaps:
        if old in ref_code:
            mut = ref_code.replace(old, new, 1)
            if mut not in seen:
                seen.add(mut)
                candidates.append(mut)
    lines = ref_code.splitlines()
    for idx, line in enumerate(lines):
        if line.lstrip().startswith("return ") and len(lines) >= 2:
            alt = lines.copy()
            alt[idx] = line[: len(line) - len(line.lstrip())] + "return None"
            mut = "\n".join(alt) + ("\n" if ref_code.endswith("\n") else "")
            if mut not in seen:
                seen.add(mut)
                candidates.append(mut)
            break
    return candidates


def _inject_realistic_bug(ref_code: str) -> str | None:
    """Return the first plausible defective copy of reference code for repair traces."""
    cands = _iter_realistic_bugs(ref_code)
    return cands[0] if cands else None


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
    while sum(len(json.dumps(m, ensure_ascii=False)) for m in cleaned) > 6800 and len(chosen) > 2:
        drop_candidates = [k for k in chosen[:-1] if not steps[k]["is_edit"]]
        if not drop_candidates:
            drop_candidates = [chosen[0]]
        chosen.remove(drop_candidates[0])
        cleaned = _materialize(chosen, user_issue[:700])

    if sum(len(json.dumps(m, ensure_ascii=False)) for m in cleaned) > 6800:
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
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", SyntaxWarning)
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
    starter = str((prob.get("files") or {}).get(target_rel) or "").strip()
    is_stub = (not starter) or starter.startswith("# Implement") or starter.endswith("\n    pass")
    buggy = None
    if not is_stub and starter != ref:
        buggy = starter
    if buggy is None:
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
                        explicit_bad = str(prob.get("bad_fix") or "").strip()
                        target_rel = str(prob.get("target_file") or "solution.py")
                        starter_code = str((prob.get("files") or {}).get(target_rel) or "").strip()
                        bad_candidates: list[str] = []
                        if explicit_bad:
                            bad_candidates.append(explicit_bad)
                        elif ref_code:
                            if (
                                starter_code
                                and starter_code != ref_code
                                and len(starter_code) >= 24
                                and "NotImplementedError" not in starter_code
                                and "pass\n" not in starter_code
                            ):
                                bad_candidates.append(starter_code)
                            bad_candidates.extend(_iter_realistic_bugs(ref_code))
                        verified_bad: str | None = None
                        for cand in bad_candidates[:6]:
                            if not cand or cand == ref_code:
                                continue
                            (ws / target_rel).write_text(cand, encoding="utf-8")
                            bad_sb = run_tests_in_workspace(ws, prob["test_command"], timeout=10)
                            if not bad_sb.passed:
                                verified_bad = cand
                                break
                        if ref_code and verified_bad:
                            lang_tag = "javascript" if str(prob["language"]).lower() in {"javascript", "js", "node"} else "python"
                            is_tool_pair = prob.get("style") != "direct_no_tools" and not mock
                            if is_tool_pair:
                                good_call = json.dumps({"path": target_rel, "content": ref_code}, ensure_ascii=False)
                                bad_call = json.dumps({"path": target_rel, "content": verified_bad}, ensure_ascii=False)
                                chosen_txt = f"[TOOL_CALLS]write_file[ARGS]{good_call}</s>"
                                rejected_txt = f"[TOOL_CALLS]write_file[ARGS]{bad_call}</s>"
                                pair = {
                                    "task_id": tid,
                                    "language": lang_tag,
                                    "use_tools": True,
                                    "prompt": [
                                        {"role": "system", "content": VARMAAN_SYSTEM_PROMPT},
                                        {"role": "user", "content": f"TASK:\n{prob['prompt']}\n\nTarget file: `{target_rel}`\nApply the passing implementation using `write_file`."},
                                    ],
                                    "chosen": [{"role": "assistant", "content": chosen_txt}],
                                    "rejected": [{"role": "assistant", "content": rejected_txt}],
                                }
                            else:
                                chosen_txt = f"```{lang_tag}\n{ref_code}\n```"
                                rejected_txt = f"```{lang_tag}\n{verified_bad}\n```"
                                pair = {
                                    "task_id": tid,
                                    "language": lang_tag,
                                    "use_tools": False,
                                    "prompt": [
                                        {"role": "system", "content": f"You are a precise {lang_tag} software engineer."},
                                        {"role": "user", "content": f"{prob['prompt']}\n\nOutput ONLY one valid ```{lang_tag} code block containing the complete working implementation."},
                                    ],
                                    "chosen": [{"role": "assistant", "content": chosen_txt}],
                                    "rejected": [{"role": "assistant", "content": rejected_txt}],
                                }
                            # Match validate_dpo_dataset() so emitted pairs always carry a diff inside DPO's token window.
                            if chosen_txt[:1800] != rejected_txt[:1800]:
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
