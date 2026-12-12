"""Automated Phase 1 tests verifying repo_map, sandbox safety, patching, and self-repair."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from varmaan_agent.agent import VarmaanAgent, parse_tool_calls  # noqa: E402
from varmaan_agent.repo_map import build_repo_map  # noqa: E402
from varmaan_agent.tools import WorkspaceSecurityError, WorkspaceTools  # noqa: E402


class TestVarmaanPhase1(unittest.TestCase):
    def test_repo_map_skips_ignored_and_extracts_symbols(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "app.py").write_text("class Auth:\n    def verify(self):\n        pass\ndef boot():\n    pass\n", encoding="utf-8")
            (root / "api.js").write_text("function handleReq(req) { return req; }\n", encoding="utf-8")
            (root / "node_modules").mkdir()
            (root / "node_modules" / "skip.js").write_text("function hidden() {}\n", encoding="utf-8")

            summary = build_repo_map(root)
            self.assertIn("app.py", summary)
            self.assertIn("class Auth [verify]", summary)
            self.assertIn("def boot()", summary)
            self.assertIn("api.js: L1: handleReq", summary)
            self.assertNotIn("skip.js", summary)

    def test_workspace_blocks_path_traversal_and_patches_uniquely(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tools = WorkspaceTools(tmp)
            tools.write_file("math_ops.py", "def add(a, b):\n    return a - b\n")
            with self.assertRaises(WorkspaceSecurityError):
                tools._safe_path("../outside.txt")

            dup = tools.patch_file("math_ops.py", "a", "x")
            self.assertIn("matched", dup)
            ok = tools.patch_file("math_ops.py", "return a - b", "return a + b")
            self.assertIn("Patched", ok)
            self.assertIn("return a + b", (Path(tmp) / "math_ops.py").read_text(encoding="utf-8"))

    def test_agent_loop_recovers_from_test_failure_and_logs_trajectory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "buggy.py").write_text("def double(n):\n    return n + 1\n", encoding="utf-8")
            (root / "test_buggy.py").write_text(
                "from buggy import double\nassert double(5) == 10\nassert double(0) == 0\nprint('PY_OK')\n",
                encoding="utf-8",
            )
            traj_file = root / "runs.jsonl"
            turn = {"n": 0}

            def simulated_model(messages, tools=None):
                turn["n"] += 1
                if turn["n"] == 1:
                    # First attempt uses XML tool call syntax and fails intentionally on double(0)
                    return {
                        "role": "assistant",
                        "content": '<tool_call>{"name": "patch_file", "arguments": {"path": "buggy.py", "target": "return n + 1", "replacement": "return n + 5"}}</tool_call>',
                    }
                if turn["n"] == 2:
                    return {
                        "role": "assistant",
                        "content": '<tool_call>{"name": "run_command", "arguments": {"command": "python test_buggy.py"}}</tool_call>',
                    }
                if turn["n"] == 3:
                    # Reads AssertionError traceback from step 2 and patches root cause
                    return {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call_fix",
                                "function": {
                                    "name": "patch_file",
                                    "arguments": {
                                        "path": "buggy.py",
                                        "target": "return n + 5",
                                        "replacement": "return n * 2",
                                    },
                                },
                            }
                        ],
                    }
                if turn["n"] == 4:
                    return {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {"id": "call_test", "function": {"name": "run_command", "arguments": {"command": "python test_buggy.py"}}}
                        ],
                    }
                return {"role": "assistant", "content": "Fixed double(n) and verified python test_buggy.py passed."}

            agent = VarmaanAgent(root, simulated_model, max_steps=8, trajectory_path=traj_file)
            res = agent.run("Fix double(n) in buggy.py", verify_command="python test_buggy.py")

            self.assertTrue(res.success)
            self.assertEqual(res.tool_calls_made, 4)
            self.assertTrue(traj_file.exists())
            saved = json.loads(traj_file.read_text(encoding="utf-8").splitlines()[0])
            self.assertTrue(saved["success"])
            self.assertGreaterEqual(len(saved["messages"]), 6)

    def test_parse_xml_tool_call_robustness(self) -> None:
        calls = parse_tool_calls({"content": 'Thinking...\n<tool_call>{"name":"read_file","arguments":{"path":"a.py"}}</tool_call>'})
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][1], "read_file")
        self.assertEqual(calls[0][2]["path"], "a.py")


if __name__ == "__main__":
    unittest.main()
