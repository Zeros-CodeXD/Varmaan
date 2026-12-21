"""Automated tests for Varmaan Phase 2 dataset/sandbox and Phase 3 training pipeline."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from dataset.build_varmaan_dataset import (  # noqa: E402
    _build_stdin_stdout_harness,
    _convert_swe_smith_trajectory,
    _extract_prime_cases,
    _iter_realistic_bugs,
    build_bugfix_hf_trace,
    build_dataset,
    build_direct_code_completion_trace,
    build_direct_hf_trace,
    is_valid_training_record,
    validate_dataset,
)
from dataset.sandbox import run_in_sandbox  # noqa: E402
from training.bench_charts import (  # noqa: E402
    aggregate_task_categories,
    render_ascii_category_chart,
    score_frontend_html,
    write_category_charts,
)
from training.eval_compare import verify_adapter_base_model  # noqa: E402
from training.train_varmaan import (  # noqa: E402
    _expected_logps_return_arity,
    _tokenize_with_assistant_mask,
    build_modelfile_text,
    compute_reward_signals,
    detect_hardware_plan,
    validate_dpo_dataset,
    main as train_main,
)
from varmaan_agent.agent import OpenAICompatClient, VarmaanAgent, compact_messages_for_model, parse_tool_calls  # noqa: E402
from varmaan_agent.tools import WorkspaceSecurityError, WorkspaceTools, truncate_tool_output  # noqa: E402


class TestVarmaanPhase2Phase3(unittest.TestCase):
    def test_sandbox_python_node_pass_fail_timeout_and_path_guard(self) -> None:
        ok_py = run_in_sandbox({"main.py": "print('HELLO_PY')"}, "python")
        self.assertTrue(ok_py.passed)
        self.assertIn("HELLO_PY", ok_py.stdout)

        ok_js = run_in_sandbox({"main.js": "console.log('HELLO_JS')"}, "javascript")
        self.assertTrue(ok_js.passed)
        self.assertIn("HELLO_JS", ok_js.stdout)

        fail_py = run_in_sandbox({"main.py": "raise RuntimeError('boom')"}, "python")
        self.assertFalse(fail_py.passed)
        self.assertIn("boom", fail_py.combined_output)

        tout = run_in_sandbox({"main.py": "import time; time.sleep(3)"}, "python", timeout=1)
        self.assertFalse(tout.passed)
        self.assertTrue(tout.timed_out)

        unsafe = run_in_sandbox({"../evil.py": "print(1)"}, "python")
        self.assertFalse(unsafe.passed)
        self.assertIn("Unsafe path", unsafe.stderr)

    def test_dataset_mock_generation_and_checkpoint_resume(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out_jsonl = root / "varmaan_train.jsonl"
            ckpt_json = root / "checkpoint_state.json"

            stats1 = build_dataset(out_jsonl, ckpt_json, mock=True, limit=2, checkpoint_every=1)
            self.assertEqual(stats1["processed"], 2)
            self.assertEqual(stats1["rejected"], 0)
            # 2 persona records + 2 coding traces
            self.assertEqual(stats1["kept"], 4)
            self.assertTrue(ckpt_json.exists())

            lines = [json.loads(ln) for ln in out_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual(len(lines), 4)
            for rec in lines:
                self.assertTrue(is_valid_training_record(rec["messages"]))

            # Resume with larger limit=3 must skip already completed IDs and process only task #3
            stats2 = build_dataset(out_jsonl, ckpt_json, mock=True, limit=3, checkpoint_every=1)
            self.assertEqual(stats2["skipped_resume"], 2)
            self.assertEqual(stats2["processed"], 1)
            self.assertEqual(stats2["kept"], 1)

    def test_phase3_dry_run_reward_and_kaggle_files_valid(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ds_file = Path(tmp) / "train.jsonl"
            ds_file.write_text('{"messages":[{"role":"user","content":"hi"},{"role":"assistant","content":"hello world testing training"}]}\n', encoding="utf-8")
            rc = train_main(["--dry-run", "--dataset", str(ds_file), "--model", "Qwen/Qwen3-Coder-30B-A3B-Instruct"])
            self.assertEqual(rc, 0)

        good_comp = '<tool_call>{"name":"run_command","arguments":{"command":"python test_solution.py"}}</tool_call>\n```python\ndef add(a, b):\n    return a + b\n```'
        tool_comp = '<tool_call>{"name":"write_file","arguments":{"path":"solution.py","content":"def add(a, b):\\n    return a + b\\n"}}</tool_call>'
        bad_comp = '```python\ndef add(a, b):\n    return a - b\n```'
        self.assertGreater(compute_reward_signals(good_comp, "assert add(2, 3) == 5", "python"), 2.0)
        self.assertGreater(compute_reward_signals(tool_comp, "assert add(2, 3) == 5", "python"), 2.0)
        self.assertLess(compute_reward_signals(bad_comp, "assert add(2, 3) == 5", "python"), 0.0)

        mf = build_modelfile_text("varmaan.gguf", "Qwen/Qwen3-Coder-30B-A3B-Instruct")
        self.assertIn("Apache 2.0", mf)
        self.assertIn("Varmaan", mf)

        nb = json.loads((ROOT_DIR / "notebooks" / "Varmaan_Cloud_Train.ipynb").read_text(encoding="utf-8"))
        self.assertEqual(nb["nbformat"], 4)
        self.assertGreaterEqual(len(nb["cells"]), 5)

        meta = json.loads((ROOT_DIR / "notebooks" / "kernel-metadata.json").read_text(encoding="utf-8"))
        self.assertTrue(meta["enable_gpu"])
        self.assertTrue(meta["enable_internet"])
        self.assertEqual(meta["code_file"], "Varmaan_Cloud_Train.ipynb")

        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            (ws / "solution.py").write_text("# todo\n", encoding="utf-8")
            (ws / "test_solution.py").write_text("from solution import sq\nassert sq(4)==16\nprint('OK')\n", encoding="utf-8")
            ok, msgs = build_direct_hf_trace(
                {
                    "target_file": "solution.py",
                    "prompt": "Write sq(x)",
                    "test_command": "python test_solution.py",
                    "reference_code": "def sq(x):\n    return x * x\n",
                },
                ws,
            )
            self.assertTrue(ok)
            self.assertGreaterEqual(len(msgs), 5)

            bug_prob = {
                "target_file": "solution.py",
                "test_file": "test_solution.py",
                "prompt": "Fix is_even(n)",
                "test_command": "python test_solution.py",
                "reference_code": "def is_even(n):\n    if n % 2 == 0:\n        return True\n    return False\n",
            }
            (ws / "test_solution.py").write_text("from solution import is_even\nassert is_even(4) is True\nassert is_even(3) is False\nprint('OK')\n", encoding="utf-8")
            b_ok, b_msgs = build_bugfix_hf_trace(bug_prob, ws)
            self.assertTrue(b_ok)
            self.assertTrue(any(m.get("role") == "assistant" and m.get("tool_calls") for m in b_msgs))

    def test_devstral_native_schema_tekken_parser_and_swe_smith(self) -> None:
        tekken_text = (
            '[TOOL_CALLS]patch_file[ARGS]{"path":"a.py","target":"x","replacement":"def f():\\n    return {\'k\': 1}"}'
            '[TOOL_CALLS]run_command[ARGS]{"command":"python test.py"}</s>'
        )
        parsed = parse_tool_calls({"content": tekken_text})
        self.assertEqual(len(parsed), 2)
        self.assertEqual(parsed[0][1], "patch_file")
        self.assertIn("{'k': 1}", parsed[0][2]["replacement"])
        self.assertEqual(parsed[1][1], "run_command")
        self.assertEqual(len(parsed[0][0]), 9)
        self.assertTrue(parsed[0][0].isalnum())

        tekken_json_eos = '[TOOL_CALLS][{"name":"read_file","arguments":{"path":"b.py","start_line":1,"end_line":20}}]</s>'
        parsed_json_eos = parse_tool_calls({"content": tekken_json_eos})
        self.assertEqual(len(parsed_json_eos), 1)
        self.assertEqual(parsed_json_eos[0][1], "read_file")
        self.assertEqual(parsed_json_eos[0][2]["path"], "b.py")

        swe_raw = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "Fix bug in foo.py"},
            {
                "role": "assistant",
                "content": "Viewing foo.py",
                "tool_calls": [{"id": "c1", "function": {"name": "str_replace_editor", "arguments": '{"command":"view","path":"foo.py","view_range":[1,20]}'}}],
            },
            {"role": "tool", "tool_call_id": "c1", "content": "1: def f(): return 1"},
            {
                "role": "assistant",
                "content": "Patching foo.py",
                "tool_calls": [{"id": "c2", "function": {"name": "str_replace_editor", "arguments": '{"command":"str_replace","path":"foo.py","old_str":"return 1","new_str":"return 2"}'}}],
            },
            {"role": "tool", "tool_call_id": "c2", "content": "Edited"},
            {"role": "assistant", "content": "Submitting fix", "tool_calls": [{"id": "c3", "function": {"name": "submit", "arguments": "{}"}}]},
        ]
        conv = _convert_swe_smith_trajectory(swe_raw)
        self.assertIsNotNone(conv)
        assert conv is not None
        self.assertEqual(conv[-1]["role"], "assistant")
        self.assertNotIn("tool_calls", conv[-1])

        from collections import UserDict

        class _FakeTok:
            def apply_chat_template(self, msgs, tools=None, tokenize=True, add_generation_prompt=False):
                tokens = []
                for m in msgs:
                    if m["role"] != "assistant":
                        tokens.extend([10, 11])
                    else:
                        tokens.extend([99, 20, 21, 22])
                if add_generation_prompt:
                    tokens.append(99)
                return UserDict({"input_ids": [tokens], "attention_mask": [[1] * len(tokens)]})

        masked = _tokenize_with_assistant_mask(
            [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "hello"},
            ],
            _FakeTok(),
            128,
        )
        self.assertIsNotNone(masked)
        assert masked is not None
        self.assertEqual(masked["input_ids"], [10, 11, 10, 11, 99, 20, 21, 22])
        self.assertEqual(masked["labels"], [-100, -100, -100, -100, -100, 20, 21, 22])

    def test_review_passes_categories_and_charts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            (ws / "calc.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
            (ws / "test_calc.py").write_text("from calc import add\nassert add(2, 3) == 5\nprint('OK')\n", encoding="utf-8")

            calls_seen = {"n": 0}

            def mock_chat(msgs, tools=None):
                calls_seen["n"] += 1
                if calls_seen["n"] == 1:
                    return {
                        "role": "assistant",
                        "content": '[TOOL_CALLS]patch_file[ARGS]{"path":"calc.py","target":"return a - b","replacement":"return a + b"}</s>',
                    }
                if calls_seen["n"] == 2:
                    return {"role": "assistant", "content": "Fixed add()."}
                return {"role": "assistant", "content": "Reviewed edge cases and re-verified tests."}

            agent = VarmaanAgent(ws, mock_chat, max_steps=8, review_passes=2)
            res = agent.run("Fix add(a, b)", verify_command="python test_calc.py")
            self.assertTrue(res.success)
            self.assertEqual(res.steps_used, 4)
            user_msgs = [str(m.get("content", "")) for m in res.messages if m.get("role") == "user"]
            self.assertTrue(any("SELF-REVIEW PASS 1/2" in m for m in user_msgs))
            self.assertTrue(any("SELF-REVIEW PASS 2/2" in m for m in user_msgs))

            rows = aggregate_task_categories(
                [{"category": "Algorithms & DSA", "passed": True}, {"category": "Security & Defensive Code", "passed": False}],
                [{"category": "Algorithms & DSA", "passed": True}, {"category": "Security & Defensive Code", "passed": True}],
            )
            charts = write_category_charts(rows, ws / "charts", "cat_test", "Base vs Varmaan", "Base", "Varmaan System")
            self.assertTrue(Path(str(charts["svg"])).exists())
            self.assertIn("Security &amp; Defensive Code", Path(str(charts["svg"])).read_text(encoding="utf-8"))
            self.assertIn("Algorithms & DSA", render_ascii_category_chart(rows, "Base", "Varmaan System"))

            fe = score_frontend_html("<!DOCTYPE html><html><body><canvas id='c'></canvas><script>const x=document.getElementById('c').getContext('2d');window.addEventListener('mousemove',()=>{});requestAnimationFrame(()=>{});</script></body></html>")
            self.assertEqual(fe["passed"], 5)

        for nb_rel in ("notebooks/Varmaan_Cloud_Train.ipynb", "notebooks_eval/Varmaan_Eval_Compare.ipynb", "notebooks_swe/Varmaan_SWE_HumanEval.ipynb"):
            nb_obj = json.loads((ROOT_DIR / nb_rel).read_text(encoding="utf-8"))
            self.assertIn("cells", nb_obj)

    def test_security_hardening_and_devstral_trainer_alignment(self) -> None:
        import os

        from dataset.sandbox import build_safe_subprocess_env

        old_hf = os.environ.get("HF_TOKEN")
        old_kag = os.environ.get("KAGGLE_KEY")
        try:
            os.environ["HF_TOKEN"] = "secret_hf_dummy"
            os.environ["KAGGLE_KEY"] = "secret_kag_dummy"
            safe_env = build_safe_subprocess_env()
            self.assertNotIn("HF_TOKEN", safe_env)
            self.assertNotIn("KAGGLE_KEY", safe_env)
            self.assertEqual(safe_env.get("PYTHONDONTWRITEBYTECODE"), "1")
        finally:
            if old_hf is None:
                os.environ.pop("HF_TOKEN", None)
            else:
                os.environ["HF_TOKEN"] = old_hf
            if old_kag is None:
                os.environ.pop("KAGGLE_KEY", None)
            else:
                os.environ["KAGGLE_KEY"] = old_kag

        with tempfile.TemporaryDirectory() as tmp:
            wt = WorkspaceTools(tmp)
            with self.assertRaises(WorkspaceSecurityError):
                wt.write_file(".git/config", "bad")
            with self.assertRaises(WorkspaceSecurityError):
                wt.read_file("bad\x00file.py")

        with self.assertRaises(ValueError):
            OpenAICompatClient(base_url="file:///etc/passwd")

        class _FakeGRPO3:
            def _get_per_token_logps_and_entropies(self, *a, **kw):
                return (1, 2, 3)

        class _FakeGRPO2:
            def _get_per_token_logps_and_entropies(self, *a, **kw):
                return (1, 2)

        self.assertEqual(_expected_logps_return_arity(_FakeGRPO3), 3)
        self.assertEqual(_expected_logps_return_arity(_FakeGRPO2), 2)

        devstral_mf = build_modelfile_text("varmaan.gguf", "unsloth/Devstral-Small-2507-unsloth-bnb-4bit")
        self.assertIn('PARAMETER stop "</s>"', devstral_mf)
        self.assertIn("[INST]", devstral_mf)
        self.assertIn("PARAMETER num_ctx 32768", devstral_mf)

        js_good = '[TOOL_CALLS]write_file[ARGS]{"path":"a.js","content":"function add(a,b){return a+b;}"}'
        js_reward = compute_reward_signals(js_good, "const assert=require('assert'); assert.strictEqual(add(2,3),5);", language="javascript")
        self.assertGreater(js_reward, 2.0)

        bad_syn = '[TOOL_CALLS]write_file[ARGS]{"path":"a.py","content":"def broken(:"}'
        self.assertLess(compute_reward_signals(bad_syn, "assert True", language="python"), 0.1)

    def test_truncation_adapter_guardrail_validator_and_smoke(self) -> None:
        long_text = "\n".join(f"line_{i} " + ("x" * 20) for i in range(1, 220))
        clipped = truncate_tool_output(long_text)
        self.assertIn("[TRUNCATED: showing lines 1-", clipped)
        self.assertNotIn("line_200", clipped)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ad_ok = root / "devstral_ad"
            ad_ok.mkdir()
            (ad_ok / "adapter_config.json").write_text(
                json.dumps({"base_model_name_or_path": "unsloth/Devstral-Small-2507-unsloth-bnb-4bit"}),
                encoding="utf-8",
            )
            ok, _ = verify_adapter_base_model(ad_ok, "unsloth/Devstral-Small-2507-unsloth-bnb-4bit")
            self.assertTrue(ok)

            ad_bad = root / "qwen_ad"
            ad_bad.mkdir()
            (ad_bad / "adapter_config.json").write_text(
                json.dumps({"base_model_name_or_path": "Qwen/Qwen3-Coder-30B-A3B-Instruct"}),
                encoding="utf-8",
            )
            bad, msg = verify_adapter_base_model(ad_bad, "unsloth/Devstral-Small-2507-unsloth-bnb-4bit")
            self.assertFalse(bad)
            self.assertIn("mismatch", msg.lower())

            ds_ok = root / "valid.jsonl"
            build_dataset(ds_ok, root / "ckpt.json", mock=True, limit=1)
            val = validate_dataset(ds_ok)
            self.assertTrue(val["ok"])
            self.assertEqual(val["invalid"], 0)

            ds_bad = root / "bad.jsonl"
            ds_bad.write_text('{"messages":[{"role":"user","content":"hi"}]}\n{bad_json\n', encoding="utf-8")
            val_bad = validate_dataset(ds_bad)
            self.assertFalse(val_bad["ok"])
            self.assertEqual(val_bad["invalid"], 2)

        harness = _build_stdin_stdout_harness([("2 3\n", "5\n"), ("10 20\n", "30\n")])
        cli_comp = '[TOOL_CALLS]write_file[ARGS]{"path":"solution.py","content":"a,b=map(int,input().split())\\nprint(a+b)\\n"}'
        self.assertGreater(compute_reward_signals(cli_comp, harness, language="python"), 2.0)

        bcb_test = (
            "from solution import *\nimport unittest\n"
            "class T(unittest.TestCase):\n    def test_one(self): self.assertEqual(add1(2), 3)\n"
            "if __name__ == '__main__':\n    res = unittest.main(exit=False, verbosity=1)\n    assert res.result.wasSuccessful()\n"
        )
        bcb_bad = '[TOOL_CALLS]write_file[ARGS]{"path":"solution.py","content":"def add1(x): return x"}'
        bcb_good = '[TOOL_CALLS]write_file[ARGS]{"path":"solution.py","content":"def add1(x): return x + 1"}'
        self.assertLess(compute_reward_signals(bcb_bad, bcb_test, language="python"), 0.5)
        self.assertGreater(compute_reward_signals(bcb_good, bcb_test, language="python"), 2.0)

        prime_pairs = _extract_prime_cases(json.dumps({"test_cases": [{"type": "stdin_stdout", "input": "1\n", "output": "2\n"}]}))
        self.assertEqual(prime_pairs, [("1\n", "2\n")])

        self.assertEqual(train_main(["--smoke-test-grpo", "--model-tier", "24b"]), 0)

        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            (ws / "m.py").write_text("x = 1\n", encoding="utf-8")
            turns = {"n": 0}

            def forgetful_then_verified_chat(msgs, tools=None):
                turns["n"] += 1
                if turns["n"] == 1:
                    return {
                        "role": "assistant",
                        "content": '[TOOL_CALLS]write_file[ARGS]{"path":"m.py","content":"x = 2\\n"}</s>',
                    }
                if turns["n"] == 2:
                    return {"role": "assistant", "content": "Done editing m.py."}
                if turns["n"] == 3:
                    return {
                        "role": "assistant",
                        "content": '[TOOL_CALLS]run_command[ARGS]{"command":"python -c \\"import m; assert m.x == 2\\""}</s>',
                    }
                return {"role": "assistant", "content": "Verified m.py passes."}

            ag = VarmaanAgent(ws, forgetful_then_verified_chat, max_steps=6, review_passes=0)
            res = ag.run("Update x=2 in m.py")
            self.assertTrue(res.success)
            self.assertTrue(any("without running tests" in str(m.get("content", "")) for m in res.messages if m.get("role") == "user"))

    def test_v19_compaction_loop_guard_direct_anchor_and_dpo_plan(self) -> None:
        long_history = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "TASK"},
        ]
        for idx in range(12):
            long_history.append({"role": "assistant", "content": f"step {idx}"})
            long_history.append({"role": "tool", "content": "x" * 600})
        compacted = compact_messages_for_model(long_history, keep_recent=4, max_mid_obs_chars=100)
        self.assertEqual(len(compacted), len(long_history))
        self.assertIn("[compacted earlier observation]", compacted[3]["content"])
        self.assertEqual(compacted[-1]["content"], "x" * 600)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out_jsonl = root / "train.jsonl"
            ckpt_json = root / "ckpt.json"
            dpo_jsonl = root / "dpo.jsonl"
            stats = build_dataset(out_jsonl, ckpt_json, mock=True, limit=3, dpo_output_path=dpo_jsonl)
            self.assertEqual(stats["dpo_pairs"], 3)
            dpo_lines = [json.loads(ln) for ln in dpo_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual(len(dpo_lines), 3)
            self.assertNotEqual(dpo_lines[0]["chosen"], dpo_lines[0]["rejected"])

            ok_direct, dmsgs = build_direct_code_completion_trace(
                {
                    "task_id": "t_direct",
                    "language": "python",
                    "prompt": "Write sq(n).",
                    "target_file": "solution.py",
                    "reference_code": "def sq(n):\n    return n * n\n",
                },
                root,
            )
            self.assertTrue(ok_direct)
            self.assertTrue(is_valid_training_record(dmsgs))
            self.assertNotIn("[TOOL_CALLS]", dmsgs[-1]["content"])

            ws = root / "loop_ws"
            ws.mkdir()
            (ws / "a.py").write_text("def f():\n    return 1\n", encoding="utf-8")
            seen_guard = {"hit": False}
            n_turn = {"n": 0}

            def loopy_chat(msgs, tools=None):
                n_turn["n"] += 1
                if any("[LOOP_GUARD]" in str(m.get("content", "")) for m in msgs):
                    seen_guard["hit"] = True
                    return {"role": "assistant", "content": "Stopping loop."}
                if n_turn["n"] <= 4:
                    return {
                        "role": "assistant",
                        "content": '[TOOL_CALLS]read_file[ARGS]{"path":"a.py","start_line":1,"end_line":20}</s>',
                    }
                return {"role": "assistant", "content": "Done."}

            VarmaanAgent(ws, loopy_chat, max_steps=6).run("Check a.py")
            self.assertTrue(seen_guard["hit"])

        plan = detect_hardware_plan("unsloth/Devstral-Small-2507-unsloth-bnb-4bit", 2560)
        self.assertEqual(plan["lora_alpha"], plan["lora_r"])
        self.assertFalse(plan["use_rslora"])
        self.assertEqual(train_main(["--stage", "dpo", "--dry-run", "--dataset", str(ROOT_DIR / "tests" / "test_phase2_phase3.py")]), 0)

        # Verify multi-mutation bug generator for DPO
        bugs = _iter_realistic_bugs("def check(x):\n    if x >= 0:\n        return True\n    return False\n")
        self.assertGreaterEqual(len(bugs), 3)

        # Verify _tokenize_with_assistant_mask ONLY injects tools= for tool-using conversations
        seen_tools_flags: list[bool] = []

        class _TrackTok:
            def apply_chat_template(self, seq, tools=None, tokenize=True, add_generation_prompt=False):
                seen_tools_flags.append(tools is not None)
                return [1] * (len(seq) * 4 + (2 if add_generation_prompt else 0))

        _ = _tokenize_with_assistant_mask(
            [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello world"}],
            _TrackTok(),
            128,
        )
        self.assertTrue(seen_tools_flags)
        self.assertFalse(any(seen_tools_flags))

        seen_tools_flags.clear()
        _ = _tokenize_with_assistant_mask(
            [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "fix"},
                {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "function": {"name": "list_files", "arguments": {}}}]},
                {"role": "tool", "tool_call_id": "c1", "name": "list_files", "content": "a.py"},
                {"role": "assistant", "content": "done"},
            ],
            _TrackTok(),
            128,
        )
        self.assertTrue(seen_tools_flags)
        self.assertTrue(all(seen_tools_flags))

        # Verify DPO dataset validator + --smoke-test-dpo (direct + tool pairs)
        with tempfile.TemporaryDirectory() as tmp:
            dpo_file = Path(tmp) / "varmaan_dpo.jsonl"
            dpo_file.write_text(
                "\n".join(
                    [
                        json.dumps(
                            {
                                "task_id": "d1",
                                "language": "python",
                                "use_tools": False,
                                "prompt": [{"role": "user", "content": "Write f"}],
                                "chosen": [{"role": "assistant", "content": "```python\ndef f(): return 1\n```"}],
                                "rejected": [{"role": "assistant", "content": "```python\ndef f(): return 0\n```"}],
                            }
                        ),
                        json.dumps(
                            {
                                "task_id": "t1",
                                "language": "python",
                                "use_tools": True,
                                "prompt": [{"role": "user", "content": "Fix f"}],
                                "chosen": [{"role": "assistant", "content": '[TOOL_CALLS]write_file[ARGS]{"path":"f.py","content":"x=1"}</s>'}],
                                "rejected": [{"role": "assistant", "content": '[TOOL_CALLS]write_file[ARGS]{"path":"f.py","content":"x=0"}</s>'}],
                            }
                        ),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            val_dpo = validate_dpo_dataset(dpo_file)
            self.assertTrue(val_dpo["ok"])
            self.assertEqual(val_dpo["direct_pairs"], 1)
            self.assertEqual(val_dpo["tool_pairs"], 1)
            self.assertEqual(train_main(["--smoke-test-dpo", "--dpo-dataset", str(dpo_file)]), 0)

            # Verify consecutive no-tool-call cap stops early instead of burning 16 steps
            ws_nt = Path(tmp) / "nt_ws"
            ws_nt.mkdir()
            (ws_nt / "t.py").write_text("assert False\n", encoding="utf-8")
            res_nt = VarmaanAgent(ws_nt, lambda msgs, tools=None: {"role": "assistant", "content": "echo traceback"}, max_steps=16).run(
                "Fix t.py", verify_command="python t.py"
            )
            self.assertFalse(res_nt.success)
            self.assertEqual(res_nt.steps_used, 3)

            # Verify repeated failing patch_file triggers [LOOP_GUARD]
            ws_pf = Path(tmp) / "pf_ws"
            ws_pf.mkdir()
            (ws_pf / "p.py").write_text("def g(): return 1\n", encoding="utf-8")
            pf_guard = {"hit": False}
            pf_turn = {"n": 0}

            def bad_patch_chat(msgs, tools=None):
                pf_turn["n"] += 1
                if any("[LOOP_GUARD]" in str(m.get("content", "")) for m in msgs):
                    pf_guard["hit"] = True
                    return {"role": "assistant", "content": "Stopping patch loop."}
                return {
                    "role": "assistant",
                    "content": '[TOOL_CALLS]patch_file[ARGS]{"path":"p.py","target":"NONEXISTENT","replacement":"x"}</s>',
                }

            VarmaanAgent(ws_pf, bad_patch_chat, max_steps=6).run("Patch p.py")
            self.assertTrue(pf_guard["hit"])

    def test_no_curated_benchmark_leakage_and_dpo_diff_window(self) -> None:
        import re
        from benchmarks.tasks import TASKS
        from dataset.build_varmaan_dataset import _CURATED_AGENTIC_PROBS

        bench_ids = {t.task_id for t in TASKS}
        bench_files = {Path(t.target_file).name for t in TASKS}
        sym_re = re.compile(r"\b(?:def|class|function)\s+([A-Za-z_][A-Za-z0-9_]{3,})\s*[\(:]")
        bench_syms = {
            m
            for t in TASKS
            for src in t.starter_files.values()
            for m in sym_re.findall(src)
            if m not in {"__init__", "setUp", "tearDown"}
        }

        self.assertGreaterEqual(len(_CURATED_AGENTIC_PROBS), 6)
        for prob in _CURATED_AGENTIC_PROBS:
            self.assertNotIn(prob["task_id"], bench_ids)
            self.assertNotIn(Path(prob["target_file"]).name, bench_files)
            ref_syms = set(sym_re.findall(str(prob.get("reference_code") or "")))
            self.assertEqual(ref_syms & bench_syms, set(), f"Symbol leakage in {prob['task_id']}: {ref_syms & bench_syms}")

        with tempfile.TemporaryDirectory() as tmp:
            bad_dpo = Path(tmp) / "bad_dpo.jsonl"
            prefix = "a" * 1900
            bad_dpo.write_text(
                json.dumps(
                    {
                        "task_id": "trunc",
                        "language": "python",
                        "use_tools": False,
                        "prompt": [{"role": "user", "content": "Fix"}],
                        "chosen": [{"role": "assistant", "content": prefix + "_GOOD"}],
                        "rejected": [{"role": "assistant", "content": prefix + "_BAD"}],
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            res = validate_dpo_dataset(bad_dpo)
            self.assertFalse(res["ok"])
            self.assertEqual(res["invalid"], 1)

    def test_upgraded_eval_leakage_guard_mbpp_paired_metrics_and_dpo_dryrun(self) -> None:
        from training.eval_swe_humaneval import (
            _compute_paired_metrics,
            _extract_mbpp_example_assertion,
            _extract_mbpp_test_script,
            _filter_held_out,
            _grade_mbpp_sample,
            _load_training_exclusions,
            main as eval_main,
        )

        with tempfile.TemporaryDirectory() as tmp:
            tr_path = Path(tmp) / "varmaan_train.jsonl"
            tr_path.write_text(
                json.dumps(
                    {
                        "task_id": "mbpp_test_602",
                        "messages": [{"role": "user", "content": "Write a Python function to duplicate strings."}],
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            ex_ids, ex_hashes = _load_training_exclusions(str(tr_path))
            eval_rows = [
                {"task_id": "Mbpp/602", "prompt": "Different phrasing"},
                {"task_id": "HumanEval/602", "prompt": "Unrelated HumanEval prompt"},
                {"task_id": "Mbpp/999", "prompt": "  write a python function   to duplicate strings. "},
                {"task_id": "Mbpp/777", "prompt": "Completely held out task"},
            ]
            kept, skipped = _filter_held_out(eval_rows, ex_ids, ex_hashes, prompt_key="prompt")
            self.assertEqual(skipped, 2)
            self.assertEqual([r["task_id"] for r in kept], ["HumanEval/602", "Mbpp/777"])

            # Verify MBPP grading with both EvalPlus test + imports and test_list fallback
            script = _extract_mbpp_test_script({"test_imports": ["import math"], "test": "assert math.isqrt(16) == sq_root(16)"})
            self.assertTrue(_grade_mbpp_sample("```python\nimport math\ndef sq_root(x): return int(math.sqrt(x))\n```", script)[0])
            ok_bad, err_bad = _grade_mbpp_sample("```python\ndef sq_root(x): return x\n```", script)
            self.assertFalse(ok_bad)
            self.assertTrue(len(err_bad) > 0)
            list_script = _extract_mbpp_test_script({"test_list": ["assert dbl(3) == 6", "assert dbl(0) == 0"]})
            self.assertTrue(_grade_mbpp_sample("def dbl(n): return n * 2", list_script)[0])
            # Verify EvalPlus-style test (def assertion(...) with no top-level assert) still extracts test_list[0]
            ep_row = {"test_list": ["assert similar_elements((1,2),(2,3)) == (2,)"], "test": "def assertion(out, exp): assert out == exp"}
            self.assertEqual(_extract_mbpp_example_assertion(ep_row, ep_row["test"]), "assert similar_elements((1,2),(2,3)) == (2,)")

            # Verify paired flip matrix math
            paired = _compute_paired_metrics(
                [{"task_id": "a", "passed": False}, {"task_id": "b", "passed": True}, {"task_id": "c", "passed": True}, {"task_id": "d", "passed": False}],
                [{"task_id": "a", "passed": True}, {"task_id": "b", "passed": True}, {"task_id": "c", "passed": False}, {"task_id": "d", "passed": False}],
            )
            self.assertEqual(paired["flipped_win"], 1)
            self.assertEqual(paired["flipped_loss"], 1)
            self.assertEqual(paired["net_gain"], 0)
            self.assertEqual(paired["both_pass"], 1)
            self.assertEqual(paired["both_fail"], 1)

            # Verify upgraded eval dry-run defaults exclude slow sympy
            self.assertEqual(eval_main(["--dry-run", "--train-jsonl", str(tr_path)]), 0)

            # Verify --dry-run --stage dpo validates dpo_dataset (not SFT dataset)
            dpo_ok = Path(tmp) / "ok_dpo.jsonl"
            dpo_ok.write_text(
                json.dumps(
                    {
                        "task_id": "d1",
                        "language": "python",
                        "use_tools": False,
                        "prompt": [{"role": "user", "content": "Fix f"}],
                        "chosen": [{"role": "assistant", "content": "```python\ndef f(): return 1\n```"}],
                        "rejected": [{"role": "assistant", "content": "```python\ndef f(): return 0\n```"}],
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            self.assertEqual(train_main(["--dry-run", "--stage", "dpo", "--dpo-dataset", str(dpo_ok)]), 0)

    def test_dpo_device_safe_concatenated_forward_alignment(self) -> None:
        from types import SimpleNamespace
        from training.train_varmaan import _wrap_device_safe_trainer

        class _FakeTensor:
            def __init__(self, val: float, device: str) -> None:
                self.val = val
                self.device = device

            def to(self, dev: str) -> "_FakeTensor":
                return _FakeTensor(self.val, dev)

        class _FakeDPOBase:
            def __init__(self) -> None:
                self.args = SimpleNamespace(device="cuda:0", fp16=True, bf16=False)

            def concatenated_forward(self, model, batch, **kwargs):
                return {"chosen_logps": _FakeTensor(-1.2, "cuda:1"), "rejected_logps": _FakeTensor(-2.4, "cuda:1")}

            def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
                return (inputs["ref_chosen_logps"].device, inputs["ref_rejected_logps"].device)

        wrapped = _wrap_device_safe_trainer(_FakeDPOBase)()
        out = wrapped.concatenated_forward(None, {})
        self.assertEqual(out["chosen_logps"].device, "cuda:0")
        self.assertEqual(out["rejected_logps"].device, "cuda:0")
        ref_devs = wrapped.compute_loss(
            None,
            {"ref_chosen_logps": _FakeTensor(-1.0, "cuda:1"), "ref_rejected_logps": _FakeTensor(-2.0, "cuda:1")},
        )
        self.assertEqual(ref_devs, ("cuda:0", "cuda:0"))

    def test_pure_pytorch_dpo_tokenizer_and_loop(self) -> None:
        from training.train_varmaan import _run_pure_dpo_loop, _tokenize_dpo_pair

        class _WordTok:
            eos_token_id = 99

            def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
                return [min(15, (ord(ch) % 14) + 1) for ch in text]

        pair = _tokenize_dpo_pair("0123456789abcdef", "good", "bad!", _WordTok(), max_prompt_len=6, max_comp_len=4)
        self.assertIsNotNone(pair)
        assert pair is not None
        self.assertEqual(pair["prompt_len"], 6)
        # Keep-end truncation must retain the tail of the prompt
        self.assertEqual(pair["chosen_ids"][:6], _WordTok().encode("abcdef"))
        self.assertEqual(pair["chosen_ids"][-1], 99)

        try:
            import torch
            import torch.nn as nn
        except ImportError:
            return

        from contextlib import contextmanager
        from types import SimpleNamespace

        class _TinyLoRA(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.emb = nn.Embedding(100, 8)
                self.head = nn.Linear(8, 100)
                self.disabled = False
                self.saved_dirs: list[str] = []

            @contextmanager
            def disable_adapter(self):
                prev = self.disabled
                self.disabled = True
                try:
                    yield
                finally:
                    self.disabled = prev

            def forward(self, input_ids, attention_mask=None, use_cache=False):
                h = self.emb(input_ids)
                if self.disabled:
                    h = h.detach() * 0.5
                return SimpleNamespace(logits=self.head(h))

            def save_pretrained(self, path: str) -> None:
                self.saved_dirs.append(path)

        with tempfile.TemporaryDirectory() as tmp:
            model = _TinyLoRA()
            pairs = [
                {"key": "p0", "chosen_ids": [1, 2, 3, 4, 99], "rejected_ids": [1, 2, 5, 6, 99], "prompt_len": 2},
                {"key": "p1", "chosen_ids": [2, 3, 4, 7, 99], "rejected_ids": [2, 3, 8, 9, 99], "prompt_len": 2},
            ]
            res = _run_pure_dpo_loop(model, pairs, Path(tmp), beta=0.1, lr=1e-2, grad_accum=2, max_steps=1, use_fp16=False)
            self.assertEqual(res["steps"], 1)
            self.assertEqual(res["pairs_used"], 2)
            self.assertTrue((Path(tmp) / "ref_logps_cache.json").exists())
            cache = json.loads((Path(tmp) / "ref_logps_cache.json").read_text(encoding="utf-8"))
            self.assertEqual(set(cache.keys()), {"p0", "p1"})


if __name__ == "__main__":
    unittest.main()
