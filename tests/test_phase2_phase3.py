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


if __name__ == "__main__":
    unittest.main()
