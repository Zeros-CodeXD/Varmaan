# Changelog

## v0.3.0 (`v19 SFT+DPO` Release + `v20 UI` Toolkit)
- Removed all benchmark-leaking entries from `_CURATED_AGENTIC_PROBS` and added leakage regression tests (`test_no_curated_benchmark_leakage_and_dpo_diff_window`).
- Replaced TRL's `DPOTrainer` (multi-GPU `cuda:0`/`cuda:1` crash) with a device-safe, disk-cached pure-PyTorch offline DPO loop (`_run_pure_dpo_loop`) in `training/train_varmaan.py`.
- Completed `v19 SFT+DPO` training (`zerosg5/varmaan-devstral-dpo-only`: `loss=0.0849`, `acc=1.00`, `margin=5.9707`) and fixed the EvalPlus MBPP+ grader (`_extract_mbpp_example_assertion`).
- Recorded uncontaminated `v19 SFT+DPO` benchmarks across 101 tasks: HumanEval `39/40`, MBPP+ `41/50`, Clean Agent `9/11` (`avg_steps=5.89` vs Base `7.40`, ~20% fewer steps).
- Added model-agnostic UI/UX tooling (`varmaan_agent/design_system.py`, `varmaan_agent/ui_inspect.py`, `dataset/extract_webdev_data.py`, `training/eval_ui_arena.py`) with truncation hard-fails, dead image host detection, and font-keyword filtering (`30/30` tests passing).
- Updated `MODEL_CARD.md`, `README.md`, `weights/README.md`, `docs/index.html`, and `scripts/download_model.py` default kernel to `zerosg5/varmaan-devstral-dpo-only`.

## v0.2.0 (`v18` Pipeline + CLI & API Release)
- Fixed `SWE-bench/SWE-smith-trajectories` normalization (`tool_call_ids` plural list + multi-part content blocks + chronological windowing).
- Updated training recipe to 1-epoch (`120`-step) QLoRA SFT + `20`-step sandboxed GRPO with adaptive checkpoint saving (`save_steps=10`) and `--smoke-test-grpo`.
- Added zero-dependency SSRF-hardened `web_search` (StackOverflow, GitHub, PyPI, Wikipedia, optional Tavily/Brave/SearXNG) and redirect-checked `web_fetch`.
- Added OpenAI-compatible SSE streaming (`OpenAICompatClient.chat_stream`), observation compaction (`compact_messages_for_model`), and duplicate-read loop guards for CLI and Python API workflows.

## v0.1.0 (Initial Devstral-24B Harness)
- Built 6-tool sandboxed `VarmaanAgent` loop, Mistral Tekken parser, dataset builder, and `run_bench.py` category suite.
