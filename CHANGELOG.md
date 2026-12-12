# Changelog

## v0.2.0 (v18 Pipeline + Studio Web Release)
- Fixed `SWE-bench/SWE-smith-trajectories` normalization (`tool_call_ids` plural list + multi-part content blocks + chronological windowing).
- Updated training recipe to 1-epoch (`120`-step) QLoRA SFT + `20`-step sandboxed GRPO with adaptive checkpoint saving (`save_steps=10`) and `--smoke-test-grpo`.
- Added zero-dependency SSRF-hardened `web_search` (StackOverflow, GitHub, PyPI, Wikipedia, optional Tavily/Brave/SearXNG) and redirect-checked `web_fetch`.
- Upgraded Varmaan Studio with SSE token streaming, auto Session Memory Graph, IP-localized welcome greeting, and cited web sources.
- Fixed evaluation notebook adapter selection precedence (`final_grpo_adapter` over `sft/final_adapter`).

## v0.1.0 (Initial Devstral-24B Harness)
- Built 6-tool sandboxed `VarmaanAgent` loop, Mistral Tekken parser, dataset builder, and `run_bench.py` category suite.
