---
license: apache-2.0
base_model: mistralai/Devstral-Small-2507
language:
  - en
library_name: peft
tags:
  - code
  - agent
  - tool-calling
  - grpo
  - rlvr
  - devstral
  - varmaan
---

# Varmaan-24B (Devstral-Small-2507 Derivative)

**Varmaan-24B** is an open-weights, Apache-2.0 agentic software engineering adapter fine-tuned on top of [`Devstral-Small-2507`](https://huggingface.co/mistralai/Devstral-Small-2507) using multi-turn execution-verified trajectories and sandboxed GRPO (RLVR).

Varmaan is designed to navigate repositories safely under tight observation caps, locate root causes with targeted reads, apply surgical patches, and verify every edit against real unit tests or compilers before concluding.

---

## Training & Alignment Recipe

1. **Data Mix (`--v3-devstral`):**
   - **Real Multi-File Repository Trajectories:** Resolved `SWE-bench/SWE-smith-trajectories` normalized to Mistral Tekken `[TOOL_CALLS]` / `tool` turns using chronological windowing (exploration, patch edits, and final test verification within compact token limits).
   - **Hard Execution-Verified Problems:** Streamed from `bigcode/bigcodebench`, `open-r1/verifiable-coding-problems-python`, `PrimeIntellect/verifiable-coding-problems`, and `deepmind/code_contests`, plus curated Python/JavaScript multi-file and defensive security repairs.
   - **Train-to-Inference Truncation Alignment:** Every historical tool result is capped at `150` lines / `4,000` characters (`truncate_tool_output`) matching the live runtime.
2. **Stage 1 — Assistant-Only QLoRA SFT (`training/train_varmaan.py`):**
   - 4-bit `unsloth/Devstral-Small-2507-unsloth-bnb-4bit` across dual Tesla T4 GPUs (`fp16`), `r=32`, `lora_alpha=64` (`use_rslora=True`), `neftune_noise_alpha=5.0`, cosine LR `2e-5`, `1` epoch (`120` steps) with non-assistant tokens masked (`-100`).
3. **Stage 2 — Sandboxed GRPO (RLVR):**
   - Multi-part verifier (`compute_reward_signals`) scoring Mistral Tekken tool-call formatting, `ast.parse` / `node --check` syntax checks, and isolated subprocess unit-test execution (`20` steps with adaptive intermediate checkpoints).

---

## Benchmarks & Observed Training Metrics (Base Devstral-24B vs. Varmaan-24B v18)

- **v18 Training Verified (`zerosg5/varmaan-qwen3-30b-coder-train`):** `1,002` validated trajectories (`717` `SWE-bench/SWE-smith-trajectories`, `149` `bigcode/bigcodebench`, `134` `deepmind/code_contests`, `2` persona), `120` QLoRA SFT steps (`37.8%` supervised response tokens), final `eval_loss: 0.2824` (`train_loss: 0.3362`).
- **v19 Recipe Staged:** Adds 30% direct-code completion anchors, `--dpo-output` sandbox-verified preference pairs, gentle SFT LoRA (`lora_alpha=r`, `lr=1e-5`, no NEFTune noise), and `--stage dpo` to recover HumanEval + Python multi-file accuracy.

| Benchmark Suite | Base Devstral-24B (Observed) | Varmaan-24B v18 (Observed) | Notes |
|---|---:|---:|---|
| HumanEval (40 tasks, `review=0`) | `40/40 (100.0%)` (`794.9s`) | `37/40 (92.5%)` (`986.7s`) | Single-pass Python execution |
| Frontend Canvas UI (5 checks) | `5/5 (100.0%)` (`4493` chars) | `5/5 (100.0%)` (`4162` chars) | HTML5 Canvas + `node --check` |
| 11-Task Category Suite | `9/11 (81.8%)` (`3720.6s`) | `5/11 (45.5%)` (`4858.7s`) | Bug Repair `2/3`, DSA `2/3`, Security `0/2`, Multi-File `1/3` |
| SWE-bench Lite Subset (10 tasks) | `0/10 (0.0%)` (`7660.9s`) | `0/2` (Stopped @ 5h quota) | Tool loop stable (`steps=16, tools=16`, zero `raw_no_tool_call`) |

*(Recorded from completed Kaggle `T4 x2` logs `zerosg5/varmaan-devstral-base-vs-sft-comparison` and `zerosg5/varmaan-swe-bench-lite-and-humaneval-benchmark`.)*

---

## Quickstart

### 1. Run Locally with Ollama
```bash
ollama create varmaan-24b -f export/Modelfile
ollama run varmaan-24b
```

### 2. Launch Varmaan Studio Web UI (Local Ollama + 5/24h Cloud Beta)
```bash
python varmaan_agent/studio_server.py --port 7860
```
Open `http://127.0.0.1:7860` to use:
- **Local Ollama** (unlimited real streaming chat & Repo Agent connected to `http://127.0.0.1:11434/v1`)
- **Cloud Beta** (`5 runs / 24h` rolling cookie + IP rate-limited mode when `VARMAAN_BETA_BASE_URL` is configured)
- **Live Web Search & Docs Fetch** (toggle in composer; SSRF-hardened StackOverflow, GitHub, PyPI, Wikipedia + docs extraction)
- **Session Memory Graph & Code Canvas** (auto-tracked topics/files across turns plus sandboxed test execution)

### 3. CLI Agent Loop (with Optional Web Search)
```bash
python -m varmaan_agent.cli --repo /path/to/repo --task "Fix failing tests" --verify "pytest -q" --web
```

---

## License & Attribution
- Derived from `Devstral-Small-2507` under the **Apache License 2.0**.
- Training, sandbox, agent runtime, and evaluation scripts are maintained openly in this repository.
