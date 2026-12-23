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
  - dpo
  - qlora
  - devstral
  - varmaan
---

# Varmaan-24B (`v19 SFT+DPO`, Devstral-Small-2507 Derivative)

**Varmaan-24B** is an open-weights, Apache-2.0 agentic software engineering LoRA adapter published at [`ZerosCODEXD/varmaan-24b-v1-lora`](https://huggingface.co/ZerosCODEXD/varmaan-24b-v1-lora), fine-tuned on top of [`Devstral-Small-2507`](https://huggingface.co/mistralai/Devstral-Small-2507) using uncontaminated execution-verified trajectories and a device-safe pure-PyTorch offline DPO pass.

Varmaan is designed to navigate repositories safely under tight observation caps (`150` lines / `4,000` chars per tool result), locate root causes with targeted reads, apply surgical patches, and verify every edit against real unit tests or compilers before concluding.

---

## Training & Alignment Recipe (`v19 SFT+DPO`)

1. **Uncontaminated Data Mix (`dataset/build_varmaan_dataset.py`):**
   - **`682` validated multi-turn traces** (`301` `SWE-bench/SWE-smith-trajectories`, `230` `deepmind/code_contests`, `149` `bigcode/bigcodebench`, `2` persona) normalized to Mistral Tekken `[TOOL_CALLS]` / `tool` turns.
   - All benchmark-leaking curated entries were removed and replaced with disjoint sandbox-verified Python/JS tasks (`test_no_curated_benchmark_leakage_and_dpo_diff_window`).
   - **`379` sandbox-verified DPO preference pairs** (`330` tool-calling, `49` direct-code; diff positions `p50=64c`, `p90=214c`, `max=1,197c`).
   - **Train-to-Inference Truncation Alignment:** Every historical tool output is capped at `150` lines / `4,000` chars (`truncate_tool_output`) matching the live runtime.
2. **Stage 1 — Gentle Assistant-Only QLoRA SFT (`zerosg5/varmaan-qwen3-30b-coder-train`):**
   - 4-bit `unsloth/Devstral-Small-2507-unsloth-bnb-4bit` on dual Tesla T4 GPUs (`fp16`), `r=32`, `lora_alpha=32`, `lr=1e-5`, non-assistant tokens masked (`-100`), `kept=682 skipped=0 max_seq_len=2048 supervised_pct=26.1%`.
   - Final observed metrics: **`eval_loss: 0.3749`**, `train_loss: 0.4749` (`5h 50m`).
3. **Stage 2 — Device-Safe Pure-PyTorch Offline DPO (`zerosg5/varmaan-devstral-dpo-only`):**
   - Replaced TRL's `DPOTrainer` (multi-GPU `cuda:0`/`cuda:1` device mismatch) with a cached pure-PyTorch DPO loop (`_run_pure_dpo_loop`) over `120` sandbox-verified pairs (`30` steps × `grad_accum=4`).
   - Reference log-probs precomputed in `761.9s` (`12m 42s`).
   - Step progression: Step 1 `loss=0.3844 acc=0.75 margin=1.1047` → Step 15 `loss=0.0892 acc=1.00 margin=5.0394` → Step 30 **`loss=0.0849 acc=1.00 margin=5.9707 grad_norm=1.668`** (`55m 45s`).
   - Exported `dpo/final_dpo_adapter` + `export/Modelfile`.

---

## Benchmarks (Observed Uncontaminated Kaggle `T4 x2` Runs)

Recorded from `zerosg5/varmaan-swe-bench-lite-and-humaneval-benchmark` (v8, fixed EvalPlus MBPP+ grader, train-set leakage guard enabled, `review_passes=0`):

| Benchmark Suite | Base `Devstral-24B` | `Varmaan-24B` (`v19 SFT+DPO`) | Notes |
|---|---:|---:|---|
| **HumanEval (40 tasks)** | `40/40 (100.0%)` | **`39/40 (97.5%)`** | `0W / 1L` (missed `HumanEval/32`) |
| **MBPP+ (50 tasks, EvalPlus)** | `42/50 (84.0%)` | **`41/50 (82.0%)`** | `0W / 1L` (missed `71`) |
| **Clean Agent Suite (11 tasks)** | `10/11 (90.9%)` | **`9/11 (81.8%)`** | **`avg_steps=5.89` vs `7.40` (~20% fewer steps)**; `1W / 2L` (won `py_multifile_expr_eval`, lost `py_csv_quoted_parser` & `js_safe_html_render`) |
| **Combined (101 tasks)** | `92/101 (91.1%)` | **`89/101 (88.1%)`** | Higher step efficiency; `no_tool=12` vs `11`, `loops=1` vs `1` |

---

## Limitations & Experimental Branches

- **Raw pass rate vs. Base:** `Varmaan-24B v19 SFT+DPO` trails Base `Devstral-Small-2507` by 1 task on each suite (`89/101` vs `92/101` combined). Its primary measured win is **~20% fewer agent steps** (`5.89` vs `7.40`) on multi-file tasks plus the verified agent harness, SSRF-safe web tools, and inspection checks.
- **Single-file UI branch (`v20 UI` — NOT released as main weights):** A separate experimental UI fine-tune (`zerosg5/varmaan-devstral-v20-ui`) improved visual polish and accent-color diversity (`5/6 = 83%` unique primary colors vs Base `3/6 = 50%` in blind Playwright Arena eval v2), but finished **`0/6`** complete HTML files at `max_new_tokens=4096` due to greedy CSS/base64 repetition loops (`do_sample=False`). It is held back from the main release; the model-agnostic UI grounding and Playwright audit modules (`varmaan_agent/design_system.py`, `varmaan_agent/ui_inspect.py`, `training/eval_ui_arena.py`) are included in the repository.

---

## Quickstart

- **Standalone `Q4_K_M` GGUF (`13.35 GiB`, 1-command Ollama):** [`ZerosCODEXD/varmaan-24b-v1-gguf`](https://huggingface.co/ZerosCODEXD/varmaan-24b-v1-gguf)
- **LoRA Adapter (`705 MiB` safetensors + `352.5 MiB` f16 LoRA GGUF):** [`ZerosCODEXD/varmaan-24b-v1-lora`](https://huggingface.co/ZerosCODEXD/varmaan-24b-v1-lora)

### 1. Run in 1 Command with Ollama (`Q4_K_M` GGUF)
```bash
ollama run hf.co/ZerosCODEXD/varmaan-24b-v1-gguf:Q4_K_M
```

### 2. Load the LoRA Adapter with Python (`transformers` + `peft`)
Requires ~16–24 GB VRAM in 4-bit (e.g., RTX 3090/4090, A100, or Kaggle `T4 x2`):
```python
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

base_id = "mistralai/Devstral-Small-2507"
lora_id = "ZerosCODEXD/varmaan-24b-v1-lora"

tok = AutoTokenizer.from_pretrained(lora_id)
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)
base = AutoModelForCausalLM.from_pretrained(base_id, quantization_config=bnb, device_map="auto")
model = PeftModel.from_pretrained(base, lora_id)
```

### 2. Python & OpenAI-Compatible API (`Ollama` / `vLLM` / `llama.cpp`)
After serving a merged build (or any compatible `Devstral-Small-2507` endpoint):
```python
from varmaan_agent.agent import OpenAICompatClient, VarmaanAgent

client = OpenAICompatClient(base_url="http://127.0.0.1:11434/v1", model="varmaan-24b")
agent = VarmaanAgent("/path/to/repo", client.chat, allow_web=True)
result = agent.run("Fix failing tests", verify_command="pytest -q")
print(result.success, result.final_message)
```
Set `VARMAAN_BASE_URL` and `VARMAAN_API_KEY` to point the CLI or Python API at any local Ollama instance or hosted OpenAI-compatible GPU server.

### 3. CLI Agent Loop (with Optional Web Search)
```bash
varmaan --repo /path/to/repo --task "Fix failing tests" --verify "pytest -q" --web
```

---

## License & Attribution
- Derived from [`mistralai/Devstral-Small-2507`](https://huggingface.co/mistralai/Devstral-Small-2507) under the **Apache License 2.0**.
- Training, sandbox, agent runtime, UI inspection, and evaluation scripts are maintained openly in [`Zeros-CodeXD/Varmaan`](https://github.com/Zeros-CodeXD/Varmaan).
