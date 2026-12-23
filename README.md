<div align="center">
  <img src="assets/hero-banner.svg" alt="Varmaan-24B Open-Weight Agentic Coding Model & Runtime" width="100%"/>
</div>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-ea8c3c?style=flat-square" alt="Apache 2.0 License"/></a>
  <img src="https://img.shields.io/badge/Python-3.11%2B-27272a?style=flat-square" alt="Python 3.11+"/>
  <img src="https://img.shields.io/badge/Base-Devstral--Small--2507-18191c?style=flat-square" alt="Base Model Devstral-Small-2507"/>
  <img src="https://img.shields.io/badge/Release-v0.3.0_(v19_SFT%2BDPO)-ea8c3c?style=flat-square" alt="Release v0.3.0"/>
  <a href="https://huggingface.co/ZerosCODEXD/varmaan-24b-v1-lora"><img src="https://img.shields.io/badge/Hugging_Face-varmaan--24b--v1--lora-ffd21e?style=flat-square&logo=huggingface&logoColor=18191c" alt="Hugging Face Weights"/></a>
  <a href="https://zeros-codexd.github.io/Varmaan/"><img src="https://img.shields.io/badge/Site-Project_Page-18191c?style=flat-square" alt="Project Page"/></a>
</p>

**Varmaan** is an open-weight, Apache-2.0 software engineering agent runtime, post-training pipeline, and OpenAI-compatible CLI + Python API built around [`Devstral-Small-2507`](https://huggingface.co/mistralai/Devstral-Small-2507).

It pairs an observation-capped tool loop (`150` lines / `4,000` chars per output), uncontaminated multi-turn dataset construction, dual-T4 QLoRA SFT + device-safe pure-PyTorch offline DPO training, optional Playwright UI auditing, and a zero-dependency CLI &amp; API client compatible with Ollama, vLLM, and llama.cpp.

<div align="center">
  <img src="assets/floating-cards.svg" alt="Varmaan Core Subsystems" width="100%"/>
</div>

---

## Quickstart

Core runtime tools, CLI, API client, and benchmarks require **Python 3.11+ standard library only** (zero mandatory `pip` dependencies).

```bash
git clone https://github.com/Zeros-CodeXD/Varmaan.git
cd Varmaan
pip install -e .
```

### 1. Run the Coding Agent CLI
```bash
# Offline sandboxed repo repair (uses VARMAAN_BASE_URL or local Ollama http://127.0.0.1:11434/v1)
varmaan --repo /path/to/repo --task "Fix failing cache eviction tests" --verify "pytest -q"

# With live web search & docs fetch enabled
varmaan --repo /path/to/repo --task "Upgrade FastAPI lifespan handler" --verify "pytest -q" --web
```

### 2. Python & OpenAI-Compatible API Usage
```python
from varmaan_agent.agent import OpenAICompatClient, VarmaanAgent

client = OpenAICompatClient(
    base_url="http://127.0.0.1:11434/v1",
    model="varmaan-24b",
)
agent = VarmaanAgent("/path/to/repo", client.chat, allow_web=True)
result = agent.run("Fix failing cache eviction tests", verify_command="pytest -q")
print(result.success, result.final_message)
```

---

## Downloading Released Weights (`v19 SFT+DPO`)

Standalone merged **GGUF (`Q4_K_M`, `13.35 GiB`)** and **LoRA adapter (`705 MiB` safetensors + `352.5 MiB` f16 LoRA GGUF)** are published publicly on Hugging Face:
- **Standalone GGUF (Ollama / llama.cpp):** **[`ZerosCODEXD/varmaan-24b-v1-gguf`](https://huggingface.co/ZerosCODEXD/varmaan-24b-v1-gguf)**
- **LoRA Adapter (`transformers` + `peft` / `llama.cpp --lora`):** **[`ZerosCODEXD/varmaan-24b-v1-lora`](https://huggingface.co/ZerosCODEXD/varmaan-24b-v1-lora)** (Kaggle mirror: `zerosg5/varmaan-devstral-dpo-only`)

### Option 1 — Run Locally in 1 Command with Ollama (Recommended)
Requires ~16–18 GB RAM/VRAM (`Q4_K_M`, `13.35 GiB`):
```bash
ollama run hf.co/ZerosCODEXD/varmaan-24b-v1-gguf:Q4_K_M
```
Or download with `download_model.py` and register the `varmaan-24b` tag with the bundled `Modelfile`:
```bash
pip install -e ".[download]"
python scripts/download_model.py --repo ZerosCODEXD/varmaan-24b-v1-gguf --ollama-name varmaan-24b
```

### Option 2 — Load the LoRA Adapter with `transformers` + `peft`
Requires a CUDA GPU (~16–24 GB VRAM in 4-bit, e.g., RTX 3090/4090, A100, or Kaggle `T4 x2`):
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

To publish the adapter bundle (plus `MODEL_CARD.md` as Hugging Face `README.md`) to your own Hugging Face repo:
```bash
pip install -e ".[download]"
python scripts/publish_hf.py --repo <your-hf-username>/varmaan-24b-v1-lora --kaggle zerosg5/varmaan-devstral-dpo-only
```

---

## Architecture

### Agent Tool Surface
| Tool | Default Mode | Safety & Truncation |
|---|---|---|
| `list_files`, `search_code`, `read_file` | Always enabled | Workspace-confined; `150` lines / `4,000` chars cap |
| `patch_file`, `write_file` | Always enabled | Unique snippet check; `.git/` & traversal blocked |
| `run_command` | Always enabled | Secret-stripped subprocess env (`dataset/sandbox.py`) |
| `web_search`, `web_fetch` | Opt-in (`--web`) | Blocks private/loopback/octal/integer IPs & 3xx SSRF redirects |
| `inspect_ui` | Opt-in (UI tasks only) | Playwright Chromium audit (`1440×900` + `390×844`) with honest static fallback, truncation hard-fail & dead image host checks |

### Post-Training Pipeline (`v19 SFT+DPO` Release)
1. **Uncontaminated Verified Dataset (`dataset/build_varmaan_dataset.py`):**
   - Built `682` validated multi-turn traces (`301` `SWE-bench/SWE-smith-trajectories`, `230` `deepmind/code_contests`, `149` `bigcode/bigcodebench`, `2` persona) in Mistral Tekken tool format, with all benchmark-leaking entries removed.
   - Generated `379` sandbox-verified DPO preference pairs (`330` tool-calling, `49` direct-code; diff window `p50=64c`, `p90=214c`, `max=1,197c`).
2. **Stage 1: Gentle QLoRA SFT (`training/train_varmaan.py`):**
   - 4-bit `unsloth/Devstral-Small-2507-unsloth-bnb-4bit` across dual Tesla T4 GPUs (`fp16`), `r=32`, `lora_alpha=32`, `lr=1e-5`, assistant-only loss (`-100` prompt/tool masking, `supervised_pct=26.1%`), **`eval_loss: 0.3749`**, `train_loss: 0.4749` (`5h 50m`).
3. **Stage 2: Pure-PyTorch Offline DPO (`zerosg5/varmaan-devstral-dpo-only`):**
   - Device-safe cached pure-PyTorch DPO loop (replaces TRL's `DPOTrainer` multi-GPU mismatch) trained on `120` pairs (`30` steps × `grad_accum=4`).
   - Converged from Step 1 (`loss=0.3844 acc=0.75 margin=1.1047`) to Step 30 (**`loss=0.0849 acc=1.00 margin=5.9707 grad_norm=1.668`**) in `55m 45s`, exporting `dpo/final_dpo_adapter` and `export/Modelfile`.

---

## Benchmarks (Observed Uncontaminated Kaggle `T4 x2` Runs)

Evaluated with `zerosg5/varmaan-swe-bench-lite-and-humaneval-benchmark` (v8, fixed EvalPlus MBPP+ grader, train-set leakage guard enabled, `review_passes=0`):

| Benchmark Suite | Base `Devstral-24B` | `Varmaan-24B` (`v19 SFT+DPO`) | Notes |
|---|---:|---:|---|
| **HumanEval (40 tasks)** | `40/40 (100.0%)` | **`39/40 (97.5%)`** | `0W / 1L` (missed `HumanEval/32`) |
| **MBPP+ (50 tasks, EvalPlus)** | `42/50 (84.0%)` | **`41/50 (82.0%)`** | `0W / 1L` (missed `71`) |
| **Clean Agent Suite (11 tasks)** | `10/11 (90.9%)` | **`9/11 (81.8%)`** | **`avg_steps=5.89` vs `7.40` (~20% fewer steps)**; won `py_multifile_expr_eval`, lost `py_csv_quoted_parser` & `js_safe_html_render` |
| **Combined (101 tasks)** | `92/101 (91.1%)` | **`89/101 (88.1%)`** | Consistent ~20% step reduction on multi-file tasks |

### Experimental Branch Note (`v20 UI`)
An experimental UI/UX fine-tune (`zerosg5/varmaan-devstral-v20-ui`) improved visual design and accent-color diversity (`5/6 = 83%` unique primary colors vs Base `3/6 = 50%` in blind Playwright Arena eval v2), but finished **`0/6`** complete HTML documents at `max_new_tokens=4096` due to greedy CSS/base64 repetition loops (`do_sample=False`). It is **not** shipped as the main release weights; the model-agnostic UI toolkit (`varmaan_agent/design_system.py`, `varmaan_agent/ui_inspect.py`, `dataset/extract_webdev_data.py`, `training/eval_ui_arena.py`) is included here for reuse on future bases.

---

## Tests & Self-Verification

Run the full unit and security test suite (**`30` tests**) plus the deterministic self-test harness:
```bash
python -B -m unittest discover -s tests -v
python -B benchmarks/run_bench.py --self-test
```

---

## Repository Layout
```text
Varmaan/
├── varmaan_agent/      # Core loop, Tekken parser, sandbox tools, SSRF-safe web tools, UI design rules & Playwright inspector
├── dataset/            # SWE-smith/BigCodeBench/CodeContests builder, WebDev Arena extractor + subprocess sandbox
├── training/           # Multi-GPU SFT, pure-PyTorch DPO, GRPO RLVR, Modelfile export, coding & blind UI Arena evaluators
├── benchmarks/         # Deterministic category benchmark suite
├── notebooks*/         # Turnkey Kaggle T4 x2 notebooks (SFT, DPO-only, coding eval, v20 UI train, blind UI Arena eval)
├── scripts/            # Model weights downloader, Ollama Modelfile renderer & Hugging Face publisher
├── weights/            # Excluded weight drop-in folder + Modelfile.template
├── docs/               # GitHub Pages showcase site
├── assets/             # Vector banners & subsystem cards
└── tests/              # 30 unit, security (SSRF, sandbox, path isolation), and UI/eval regression tests
```

## License & Security
- **License:** [Apache License 2.0](LICENSE)
- **Model Attribution:** Built on [`Devstral-Small-2507`](https://huggingface.co/mistralai/Devstral-Small-2507)
- **Security Policy:** See [SECURITY.md](SECURITY.md)
