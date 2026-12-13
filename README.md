<div align="center">
  <img src="assets/hero-banner.svg" alt="Varmaan-24B Open-Weight Agentic Coding Model & Runtime" width="100%"/>
</div>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-ea8c3c?style=flat-square" alt="Apache 2.0 License"/></a>
  <img src="https://img.shields.io/badge/Python-3.11%2B-27272a?style=flat-square" alt="Python 3.11+"/>
  <img src="https://img.shields.io/badge/Base-Devstral--Small--2507-18191c?style=flat-square" alt="Base Model Devstral-Small-2507"/>
  <a href="docs/index.html"><img src="https://img.shields.io/badge/Site-Project_Page-ea8c3c?style=flat-square" alt="Project Page"/></a>
</p>

**Varmaan** is an open-weight, Apache-2.0 software engineering agent runtime, post-training pipeline, and browser Studio built around [`Devstral-Small-2507`](https://huggingface.co/mistralai/Devstral-Small-2507).

It pairs an observation-capped tool loop (`150` lines / `4,000` chars per output), verified multi-turn dataset construction, dual-T4 QLoRA SFT + execution-verified GRPO training, and a zero-dependency local web Studio backed by real Ollama or OpenAI-compatible GPU endpoints.

<div align="center">
  <img src="assets/floating-cards.svg" alt="Varmaan Core Subsystems" width="100%"/>
</div>

---

## Quickstart

Core runtime tools, benchmarks, and Varmaan Studio require **Python 3.11+ standard library only** (zero mandatory `pip` dependencies).

```bash
git clone https://github.com/Zeros-CodeXD/varmaan.git
cd varmaan
pip install -e .
```

### 1. Run Varmaan Studio (Local Browser UI)
```bash
varmaan-studio --port 7860
# or: python varmaan_agent/studio_server.py --port 7860
```
Open `http://127.0.0.1:7860`:
- **Local Ollama:** Unlimited SSE streaming chat and sandboxed Repo Agent runs connected to `http://127.0.0.1:11434/v1`.
- **Cloud Beta (`5 uses / 24h`):** Rolling HMAC cookie + IP rate-limited mode enabled when `VARMAAN_BETA_BASE_URL` is configured.
- **Web Search Toggle:** Enables `web_search` and SSRF-hardened `web_fetch` with inline source citations.

### 2. Run the Coding Agent CLI
```bash
# Offline sandboxed repo repair
varmaan --repo /path/to/repo --task "Fix failing cache eviction tests" --verify "pytest -q"

# With live web search & docs fetch enabled
varmaan --repo /path/to/repo --task "Upgrade FastAPI lifespan handler" --verify "pytest -q" --web
```

---

## Downloading Released Weights

Large weight binaries (`*.safetensors`, `*.gguf`) are excluded from git by `.gitignore` and hosted on Kaggle (`zerosg5/varmaan-qwen3-30b-coder-train`). Fetch the exported v18 LoRA adapter and `Modelfile` directly into [`weights/`](weights/README.md):

```bash
pip install -e ".[download]"
python scripts/download_model.py --kaggle zerosg5/varmaan-qwen3-30b-coder-train --ollama-name varmaan-24b
```

Or download the Kaggle output bundle without auto-creating the Ollama tag:
```bash
python scripts/download_model.py --kaggle zerosg5/varmaan-qwen3-30b-coder-train
cd weights/varmaan-24b && ollama create varmaan-24b -f Modelfile && ollama run varmaan-24b
```

---

## Architecture

### Agent Tool Surface
| Tool | Default Mode | Safety & Truncation |
|---|---|---|
| `list_files`, `search_code`, `read_file` | Always enabled | Workspace-confined; `150` lines / `4,000` chars cap |
| `patch_file`, `write_file` | Always enabled | Unique snippet check; `.git/` & traversal blocked |
| `run_command` | Always enabled | Secret-stripped subprocess env (`dataset/sandbox.py`) |
| `web_search`, `web_fetch` | Opt-in (`--web` / Studio toggle) | Blocks private/loopback/octal/integer IPs & 3xx SSRF redirects |

### Post-Training Pipeline (`v18` Completed SFT Run)
1. **Verified Dataset (`dataset/build_varmaan_dataset.py`):**
   - Built `1,002` verified multi-turn traces (`717` from `SWE-bench/SWE-smith-trajectories`, `149` from `bigcode/bigcodebench`, `134` from `deepmind/code_contests`, `2` persona traces) formatted in Mistral Tekken tool calls.
2. **Stage 1: QLoRA SFT (`training/train_varmaan.py`):**
   - 4-bit `unsloth/Devstral-Small-2507-unsloth-bnb-4bit` across dual Tesla T4 GPUs (`fp16`), rank `r=32`, `use_rslora=True`, `neftune_noise_alpha=5.0`, assistant-only loss (`-100` prompt/tool masking, `supervised_pct=37.8%`), `120` steps (`train_loss: 0.3362`, `eval_loss: 0.2824`), exporting `sft/final_adapter` and `export/Modelfile`.
3. **Stage 2: Sandboxed GRPO (`RLVR`):**
   - Multi-part verifier scoring Tekken tool formatting, `ast.parse` / `node --check`, and subprocess test execution (reached step `5/20` before T4 16GB OOM; exported Stage 1 SFT weights serve as the v18 release).

---

## Benchmarks (Observed Kaggle `T4 x2` Runs)

| Benchmark Suite | Base `Devstral-24B` (Observed) | `Varmaan-24B` (`v18` SFT) | Notes |
|---|---:|---:|---|
| HumanEval (40 tasks, `review=0`) | `40/40 (100.0%)` (`794.9s`) | `37/40 (92.5%)` (`986.7s`) | Single-pass Python execution (`#8, #26, #32` regression addressed in `v19`) |
| Frontend Canvas UI (5 checks) | `5/5 (100.0%)` (`4493` chars) | `5/5 (100.0%)` (`4162` chars) | Valid HTML5 Canvas + `node --check` |
| 11-Task Category Suite | `9/11 (81.8%)` (`3720.6s`) | `5/11 (45.5%)` (`4858.7s`) | Varmaan faster on JS async/DSA (`5` vs `12` steps); `v19` DPO targets Python loop/security regressions |
| SWE-bench Lite Subset (10 tasks) | `0/10 (0.0%)` (`7660.9s`) | `0/2` (Stopped @ 5h limit) | Zero `raw_no_tool_call` on Varmaan (`steps=16, tools=16`); full 10-task pass requires faster/longer quota |

*(Observed `v18` evaluation logs from `zerosg5/varmaan-devstral-base-vs-sft-comparison` and `zerosg5/varmaan-swe-bench-lite-and-humaneval-benchmark` on Kaggle `T4 x2`. The `v19` gentle LoRA + offline DPO + 30% direct-code replay pipeline is staged in [`training/train_varmaan.py`](training/train_varmaan.py) and [`notebooks/Varmaan_Cloud_Train.ipynb`](notebooks/Varmaan_Cloud_Train.ipynb).)*

---

## Deployment (Docker & Tests)

```bash
# Public Studio container (binds 0.0.0.0:7860 with SSRF private-target protection enabled)
docker build -t varmaan-studio .
docker run -p 7860:7860 \
  -e VARMAAN_BETA_BASE_URL="https://your-gpu-endpoint/v1" \
  -e VARMAAN_BETA_MODEL="varmaan-devstral-24b" \
  varmaan-studio
```

Run the full test suite and deterministic self-test harness:
```bash
python -B -m unittest discover -s tests -v
python -B benchmarks/run_bench.py --self-test
```

---

## Repository Layout
```text
varmaan/
├── varmaan_agent/      # Core loop, Tekken parser, sandbox tools, SSRF-safe web tools, Studio server & UI
├── dataset/            # SWE-smith/BigCodeBench/CodeContests builder + subprocess sandbox
├── training/           # Multi-GPU SFT, GRPO RLVR, Modelfile export, side-by-side eval scripts
├── benchmarks/         # Deterministic category benchmark suite
├── notebooks*/         # Turnkey Kaggle T4 x2 training and evaluation notebooks
├── scripts/            # Model weights downloader & Ollama Modelfile generator
├── weights/            # Excluded weight drop-in folder + Modelfile.template
├── docs/               # GitHub Pages showcase site
├── assets/             # Animated vector banners & subsystem cards
└── tests/              # Unit, security (SSRF/CSRF/path), and Studio integration tests
```

## License & Security
- **License:** [Apache License 2.0](LICENSE)
- **Model Attribution:** Built on [`Devstral-Small-2507`](https://huggingface.co/mistralai/Devstral-Small-2507)
- **Security Policy:** See [SECURITY.md](SECURITY.md)
