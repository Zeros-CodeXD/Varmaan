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
git clone https://github.com/<Zeros-CodeXD>/varmaan.git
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

Large weight binaries (`*.safetensors`, `*.gguf`) are hosted externally on Hugging Face Hub and ignored by `.gitignore`. Once a checkpoint release is published, fetch weights directly into [`weights/`](weights/README.md):

```bash
pip install -e ".[download]"
python scripts/download_model.py --repo <ZerosCODEXD>/varmaan-devstral-24b --ollama-name varmaan-24b
```

Or download files without auto-creating the Ollama tag:
```bash
python scripts/download_model.py --repo <YOUR_HF_USERNAME>/varmaan-devstral-24b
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

### Post-Training Pipeline (`v18` Recipe)
1. **Verified Dataset (`dataset/build_varmaan_dataset.py`):**
   - Condenses resolved [`SWE-bench/SWE-smith-trajectories`](https://huggingface.co/datasets/SWE-bench/SWE-smith-trajectories) into Mistral Tekken multi-turn tool traces (initial exploration, edit steps, final test check).
   - Mixes execution-verified problems from `bigcode/bigcodebench`, `open-r1/verifiable-coding-problems-python`, `PrimeIntellect/verifiable-coding-problems`, and `deepmind/code_contests`.
2. **Stage 1 — QLoRA SFT (`training/train_varmaan.py`):**
   - 4-bit `unsloth/Devstral-Small-2507-unsloth-bnb-4bit` distributed across dual T4 GPUs (`fp16`), rank `r=32`, `use_rslora=True`, `neftune_noise_alpha=5.0`, assistant-only loss (`-100` prompt/tool masking), 1 epoch (`120` steps).
3. **Stage 2 — Sandboxed GRPO (`RLVR`):**
   - Multi-part verifier scoring Tekken tool formatting, `ast.parse` / `node --check`, and subprocess test execution (`20` steps with adaptive checkpoints).

---

## Benchmarks

| Benchmark Suite | Base `Devstral-24B` (Observed) | `Varmaan-24B` (v18) | Notes |
|---|---:|---:|---|
| HumanEval (40 tasks) | `40/40 (100.0%)` | *Pending v18 eval* | Single-pass Python execution |
| Frontend Canvas UI (5 checks) | `5/5 (100.0%)` | *Pending v18 eval* | Interactive HTML5 + `node --check` |
| 11-Task Category Suite | `8/11 (72.7%)` | *Pending v18 eval* | Bug Repair, Algorithms, Security, Multi-File |
| SWE-bench Lite Subset (10 tasks) | `0/10 (0.0%)` | *Pending v18 eval* | Real repository `FAIL_TO_PASS` patches |

*(Baseline metrics recorded on Kaggle `T4 x2`. Run `notebooks_eval/Varmaan_Eval_Compare.ipynb` and `notebooks_swe/Varmaan_SWE_HumanEval.ipynb` to reproduce after training completes.)*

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

Run the full test suite and mock harness:
```bash
python -B -m unittest discover -s tests -v
python -B benchmarks/run_bench.py --mock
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
