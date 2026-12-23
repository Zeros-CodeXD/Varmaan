# Model Weights Drop-In Directory

Large model binaries (`*.safetensors`, `*.gguf`, `*.bin`) are intentionally excluded by `.gitignore` so the repository clones quickly.

### 1. Standalone `Q4_K_M` GGUF (`13.35 GiB`, Recommended for Ollama)
**[ZerosCODEXD/varmaan-24b-v1-gguf](https://huggingface.co/ZerosCODEXD/varmaan-24b-v1-gguf)** (`varmaan-24b-v1-q4_k_m.gguf` + working `Modelfile`):
```bash
# Direct 1-command run:
ollama run hf.co/ZerosCODEXD/varmaan-24b-v1-gguf:Q4_K_M

# Or download locally + register tag:
pip install -e ".[download]"
python scripts/download_model.py --repo ZerosCODEXD/varmaan-24b-v1-gguf --ollama-name varmaan-24b
```

### 2. LoRA Adapter Only (`705 MiB` safetensors + `352.5 MiB` f16 LoRA GGUF)
**[ZerosCODEXD/varmaan-24b-v1-lora](https://huggingface.co/ZerosCODEXD/varmaan-24b-v1-lora)** — for `transformers` + `peft` or `llama-server --lora`:
```bash
pip install -e ".[download]"
python scripts/download_model.py --repo ZerosCODEXD/varmaan-24b-v1-lora
```

### 3. Or Download From the Kaggle Mirror (`v19 SFT+DPO`)
Requires Kaggle CLI credentials (`~/.kaggle/kaggle.json`):
```bash
pip install kaggle
python scripts/download_model.py --kaggle zerosg5/varmaan-devstral-dpo-only
```
