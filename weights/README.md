# Model Weights Drop-In Directory

Large model binaries (`*.safetensors`, `*.gguf`, `*.bin`) are intentionally excluded by `.gitignore` so the repository clones quickly.

### 1. Download From Hugging Face (Recommended)
Public LoRA adapter, tokenizer, `Modelfile`, and Apache-2.0 `LICENSE`: **[`ZerosCODEXD/varmaan-24b-v1-lora`](https://huggingface.co/ZerosCODEXD/varmaan-24b-v1-lora)**
```bash
pip install -e ".[download]"
python scripts/download_model.py --repo ZerosCODEXD/varmaan-24b-v1-lora --ollama-name varmaan-24b
```

### 2. Or Download From the Kaggle Mirror (`v19 SFT+DPO`)
Requires Kaggle CLI credentials (`~/.kaggle/kaggle.json`):
```bash
pip install kaggle
python scripts/download_model.py --kaggle zerosg5/varmaan-devstral-dpo-only --ollama-name varmaan-24b
```

### 3. Manual GGUF / Modelfile Setup
Drop any exported `.gguf` and `Modelfile` into `weights/varmaan-24b/` and run:
```bash
ollama create varmaan-24b -f weights/varmaan-24b/Modelfile
```
