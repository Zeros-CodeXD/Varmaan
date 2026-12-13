# Model Weights Drop-In Directory

Large model binaries (`*.safetensors`, `*.gguf`, `*.bin`) are intentionally excluded by `.gitignore` so the repository clones quickly.

### 1. Download Trained v18 Weights Directly From Kaggle (Available Now)
Requires Kaggle CLI credentials (`~/.kaggle/kaggle.json`):
```bash
pip install kaggle
python scripts/download_model.py --kaggle zerosg5/varmaan-qwen3-30b-coder-train --ollama-name varmaan-24b
```

### 2. Or Download From a Hugging Face Mirror
```bash
pip install -e ".[download]"
python scripts/download_model.py --repo <hf-org>/<model-repo> --ollama-name varmaan-24b
```

### 3. Manual GGUF / Modelfile Setup
Drop any exported `.gguf` and `Modelfile` into `weights/varmaan-24b/` and run:
```bash
ollama create varmaan-24b -f weights/varmaan-24b/Modelfile
```
