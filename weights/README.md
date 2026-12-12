# Model Weights Drop-In Directory

Large model binaries (`*.safetensors`, `*.gguf`, `*.bin`) are intentionally excluded by `.gitignore` so the repository stays fast to clone.

Once **Varmaan-24B** training completes and weights are published to Hugging Face Hub:

1. Download the published adapter / GGUF directly into `weights/varmaan-24b/`:
   ```bash
   pip install -e ".[download]"
   python scripts/download_model.py --repo <Zeros-CodeXD>/varmaan-devstral-24b
   ```
2. Or register straight into local Ollama in one step:
   ```bash
   python scripts/download_model.py --repo <ZerosCODEXD>/varmaan-devstral-24b --ollama-name varmaan-24b
   ```
3. Or drop any exported `.gguf` + `Modelfile` directly into `weights/varmaan-24b/` and run:
   ```bash
   ollama create varmaan-24b -f weights/varmaan-24b/Modelfile
   ```
