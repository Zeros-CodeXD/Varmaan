# Contributing to Varmaan

## Local Development Setup
```bash
git clone https://github.com/Zeros-CodeXD/varmaan.git
cd varmaan
pip install -e .
python -B -m unittest discover -s tests -v
```

## Code Standards
1. Keep runtime components (`varmaan_agent/`, `dataset/sandbox.py`, `benchmarks/`) strictly compatible with **Python >=3.11 standard library** with zero mandatory external dependencies.
2. Any change to `tools.py`, `web_tools.py`, or `agent.py` must preserve:
   - Canonical 150-line / 4,000-character observation truncation (`truncate_tool_output`).
   - Workspace path isolation and public SSRF/redirect checks.
   - Real OpenAI-compatible client execution without fake model responses.
3. Run the full test suite and offline harness self-test before opening a PR:
   ```bash
   python -B -m unittest discover -s tests -v
   python -B benchmarks/run_bench.py --self-test
   ```
