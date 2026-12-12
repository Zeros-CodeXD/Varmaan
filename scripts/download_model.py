"""Download released Varmaan model weights/adapters from Hugging Face Hub and prepare an Ollama Modelfile."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT_DIR / "weights" / "varmaan-24b"
TEMPLATE_PATH = ROOT_DIR / "weights" / "Modelfile.template"


def write_modelfile(weights_dir: Path, base_or_gguf: str | None = None) -> Path:
    """Render weights/Modelfile pointing at a downloaded GGUF file or base Ollama tag."""
    ggufs = sorted(weights_dir.glob("*.gguf"))
    from_ref = f"./{ggufs[0].name}" if ggufs else (base_or_gguf or "devstral-small-2507")
    template = TEMPLATE_PATH.read_text(encoding="utf-8") if TEMPLATE_PATH.is_file() else "FROM {FROM_REF}\n"
    out_path = weights_dir / "Modelfile"
    out_path.write_text(template.replace("{FROM_REF}", from_ref), encoding="utf-8")
    return out_path


def download_from_hf(repo_id: str, out_dir: Path, revision: str = "main", token: str | None = None) -> Path:
    """Download adapter or GGUF weights from a Hugging Face repository."""
    try:
        from huggingface_hub import snapshot_download  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "Install huggingface_hub first: pip install -e .[download]  (or pip install huggingface_hub)"
        ) from exc

    out_dir.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=repo_id,
        revision=revision,
        local_dir=str(out_dir),
        token=token or os.getenv("HF_TOKEN") or None,
    )
    return out_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download released Varmaan weights from Hugging Face Hub")
    parser.add_argument("--repo", required=True, help="Hugging Face model repo ID (e.g. zerosg5/varmaan-devstral-24b)")
    parser.add_argument("--revision", default="main", help="Branch, tag, or commit hash")
    parser.add_argument("--out", default=str(DEFAULT_OUT), help="Target directory under weights/")
    parser.add_argument("--ollama-name", default=None, help="Optional: immediately run `ollama create <name> -f Modelfile`")
    args = parser.parse_args(argv)

    out_dir = Path(args.out).resolve()
    download_from_hf(args.repo, out_dir=out_dir, revision=args.revision)
    modelfile = write_modelfile(out_dir)
    print(f"Downloaded {args.repo} ({args.revision}) -> {out_dir}")
    print(f"Generated Ollama config: {modelfile}")

    if args.ollama_name:
        if not shutil.which("ollama"):
            raise RuntimeError("`ollama` binary not found in PATH.")
        subprocess.run(["ollama", "create", args.ollama_name, "-f", str(modelfile)], cwd=out_dir, check=True)
        print(f"Created Ollama model: {args.ollama_name}")
    else:
        print(f"Next: cd \"{out_dir}\" && ollama create varmaan-24b -f Modelfile && ollama run varmaan-24b")
    return 0


if __name__ == "__main__":
    sys.exit(main())
