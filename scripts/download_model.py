"""Download trained Varmaan weights/adapters from Kaggle Output or Hugging Face Hub and render Ollama Modelfile."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_KAGGLE_KERNEL = "zerosg5/varmaan-devstral-dpo-only"
DEFAULT_HF_REPO = "ZerosCODEXD/varmaan-24b-v1-lora"
DEFAULT_OUT = ROOT_DIR / "weights" / "varmaan-24b"
TEMPLATE_PATH = ROOT_DIR / "weights" / "Modelfile.template"


def write_modelfile(weights_dir: Path, base_or_gguf: str | None = None) -> Path:
    """Render weights/Modelfile pointing at a downloaded GGUF file, exported Modelfile, or base Ollama tag."""
    existing_mf = sorted(weights_dir.rglob("Modelfile"))
    if existing_mf:
        target = weights_dir / "Modelfile"
        if existing_mf[0].resolve() != target.resolve():
            shutil.copy2(existing_mf[0], target)
        return target
    ggufs = sorted(weights_dir.rglob("*.gguf"))
    from_ref = str(ggufs[0].relative_to(weights_dir)) if ggufs else (base_or_gguf or "devstral-small-2507")
    template = TEMPLATE_PATH.read_text(encoding="utf-8") if TEMPLATE_PATH.is_file() else "FROM {FROM_REF}\n"
    out_path = weights_dir / "Modelfile"
    out_path.write_text(template.replace("{FROM_REF}", from_ref), encoding="utf-8")
    return out_path


def download_from_kaggle(kernel_slug: str, out_dir: Path) -> Path:
    """Download the exported adapter and Modelfile from a completed Kaggle training kernel."""
    if not shutil.which("kaggle"):
        raise RuntimeError("Install the `kaggle` CLI and configure ~/.kaggle/kaggle.json first: pip install kaggle")
    out_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "kaggle",
            "kernels",
            "output",
            kernel_slug,
            "-p",
            str(out_dir),
            "-o",
            "--file-pattern",
            r"(export/|dpo/final_dpo_adapter/|sft/final_adapter/|grpo/final_grpo_adapter/)",
        ],
        check=True,
    )
    return out_dir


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
    parser = argparse.ArgumentParser(description="Download trained Varmaan weights from Kaggle or Hugging Face Hub")
    parser.add_argument("--kaggle", nargs="?", const=DEFAULT_KAGGLE_KERNEL, default=None, help=f"Kaggle kernel slug (default: {DEFAULT_KAGGLE_KERNEL})")
    parser.add_argument("--repo", default=None, help=f"Hugging Face model repo ID (e.g. {DEFAULT_HF_REPO})")
    parser.add_argument("--revision", default="main", help="HF branch, tag, or commit hash")
    parser.add_argument("--out", default=str(DEFAULT_OUT), help="Target directory under weights/")
    parser.add_argument("--ollama-name", default=None, help="Optional: immediately run `ollama create <name> -f Modelfile`")
    args = parser.parse_args(argv)

    if not args.kaggle and not args.repo:
        args.kaggle = DEFAULT_KAGGLE_KERNEL

    out_dir = Path(args.out).resolve()
    if args.repo:
        download_from_hf(args.repo, out_dir=out_dir, revision=args.revision)
        source_label = f"{args.repo} ({args.revision})"
    else:
        download_from_kaggle(args.kaggle, out_dir=out_dir)
        source_label = f"kaggle:{args.kaggle}"

    modelfile = write_modelfile(out_dir)
    print(f"Downloaded {source_label} -> {out_dir}")
    print(f"Ollama Modelfile ready: {modelfile}")

    if args.ollama_name:
        if not shutil.which("ollama"):
            raise RuntimeError("`ollama` binary not found in PATH.")
        subprocess.run(["ollama", "create", args.ollama_name, "-f", str(modelfile)], cwd=modelfile.parent, check=True)
        print(f"Created Ollama model: {args.ollama_name}")
    else:
        print(f"Next: cd \"{modelfile.parent}\" && ollama create varmaan-24b -f Modelfile && ollama run varmaan-24b")
    return 0


if __name__ == "__main__":
    sys.exit(main())
