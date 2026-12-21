"""Validate trained Varmaan weights/Modelfile and publish cleanly to Hugging Face Hub."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.download_model import DEFAULT_KAGGLE_KERNEL, download_from_kaggle, write_modelfile  # noqa: E402
from training.eval_compare import verify_adapter_base_model  # noqa: E402


def _locate_adapter_dir(weights_root: Path) -> Path | None:
    """Return highest-priority exported Devstral-compatible adapter directory."""
    candidates = [
        weights_root / "varmaan_ckpt" / "dpo" / "final_dpo_adapter",
        weights_root / "varmaan_ckpt" / "export" / "adapter",
        weights_root / "varmaan_ckpt" / "grpo" / "final_grpo_adapter",
        weights_root / "varmaan_ckpt" / "sft" / "final_adapter",
        weights_root / "adapter",
        weights_root,
    ]
    seen: set[Path] = set()
    for path in candidates + sorted(p.parent for p in weights_root.rglob("adapter_config.json")):
        resolved = path.resolve()
        if resolved in seen or not (resolved / "adapter_config.json").is_file():
            continue
        seen.add(resolved)
        ok, _ = verify_adapter_base_model(resolved, "Devstral-Small-2507")
        if ok:
            return resolved
    return None


def stage_release_bundle(
    weights_dir: Path,
    stage_dir: Path,
    model_card: Path = ROOT_DIR / "MODEL_CARD.md",
) -> dict[str, object]:
    """Assemble README.md (model card), Modelfile, and verified adapter/GGUF files for HF upload."""
    adapter_dir = _locate_adapter_dir(weights_dir)
    ggufs = sorted(p for p in weights_dir.rglob("*.gguf") if p.is_file() and p.stat().st_size > 0)
    if adapter_dir is None and not ggufs:
        raise FileNotFoundError(
            f"No valid Devstral adapter_config.json or .gguf weight file found under {weights_dir}"
        )

    stage_dir.mkdir(parents=True, exist_ok=True)
    if model_card.is_file():
        shutil.copy2(model_card, stage_dir / "README.md")

    staged_files: list[str] = ["README.md"] if (stage_dir / "README.md").is_file() else []
    if adapter_dir is not None:
        has_weights = any(adapter_dir.glob("*.safetensors")) or any(adapter_dir.glob("*.bin"))
        if not has_weights:
            raise FileNotFoundError(f"Adapter directory {adapter_dir} contains no .safetensors/.bin weight files.")
        for item in sorted(adapter_dir.iterdir()):
            if item.is_file() and item.name != "README.md":
                shutil.copy2(item, stage_dir / item.name)
                staged_files.append(item.name)

    for gguf in ggufs:
        target = stage_dir / gguf.name
        if not target.exists():
            shutil.copy2(gguf, target)
            staged_files.append(gguf.name)

    modelfile = write_modelfile(weights_dir)
    shutil.copy2(modelfile, stage_dir / "Modelfile")
    if "Modelfile" not in staged_files:
        staged_files.append("Modelfile")

    license_file = ROOT_DIR / "LICENSE"
    if license_file.is_file():
        shutil.copy2(license_file, stage_dir / "LICENSE")
        staged_files.append("LICENSE")

    return {
        "adapter_dir": str(adapter_dir) if adapter_dir else None,
        "gguf_count": len(ggufs),
        "staged_dir": str(stage_dir),
        "files": staged_files,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage and publish Varmaan weights + MODEL_CARD.md to Hugging Face Hub")
    parser.add_argument("--repo", required=True, help="Target Hugging Face repo ID (e.g. ZerosCODEXD/varmaan-devstral-24b)")
    parser.add_argument("--weights-dir", default=str(ROOT_DIR / "weights" / "varmaan-24b"), help="Local weights directory")
    parser.add_argument("--kaggle", nargs="?", const=DEFAULT_KAGGLE_KERNEL, default=None, help="Optional: fetch latest output from Kaggle first")
    parser.add_argument("--model-card", default=str(ROOT_DIR / "MODEL_CARD.md"), help="Path to MODEL_CARD.md to upload as HF README.md")
    parser.add_argument("--private", action="store_true", help="Create repo as private on Hugging Face Hub")
    parser.add_argument("--token", default=None, help="HF write token (falls back to HF_TOKEN env var)")
    parser.add_argument("--dry-run", action="store_true", help="Validate & stage files locally without uploading")
    args = parser.parse_args(argv)

    weights_dir = Path(args.weights_dir).resolve()
    if args.kaggle and not args.dry_run:
        download_from_kaggle(args.kaggle, weights_dir)

    with tempfile.TemporaryDirectory(prefix="varmaan_hf_stage_") as tmp:
        summary = stage_release_bundle(
            weights_dir=weights_dir,
            stage_dir=Path(tmp) / "bundle",
            model_card=Path(args.model_card),
        )
        if args.dry_run:
            summary["dry_run"] = True
            summary["repo"] = args.repo
            print(json.dumps(summary, indent=2))
            return 0

        try:
            from huggingface_hub import HfApi  # type: ignore
        except ImportError as exc:
            raise RuntimeError("Install huggingface_hub first: pip install -e .[download]") from exc

        token = (args.token or os.getenv("HF_TOKEN") or "").strip()
        if not token:
            raise RuntimeError("Set HF_TOKEN environment variable or pass --token with a Hugging Face write token.")

        api = HfApi(token=token)
        api.create_repo(repo_id=args.repo, exist_ok=True, private=bool(args.private))
        api.upload_folder(
            folder_path=str(summary["staged_dir"]),
            repo_id=args.repo,
            commit_message="Upload Varmaan-24B adapter, Modelfile, and MODEL_CARD",
        )
        print(f"PUBLISHED_TO_HF: https://huggingface.co/{args.repo}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
