"""Phase 3 cloud QLoRA SFT, GRPO, and export package for Varmaan."""

from .train_varmaan import DEFAULT_MODEL, build_modelfile_text, compute_reward_signals, detect_hardware_plan

__all__ = [
    "DEFAULT_MODEL",
    "build_modelfile_text",
    "compute_reward_signals",
    "detect_hardware_plan",
]
