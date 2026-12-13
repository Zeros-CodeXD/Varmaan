"""Phase 3: Multi-GPU T4x2 / Unsloth QLoRA SFT, GRPO RL, and GGUF/Modelfile export."""

from __future__ import annotations

import argparse
import ast
import inspect
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from dataset.build_varmaan_dataset import validate_dataset  # noqa: E402
from dataset.sandbox import build_safe_subprocess_env, run_in_sandbox  # noqa: E402
from varmaan_agent.agent import OpenAICompatClient, parse_tool_calls  # noqa: E402
from varmaan_agent.tools import TOOL_DEFINITIONS  # noqa: E402

DEFAULT_MODEL = "unsloth/Devstral-Small-2507-unsloth-bnb-4bit"
MODEL_TIERS: dict[str, str] = {
    "24b": DEFAULT_MODEL,
    "14b": "unsloth/Qwen2.5-Coder-14B-Instruct-bnb-4bit",
    "7b": "unsloth/Qwen2.5-Coder-7B-Instruct-bnb-4bit",
    "3b": "unsloth/Qwen2.5-Coder-3B-Instruct-bnb-4bit",
}
_CODE_FENCE_RE = re.compile(r"```(?:python|py|javascript|js)?[ \t]*\r?\n(.*?)```", re.S)


def resolve_hf_token(cli_token: str | None = None) -> str | None:
    """Resolve HF_TOKEN cleanly from CLI, environment, or Kaggle Secrets without crashing."""
    token = (cli_token or os.getenv("HF_TOKEN") or "").strip()
    if not token:
        try:
            from kaggle_secrets import UserSecretsClient  # type: ignore

            token = str(UserSecretsClient().get_secret("HF_TOKEN") or "").strip()
        except Exception:
            token = ""
    if token:
        os.environ["HF_TOKEN"] = token
        try:
            from huggingface_hub import login  # type: ignore

            login(token=token, add_to_git_credential=False)
        except Exception:
            pass
        return token
    return None


def _prune_old_checkpoints(ckpt_root: Path) -> int:
    """Remove older step checkpoints under ckpt_root if disk is tight, keeping latest per stage."""
    removed = 0
    if not ckpt_root.exists():
        return 0
    for stage_dir in (ckpt_root, ckpt_root / "sft", ckpt_root / "grpo"):
        if not stage_dir.is_dir():
            continue
        ckpts = []
        for p in stage_dir.iterdir():
            if p.is_dir() and p.name.startswith("checkpoint-"):
                try:
                    ckpts.append((int(p.name.split("-", 1)[1]), p))
                except ValueError:
                    continue
        ckpts.sort(key=lambda x: x[0], reverse=True)
        for _, old_dir in ckpts[1:]:
            shutil.rmtree(old_dir, ignore_errors=True)
            removed += 1
    return removed


def preflight_check(output_dir: str | Path, dataset_path: str | Path, plan: dict[str, Any], skip_dataset_check: bool = False) -> dict[str, Any]:
    """Run <5s pre-flight VRAM, disk-space, and dataset integrity guardrails before loading 24B weights."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    disk = shutil.disk_usage(out_dir)
    free_gb = round(disk.free / (1024**3), 2)
    pruned = 0
    if free_gb < 15.0:
        pruned = _prune_old_checkpoints(out_dir)
        free_gb = round(shutil.disk_usage(out_dir).free / (1024**3), 2)

    ds_val: dict[str, Any] = {"ok": True, "skipped": True}
    if not skip_dataset_check:
        ds_val = validate_dataset(dataset_path)
        if not ds_val.get("ok"):
            raise RuntimeError(f"Dataset pre-flight validation failed for {dataset_path}: {ds_val}")

    report = {
        "gpu_count": plan["gpu_count"],
        "vram_gb": plan["vram_gb"],
        "strategy": plan["strategy"],
        "free_disk_gb": free_gb,
        "pruned_old_checkpoints": pruned,
        "dataset": ds_val,
    }
    print("PREFLIGHT_OK", json.dumps(report))
    return report


def detect_hardware_plan(
    model_name: str,
    seq_len: int,
    lora_r: int | None = None,
    lora_alpha: int | None = None,
    use_rslora: bool = False,
) -> dict[str, Any]:
    """Select Unsloth single-GPU (>=22GB) vs balanced multi-GPU 4-bit QLoRA (Kaggle T4 x2)."""
    gpu_count = 0
    vram_list: list[float] = []
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            gpu_count = torch.cuda.device_count()
            for idx in range(gpu_count):
                props = torch.cuda.get_device_properties(idx)
                vram_list.append(round(props.total_memory / (1024**3), 2))
    except ImportError:
        pass

    max_single = max(vram_list) if vram_list else 0.0
    if gpu_count >= 1 and max_single >= 22.0:
        strategy = "unsloth_single_gpu"
        max_memory = None
    elif gpu_count >= 2:
        strategy = "hf_multigpu_balanced_4bit"
        # Reserve ~2.5 GiB headroom on GPU 0 for logits/loss and ~0.5 GiB on secondary GPUs.
        max_memory = {
            i: f"{max(11, int(vram_list[i] - (2.2 if i == 0 else 0.5)))}GiB"
            for i in range(gpu_count)
        }
        max_memory["cpu"] = "24GiB"
    elif gpu_count == 1:
        strategy = "hf_single_4bit_tight"
        max_memory = {0: f"{max(10, int(max_single - 1.0))}GiB", "cpu": "24GiB"}
    else:
        strategy = "cpu_dry_run_only"
        max_memory = None

    resolved_r = lora_r if lora_r is not None else (
        16 if (gpu_count >= 2 and ("30B" in model_name or "27B" in model_name) and max_single < 20.0) else 32
    )
    resolved_alpha = lora_alpha if lora_alpha is not None else resolved_r
    return {
        "model": model_name,
        "gpu_count": gpu_count,
        "vram_gb": vram_list,
        "strategy": strategy,
        "max_seq_length": seq_len,
        "max_memory": max_memory,
        "gradient_checkpointing": True,
        "lora_r": resolved_r,
        "lora_alpha": resolved_alpha,
        "use_rslora": bool(use_rslora),
    }


def _check_syntax_ok(candidate: str, language: str) -> bool:
    if language == "python":
        try:
            ast.parse(candidate)
            return True
        except SyntaxError:
            return False
    node_bin = shutil.which("node")
    if not node_bin:
        return True
    with tempfile.TemporaryDirectory(prefix="varmaan_syn_") as tmp:
        js_path = Path(tmp) / "check.js"
        js_path.write_text(candidate, encoding="utf-8")
        proc = subprocess.run(
            [node_bin, "--check", str(js_path)],
            env=build_safe_subprocess_env(),
            capture_output=True,
            text=True,
            timeout=5,
        )
        return proc.returncode == 0


def compute_reward_signals(completion: str, tests_code: str, language: str = "python") -> float:
    """Shaped verifier reward for GRPO: Tekken/native format, syntax check, and sandbox test pass."""
    score = 0.0
    tool_code: str | None = None
    has_patch = False
    parsed_calls = parse_tool_calls({"content": completion})
    for _, name, args in parsed_calls:
        if name:
            score += 0.45
            if name == "write_file" and isinstance(args.get("content"), str):
                tool_code = args["content"]
            elif name == "patch_file" and isinstance(args.get("replacement"), str):
                has_patch = True
            break
    if not parsed_calls and ("<tool_call>" in completion or "[TOOL_CALLS]" in completion):
        score -= 0.4
    if "<tool_call>" in completion and "[TOOL_CALLS]" not in completion:
        # Penalize Qwen-XML format regression when targeting native Tekken tool calling.
        score -= 0.2

    code_match = _CODE_FENCE_RE.search(completion)
    candidate = tool_code or (code_match.group(1) if code_match else None)
    if not candidate:
        if has_patch and tests_code.strip() == "assert True":
            return round(score + 0.15, 4)
        return round(score - 0.45, 4)

    if not _check_syntax_ok(candidate, language):
        return round(score - 0.45, 4)
    score += 0.35

    if language == "python":
        is_standalone_harness = "subprocess" in tests_code or "from solution import" in tests_code or "import solution" in tests_code
        harness = tests_code if is_standalone_harness else f"from solution import *\n{tests_code}\nprint('OK')\n"
        files = {"solution.py": candidate, "test_solution.py": harness}
        cmd = "python test_solution.py"
    else:
        files = {"solution.js": candidate, "test_solution.js": f"{candidate}\n{tests_code}\n"}
        cmd = "node test_solution.js"

    sb = run_in_sandbox(files, language=language, test_command=cmd, timeout=12)
    if sb.passed:
        score += 2.0
    else:
        score -= 0.45
    return round(score, 4)


def build_modelfile_text(gguf_filename: str, base_model: str = DEFAULT_MODEL) -> str:
    """Create Ollama Modelfile aligned with base architecture + Apache 2.0 attribution."""
    m_low = base_model.lower()
    is_mistral = "devstral" in m_low or "mistral" in m_low
    lines = [
        f"# Varmaan Coding Agent (Apache 2.0 derivative fine-tuned from {base_model})",
        f"FROM ./{gguf_filename}",
        "PARAMETER temperature 0.15",
        f"PARAMETER num_ctx {'32768' if is_mistral else '8192'}",
    ]
    if is_mistral:
        lines.extend(
            [
                'PARAMETER stop "</s>"',
                'PARAMETER stop "[/INST]"',
                'TEMPLATE """{{- if .System }}[SYSTEM_PROMPT]{{ .System }}[/SYSTEM_PROMPT]{{ end -}}'
                '{{- range .Messages }}[INST]{{ .Content }}[/INST]{{ end -}}"""',
            ]
        )
    else:
        lines.extend(
            [
                'PARAMETER stop "<|im_end|>"',
                'TEMPLATE """{{- if .System }}<|im_start|>system\n{{ .System }}<|im_end|>\n{{ end -}}'
                '{{- range .Messages }}<|im_start|>{{ .Role }}\n{{ .Content }}<|im_end|>\n{{ end -}}'
                '<|im_start|>assistant\n"""',
            ]
        )
    lines.append(
        'SYSTEM """You are Varmaan, an agentic software engineer built for multi-language coding, '
        'debugging, and test-verified code repair. Inspect files, apply clean patches, and always '
        'verify with tests before concluding."""'
    )
    return "\n".join(lines) + "\n"


def _find_latest_checkpoint(output_dir: Path) -> str | None:
    if not output_dir.exists():
        return None
    ckpts = []
    for p in output_dir.iterdir():
        if p.is_dir() and p.name.startswith("checkpoint-"):
            try:
                step = int(p.name.split("-", 1)[1])
                ckpts.append((step, str(p)))
            except ValueError:
                continue
    if not ckpts:
        return None
    ckpts.sort(key=lambda item: item[0], reverse=True)
    return ckpts[0][1]


def _prepare_kbit_low_mem(model: Any) -> Any:
    """Prepare 4-bit model for QLoRA without upcasting huge fp16 embed/lm_head matrices to fp32."""
    import torch  # type: ignore

    for _, param in model.named_parameters():
        param.requires_grad = False
        if param.ndim == 1 and param.dtype in (torch.float16, torch.bfloat16):
            param.data = param.data.to(torch.float32)

    if hasattr(model, "gradient_checkpointing_enable"):
        try:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            model.gradient_checkpointing_enable()

    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    elif hasattr(model, "get_input_embeddings"):
        emb = model.get_input_embeddings()
        if emb is not None:
            emb.register_forward_hook(
                lambda _mod, _inp, out: out.requires_grad_(True) if hasattr(out, "requires_grad_") else out
            )
    return model


def _load_model_and_tokenizer(model_name: str, plan: dict[str, Any], adapter_path: Path | None = None):
    import torch  # type: ignore
    import transformers  # type: ignore
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training  # type: ignore
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig  # type: ignore

    try:
        from transformers import AutoModelForImageTextToText  # type: ignore
    except ImportError:
        AutoModelForImageTextToText = None  # type: ignore

    cfg = AutoConfig.from_pretrained(model_name, trust_remote_code=True)
    archs = getattr(cfg, "architectures", None) or []
    is_vlm = any("ConditionalGeneration" in a or "ImageTextToText" in a for a in archs)
    has_prequant = getattr(cfg, "quantization_config", None) is not None

    if plan["strategy"] == "unsloth_single_gpu" and not is_vlm:
        try:
            from unsloth import FastLanguageModel  # type: ignore

            model, tokenizer = FastLanguageModel.from_pretrained(
                model_name=model_name,
                max_seq_length=plan["max_seq_length"],
                dtype=None,
                load_in_4bit=True,
            )
            model = FastLanguageModel.get_peft_model(
                model,
                r=plan["lora_r"],
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                lora_alpha=plan.get("lora_alpha", plan["lora_r"]),
                use_rslora=bool(plan.get("use_rslora", False)),
                lora_dropout=0,
                bias="none",
                use_gradient_checkpointing="unsloth",
                random_state=3407,
            )
            return model, tokenizer
        except ImportError:
            pass

    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    offload_dir = Path(os.getenv("TMPDIR", "/tmp")) / "varmaan_offload"
    offload_dir.mkdir(parents=True, exist_ok=True)

    tokenizer_kwargs = {"trust_remote_code": True}
    if "mistral" in model_name.lower() or "devstral" in model_name.lower():
        tokenizer_kwargs["fix_mistral_regex"] = True
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name, **tokenizer_kwargs)
    except TypeError:
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model_cls = AutoModelForImageTextToText if (is_vlm and AutoModelForImageTextToText is not None) else AutoModelForCausalLM
    dtype_kw = "dtype" if int(transformers.__version__.split(".")[0]) >= 5 else "torch_dtype"
    load_kwargs: dict[str, Any] = {
        "device_map": "balanced" if plan["gpu_count"] >= 2 else "auto",
        "max_memory": plan["max_memory"],
        "offload_folder": str(offload_dir),
        "low_cpu_mem_usage": True,
        "trust_remote_code": True,
        dtype_kw: torch.float16,
    }
    if has_prequant:
        qcfg = cfg.quantization_config
        tight_gpu = bool(plan.get("vram_gb")) and max(plan["vram_gb"]) < 20.0
        if isinstance(qcfg, dict):
            qcfg["llm_int8_enable_fp32_cpu_offload"] = True
            if tight_gpu:
                qcfg["bnb_4bit_compute_dtype"] = "float16"
        else:
            if hasattr(qcfg, "llm_int8_enable_fp32_cpu_offload"):
                qcfg.llm_int8_enable_fp32_cpu_offload = True
            if tight_gpu and hasattr(qcfg, "bnb_4bit_compute_dtype"):
                qcfg.bnb_4bit_compute_dtype = torch.float16
        if tight_gpu:
            if hasattr(cfg, "torch_dtype"):
                cfg.torch_dtype = torch.float16
            if hasattr(cfg, "dtype"):
                cfg.dtype = "float16"
        load_kwargs["config"] = cfg
    else:
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
            llm_int8_enable_fp32_cpu_offload=True,
        )

    model = model_cls.from_pretrained(model_name, **load_kwargs)
    if hasattr(model, "config"):
        model.config.use_cache = False
    if hasattr(model, "generation_config") and model.generation_config is not None:
        # Clear preset max_length (e.g. 131072) so max_new_tokens never triggers conflicting warnings.
        model.generation_config.max_length = None

    model = _prepare_kbit_low_mem(model)
    if adapter_path and adapter_path.exists():
        from peft import PeftModel  # type: ignore

        model = PeftModel.from_pretrained(model, str(adapter_path), is_trainable=True)
    else:
        has_lang_prefix = any(n.startswith(("model.language_model.", "language_model.")) for n, _ in model.named_modules())
        target_modules: Any = (
            r"^(?:model\.)?language_model\..*\.(?:q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj|out_proj)$"
            if has_lang_prefix
            else ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
        )
        lora_cfg = LoraConfig(
            r=plan["lora_r"],
            lora_alpha=plan.get("lora_alpha", plan["lora_r"]),
            use_rslora=bool(plan.get("use_rslora", False)),
            lora_dropout=0.0,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=target_modules,
        )
        model = get_peft_model(model, lora_cfg)

    for _, param in model.named_parameters():
        if param.requires_grad and param.dtype != torch.float32:
            param.data = param.data.to(torch.float32)
        elif not param.requires_grad and param.dtype == torch.bfloat16:
            param.data = param.data.to(torch.float16)
    for _, buf in model.named_buffers():
        if buf.dtype == torch.bfloat16:
            buf.data = buf.data.to(torch.float16)
    if bool(plan.get("vram_gb")) and max(plan["vram_gb"]) < 20.0:
        for mod in model.modules():
            if getattr(mod, "compute_dtype", None) == torch.bfloat16:
                mod.compute_dtype = torch.float16
            qstate = getattr(getattr(mod, "weight", None), "quant_state", None)
            if qstate is not None and getattr(qstate, "dtype", None) == torch.bfloat16:
                qstate.dtype = torch.float16

    _align_output_head_device(model)
    return model, tokenizer


def _align_output_head_device(model: Any) -> None:
    """Move sharded lm_head logits back to the input-embedding GPU so SFT/GRPO loss tensors match."""
    get_in = getattr(model, "get_input_embeddings", None)
    get_out = getattr(model, "get_output_embeddings", None)
    if not callable(get_in) or not callable(get_out):
        return
    in_emb, out_emb = get_in(), get_out()
    if in_emb is None or out_emb is None:
        return
    in_param = next(in_emb.parameters(), None)
    out_param = next(out_emb.parameters(), None)
    if in_param is None or out_param is None:
        return
    target_dev = in_param.device
    if target_dev.type != "cuda" or out_param.device == target_dev:
        return

    def _move_logits_hook(_mod: Any, _inp: Any, out: Any) -> Any:
        if hasattr(out, "device") and out.device != target_dev:
            return out.to(target_dev)
        return out

    out_emb.register_forward_hook(_move_logits_hook)


def _expected_logps_return_arity(base_cls: Any) -> int:
    """Detect whether base_cls._get_per_token_logps_and_entropies returns 2 or 3 values (e.g. TRL aux_loss)."""
    fn = getattr(base_cls, "_get_per_token_logps_and_entropies", None)
    if fn is not None:
        try:
            src = textwrap.dedent(inspect.getsource(fn))
            tree = ast.parse(src)
            for node in ast.walk(tree):
                if isinstance(node, ast.Return) and isinstance(node.value, ast.Tuple):
                    if len(node.value.elts) >= 3:
                        return len(node.value.elts)
        except Exception:
            pass
    try:
        cls_src = inspect.getsource(base_cls)
        if "aux_loss" in cls_src and "_get_per_token_logps_and_entropies" in cls_src:
            return 3
    except Exception:
        pass
    return 2


def _wrap_device_safe_trainer(base_cls: Any, use_base_trainer_loss: bool = False, use_safe_logps: bool = False) -> Any:
    """Align multi-GPU step/loss tensors and bypass Triton fused_lm_head on sharded T4s."""
    expected_logps_arity = _expected_logps_return_arity(base_cls) if use_safe_logps else 2

    class _DeviceSafeTrainer(base_cls):
        def _prepare_inputs(self, inputs: Any) -> Any:
            import torch  # type: ignore

            # GRPOTrainer._prepare_inputs runs model.generate() outside Trainer's fp16 context.
            if torch.cuda.is_available() and not self.args.bf16:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    return super()._prepare_inputs(inputs)
            return super()._prepare_inputs(inputs)

        def _get_per_token_logps_and_entropies(
            self,
            model: Any,
            input_ids: Any,
            attention_mask: Any,
            logits_to_keep: int,
            batch_size: int | None = None,
            compute_entropy: bool = False,
            **extra_kwargs: Any,
        ) -> Any:
            import torch  # type: ignore
            import torch.nn.functional as F  # type: ignore

            if not use_safe_logps and hasattr(super(), "_get_per_token_logps_and_entropies"):
                return super()._get_per_token_logps_and_entropies(
                    model,
                    input_ids,
                    attention_mask,
                    logits_to_keep,
                    batch_size=batch_size,
                    compute_entropy=compute_entropy,
                    **extra_kwargs,
                )

            # Pure-PyTorch chunked logprobs avoiding TRL's Triton chunked_logprob multi-GPU crash.
            chunk = max(1, int(batch_size or input_ids.shape[0]))
            fwd_extras = {k: v for k, v in extra_kwargs.items() if v is not None and k != "fused_lm_head"}
            temp = float(getattr(self, "temperature", 1.0) or 1.0)
            logp_chunks: list[Any] = []
            ent_chunks: list[Any] = []
            for start in range(0, input_ids.shape[0], chunk):
                end = start + chunk
                sub_ids = input_ids[start:end]
                sub_mask = attention_mask[start:end] if attention_mask is not None else None
                try:
                    out = model(
                        input_ids=sub_ids,
                        attention_mask=sub_mask,
                        logits_to_keep=logits_to_keep + 1,
                        **fwd_extras,
                    )
                except TypeError:
                    out = model(input_ids=sub_ids, attention_mask=sub_mask, **fwd_extras)
                logits = out.logits
                if logits.shape[1] > logits_to_keep:
                    logits = logits[:, -(logits_to_keep + 1) : -1, :]
                logits = logits / temp
                targets = sub_ids[:, -logits_to_keep:].to(logits.device)
                row_logps: list[Any] = []
                row_ents: list[Any] = []
                for row_l, row_t in zip(logits, targets):
                    lp = F.log_softmax(row_l.float(), dim=-1)
                    row_logps.append(lp.gather(-1, row_t.unsqueeze(-1)).squeeze(-1))
                    if compute_entropy:
                        row_ents.append(-(lp.exp() * lp).sum(dim=-1))
                logp_chunks.append(torch.stack(row_logps, dim=0))
                if compute_entropy:
                    ent_chunks.append(torch.stack(row_ents, dim=0))
            all_logps = torch.cat(logp_chunks, dim=0)
            all_ents = torch.cat(ent_chunks, dim=0) if compute_entropy else None
            if expected_logps_arity >= 3:
                return (all_logps, all_ents, None)
            return (all_logps, all_ents)

        def compute_loss(self, model: Any, inputs: Any, return_outputs: bool = False, **kwargs: Any) -> Any:
            import torch  # type: ignore
            from transformers import Trainer  # type: ignore

            num_items = kwargs.get("num_items_in_batch")
            if hasattr(num_items, "device") and num_items.device != self.args.device:
                kwargs = dict(kwargs)
                kwargs["num_items_in_batch"] = num_items.to(self.args.device)

            def _run_loss() -> Any:
                if use_base_trainer_loss:
                    return Trainer.compute_loss(self, model, inputs, return_outputs=return_outputs, **kwargs)
                return super(_DeviceSafeTrainer, self).compute_loss(model, inputs, return_outputs=return_outputs, **kwargs)

            if torch.cuda.is_available() and not self.args.fp16 and not self.args.bf16:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    return _run_loss()
            return _run_loss()

        def training_step(self, *t_args: Any, **t_kwargs: Any) -> Any:
            loss = super().training_step(*t_args, **t_kwargs)
            tr_loss = getattr(self, "_tr_loss", None)
            target_dev = tr_loss.device if tr_loss is not None else self.args.device
            if hasattr(loss, "device") and loss.device != target_dev:
                return loss.to(target_dev)
            return loss

    return _DeviceSafeTrainer


def _filter_kwargs(cls: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
    """Filter kwargs against target class signature for cross-version TRL compatibility."""
    sig = inspect.signature(cls.__init__)
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return kwargs
    allowed = set(sig.parameters.keys())
    return {k: v for k, v in kwargs.items() if k in allowed}


def _tokenize_with_assistant_mask(messages: list[dict[str, Any]], tokenizer: Any, max_seq_len: int) -> dict[str, Any] | None:
    """Apply native chat template with tools=TOOL_DEFINITIONS and compute assistant-only labels."""
    from collections.abc import Mapping

    clean_msgs: list[dict[str, Any]] = []
    for m in messages:
        entry: dict[str, Any] = {"role": m.get("role", "user"), "content": str(m.get("content") or "")}
        if m.get("tool_calls"):
            entry["tool_calls"] = m["tool_calls"]
        if m.get("tool_call_id"):
            entry["tool_call_id"] = m["tool_call_id"]
        if m.get("name"):
            entry["name"] = m["name"]
        clean_msgs.append(entry)

    def _extract_ids(raw: Any) -> list[int]:
        if isinstance(raw, Mapping) or hasattr(raw, "get"):
            raw = raw["input_ids"]
        elif hasattr(raw, "input_ids"):
            raw = raw.input_ids
        if hasattr(raw, "tolist"):
            raw = raw.tolist()
        out = list(raw)
        if out and isinstance(out[0], list):
            out = list(out[0])
        return [int(x) for x in out]

    def _apply(seq: list[dict[str, Any]], add_gen: bool) -> list[int]:
        try:
            raw = tokenizer.apply_chat_template(
                seq,
                tools=TOOL_DEFINITIONS,
                tokenize=True,
                add_generation_prompt=add_gen,
            )
        except Exception:
            raw = tokenizer.apply_chat_template(
                seq,
                tokenize=True,
                add_generation_prompt=add_gen,
            )
        return _extract_ids(raw)

    try:
        full_ids = _apply(clean_msgs, add_gen=False)
    except Exception as exc:
        print(f"SFT_TOKENIZE_ERR: {exc!r}")
        return None
    if not full_ids:
        return None

    labels = [-100] * len(full_ids)
    matched_any = False
    for idx, msg in enumerate(clean_msgs):
        if msg["role"] != "assistant":
            continue
        try:
            start = len(_apply(clean_msgs[:idx], add_gen=True))
            end = len(_apply(clean_msgs[: idx + 1], add_gen=False))
        except Exception as exc:
            print(f"SFT_MASK_STEP_WARN: {exc!r}")
            continue
        end = min(end, len(full_ids))
        if start < end:
            matched_any = True
            for pos in range(max(0, start), end):
                labels[pos] = full_ids[pos]

    if not matched_any:
        # Safe fallback: mask only the initial prompt prefix if per-turn prefix alignment differed.
        first_asst = next((i for i, m in enumerate(clean_msgs) if m["role"] == "assistant"), len(clean_msgs))
        try:
            p_start = len(_apply(clean_msgs[:first_asst], add_gen=True))
        except Exception:
            p_start = 0
        for pos in range(min(p_start, len(full_ids)), len(full_ids)):
            labels[pos] = full_ids[pos]

    full_ids = full_ids[:max_seq_len]
    labels = labels[:max_seq_len]
    if not any(lbl != -100 for lbl in labels):
        return None
    return {
        "input_ids": full_ids,
        "attention_mask": [1] * len(full_ids),
        "labels": labels,
    }


def run_sft(args: argparse.Namespace, plan: dict[str, Any]) -> None:
    from datasets import Dataset  # type: ignore
    from transformers import DataCollatorForSeq2Seq, Trainer, TrainingArguments  # type: ignore

    model, tokenizer = _load_model_and_tokenizer(args.model, plan)
    tokenized_rows: list[dict[str, Any]] = []
    skipped = 0
    with Path(args.dataset).open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            item = _tokenize_with_assistant_mask(rec.get("messages") or [], tokenizer, plan["max_seq_length"])
            if item is not None:
                tokenized_rows.append(item)
            else:
                skipped += 1
    if not tokenized_rows:
        raise RuntimeError(f"No valid SFT examples could be tokenized from {args.dataset}")
    total_toks = sum(len(r["input_ids"]) for r in tokenized_rows)
    asst_toks = sum(sum(1 for l in r["labels"] if l != -100) for r in tokenized_rows)
    sup_pct = round(100.0 * asst_toks / max(1, total_toks), 1)
    print(f"SFT_TOKENIZED kept={len(tokenized_rows)} skipped={skipped} max_seq_len={plan['max_seq_length']} supervised_pct={sup_pct}%")

    rng = random.Random(42)
    rng.shuffle(tokenized_rows)
    val_count = max(1, int(len(tokenized_rows) * 0.05)) if len(tokenized_rows) >= 40 else 0
    eval_ds = Dataset.from_list(tokenized_rows[:val_count]) if val_count > 0 else None
    train_ds = Dataset.from_list(tokenized_rows[val_count:])
    out_dir = Path(args.output_dir) / "sft"
    out_dir.mkdir(parents=True, exist_ok=True)
    resume_ckpt = _find_latest_checkpoint(out_dir) if args.auto_resume else None

    save_every = 50 if args.max_steps <= 0 else max(20, min(60, args.max_steps // 2))
    ta_params = set(inspect.signature(TrainingArguments.__init__).parameters.keys())
    eval_kw = "eval_strategy" if "eval_strategy" in ta_params else "evaluation_strategy"
    use_hub = bool(getattr(args, "push_hub_checkpoints", False) and os.getenv("HF_TOKEN") and getattr(args, "hf_repo", None))
    raw_cfg = {
        "output_dir": str(out_dir),
        "per_device_train_batch_size": 1,
        "per_device_eval_batch_size": 1,
        "eval_accumulation_steps": 4,
        "gradient_accumulation_steps": args.grad_accum,
        "learning_rate": args.lr,
        "weight_decay": 0.01,
        "num_train_epochs": args.epochs,
        "max_steps": args.max_steps,
        "logging_steps": 5,
        "save_steps": save_every,
        eval_kw: "steps" if eval_ds is not None else "no",
        "eval_steps": save_every,
        "save_total_limit": 3,
        "fp16": "qwen3.8" not in args.model.lower() and "qwen3.5" not in args.model.lower(),
        "bf16": False,
        "max_grad_norm": 0.5,
        "optim": "paged_adamw_8bit",
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "lr_scheduler_type": "cosine",
        "warmup_ratio": 0.06,
        "remove_unused_columns": False,
        "report_to": "none",
    }
    if float(getattr(args, "neftune_alpha", 0.0) or 0.0) > 0.0:
        raw_cfg["neftune_noise_alpha"] = float(args.neftune_alpha)
    if use_hub:
        raw_cfg["push_to_hub"] = True
        raw_cfg["hub_model_id"] = args.hf_repo
        raw_cfg["hub_strategy"] = "checkpoint"
    cfg = TrainingArguments(**_filter_kwargs(TrainingArguments, raw_cfg))
    collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, padding=True, label_pad_token_id=-100)
    SafeTrainer = _wrap_device_safe_trainer(Trainer, use_base_trainer_loss=False)
    trainer = SafeTrainer(model=model, args=cfg, train_dataset=train_ds, eval_dataset=eval_ds, data_collator=collator)
    trainer.train(resume_from_checkpoint=resume_ckpt)
    trainer.save_model(str(out_dir / "final_adapter"))
    tokenizer.save_pretrained(str(out_dir / "final_adapter"))


def run_grpo(args: argparse.Namespace, plan: dict[str, Any]) -> None:
    from datasets import Dataset  # type: ignore
    from peft import PeftModel  # type: ignore
    from trl import GRPOConfig, GRPOTrainer  # type: ignore

    sft_adapter = Path(args.output_dir) / "sft" / "final_adapter"
    model, tokenizer = _load_model_and_tokenizer(
        args.model,
        plan,
        adapter_path=sft_adapter if sft_adapter.exists() else None,
    )

    tested_rows = []
    fallback_rows = []
    with Path(args.dataset).open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            obj = json.loads(line)
            msgs = obj.get("messages") or []
            sys_msgs = [m["content"] for m in msgs if m.get("role") == "system"]
            user_msgs = [m["content"] for m in msgs if m.get("role") == "user"]
            if not user_msgs:
                continue
            raw_task = user_msgs[0].split("\n\nWORKSPACE:", 1)[0].strip()
            lang = str(obj.get("language") or "python").lower()
            fence_lang = "javascript" if lang in {"javascript", "js", "node"} else "python"
            rl_user = (
                f"{raw_task}\n\nImplement or repair the {fence_lang} code using a write_file tool call "
                f"or one complete ```{fence_lang} code block."
            )
            prompt_msgs = [
                {"role": "system", "content": sys_msgs[0] if sys_msgs else "You are Varmaan, a helpful agentic software engineering model."},
                {"role": "user", "content": rl_user},
            ]
            try:
                chat_prompt = tokenizer.apply_chat_template(
                    prompt_msgs,
                    tools=TOOL_DEFINITIONS,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            except Exception:
                chat_prompt = tokenizer.apply_chat_template(
                    prompt_msgs,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            row = {"prompt": chat_prompt, "tests": obj.get("tests", "assert True"), "language": fence_lang}
            if obj.get("tests") and str(obj.get("tests")).strip() != "assert True":
                tested_rows.append(row)
            else:
                fallback_rows.append(row)
            if len(tested_rows) >= 400:
                break

    rows = tested_rows if tested_rows else fallback_rows[:200]
    ds = Dataset.from_list(rows)

    def _to_text(item: Any) -> str:
        if isinstance(item, str):
            return item
        if isinstance(item, list):
            return "\n".join(str(x.get("content", "")) if isinstance(x, dict) else str(x) for x in item)
        return str(item)

    def reward_func(completions: list[Any], **kwargs: Any) -> list[float]:
        tests_list = kwargs.get("tests") or ["assert True"] * len(completions)
        lang_list = kwargs.get("language") or ["python"] * len(completions)
        return [
            compute_reward_signals(_to_text(c), t, lang)
            for c, t, lang in zip(completions, tests_list, lang_list)
        ]

    out_dir = Path(args.output_dir) / "grpo"
    out_dir.mkdir(parents=True, exist_ok=True)
    tight_vram = bool(plan.get("vram_gb")) and max(plan["vram_gb"]) < 20.0
    grpo_steps = args.max_steps if args.max_steps > 0 else 150
    grpo_save_every = max(5, min(25, grpo_steps // 2))
    use_hub = bool(getattr(args, "push_hub_checkpoints", False) and os.getenv("HF_TOKEN") and getattr(args, "hf_repo", None))
    raw_cfg = {
        "output_dir": str(out_dir),
        "learning_rate": 5e-6,
        "per_device_train_batch_size": 1,
        "gradient_accumulation_steps": args.grad_accum,
        "num_generations": 2 if tight_vram else 4,
        "max_prompt_length": 768 if tight_vram else 1536,
        "max_completion_length": 512 if tight_vram else 1024,
        "max_grad_norm": 0.5,
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "max_steps": grpo_steps,
        "save_steps": grpo_save_every,
        "save_total_limit": 2,
        "fp16": "qwen3.8" not in args.model.lower() and "qwen3.5" not in args.model.lower(),
        "bf16": False,
        "use_liger_kernel": False,
        "use_liger_loss": False,
        "report_to": "none",
    }
    if use_hub:
        raw_cfg["push_to_hub"] = True
        raw_cfg["hub_model_id"] = f"{args.hf_repo}-grpo"
        raw_cfg["hub_strategy"] = "checkpoint"
    cfg = GRPOConfig(**_filter_kwargs(GRPOConfig, raw_cfg))
    trainer_kw = _filter_kwargs(
        GRPOTrainer,
        {"model": model, "processing_class": tokenizer, "tokenizer": tokenizer, "reward_funcs": [reward_func], "train_dataset": ds, "args": cfg},
    )
    SafeGRPOTrainer = _wrap_device_safe_trainer(GRPOTrainer, use_safe_logps=bool(plan["gpu_count"] >= 2 or tight_vram))
    trainer = SafeGRPOTrainer(**trainer_kw)
    if hasattr(trainer, "use_fused_lm_head"):
        trainer.use_fused_lm_head = False
    resume_ckpt = _find_latest_checkpoint(out_dir) if args.auto_resume else None
    trainer.train(resume_from_checkpoint=resume_ckpt)
    trainer.save_model(str(out_dir / "final_grpo_adapter"))


def run_dpo(args: argparse.Namespace, plan: dict[str, Any]) -> None:
    """Offline execution-verified Preference Optimization (low-VRAM alternative to GRPO on T4 x2)."""
    from datasets import Dataset  # type: ignore
    from trl import DPOConfig, DPOTrainer  # type: ignore

    dpo_path = Path(getattr(args, "dpo_dataset", None) or (Path(args.dataset).parent / "varmaan_dpo.jsonl"))
    if not dpo_path.exists():
        raise RuntimeError(f"DPO dataset not found at {dpo_path}; generate with --dpo-output first.")

    sft_adapter = Path(args.output_dir) / "sft" / "final_adapter"
    model, tokenizer = _load_model_and_tokenizer(
        args.model,
        plan,
        adapter_path=sft_adapter if sft_adapter.exists() else None,
    )

    def _fmt(msgs: Any, add_gen: bool) -> str:
        if isinstance(msgs, str):
            return msgs
        seq = _clean_messages(msgs) if not add_gen else _clean_messages(msgs)
        try:
            return str(tokenizer.apply_chat_template(seq, tokenize=False, add_generation_prompt=add_gen))
        except Exception:
            return "\n".join(f"{m['role']}: {m['content']}" for m in seq)

    dpo_rows: list[dict[str, str]] = []
    with dpo_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            obj = json.loads(line)
            prompt_txt = _fmt(obj.get("prompt") or [], add_gen=True)
            chosen_msgs = obj.get("chosen") or []
            rejected_msgs = obj.get("rejected") or []
            chosen_txt = str(chosen_msgs[0].get("content", "") if isinstance(chosen_msgs, list) and chosen_msgs else chosen_msgs).strip()
            rejected_txt = str(rejected_msgs[0].get("content", "") if isinstance(rejected_msgs, list) and rejected_msgs else rejected_msgs).strip()
            if prompt_txt and chosen_txt and rejected_txt and chosen_txt != rejected_txt:
                dpo_rows.append({"prompt": prompt_txt, "chosen": chosen_txt, "rejected": rejected_txt})

    if not dpo_rows:
        raise RuntimeError(f"No valid (chosen, rejected) pairs found in {dpo_path}")

    ds = Dataset.from_list(dpo_rows)
    out_dir = Path(args.output_dir) / "dpo"
    out_dir.mkdir(parents=True, exist_ok=True)
    dpo_steps = args.max_steps if args.max_steps > 0 else min(60, max(10, len(dpo_rows) // max(1, args.grad_accum)))
    dpo_save_every = max(5, min(20, dpo_steps // 2))
    use_hub = bool(getattr(args, "push_hub_checkpoints", False) and os.getenv("HF_TOKEN") and getattr(args, "hf_repo", None))
    raw_cfg = {
        "output_dir": str(out_dir),
        "learning_rate": min(float(args.lr), 5e-6),
        "beta": 0.1,
        "per_device_train_batch_size": 1,
        "gradient_accumulation_steps": args.grad_accum,
        "max_length": min(int(plan["max_seq_length"]), 1536),
        "max_prompt_length": 768,
        "max_grad_norm": 0.5,
        "optim": "paged_adamw_8bit",
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "max_steps": dpo_steps,
        "save_steps": dpo_save_every,
        "save_total_limit": 2,
        "fp16": "qwen3.8" not in args.model.lower() and "qwen3.5" not in args.model.lower(),
        "bf16": False,
        "logging_steps": 5,
        "remove_unused_columns": False,
        "report_to": "none",
    }
    if use_hub:
        raw_cfg["push_to_hub"] = True
        raw_cfg["hub_model_id"] = f"{args.hf_repo}-dpo"
        raw_cfg["hub_strategy"] = "checkpoint"

    cfg = DPOConfig(**_filter_kwargs(DPOConfig, raw_cfg))
    trainer_kw = _filter_kwargs(
        DPOTrainer,
        {"model": model, "ref_model": None, "processing_class": tokenizer, "tokenizer": tokenizer, "train_dataset": ds, "args": cfg},
    )
    SafeDPOTrainer = _wrap_device_safe_trainer(DPOTrainer, use_base_trainer_loss=True)
    trainer = SafeDPOTrainer(**trainer_kw)
    resume_ckpt = _find_latest_checkpoint(out_dir) if args.auto_resume else None
    trainer.train(resume_from_checkpoint=resume_ckpt)
    trainer.save_model(str(out_dir / "final_dpo_adapter"))
    tokenizer.save_pretrained(str(out_dir / "final_dpo_adapter"))


def run_grpo_smoke_test(args: argparse.Namespace, plan: dict[str, Any]) -> dict[str, Any]:
    """Verify GRPO logps tuple arity and sandbox reward pipeline before multi-hour runs."""
    r_ok = compute_reward_signals(
        '[TOOL_CALLS]write_file[ARGS]{"path":"solution.py","content":"def add(a,b):\\n    return a+b\\n"}',
        "assert add(2, 3) == 5",
        "python",
    )
    r_bad = compute_reward_signals("broken raw text no tools", "assert True", "python")
    arity = None
    try:
        from trl import GRPOTrainer  # type: ignore

        arity = _expected_logps_return_arity(GRPOTrainer)
        _ = _wrap_device_safe_trainer(GRPOTrainer, use_safe_logps=True)
    except ImportError:
        arity = "trl_not_installed"

    result = {
        "smoke_test_grpo": True,
        "reward_pass": r_ok,
        "reward_fail": r_bad,
        "detected_trl_logps_arity": arity,
        "plan": plan,
    }
    if not (r_ok > 2.0 and r_bad < 0.0):
        raise RuntimeError(f"GRPO reward sanity check failed: {result}")
    print("GRPO_SMOKE_TEST_OK", json.dumps(result))
    return result


def run_export(args: argparse.Namespace) -> None:
    out_dir = Path(args.output_dir)
    export_dir = out_dir / "export"
    export_dir.mkdir(parents=True, exist_ok=True)
    modelfile_path = export_dir / "Modelfile"
    m_low = args.model.lower()
    if "devstral" in m_low:
        gguf_name = "varmaan-devstral-24b-q4_k_m.gguf"
    elif "14b" in m_low:
        gguf_name = "varmaan-qwen2.5-14b-q4_k_m.gguf"
    elif "7b" in m_low:
        gguf_name = "varmaan-qwen2.5-7b-q4_k_m.gguf"
    elif "3b" in m_low:
        gguf_name = "varmaan-qwen2.5-3b-q4_k_m.gguf"
    else:
        gguf_name = "varmaan-model-q4_k_m.gguf"
    modelfile_path.write_text(build_modelfile_text(gguf_name, args.model), encoding="utf-8")

    # Save LoRA adapter copy inside export_dir (safe on Kaggle ~20GB disk; avoid 48GB 24B fp16 merges).
    hf_token = resolve_hf_token(getattr(args, "hf_token", None))
    adapter_dir = out_dir / "dpo" / "final_dpo_adapter"
    if not adapter_dir.exists():
        adapter_dir = out_dir / "grpo" / "final_grpo_adapter"
    if not adapter_dir.exists():
        adapter_dir = out_dir / "sft" / "final_adapter"
    if adapter_dir.exists():
        shutil.copytree(adapter_dir, export_dir / "adapter", dirs_exist_ok=True)

    if hf_token and args.hf_repo and adapter_dir.exists():
        from huggingface_hub import HfApi  # type: ignore

        api = HfApi(token=hf_token)
        api.create_repo(repo_id=args.hf_repo, exist_ok=True, private=True)
        api.upload_folder(folder_path=str(adapter_dir), repo_id=args.hf_repo)
        print(f"UPLOADED_TO_HF: {args.hf_repo}")
    summary = {"export_ready": str(modelfile_path), "adapter_exported": adapter_dir.exists(), "adapter_src": str(adapter_dir)}
    print("TRAIN_PIPELINE_DONE", json.dumps(summary))
    print(f"EXPORT_READY: {modelfile_path}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train Varmaan on Devstral-Small-2507 (24B) / multi-GPU QLoRA + GRPO")
    parser.add_argument("--stage", choices=["sft", "grpo", "dpo", "export"], default="sft")
    parser.add_argument("--model-tier", choices=list(MODEL_TIERS.keys()), default=None, help="Shortcut tier (24b/14b/7b/3b)")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--dataset", default=str(ROOT_DIR / "data" / "varmaan_train.jsonl"))
    parser.add_argument("--dpo-dataset", default=str(ROOT_DIR / "data" / "varmaan_dpo.jsonl"))
    parser.add_argument("--output-dir", default=str(ROOT_DIR / "checkpoints"))
    parser.add_argument("--seq-len", type=int, default=2560)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--lora-r", type=int, default=None, help="Override LoRA rank (default: 32 for 24B, 16 for 30B on T4)")
    parser.add_argument("--lora-alpha", type=int, default=None, help="Override LoRA alpha (default: equal to lora_r for low drift)")
    parser.add_argument("--use-rslora", action="store_true", help="Enable rank-stabilized LoRA scaling (disabled by default to avoid weight drift)")
    parser.add_argument("--neftune-alpha", type=float, default=0.0, help="Optional NEFTune noise alpha during SFT (default: 0.0)")
    parser.add_argument("--auto-resume", action="store_true", default=True)
    parser.add_argument("--push-hub-checkpoints", action="store_true", help="Sync SFT checkpoints to --hf-repo when HF_TOKEN is set")
    parser.add_argument("--hf-repo", default=None)
    parser.add_argument("--hf-token", default=None)
    parser.add_argument("--smoke-test-grpo", action="store_true", help="Run fast GRPO arity & reward verifier check and exit 0")
    parser.add_argument("--dry-run", action="store_true", help="Validate dataset, hardware plan, and export text without GPU")
    args = parser.parse_args(argv)

    if args.model_tier:
        args.model = MODEL_TIERS[args.model_tier]
    resolve_hf_token(args.hf_token)
    plan = detect_hardware_plan(
        args.model,
        args.seq_len,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        use_rslora=args.use_rslora,
    )

    if args.smoke_test_grpo:
        run_grpo_smoke_test(args, plan)
        return 0

    if args.dry_run:
        ds_exists = Path(args.dataset).exists()
        ds_val = validate_dataset(args.dataset) if ds_exists else {"ok": False, "total": 0, "valid": 0}
        summary = {"dry_run": True, "stage": args.stage, "dataset_exists": ds_exists, "dataset_records": ds_val.get("total", 0), "dataset_validation": ds_val, "plan": plan}
        print(json.dumps(summary, indent=2))
        return 0

    preflight_check(args.output_dir, args.dataset, plan, skip_dataset_check=(args.stage in {"export", "dpo"}))
    if args.stage == "sft":
        run_sft(args, plan)
    elif args.stage == "grpo":
        run_grpo(args, plan)
    elif args.stage == "dpo":
        run_dpo(args, plan)
    else:
        run_export(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
