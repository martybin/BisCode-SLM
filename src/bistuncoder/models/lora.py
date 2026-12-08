"""Attach LoRA adapters to a frozen 4-bit model.

Target names are checked against the loaded architecture. Adapters are applied
once. New LoRA weights stay in floating point and are the only trainable
parameters.
"""

from __future__ import annotations

from pathlib import Path

import gc

import torch
import yaml
from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training

from bistuncoder.utils.hardware import find_project_root


class LoraSetupError(ValueError):
    """The LoRA config does not match the loaded model."""


def load_lora_settings(path: Path) -> dict:
    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict) or not isinstance(loaded.get("qlora"), dict):
        raise LoraSetupError(f"{path} must contain a qlora mapping.")
    if not isinstance(loaded.get("profiles"), dict):
        raise LoraSetupError(f"{path} must contain LoRA profiles.")
    return loaded


def lora_profile(project_root: Path, name: str) -> dict:
    loaded = load_lora_settings(project_root / "configs" / "qlora.yaml")
    profiles = loaded["profiles"]
    if name not in profiles:
        known = ", ".join(sorted(profiles))
        raise LoraSetupError(f"Unknown LoRA profile {name!r}. Known profiles: {known}.")
    selected = profiles[name]
    qlora = loaded["qlora"]
    modules = [str(module) for module in selected["target_modules"]]
    if not modules:
        raise LoraSetupError(f"LoRA profile {name!r} has no target modules.")
    return {
        "name": name,
        "rank": int(selected["rank"]),
        "alpha": int(selected["alpha"]),
        "dropout": float(selected["dropout"]),
        "bias": str(qlora.get("bias", "none")),
        "target_modules": modules,
        "prepare_for_kbit_training": bool(loaded.get("prepare_for_kbit_training", True)),
    }


def module_leaf_names(model) -> set[str]:
    names = set()
    for name, _module in model.named_modules():
        leaf = name.rsplit(".", 1)[-1]
        if leaf:
            names.add(leaf)
    return names


def missing_target_modules(model, target_modules: list[str]) -> list[str]:
    present = module_leaf_names(model)
    return [name for name in target_modules if name not in present]


def count_matched_modules(model, target_modules: list[str]) -> int:
    targets = set(target_modules)
    return sum(1 for name, _module in model.named_modules() if name.rsplit(".", 1)[-1] in targets)


def logical_base_parameters(model) -> int:
    """Count unpacked weights. Packed 4-bit tensors report about half as many elements."""
    quantized_ids: set[int] = set()
    logical = 0
    for module in model.modules():
        weight = getattr(module, "weight", None)
        if weight is None or not hasattr(module, "in_features") or not hasattr(module, "out_features"):
            continue
        if type(module).__name__ not in {"Linear4bit", "Linear8bitLt"}:
            continue
        logical += int(module.in_features) * int(module.out_features)
        quantized_ids.add(id(weight))
    for parameter in model.parameters():
        if id(parameter) not in quantized_ids:
            logical += int(parameter.numel())
    return logical


def extra_fp32_cast_bytes(model) -> int:
    """Extra bytes if every non-quantized half-precision weight is stored in fp32."""
    extra = 0
    for parameter in model.parameters():
        if parameter.dtype not in {torch.float16, torch.bfloat16}:
            continue
        if parameter.__class__.__name__ == "Params4bit":
            continue
        extra += int(parameter.numel()) * (4 - parameter.element_size())
    return extra


def _prepare_base_for_training(model) -> str:
    """Freeze the base model and enable checkpointing.

    Casting the embedding and lm_head to fp32 does not fit in the free VRAM
    measured after the 4-bit load. Casting only the norm weights to fp32 makes
    the residual stream fp32, and the bf16 lm_head then rejects the dtype.
    The base weights stay in their loaded dtype. LoRA weights are created
    afterwards and are not frozen here.
    """
    for parameter in model.parameters():
        parameter.requires_grad = False
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    elif hasattr(model, "activation_checkpointing_enable"):
        model.activation_checkpointing_enable()
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    _set_use_cache(model, False)
    return (
        "froze the base model in its loaded dtype and enabled gradient checkpointing"
    )


def _is_kbit(model) -> bool:
    if getattr(model, "is_loaded_in_4bit", False) or getattr(model, "is_loaded_in_8bit", False):
        return True
    config = getattr(model, "config", None)
    quant = getattr(config, "quantization_config", None)
    return bool(getattr(quant, "load_in_4bit", False) or getattr(quant, "load_in_8bit", False))


def _already_has_adapter(model) -> bool:
    return bool(getattr(model, "peft_config", None))


def _set_use_cache(model, enabled: bool) -> None:
    config = getattr(model, "config", None)
    if config is not None and hasattr(config, "use_cache"):
        config.use_cache = enabled


def build_lora_config(profile: dict) -> LoraConfig:
    return LoraConfig(
        r=profile["rank"],
        lora_alpha=profile["alpha"],
        lora_dropout=profile["dropout"],
        bias=profile["bias"],
        target_modules=list(profile["target_modules"]),
        task_type=TaskType.CAUSAL_LM,
    )


def attach_lora(model, profile: dict):
    """Return the same model wrapped with one fresh LoRA adapter."""
    if _already_has_adapter(model):
        raise LoraSetupError("PEFT adapters are already attached. Refusing to apply them a second time.")
    missing = missing_target_modules(model, profile["target_modules"])
    if missing:
        found = ", ".join(sorted(module_leaf_names(model)))
        raise LoraSetupError(
            "These LoRA targets are not in the loaded architecture: "
            + ", ".join(missing)
            + f". Leaf modules include: {found}."
        )
    base_parameters = logical_base_parameters(model)
    matched = count_matched_modules(model, profile["target_modules"])
    preparation = "adapters_only"
    if profile.get("prepare_for_kbit_training", True) and _is_kbit(model):
        free_bytes = 0
        if torch.cuda.is_available():
            free_bytes, _total = torch.cuda.mem_get_info()
        needed = extra_fp32_cast_bytes(model)
        headroom = 512 * 1024**2
        if free_bytes > needed + headroom:
            model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
            if hasattr(model, "enable_input_require_grads"):
                model.enable_input_require_grads()
            _set_use_cache(model, False)
            preparation = "peft_prepare_model_for_kbit_training"
        else:
            preparation = _prepare_base_for_training(model)
            preparation += (
                f". Skipped the full fp32 cast because it needs {needed} extra bytes "
                f"and {free_bytes} bytes are free."
            )
    config = build_lora_config(profile)
    # The real causal LM uses the task type. A plain module in tests does not.
    if not hasattr(model, "prepare_inputs_for_generation"):
        config.task_type = None
    model = get_peft_model(model, config)
    report = trainable_report(model)
    report["base_parameters"] = base_parameters
    report["matched_modules"] = matched
    report["profile"] = profile["name"]
    report["rank"] = profile["rank"]
    report["alpha"] = profile["alpha"]
    report["dropout"] = profile["dropout"]
    report["target_modules"] = list(profile["target_modules"])
    report["preparation"] = preparation
    if base_parameters:
        report["trainable_percent"] = 100.0 * report["trainable_parameters"] / base_parameters
    _assert_adapter_state(report)
    model._bistuncoder_lora_report = report
    return model


def trainable_report(model) -> dict:
    trainable = 0
    frozen_base = 0
    trainable_base = 0
    frozen_lora = 0
    quantized_lora = []
    lora_dtypes = set()
    for name, parameter in model.named_parameters():
        count = int(parameter.numel())
        is_lora = "lora_" in name
        if is_lora:
            lora_dtypes.add(str(parameter.dtype).removeprefix("torch."))
            if parameter.__class__.__name__ == "Params4bit":
                quantized_lora.append(name)
            if parameter.requires_grad:
                trainable += count
            else:
                frozen_lora += count
        elif parameter.requires_grad:
            trainable_base += count
        else:
            frozen_base += count
    footprint = None
    base = model
    for _ in range(4):
        if hasattr(base, "get_memory_footprint"):
            footprint = int(base.get_memory_footprint())
            break
        base = getattr(base, "get_base_model", lambda: None)() or getattr(base, "base_model", None)
        if base is None:
            break
    config = getattr(model, "config", None)
    return {
        "trainable_parameters": trainable,
        "trainable_base_parameters": trainable_base,
        "frozen_base_parameters": frozen_base,
        "frozen_lora_parameters": frozen_lora,
        "quantized_lora_parameters": quantized_lora,
        "lora_dtypes": sorted(lora_dtypes),
        "frozen_pretrained": trainable_base == 0 and frozen_lora == 0 and not quantized_lora,
        "use_cache": None if config is None else getattr(config, "use_cache", None),
        "memory_footprint_bytes": footprint,
    }


def _assert_adapter_state(report: dict) -> None:
    if report["trainable_parameters"] <= 0:
        raise LoraSetupError("LoRA attached no trainable parameters.")
    if report["trainable_base_parameters"]:
        raise LoraSetupError(
            "Pretrained parameters were left trainable: "
            f"{report['trainable_base_parameters']}."
        )
    if report["frozen_lora_parameters"]:
        raise LoraSetupError("Newly initialized LoRA parameters were frozen.")
    if report["quantized_lora_parameters"]:
        raise LoraSetupError("LoRA parameters were quantized. They must stay in floating point.")


def prepare_lora(project_root: Path | None = None, profile_name: str = "default") -> dict:
    """Load the configured 4-bit model and attach one LoRA profile."""
    from bistuncoder.models.loader import load_pretrained_model
    from bistuncoder.utils.memory import vram_snapshot

    root = project_root or find_project_root()
    profile = lora_profile(root, profile_name)
    loaded = load_pretrained_model(root, generate_tokens=0)
    before = vram_snapshot()
    model = attach_lora(loaded["model"], profile)
    after = vram_snapshot()
    report = dict(model._bistuncoder_lora_report)
    report["model_id"] = loaded["report"]["model_id"]
    report["architecture"] = loaded["report"]["architecture"]
    report["vram_before_bytes"] = None if before is None else before["allocated_bytes"]
    report["vram_after_bytes"] = None if after is None else after["allocated_bytes"]
    report["backward"] = _backward_probe(model, loaded["tokenizer"])
    del model
    del loaded
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return report


def _backward_probe(model, tokenizer) -> dict:
    """One training step on a short prompt. Base weights must stay frozen."""
    text_tokenizer = tokenizer
    if not hasattr(text_tokenizer, "apply_chat_template") and hasattr(tokenizer, "tokenizer"):
        text_tokenizer = tokenizer.tokenizer
    prompt = text_tokenizer.apply_chat_template(
        [{"role": "user", "content": "Write a Python function that adds two integers."}],
        tokenize=False,
        add_generation_prompt=True,
    )
    encoded = text_tokenizer(prompt, return_tensors="pt")
    encoded = {key: value.to("cuda:0") for key, value in encoded.items()}
    labels = encoded["input_ids"].clone()
    model.train()
    try:
        outputs = model(**encoded, labels=labels)
        loss = outputs.loss
        loss.backward()
        lora_with_grad = 0
        base_with_grad = 0
        for name, parameter in model.named_parameters():
            if parameter.grad is None:
                continue
            if "lora_" in name:
                lora_with_grad += 1
            else:
                base_with_grad += 1
        return {
            "ok": bool(torch.isfinite(loss).item()) and lora_with_grad > 0 and base_with_grad == 0,
            "loss": float(loss.detach().float().cpu()),
            "lora_parameters_with_grad": lora_with_grad,
            "base_parameters_with_grad": base_with_grad,
            "error": None,
        }
    except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
        return {
            "ok": False,
            "loss": None,
            "lora_parameters_with_grad": 0,
            "base_parameters_with_grad": 0,
            "error": str(exc).splitlines()[0],
        }
