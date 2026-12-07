"""4-bit NF4 quantization settings for QLoRA.

The compute dtype is a single value. BF16 and FP16 are never both selected.
"""

from __future__ import annotations

from pathlib import Path

import torch
import yaml
from transformers import BitsAndBytesConfig

from bistuncoder.models.registry import ModelConfigError
from bistuncoder.utils.hardware import precision_dtype_name, resolve_precision_flags

DTYPE_BY_NAME = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}


def load_qlora_config(path: Path) -> dict:
    if not path.is_file():
        raise ModelConfigError(f"Missing QLoRA config: {path}")
    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict) or not isinstance(loaded.get("qlora"), dict):
        raise ModelConfigError(f"{path} must contain a 'qlora' mapping.")
    qlora = loaded["qlora"]
    if qlora.get("enabled") is not True or qlora.get("load_in_4bit") is not True:
        raise ModelConfigError("qlora.load_in_4bit must be true for this loader.")
    if qlora.get("quant_type") != "nf4":
        raise ModelConfigError(
            f"qlora.quant_type must be 'nf4'. Found {qlora.get('quant_type')!r}."
        )
    if qlora.get("use_double_quant") is not True:
        raise ModelConfigError("qlora.use_double_quant must be true.")
    return qlora


def resolve_compute_dtype(
    preference: str,
    *,
    bf16_supported: bool,
    fp16_supported: bool,
) -> torch.dtype:
    """Map `auto`, `bf16`, or `fp16` to one torch dtype."""
    if preference == "auto":
        flags = resolve_precision_flags(
            "auto",
            "auto",
            bf16_supported=bf16_supported,
            fp16_supported=fp16_supported,
        )
    elif preference in {"bf16", "bfloat16"}:
        flags = resolve_precision_flags(
            True,
            False,
            bf16_supported=bf16_supported,
            fp16_supported=fp16_supported,
        )
    elif preference in {"fp16", "float16"}:
        flags = resolve_precision_flags(
            False,
            True,
            bf16_supported=bf16_supported,
            fp16_supported=fp16_supported,
        )
    elif preference in {"fp32", "float32"}:
        flags = {"bf16": False, "fp16": False}
    else:
        raise ModelConfigError(
            "qlora.compute_dtype must be auto, bf16, fp16, or fp32. "
            f"Found {preference!r}."
        )
    if flags["bf16"] and flags["fp16"]:
        raise ModelConfigError("BF16 and FP16 cannot both be selected.")
    return DTYPE_BY_NAME[precision_dtype_name(flags)]


def build_bitsandbytes_config(compute_dtype: torch.dtype) -> BitsAndBytesConfig:
    if compute_dtype not in {torch.bfloat16, torch.float16, torch.float32}:
        raise ModelConfigError(f"Unsupported 4-bit compute dtype: {compute_dtype}.")
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )


def dtype_name(dtype: torch.dtype) -> str:
    return {
        torch.bfloat16: "bfloat16",
        torch.float16: "float16",
        torch.float32: "float32",
    }[dtype]


def assert_saved_quantization(saved: dict | None, compute_dtype: torch.dtype) -> None:
    """A pre-quantized checkpoint must already match the QLoRA config."""
    if not saved:
        return
    method = saved.get("quant_method")
    if method not in {None, "bitsandbytes"}:
        raise ModelConfigError(
            f"Checkpoint quantization method is {method!r}. "
            "This loader only accepts bitsandbytes NF4."
        )
    load_in_4bit = saved.get("load_in_4bit", saved.get("_load_in_4bit"))
    if load_in_4bit is not True:
        raise ModelConfigError("Checkpoint is not a 4-bit bitsandbytes model.")
    quant_type = saved.get("bnb_4bit_quant_type")
    if quant_type != "nf4":
        raise ModelConfigError(
            f"Checkpoint quant type is {quant_type!r}. Refusing to change it to nf4."
        )
    if saved.get("bnb_4bit_use_double_quant") is not True:
        raise ModelConfigError(
            "Checkpoint does not use double quantization. Refusing to change that setting."
        )
    saved_dtype = str(saved.get("bnb_4bit_compute_dtype"))
    expected = dtype_name(compute_dtype)
    if saved_dtype != expected:
        raise ModelConfigError(
            f"Checkpoint compute dtype is {saved_dtype!r} and this GPU resolved {expected!r}. "
            "Refusing to change the saved quantization."
        )
