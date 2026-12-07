"""NF4 settings resolve to one compute dtype."""

from __future__ import annotations

from pathlib import Path

import torch

from bistuncoder.models.quantization import (
    build_bitsandbytes_config,
    dtype_name,
    load_qlora_config,
    resolve_compute_dtype,
)
from bistuncoder.utils.hardware import find_project_root

ROOT = find_project_root(Path(__file__).resolve())


def test_auto_compute_dtype_is_bf16_when_the_gpu_supports_it():
    dtype = resolve_compute_dtype("auto", bf16_supported=True, fp16_supported=True)
    assert dtype is torch.bfloat16
    config = build_bitsandbytes_config(dtype)
    assert config.load_in_4bit is True
    assert config.bnb_4bit_quant_type == "nf4"
    assert config.bnb_4bit_use_double_quant is True
    assert config.bnb_4bit_compute_dtype is torch.bfloat16
    assert dtype_name(dtype) == "bfloat16"


def test_auto_compute_dtype_is_fp16_without_bf16():
    dtype = resolve_compute_dtype("auto", bf16_supported=False, fp16_supported=True)
    assert dtype is torch.float16
    assert build_bitsandbytes_config(dtype).bnb_4bit_compute_dtype is torch.float16


def test_shipped_qlora_config_is_nf4():
    qlora = load_qlora_config(ROOT / "configs" / "qlora.yaml")
    assert qlora["quant_type"] == "nf4"
    assert qlora["use_double_quant"] is True
    assert qlora["compute_dtype"] == "auto"
