"""Attach LoRA to the configured 4-bit Qwen model.

Run with BISTUNCODER_GPU_TESTS=1. The default suite skips this test.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch

from bistuncoder.models.lora import prepare_lora
from bistuncoder.utils.hardware import find_project_root

ROOT = find_project_root(Path(__file__).resolve())
SNAPSHOT = ROOT / "models" / "qwen-coder-7b"


@pytest.mark.skipif(
    os.environ.get("BISTUNCODER_GPU_TESTS") != "1",
    reason="set BISTUNCODER_GPU_TESTS=1 to attach LoRA to the 7B model",
)
@pytest.mark.skipif(
    not (SNAPSHOT / "model.safetensors").is_file(),
    reason="local 4-bit snapshot is not in this workspace",
)
@pytest.mark.parametrize("profile_name", ["default", "attention_only"])
def test_lora_on_configured_model(profile_name: str):
    report = prepare_lora(ROOT, profile_name)
    try:
        assert report["model_id"] == "Qwen/Qwen2.5-Coder-7B-Instruct"
        assert report["architecture"] == "Qwen2ForCausalLM"
        assert report["frozen_pretrained"] is True
        assert report["trainable_base_parameters"] == 0
        assert report["frozen_lora_parameters"] == 0
        assert report["quantized_lora_parameters"] == []
        assert report["trainable_parameters"] > 0
        assert report["trainable_percent"] < 5
        assert report["matched_modules"] > 0
        assert report["use_cache"] is False
        if profile_name == "default":
            assert "gate_proj" in report["target_modules"]
            assert report["rank"] == 16
        else:
            assert "gate_proj" not in report["target_modules"]
            assert report["trainable_parameters"] < 20_000_000
    finally:
        torch.cuda.empty_cache()
