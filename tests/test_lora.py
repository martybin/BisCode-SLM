"""LoRA targets, frozen base weights, and trainable adapter weights."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from torch import nn

from bistuncoder.models.lora import (
    LoraSetupError,
    attach_lora,
    extra_fp32_cast_bytes,
    lora_profile,
    missing_target_modules,
)
from bistuncoder.utils.hardware import find_project_root

ROOT = find_project_root(Path(__file__).resolve())


class TinyBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = nn.Linear(8, 8)
        self.v_proj = nn.Linear(8, 8)
        self.down_proj = nn.Linear(8, 8)

    def forward(self, hidden):
        return self.down_proj(self.v_proj(self.q_proj(hidden)))


def _profile(**overrides):
    profile = {
        "name": "unit",
        "rank": 4,
        "alpha": 8,
        "dropout": 0.0,
        "bias": "none",
        "target_modules": ["q_proj", "v_proj"],
        "prepare_for_kbit_training": False,
    }
    profile.update(overrides)
    return profile


def test_default_and_attention_profiles_match_the_config():
    default = lora_profile(ROOT, "default")
    attention = lora_profile(ROOT, "attention_only")
    assert default["rank"] == 16
    assert default["alpha"] == 32
    assert default["dropout"] == 0.0
    assert default["bias"] == "none"
    assert default["target_modules"] == [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ]
    assert attention["target_modules"] == ["q_proj", "k_proj", "v_proj", "o_proj"]
    assert "gate_proj" not in attention["target_modules"]
    assert attention["rank"] == 8


def test_missing_target_is_rejected_before_any_adapter_is_created():
    model = TinyBlock()
    missing = missing_target_modules(model, ["q_proj", "not_a_proj"])
    assert missing == ["not_a_proj"]
    with pytest.raises(LoraSetupError, match="not_a_proj"):
        attach_lora(model, _profile(target_modules=["q_proj", "not_a_proj"]))
    assert not hasattr(model, "peft_config")


def test_lora_is_trainable_and_the_base_stays_frozen():
    model = attach_lora(TinyBlock(), _profile())
    report = model._bistuncoder_lora_report
    assert report["trainable_parameters"] > 0
    assert report["trainable_base_parameters"] == 0
    assert report["frozen_lora_parameters"] == 0
    assert report["frozen_pretrained"] is True
    assert report["quantized_lora_parameters"] == []
    for name, parameter in model.named_parameters():
        if "lora_" in name:
            assert parameter.requires_grad
            assert parameter.dtype.is_floating_point
        else:
            assert not parameter.requires_grad


def test_adapters_are_not_applied_twice():
    model = attach_lora(TinyBlock(), _profile())
    with pytest.raises(LoraSetupError, match="second time"):
        attach_lora(model, _profile())


def test_fp32_cast_estimate_includes_half_precision_weights():
    layer = nn.Linear(4, 4)
    layer.weight.data = layer.weight.data.to(torch.bfloat16)
    layer.bias.data = layer.bias.data.to(torch.bfloat16)
    assert extra_fp32_cast_bytes(layer) == (16 + 4) * 2


def test_unknown_profile_is_rejected():
    with pytest.raises(LoraSetupError, match="Unknown LoRA profile"):
        lora_profile(ROOT, "giant")
