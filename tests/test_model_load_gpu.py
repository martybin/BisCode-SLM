"""Optional CUDA load of the configured 4-bit checkpoint.

Run with BISTUNCODER_GPU_TESTS=1. The default suite skips this test.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch

from bistuncoder.models.loader import load_pretrained_model
from bistuncoder.utils.hardware import find_project_root

ROOT = find_project_root(Path(__file__).resolve())
SNAPSHOT = ROOT / "models" / "qwen-coder-7b"


@pytest.mark.skipif(
    os.environ.get("BISTUNCODER_GPU_TESTS") != "1",
    reason="set BISTUNCODER_GPU_TESTS=1 to load the 7B checkpoint",
)
@pytest.mark.skipif(
    not (SNAPSHOT / "model.safetensors").is_file(),
    reason="local 4-bit snapshot is not in this workspace",
)
def test_load_configured_model_in_4bit():
    loaded = load_pretrained_model(ROOT, generate_tokens=16)
    try:
        report = loaded["report"]
        assert report["model_id"] == "Qwen/Qwen2.5-Coder-7B-Instruct"
        assert report["architecture"] == "Qwen2ForCausalLM"
        assert report["backend"] == "transformers"
        assert report["quant_type"] == "nf4"
        assert report["double_quant"] is True
        assert report["compute_dtype"] == "bfloat16"
        assert report["trust_remote_code"] is False
        assert report["frozen_pretrained"] is True
        assert report["trainable_parameters"] == 0
        assert 7_000_000_000 < report["total_parameters"] < 8_500_000_000
        assert report["stored_elements"] < report["total_parameters"]
        assert report["forward_ok"] is True
        assert report["chat_template"] is True
        assert "1.5B" not in report["model_id"]
        assert "3B" not in report["model_id"]
    finally:
        del loaded
        torch.cuda.empty_cache()
