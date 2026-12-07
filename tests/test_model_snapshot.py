"""The local 4-bit snapshot is described without loading weights onto the GPU."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from bistuncoder.cli import main
from bistuncoder.models.loader import ensure_snapshot
from bistuncoder.utils.hardware import find_project_root

ROOT = find_project_root(Path(__file__).resolve())
SNAPSHOT = ROOT / "models" / "qwen-coder-7b"


@pytest.mark.skipif(
    not (SNAPSHOT / "model.safetensors").is_file(),
    reason="local 4-bit snapshot is not in this workspace",
)
def test_local_snapshot_matches_the_configured_7b_checkpoint(monkeypatch):
    def fail_download(*args, **kwargs):
        raise AssertionError(f"snapshot_download was called: {args} {kwargs}")

    monkeypatch.setattr("huggingface_hub.snapshot_download", fail_download)
    info = ensure_snapshot(ROOT, download=True)
    assert info.model_id == "Qwen/Qwen2.5-Coder-7B-Instruct"
    assert info.architecture == "Qwen2ForCausalLM"
    assert info.model_type == "qwen2"
    assert info.quant_type == "nf4"
    assert info.double_quant is True
    assert info.compute_dtype == "bfloat16"
    assert info.chat_template is True
    assert info.tensor_count > 100
    assert info.weight_bytes > 1_000_000_000
    assert info.revision == "4858886f896bd05db823557fc5cbc4ac28342af7"
    assert info.already_present is True


@pytest.mark.skipif(
    not (SNAPSHOT / "model.safetensors").is_file(),
    reason="local 4-bit snapshot is not in this workspace",
)
def test_model_download_command_does_not_fetch(monkeypatch, capsys):
    def fail_download(*args, **kwargs):
        raise AssertionError("snapshot_download was called")

    monkeypatch.setattr("huggingface_hub.snapshot_download", fail_download)
    code = main(["model", "download", "--json"])
    captured = capsys.readouterr()
    assert code == 0
    payload = json.loads(captured.out)
    assert payload["model_id"] == "Qwen/Qwen2.5-Coder-7B-Instruct"
    assert payload["already_present"] is True
    assert captured.err == ""
