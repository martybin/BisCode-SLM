"""Export checks that do not dequantize the 7B checkpoint."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from bistuncoder.export.exporter import (
    ExportError,
    assert_merge_fits,
    export_adapter,
    gguf_tensor_name,
    is_quant_sidecar,
    module_name_from_lora_key,
)
from bistuncoder.utils.hardware import find_project_root

ROOT = find_project_root(Path(__file__).resolve())


def test_quant_sidecars_are_not_exported_as_model_weights():
    assert is_quant_sidecar("model.layers.0.mlp.down_proj.weight.absmax")
    assert is_quant_sidecar("model.layers.0.mlp.down_proj.weight.quant_map")
    assert is_quant_sidecar("model.layers.0.mlp.down_proj.weight.nested_absmax")
    assert is_quant_sidecar("model.layers.0.mlp.down_proj.weight.quant_state.bitsandbytes__nf4")
    assert not is_quant_sidecar("model.layers.0.mlp.down_proj.weight")
    assert not is_quant_sidecar("model.embed_tokens.weight")


def test_qwen_weight_names_map_to_gguf_names():
    assert gguf_tensor_name("model.layers.0.self_attn.q_proj.weight", 28) == "blk.0.attn_q.weight"
    assert gguf_tensor_name("lm_head.weight", 28) == "output.weight"
    assert gguf_tensor_name("model.embed_tokens.weight", 28) == "token_embd.weight"


def test_lora_tensor_names_map_onto_base_modules():
    key = "base_model.model.model.layers.0.mlp.down_proj.lora_A.weight"
    assert module_name_from_lora_key(key) == "model.layers.0.mlp.down_proj"


def test_merge_is_refused_when_disk_or_memory_is_short():
    with pytest.raises(ExportError, match="not changed"):
        assert_merge_fits(
            estimated_bytes=15_000_000_000,
            ram_available=30_000_000_000,
            disk_free=2_000_000_000,
            vram_free=8_000_000_000,
        )
    with pytest.raises(ExportError, match="not changed"):
        assert_merge_fits(
            estimated_bytes=1000,
            ram_available=1000,
            disk_free=50_000_000_000,
            vram_free=8_000_000_000,
        )
    assert_merge_fits(
        estimated_bytes=1000,
        ram_available=8 * 1024**3,
        disk_free=50 * 1024**3,
        vram_free=2 * 1024**3,
    )


def test_adapter_export_copies_the_safetensors_bytes(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(
        "bistuncoder.export.exporter._snapshot_path",
        lambda root: root / "models" / "qwen-coder-7b",
    )
    adapter = tmp_path / "adapters" / "demo"
    adapter.mkdir(parents=True)
    payload = b"safetensors-placeholder"
    (adapter / "adapter_model.safetensors").write_bytes(payload)
    (adapter / "adapter_config.json").write_text(
        json.dumps({"peft_type": "LORA", "r": 16, "lora_alpha": 32}),
        encoding="utf-8",
    )
    (adapter / "training_meta.json").write_text(
        json.dumps({"model_id": "Qwen/Qwen2.5-Coder-7B-Instruct"}),
        encoding="utf-8",
    )
    snapshot = tmp_path / "models" / "qwen-coder-7b"
    snapshot.mkdir(parents=True)
    (snapshot / "model.safetensors").write_bytes(b"base")
    report = export_adapter(tmp_path, "adapters/demo")
    exported = Path(report["output_dir"]) / "adapter_model.safetensors"
    assert exported.read_bytes() == payload
    assert report["sha256"]
    assert report["base_model_id"] == "Qwen/Qwen2.5-Coder-7B-Instruct"
    assert report["base_weights_unchanged"] is True
    assert (snapshot / "model.safetensors").read_bytes() == b"base"


def test_cli_refuses_a_missing_adapter_before_writing(capsys):
    from bistuncoder.cli import main

    code = main(["export", "--format", "adapter", "--adapter", "adapters/missing"])
    captured = capsys.readouterr()
    assert code == 1
    assert "No adapter directory" in captured.err
    assert captured.out == ""
