"""Hardware report and precision resolution. GPU tests are marked separately."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from bistuncoder.utils.hardware import (
    DEFAULT_MODEL_ID,
    GpuInfo,
    MemoryInfo,
    PackageSpec,
    PackageStatus,
    build_hardware_report,
    collect_hardware_report,
    find_project_root,
    package_status,
    parse_cuda_driver_version,
    parse_nvidia_smi_gpu_row,
    resolve_precision_flags,
)

ROOT = find_project_root(Path(__file__).resolve())


def _gpu(**overrides) -> GpuInfo:
    values = dict(
        available=True,
        count=1,
        name="NVIDIA GeForce RTX 5070 Laptop GPU",
        compute_capability=(12, 0),
        total_vram_bytes=8 * 1024**3,
        available_vram_bytes=7 * 1024**3,
        bf16_supported=True,
        fp16_supported=True,
        cuda_runtime_version="13.2",
        cuda_driver_version="13.2",
        driver_version="595.112.07",
        torch_version="2.15.0+cu132",
        source="torch",
    )
    values.update(overrides)
    return GpuInfo(**values)


def _memory(**overrides) -> MemoryInfo:
    values = dict(
        ram_total_bytes=30 * 1024**3,
        ram_available_bytes=16 * 1024**3,
        disk_path="/tmp/bistuncoder",
        disk_total_bytes=200 * 1024**3,
        disk_free_bytes=100 * 1024**3,
    )
    values.update(overrides)
    return MemoryInfo(**values)


def _packages() -> list[PackageStatus]:
    specs = [
        PackageSpec("torch", "2.15.0+cu132", "core"),
        PackageSpec("transformers", "5.22.2", "core"),
        PackageSpec("datasets", "5.2.0", "core"),
        PackageSpec("accelerate", "1.15.0", "core"),
        PackageSpec("safetensors", "0.8.0", "core"),
        PackageSpec("huggingface_hub", "2.4.0", "core"),
        PackageSpec("tokenizers", "0.23.3", "core"),
        PackageSpec("numpy", "2.5.4", "core"),
        PackageSpec("pydantic", "2.14.3", "core"),
        PackageSpec("PyYAML", "6.0.3", "core"),
        PackageSpec("rich", "15.0.0", "core"),
        PackageSpec("peft", None, "training"),
        PackageSpec("trl", None, "training"),
        PackageSpec("bitsandbytes", None, "training"),
        PackageSpec("unsloth", None, "training"),
    ]
    return [
        PackageStatus(
            name=spec.name,
            installed_version=spec.tested_version if spec.role == "core" else None,
            tested_version=spec.tested_version,
            role=spec.role,
            status="matches_tested" if spec.role == "core" else "missing",
        )
        for spec in specs
    ]


def _model(**overrides) -> dict:
    values = {
        "configured_id": DEFAULT_MODEL_ID,
        "allow_silent_fallback": False,
        "trust_remote_code": False,
        "error": None,
    }
    values.update(overrides)
    return values


def test_parse_nvidia_smi_row_and_cuda_header():
    row = parse_nvidia_smi_gpu_row(
        "NVIDIA GeForce RTX 5070 Laptop GPU, 12.0, 8151, 7665, 595.112.07"
    )
    assert row["name"] == "NVIDIA GeForce RTX 5070 Laptop GPU"
    assert row["compute_cap"] == "12.0"
    assert row["memory_total_mib"] == "8151"
    assert row["driver_version"] == "595.112.07"
    header = "CUDA Version: 13.2     |\n"
    assert parse_cuda_driver_version(header) == "13.2"


def test_parse_nvidia_smi_row_rejects_short_lines():
    with pytest.raises(ValueError):
        parse_nvidia_smi_gpu_row("only, two")


def test_auto_precision_prefers_bf16_and_never_enables_both():
    flags = resolve_precision_flags(
        "auto", "auto", bf16_supported=True, fp16_supported=True
    )
    assert flags == {"bf16": True, "fp16": False}


def test_auto_precision_uses_fp16_when_bf16_is_missing():
    flags = resolve_precision_flags(
        "auto", "auto", bf16_supported=False, fp16_supported=True
    )
    assert flags == {"bf16": False, "fp16": True}


def test_auto_precision_stays_fp32_without_half_support():
    flags = resolve_precision_flags(
        "auto", "auto", bf16_supported=False, fp16_supported=False
    )
    assert flags == {"bf16": False, "fp16": False}


def test_explicit_bf16_and_fp16_together_raise():
    with pytest.raises(ValueError, match="both"):
        resolve_precision_flags(True, True, bf16_supported=True, fp16_supported=True)


def test_explicit_bf16_on_unsupported_gpu_raises():
    with pytest.raises(ValueError, match="bf16"):
        resolve_precision_flags(True, False, bf16_supported=False, fp16_supported=True)


def test_explicit_fp16_wins_over_auto_bf16():
    flags = resolve_precision_flags(
        "auto", True, bf16_supported=True, fp16_supported=True
    )
    assert flags == {"bf16": False, "fp16": True}


def test_low_vram_warning_does_not_change_the_model():
    report = build_hardware_report(
        gpu=_gpu(total_vram_bytes=8 * 1024**3),
        memory=_memory(),
        packages=_packages(),
        model=_model(),
        training_precision={"bf16": "auto", "fp16": "auto"},
    )
    assert report.model["configured_id"] == DEFAULT_MODEL_ID
    assert report.model["allow_silent_fallback"] is False
    assert report.precision == {
        "bf16": True,
        "fp16": False,
        "dtype": "bfloat16",
        "source": "configs/training.yaml",
        "error": None,
    }
    text = " ".join(report.warnings).lower()
    assert "1.5b" not in text
    assert "3b" not in text
    assert "qwen3" not in text
    assert any("12 gib" in warning.lower() for warning in report.warnings)
    payload = json.loads(json.dumps(report.to_dict()))
    assert payload["gpu"]["compute_capability"] == "12.0"


def test_explicit_model_edit_is_kept():
    chosen = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
    report = build_hardware_report(
        gpu=_gpu(total_vram_bytes=16 * 1024**3, compute_capability=(8, 6)),
        memory=_memory(),
        packages=_packages(),
        model=_model(configured_id=chosen),
        training_precision={"bf16": "auto", "fp16": "auto"},
    )
    assert report.model["configured_id"] == chosen
    assert any(chosen in warning for warning in report.warnings)
    assert not any("missing model.default_id" in item for item in report.strict_failures)


def test_silent_fallback_and_remote_code_are_strict_failures():
    report = build_hardware_report(
        gpu=_gpu(total_vram_bytes=16 * 1024**3, compute_capability=(8, 6)),
        memory=_memory(),
        packages=_packages(),
        model=_model(allow_silent_fallback=True, trust_remote_code=True),
        training_precision={"bf16": "auto", "fp16": "auto"},
    )
    text = " ".join(report.strict_failures)
    assert "allow_silent_fallback" in text
    assert "trust_remote_code" in text


def test_missing_cuda_is_a_strict_failure():
    report = build_hardware_report(
        gpu=_gpu(available=False, source="none", bf16_supported=None, fp16_supported=None),
        memory=_memory(),
        packages=_packages(),
        model=_model(),
        training_precision={"bf16": "auto", "fp16": "auto"},
    )
    assert any("CUDA is not available" in item for item in report.strict_failures)


def test_package_status_labels():
    spec = PackageSpec("torch", "2.15.0+cu132", "core")
    assert package_status(spec, None) == "missing"
    assert package_status(spec, "2.15.0+cu132") == "matches_tested"
    assert package_status(spec, "2.4.0") == "differs_from_tested"
    assert package_status(PackageSpec("peft", None, "training"), None) == "missing"


def test_collect_live_report_matches_repository_config():
    report = collect_hardware_report(ROOT)
    assert report.model["configured_id"] == DEFAULT_MODEL_ID
    assert report.model["allow_silent_fallback"] is False
    assert report.model["trust_remote_code"] is False
    assert report.precision["bf16"] is True
    assert report.precision["fp16"] is False
    assert report.gpu["available"] is True
    assert report.gpu["name"]
    assert "NVIDIA" in report.gpu["name"]
    assert report.gpu["total_vram_bytes"] > 0
    assert report.gpu["cuda_runtime_version"]
    assert report.memory["ram_total_bytes"] > 0
    assert report.memory["disk_free_bytes"] > 0
    names = {item["name"]: item for item in report.dependencies}
    assert names["torch"]["status"] == "matches_tested"
    assert names["peft"]["status"] == "matches_tested"
    assert names["bitsandbytes"]["status"] == "matches_tested"
    assert names["unsloth"]["status"] == "missing"
    assert names["trl"]["status"] == "matches_tested"
    assert report.strict_failures == []
