"""Sequence-length recommendation from measured VRAM, without loading the model."""

from __future__ import annotations

from pathlib import Path

from bistuncoder.training.benchmark import load_benchmark_settings, recommend_sequence_length
from bistuncoder.utils.hardware import find_project_root

ROOT = find_project_root(Path(__file__).resolve())
MODEL_ID = "Qwen/Qwen2.5-Coder-7B-Instruct"
HEADROOM = 512 * 1024**2
TOTAL = 8 * 1024**3


def _result(seq_length: int, status: str, peak_reserved: int | None) -> dict:
    return {
        "seq_length": seq_length,
        "status": status,
        "peak_reserved_bytes": peak_reserved,
        "optimizer_step_completed": False,
    }


def test_candidates_are_the_four_configured_lengths():
    settings = load_benchmark_settings(ROOT)
    assert settings["candidates"] == [512, 1024, 2048, 4096]
    assert settings["batch_size"] == 1
    assert settings["headroom_mib"] == 512
    assert settings["never_switch_model_automatically"] is True


def test_recommendation_keeps_the_longest_length_with_headroom():
    results = [
        _result(512, "ok", TOTAL - 2 * HEADROOM),
        _result(1024, "ok", TOTAL - HEADROOM),
        _result(2048, "oom", TOTAL),
        _result(4096, "oom", None),
    ]
    report = recommend_sequence_length(
        results,
        total_vram_bytes=TOTAL,
        headroom_bytes=HEADROOM,
        model_id=MODEL_ID,
        configured_max_seq_length=1024,
    )
    assert report["recommended_seq_length"] == 1024
    assert report["model_id"] == MODEL_ID
    assert report["model_changed"] is False
    assert report["training_yaml_changed"] is False
    assert report["config_matches_recommendation"] is True


def test_tight_fit_is_not_recommended():
    results = [
        _result(512, "ok", TOTAL - 2 * HEADROOM),
        _result(1024, "ok", TOTAL - (HEADROOM // 2)),
    ]
    report = recommend_sequence_length(
        results,
        total_vram_bytes=TOTAL,
        headroom_bytes=HEADROOM,
        model_id=MODEL_ID,
        configured_max_seq_length=1024,
    )
    assert report["recommended_seq_length"] == 512
    assert report["longest_finished_seq_length"] == 1024
    assert report["config_matches_recommendation"] is False
    assert report["model_changed"] is False


def test_oom_is_never_the_recommendation():
    results = [
        _result(512, "oom", None),
        _result(1024, "oom", None),
        _result(2048, "error", None),
        _result(4096, "oom", None),
    ]
    report = recommend_sequence_length(
        results,
        total_vram_bytes=TOTAL,
        headroom_bytes=HEADROOM,
        model_id=MODEL_ID,
        configured_max_seq_length=1024,
    )
    assert report["recommended_seq_length"] is None
    assert report["model_id"] == MODEL_ID
    assert report["model_changed"] is False
