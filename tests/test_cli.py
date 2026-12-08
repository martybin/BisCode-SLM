"""CLI behavior that must hold before any training code exists."""

from __future__ import annotations

import json
from pathlib import Path

from bistuncoder.cli import main, render_report
from bistuncoder.utils.hardware import collect_hardware_report, find_project_root

ROOT = find_project_root(Path(__file__).resolve())


def test_doctor_json_exits_zero_and_prints_live_report(capsys):
    code = main(["doctor", "--json"])
    captured = capsys.readouterr()
    assert code == 0
    payload = json.loads(captured.out)
    assert payload["model"]["configured_id"] == "Qwen/Qwen2.5-Coder-7B-Instruct"
    assert payload["model"]["allow_silent_fallback"] is False
    assert payload["precision"]["bf16"] is True
    assert payload["precision"]["fp16"] is False
    assert payload["gpu"]["available"] is True
    assert payload["strict_failures"] == []
    assert captured.err == ""


def test_doctor_strict_passes_on_this_machine():
    assert main(["doctor", "--json", "--strict"]) == 0


def test_train_without_a_profile_does_not_launch(capsys):
    code = main(["train"])
    captured = capsys.readouterr()
    assert code == 2
    assert "Nothing was launched." in captured.err
    assert captured.out == ""


def test_evaluate_without_a_choice_does_not_launch(capsys):
    code = main(["evaluate"])
    captured = capsys.readouterr()
    assert code == 2
    assert "Nothing was launched." in captured.err


def test_evaluate_refuses_a_missing_adapter_before_loading(monkeypatch, capsys):
    def fail(*args, **kwargs):
        raise AssertionError("model was loaded")

    monkeypatch.setattr("bistuncoder.models.loader.load_pretrained_model", fail)
    code = main(["evaluate", "--adapter", "adapters/missing", "--limit", "1"])
    captured = capsys.readouterr()
    assert code == 1
    assert "No adapter directory" in captured.err
    assert captured.out == ""


def test_compare_without_a_saved_adapter_report_does_not_evaluate(capsys):
    code = main(["compare", "--adapter", "adapters/missing"])
    captured = capsys.readouterr()
    assert code == 1
    assert "Nothing was compared." in captured.err
    assert captured.out == ""


def test_serve_without_a_choice_does_not_launch(monkeypatch, capsys):
    def fail(*args, **kwargs):
        raise AssertionError("model was loaded")

    monkeypatch.setattr("bistuncoder.models.loader.load_pretrained_model", fail)
    code = main(["serve"])
    captured = capsys.readouterr()
    assert code == 2
    assert "Nothing was launched." in captured.err


def test_serve_refuses_a_public_bind_before_loading(monkeypatch, capsys):
    def fail(*args, **kwargs):
        raise AssertionError("model was loaded")

    monkeypatch.setattr("bistuncoder.models.loader.load_pretrained_model", fail)
    code = main(["serve", "--base", "--host", "0.0.0.0"])
    captured = capsys.readouterr()
    assert code == 1
    assert "no authentication" in captured.err


def test_serve_refuses_a_missing_adapter_before_loading(monkeypatch, capsys):
    def fail(*args, **kwargs):
        raise AssertionError("model was loaded")

    monkeypatch.setattr("bistuncoder.models.loader.load_pretrained_model", fail)
    code = main(["serve", "--adapter", "adapters/missing"])
    captured = capsys.readouterr()
    assert code == 1
    assert "No adapter directory" in captured.err


def test_chat_without_a_choice_does_not_launch(capsys):
    code = main(["chat", "--prompt", "hi"])
    captured = capsys.readouterr()
    assert code == 2
    assert "Nothing was launched." in captured.err
    assert captured.out == ""


def test_chat_without_a_prompt_or_terminal_does_not_load(monkeypatch, capsys):
    def fail(*args, **kwargs):
        raise AssertionError("model was loaded")

    monkeypatch.setattr("bistuncoder.models.loader.load_pretrained_model", fail)
    code = main(["chat", "--base"])
    captured = capsys.readouterr()
    assert code == 2
    assert "Nothing was launched." in captured.err


def test_chat_refuses_a_missing_adapter_before_loading(monkeypatch, capsys):
    def fail(*args, **kwargs):
        raise AssertionError("model was loaded")

    monkeypatch.setattr("bistuncoder.models.loader.load_pretrained_model", fail)
    code = main(["chat", "--adapter", "adapters/missing", "--prompt", "hi"])
    captured = capsys.readouterr()
    assert code == 1
    assert "No adapter directory" in captured.err
    assert captured.out == ""


def test_starter_training_is_refused_at_the_measured_oom_length(capsys):
    code = main(["train", "--profile", "starter"])
    captured = capsys.readouterr()
    assert code == 1
    assert "1024" in captured.err
    assert "not changed" in captured.err
    assert captured.out == ""


def test_data_download_does_not_fetch(monkeypatch, capsys):
    def fail_download(*args, **kwargs):
        raise AssertionError("snapshot_download was called")

    monkeypatch.setattr("huggingface_hub.snapshot_download", fail_download)
    code = main(["data", "download", "--profile", "starter", "--json"])
    captured = capsys.readouterr()
    assert code == 0
    payload = json.loads(captured.out)
    by_name = {item["name"]: item for item in payload["datasets"]}
    assert by_name["magicoder"]["status"] == "present"
    assert by_name["opencoder"]["status"] == "present"
    assert by_name["commitpackft"]["status"] == "present"
    assert by_name["stack_smol"]["status"] == "disabled"
    assert captured.err == ""


def test_render_report_includes_model_and_dtype():
    from io import StringIO

    report = collect_hardware_report(ROOT)
    buffer = StringIO()
    render_report(report, file=buffer)
    text = buffer.getvalue()
    assert "Qwen/Qwen2.5-Coder-7B-Instruct" in text
    assert "bfloat16" in text
    assert "peft" in text
