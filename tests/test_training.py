"""Assistant masks, profile resolution, and the measured out-of-memory guard."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from transformers import AutoTokenizer

from bistuncoder.training.checkpoint import (
    checkpoint_global_step,
    latest_checkpoint,
    profile_for_resume,
    write_run_metadata,
)
from bistuncoder.training.collator import assistant_labels
from bistuncoder.training.trainer import (
    TrainingRefused,
    refuse_measured_oom,
    resolve_profile,
    train,
    training_schedule,
)
from bistuncoder.utils.hardware import find_project_root

ROOT = find_project_root(Path(__file__).resolve())
TOKENIZER = ROOT / "models" / "qwen-coder-7b"


def test_smoke_profile_is_one_epoch_at_512_and_bf16_only():
    settings = resolve_profile(ROOT, "smoke")
    assert settings["max_seq_length"] == 512
    assert settings["max_steps"] == 20
    assert settings["num_train_epochs"] == 1
    assert settings["gradient_accumulation_steps"] == 16
    assert settings["bf16"] is True
    assert settings["fp16"] is False
    assert settings["packing"] is False


def test_gradient_accumulation_sets_the_optimizer_update_count():
    smoke = resolve_profile(ROOT, "smoke")
    schedule = training_schedule(smoke, 100)
    assert schedule["gradient_accumulation_steps"] == 16
    assert schedule["updates_per_epoch"] == 7
    assert schedule["planned_updates"] == 20
    assert schedule["warmup_steps"] == 0
    assert schedule["eval_steps"] == 20
    assert schedule["save_steps"] == 20

    one_epoch = dict(smoke)
    one_epoch["max_steps"] = None
    without_cap = training_schedule(one_epoch, 100)
    assert without_cap["planned_updates"] == 7
    assert without_cap["updates_per_epoch"] == 7

    no_accumulation = dict(smoke)
    no_accumulation["max_steps"] = None
    no_accumulation["gradient_accumulation_steps"] = 1
    assert training_schedule(no_accumulation, 10)["planned_updates"] == 10


def test_checkpoint_step_and_metadata_round_trip(tmp_path: Path):
    first = tmp_path / "checkpoint-20"
    second = tmp_path / "checkpoint-22"
    first.mkdir()
    second.mkdir()
    (second / "trainer_state.json").write_text(json.dumps({"global_step": 22}), encoding="utf-8")
    assert latest_checkpoint(tmp_path) == second
    assert checkpoint_global_step(second) == 22
    meta = tmp_path / "training_meta.json"
    write_run_metadata(meta, {"dataset_fingerprint": "abc", "profile": "smoke"})
    assert json.loads(meta.read_text(encoding="utf-8"))["dataset_fingerprint"] == "abc"


def test_starter_profile_stays_at_its_configured_length():
    settings = resolve_profile(ROOT, "starter")
    assert settings["max_seq_length"] == 1024
    assert settings["num_train_epochs"] == 1


def test_measured_oom_refuses_to_start(tmp_path: Path):
    benchmark = tmp_path / "outputs" / "benchmarks"
    benchmark.mkdir(parents=True)
    (benchmark / "memory-default.json").write_text(
        json.dumps(
            {
                "model_id": "Qwen/Qwen2.5-Coder-7B-Instruct",
                "candidates": [{"seq_length": 1024, "status": "oom"}],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(TrainingRefused, match="not changed"):
        refuse_measured_oom(tmp_path, 1024)
    refuse_measured_oom(tmp_path, 512)


@pytest.mark.skipif(
    not (ROOT / "checkpoints" / "smoke" / "checkpoint-20" / "trainer_state.json").is_file(),
    reason="smoke checkpoint is not present",
)
def test_finished_smoke_checkpoint_does_not_resume_without_more_steps():
    import torch

    if not torch.cuda.is_available():
        pytest.skip("CUDA is required to reach the resume check")
    with pytest.raises(TrainingRefused, match="No further optimizer update was made"):
        train(ROOT, "smoke", resume="latest")


def test_resume_uses_the_only_profile_with_a_checkpoint(tmp_path: Path):
    smoke = tmp_path / "checkpoints" / "smoke" / "checkpoint-20"
    smoke.mkdir(parents=True)
    assert profile_for_resume(tmp_path) == "smoke"
    other = tmp_path / "checkpoints" / "starter" / "checkpoint-1"
    other.mkdir(parents=True)
    with pytest.raises(FileNotFoundError, match="Pass --profile"):
        profile_for_resume(tmp_path)


def test_latest_checkpoint_picks_the_highest_step(tmp_path: Path):
    (tmp_path / "checkpoint-2").mkdir()
    (tmp_path / "checkpoint-20").mkdir()
    (tmp_path / "checkpoint-9").mkdir()
    assert latest_checkpoint(tmp_path).name == "checkpoint-20"
    assert latest_checkpoint(tmp_path / "missing") is None


@pytest.mark.skipif(not (TOKENIZER / "tokenizer_config.json").is_file(), reason="tokenizer is not local")
def test_assistant_tokens_are_trained_and_the_prompt_is_masked():
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER, trust_remote_code=False, local_files_only=True)
    messages = [
        {"role": "system", "content": "You are BistunCoder, an expert coding assistant."},
        {"role": "user", "content": "Write a Python function that adds two integers."},
        {"role": "assistant", "content": "def add(a, b):\n    return a + b"},
    ]
    labeled = assistant_labels(tokenizer, messages)
    labels = labeled["labels"]
    ids = labeled["input_ids"]
    assert any(label == -100 for label in labels)
    assert any(label != -100 for label in labels)
    system_text = tokenizer.decode([token for token, label in zip(ids, labels, strict=True) if label == -100])
    assistant_text = tokenizer.decode([token for token, label in zip(ids, labels, strict=True) if label != -100])
    assert "BistunCoder" in system_text
    assert "adds two integers" in system_text
    assert "def add" in assistant_text
    assert "<|im_end|>" in assistant_text or tokenizer.eos_token in assistant_text or assistant_text.strip().endswith("b")
    assert "You are BistunCoder" not in assistant_text
