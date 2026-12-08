"""Chat template, context trimming, and adapter checks. The 7B model is not loaded."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from transformers import AutoTokenizer

from bistuncoder.inference.chat import (
    ChatError,
    assert_adapter_matches,
    build_generation_kwargs,
    eos_token_ids,
    fit_messages,
    load_inference_settings,
    prompt_length,
    render_prompt,
)
from bistuncoder.utils.hardware import find_project_root

ROOT = find_project_root(Path(__file__).resolve())
TOKENIZER = ROOT / "models" / "qwen-coder-7b"


class _Tokenizer:
    chat_template = None
    eos_token_id = 151645
    pad_token_id = 151665

    def apply_chat_template(self, *args, **kwargs):
        raise AssertionError("a template was invented")


class _Model:
    class config:
        eos_token_id = 151645
        max_position_embeddings = 32768


def test_inference_settings_match_the_local_config():
    settings = load_inference_settings(ROOT)
    assert settings["system_prompt"] == "You are BistunCoder, an expert coding assistant."
    assert settings["max_new_tokens"] == 512
    assert settings["temperature"] == 0.2
    assert settings["top_p"] == 0.95
    assert settings["top_k"] == 50
    assert settings["repetition_penalty"] == 1.05


def test_temperature_zero_is_greedy_and_a_positive_temperature_samples():
    greedy = build_generation_kwargs(
        {
            "max_new_tokens": 16,
            "temperature": 0,
            "top_p": 0.95,
            "top_k": 50,
            "repetition_penalty": 1.05,
        },
        [151645],
        151665,
    )
    assert greedy["do_sample"] is False
    assert "temperature" not in greedy
    assert "top_p" not in greedy
    sampled = build_generation_kwargs(
        {
            "max_new_tokens": 16,
            "temperature": 0.2,
            "top_p": 0.95,
            "top_k": 50,
            "repetition_penalty": 1.05,
        },
        [151645],
        151665,
    )
    assert sampled["do_sample"] is True
    assert sampled["temperature"] == 0.2
    assert sampled["top_k"] == 50
    assert sampled["eos_token_id"] == [151645]


def test_eos_ids_come_from_the_tokenizer():
    assert eos_token_ids(_Tokenizer(), _Model()) == [151645]


def test_missing_chat_template_is_refused():
    with pytest.raises(ChatError, match="Refusing to invent one"):
        render_prompt(_Tokenizer(), [{"role": "user", "content": "hi"}])


def test_adapter_must_be_safetensors_for_this_model(tmp_path: Path):
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text(
        json.dumps({"peft_type": "LORA", "base_model_name_or_path": str(tmp_path / "base")}),
        encoding="utf-8",
    )
    with pytest.raises(ChatError, match="adapter_model.safetensors"):
        assert_adapter_matches(
            adapter,
            model_id="Qwen/Qwen2.5-Coder-7B-Instruct",
            snapshot_path=tmp_path / "base",
        )


def test_adapter_trained_on_another_model_is_refused(tmp_path: Path):
    adapter = tmp_path / "adapter"
    base = tmp_path / "base"
    adapter.mkdir()
    base.mkdir()
    (adapter / "adapter_config.json").write_text(
        json.dumps({"peft_type": "LORA", "base_model_name_or_path": str(base)}),
        encoding="utf-8",
    )
    (adapter / "adapter_model.safetensors").write_bytes(b"not-a-real-header")
    (adapter / "training_meta.json").write_text(
        json.dumps({"model_id": "Qwen/Qwen2.5-Coder-1.5B-Instruct"}),
        encoding="utf-8",
    )
    with pytest.raises(ChatError, match="was not changed"):
        assert_adapter_matches(
            adapter,
            model_id="Qwen/Qwen2.5-Coder-7B-Instruct",
            snapshot_path=base,
        )


@pytest.mark.skipif(not (TOKENIZER / "tokenizer_config.json").is_file(), reason="tokenizer is not local")
def test_official_template_keeps_persian_text_and_the_configured_system_prompt():
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER, trust_remote_code=False, local_files_only=True)
    rendered = render_prompt(
        tokenizer,
        [
            {"role": "system", "content": "You are BistunCoder, an expert coding assistant."},
            {"role": "user", "content": "یه API ساده با FastAPI برام بنویس."},
        ],
    )
    assert "یه API ساده با FastAPI برام بنویس." in rendered
    assert "<|im_start|>assistant\n" in rendered
    assert "You are BistunCoder" in rendered
    assert "You are Qwen, created by Alibaba Cloud" not in rendered


@pytest.mark.skipif(not (TOKENIZER / "tokenizer_config.json").is_file(), reason="tokenizer is not local")
def test_old_turns_are_dropped_when_the_context_window_is_too_small():
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER, trust_remote_code=False, local_files_only=True)
    messages = [
        {"role": "system", "content": "You are BistunCoder, an expert coding assistant."},
        {"role": "user", "content": "old question " * 40},
        {"role": "assistant", "content": "old answer " * 40},
        {"role": "user", "content": "Write add."},
    ]
    full_length = prompt_length(tokenizer, messages)
    latest = [messages[0], messages[-1]]
    latest_length = prompt_length(tokenizer, latest)
    assert latest_length < full_length
    fitted, dropped = fit_messages(tokenizer, messages, max_input_tokens=full_length - 1)
    assert dropped == 2
    assert fitted == latest
    kept, kept_dropped = fit_messages(tokenizer, messages, max_input_tokens=latest_length)
    assert kept_dropped == 2
    assert kept == latest
    with pytest.raises(ChatError, match="context window"):
        fit_messages(tokenizer, messages, max_input_tokens=latest_length - 1)


@pytest.mark.skipif(
    not (ROOT / "adapters" / "smoke" / "adapter_model.safetensors").is_file(),
    reason="smoke adapter is not present",
)
def test_smoke_adapter_matches_the_configured_model_and_stores_lora_weights():
    from safetensors import safe_open

    report = assert_adapter_matches(
        ROOT / "adapters" / "smoke",
        model_id="Qwen/Qwen2.5-Coder-7B-Instruct",
        snapshot_path=ROOT / "models" / "qwen-coder-7b",
    )
    assert report["config"]["r"] == 16
    assert report["meta"]["model_id"] == "Qwen/Qwen2.5-Coder-7B-Instruct"
    with safe_open(ROOT / "adapters" / "smoke" / "adapter_model.safetensors", framework="numpy") as handle:
        keys = list(handle.keys())
    assert keys
    assert all("lora_" in key for key in keys)
