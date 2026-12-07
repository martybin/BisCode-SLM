"""The shipped YAML is the contract for later phases."""

from __future__ import annotations

from pathlib import Path

import yaml

from bistuncoder.utils.hardware import DEFAULT_MODEL_ID, find_project_root

ROOT = find_project_root(Path(__file__).resolve())


def _load(name: str) -> dict:
    return yaml.safe_load((ROOT / "configs" / name).read_text(encoding="utf-8"))


def test_model_config_pins_the_7b_instruct_model():
    data = _load("model.yaml")
    model = data["model"]
    assert model["default_id"] == DEFAULT_MODEL_ID
    assert model["allow_silent_fallback"] is False
    assert model["trust_remote_code"] is False
    assert model["use_safetensors"] is True
    ids = [item["id"] for item in data["registry"]]
    assert ids == [
        "Qwen/Qwen2.5-Coder-1.5B-Instruct",
        "Qwen/Qwen2.5-Coder-3B-Instruct",
        "Qwen/Qwen2.5-Coder-7B-Instruct",
        "Qwen/Qwen3.5-9B",
    ]
    assert model["local_path"] == "models/qwen-coder-7b"
    assert model["checkpoint_repo"] == "unsloth/Qwen2.5-Coder-7B-Instruct-bnb-4bit"
    assert model["checkpoint_revision"] == "4858886f896bd05db823557fc5cbc4ac28342af7"
    qwen35 = next(item for item in data["registry"] if item["family"] == "qwen3.5")
    assert qwen35["loader"] == "qwen3_5"
    assert qwen35["architecture"] == "Qwen3_5ForConditionalGeneration"
    assert qwen35["model_type"] == "qwen3_5"
    qwen2 = next(item for item in data["registry"] if item["id"] == DEFAULT_MODEL_ID)
    assert qwen2["architecture"] == "Qwen2ForCausalLM"
    assert qwen2["model_type"] == "qwen2"
    assert qwen2["unsloth_verified"] is True
    unverified = [item["id"] for item in data["registry"] if item["unsloth_verified"] is not True]
    assert unverified == [
        "Qwen/Qwen2.5-Coder-1.5B-Instruct",
        "Qwen/Qwen2.5-Coder-3B-Instruct",
        "Qwen/Qwen3.5-9B",
    ]


def test_qlora_defaults_match_the_12gb_profile():
    qlora = _load("qlora.yaml")["qlora"]
    assert qlora["load_in_4bit"] is True
    assert qlora["quant_type"] == "nf4"
    assert qlora["use_double_quant"] is True
    assert qlora["rank"] == 16
    assert qlora["alpha"] == 32
    assert qlora["dropout"] == 0.0
    assert qlora["bias"] == "none"
    assert qlora["target_modules"] == [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ]
    attention = _load("qlora.yaml")["profiles"]["attention_only"]["target_modules"]
    assert "gate_proj" not in attention
    assert "q_proj" in attention


def test_training_defaults_and_oom_policy():
    data = _load("training.yaml")
    training = data["training"]
    assert training["max_seq_length"] == 1024
    assert training["per_device_train_batch_size"] == 1
    assert training["gradient_accumulation_steps"] == 16
    assert training["learning_rate"] == 0.0001
    assert training["optim"] == "paged_adamw_8bit"
    assert training["bf16"] == "auto"
    assert training["fp16"] == "auto"
    assert training["packing"] is False
    assert data["profiles"]["smoke"]["max_steps"] == 20
    assert data["profiles"]["smoke"]["max_seq_length"] == 512
    assert data["sequence_length_candidates"] == [512, 1024, 2048, 4096]
    policy = data["oom_policy"]
    assert policy["never_switch_model_automatically"] is True
    assert policy["never_continue_after_incomplete_optimizer_step"] is True


def test_stack_smol_is_disabled_and_remote_code_is_off():
    data = _load("datasets.yaml")
    assert data["defaults"]["allow_remote_code"] is False
    assert data["datasets"]["stack_smol"]["enabled"] is False
    assert data["datasets"]["stack_smol"]["objective"] == "continued_pretraining"
    assert data["datasets"]["commitpackft"]["classify_all_as_bugfix"] is False
    assert data["datasets"]["magicoder"]["max_samples"] == 5000
    assert data["datasets"]["opencoder"]["max_samples"] == 3000
    assert data["datasets"]["commitpackft"]["max_samples"] == 2000
    assert data["datasets"]["company_coding"]["local_only"] is True


def test_inference_binds_locally():
    inference = _load("inference.yaml")["inference"]
    assert inference["host"] == "127.0.0.1"
    assert inference["port"] == 8000
    assert inference["allow_public_bind"] is False


def test_persian_starter_example_preserves_unicode_and_indentation():
    path = ROOT / "datasets" / "custom" / "persian_coding.jsonl"
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 1
    import json

    record = json.loads(lines[0])
    user = record["messages"][0]["content"]
    assistant = record["messages"][1]["content"]
    assert "تشخیص عدد اول" in user
    assert "def is_prime(n):" in assistant
    assert "\n    if n < 2:" in assistant
