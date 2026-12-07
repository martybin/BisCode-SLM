"""Model selection stays explicit, including the Qwen3.5 architecture."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from bistuncoder.models.loader import choose_backend
from bistuncoder.models.registry import (
    ModelConfigError,
    assert_architecture,
    load_selection,
    project_selection,
)
from bistuncoder.utils.hardware import DEFAULT_MODEL_ID, find_project_root

ROOT = find_project_root(Path(__file__).resolve())


class _Config:
    def __init__(self, model_type: str, architectures: list[str]):
        self.model_type = model_type
        self.architectures = architectures


def test_project_selection_is_the_7b_instruct_model():
    selection = project_selection(ROOT)
    assert selection.model_id == DEFAULT_MODEL_ID
    assert selection.allow_silent_fallback is False
    assert selection.trust_remote_code is False
    assert selection.entry.architecture == "Qwen2ForCausalLM"
    assert selection.entry.model_type == "qwen2"
    assert selection.entry.loader == "qwen2"
    assert selection.download_repo == "unsloth/Qwen2.5-Coder-7B-Instruct-bnb-4bit"
    assert selection.checkpoint_revision == "4858886f896bd05db823557fc5cbc4ac28342af7"


def test_explicit_smaller_model_is_kept(tmp_path: Path):
    source = yaml.safe_load((ROOT / "configs" / "model.yaml").read_text(encoding="utf-8"))
    source["model"]["default_id"] = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
    source["model"]["local_path"] = None
    source["model"]["checkpoint_repo"] = None
    path = tmp_path / "model.yaml"
    path.write_text(yaml.safe_dump(source), encoding="utf-8")
    selection = load_selection(path)
    assert selection.model_id == "Qwen/Qwen2.5-Coder-1.5B-Instruct"
    assert selection.entry.parameters_b == 1.5


def test_unknown_model_is_not_substituted(tmp_path: Path):
    source = yaml.safe_load((ROOT / "configs" / "model.yaml").read_text(encoding="utf-8"))
    source["model"]["default_id"] = "Qwen/not-a-real-model"
    path = tmp_path / "model.yaml"
    path.write_text(yaml.safe_dump(source), encoding="utf-8")
    with pytest.raises(ModelConfigError, match="Refusing to substitute"):
        load_selection(path)


def test_qwen35_rejects_a_qwen2_checkpoint():
    selection = project_selection(ROOT)
    qwen35 = load_selection_with_id("Qwen/Qwen3.5-9B")
    assert_architecture(_Config("qwen2", ["Qwen2ForCausalLM"]), selection)
    with pytest.raises(ModelConfigError, match="Qwen3_5ForConditionalGeneration"):
        assert_architecture(_Config("qwen2", ["Qwen2ForCausalLM"]), qwen35)
    assert_architecture(
        _Config("qwen3_5", ["Qwen3_5ForConditionalGeneration"]),
        qwen35,
    )


def test_qwen2_entry_cannot_claim_the_qwen35_loader(tmp_path: Path):
    source = yaml.safe_load((ROOT / "configs" / "model.yaml").read_text(encoding="utf-8"))
    for item in source["registry"]:
        if item["id"] == DEFAULT_MODEL_ID:
            item["loader"] = "qwen3_5"
            item["model_type"] = "qwen3_5"
            item["architecture"] = "Qwen3_5ForConditionalGeneration"
    path = tmp_path / "model.yaml"
    path.write_text(yaml.safe_dump(source), encoding="utf-8")
    with pytest.raises(ModelConfigError, match="qwen2"):
        load_selection(path)


def test_backend_does_not_import_unsloth_for_the_default_model():
    selection = project_selection(ROOT)
    choice = choose_backend(selection)
    assert choice.name == "transformers"
    assert "torch<2.15.0" in choice.reason
    assert selection.model_id == DEFAULT_MODEL_ID


def test_qwen35_backend_stays_on_transformers():
    selection = load_selection_with_id("Qwen/Qwen3.5-9B")
    choice = choose_backend(selection)
    assert choice.name == "transformers"
    assert "AutoProcessor" in choice.reason


def load_selection_with_id(model_id: str):
    source = yaml.safe_load((ROOT / "configs" / "model.yaml").read_text(encoding="utf-8"))
    source["model"]["default_id"] = model_id
    from bistuncoder.models.registry import selection_from_mapping

    return selection_from_mapping(source)
