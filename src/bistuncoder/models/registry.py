"""Explicit pretrained-model selection.

The configured id is used as written. A missing id is an error. Nothing in
this module substitutes a smaller model.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

FAMILY_SPECS = {
    "qwen2.5": {
        "loader": "qwen2",
        "architecture": "Qwen2ForCausalLM",
        "model_type": "qwen2",
    },
    "qwen3.5": {
        "loader": "qwen3_5",
        "architecture": "Qwen3_5ForConditionalGeneration",
        "model_type": "qwen3_5",
    },
}


class ModelConfigError(ValueError):
    """The model config is missing or would change the selected model."""


@dataclass(frozen=True)
class RegistryEntry:
    model_id: str
    family: str
    parameters_b: float
    loader: str
    architecture: str
    model_type: str
    unsloth_4bit: str | None
    unsloth_verified: bool
    default: bool


@dataclass(frozen=True)
class ModelSelection:
    model_id: str
    entry: RegistryEntry
    trust_remote_code: bool
    use_safetensors: bool
    prefer_unsloth: bool
    allow_silent_fallback: bool
    revision: str | None
    local_path: str | None
    checkpoint_repo: str | None
    checkpoint_revision: str | None

    @property
    def download_repo(self) -> str:
        """Repo that stores the weights. The base model id stays model_id."""
        if self.prefer_unsloth and self.checkpoint_repo:
            return self.checkpoint_repo
        if self.prefer_unsloth and self.entry.unsloth_4bit:
            return self.entry.unsloth_4bit
        return self.model_id


def load_model_config(path: Path) -> dict:
    if not path.is_file():
        raise ModelConfigError(f"Missing model config: {path}")
    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict) or not isinstance(loaded.get("model"), dict):
        raise ModelConfigError(f"{path} must contain a 'model' mapping.")
    if not isinstance(loaded.get("registry"), list):
        raise ModelConfigError(f"{path} must contain a 'registry' list.")
    return loaded


def _entry_from_mapping(item: dict) -> RegistryEntry:
    family = str(item["family"])
    if family not in FAMILY_SPECS:
        raise ModelConfigError(
            f"Model {item.get('id')!r} has unsupported family {family!r}. "
            "Refusing to treat it as a Qwen2.5 model."
        )
    defaults = FAMILY_SPECS[family]
    loader = str(item.get("loader") or defaults["loader"])
    architecture = str(item.get("architecture") or defaults["architecture"])
    model_type = str(item.get("model_type") or defaults["model_type"])
    if loader != defaults["loader"] or model_type != defaults["model_type"]:
        raise ModelConfigError(
            f"Model {item.get('id')!r} family {family} must use loader "
            f"{defaults['loader']!r} and model_type {defaults['model_type']!r}. "
            f"Found loader {loader!r} and model_type {model_type!r}."
        )
    if architecture != defaults["architecture"]:
        raise ModelConfigError(
            f"Model {item.get('id')!r} must use architecture {defaults['architecture']}. "
            f"Found {architecture!r}."
        )
    return RegistryEntry(
        model_id=str(item["id"]),
        family=family,
        parameters_b=float(item["parameters_b"]),
        loader=loader,
        architecture=architecture,
        model_type=model_type,
        unsloth_4bit=item.get("unsloth_4bit"),
        unsloth_verified=bool(item.get("unsloth_verified", False)),
        default=bool(item.get("default", False)),
    )


def selection_from_mapping(loaded: dict) -> ModelSelection:
    model = loaded["model"]
    if model.get("allow_silent_fallback") is not False:
        raise ModelConfigError(
            "model.allow_silent_fallback must be false. "
            f"Found {model.get('allow_silent_fallback')!r}."
        )
    if model.get("trust_remote_code") is not False:
        raise ModelConfigError(
            "model.trust_remote_code must be false so remote model code is not executed. "
            f"Found {model.get('trust_remote_code')!r}."
        )
    if model.get("use_safetensors") is not True:
        raise ModelConfigError("model.use_safetensors must be true.")
    model_id = model.get("default_id")
    if not model_id:
        raise ModelConfigError("model.default_id is missing.")
    entries = [_entry_from_mapping(item) for item in loaded["registry"]]
    matches = [entry for entry in entries if entry.model_id == model_id]
    if len(matches) != 1:
        known = ", ".join(entry.model_id for entry in entries)
        raise ModelConfigError(
            f"model.default_id {model_id!r} is not in the registry ({known}). "
            "Refusing to substitute another model."
        )
    entry = matches[0]
    checkpoint_repo = model.get("checkpoint_repo") or (
        entry.unsloth_4bit if model.get("prefer_unsloth", True) else None
    )
    return ModelSelection(
        model_id=str(model_id),
        entry=entry,
        trust_remote_code=False,
        use_safetensors=True,
        prefer_unsloth=bool(model.get("prefer_unsloth", True)),
        allow_silent_fallback=False,
        revision=model.get("revision"),
        local_path=model.get("local_path"),
        checkpoint_repo=checkpoint_repo,
        checkpoint_revision=model.get("checkpoint_revision"),
    )


def load_selection(path: Path) -> ModelSelection:
    return selection_from_mapping(load_model_config(path))


def project_selection(project_root: Path) -> ModelSelection:
    return load_selection(project_root / "configs" / "model.yaml")


def assert_architecture(config, selection: ModelSelection) -> None:
    """Reject a checkpoint whose config does not match the selected family."""
    model_type = getattr(config, "model_type", None)
    architectures = list(getattr(config, "architectures", None) or [])
    expected_type = selection.entry.model_type
    expected_arch = selection.entry.architecture
    if model_type != expected_type or expected_arch not in architectures:
        raise ModelConfigError(
            f"Selected model {selection.model_id} requires model_type "
            f"{expected_type!r} and architecture {expected_arch!r}. "
            f"The checkpoint has model_type {model_type!r} and architectures {architectures}. "
            "Refusing to load it with a different architecture."
        )
