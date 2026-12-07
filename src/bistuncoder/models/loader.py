"""Load the configured pretrained model in 4-bit.

Unsloth is preferred only when it can be imported. The 2026.12.3 release
requires torch<2.15, so this environment uses Transformers and bitsandbytes.
The selected model id is never replaced.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch

from bistuncoder.models.quantization import (
    assert_saved_quantization,
    build_bitsandbytes_config,
    dtype_name,
    load_qlora_config,
    resolve_compute_dtype,
)
from bistuncoder.models.registry import (
    ModelConfigError,
    ModelSelection,
    assert_architecture,
    project_selection,
)
from bistuncoder.utils.hardware import find_project_root
from bistuncoder.utils.memory import vram_snapshot

# Measured against the PyPI metadata for unsloth 2026.12.3 on this machine.
UNSLOTH_BLOCK_REASON = (
    "Unsloth is not installed. The 2026.12.3 release requires torch<2.15.0 "
    "and would replace the installed torch 2.15.0+cu132. "
    "Loading with Transformers and bitsandbytes instead."
)

PROBE_USER = "Write a Python function that reverses a string."


class ModelLoadError(RuntimeError):
    """The selected checkpoint could not be loaded."""


@dataclass(frozen=True)
class BackendChoice:
    name: str
    reason: str


@dataclass
class SnapshotInfo:
    path: Path
    model_id: str
    checkpoint_repo: str | None
    revision: str | None
    architecture: str
    model_type: str
    tensor_count: int
    weight_bytes: int
    quant_type: str | None
    double_quant: bool | None
    compute_dtype: str | None
    chat_template: bool
    already_present: bool

    def to_dict(self) -> dict:
        payload = dict(self.__dict__)
        payload["path"] = str(self.path)
        return payload


def choose_backend(selection: ModelSelection) -> BackendChoice:
    """Pick Unsloth only when that package imports. Qwen3.5 stays on Transformers."""
    if selection.entry.loader == "qwen3_5":
        return BackendChoice(
            "transformers",
            "Qwen3.5 loads as Qwen3_5ForConditionalGeneration with AutoProcessor.",
        )
    if not selection.prefer_unsloth:
        return BackendChoice(
            "transformers",
            "configs/model.yaml sets prefer_unsloth to false.",
        )
    try:
        import unsloth  # noqa: F401
    except ImportError:
        return BackendChoice("transformers", UNSLOTH_BLOCK_REASON)
    return BackendChoice("unsloth", "Unsloth imported successfully.")


def resolve_local_dir(project_root: Path, selection: ModelSelection) -> Path:
    if selection.local_path:
        path = Path(selection.local_path)
        if not path.is_absolute():
            path = project_root / path
        return path
    repo = selection.download_repo.replace("/", "--")
    return project_root / "models" / repo


def read_snapshot_revision(path: Path) -> str | None:
    meta = path / ".cache" / "huggingface" / "download" / "config.json.metadata"
    if not meta.is_file():
        return None
    line = meta.read_text(encoding="utf-8").splitlines()
    if not line or not line[0].strip():
        return None
    return line[0].strip()


def snapshot_is_complete(path: Path) -> bool:
    if not (path / "config.json").is_file():
        return False
    if not (path / "tokenizer_config.json").is_file():
        return False
    weights = [item for item in path.glob("*.safetensors") if item.is_file() and item.stat().st_size > 0]
    return bool(weights)


def _tensor_count(path: Path) -> tuple[int, int]:
    from safetensors import safe_open

    files = sorted(item for item in path.glob("*.safetensors") if item.is_file())
    count = 0
    total_bytes = 0
    for item in files:
        total_bytes += item.stat().st_size
        with safe_open(item, framework="pt", device="cpu") as handle:
            count += len(list(handle.keys()))
    return count, total_bytes


def describe_snapshot(path: Path, selection: ModelSelection, *, already_present: bool) -> SnapshotInfo:
    if not snapshot_is_complete(path):
        raise ModelLoadError(
            f"The snapshot at {path} is incomplete. "
            f"Run `bistuncoder model download` for {selection.model_id}."
        )
    raw = json.loads((path / "config.json").read_text(encoding="utf-8"))
    from transformers import AutoConfig, AutoTokenizer

    config = AutoConfig.from_pretrained(path, trust_remote_code=False, local_files_only=True)
    assert_architecture(config, selection)
    quant = raw.get("quantization_config") or {}
    tokenizer = AutoTokenizer.from_pretrained(
        path,
        trust_remote_code=False,
        local_files_only=True,
    )
    tensor_count, weight_bytes = _tensor_count(path)
    if tensor_count <= 0:
        raise ModelLoadError(f"No tensors were readable in safetensors files under {path}.")
    saved_dtype = quant.get("bnb_4bit_compute_dtype")
    return SnapshotInfo(
        path=path,
        model_id=selection.model_id,
        checkpoint_repo=selection.checkpoint_repo,
        revision=read_snapshot_revision(path) or selection.checkpoint_revision,
        architecture=selection.entry.architecture,
        model_type=str(config.model_type),
        tensor_count=tensor_count,
        weight_bytes=weight_bytes,
        quant_type=quant.get("bnb_4bit_quant_type"),
        double_quant=quant.get("bnb_4bit_use_double_quant"),
        compute_dtype=None if saved_dtype is None else str(saved_dtype),
        chat_template=bool(getattr(tokenizer, "chat_template", None)),
        already_present=already_present,
    )


def ensure_snapshot(project_root: Path | None = None, *, download: bool) -> SnapshotInfo:
    """Return the local snapshot, downloading it only when `download` is true."""
    root = project_root or find_project_root()
    selection = project_selection(root)
    destination = resolve_local_dir(root, selection)
    if snapshot_is_complete(destination):
        info = describe_snapshot(destination, selection, already_present=True)
        if (
            selection.checkpoint_revision
            and info.revision
            and info.revision != selection.checkpoint_revision
        ):
            raise ModelLoadError(
                f"Local snapshot revision {info.revision} does not match "
                f"configs/model.yaml checkpoint_revision {selection.checkpoint_revision}. "
                "Refusing to replace the files automatically."
            )
        return info
    if not download:
        raise ModelLoadError(
            f"Weights for {selection.model_id} are not at {destination}. "
            "Run `bistuncoder model download`. The model id was not changed."
        )
    destination.mkdir(parents=True, exist_ok=True)
    from huggingface_hub import snapshot_download

    snapshot_download(
        repo_id=selection.download_repo,
        revision=selection.checkpoint_revision or selection.revision,
        local_dir=str(destination),
        allow_patterns=["*.safetensors", "*.json", "*.txt", "*.md", "tokenizer.model"],
        ignore_patterns=["*.py", "*.bin", "*.msgpack", "*.h5", "*.ot"],
    )
    return describe_snapshot(destination, selection, already_present=False)


def _model_class(selection: ModelSelection):
    if selection.entry.loader == "qwen2":
        from transformers import Qwen2ForCausalLM

        return Qwen2ForCausalLM
    if selection.entry.loader == "qwen3_5":
        from transformers import Qwen3_5ForConditionalGeneration

        return Qwen3_5ForConditionalGeneration
    raise ModelConfigError(
        f"No loader is implemented for {selection.entry.loader!r}. "
        "Refusing to fall back to Qwen2ForCausalLM."
    )


def _load_tokenizer(path: Path, selection: ModelSelection):
    if selection.entry.loader == "qwen3_5":
        from transformers import AutoProcessor

        return AutoProcessor.from_pretrained(
            path,
            trust_remote_code=False,
            local_files_only=True,
        )
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(
        path,
        trust_remote_code=False,
        local_files_only=True,
    )


def _load_unsloth(path: Path, compute_dtype: torch.dtype, max_seq_length: int):
    from unsloth import FastLanguageModel

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=str(path),
        max_seq_length=max_seq_length,
        dtype=compute_dtype,
        load_in_4bit=True,
        trust_remote_code=False,
    )
    return model, tokenizer


def _load_transformers(
    path: Path,
    selection: ModelSelection,
    compute_dtype: torch.dtype,
    quantization_config,
):
    model_cls = _model_class(selection)
    kwargs = dict(
        device_map={"": 0},
        dtype=compute_dtype,
        trust_remote_code=False,
        local_files_only=True,
        use_safetensors=True,
        low_cpu_mem_usage=True,
        attn_implementation="sdpa",
    )
    if quantization_config is not None:
        kwargs["quantization_config"] = quantization_config
    try:
        model = model_cls.from_pretrained(path, **kwargs)
    except Exception as exc:
        message = str(exc).lower()
        attention_rejected = "sdpa" in message or "attn_implementation" in message
        if not attention_rejected:
            raise
        kwargs["attn_implementation"] = "eager"
        model = model_cls.from_pretrained(path, **kwargs)
        model._bistuncoder_attn = "eager"
    else:
        model._bistuncoder_attn = "sdpa"
    tokenizer = _load_tokenizer(path, selection)
    return model, tokenizer


def _text_tokenizer(tokenizer):
    if hasattr(tokenizer, "apply_chat_template"):
        return tokenizer
    inner = getattr(tokenizer, "tokenizer", None)
    if inner is not None and hasattr(inner, "apply_chat_template"):
        return inner
    raise ModelLoadError("The checkpoint tokenizer has no chat template.")


def _parameter_report(model) -> dict:
    """Count logical weights. Packed 4-bit tensors report half as many elements."""
    quantized_ids: set[int] = set()
    logical = 0
    for module in model.modules():
        weight = getattr(module, "weight", None)
        if weight is None or not hasattr(module, "in_features") or not hasattr(module, "out_features"):
            continue
        if type(module).__name__ not in {"Linear4bit", "Linear8bitLt"}:
            continue
        logical += int(module.in_features) * int(module.out_features)
        quantized_ids.add(id(weight))
    stored = 0
    trainable = 0
    devices: dict[str, int] = {}
    for parameter in model.parameters():
        count = int(parameter.numel())
        stored += count
        if id(parameter) not in quantized_ids:
            logical += count
        if parameter.requires_grad:
            trainable += count
        devices[str(parameter.device)] = devices.get(str(parameter.device), 0) + count
    percent = 0.0 if logical == 0 else (100.0 * trainable / logical)
    return {
        "total_parameters": logical,
        "stored_elements": stored,
        "trainable_parameters": trainable,
        "trainable_percent": percent,
        "frozen_pretrained": trainable == 0 and logical > 0,
        "stored_elements_by_device": devices,
    }


def _forward_probe(model, tokenizer, *, generate_tokens: int) -> dict:
    text_tokenizer = _text_tokenizer(tokenizer)
    if not getattr(text_tokenizer, "chat_template", None):
        raise ModelLoadError("The official chat template is missing. Refusing to invent one.")
    prompt = text_tokenizer.apply_chat_template(
        [{"role": "user", "content": PROBE_USER}],
        tokenize=False,
        add_generation_prompt=True,
    )
    encoded = text_tokenizer(prompt, return_tensors="pt")
    encoded = {key: value.to("cuda:0") for key, value in encoded.items()}
    with torch.inference_mode():
        outputs = model(**encoded)
    logits = outputs.logits
    finite = bool(torch.isfinite(logits).all().item())
    vocab = int(getattr(model.config, "vocab_size", logits.shape[-1]))
    # Qwen3.5 keeps vocab on the text config.
    text_config = getattr(model.config, "text_config", None)
    if text_config is not None and getattr(text_config, "vocab_size", None):
        vocab = int(text_config.vocab_size)
    shape_ok = logits.ndim == 3 and int(logits.shape[-1]) == vocab
    result = {
        "forward_ok": finite and shape_ok,
        "logits_shape": list(logits.shape),
        "logits_finite": finite,
        "generation_ok": False,
        "generation_error": None,
        "generated_text": None,
    }
    if not result["forward_ok"] or generate_tokens <= 0:
        return result
    pad_id = text_tokenizer.pad_token_id
    if pad_id is None:
        pad_id = text_tokenizer.eos_token_id
    prompt_length = int(encoded["input_ids"].shape[-1])
    try:
        with torch.inference_mode():
            generated = model.generate(
                **encoded,
                max_length=prompt_length + generate_tokens,
                do_sample=False,
                pad_token_id=pad_id,
            )
        new_tokens = generated[0, encoded["input_ids"].shape[-1] :]
        result["generated_text"] = text_tokenizer.decode(new_tokens, skip_special_tokens=True)
        result["generation_ok"] = True
    except torch.cuda.OutOfMemoryError as exc:
        result["generation_error"] = f"CUDA out of memory during generation: {exc}"
    return result


def load_pretrained(
    project_root: Path | None = None,
    *,
    generate_tokens: int = 0,
) -> dict:
    """Load the configured model on CUDA and return a JSON-safe report.

    The model object is not returned. Callers that need it should use
    `load_pretrained_model`.
    """
    loaded = load_pretrained_model(project_root, generate_tokens=generate_tokens)
    return loaded["report"]


def load_pretrained_model(
    project_root: Path | None = None,
    *,
    generate_tokens: int = 0,
) -> dict:
    root = project_root or find_project_root()
    selection = project_selection(root)
    if not torch.cuda.is_available():
        raise ModelLoadError(
            "CUDA is not available. Refusing to load the 7B checkpoint on CPU."
        )
    try:
        import bitsandbytes  # noqa: F401
    except ImportError as exc:
        raise ModelLoadError(
            "bitsandbytes is required for 4-bit loading. "
            "Install it without replacing the existing PyTorch build."
        ) from exc

    snapshot = ensure_snapshot(root, download=False)
    qlora = load_qlora_config(root / "configs" / "qlora.yaml")
    bf16_supported = bool(torch.cuda.is_bf16_supported())
    fp16_supported = True
    compute_dtype = resolve_compute_dtype(
        str(qlora.get("compute_dtype", "auto")),
        bf16_supported=bf16_supported,
        fp16_supported=fp16_supported,
    )
    raw = json.loads((snapshot.path / "config.json").read_text(encoding="utf-8"))
    assert_saved_quantization(raw.get("quantization_config"), compute_dtype)
    backend = choose_backend(selection)
    before = vram_snapshot()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    saved_quantization = raw.get("quantization_config")
    # A matching checkpoint config is already on disk. Passing another one
    # makes Transformers ignore the argument and warn.
    quantization = None if saved_quantization else build_bitsandbytes_config(compute_dtype)
    if backend.name == "unsloth":
        training = yaml_max_seq_length(root)
        model, tokenizer = _load_unsloth(snapshot.path, compute_dtype, training)
    else:
        model, tokenizer = _load_transformers(
            snapshot.path,
            selection,
            compute_dtype,
            quantization,
        )
    model.eval()
    model.requires_grad_(False)
    parameters = _parameter_report(model)
    if not parameters["frozen_pretrained"]:
        raise ModelLoadError(
            "Pretrained parameters were left trainable. "
            f"Trainable count: {parameters['trainable_parameters']}."
        )
    probe = _forward_probe(model, tokenizer, generate_tokens=generate_tokens)
    after = vram_snapshot()
    footprint = int(model.get_memory_footprint()) if hasattr(model, "get_memory_footprint") else None
    report = {
        "model_id": selection.model_id,
        "checkpoint_repo": selection.checkpoint_repo,
        "checkpoint_revision": snapshot.revision,
        "path": str(snapshot.path),
        "backend": backend.name,
        "backend_reason": backend.reason,
        "architecture": selection.entry.architecture,
        "model_type": snapshot.model_type,
        "attention": getattr(model, "_bistuncoder_attn", "unsloth"),
        "quant_type": "nf4",
        "double_quant": True,
        "compute_dtype": dtype_name(compute_dtype),
        "trust_remote_code": False,
        "use_safetensors": True,
        "tensor_count": snapshot.tensor_count,
        "weight_bytes": snapshot.weight_bytes,
        "memory_footprint_bytes": footprint,
        "vram_before_bytes": None if before is None else before["allocated_bytes"],
        "vram_after_bytes": None if after is None else after["allocated_bytes"],
        "vram_reserved_bytes": None if after is None else after["reserved_bytes"],
        "vram_peak_bytes": int(torch.cuda.max_memory_allocated()),
        "chat_template": snapshot.chat_template,
        **parameters,
        **probe,
    }
    return {"model": model, "tokenizer": tokenizer, "report": report}


def yaml_max_seq_length(project_root: Path) -> int:
    import yaml

    loaded = yaml.safe_load((project_root / "configs" / "training.yaml").read_text(encoding="utf-8"))
    return int(loaded["training"]["max_seq_length"])
