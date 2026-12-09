"""Export a saved LoRA adapter, a merged bf16 model, or an Ollama GGUF model.

The merged model is dequantized from the local NF4 checkpoint on one matrix
at a time. It is not loaded into GPU memory as a full 7B bf16 model, and the
original weight file is not modified.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import struct
import subprocess
from pathlib import Path

import torch

from bistuncoder.inference.chat import resolve_adapter_dir
from bistuncoder.utils.hardware import read_system_memory

SHARD_BYTES = 2 * 1024**3
DTYPE_BYTES = {
    "BF16": 2,
    "F16": 2,
    "F32": 4,
    "F64": 8,
    "I64": 8,
    "I32": 4,
    "I16": 2,
    "U8": 1,
    "BOOL": 1,
}
TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "special_tokens_map.json",
    "added_tokens.json",
    "generation_config.json",
    "chat_template.jinja",
)


class ExportError(RuntimeError):
    """An export could not be written."""


def export_adapter(project_root: Path, adapter: str) -> dict:
    adapter_dir = _require_adapter(project_root, adapter)
    snapshot = _snapshot_path(project_root)
    base_mtime = _weight_mtime(snapshot)
    destination = project_root / "exports" / adapter_dir.name / "adapter"
    destination.mkdir(parents=True, exist_ok=True)
    copied = []
    for name in ("adapter_config.json", "adapter_model.safetensors", "training_meta.json"):
        source = adapter_dir / name
        if not source.is_file():
            if name == "training_meta.json":
                continue
            raise ExportError(f"{adapter_dir} is missing {name}.")
        target = destination / name
        shutil.copy2(source, target)
        copied.append(name)
    weight = destination / "adapter_model.safetensors"
    digest = _sha256(weight)
    if digest != _sha256(adapter_dir / "adapter_model.safetensors"):
        raise ExportError("The exported adapter bytes do not match the saved adapter.")
    config = json.loads((destination / "adapter_config.json").read_text(encoding="utf-8"))
    report = {
        "format": "adapter",
        "adapter": str(adapter_dir),
        "output_dir": str(destination),
        "files": copied,
        "weight_bytes": weight.stat().st_size,
        "sha256": digest,
        "peft_type": config.get("peft_type"),
        "rank": config.get("r"),
        "alpha": config.get("lora_alpha"),
        "base_model_id": _trained_model_id(adapter_dir),
        "base_weights_unchanged": _weight_mtime(snapshot) == base_mtime,
    }
    _write_report(destination / "export_meta.json", report)
    if not report["base_weights_unchanged"]:
        raise ExportError("The base model weight file changed during adapter export.")
    return report


def export_merged(project_root: Path, adapter: str, progress=None) -> dict:
    adapter_dir = _require_adapter(project_root, adapter)
    snapshot = _snapshot_path(project_root)
    base_file = snapshot / "model.safetensors"
    base_mtime = _weight_mtime(snapshot)
    if not torch.cuda.is_available():
        raise ExportError("CUDA is required to dequantize one NF4 matrix at a time.")
    header = _safetensors_header(base_file)
    lora, scale = _load_lora(adapter_dir)
    estimate = _estimate_merged_bytes(base_file, header, lora)
    ram_total, ram_available = read_system_memory()
    disk_free = shutil.disk_usage(project_root).free
    vram_free, vram_total = torch.cuda.mem_get_info()
    assert_merge_fits(
        estimated_bytes=estimate["output_bytes"],
        ram_available=ram_available,
        disk_free=disk_free,
        vram_free=vram_free,
    )
    if progress:
        progress(
            f"Merging {estimate['quantized_tensors']} NF4 matrices into bf16 shards. "
            f"Estimated output {estimate['output_bytes']} bytes."
        )
    parent = project_root / "exports" / adapter_dir.name
    temporary = parent / "merged.tmp"
    destination = parent / "merged"
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.mkdir(parents=True)
    try:
        written = _write_merged_shards(
            base_file,
            temporary,
            lora,
            scale,
            progress=progress,
        )
        _write_merged_config(snapshot, temporary, written["total_bytes"])
        _copy_tokenizer(snapshot, temporary)
        if destination.exists():
            shutil.rmtree(destination)
        temporary.rename(destination)
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    report = {
        "format": "merged",
        "adapter": str(adapter_dir),
        "output_dir": str(destination),
        "dtype": "bfloat16",
        "source": "dequantized NF4 checkpoint plus the LoRA delta",
        "quantized_tensors_merged": written["merged_tensors"],
        "copied_tensors": written["copied_tensors"],
        "shards": written["shards"],
        "output_bytes": written["total_bytes"],
        "estimated_bytes": estimate["output_bytes"],
        "ram_available_bytes": ram_available,
        "ram_total_bytes": ram_total,
        "disk_free_bytes": disk_free,
        "vram_free_bytes": vram_free,
        "vram_total_bytes": vram_total,
        "loaded_fully_into_vram": False,
        "base_model_id": _trained_model_id(adapter_dir),
        "base_weights_unchanged": _weight_mtime(snapshot) == base_mtime,
    }
    _write_report(destination / "export_meta.json", report)
    if not report["base_weights_unchanged"]:
        raise ExportError("The base model weight file changed during the merge.")
    return report


def export_gguf(project_root: Path, adapter: str, quant: str = "Q4_K_M", progress=None) -> dict:
    """Write an F16 GGUF from the merged model, then quantize it with llama-quantize.

    Ollama 0.40 can quantize safetensors, and it rejected this Qwen2 architecture.
    The GGUF file is produced with the installed gguf writer instead.
    """
    adapter_dir = _require_adapter(project_root, adapter)
    merged = project_root / "exports" / adapter_dir.name / "merged"
    if not (merged / "config.json").is_file() or not (merged / "model.safetensors.index.json").is_file():
        raise ExportError(
            f"No merged model at {merged}. Run bistuncoder export --format merged first. "
            "Nothing was converted."
        )
    snapshot = _snapshot_path(project_root)
    base_mtime = _weight_mtime(snapshot)
    destination = project_root / "exports" / adapter_dir.name / "gguf"
    destination.mkdir(parents=True, exist_ok=True)
    index = json.loads((merged / "model.safetensors.index.json").read_text(encoding="utf-8"))
    f16_bytes = int(index["metadata"]["total_size"])
    disk_free = shutil.disk_usage(project_root).free
    # The writer keeps a temporary copy until the GGUF is closed.
    if disk_free < f16_bytes * 2 + 1024**3:
        raise ExportError(
            f"Free disk is {disk_free} bytes. The F16 GGUF needs about {f16_bytes} bytes "
            "and another copy while it is written. Nothing was converted."
        )
    f16_path = destination / f"bistuncoder-{adapter_dir.name}-f16.gguf"
    quant_path = destination / f"bistuncoder-{adapter_dir.name}-{quant}.gguf"
    if progress:
        progress(f"Writing {f16_path.name} from the merged bf16 shards.")
    tensor_count = _write_f16_gguf(merged, f16_path, progress=progress)
    quant_command = None
    quantizer = _llama_quantize()
    if quantizer is None:
        kept = f16_path
        quant_note = "llama-quantize was not found, so the F16 GGUF was kept."
    else:
        if progress:
            progress(f"Quantizing to {quant}.")
        quant_command = [str(quantizer), str(f16_path), str(quant_path), quant]
        completed = subprocess.run(quant_command, check=False, capture_output=True, text=True)
        (destination / "llama-quantize.log").write_text(
            completed.stdout + "\n" + completed.stderr,
            encoding="utf-8",
        )
        if completed.returncode != 0:
            tail = (completed.stderr or completed.stdout).strip().splitlines()
            detail = tail[-1] if tail else f"exit {completed.returncode}"
            raise ExportError(f"llama-quantize failed: {detail}")
        f16_path.unlink()
        kept = quant_path
        quant_note = f"Quantized from an F16 GGUF with {quantizer.name}. The F16 file was removed."
    unchanged = _weight_mtime(snapshot) == base_mtime
    if not unchanged:
        raise ExportError("The base model weight file changed during GGUF export.")
    report = {
        "format": "gguf",
        "adapter": str(adapter_dir),
        "merged_dir": str(merged),
        "output_dir": str(destination),
        "output_file": str(kept),
        "output_bytes": kept.stat().st_size,
        "tensors": tensor_count,
        "quantize": None if quantizer is None else quant,
        "quantize_note": quant_note,
        "command": quant_command,
        "ollama_safetensors_import": (
            "Ollama 0.40 rejected Qwen2ForCausalLM when quantizing the safetensors directory."
        ),
        "base_weights_unchanged": unchanged,
    }
    _write_report(destination / "export_meta.json", report)
    return report


def gguf_tensor_name(key: str, blocks: int) -> str:
    from gguf.constants import MODEL_ARCH
    from gguf.tensor_mapping import TensorNameMap

    name = TensorNameMap(MODEL_ARCH.QWEN2, blocks).get_name(key, (".weight", ".bias"))
    if name is None:
        raise ExportError(f"No GGUF name for {key}.")
    return name


def assert_merge_fits(
    *,
    estimated_bytes: int,
    ram_available: int | None,
    disk_free: int,
    vram_free: int,
) -> None:
    """Refuse before any shard is written when the machine cannot hold the output."""
    disk_need = estimated_bytes + 1024**3
    if disk_free < disk_need:
        raise ExportError(
            f"Free disk is {disk_free} bytes and the merged model needs about "
            f"{estimated_bytes} bytes plus 1 GiB. The model was not changed."
        )
    ram_need = 4 * 1024**3
    if ram_available is None or ram_available < ram_need:
        raise ExportError(
            f"Available RAM is {ram_available} bytes. Merging needs at least {ram_need} bytes "
            "because shards are written from CPU memory. The model was not changed."
        )
    vram_need = 1024**3
    if vram_free < vram_need:
        raise ExportError(
            f"Free VRAM is {vram_free} bytes. Dequantizing one matrix needs about {vram_need} bytes. "
            "The full bf16 model is not loaded into VRAM. The model was not changed."
        )


def is_quant_sidecar(key: str) -> bool:
    return key.endswith(
        (
            ".absmax",
            ".nested_absmax",
            ".quant_map",
            ".nested_quant_map",
        )
    ) or ".quant_state." in key


def module_name_from_lora_key(key: str) -> str:
    prefix = "base_model.model."
    suffix = ".lora_A.weight"
    if not key.startswith(prefix) or not key.endswith(suffix):
        raise ExportError(f"Unexpected LoRA tensor name {key}.")
    return key[len(prefix) : -len(suffix)]


def _require_adapter(project_root: Path, adapter: str) -> Path:
    adapter_dir = resolve_adapter_dir(project_root, adapter)
    if not adapter_dir.is_dir():
        smoke = project_root / "adapters" / "smoke" / "adapter_config.json"
        hint = f" The smoke adapter is at {smoke.parent}." if smoke.is_file() else ""
        raise ExportError(f"No adapter directory at {adapter_dir}.{hint}")
    if not (adapter_dir / "adapter_model.safetensors").is_file():
        raise ExportError(f"{adapter_dir} has no adapter_model.safetensors.")
    return adapter_dir


def _snapshot_path(project_root: Path) -> Path:
    from bistuncoder.models.loader import ensure_snapshot

    return ensure_snapshot(project_root, download=False).path


def _weight_mtime(snapshot: Path) -> float | None:
    weight = snapshot / "model.safetensors"
    if not weight.is_file():
        return None
    return weight.stat().st_mtime


def _trained_model_id(adapter_dir: Path) -> str | None:
    meta = adapter_dir / "training_meta.json"
    if not meta.is_file():
        return None
    return json.loads(meta.read_text(encoding="utf-8")).get("model_id")


def _safetensors_header(path: Path) -> dict:
    with path.open("rb") as handle:
        size = struct.unpack("<Q", handle.read(8))[0]
        header = json.loads(handle.read(size))
    header.pop("__metadata__", None)
    return header


def _estimate_merged_bytes(base_file: Path, header: dict, lora: dict[str, tuple[torch.Tensor, torch.Tensor]]) -> dict:
    output = 0
    quantized = 0
    for key, info in header.items():
        if is_quant_sidecar(key):
            continue
        if _quant_state_key(key) in header:
            shape = _quant_shape(base_file, key)
            output += _numel(shape) * 2
            quantized += 1
            continue
        dtype = str(info["dtype"])
        output += _numel(info["shape"]) * DTYPE_BYTES[dtype]
    return {
        "output_bytes": output,
        "quantized_tensors": quantized,
        "lora_modules": len(lora),
    }


def _quant_state_key(weight_key: str) -> str:
    return weight_key + ".quant_state.bitsandbytes__nf4"


def _quant_shape(base_file: Path, weight_key: str) -> list[int]:
    from safetensors import safe_open

    with safe_open(base_file, framework="pt") as handle:
        raw = handle.get_tensor(_quant_state_key(weight_key))
    payload = raw.cpu().numpy().tobytes().decode("utf-8")
    return list(json.loads(payload)["shape"])


def _numel(shape) -> int:
    count = 1
    for dim in shape:
        count *= int(dim)
    return count


def _load_lora(adapter_dir: Path) -> tuple[dict[str, tuple[torch.Tensor, torch.Tensor]], float]:
    config = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    if config.get("peft_type") != "LORA":
        raise ExportError(f"Unsupported adapter type {config.get('peft_type')!r}.")
    rank = int(config["r"])
    alpha = float(config["lora_alpha"])
    if rank < 1:
        raise ExportError("LoRA rank must be at least 1.")
    from safetensors import safe_open

    pairs: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    with safe_open(adapter_dir / "adapter_model.safetensors", framework="pt") as handle:
        for key in handle.keys():
            if not key.endswith(".lora_A.weight"):
                continue
            module = module_name_from_lora_key(key)
            b_key = key.replace(".lora_A.weight", ".lora_B.weight")
            pairs[module] = (handle.get_tensor(key), handle.get_tensor(b_key))
    if not pairs:
        raise ExportError(f"{adapter_dir} has no LoRA matrices.")
    return pairs, alpha / rank


def _write_merged_shards(base_file, destination: Path, lora, scale: float, progress=None) -> dict:
    from safetensors import safe_open
    from safetensors.torch import save_file

    from bitsandbytes.functional import QuantState, dequantize_4bit

    weight_map: dict[str, str] = {}
    temporary_shards: list[tuple[Path, dict[str, str]]] = []
    current: dict[str, torch.Tensor] = {}
    current_bytes = 0
    total_bytes = 0
    merged = 0
    copied = 0
    applied: set[str] = set()

    def flush() -> None:
        nonlocal current, current_bytes
        if not current:
            return
        path = destination / f"shard-{len(temporary_shards) + 1:05d}.safetensors"
        save_file(current, path)
        temporary_shards.append((path, dict.fromkeys(current, path.name)))
        current = {}
        current_bytes = 0

    with safe_open(base_file, framework="pt") as handle:
        known = set(handle.keys())
        keys = [key for key in handle.keys() if not is_quant_sidecar(key)]
        for index, key in enumerate(keys, start=1):
            if _quant_state_key(key) in known:
                tensor = _dequantize(handle, key, QuantState, dequantize_4bit)
                module = key[: -len(".weight")]
                if module in lora:
                    matrix_a, matrix_b = lora[module]
                    delta = matrix_b.float().to("cuda") @ matrix_a.float().to("cuda")
                    tensor = (tensor.float() + delta * scale).to(torch.bfloat16)
                    applied.add(module)
                    merged += 1
                    del delta
                tensor = tensor.detach().to("cpu").contiguous()
            else:
                tensor = handle.get_tensor(key).contiguous()
                copied += 1
            nbytes = int(tensor.numel()) * int(tensor.element_size())
            if current and current_bytes + nbytes > SHARD_BYTES:
                flush()
            current[key] = tensor
            current_bytes += nbytes
            total_bytes += nbytes
            weight_map[key] = ""
            if progress and index % 40 == 0:
                progress(f"Prepared {index}/{len(keys)} tensors.")
        flush()
    count = len(temporary_shards)
    final_map: dict[str, str] = {}
    names = []
    for number, (path, keys_in_shard) in enumerate(temporary_shards, start=1):
        final_name = f"model-{number:05d}-of-{count:05d}.safetensors"
        final_path = destination / final_name
        path.rename(final_path)
        names.append(final_name)
        for key in keys_in_shard:
            final_map[key] = final_name
    index = {"metadata": {"total_size": total_bytes}, "weight_map": final_map}
    (destination / "model.safetensors.index.json").write_text(
        json.dumps(index, indent=2) + "\n",
        encoding="utf-8",
    )
    unmatched = sorted(set(lora) - applied)
    if unmatched:
        raise ExportError(
            "These LoRA modules were not found in the base checkpoint: " + ", ".join(unmatched)
        )
    return {
        "merged_tensors": merged,
        "copied_tensors": copied,
        "shards": names,
        "total_bytes": total_bytes,
        "unmatched_lora": unmatched,
        "weight_map": weight_map,
    }


def _dequantize(handle, key: str, quant_state_cls, dequantize):
    packed = handle.get_tensor(key).to("cuda")
    state = {
        "absmax": handle.get_tensor(key + ".absmax"),
        "quant_map": handle.get_tensor(key + ".quant_map"),
        "nested_absmax": handle.get_tensor(key + ".nested_absmax"),
        "nested_quant_map": handle.get_tensor(key + ".nested_quant_map"),
        "quant_state.bitsandbytes__nf4": handle.get_tensor(_quant_state_key(key)),
    }
    quant_state = quant_state_cls.from_dict(state, device=torch.device("cuda"))
    return dequantize(packed, quant_state=quant_state)


def _write_merged_config(snapshot: Path, destination: Path, total_bytes: int) -> None:
    config = json.loads((snapshot / "config.json").read_text(encoding="utf-8"))
    config.pop("quantization_config", None)
    config["torch_dtype"] = "bfloat16"
    (destination / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    note = {
        "total_parameter_bytes": total_bytes,
        "dtype": "bfloat16",
        "quantization_removed": True,
    }
    (destination / "bistuncoder_merge.json").write_text(
        json.dumps(note, indent=2) + "\n",
        encoding="utf-8",
    )


def _copy_tokenizer(snapshot: Path, destination: Path) -> None:
    for name in TOKENIZER_FILES:
        source = snapshot / name
        if source.is_file():
            shutil.copy2(source, destination / name)


def _write_f16_gguf(merged: Path, output: Path, progress=None) -> int:
    import tempfile

    import numpy as np
    from gguf import GGUFWriter, SpecialVocab, TokenType
    from gguf.constants import LlamaFileType
    from gguf.vocab import BpeVocab
    from safetensors import safe_open

    config = json.loads((merged / "config.json").read_text(encoding="utf-8"))
    index = json.loads((merged / "model.safetensors.index.json").read_text(encoding="utf-8"))
    by_shard: dict[str, list[str]] = {}
    for key, shard in index["weight_map"].items():
        by_shard.setdefault(shard, []).append(key)
    previous_temp = tempfile.tempdir
    tempfile.tempdir = str(output.parent)
    writer = GGUFWriter(output, "qwen2", use_temp_file=True)
    try:
        writer.add_name("BistunCoder")
        writer.add_context_length(int(config["max_position_embeddings"]))
        writer.add_embedding_length(int(config["hidden_size"]))
        writer.add_block_count(int(config["num_hidden_layers"]))
        writer.add_feed_forward_length(int(config["intermediate_size"]))
        writer.add_head_count(int(config["num_attention_heads"]))
        writer.add_head_count_kv(int(config["num_key_value_heads"]))
        writer.add_rope_freq_base(float(config["rope_theta"]))
        writer.add_layer_norm_rms_eps(float(config["rms_norm_eps"]))
        writer.add_file_type(int(LlamaFileType.MOSTLY_F16))
        _add_qwen_vocab(writer, merged, int(config["vocab_size"]), BpeVocab, SpecialVocab, TokenType)
        writer.add_bos_token_id(int(config["bos_token_id"]))
        writer.add_eos_token_id(int(config["eos_token_id"]))
        count = 0
        blocks = int(config["num_hidden_layers"])
        for shard, keys in by_shard.items():
            with safe_open(merged / shard, framework="pt") as handle:
                for key in keys:
                    tensor = handle.get_tensor(key).detach().to(torch.float16).cpu().numpy()
                    array = np.ascontiguousarray(tensor)
                    writer.add_tensor(gguf_tensor_name(key, blocks), array)
                    count += 1
                    del tensor, array
            if progress:
                progress(f"Converted shard {shard}.")
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
    finally:
        writer.close()
        tempfile.tempdir = previous_temp
    return count


def _add_qwen_vocab(writer, merged: Path, vocab_size: int, vocab_cls, special_cls, token_type) -> None:
    vocab = vocab_cls(merged)
    tokens: list[bytes] = []
    scores: list[float] = []
    types: list[int] = []
    for token, score, kind in vocab.all_tokens():
        tokens.append(token)
        scores.append(float(score))
        types.append(int(kind))
    while len(tokens) < vocab_size:
        tokens.append(f"<unused{len(tokens)}>".encode("utf-8"))
        scores.append(0.0)
        types.append(int(token_type.UNUSED))
    if len(tokens) != vocab_size:
        raise ExportError(
            f"The tokenizer produced {len(tokens)} tokens and the model vocabulary is {vocab_size}."
        )
    writer.add_tokenizer_model(vocab.tokenizer_model)
    writer.add_tokenizer_pre("qwen2")
    writer.add_token_list(tokens)
    writer.add_token_scores(scores)
    writer.add_token_types(types)
    special_cls(merged, load_merges=True, n_vocab=vocab_size).add_to_gguf(writer)


def _llama_quantize() -> Path | None:
    bundled = Path("/usr/local/lib/ollama/llama-quantize")
    if bundled.is_file():
        return bundled
    found = shutil.which("llama-quantize")
    if found:
        return Path(found)
    return None


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_report(path: Path, report: dict) -> None:
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
