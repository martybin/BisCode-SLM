"""Measure real forward and backward VRAM use at several sequence lengths.

A length is recommended only when the pass finishes and reserved memory still
leaves the configured headroom. The selected model is not changed.
"""

from __future__ import annotations

import gc
import json
from pathlib import Path

import torch
import yaml

from bistuncoder.utils.hardware import find_project_root

DEFAULT_HEADROOM_MIB = 512


class BenchmarkError(RuntimeError):
    """The memory sweep could not be started."""


def load_benchmark_settings(project_root: Path) -> dict:
    path = project_root / "configs" / "training.yaml"
    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    training = loaded["training"]
    candidates = [int(length) for length in loaded["sequence_length_candidates"]]
    if candidates != sorted(candidates):
        raise BenchmarkError("sequence_length_candidates must be listed from shortest to longest.")
    headroom_mib = int(loaded.get("memory_benchmark", {}).get("headroom_mib", DEFAULT_HEADROOM_MIB))
    if headroom_mib < 0:
        raise BenchmarkError("memory_benchmark.headroom_mib must be >= 0.")
    return {
        "candidates": candidates,
        "batch_size": int(training["per_device_train_batch_size"]),
        "configured_max_seq_length": int(training["max_seq_length"]),
        "seed": int(training["seed"]),
        "headroom_bytes": headroom_mib * 1024**2,
        "headroom_mib": headroom_mib,
        "oom_policy": list(loaded["oom_policy"]["steps"]),
        "never_switch_model_automatically": bool(
            loaded["oom_policy"]["never_switch_model_automatically"]
        ),
    }


def recommend_sequence_length(
    results: list[dict],
    *,
    total_vram_bytes: int,
    headroom_bytes: int,
    model_id: str,
    configured_max_seq_length: int,
) -> dict:
    """Pick the longest finished pass that keeps the reserved-memory headroom."""
    finished = []
    for result in results:
        if result["status"] != "ok":
            continue
        peak_reserved = result.get("peak_reserved_bytes")
        if peak_reserved is None:
            continue
        result = dict(result)
        result["headroom_bytes"] = total_vram_bytes - peak_reserved
        finished.append(result)
    eligible = [result for result in finished if result["headroom_bytes"] >= headroom_bytes]
    recommended = max(eligible, key=lambda result: result["seq_length"]) if eligible else None
    longest_finished = max(finished, key=lambda result: result["seq_length"]) if finished else None
    return {
        "model_id": model_id,
        "model_changed": False,
        "configured_max_seq_length": configured_max_seq_length,
        "recommended_seq_length": None if recommended is None else recommended["seq_length"],
        "recommended_headroom_bytes": None if recommended is None else recommended["headroom_bytes"],
        "longest_finished_seq_length": None
        if longest_finished is None
        else longest_finished["seq_length"],
        "config_matches_recommendation": recommended is not None
        and recommended["seq_length"] == configured_max_seq_length,
        "training_yaml_changed": False,
    }


def _measure_one(model, seq_length: int, vocab_size: int, batch_size: int, seed: int) -> dict:
    input_ids = None
    labels = None
    outputs = None
    status = "oom"
    loss_value = None
    error = None
    try:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        generator = torch.Generator(device="cpu")
        generator.manual_seed(seed + seq_length)
        input_ids = torch.randint(
            0,
            vocab_size,
            (batch_size, seq_length),
            generator=generator,
        ).to("cuda")
        labels = input_ids.clone()
        model.zero_grad(set_to_none=True)
        outputs = model(input_ids=input_ids, labels=labels)
        loss = outputs.loss
        if not torch.isfinite(loss):
            status = "non_finite"
            loss_value = float(loss.detach().float().cpu())
        else:
            loss.backward()
            torch.cuda.synchronize()
            status = "ok"
            loss_value = float(loss.detach().float().cpu())
    except torch.cuda.OutOfMemoryError as exc:
        status = "oom"
        error = str(exc).splitlines()[0]
    except RuntimeError as exc:
        status = "error"
        error = str(exc).splitlines()[0]
    finally:
        model.zero_grad(set_to_none=True)
        del input_ids, labels, outputs
        gc.collect()
        torch.cuda.empty_cache()
    return {
        "seq_length": seq_length,
        "batch_size": batch_size,
        "status": status,
        "loss": loss_value,
        "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
        "peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
        "optimizer_step_completed": False,
        "error": error,
    }


def run_memory_benchmark(
    project_root: Path | None = None,
    lora_profile_name: str = "default",
    *,
    progress=None,
) -> dict:
    root = project_root or find_project_root()
    from bistuncoder.models.loader import load_pretrained_model
    from bistuncoder.models.lora import attach_lora, lora_profile

    if not torch.cuda.is_available():
        raise BenchmarkError("CUDA is not available, so the memory sweep cannot run.")
    settings = load_benchmark_settings(root)
    if progress:
        progress(
            "Loading the configured 4-bit model and "
            f"the {lora_profile_name} LoRA profile."
        )
    loaded = load_pretrained_model(root, generate_tokens=0)
    model_id = loaded["report"]["model_id"]
    profile = lora_profile(root, lora_profile_name)
    model = attach_lora(loaded["model"], profile)
    model.train()
    vocab_size = int(getattr(model.config, "vocab_size", 0) or 0)
    if vocab_size <= 0:
        raise BenchmarkError("The loaded model did not report a vocabulary size.")
    _free_before, total_bytes = torch.cuda.mem_get_info()
    results = []
    try:
        for seq_length in settings["candidates"]:
            if progress:
                progress(f"Measuring sequence length {seq_length}.")
            result = _measure_one(
                model,
                seq_length,
                vocab_size,
                settings["batch_size"],
                settings["seed"],
            )
            results.append(result)
            if progress:
                progress(
                    f"sequence {seq_length}: {result['status']} "
                    f"peak_reserved={result['peak_reserved_bytes']}"
                )
    finally:
        del model
        del loaded
        gc.collect()
        torch.cuda.empty_cache()
    recommendation = recommend_sequence_length(
        results,
        total_vram_bytes=total_bytes,
        headroom_bytes=settings["headroom_bytes"],
        model_id=model_id,
        configured_max_seq_length=settings["configured_max_seq_length"],
    )
    report = {
        "model_id": model_id,
        "lora_profile": lora_profile_name,
        "batch_size": settings["batch_size"],
        "headroom_bytes": settings["headroom_bytes"],
        "total_vram_bytes": total_bytes,
        "candidates": results,
        "recommendation": recommendation,
        "oom_policy": settings["oom_policy"],
        "optimizer_step_completed": False,
    }
    output = root / "outputs" / "benchmarks" / f"memory-{lora_profile_name}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    report["output_path"] = str(output)
    return report
