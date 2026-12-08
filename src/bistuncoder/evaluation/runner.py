"""Evaluate the original 4-bit model, with or without a saved LoRA adapter.

Both runs use greedy decoding and the same task lists. The checkpoint chat
template is applied to the user message alone, matching the original base run.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch
import yaml

from bistuncoder.evaluation.benchmarks import (
    load_custom_tasks,
    load_held_out,
    load_humaneval,
    load_mbpp,
    score_completion,
)
from bistuncoder.evaluation.code_quality import is_repetitive
from bistuncoder.evaluation.comparison import compare_reports
from bistuncoder.evaluation.sandbox import sandbox_backend
from bistuncoder.utils.hardware import find_project_root
from bistuncoder.utils.memory import vram_snapshot


class EvaluationError(RuntimeError):
    """The original-model evaluation could not run."""


def load_generation_settings(project_root: Path) -> dict:
    path = project_root / "configs" / "evaluation.yaml"
    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    evaluation = loaded["evaluation"]
    if evaluation.get("do_sample") is not False or float(evaluation.get("temperature", 0)) != 0:
        raise EvaluationError("Evaluation uses greedy decoding. Set do_sample false and temperature 0.")
    dynamic = evaluation.get("dynamic_execution") == "sandbox_required"
    disable_without = evaluation.get("disable_dynamic_execution_without_sandbox") is True
    backend = sandbox_backend()
    execute = bool(dynamic and backend and not (disable_without and backend is None))
    if dynamic and backend is None and disable_without:
        execute = False
    return {
        "max_new_tokens": int(evaluation["max_new_tokens"]),
        "execute": execute if backend else False,
        "sandbox": backend,
    }


def _generate(model, tokenizer, prompt: str, max_new_tokens: int) -> tuple[str, int, float]:
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
    )
    encoded = tokenizer(rendered, return_tensors="pt")
    encoded = {key: value.to("cuda") for key, value in encoded.items()}
    prompt_length = int(encoded["input_ids"].shape[-1])
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id
    started = time.perf_counter()
    with torch.inference_mode():
        generated = model.generate(
            **encoded,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=pad_id,
            use_cache=True,
        )
    elapsed = time.perf_counter() - started
    new_tokens = generated[0, prompt_length:]
    text = tokenizer.decode(new_tokens, skip_special_tokens=True)
    return text, int(new_tokens.shape[-1]), elapsed


def _summarize(samples: list[dict]) -> dict:
    executed = [sample for sample in samples if (sample.get("execution") or {}).get("ran")]
    passed = [sample["passed"] for sample in samples if isinstance(sample["passed"], bool)]
    syntax = [sample["syntax_valid"] for sample in samples if isinstance(sample["syntax_valid"], bool)]
    return {
        "n": len(samples),
        "passed": sum(1 for value in passed if value),
        "pass_rate": None if not passed else sum(1 for value in passed if value) / len(passed),
        "syntax_valid": None if not syntax else sum(1 for value in syntax if value) / len(syntax),
        "executed": len(executed),
        "execution_passed": sum(1 for sample in executed if sample["execution"]["passed"]),
        "repetition_rate": None
        if not samples
        else sum(1 for sample in samples if sample["repetitive"]) / len(samples),
    }


def evaluate_original_model(
    project_root: Path | None = None,
    *,
    limit: int = 5,
    progress=None,
) -> dict:
    return evaluate_model(project_root, adapter=None, limit=limit, progress=progress)


def evaluate_model(
    project_root: Path | None = None,
    *,
    adapter: str | None = None,
    limit: int = 5,
    progress=None,
) -> dict:
    from bistuncoder.models.loader import load_pretrained_model

    root = project_root or find_project_root()
    if not torch.cuda.is_available():
        raise EvaluationError("CUDA is not available, so generation cannot run.")
    settings = load_generation_settings(root)
    adapter_dir = _adapter_directory(root, adapter)
    if progress:
        if adapter_dir is None:
            progress("Loading the original 4-bit model. No adapter is attached.")
        else:
            progress(f"Loading the original 4-bit model and {adapter_dir.name}.")
    loaded = load_pretrained_model(root, generate_tokens=0)
    model = loaded["model"]
    tokenizer = loaded["tokenizer"]
    try:
        lora_parameters = 0
        if adapter_dir is not None:
            model, lora_parameters = _attach_saved_adapter(
                model,
                adapter_dir,
                model_id=loaded["report"]["model_id"],
                snapshot_path=Path(loaded["report"]["path"]),
            )
        model.eval()
        _enable_cache(model)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        snapshot_path = Path(loaded["report"]["path"])
        weight = snapshot_path / "model.safetensors"
        base_mtime = weight.stat().st_mtime if weight.is_file() else None
        suites, new_tokens, seconds = _score_groups(
            root,
            model,
            tokenizer,
            settings,
            limit,
            progress,
        )
        mtime_after = weight.stat().st_mtime if weight.is_file() else None
        custom_samples = suites["custom"]["samples"]
        english = [sample for sample in custom_samples if sample["suite"] != "persian_coding"]
        persian = [sample for sample in custom_samples if sample["suite"] == "persian_coding"]
        report = {
            "model_id": loaded["report"]["model_id"],
            "adapter": None if adapter_dir is None else str(adapter_dir),
            "lora_parameters": lora_parameters,
            "limit": limit,
            "limit_note": (
                "HumanEval, MBPP, and the held-out split are the first N tasks. "
                "Custom tasks are the full local set. This is not a full-benchmark score."
            ),
            "dynamic_execution": settings["execute"],
            "sandbox": settings["sandbox"],
            "max_new_tokens": settings["max_new_tokens"],
            "do_sample": False,
            "tokens_per_second": None if seconds == 0 else new_tokens / seconds,
            "new_tokens": new_tokens,
            "generation_seconds": seconds,
            "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
            "vram_after_bytes": (vram_snapshot() or {}).get("allocated_bytes"),
            "base_weights_unchanged": base_mtime is not None and mtime_after == base_mtime,
            "suites": suites,
            "english_custom_pass_rate": _rate(english),
            "persian_custom_pass_rate": _rate(persian),
        }
        report["comparison"] = _comparison_for(root, report)
        name = "base" if adapter_dir is None else adapter_dir.name
        output = root / "outputs" / "evaluation" / f"{name}.json"
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        report["output_path"] = str(output)
        if report["base_weights_unchanged"] is False:
            raise EvaluationError("The base model weight file changed during evaluation.")
        return report
    finally:
        del model
        del loaded
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _adapter_directory(root: Path, adapter: str | None) -> Path | None:
    if not adapter:
        return None
    from bistuncoder.inference.chat import resolve_adapter_dir

    adapter_dir = resolve_adapter_dir(root, adapter)
    if adapter_dir.name == "base":
        raise EvaluationError("An adapter directory named base would overwrite the base report.")
    if not adapter_dir.is_dir():
        smoke = root / "adapters" / "smoke" / "adapter_config.json"
        hint = f" The smoke adapter is at {smoke.parent}." if smoke.is_file() else ""
        raise EvaluationError(f"No adapter directory at {adapter_dir}.{hint}")
    return adapter_dir


def _attach_saved_adapter(model, adapter_dir: Path, *, model_id: str, snapshot_path: Path):
    from bistuncoder.inference.chat import ChatError, assert_adapter_matches

    try:
        assert_adapter_matches(adapter_dir, model_id=model_id, snapshot_path=snapshot_path)
    except ChatError as exc:
        raise EvaluationError(str(exc)) from exc
    from peft import PeftModel

    model = PeftModel.from_pretrained(model, adapter_dir, is_trainable=False)
    count = sum(int(parameter.numel()) for name, parameter in model.named_parameters() if "lora_" in name)
    if count <= 0:
        raise EvaluationError(f"{adapter_dir} loaded no LoRA parameters.")
    for parameter in model.parameters():
        parameter.requires_grad = False
    return model, count


def _enable_cache(model) -> None:
    current = model
    seen: list[object] = []
    for _ in range(4):
        if current is None or current in seen:
            break
        seen.append(current)
        config = getattr(current, "config", None)
        if config is not None and hasattr(config, "use_cache"):
            config.use_cache = True
        generation = getattr(current, "generation_config", None)
        if generation is not None and hasattr(generation, "max_length"):
            generation.max_length = None
        current = getattr(current, "base_model", None) or getattr(current, "model", None)


def _score_groups(root, model, tokenizer, settings, limit, progress):
    groups = {
        "held_out": load_held_out(root, limit),
        "humaneval": load_humaneval(root, limit),
        "mbpp": load_mbpp(root, limit),
        "custom": load_custom_tasks(root),
    }
    suites = {}
    new_tokens = 0
    seconds = 0.0
    for name, tasks in groups.items():
        scored = []
        for index, task in enumerate(tasks, start=1):
            if progress:
                progress(f"{name} {index}/{len(tasks)} {task['id']}")
            completion, count, elapsed = _generate(
                model,
                tokenizer,
                task["prompt"],
                settings["max_new_tokens"],
            )
            new_tokens += count
            seconds += elapsed
            row = score_completion(task, completion, execute=settings["execute"])
            row["repetitive"] = is_repetitive(completion)
            row["new_tokens"] = count
            row["seconds"] = elapsed
            scored.append(row)
        suites[name] = _summarize(scored)
        suites[name]["samples"] = scored
    return suites, new_tokens, seconds


def _comparison_for(root: Path, report: dict) -> dict:
    if not report.get("adapter"):
        return compare_reports({"model_id": report["model_id"]}, None)
    base_path = root / "outputs" / "evaluation" / "base.json"
    if not base_path.is_file():
        return {
            "compared": False,
            "improved": None,
            "regressed": None,
            "reason": "outputs/evaluation/base.json is missing, so this adapter run has nothing to compare with.",
        }
    base_report = json.loads(base_path.read_text(encoding="utf-8"))
    return compare_reports(base_report, report)


def _rate(samples: list[dict]) -> float | None:
    values = [sample["passed"] for sample in samples if isinstance(sample["passed"], bool)]
    if not values:
        return None
    return sum(1 for value in values if value) / len(values)
