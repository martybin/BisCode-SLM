"""Evaluate the original pretrained model. No adapter is loaded."""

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
        raise EvaluationError("Base evaluation uses greedy decoding. Set do_sample false and temperature 0.")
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
    from bistuncoder.models.loader import load_pretrained_model

    root = project_root or find_project_root()
    if not torch.cuda.is_available():
        raise EvaluationError("CUDA is not available, so base-model generation cannot run.")
    settings = load_generation_settings(root)
    if progress:
        progress("Loading the original 4-bit model. No adapter is attached.")
    loaded = load_pretrained_model(root, generate_tokens=0)
    model_id = loaded["report"]["model_id"]
    model = loaded["model"]
    tokenizer = loaded["tokenizer"]
    model.eval()
    if hasattr(model, "config"):
        model.config.use_cache = True
    torch.cuda.reset_peak_memory_stats()
    groups = {
        "held_out": load_held_out(root, limit),
        "humaneval": load_humaneval(root, limit),
        "mbpp": load_mbpp(root, limit),
        "custom": load_custom_tasks(root),
    }
    suites = {}
    new_tokens = 0
    seconds = 0.0
    try:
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
    finally:
        del model
        del loaded
        torch.cuda.empty_cache()
    custom_samples = suites["custom"]["samples"]
    english = [sample for sample in custom_samples if sample["suite"] != "persian_coding"]
    persian = [sample for sample in custom_samples if sample["suite"] == "persian_coding"]
    report = {
        "model_id": model_id,
        "adapter": None,
        "limit": limit,
        "limit_note": (
            "HumanEval, MBPP, and the held-out split are the first N tasks. "
            "Custom tasks are the full local set. This is not a full-benchmark score."
        ),
        "dynamic_execution": settings["execute"],
        "sandbox": settings["sandbox"],
        "max_new_tokens": settings["max_new_tokens"],
        "tokens_per_second": None if seconds == 0 else new_tokens / seconds,
        "new_tokens": new_tokens,
        "generation_seconds": seconds,
        "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
        "vram_after_bytes": (vram_snapshot() or {}).get("allocated_bytes"),
        "suites": suites,
        "english_custom_pass_rate": _rate(english),
        "persian_custom_pass_rate": _rate(persian),
        "comparison": compare_reports({"model_id": model_id}, None),
    }
    output = root / "outputs" / "evaluation" / "base.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    report["output_path"] = str(output)
    return report


def _rate(samples: list[dict]) -> float | None:
    values = [sample["passed"] for sample in samples if isinstance(sample["passed"], bool)]
    if not values:
        return None
    return sum(1 for value in values if value) / len(values)
