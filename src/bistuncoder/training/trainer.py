"""QLoRA supervised fine-tuning with TRL and PEFT.

Unsloth is not used: the installed release would replace torch 2.15.0+cu132.
Loss is computed on assistant tokens only. Packing stays off.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import torch
import yaml
from datasets import Dataset
from transformers import EarlyStoppingCallback
from trl import SFTConfig, SFTTrainer

from bistuncoder.models.loader import load_pretrained_model
from bistuncoder.models.lora import attach_lora, lora_profile
from bistuncoder.models.registry import project_selection
from bistuncoder.training.callbacks import MetricsCallback
from bistuncoder.training.checkpoint import (
    checkpoint_global_step,
    latest_checkpoint,
    write_run_metadata,
)
from bistuncoder.training.collator import fits_without_truncating_assistant
from bistuncoder.utils.hardware import find_project_root, resolve_precision_flags
from bistuncoder.utils.seed import set_seed


class TrainingRefused(RuntimeError):
    """The run was not started, or it stopped without an optimizer update."""


def load_training_config(project_root: Path) -> dict:
    path = project_root / "configs" / "training.yaml"
    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict) or "training" not in loaded or "profiles" not in loaded:
        raise TrainingRefused(f"{path} is missing training settings or profiles.")
    return loaded


def resolve_profile(project_root: Path, profile_name: str) -> dict:
    loaded = load_training_config(project_root)
    if profile_name not in loaded["profiles"]:
        known = ", ".join(sorted(loaded["profiles"]))
        raise TrainingRefused(f"Unknown training profile {profile_name!r}. Known profiles: {known}.")
    merged = dict(loaded["training"])
    merged.update(loaded["profiles"][profile_name])
    merged["name"] = profile_name
    merged["packing"] = False
    flags = resolve_precision_flags(
        merged["bf16"],
        merged["fp16"],
        bf16_supported=bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported()),
        fp16_supported=bool(torch.cuda.is_available()),
    )
    if flags["bf16"] and flags["fp16"]:
        raise TrainingRefused("bf16 and fp16 cannot both be enabled.")
    merged["bf16"] = flags["bf16"]
    merged["fp16"] = flags["fp16"]
    return merged


def training_schedule(settings: dict, train_rows: int) -> dict:
    """Optimizer updates after gradient accumulation.

    A positive max_steps replaces the epoch count. Warmup is a fraction of
    the updates that will actually run.
    """
    max_steps = settings.get("max_steps")
    max_steps = int(max_steps) if max_steps else -1
    eval_steps = int(settings["eval_steps"])
    save_steps = int(settings["save_steps"])
    if max_steps > 0:
        eval_steps = min(eval_steps, max_steps)
        save_steps = min(save_steps, max_steps)
    batch = int(settings["per_device_train_batch_size"])
    accumulation = int(settings["gradient_accumulation_steps"])
    if batch < 1 or accumulation < 1:
        raise TrainingRefused("Batch size and gradient accumulation must be at least 1.")
    if train_rows < 1:
        raise TrainingRefused("No training samples fit the sequence length. Nothing was updated.")
    updates_per_epoch = max(1, math.ceil(train_rows / (batch * accumulation)))
    planned_updates = (
        max_steps if max_steps > 0 else int(updates_per_epoch * float(settings["num_train_epochs"]))
    )
    return {
        "max_steps": max_steps,
        "eval_steps": eval_steps,
        "save_steps": save_steps,
        "gradient_accumulation_steps": accumulation,
        "updates_per_epoch": updates_per_epoch,
        "planned_updates": planned_updates,
        "warmup_steps": int(planned_updates * float(settings["warmup_ratio"])),
    }


def refuse_measured_oom(project_root: Path, seq_length: int, lora_name: str = "default") -> None:
    path = project_root / "outputs" / "benchmarks" / f"memory-{lora_name}.json"
    if not path.is_file():
        return
    report = json.loads(path.read_text(encoding="utf-8"))
    for row in report.get("candidates", []):
        if int(row["seq_length"]) == int(seq_length) and row.get("status") == "oom":
            raise TrainingRefused(
                f"Sequence length {seq_length} ran out of memory in the measured sweep "
                f"({path.name}). The model was not changed and training was not started. "
                "Use a profile whose max_seq_length finished, currently 512."
            )


def _read_messages(path: Path) -> list[dict]:
    rows = []
    if not path.is_file():
        raise TrainingRefused(
            f"Missing prepared split {path}. Run `bistuncoder data prepare --profile starter` first."
        )
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        messages = record.get("messages")
        if isinstance(messages, list):
            rows.append({"messages": messages, "source_id": record.get("provenance", {}).get("source_id", "")})
    return rows


def select_rows(rows: list[dict], tokenizer, max_length: int, limit: int | None) -> tuple[list[dict], int]:
    kept = []
    dropped = 0
    for row in rows:
        try:
            fits = fits_without_truncating_assistant(tokenizer, row["messages"], max_length)
        except ValueError:
            dropped += 1
            continue
        if not fits:
            dropped += 1
            continue
        kept.append(row)
        if limit is not None and len(kept) >= limit:
            break
    return kept, dropped


def dataset_fingerprint(rows: list[dict]) -> str:
    digest = hashlib.sha256()
    for row in rows:
        digest.update(json.dumps(row["messages"], ensure_ascii=False, sort_keys=True).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def _prepared_split(project_root: Path, profile_name: str, split: str) -> Path:
    direct = project_root / "datasets" / "processed" / profile_name / f"{split}.jsonl"
    if direct.is_file():
        return direct
    fallback = project_root / "datasets" / "processed" / "starter" / f"{split}.jsonl"
    return fallback


def train(
    project_root: Path | None = None,
    profile_name: str = "smoke",
    resume: str | None = None,
    lora_name: str = "default",
    max_steps_override: int | None = None,
) -> dict:
    root = project_root or find_project_root()
    if not torch.cuda.is_available():
        raise TrainingRefused("CUDA is not available, so QLoRA training cannot start.")
    settings = resolve_profile(root, profile_name)
    if max_steps_override is not None:
        if max_steps_override < 1:
            raise TrainingRefused("--max-steps must be a positive number.")
        settings["max_steps"] = max_steps_override
    seq_length = int(settings["max_seq_length"])
    refuse_measured_oom(root, seq_length, lora_name)
    set_seed(int(settings["seed"]))

    output_dir = root / "checkpoints" / profile_name
    output_dir.mkdir(parents=True, exist_ok=True)
    resume_path = None
    if resume:
        if resume != "latest":
            resume_path = Path(resume)
            if not resume_path.is_absolute():
                resume_path = root / resume_path
        else:
            resume_path = latest_checkpoint(output_dir)
        if resume_path is None or not Path(resume_path).is_dir():
            raise TrainingRefused(f"No checkpoint to resume for profile {profile_name}.")
        resume_path = Path(resume_path)
    elif latest_checkpoint(output_dir) is not None:
        raise TrainingRefused(
            f"Checkpoints already exist in {output_dir}. "
            "Pass --resume latest to continue that run. A new run was not started."
        )
    resumed_from_step = None
    if resume_path is not None:
        resumed_from_step = checkpoint_global_step(resume_path)
        planned_cap = int(settings["max_steps"]) if settings.get("max_steps") else -1
        if planned_cap > 0 and resumed_from_step >= planned_cap:
            raise TrainingRefused(
                f"Checkpoint {resume_path.name} is already at step {resumed_from_step}, "
                f"and this run stops at step {planned_cap}. "
                "No further optimizer update was made."
            )

    print(f"Loading the 4-bit model and {lora_name} LoRA for profile {profile_name}.", flush=True)
    loaded = load_pretrained_model(root, generate_tokens=0)
    model_id = loaded["report"]["model_id"]
    tokenizer = loaded["tokenizer"]
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = attach_lora(loaded["model"], lora_profile(root, lora_name))
    model.config.use_cache = False

    max_samples = settings.get("max_samples")
    train_rows, train_dropped = select_rows(
        _read_messages(_prepared_split(root, profile_name, "train")),
        tokenizer,
        seq_length,
        None if max_samples is None else int(max_samples),
    )
    eval_limit = 16 if profile_name == "smoke" else None
    eval_rows, eval_dropped = select_rows(
        _read_messages(_prepared_split(root, profile_name, "validation")),
        tokenizer,
        seq_length,
        eval_limit,
    )
    if not train_rows:
        raise TrainingRefused("No training samples fit the sequence length. Nothing was updated.")
    fingerprint = dataset_fingerprint(train_rows)
    if resume_path is not None:
        previous_meta = output_dir / "training_meta.json"
        if previous_meta.is_file():
            previous = json.loads(previous_meta.read_text(encoding="utf-8"))
            previous_fingerprint = previous.get("dataset_fingerprint")
            if previous_fingerprint and previous_fingerprint != fingerprint:
                raise TrainingRefused(
                    "The prepared dataset no longer matches the checkpoint fingerprint. "
                    "Resume was not started."
                )
    selection = project_selection(root)
    metadata = {
        "model_id": model_id,
        "checkpoint_repo": selection.checkpoint_repo,
        "checkpoint_revision": selection.checkpoint_revision,
        "profile": profile_name,
        "lora_profile": lora_name,
        "max_seq_length": seq_length,
        "train_samples": len(train_rows),
        "eval_samples": len(eval_rows),
        "train_dropped_for_length": train_dropped,
        "eval_dropped_for_length": eval_dropped,
        "dataset_fingerprint": fingerprint,
        "bf16": settings["bf16"],
        "fp16": settings["fp16"],
        "packing": False,
        "assistant_only_loss": True,
        "backend": "transformers+peft+trl",
        "unsloth": False,
    }
    write_run_metadata(output_dir / "training_meta.json", metadata)

    schedule = training_schedule(settings, len(train_rows))
    max_steps = schedule["max_steps"]
    eval_steps = schedule["eval_steps"]
    save_steps = schedule["save_steps"]
    warmup_steps = schedule["warmup_steps"]
    has_eval = bool(eval_rows)

    log_dir = root / "logs" / profile_name
    metrics = MetricsCallback(log_dir / "metrics.jsonl", log_dir / "metrics.csv")
    args = SFTConfig(
        output_dir=str(output_dir),
        per_device_train_batch_size=int(settings["per_device_train_batch_size"]),
        per_device_eval_batch_size=int(settings["per_device_eval_batch_size"]),
        gradient_accumulation_steps=int(settings["gradient_accumulation_steps"]),
        learning_rate=float(settings["learning_rate"]),
        num_train_epochs=float(settings["num_train_epochs"]),
        max_steps=max_steps,
        warmup_steps=warmup_steps,
        weight_decay=float(settings["weight_decay"]),
        max_grad_norm=float(settings["max_grad_norm"]),
        optim=str(settings["optim"]),
        lr_scheduler_type=str(settings["lr_scheduler_type"]),
        bf16=bool(settings["bf16"]),
        fp16=bool(settings["fp16"]),
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=int(settings["logging_steps"]),
        eval_strategy="steps",
        eval_steps=eval_steps,
        save_strategy="steps",
        save_steps=save_steps,
        save_total_limit=int(settings["save_total_limit"]),
        load_best_model_at_end=has_eval,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        seed=int(settings["seed"]),
        data_seed=int(settings["seed"]),
        packing=False,
        max_length=seq_length,
        assistant_only_loss=True,
        completion_only_loss=False,
        dataset_num_proc=1,
        report_to=["tensorboard"],
        remove_unused_columns=False,
        dataloader_num_workers=0,
    )
    trainer = SFTTrainer(
        model=model,
        args=args,
        train_dataset=Dataset.from_list([{"messages": row["messages"]} for row in train_rows]),
        eval_dataset=Dataset.from_list([{"messages": row["messages"]} for row in eval_rows]) if has_eval else None,
        processing_class=tokenizer,
        callbacks=[metrics, EarlyStoppingCallback(early_stopping_patience=3)],
    )
    print(
        f"Training {len(train_rows)} samples at length {seq_length}. "
        f"Dropped {train_dropped} that would truncate the assistant response. "
        f"bf16={settings['bf16']} fp16={settings['fp16']}.",
        flush=True,
    )
    try:
        result = trainer.train(resume_from_checkpoint=str(resume_path) if resume_path else None)
    except KeyboardInterrupt:
        trainer._save_checkpoint(trainer.model, trial=None)
        raise TrainingRefused(
            "Training was interrupted after saving a checkpoint. "
            "Resume with `bistuncoder train --resume latest`."
        ) from None
    except torch.cuda.OutOfMemoryError as exc:
        raise TrainingRefused(
            "CUDA ran out of memory during a training step. "
            "The optimizer update was not completed and the run stopped. "
            f"The model id is still {model_id}."
        ) from exc
    adapter_dir = root / "adapters" / profile_name
    adapter_dir.mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)
    write_run_metadata(adapter_dir / "training_meta.json", metadata)
    summary = {
        "profile": profile_name,
        "model_id": model_id,
        "train_samples": len(train_rows),
        "eval_samples": len(eval_rows),
        "train_dropped_for_length": train_dropped,
        "resumed_from_step": resumed_from_step,
        "global_step": int(trainer.state.global_step),
        "best_model_checkpoint": getattr(trainer.state, "best_model_checkpoint", None),
        "train_loss": float(result.training_loss),
        "adapter_dir": str(adapter_dir),
        "checkpoint_dir": str(output_dir),
        "dataset_fingerprint": fingerprint,
        "metrics": {key: float(value) for key, value in result.metrics.items() if isinstance(value, (int, float))},
    }
    write_run_metadata(root / "outputs" / profile_name / "train_summary.json", summary)
    return summary
