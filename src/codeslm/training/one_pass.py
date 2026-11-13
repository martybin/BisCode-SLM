"""One pass of the 168M model over the local CodeParrot training file.

This entry point is the approved experimental run. It reads the kept training
JSONL and the 32k tokenizer. It does not open the validation split and it does
not download data.
"""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import sys
from pathlib import Path

import torch
import yaml

from codeslm.config.schema import find_project_root, load_model_config
from codeslm.models import CodeModel
from codeslm.tokenizer.bpe import CodeTokenizer
from codeslm.tokenizer.cli import _is_validation_path
from codeslm.training.corpus import iterate_batches, pack_jsonl
from codeslm.training.errors import TrainingError
from codeslm.training.trainer import TrainSettings, Trainer


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="One local GPU pass over the kept CodeParrot training file.")
    parser.add_argument("--config", type=Path, default=Path("configs/training/base_one_pass.yaml"))
    parser.add_argument("--limit-documents", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--device", choices=("cuda", "cpu"), default=None)
    args = parser.parse_args(argv)
    try:
        result = run_one_pass(
            args.config,
            limit_documents=args.limit_documents,
            max_steps=args.max_steps,
            device=args.device,
        )
    except (TrainingError, OSError, ValueError, RuntimeError) as exc:
        print(exc, file=sys.stderr)
        return 1
    print(f"finished steps {result.steps} tokens {result.tokens} loss {result.last_loss:.4f}")
    return 0


def run_one_pass(
    config_path: Path,
    *,
    project_root: Path | None = None,
    limit_documents: int | None = None,
    max_steps: int | None = None,
    device: str | None = None,
):
    root = project_root or find_project_root(config_path if config_path.is_absolute() else Path.cwd())
    config_file = config_path if config_path.is_absolute() else root / config_path
    experiment = yaml.safe_load(config_file.read_text(encoding="utf-8"))
    corpus = root / experiment["corpus"]
    if _is_validation_path(corpus):
        raise TrainingError(f"refusing to train on a validation path: {corpus}")
    tokenizer = CodeTokenizer.load(root / experiment["tokenizer_dir"])
    model_config = load_model_config(root / experiment["model_config"])
    if model_config.model.vocab_size != tokenizer.vocab_size:
        raise TrainingError(
            f"model vocab {model_config.model.vocab_size} does not match tokenizer {tokenizer.vocab_size}"
        )
    if model_config.model.max_seq_len < int(experiment["seq_len"]):
        raise TrainingError("seq_len is longer than the model context")
    print(f"packing {corpus.name}", flush=True)
    packed = pack_jsonl(
        corpus,
        tokenizer,
        seq_len=int(experiment["seq_len"]),
        limit_documents=limit_documents,
    )
    micro = int(experiment["micro_batch_size"])
    accum = int(experiment["gradient_accumulation_steps"])
    sequences = packed["input_ids"].shape[0]
    usable = sequences - (sequences % (micro * accum))
    if usable < micro * accum:
        raise TrainingError(
            f"only {sequences} packed rows, need at least {micro * accum} for one optimizer step"
        )
    total_steps = usable // (micro * accum)
    if max_steps is not None:
        total_steps = min(total_steps, max_steps)
    selected = torch.device(device or experiment.get("device", "cuda"))
    if selected.type == "cuda" and not torch.cuda.is_available():
        raise TrainingError("CUDA was requested but is not available")
    checkpoint_dir = root / experiment["checkpoint_dir"]
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    log_dir = root / experiment["log_dir"]
    settings = TrainSettings(
        learning_rate=float(experiment["learning_rate"]),
        weight_decay=float(experiment["weight_decay"]),
        betas=(float(experiment["betas"][0]), float(experiment["betas"][1])),
        eps=float(experiment["eps"]),
        grad_clip_norm=float(experiment["grad_clip_norm"]),
        warmup_steps=int(experiment["warmup_steps"]),
        min_lr_ratio=float(experiment["min_lr_ratio"]),
        total_steps=usable // (micro * accum),
        gradient_accumulation_steps=accum,
        precision=str(experiment["precision"]),
        seed=int(experiment["seed"]),
        gradient_checkpointing=bool(experiment["gradient_checkpointing"]),
        log_every_steps=1,
        eval_every_steps=0,
        keep_last=int(experiment["keep_last"]),
    )
    model = CodeModel.from_config(model_config)
    trainer = Trainer(
        model,
        settings,
        device=selected,
        log_dir=log_dir,
        checkpoint_dir=checkpoint_dir,
    )
    start_step = _resume(trainer, checkpoint_dir)
    remaining = total_steps - start_step
    if remaining < 1:
        print(f"checkpoint already has {start_step} steps; nothing left in this pass", flush=True)
        return trainer.fit(iter(()), max_steps=1) if False else _already_done(trainer)
    start_row = start_step * micro * accum
    batches = iterate_batches(packed, micro_batch_size=micro, start_row=start_row)
    tokens = int((packed["labels"][:usable] != -100).sum().item())
    print(
        f"device {selected.type} parameters {model.num_parameters():,} "
        f"rows {usable} steps {total_steps} resume {start_step} scored_tokens {tokens}",
        flush=True,
    )
    return trainer.fit(
        batches,
        max_steps=remaining,
        checkpoint_every=int(experiment["save_every_steps"]),
    )


def _resume(trainer: Trainer, checkpoint_dir: Path) -> int:
    checkpoints = sorted(checkpoint_dir.glob("step_*.pt"))
    if not checkpoints:
        return 0
    latest = checkpoints[-1]
    print(f"resuming {latest.name}", flush=True)
    trainer.load_checkpoint(latest)
    return trainer.completed_steps


def _already_done(trainer: Trainer):
    from codeslm.training.trainer import FitResult

    return FitResult(steps=trainer.completed_steps, tokens=trainer.tokens_seen, last_loss=float("nan"))
