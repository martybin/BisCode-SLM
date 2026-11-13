"""CPU smoke that connects the local pipeline.

The records are synthetic. Nothing is downloaded and the model stays on CPU.
One optimizer step is not a pretraining run. Random generation is not expected
to be valid Python; the execution check uses the function that survived filtering.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import torch
import yaml

from codeslm.config.schema import ModelArch, TokenizerSpec, load_data_config, load_model_config
from codeslm.config.sizing import count_parameters
from codeslm.data import CodeRecord, pack_texts, run_pipeline
from codeslm.evaluation import FunctionCase, FunctionTest, check_syntax, execute_functions, perplexity
from codeslm.inference import generate, load_model
from codeslm.models import CodeModel
from codeslm.tokenizer import train_tokenizer
from codeslm.training import Batch, TrainSettings, Trainer
from codeslm.training.trainer import CHECKPOINT_FORMAT

ADD_SOURCE = '''def add(left, right):
    """Return the sum of two numbers."""
    if left is None or right is None:
        raise ValueError("numbers are required")
    return left + right
'''

MUL_SOURCE = '''def mul(left, right):
    """Return the product of two numbers."""
    if left is None or right is None:
        raise ValueError("numbers are required")
    return left * right
'''


@dataclass(frozen=True)
class SmokeResult:
    train_kept: int
    validation_kept: int
    excluded: int
    loss: float
    perplexity: float
    generated_tokens: int
    generated_syntax_ok: bool
    execution_status: str
    checkpoint: Path


def run_cpu_smoke(directory: Path, project_root: Path | None = None) -> SmokeResult:
    """Filter, tokenize, take one CPU step, reload, generate, and execute."""
    directory.mkdir(parents=True, exist_ok=True)
    root = project_root or _project_root()
    data_config = load_data_config(root / "configs/data/initial.yaml")
    if data_config.download_enabled:
        raise RuntimeError("smoke refuses to run when download_enabled is true")
    data_config = replace(data_config, min_chars=40, max_chars=20_000, max_files_per_repo=10)
    pipeline = run_pipeline(
        _train_records(),
        data_config,
        validation_records=_validation_records(),
        output_dir=directory / "reports",
        seed=1234,
    )
    if [record.path for record in pipeline.train] != ["add.py"]:
        raise RuntimeError("smoke filter did not keep only the permissive training file")
    if [record.path for record in pipeline.validation] != ["mul.py"]:
        raise RuntimeError("smoke filter did not keep the validation file")
    tokenizer = train_tokenizer(
        [record.content for record in pipeline.train],
        _tokenizer_spec(root),
        min_frequency=1,
    )
    tokenizer.save(directory / "tokenizer")
    model = _model()
    train_batch = _packed_batch(pipeline.train[0].content, tokenizer)
    before = model.embed.weight.detach().clone()
    trainer = Trainer(
        model,
        _train_settings(),
        device=torch.device("cpu"),
        checkpoint_dir=directory / "checkpoints",
    )
    fit = trainer.fit(iter([train_batch]), max_steps=1)
    if not torch.isfinite(torch.tensor(fit.last_loss)):
        raise RuntimeError("smoke training loss was not finite")
    if torch.equal(model.embed.weight, before):
        raise RuntimeError("smoke training step did not change the weights")
    checkpoint = directory / "checkpoints" / "step_00000001.pt"
    trainer.save_checkpoint(checkpoint)
    config_path = _write_model_config(directory / "model.yaml", root)
    loaded = load_model(config_path, checkpoint, torch.device("cpu"))
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if payload.get("format") != CHECKPOINT_FORMAT:
        raise RuntimeError("smoke checkpoint has the wrong format")
    heldout = perplexity(
        loaded,
        [_packed_batch(pipeline.validation[0].content, tokenizer)],
        device=torch.device("cpu"),
    )
    if heldout.tokens < 1 or heldout.perplexity != heldout.perplexity:
        raise RuntimeError("smoke perplexity was not finite")
    completion = generate(loaded, tokenizer, "def ", max_new_tokens=4, temperature=0.0)
    syntax = check_syntax(completion.text or "pass\n")
    execution = execute_functions(
        (
            FunctionCase(
                name="add",
                source=pipeline.train[0].content,
                function="add",
                tests=(FunctionTest((1, 2), 3), FunctionTest((2, 2), 4)),
            ),
        ),
        timeout=2.0,
    )
    return SmokeResult(
        train_kept=len(pipeline.train),
        validation_kept=len(pipeline.validation),
        excluded=sum(decision.disposition != "keep" for decision in pipeline.decisions),
        loss=fit.last_loss,
        perplexity=heldout.perplexity,
        generated_tokens=len(completion.token_ids),
        generated_syntax_ok=syntax.ok if completion.text else False,
        execution_status=execution.results[0].status,
        checkpoint=checkpoint,
    )


def _train_records() -> list[CodeRecord]:
    secret = ADD_SOURCE + "\npassword = 'correct-horse-battery'\n"
    return [
        _record("add.py", ADD_SOURCE, "mit", "ada/train"),
        _record("add_copy.py", ADD_SOURCE, "mit", "ada/train"),
        _record("gpl.py", ADD_SOURCE.replace("add", "gpl_add", 1), "gpl-3.0", "ada/gpl"),
        _record("keys.py", secret, "mit", "ada/secret"),
    ]


def _validation_records() -> list[CodeRecord]:
    return [_record("mul.py", MUL_SOURCE, "mit", "ada/valid")]


def _record(path: str, content: str, license_name: str, repo: str) -> CodeRecord:
    return CodeRecord(
        source_id="synthetic",
        repo_name=repo,
        path=path,
        content=content,
        license=license_name,
        language="python",
    )


def _tokenizer_spec(root: Path) -> TokenizerSpec:
    shipped = load_model_config(root / "configs/model/smoke.yaml").tokenizer
    return TokenizerSpec(
        type=shipped.type,
        vocab_size=300,
        add_prefix_space=False,
        special_tokens=dict(shipped.special_tokens),
    )


def _model() -> CodeModel:
    return CodeModel(_architecture())


def _architecture() -> ModelArch:
    return ModelArch(
        architecture="decoder_only",
        vocab_size=300,
        d_model=32,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        intermediate_size=64,
        max_seq_len=64,
        rope_theta=10_000.0,
        rms_norm_eps=1e-6,
        tie_embeddings=True,
        bias=False,
        dropout=0.0,
        init_std=0.02,
    )


def _train_settings() -> TrainSettings:
    return TrainSettings(
        learning_rate=1e-3,
        weight_decay=0.1,
        betas=(0.9, 0.95),
        eps=1e-8,
        grad_clip_norm=1.0,
        warmup_steps=0,
        min_lr_ratio=0.1,
        total_steps=1,
        gradient_accumulation_steps=1,
        precision="fp32",
        seed=1234,
        gradient_checkpointing=False,
        log_every_steps=1,
        eval_every_steps=0,
        keep_last=1,
        early_stopping=False,
    )


def _packed_batch(text: str, tokenizer) -> Batch:
    row = pack_texts([text], tokenizer, seq_len=32)[0]
    return Batch(
        input_ids=torch.tensor([row.input_ids], dtype=torch.long),
        labels=torch.tensor([row.labels], dtype=torch.long),
        attention_mask=torch.tensor([row.attention_mask], dtype=torch.long),
        position_ids=torch.tensor([row.position_ids], dtype=torch.long),
        block_ids=torch.tensor([row.block_ids], dtype=torch.long),
    )


def _write_model_config(path: Path, root: Path) -> Path:
    architecture = _architecture()
    count = count_parameters(
        vocab_size=architecture.vocab_size,
        d_model=architecture.d_model,
        n_layers=architecture.n_layers,
        n_heads=architecture.n_heads,
        n_kv_heads=architecture.n_kv_heads,
        intermediate_size=architecture.intermediate_size,
        tie_embeddings=True,
        bias=False,
    )
    shipped = load_model_config(root / "configs/model/smoke.yaml").tokenizer
    document = {
        "schema_version": 1,
        "name": "codeslm-cpu-smoke",
        "model": {
            "architecture": architecture.architecture,
            "vocab_size": architecture.vocab_size,
            "d_model": architecture.d_model,
            "n_layers": architecture.n_layers,
            "n_heads": architecture.n_heads,
            "n_kv_heads": architecture.n_kv_heads,
            "intermediate_size": architecture.intermediate_size,
            "max_seq_len": architecture.max_seq_len,
            "rope_theta": architecture.rope_theta,
            "rms_norm_eps": architecture.rms_norm_eps,
            "tie_embeddings": architecture.tie_embeddings,
            "bias": architecture.bias,
            "dropout": architecture.dropout,
            "init_std": architecture.init_std,
        },
        "tokenizer": {
            "type": shipped.type,
            "vocab_size": 300,
            "add_prefix_space": False,
            "special_tokens": dict(shipped.special_tokens),
        },
        "parameter_count": count,
    }
    path.write_text(yaml.safe_dump(document), encoding="utf-8")
    return path


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]
