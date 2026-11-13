"""The one-pass runner on a tiny CPU corpus. The 168M GPU run is not started here."""

import json
from pathlib import Path

import yaml

from codeslm.config.schema import TokenizerSpec, load_model_config
from codeslm.config.sizing import count_parameters
from codeslm.tokenizer import train_tokenizer
from codeslm.training.one_pass import run_one_pass

ROOT = Path(__file__).resolve().parents[1]

TEXT = '''def add(left, right):
    """Return the sum of two numbers."""
    return left + right
'''


def test_one_pass_trains_a_tiny_cpu_model_and_refuses_validation(tmp_path: Path) -> None:
    corpus = tmp_path / "train.jsonl"
    corpus.write_text(
        "\n".join(json.dumps({"content": TEXT + f"\nvalue = {index}\n"}) for index in range(4)) + "\n",
        encoding="utf-8",
    )
    tokenizer_dir = tmp_path / "tokenizer"
    train_tokenizer([TEXT, "alpha beta gamma\n"], _spec(), min_frequency=1).save(tokenizer_dir)
    model_config = _write_model_config(tmp_path / "model.yaml")
    experiment = tmp_path / "experiment.yaml"
    experiment.write_text(
        yaml.safe_dump(
            {
                "model_config": str(model_config.relative_to(tmp_path)),
                "tokenizer_dir": "tokenizer",
                "corpus": "train.jsonl",
                "seq_len": 16,
                "micro_batch_size": 1,
                "gradient_accumulation_steps": 1,
                "learning_rate": 1.0e-3,
                "warmup_steps": 0,
                "min_lr_ratio": 0.1,
                "weight_decay": 0.0,
                "betas": [0.9, 0.95],
                "eps": 1.0e-8,
                "grad_clip_norm": 1.0,
                "precision": "fp32",
                "device": "cpu",
                "seed": 1,
                "gradient_checkpointing": False,
                "save_every_steps": 1,
                "keep_last": 1,
                "checkpoint_dir": "checkpoints",
                "log_dir": "logs",
            }
        ),
        encoding="utf-8",
    )
    result = run_one_pass(experiment, project_root=tmp_path, device="cpu", max_steps=1)
    assert result.steps == 1
    assert result.tokens > 0
    assert any((tmp_path / "checkpoints").glob("step_*.pt"))
    heldout = tmp_path / "codeparrot-clean-valid.jsonl"
    heldout.write_text(json.dumps({"content": TEXT}) + "\n", encoding="utf-8")
    experiment.write_text(
        experiment.read_text(encoding="utf-8").replace("train.jsonl", "codeparrot-clean-valid.jsonl"),
        encoding="utf-8",
    )
    try:
        run_one_pass(experiment, project_root=tmp_path, device="cpu", max_steps=1)
    except Exception as exc:
        assert "validation" in str(exc).lower()
    else:
        raise AssertionError("validation corpus must be refused")


def _spec() -> TokenizerSpec:
    shipped = load_model_config(ROOT / "configs/model/smoke.yaml").tokenizer
    return TokenizerSpec(
        type=shipped.type,
        vocab_size=300,
        add_prefix_space=False,
        special_tokens=dict(shipped.special_tokens),
    )


def _write_model_config(path: Path) -> Path:
    count = count_parameters(
        vocab_size=300,
        d_model=32,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        intermediate_size=64,
        tie_embeddings=True,
        bias=False,
    )
    path.write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "name": "one-pass-test",
                "model": {
                    "architecture": "decoder_only",
                    "vocab_size": 300,
                    "d_model": 32,
                    "n_layers": 2,
                    "n_heads": 4,
                    "n_kv_heads": 2,
                    "intermediate_size": 64,
                    "max_seq_len": 32,
                    "rope_theta": 10000.0,
                    "rms_norm_eps": 1.0e-6,
                    "tie_embeddings": True,
                    "bias": False,
                    "dropout": 0.0,
                    "init_std": 0.02,
                },
                "tokenizer": {
                    "type": "byte_level_bpe",
                    "vocab_size": 300,
                    "add_prefix_space": False,
                    "special_tokens": dict(_spec().special_tokens),
                },
                "parameter_count": count,
            }
        ),
        encoding="utf-8",
    )
    return path
