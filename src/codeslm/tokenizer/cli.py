"""Train a tokenizer from local text files.

The command reads UTF-8 files on disk. It does not contact Hugging Face and it
does not read the validation split. A JSONL file contributes one document per
``content`` field. A vocabulary that would be mostly reserved padding is not
written unless ``--allow-short-corpus`` is set.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from codeslm.config.schema import TokenizerSpec, find_project_root, load_model_config
from codeslm.tokenizer.bpe import train_tokenizer
from codeslm.tokenizer.errors import TokenizerError


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train a byte-level BPE tokenizer from local files.")
    parser.add_argument("--config", type=Path, required=True, help="Model YAML whose special tokens are used.")
    parser.add_argument("--corpus", type=Path, required=True, help="A UTF-8 file, or a directory of UTF-8 files.")
    parser.add_argument("--output", type=Path, required=True, help="Directory for tokenizer.json and metadata.")
    parser.add_argument("--vocab-size", type=int, default=None, help="Override the config vocabulary size.")
    parser.add_argument("--min-frequency", type=int, default=2)
    parser.add_argument(
        "--allow-short-corpus",
        action="store_true",
        help="Write the tokenizer even when more than half of the ids are reserved padding.",
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    try:
        root = find_project_root(args.config if args.config.is_absolute() else Path.cwd())
        config_path = args.config if args.config.is_absolute() else root / args.config
        model = load_model_config(config_path)
        vocab_size = model.tokenizer.vocab_size if args.vocab_size is None else args.vocab_size
        spec = TokenizerSpec(
            type=model.tokenizer.type,
            vocab_size=vocab_size,
            add_prefix_space=model.tokenizer.add_prefix_space,
            special_tokens=dict(model.tokenizer.special_tokens),
        )
        documents = list(read_corpus(args.corpus))
        print(f"documents {len(documents):,}", flush=True)
        tokenizer = train_tokenizer(
            documents,
            spec,
            min_frequency=args.min_frequency,
            show_progress=len(documents) >= 1000,
        )
    except (TokenizerError, OSError) as exc:
        print(exc, file=sys.stderr)
        return 1
    print(
        f"trained {tokenizer.n_trained:,} tokens, reserved {tokenizer.n_reserved:,}, "
        f"vocab {tokenizer.vocab_size:,}"
    )
    if tokenizer.n_reserved * 2 > tokenizer.vocab_size and not args.allow_short_corpus:
        print(
            "Refusing to save: more than half of the vocabulary would be reserved padding. "
            "Train on a larger local corpus, or pass --allow-short-corpus for a smoke tokenizer.",
            file=sys.stderr,
        )
        return 2
    try:
        tokenizer.save(args.output, overwrite=args.overwrite)
        stats = tokenizer.length_statistics(documents)
        (args.output / "length_statistics.json").write_text(
            json.dumps(
                {
                    "documents": stats.documents,
                    "characters": stats.characters,
                    "tokens": stats.tokens,
                    "min_tokens": stats.min_tokens,
                    "max_tokens": stats.max_tokens,
                    "mean_tokens": stats.mean_tokens,
                    "median_tokens": stats.median_tokens,
                    "characters_per_token": stats.characters_per_token,
                    "validation_used": False,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    except TokenizerError as exc:
        print(exc, file=sys.stderr)
        return 1
    print(
        f"tokens {stats.tokens:,} mean {stats.mean_tokens:.1f} "
        f"chars_per_token {stats.characters_per_token:.2f}"
    )
    print(f"saved {args.output}")
    return 0


def read_corpus(path: Path) -> list[str]:
    """Load documents from a file, a directory, or a JSONL corpus."""
    if not path.exists():
        raise TokenizerError(f"corpus path does not exist: {path}")
    if _is_validation_path(path):
        raise TokenizerError(f"refusing to train on a validation path: {path}")
    files = [path] if path.is_file() else sorted(item for item in path.rglob("*") if item.is_file())
    if not files:
        raise TokenizerError(f"corpus directory is empty: {path}")
    documents: list[str] = []
    for file in files:
        if _is_validation_path(file):
            raise TokenizerError(f"refusing to train on a validation path: {file}")
        try:
            if file.suffix == ".jsonl":
                documents.extend(read_jsonl_contents(file))
            else:
                documents.append(file.read_text(encoding="utf-8"))
        except UnicodeDecodeError as exc:
            raise TokenizerError(f"{file} is not UTF-8 text") from exc
    if not documents:
        raise TokenizerError(f"corpus is empty: {path}")
    return documents


def read_jsonl_contents(path: Path) -> list[str]:
    """Read the ``content`` field from each JSONL row. Validation rows are rejected."""
    documents: list[str] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise TokenizerError(f"{path}:{line_number} is not JSON") from exc
            if not isinstance(row, dict):
                raise TokenizerError(f"{path}:{line_number} is not an object")
            role = row.get("role")
            if role in {"validation", "test", "benchmark"}:
                raise TokenizerError(f"{path}:{line_number} has role {role}")
            content = row.get("content")
            if not isinstance(content, str) or content == "":
                raise TokenizerError(f"{path}:{line_number} has no content")
            documents.append(content)
    return documents


def _is_validation_path(path: Path) -> bool:
    name = path.name.lower()
    return "clean-valid" in name or "clean_valid" in name or name.endswith("-valid.jsonl")
