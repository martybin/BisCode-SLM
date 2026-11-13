"""Pull the approved CodeParrot training stream.

The validation repository is not opened. The tokenizer is not trained.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from codeslm.config.schema import find_project_root, load_data_config
from codeslm.data.stream import PullResult, pull_rows, training_source


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stream a capped permissive slice of CodeParrot train.")
    parser.add_argument("--config", type=Path, default=Path("configs/data/initial.yaml"))
    parser.add_argument("--max-kept", type=int, default=None)
    parser.add_argument("--max-scanned", type=int, default=250_000)
    parser.add_argument("--output", type=Path, default=Path("data/interim/codeparrot_clean_train.jsonl"))
    parser.add_argument("--report-dir", type=Path, default=Path("data/reports"))
    args = parser.parse_args(argv)
    root = find_project_root(args.config if args.config.is_absolute() else Path.cwd())
    config_path = args.config if args.config.is_absolute() else root / args.config
    config = load_data_config(config_path)
    source = training_source(config)
    if source.repo_id != "codeparrot/codeparrot-clean-train":
        print(f"refusing unexpected training source {source.repo_id}", file=sys.stderr)
        return 1
    max_kept = args.max_kept if args.max_kept is not None else (source.max_kept_files or 20_000)
    print(
        f"streaming {source.repo_id} split {source.split} "
        f"until {max_kept} kept files or {args.max_scanned} scanned",
        flush=True,
    )
    result = pull_rows(
        _progress(iter_train_rows(source.repo_id, source.split or "train"), max_kept),
        config,
        source,
        max_kept=max_kept,
        max_scanned=args.max_scanned,
        output_path=args.output if args.output.is_absolute() else root / args.output,
        report_dir=args.report_dir if args.report_dir.is_absolute() else root / args.report_dir,
    )
    _print_result(result)
    return 0


def iter_train_rows(repo_id: str, split: str) -> Iterator[dict[str, Any]]:
    """Stream one public training split. This is the only network call."""
    from datasets import load_dataset

    dataset = load_dataset(repo_id, split=split, streaming=True)
    for row in dataset:
        yield dict(row)


def _progress(rows: Iterator[dict[str, Any]], max_kept: int) -> Iterator[dict[str, Any]]:
    scanned = 0
    for row in rows:
        scanned += 1
        if scanned == 1 or scanned % 2000 == 0:
            print(f"scanned {scanned}", flush=True)
        yield row
        if scanned >= max_kept * 20:
            # The pull function also enforces max_scanned. This bound avoids a
            # progress loop that outlives the caller's cap by a huge margin.
            return


def _print_result(result: PullResult) -> None:
    print(f"scanned {result.scanned}")
    print(f"kept {result.kept}")
    print(f"stop_reason {result.stop_reason}")
    print(f"characters_kept {result.characters_kept}")
    print(f"repositories_kept {result.repositories_kept}")
    print(f"output {result.output_path}")
    print(f"reports {result.report_dir}")
    print("validation_downloaded false")
    print("tokenizer_trained false")
