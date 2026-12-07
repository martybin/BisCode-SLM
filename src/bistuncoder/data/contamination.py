"""Detect overlap with held-out HumanEval and MBPP text."""

from __future__ import annotations

import re
from pathlib import Path

import pyarrow.parquet as pq

_WORD_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]+")
_NGRAM = 13


def word_ngrams(text: str, n: int = _NGRAM) -> set[str]:
    words = _WORD_RE.findall(text.lower())
    if len(words) < n:
        return set()
    return {" ".join(words[index : index + n]) for index in range(len(words) - n + 1)}


class ContaminationIndex:
    def __init__(self, texts: list[str]):
        self.grams: set[str] = set()
        for text in texts:
            self.grams.update(word_ngrams(text))

    def matches(self, text: str) -> bool:
        if not self.grams:
            return False
        return bool(word_ngrams(text) & self.grams)


def _parquet_texts(path: Path) -> list[str]:
    schema_names = set(pq.read_schema(path).names)
    columns = [
        name
        for name in ("prompt", "canonical_solution", "test", "code", "entry_point")
        if name in schema_names
    ]
    if not columns:
        return []
    file = pq.ParquetFile(path)
    texts: list[str] = []
    for batch in file.iter_batches(batch_size=256, columns=columns):
        for row in batch.to_pylist():
            for value in row.values():
                if isinstance(value, str) and value.strip():
                    texts.append(value)
    return texts


def load_benchmark_texts(project_root: Path) -> list[str]:
    """Read local evaluation parquet files. This does not execute their code."""
    roots = [
        project_root / "datasets" / "evaluation" / "humaneval",
        project_root / "datasets" / "evaluation" / "mbpp",
    ]
    texts: list[str] = []
    for root in roots:
        if not root.is_dir():
            continue
        for path in sorted(root.rglob("*.parquet")):
            texts.extend(_parquet_texts(path))
    return texts
