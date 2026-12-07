"""Deterministic grouped splits. One group id stays in one split."""

from __future__ import annotations

import hashlib

from bistuncoder.data.schemas import Sample


def split_name(group_id: str, *, seed: int, val_ratio: float, test_ratio: float) -> str:
    if val_ratio < 0 or test_ratio < 0 or val_ratio + test_ratio >= 1:
        raise ValueError("val_ratio and test_ratio must be non-negative and sum to less than 1.")
    digest = hashlib.sha256(f"{seed}:{group_id}".encode("utf-8")).digest()
    bucket = int.from_bytes(digest[:8], "big") / 2**64
    if bucket < test_ratio:
        return "test"
    if bucket < test_ratio + val_ratio:
        return "validation"
    return "train"


def assign_splits(
    samples: list[Sample],
    *,
    seed: int,
    val_ratio: float,
    test_ratio: float,
) -> dict[str, list[Sample]]:
    grouped: dict[str, list[Sample]] = {}
    for sample in samples:
        grouped.setdefault(sample.group_id, []).append(sample)
    assigned = {"train": [], "validation": [], "test": []}
    for group_id, members in grouped.items():
        chosen = split_name(
            group_id,
            seed=seed,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
        )
        assigned[chosen].extend(members)
    for rows in assigned.values():
        rows.sort(key=lambda sample: (sample.source, sample.source_id))
    return assigned
