"""Validate prepared JSONL and report split leakage."""

from __future__ import annotations

import json
from pathlib import Path

from bistuncoder.data.schemas import validate_record

SPLITS = ("train", "validation", "test")


def iter_jsonl(path: Path):
    with path.open("rb") as handle:
        for line_number, raw in enumerate(handle, start=1):
            if not raw.strip():
                continue
            try:
                text = raw.decode("utf-8")
            except UnicodeDecodeError:
                yield line_number, None, "decode_error"
                continue
            try:
                yield line_number, json.loads(text), None
            except json.JSONDecodeError:
                yield line_number, None, "invalid_json"


def processed_dir(project_root: Path, profile: str) -> Path:
    return project_root / "datasets" / "processed" / profile


def validate_processed(project_root: Path, profile: str) -> dict:
    directory = processed_dir(project_root, profile)
    errors: list[str] = []
    counts = {}
    groups: dict[str, str] = {}
    if not directory.is_dir():
        return {
            "ok": False,
            "profile": profile,
            "errors": [f"Missing prepared directory {directory}"],
            "counts": {},
        }
    for split in SPLITS:
        path = directory / f"{split}.jsonl"
        if not path.is_file():
            errors.append(f"Missing {path.name}")
            counts[split] = 0
            continue
        count = 0
        for line_number, record, read_error in iter_jsonl(path):
            count += 1
            if read_error:
                errors.append(f"{split}:{line_number}: {read_error}")
                continue
            record_errors = validate_record(record)
            for error in record_errors:
                errors.append(f"{split}:{line_number}: {error}")
            if isinstance(record, dict):
                group_id = (record.get("provenance") or {}).get("group_id")
                if group_id:
                    previous = groups.get(group_id)
                    if previous is not None and previous != split:
                        errors.append(
                            f"{split}:{line_number}: group {group_id} also appears in {previous}"
                        )
                    groups[group_id] = split
        counts[split] = count
    return {
        "ok": not errors,
        "profile": profile,
        "counts": counts,
        "errors": errors[:50],
        "error_count": len(errors),
    }
