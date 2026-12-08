"""Checkpoint metadata stored beside Trainer outputs.

The base model weights are not copied. Adapter checkpoints stay in their own
directory.
"""

from __future__ import annotations

import json
from pathlib import Path


def write_run_metadata(path: Path, metadata: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


def latest_checkpoint(output_dir: Path) -> Path | None:
    if not output_dir.is_dir():
        return None
    checkpoints = []
    for child in output_dir.iterdir():
        if not child.is_dir() or not child.name.startswith("checkpoint-"):
            continue
        suffix = child.name.removeprefix("checkpoint-")
        if suffix.isdigit():
            checkpoints.append((int(suffix), child))
    if not checkpoints:
        return None
    checkpoints.sort()
    return checkpoints[-1][1]
