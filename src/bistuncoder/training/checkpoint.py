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


def profile_for_resume(project_root: Path) -> str:
    """Return the only profile that already has a checkpoint."""
    base = project_root / "checkpoints"
    found = []
    if base.is_dir():
        for child in sorted(base.iterdir()):
            if child.is_dir() and latest_checkpoint(child) is not None:
                found.append(child.name)
    if len(found) == 1:
        return found[0]
    if not found:
        raise FileNotFoundError("No checkpoint to resume.")
    raise FileNotFoundError(
        "More than one profile has a checkpoint: "
        + ", ".join(found)
        + ". Pass --profile."
    )


def checkpoint_global_step(checkpoint: Path) -> int:
    state_path = checkpoint / "trainer_state.json"
    if not state_path.is_file():
        raise FileNotFoundError(f"{checkpoint} has no trainer_state.json.")
    state = json.loads(state_path.read_text(encoding="utf-8"))
    return int(state["global_step"])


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
