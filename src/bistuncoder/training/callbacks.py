"""Write training metrics to JSONL and CSV as the trainer logs them."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from transformers import TrainerCallback


class MetricsCallback(TrainerCallback):
    def __init__(self, jsonl_path: Path, csv_path: Path):
        self.jsonl_path = jsonl_path
        self.csv_path = csv_path
        self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        self._csv_ready = self.csv_path.exists() and self.csv_path.stat().st_size > 0

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs:
            return
        row = {"step": int(state.global_step)}
        for key, value in logs.items():
            if isinstance(value, bool):
                row[key] = value
            elif isinstance(value, (int, float)):
                row[key] = float(value)
            else:
                try:
                    row[key] = float(value)
                except (TypeError, ValueError):
                    continue
        with self.jsonl_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row) + "\n")
        fieldnames = list(row)
        write_header = not self._csv_ready
        with self.csv_path.open("a", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
            if write_header:
                writer.writeheader()
                self._csv_ready = True
            writer.writerow(row)
        loss = row.get("loss", row.get("eval_loss"))
        if loss is not None:
            print(f"step {row['step']}: loss {loss:.4f}", flush=True)
