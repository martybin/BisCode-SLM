#!/usr/bin/env python3
"""Run the one-step CPU smoke. No download and no GPU training."""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from codeslm.smoke import run_cpu_smoke


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Connect the local CPU pipeline on synthetic code.")
    parser.add_argument("--output", type=Path, default=None, help="Directory for the smoke artifacts.")
    args = parser.parse_args(argv)
    if args.output is None:
        directory = Path(tempfile.mkdtemp(prefix="codeslm-smoke-"))
    else:
        directory = args.output
    result = run_cpu_smoke(directory)
    print(f"train_kept {result.train_kept}")
    print(f"validation_kept {result.validation_kept}")
    print(f"excluded {result.excluded}")
    print(f"loss {result.loss:.4f}")
    print(f"perplexity {result.perplexity:.4f}")
    print(f"generated_tokens {result.generated_tokens}")
    print(f"generated_syntax_ok {str(result.generated_syntax_ok).lower()}")
    print(f"execution_status {result.execution_status}")
    print(f"checkpoint {result.checkpoint}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
