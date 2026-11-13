#!/usr/bin/env python3
"""One GPU pass over the kept CodeParrot training file."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from codeslm.training.one_pass import main

if __name__ == "__main__":
    raise SystemExit(main())
