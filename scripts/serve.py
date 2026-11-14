#!/usr/bin/env python3
"""Serve the local BisCode chat page and OpenAI-compatible API."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import uvicorn

from codeslm.inference.server import create_app, load_engine


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Open the local BisCode chat on this machine.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parents[1]
    engine = load_engine(root, args.device)
    uvicorn.run(create_app(engine), host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
