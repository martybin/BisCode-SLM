"""Command line interface.

Phase 1 implements `bistuncoder doctor`. Later commands parse and then stop
with an explicit message so nothing expensive starts by accident.
"""

from __future__ import annotations

import argparse
import json
import sys

from bistuncoder import __version__
from bistuncoder.utils.hardware import (
    HardwareReport,
    collect_hardware_report,
    find_project_root,
    format_bytes,
)

# command, subcommand -> phase that implements it
UNIMPLEMENTED: dict[tuple[str, str | None], int] = {
    ("model", "download"): 2,
    ("data", "download"): 3,
    ("data", "prepare"): 3,
    ("data", "validate"): 3,
    ("data", "preview"): 3,
    ("benchmark", None): 5,
    ("evaluate", None): 6,
    ("train", None): 7,
    ("chat", None): 10,
    ("compare", None): 11,
    ("serve", None): 12,
    ("export", None): 13,
}

PHASE_NOTES = {
    2: "pretrained model loading and 4-bit quantization",
    3: "dataset download, cleaning, and validation",
    5: "GPU memory benchmarking",
    6: "original-model evaluation (adapter comparison is phase 11)",
    7: "QLoRA supervised fine-tuning",
    10: "adapter chat",
    11: "benchmark comparison",
    12: "local REST API",
    13: "adapter, merged, and GGUF export",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="bistuncoder",
        description="Local QLoRA fine-tuning for a pretrained coding model.",
    )
    parser.add_argument("--version", action="version", version=f"bistuncoder {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    doctor = sub.add_parser("doctor", help="Report GPU, memory, precision, and packages.")
    doctor.add_argument("--json", action="store_true", help="Print the report as JSON.")
    doctor.add_argument(
        "--strict",
        action="store_true",
        help="Exit 1 when CUDA or a core package is missing, or model config is unsafe.",
    )
    doctor.set_defaults(handler="doctor")

    model = sub.add_parser("model", help="Model registry commands.")
    model_sub = model.add_subparsers(dest="model_command", required=True)
    model_sub.add_parser("download", help="Download the configured pretrained model.")

    data = sub.add_parser("data", help="Dataset commands.")
    data_sub = data.add_subparsers(dest="data_command", required=True)
    download = data_sub.add_parser("download", help="Download configured datasets.")
    download.add_argument("--profile", default="starter", choices=["smoke", "starter", "standard", "advanced"])
    data_sub.add_parser("prepare", help="Clean and format supervised samples.")
    data_sub.add_parser("validate", help="Validate prepared samples.")
    preview = data_sub.add_parser("preview", help="Preview prepared samples.")
    preview.add_argument("--limit", type=int, default=3)

    benchmark = sub.add_parser("benchmark", help="Benchmark VRAM across sequence lengths.")
    benchmark.add_argument("--profile", default="smoke", choices=["smoke", "starter", "standard", "advanced"])

    evaluate = sub.add_parser("evaluate", help="Evaluate the base model or an adapter.")
    evaluate.add_argument("--base", action="store_true")
    evaluate.add_argument("--adapter", default=None)

    train = sub.add_parser("train", help="Run QLoRA supervised fine-tuning.")
    train.add_argument("--profile", default=None, choices=["smoke", "starter", "standard", "advanced"])
    train.add_argument("--resume", default=None)

    compare = sub.add_parser("compare", help="Compare base and adapter benchmark results.")
    compare.add_argument("--adapter", default="adapters/best")

    chat = sub.add_parser("chat", help="Chat with the base model or an adapter.")
    chat.add_argument("--adapter", default=None)

    serve = sub.add_parser("serve", help="Serve a local OpenAI-compatible API.")
    serve.add_argument("--adapter", default=None)
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)

    export = sub.add_parser("export", help="Export an adapter, merged weights, or GGUF.")
    export.add_argument("--format", required=True, choices=["adapter", "merged", "gguf"])
    export.add_argument("--adapter", default="adapters/best")

    return parser


def _unimplemented(command: str, phase: int) -> int:
    note = PHASE_NOTES.get(phase, "a later phase")
    print(
        f"bistuncoder {command} is not implemented yet (phase {phase}: {note}). "
        "Nothing was launched.",
        file=sys.stderr,
    )
    return 2


def render_report(report: HardwareReport, file=None) -> None:
    from rich.console import Console
    from rich.table import Table

    console = Console(file=file)
    gpu = report.gpu
    memory = report.memory
    precision = report.precision
    model = report.model

    overview = Table(title=f"BistunCoder {__version__} doctor", show_header=False)
    overview.add_column("Field", style="bold")
    overview.add_column("Value")
    overview.add_row("Python", report.platform["python"])
    overview.add_row("Executable", report.platform["executable"])
    overview.add_row("GPU", gpu["name"] or "not visible to PyTorch")
    overview.add_row("CUDA available", str(gpu["available"]))
    overview.add_row("CUDA runtime", gpu["cuda_runtime_version"] or "unknown")
    overview.add_row("CUDA driver", gpu["cuda_driver_version"] or "unknown")
    overview.add_row("Driver", gpu["driver_version"] or "unknown")
    overview.add_row("Compute capability", gpu["compute_capability"] or "unknown")
    overview.add_row("Total VRAM", format_bytes(gpu["total_vram_bytes"]))
    overview.add_row("Available VRAM", format_bytes(gpu["available_vram_bytes"]))
    overview.add_row("BF16", str(gpu["bf16_supported"]))
    overview.add_row("FP16", str(gpu["fp16_supported"]))
    overview.add_row("Resolved dtype", precision.get("dtype") or "unknown")
    overview.add_row("Trainer bf16", str(precision.get("bf16")))
    overview.add_row("Trainer fp16", str(precision.get("fp16")))
    overview.add_row("System RAM", format_bytes(memory["ram_total_bytes"]))
    overview.add_row("Available RAM", format_bytes(memory["ram_available_bytes"]))
    overview.add_row("Free disk", format_bytes(memory["disk_free_bytes"]))
    overview.add_row("Configured model", str(model.get("configured_id")))
    overview.add_row("Silent fallback", str(model.get("allow_silent_fallback")))
    overview.add_row("Documented target", report.documented_target["gpu"])
    console.print(overview)

    packages = Table(title="Dependencies")
    packages.add_column("Package")
    packages.add_column("Installed")
    packages.add_column("Verified pin")
    packages.add_column("Status")
    for item in report.dependencies:
        packages.add_row(
            item["name"],
            item["installed_version"] or "-",
            item["tested_version"] or "-",
            item["status"],
        )
    console.print(packages)

    if report.warnings:
        console.print("\n[bold]Warnings[/bold]")
        for warning in report.warnings:
            console.print(f"- {warning}")
    if report.strict_failures:
        console.print("\n[bold]Strict failures[/bold]")
        for failure in report.strict_failures:
            console.print(f"- {failure}")


def run_doctor(json_output: bool, strict: bool) -> int:
    root = find_project_root()
    report = collect_hardware_report(root)
    if json_output:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        render_report(report)
    if strict and report.strict_failures:
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    command = args.command
    if command == "doctor":
        return run_doctor(json_output=args.json, strict=args.strict)

    subcommand = None
    if command == "model":
        subcommand = args.model_command
    elif command == "data":
        subcommand = args.data_command
    phase = UNIMPLEMENTED.get((command, subcommand))
    if phase is None:
        print(f"bistuncoder {command} is not supported.", file=sys.stderr)
        return 2
    label = command if subcommand is None else f"{command} {subcommand}"
    return _unimplemented(label, phase)


if __name__ == "__main__":
    raise SystemExit(main())
