"""Command line interface.

Later commands that are not built yet parse and then stop with an explicit
message so nothing expensive starts by accident.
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
UNIMPLEMENTED: dict[tuple[str, str | None], int] = {}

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
    download_model = model_sub.add_parser(
        "download",
        help="Ensure the configured pretrained snapshot is on disk.",
    )
    download_model.add_argument("--json", action="store_true")
    load_model = model_sub.add_parser(
        "load",
        help="Load the configured model in 4-bit and run a short probe.",
    )
    load_model.add_argument("--json", action="store_true")
    load_model.add_argument("--generate-tokens", type=int, default=16)
    lora_model = model_sub.add_parser(
        "lora",
        help="Attach one LoRA profile and report trainable parameters.",
    )
    lora_model.add_argument("--profile", default="default", choices=["default", "attention_only"])
    lora_model.add_argument("--json", action="store_true")

    data = sub.add_parser("data", help="Dataset commands.")
    data_sub = data.add_subparsers(dest="data_command", required=True)
    profiles = ["smoke", "starter", "standard", "advanced"]
    download = data_sub.add_parser("download", help="Check or fetch static dataset files.")
    download.add_argument("--profile", default="starter", choices=profiles)
    download.add_argument("--json", action="store_true")
    prepare = data_sub.add_parser("prepare", help="Clean, format, and split supervised samples.")
    prepare.add_argument("--profile", default="starter", choices=profiles)
    prepare.add_argument("--json", action="store_true")
    validate = data_sub.add_parser("validate", help="Validate a prepared split.")
    validate.add_argument("--profile", default="starter", choices=profiles)
    validate.add_argument("--json", action="store_true")
    preview = data_sub.add_parser("preview", help="Preview prepared samples.")
    preview.add_argument("--profile", default="starter", choices=profiles)
    preview.add_argument("--split", default="train", choices=["train", "validation", "test"])
    preview.add_argument("--limit", type=int, default=3)

    benchmark = sub.add_parser("benchmark", help="Measure VRAM for forward and backward passes.")
    benchmark.add_argument("--lora-profile", default="default", choices=["default", "attention_only"])
    benchmark.add_argument("--json", action="store_true")

    evaluate = sub.add_parser("evaluate", help="Evaluate the original model or, later, an adapter.")
    evaluate.add_argument("--base", action="store_true")
    evaluate.add_argument("--adapter", default=None)
    evaluate.add_argument("--limit", type=int, default=5)
    evaluate.add_argument("--json", action="store_true")

    train = sub.add_parser("train", help="Run QLoRA supervised fine-tuning.")
    train.add_argument("--profile", default=None, choices=["smoke", "starter", "standard", "advanced"])
    train.add_argument("--resume", default=None)
    train.add_argument("--max-steps", type=int, default=None)

    compare = sub.add_parser("compare", help="Compare base and adapter benchmark results.")
    compare.add_argument("--adapter", default="adapters/best")

    chat = sub.add_parser("chat", help="Chat with the base model or an adapter.")
    chat.add_argument("--adapter", default=None)
    chat.add_argument("--base", action="store_true", help="Chat with the original model and no adapter.")
    chat.add_argument("--prompt", action="append", default=None, help="Send this user message. Repeat for another turn.")
    chat.add_argument("--system", default=None, help="Replace the configured system prompt for this session.")
    chat.add_argument("--max-new-tokens", type=int, default=None)
    chat.add_argument("--temperature", type=float, default=None)
    chat.add_argument("--top-p", type=float, default=None)
    chat.add_argument("--top-k", type=int, default=None)
    chat.add_argument("--repetition-penalty", type=float, default=None)
    chat.add_argument("--json", action="store_true", help="Print one JSON report instead of streaming text.")

    serve = sub.add_parser("serve", help="Serve a local OpenAI-compatible API.")
    serve.add_argument("--adapter", default=None)
    serve.add_argument("--base", action="store_true", help="Serve the original model and no adapter.")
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


def run_model_download(json_output: bool) -> int:
    from bistuncoder.models.loader import ModelLoadError, ensure_snapshot
    from bistuncoder.models.registry import ModelConfigError

    try:
        info = ensure_snapshot(find_project_root(), download=True)
    except (ModelLoadError, ModelConfigError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    payload = info.to_dict()
    if json_output:
        print(json.dumps(payload, indent=2))
    else:
        print(f"Model id: {payload['model_id']}")
        print(f"Checkpoint: {payload['checkpoint_repo']} @ {payload['revision']}")
        print(f"Path: {payload['path']}")
        print(f"Architecture: {payload['architecture']} ({payload['model_type']})")
        print(
            "Quantization: "
            f"{payload['quant_type']}, double_quant={payload['double_quant']}, "
            f"compute_dtype={payload['compute_dtype']}"
        )
        print(f"Safetensors tensors: {payload['tensor_count']}")
        print(f"Weight bytes: {payload['weight_bytes']}")
        print(f"Chat template: {payload['chat_template']}")
        print("Already present." if payload["already_present"] else "Download finished.")
    return 0


def run_model_load(json_output: bool, generate_tokens: int) -> int:
    from bistuncoder.models.loader import ModelLoadError, load_pretrained

    from bistuncoder.models.registry import ModelConfigError

    try:
        report = load_pretrained(
            find_project_root(),
            generate_tokens=generate_tokens,
        )
    except (ModelLoadError, ModelConfigError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    if json_output:
        print(json.dumps(report, indent=2))
    else:
        print(json.dumps(report, indent=2))
    if not report.get("forward_ok"):
        return 1
    return 0


def run_data_download(json_output: bool) -> int:
    from bistuncoder.data.downloader import ensure_local_datasets
    from bistuncoder.data.registry import DataConfigError

    try:
        report = ensure_local_datasets(find_project_root(), download=True)
    except DataConfigError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    if json_output:
        print(json.dumps(report, indent=2))
    else:
        for item in report["datasets"]:
            print(
                f"{item['name']}: {item['status']}"
                + (f" ({item.get('bytes', 0)} bytes)" if item["status"] == "present" else "")
            )
            for missing in item.get("missing") or []:
                print(f"  missing {missing}")
        if report.get("downloaded"):
            print("Downloaded: " + ", ".join(report["downloaded"]))
        else:
            print("No download. Local static files are used, and remote dataset scripts are not run.")
    missing = [
        item["name"]
        for item in report["datasets"]
        if item["enabled"] and item["status"] == "missing" and item["name"] != "company_coding"
    ]
    return 1 if missing else 0


def run_data_prepare(profile: str, json_output: bool) -> int:
    from bistuncoder.data.downloader import DatasetNotFoundError
    from bistuncoder.data.pipeline import PrepareError, prepare_dataset
    from bistuncoder.data.registry import DataConfigError

    def progress(message: str) -> None:
        print(message, file=sys.stderr)

    try:
        stats = prepare_dataset(find_project_root(), profile, progress=progress)
    except (PrepareError, DataConfigError, DatasetNotFoundError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    if json_output:
        print(json.dumps(stats, indent=2))
    else:
        print(json.dumps(stats, indent=2))
    return 0


def run_data_validate(profile: str, json_output: bool) -> int:
    from bistuncoder.data.validation import validate_processed

    report = validate_processed(find_project_root(), profile)
    text = json.dumps(report, indent=2, ensure_ascii=False)
    print(text)
    return 0 if report["ok"] else 1


def run_data_preview(profile: str, split: str, limit: int) -> int:
    from bistuncoder.data.pipeline import PrepareError, preview_records

    try:
        rows = preview_records(find_project_root(), profile, split=split, limit=limit)
    except PrepareError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    for index, record in enumerate(rows, start=1):
        provenance = record.get("provenance", {})
        print(f"--- {index} {provenance.get('source')} {provenance.get('language')} ---")
        for message in record.get("messages", []):
            content = message.get("content", "").replace("\n", " ")
            print(f"{message.get('role')}: {content[:400]}")
    return 0


def run_model_lora(profile: str, json_output: bool) -> int:
    from bistuncoder.models.loader import ModelLoadError
    from bistuncoder.models.lora import LoraSetupError, prepare_lora
    from bistuncoder.models.registry import ModelConfigError

    try:
        report = prepare_lora(find_project_root(), profile)
    except (LoraSetupError, ModelLoadError, ModelConfigError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2))
    if not report.get("frozen_pretrained") or report.get("trainable_parameters", 0) <= 0:
        return 1
    return 0


def run_benchmark(lora_profile: str, json_output: bool) -> int:
    from bistuncoder.models.loader import ModelLoadError
    from bistuncoder.models.lora import LoraSetupError
    from bistuncoder.training.benchmark import BenchmarkError, run_memory_benchmark

    def progress(message: str) -> None:
        print(message, file=sys.stderr)

    try:
        report = run_memory_benchmark(
            find_project_root(),
            lora_profile,
            progress=progress,
        )
    except (BenchmarkError, ModelLoadError, LoraSetupError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    text = json.dumps(report, indent=2)
    if json_output:
        print(text)
    else:
        print(text)
    if report["recommendation"]["model_changed"]:
        return 1
    return 0


def run_evaluate(base: bool, adapter: str | None, limit: int, json_output: bool) -> int:
    if adapter and base:
        print("Pass either --base or --adapter, not both. Nothing was launched.", file=sys.stderr)
        return 2
    if not adapter and not base:
        print(
            "Pass --base or --adapter. Nothing was launched.",
            file=sys.stderr,
        )
        return 2
    from bistuncoder.evaluation.runner import EvaluationError, evaluate_model
    from bistuncoder.models.loader import ModelLoadError

    def progress(message: str) -> None:
        print(message, file=sys.stderr)

    try:
        report = evaluate_model(
            find_project_root(),
            adapter=adapter,
            limit=limit,
            progress=progress,
        )
    except (EvaluationError, ModelLoadError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    for name, suite in report["suites"].items():
        progress(f"{name}: {suite['passed']}/{suite['n']}")
    comparison = report.get("comparison") or {}
    if comparison.get("reason"):
        progress(comparison["reason"])
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if json_output:
        return 0
    return 0


def run_compare(adapter: str) -> int:
    from bistuncoder.evaluation.comparison import load_and_compare
    from bistuncoder.evaluation.runner import EvaluationError

    try:
        report = load_and_compare(find_project_root(), adapter)
    except EvaluationError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report.get("compared") else 1


def run_chat(args) -> int:
    from bistuncoder.inference.chat import ChatError, ChatSession, load_inference_settings, run_prompts
    from bistuncoder.models.loader import ModelLoadError

    prompts = list(args.prompt or [])
    interactive = sys.stdin.isatty() and not prompts and not args.json
    if not prompts and not interactive:
        print(
            "Pass --prompt, or run chat in a terminal. Nothing was launched.",
            file=sys.stderr,
        )
        return 2
    if args.base and args.adapter:
        print("Pass either --base or --adapter, not both. Nothing was launched.", file=sys.stderr)
        return 2
    if not args.base and not args.adapter:
        print("Pass --adapter or --base. Nothing was launched.", file=sys.stderr)
        return 2
    try:
        settings = load_inference_settings(
            find_project_root(),
            {
                "max_new_tokens": args.max_new_tokens,
                "temperature": args.temperature,
                "top_p": args.top_p,
                "top_k": args.top_k,
                "repetition_penalty": args.repetition_penalty,
                "system_prompt": args.system,
            },
        )
    except ChatError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    def on_token(piece: str) -> None:
        if not args.json:
            print(piece, end="", flush=True)

    def before_turn(prompt: str) -> None:
        if args.json:
            return
        print(f"You: {prompt}", file=sys.stderr)
        print("BistunCoder: ", end="", flush=True)

    try:
        if prompts:
            session = ChatSession(
                find_project_root(),
                adapter=args.adapter,
                base=args.base,
                settings=settings,
            )
            report = run_prompts(session, prompts, on_token=on_token, before_turn=before_turn)
        else:
            report = _interactive_chat(args, settings, on_token)
    except (ChatError, ModelLoadError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    if not report.get("base_weights_unchanged"):
        print(
            "The base model weight file changed during chat. That must not happen.",
            file=sys.stderr,
        )
        return 1
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    elif report.get("turns"):
        print()
    if args.json:
        return 0
    turns = report["turns"]
    last = turns[-1] if turns else {}
    print(
        f"tokens={last.get('new_tokens')} seconds={last.get('seconds')} "
        f"peak_allocated_bytes={report.get('peak_allocated_bytes')} "
        f"base_weights_unchanged={report.get('base_weights_unchanged')}",
        file=sys.stderr,
    )
    return 0


def _interactive_chat(args, settings: dict, on_token) -> dict:
    from bistuncoder.inference.chat import ChatSession

    session = ChatSession(
        find_project_root(),
        adapter=args.adapter,
        base=args.base,
        settings=settings,
    )
    print(
        "Chat is ready. /exit leaves. /clear forgets the conversation. "
        f"Context limit {session.context_limit} tokens.",
        file=sys.stderr,
    )
    try:
        while True:
            try:
                prompt = input("You: ")
            except EOFError:
                print(file=sys.stderr)
                break
            command = prompt.strip()
            if command in {"/exit", "/quit"}:
                break
            if command == "/clear":
                session.messages = [
                    {"role": "system", "content": str(settings["system_prompt"])}
                ]
                print("Conversation cleared.", file=sys.stderr)
                continue
            if not command:
                continue
            print("BistunCoder: ", end="", flush=True)
            session.ask(prompt, on_token=on_token)
            print()
        return session.report()
    finally:
        session.close()


def run_train(profile: str | None, resume: str | None, max_steps: int | None) -> int:
    from bistuncoder.models.loader import ModelLoadError
    from bistuncoder.models.lora import LoraSetupError
    from bistuncoder.training.checkpoint import profile_for_resume
    from bistuncoder.training.trainer import TrainingRefused, train

    if resume and not profile:
        try:
            profile = profile_for_resume(find_project_root())
        except FileNotFoundError as exc:
            print(str(exc), file=sys.stderr)
            return 1
    if not profile:
        print(
            "Pass --profile smoke, starter, standard, or advanced. Nothing was launched.",
            file=sys.stderr,
        )
        return 2
    try:
        summary = train(
            find_project_root(),
            profile,
            resume=resume,
            max_steps_override=max_steps,
        )
    except (TrainingRefused, ModelLoadError, LoraSetupError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(json.dumps(summary, indent=2))
    return 0


def run_serve(adapter: str | None, base: bool, host: str, port: int) -> int:
    from bistuncoder.api.server import ServeError, assert_local_bind, create_app, load_bind_settings
    from bistuncoder.inference.chat import ChatError, ChatSession, load_inference_settings
    from bistuncoder.models.loader import ModelLoadError

    root = find_project_root()
    try:
        bind = load_bind_settings(root)
        assert_local_bind(host, bind["allow_public_bind"])
    except ServeError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    if port < 1 or port > 65535:
        print(f"Port {port} is outside 1-65535. Nothing was launched.", file=sys.stderr)
        return 2
    if adapter and base:
        print("Pass either --base or --adapter, not both. Nothing was launched.", file=sys.stderr)
        return 2
    if not adapter and not base:
        print("Pass --adapter or --base. Nothing was launched.", file=sys.stderr)
        return 2
    try:
        settings = load_inference_settings(root)
        session = ChatSession(root, adapter=adapter, base=base, settings=settings)
    except (ChatError, ModelLoadError, ServeError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    adapter_label = "original model" if session.adapter_dir is None else str(session.adapter_dir)
    print(
        f"BistunCoder API at http://{host}:{port}\n"
        f"Model: {session.model_id}\n"
        f"Adapter: {adapter_label}\n"
        f"OpenAI base URL: http://{host}:{port}/v1",
        file=sys.stderr,
    )
    try:
        import uvicorn

        uvicorn.run(create_app(session), host=host, port=port, log_level="info")
    except OSError as exc:
        print(f"Could not bind {host}:{port}: {exc}", file=sys.stderr)
        return 1
    finally:
        session.close()
    return 0


def run_export(fmt: str, adapter: str) -> int:
    from bistuncoder.export.exporter import ExportError, export_adapter, export_gguf, export_merged

    def progress(message: str) -> None:
        print(message, file=sys.stderr)

    root = find_project_root()
    try:
        if fmt == "adapter":
            report = export_adapter(root, adapter)
        elif fmt == "merged":
            report = export_merged(root, adapter, progress=progress)
        elif fmt == "gguf":
            report = export_gguf(root, adapter, progress=progress)
        else:
            print(f"Unknown export format {fmt}. Nothing was written.", file=sys.stderr)
            return 2
    except ExportError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    command = args.command
    if command == "doctor":
        return run_doctor(json_output=args.json, strict=args.strict)
    if command == "model" and args.model_command == "download":
        return run_model_download(json_output=args.json)
    if command == "model" and args.model_command == "load":
        return run_model_load(json_output=args.json, generate_tokens=args.generate_tokens)
    if command == "model" and args.model_command == "lora":
        return run_model_lora(args.profile, json_output=args.json)
    if command == "data" and args.data_command == "download":
        return run_data_download(json_output=args.json)
    if command == "data" and args.data_command == "prepare":
        return run_data_prepare(args.profile, json_output=args.json)
    if command == "data" and args.data_command == "validate":
        return run_data_validate(args.profile, json_output=args.json)
    if command == "data" and args.data_command == "preview":
        return run_data_preview(args.profile, args.split, args.limit)
    if command == "benchmark":
        return run_benchmark(args.lora_profile, json_output=args.json)
    if command == "evaluate":
        return run_evaluate(args.base, args.adapter, args.limit, args.json)
    if command == "compare":
        return run_compare(args.adapter)
    if command == "train":
        return run_train(args.profile, args.resume, args.max_steps)
    if command == "chat":
        return run_chat(args)
    if command == "serve":
        return run_serve(args.adapter, args.base, args.host, args.port)
    if command == "export":
        return run_export(args.format, args.adapter)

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
