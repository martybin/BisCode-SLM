"""Hardware, precision, and dependency diagnostics.

This module reports the machine it is running on. It does not install packages
and it does not change the configured model.
"""

from __future__ import annotations

import csv
import importlib.metadata as importlib_metadata
import platform
import re
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

# Planning budget from the project brief. Measured VRAM is reported separately.
DOCUMENTED_TARGET_GPU = "NVIDIA RTX A2000"
DOCUMENTED_TARGET_VRAM_BYTES = 12 * 1024**3
LOW_VRAM_WARNING_BYTES = 10 * 1024**3
LOW_DISK_WARNING_BYTES = 40 * 1024**3
LOW_RAM_WARNING_BYTES = 12 * 1024**3

DEFAULT_MODEL_ID = "Qwen/Qwen2.5-Coder-7B-Instruct"


@dataclass(frozen=True)
class PackageSpec:
    name: str
    tested_version: str | None
    role: str  # core, training, optional, protected


# Versions observed together on the development machine (Python 3.14.4).
# training-role packages were not installed, so they have no tested pin.
TRACKED_PACKAGES: tuple[PackageSpec, ...] = (
    PackageSpec("torch", "2.15.0+cu132", "core"),
    PackageSpec("transformers", "5.22.2", "core"),
    PackageSpec("datasets", "5.2.0", "core"),
    PackageSpec("accelerate", "1.15.0", "core"),
    PackageSpec("safetensors", "0.8.0", "core"),
    PackageSpec("huggingface_hub", "2.6.0", "core"),
    PackageSpec("tokenizers", "0.23.3", "core"),
    PackageSpec("numpy", "2.5.4", "core"),
    PackageSpec("pydantic", "2.14.3", "core"),
    PackageSpec("PyYAML", "6.0.3", "core"),
    PackageSpec("rich", "15.0.0", "core"),
    PackageSpec("fastapi", "0.162.5", "optional"),
    PackageSpec("uvicorn", "0.54.0", "optional"),
    PackageSpec("tensorboard", "2.21.0", "optional"),
    PackageSpec("pytest", "9.2.0", "optional"),
    PackageSpec("peft", "0.22.0", "training"),
    PackageSpec("bitsandbytes", "0.50.2", "training"),
    PackageSpec("trl", "1.19.0", "training"),
    PackageSpec("unsloth", None, "training"),
    PackageSpec("torchvision", None, "protected"),
    PackageSpec("torchaudio", None, "protected"),
)

CORE_PACKAGES = tuple(spec.name for spec in TRACKED_PACKAGES if spec.role == "core")
PROTECTED_PACKAGES = ("torch", "torchvision", "torchaudio")


@dataclass(frozen=True)
class GpuInfo:
    available: bool
    count: int
    name: str | None
    compute_capability: tuple[int, int] | None
    total_vram_bytes: int | None
    available_vram_bytes: int | None
    bf16_supported: bool | None
    fp16_supported: bool | None
    cuda_runtime_version: str | None
    cuda_driver_version: str | None
    driver_version: str | None
    torch_version: str | None
    source: str


@dataclass(frozen=True)
class MemoryInfo:
    ram_total_bytes: int | None
    ram_available_bytes: int | None
    disk_path: str
    disk_total_bytes: int | None
    disk_free_bytes: int | None


@dataclass(frozen=True)
class PackageStatus:
    name: str
    installed_version: str | None
    tested_version: str | None
    role: str
    status: str


@dataclass
class HardwareReport:
    platform: dict
    gpu: dict
    memory: dict
    precision: dict
    dependencies: list[dict]
    model: dict
    documented_target: dict
    warnings: list[str] = field(default_factory=list)
    strict_failures: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def find_project_root(start: Path | None = None) -> Path:
    """Locate the repository that contains configs/model.yaml."""
    current = (start or Path.cwd()).resolve()
    for candidate in (current, *current.parents):
        if (candidate / "configs" / "model.yaml").is_file() and (
            candidate / "pyproject.toml"
        ).is_file():
            return candidate
    package_guess = Path(__file__).resolve().parents[3]
    if (package_guess / "configs" / "model.yaml").is_file():
        return package_guess
    raise FileNotFoundError(
        "Could not find the BistunCoder project root (configs/model.yaml). "
        "Run this command from the repository root."
    )


def format_bytes(num_bytes: int | None) -> str:
    if num_bytes is None:
        return "unknown"
    gib = num_bytes / (1024**3)
    if abs(gib) >= 1:
        return f"{gib:.2f} GiB"
    return f"{num_bytes / (1024**2):.0f} MiB"


def format_capability(capability: tuple[int, int] | None) -> str | None:
    if capability is None:
        return None
    return f"{capability[0]}.{capability[1]}"


def parse_compute_capability(text: str) -> tuple[int, int]:
    major, minor = text.strip().split(".", 1)
    return int(major), int(minor)


def parse_nvidia_smi_gpu_row(line: str) -> dict[str, str]:
    """Parse one `nvidia-smi --query-gpu` CSV row.

    Expected columns: name, compute_cap, memory.total, memory.free, driver_version.
    Memory values are MiB.
    """
    fields = (
        "name",
        "compute_cap",
        "memory_total_mib",
        "memory_free_mib",
        "driver_version",
    )
    values = next(csv.reader([line]))
    if len(values) != len(fields):
        raise ValueError(
            f"Expected {len(fields)} nvidia-smi fields, got {len(values)}: {line!r}"
        )
    return dict(zip(fields, (value.strip() for value in values), strict=True))


def parse_cuda_driver_version(nvidia_smi_output: str) -> str | None:
    match = re.search(r"CUDA Version:\s*([0-9.]+)", nvidia_smi_output)
    if match is None:
        return None
    return match.group(1)


def _normalize_precision_pref(value: bool | str) -> bool | str:
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.lower() == "auto":
        return "auto"
    raise ValueError(
        f"Precision flag must be true, false, or auto, got {value!r}."
    )


def resolve_precision_flags(
    bf16: bool | str,
    fp16: bool | str,
    *,
    bf16_supported: bool,
    fp16_supported: bool,
) -> dict[str, bool]:
    """Resolve trainer precision flags.

    `auto` prefers BF16 when the GPU supports it, otherwise FP16.
    Explicit true/false is honored. BF16 and FP16 are never both enabled.
    """
    bf16_pref = _normalize_precision_pref(bf16)
    fp16_pref = _normalize_precision_pref(fp16)
    if bf16_pref is True and fp16_pref is True:
        raise ValueError("bf16 and fp16 cannot both be enabled.")

    use_bf16 = False
    use_fp16 = False
    if bf16_pref is True:
        if not bf16_supported:
            raise ValueError("bf16 was requested but this GPU does not support bf16.")
        use_bf16 = True
    elif bf16_pref == "auto" and fp16_pref is not True and bf16_supported:
        use_bf16 = True

    if fp16_pref is True:
        if use_bf16:
            raise ValueError("bf16 and fp16 cannot both be enabled.")
        if not fp16_supported:
            raise ValueError("fp16 was requested but this GPU does not support fp16.")
        use_fp16 = True
    elif fp16_pref == "auto" and not use_bf16 and fp16_supported:
        use_fp16 = True

    if use_bf16 and use_fp16:
        raise ValueError("bf16 and fp16 cannot both be enabled.")
    return {"bf16": use_bf16, "fp16": use_fp16}


def precision_dtype_name(flags: dict[str, bool]) -> str:
    if flags["bf16"]:
        return "bfloat16"
    if flags["fp16"]:
        return "float16"
    return "float32"


def installed_version(package_name: str) -> str | None:
    """Return the imported torch version, otherwise the installed metadata version."""
    if package_name == "torch":
        try:
            import torch
        except ImportError:
            return None
        return torch.__version__
    try:
        return importlib_metadata.version(package_name)
    except importlib_metadata.PackageNotFoundError:
        return None


def package_status(spec: PackageSpec, installed: str | None) -> str:
    if installed is None:
        return "missing"
    if spec.tested_version is None:
        return "present"
    if installed == spec.tested_version:
        return "matches_tested"
    return "differs_from_tested"


def probe_packages() -> list[PackageStatus]:
    statuses: list[PackageStatus] = []
    for spec in TRACKED_PACKAGES:
        installed = installed_version(spec.name)
        statuses.append(
            PackageStatus(
                name=spec.name,
                installed_version=installed,
                tested_version=spec.tested_version,
                role=spec.role,
                status=package_status(spec, installed),
            )
        )
    return statuses


def read_system_memory() -> tuple[int | None, int | None]:
    meminfo = Path("/proc/meminfo")
    if not meminfo.is_file():
        return None, None
    values: dict[str, int] = {}
    for line in meminfo.read_text(encoding="utf-8").splitlines():
        key, _, rest = line.partition(":")
        parts = rest.strip().split()
        if not parts or not parts[0].isdigit():
            continue
        multiplier = 1024 if len(parts) > 1 and parts[1].lower() == "kb" else 1
        values[key] = int(parts[0]) * multiplier
    return values.get("MemTotal"), values.get("MemAvailable")


def probe_memory(disk_path: Path) -> MemoryInfo:
    ram_total, ram_available = read_system_memory()
    usage = shutil.disk_usage(disk_path)
    return MemoryInfo(
        ram_total_bytes=ram_total,
        ram_available_bytes=ram_available,
        disk_path=str(disk_path),
        disk_total_bytes=usage.total,
        disk_free_bytes=usage.free,
    )


def query_nvidia_smi() -> dict | None:
    """Read GPU identity from nvidia-smi. Returns None when the tool is absent."""
    query = [
        "nvidia-smi",
        "--query-gpu=name,compute_cap,memory.total,memory.free,driver_version",
        "--format=csv,noheader,nounits",
    ]
    try:
        queried = subprocess.run(
            query,
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
        header = subprocess.run(
            ["nvidia-smi"],
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return None
    if queried.returncode != 0 or not queried.stdout.strip():
        return None
    row = parse_nvidia_smi_gpu_row(queried.stdout.strip().splitlines()[0])
    row["cuda_driver_version"] = parse_cuda_driver_version(header.stdout)
    row["gpu_count"] = len(queried.stdout.strip().splitlines())
    return row


def _measure_half_support(torch_module, dtype) -> bool:
    try:
        values = torch_module.ones(4, device="cuda", dtype=dtype)
        result = (values * values).sum()
        return bool(result.detach().float().cpu().item() > 0)
    except Exception:
        return False


def probe_gpu() -> GpuInfo:
    """Measure the GPU through PyTorch, with nvidia-smi as a fallback."""
    smi = query_nvidia_smi()
    torch_version = installed_version("torch")
    try:
        import torch
    except ImportError:
        torch = None

    if torch is not None and torch.cuda.is_available():
        index = 0
        free_bytes, total_bytes = torch.cuda.mem_get_info(index)
        capability = torch.cuda.get_device_capability(index)
        bf16_supported = bool(torch.cuda.is_bf16_supported())
        fp16_supported = _measure_half_support(torch, torch.float16)
        return GpuInfo(
            available=True,
            count=torch.cuda.device_count(),
            name=torch.cuda.get_device_name(index),
            compute_capability=(int(capability[0]), int(capability[1])),
            total_vram_bytes=int(total_bytes),
            available_vram_bytes=int(free_bytes),
            bf16_supported=bf16_supported,
            fp16_supported=fp16_supported,
            cuda_runtime_version=torch.version.cuda,
            cuda_driver_version=None if smi is None else smi.get("cuda_driver_version"),
            driver_version=None if smi is None else smi.get("driver_version"),
            torch_version=torch.__version__,
            source="torch",
        )

    if smi is not None:
        capability = parse_compute_capability(smi["compute_cap"])
        return GpuInfo(
            available=False,
            count=int(smi["gpu_count"]),
            name=smi["name"],
            compute_capability=capability,
            total_vram_bytes=int(smi["memory_total_mib"]) * 1024 * 1024,
            available_vram_bytes=int(smi["memory_free_mib"]) * 1024 * 1024,
            bf16_supported=None,
            fp16_supported=None,
            cuda_runtime_version=None,
            cuda_driver_version=smi.get("cuda_driver_version"),
            driver_version=smi.get("driver_version"),
            torch_version=torch_version,
            source="nvidia-smi",
        )

    return GpuInfo(
        available=False,
        count=0,
        name=None,
        compute_capability=None,
        total_vram_bytes=None,
        available_vram_bytes=None,
        bf16_supported=None,
        fp16_supported=None,
        cuda_runtime_version=None,
        cuda_driver_version=None,
        driver_version=None,
        torch_version=torch_version,
        source="none",
    )


def _read_yaml(path: Path) -> dict | None:
    if not path.is_file():
        return None
    import yaml

    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    if loaded is None:
        return {}
    if not isinstance(loaded, dict):
        raise ValueError(f"{path} must contain a YAML mapping.")
    return loaded


def read_model_selection(path: Path) -> dict:
    loaded = _read_yaml(path)
    if loaded is None:
        return {
            "configured_id": None,
            "allow_silent_fallback": None,
            "trust_remote_code": None,
            "error": f"Missing {path.name}",
        }
    model = loaded.get("model", {})
    if not isinstance(model, dict):
        raise ValueError(f"{path} key 'model' must be a mapping.")
    return {
        "configured_id": model.get("default_id"),
        "allow_silent_fallback": model.get("allow_silent_fallback"),
        "trust_remote_code": model.get("trust_remote_code"),
        "error": None,
    }


def read_training_precision(path: Path) -> dict | None:
    loaded = _read_yaml(path)
    if loaded is None:
        return None
    training = loaded.get("training", {})
    if not isinstance(training, dict):
        raise ValueError(f"{path} key 'training' must be a mapping.")
    if "bf16" not in training or "fp16" not in training:
        return None
    return {"bf16": training["bf16"], "fp16": training["fp16"]}


def _gpu_dict(gpu: GpuInfo) -> dict:
    return {
        "available": gpu.available,
        "count": gpu.count,
        "name": gpu.name,
        "compute_capability": format_capability(gpu.compute_capability),
        "total_vram_bytes": gpu.total_vram_bytes,
        "available_vram_bytes": gpu.available_vram_bytes,
        "bf16_supported": gpu.bf16_supported,
        "fp16_supported": gpu.fp16_supported,
        "cuda_runtime_version": gpu.cuda_runtime_version,
        "cuda_driver_version": gpu.cuda_driver_version,
        "driver_version": gpu.driver_version,
        "torch_version": gpu.torch_version,
        "source": gpu.source,
    }


def build_hardware_report(
    *,
    gpu: GpuInfo,
    memory: MemoryInfo,
    packages: list[PackageStatus],
    model: dict,
    training_precision: dict | None,
) -> HardwareReport:
    warnings: list[str] = []
    strict_failures: list[str] = []
    by_name = {item.name: item for item in packages}

    bf16_supported = gpu.bf16_supported is True
    fp16_supported = gpu.fp16_supported is True
    precision: dict = {
        "bf16": False,
        "fp16": False,
        "dtype": "float32",
        "source": None,
        "error": None,
    }
    if training_precision is None:
        warnings.append("configs/training.yaml has no bf16/fp16 settings to resolve.")
    else:
        try:
            flags = resolve_precision_flags(
                training_precision["bf16"],
                training_precision["fp16"],
                bf16_supported=bf16_supported,
                fp16_supported=fp16_supported,
            )
        except ValueError as exc:
            precision["error"] = str(exc)
            strict_failures.append(str(exc))
        else:
            precision = {
                "bf16": flags["bf16"],
                "fp16": flags["fp16"],
                "dtype": precision_dtype_name(flags),
                "source": "configs/training.yaml",
                "error": None,
            }

    if not gpu.available:
        strict_failures.append(
            "CUDA is not available to PyTorch, so 4-bit QLoRA training cannot start."
        )
    elif gpu.bf16_supported is None or gpu.fp16_supported is None:
        warnings.append("Half-precision support was not measured.")

    if gpu.torch_version is None and (
        "torch" not in by_name or by_name["torch"].installed_version is None
    ):
        strict_failures.append("PyTorch is not installed.")

    for name in CORE_PACKAGES:
        status = by_name.get(name)
        if status is None or status.status == "missing":
            strict_failures.append(f"Required package is not installed: {name}.")
        elif status.status == "differs_from_tested":
            warnings.append(
                f"Installed {name} {status.installed_version} differs from the "
                f"verified pin {status.tested_version}. doctor does not change it."
            )

    missing_training = [
        item.name
        for item in packages
        if item.role == "training" and item.status == "missing"
    ]
    if "unsloth" in missing_training:
        warnings.append(
            "Unsloth is not installed. The 2026.12.3 release requires torch<2.15.0 "
            "and would replace torch 2.15.0+cu132. 4-bit loading uses Transformers "
            "and bitsandbytes."
        )
        missing_training = [name for name in missing_training if name != "unsloth"]
    if missing_training:
        warnings.append(
            "These training packages are not installed and have no verified pin "
            "on this machine: "
            + ", ".join(missing_training)
            + ". Installing them must not replace the existing PyTorch build."
        )

    torch_status = by_name.get("torch")
    if torch_status is not None and torch_status.installed_version is not None:
        warnings.append(
            f"Existing PyTorch {torch_status.installed_version} was left in place. "
            "doctor does not install or replace packages."
        )

    if gpu.total_vram_bytes is not None and gpu.total_vram_bytes < LOW_VRAM_WARNING_BYTES:
        warnings.append(
            f"Measured GPU memory is {format_bytes(gpu.total_vram_bytes)}. "
            "The training configs use a 12 GiB budget. "
            f"This report leaves the model set to {model.get('configured_id')}. "
            "Edit configs/model.yaml before using a different model."
        )

    if (
        memory.ram_available_bytes is not None
        and memory.ram_available_bytes < LOW_RAM_WARNING_BYTES
    ):
        warnings.append(
            f"Available system RAM is {format_bytes(memory.ram_available_bytes)}. "
            "Loading or exporting a 7B model may need more free RAM than 4-bit training."
        )

    if memory.disk_free_bytes is not None and memory.disk_free_bytes < LOW_DISK_WARNING_BYTES:
        warnings.append(
            f"Free disk space is {format_bytes(memory.disk_free_bytes)}. "
            "Model weights, datasets, and checkpoints need more room."
        )

    if gpu.compute_capability is not None and gpu.compute_capability[0] >= 10:
        warnings.append(
            f"GPU compute capability is {format_capability(gpu.compute_capability)}. "
            "Confirm 4-bit kernels with `bistuncoder model load` before training."
        )

    configured_id = model.get("configured_id")
    allow_fallback = model.get("allow_silent_fallback")
    if model.get("error"):
        strict_failures.append(str(model["error"]))
    if not configured_id:
        strict_failures.append("configs/model.yaml is missing model.default_id.")
    elif configured_id != DEFAULT_MODEL_ID:
        warnings.append(
            f"Configured model is {configured_id}. "
            f"The repository default is {DEFAULT_MODEL_ID}. "
            "doctor does not change this selection."
        )
    if allow_fallback is not False:
        strict_failures.append(
            "configs/model.yaml allow_silent_fallback must be false. "
            f"Found {allow_fallback!r}."
        )
    if model.get("trust_remote_code") is True:
        strict_failures.append(
            "configs/model.yaml trust_remote_code must stay false so remote "
            "model code is not executed."
        )

    return HardwareReport(
        platform={
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "executable": sys.executable,
        },
        gpu=_gpu_dict(gpu),
        memory={
            "ram_total_bytes": memory.ram_total_bytes,
            "ram_available_bytes": memory.ram_available_bytes,
            "disk_path": memory.disk_path,
            "disk_total_bytes": memory.disk_total_bytes,
            "disk_free_bytes": memory.disk_free_bytes,
        },
        precision=precision,
        dependencies=[asdict(item) for item in packages],
        model={
            "configured_id": configured_id,
            "allow_silent_fallback": allow_fallback,
            "trust_remote_code": model.get("trust_remote_code"),
        },
        documented_target={
            "gpu": DOCUMENTED_TARGET_GPU,
            "vram_bytes": DOCUMENTED_TARGET_VRAM_BYTES,
            "note": (
                "Configs assume a 12 GiB single-GPU budget. Measured VRAM is "
                "reported separately. The model id is not changed to fit VRAM."
            ),
        },
        warnings=warnings,
        strict_failures=strict_failures,
    )


def collect_hardware_report(project_root: Path | None = None) -> HardwareReport:
    root = project_root or find_project_root()
    return build_hardware_report(
        gpu=probe_gpu(),
        memory=probe_memory(root),
        packages=probe_packages(),
        model=read_model_selection(root / "configs" / "model.yaml"),
        training_precision=read_training_precision(root / "configs" / "training.yaml"),
    )
