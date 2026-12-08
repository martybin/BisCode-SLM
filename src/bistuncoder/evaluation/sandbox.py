"""Run untrusted Python in a bubblewrap sandbox.

The sandbox has no network, no host home directory, a private temp dir,
a memory cap, a CPU cap, a process cap, and a wall-clock timeout.
If bubblewrap is missing, callers must skip dynamic execution.
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path


class SandboxUnavailable(RuntimeError):
    """Dynamic execution cannot be isolated on this machine."""


@dataclass(frozen=True)
class SandboxResult:
    returncode: int
    stdout: str
    stderr: str
    timed_out: bool
    sandbox: str

    @property
    def passed(self) -> bool:
        return self.returncode == 0 and not self.timed_out


def sandbox_backend() -> str | None:
    if shutil.which("bwrap") and shutil.which("prlimit") and shutil.which("timeout"):
        return "bubblewrap"
    return None


def run_python(
    code: str,
    *,
    wall_seconds: int = 8,
    cpu_seconds: int = 5,
    memory_bytes: int = 512 * 1024**2,
    nproc: int = 32,
) -> SandboxResult:
    if sandbox_backend() is None:
        raise SandboxUnavailable(
            "bubblewrap, prlimit, and timeout are required before executing generated code."
        )
    with tempfile.TemporaryDirectory(prefix="bistun-sandbox-") as directory:
        work = Path(directory)
        (work / "main.py").write_text(code, encoding="utf-8")
        command = [
            "bwrap",
            "--unshare-all",
            "--die-with-parent",
            "--new-session",
            "--ro-bind",
            "/usr",
            "/usr",
            "--ro-bind",
            "/lib",
            "/lib",
            "--ro-bind-try",
            "/lib64",
            "/lib64",
            "--tmpfs",
            "/tmp",
            "--proc",
            "/proc",
            "--dev",
            "/dev",
            "--bind",
            str(work),
            "/work",
            "--chdir",
            "/work",
            "--clearenv",
            "--setenv",
            "PATH",
            "/usr/bin",
            "--setenv",
            "HOME",
            "/tmp",
            "--setenv",
            "LANG",
            "C.UTF-8",
            "--setenv",
            "PYTHONNOUSERSITE",
            "1",
            "--setenv",
            "PYTHONDONTWRITEBYTECODE",
            "1",
            "timeout",
            "--signal=KILL",
            str(wall_seconds),
            "prlimit",
            f"--as={memory_bytes}",
            f"--cpu={cpu_seconds}",
            f"--nproc={nproc}",
            "--nofile=64",
            "/usr/bin/python3",
            "/work/main.py",
        ]
        try:
            completed = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=wall_seconds + 3,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            return SandboxResult(
                returncode=124,
                stdout=_clip(exc.stdout),
                stderr=_clip(exc.stderr),
                timed_out=True,
                sandbox="bubblewrap",
            )
        timed_out = completed.returncode in {124, 137}
        return SandboxResult(
            returncode=completed.returncode,
            stdout=_clip(completed.stdout),
            stderr=_clip(completed.stderr),
            timed_out=timed_out,
            sandbox="bubblewrap",
        )


def _clip(value) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="replace")
    text = str(value)
    if len(text) > 4000:
        return text[:4000]
    return text
