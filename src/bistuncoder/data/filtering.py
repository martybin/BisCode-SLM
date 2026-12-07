"""Quality filters. Source text is never executed."""

from __future__ import annotations

import ast
import re
import textwrap
import warnings
from collections import Counter

FENCE_RE = re.compile(r"```([A-Za-z0-9_+-]*)\n(.*?)```", re.DOTALL)
HIGH_CONFIDENCE_SECRETS = (
    re.compile(r"-----BEGIN (?:RSA |OPENSSH |EC |DSA )?PRIVATE KEY-----"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bghp_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}"),
)
STRICT_SECRETS = (
    re.compile(
        r"(?i)\b(api[_-]?key|secret|password|passwd|token)\b\s*[:=]\s*['\"][^'\"]{8,}['\"]"
    ),
)


def fence_blocks(text: str) -> list[tuple[str, str]] | None:
    """Return closed fences, or None when a fence is left open."""
    if text.count("```") % 2 == 1:
        return None
    return [(language.lower(), body) for language, body in FENCE_RE.findall(text)]


def python_block_parses(body: str) -> bool:
    candidate = body.strip()
    if not candidate:
        return False
    for version in (candidate, textwrap.dedent(candidate)):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", SyntaxWarning)
                ast.parse(version)
        except SyntaxError:
            continue
        else:
            return True
    return False


def secret_reason(text: str, *, strict: bool) -> str | None:
    for pattern in HIGH_CONFIDENCE_SECRETS:
        if pattern.search(text):
            return "sensitive"
    if strict:
        for pattern in STRICT_SECRETS:
            if pattern.search(text):
                return "sensitive"
    return None


def repetition_reason(text: str) -> str | None:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if len(lines) < 8:
        return None
    most_common = Counter(lines).most_common(1)[0][1]
    if most_common / len(lines) >= 0.5:
        return "repetitive"
    return None


def python_fence_reason(text: str) -> str | None:
    blocks = fence_blocks(text)
    if blocks is None:
        return "invalid_code_block"
    for language, body in blocks:
        if language in {"python", "py"} and not python_block_parses(body):
            return "invalid_python"
    return None
