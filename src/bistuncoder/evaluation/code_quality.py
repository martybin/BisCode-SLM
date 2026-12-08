"""Static checks for generated code. These checks do not execute it."""

from __future__ import annotations

import ast
import re
import textwrap

from bistuncoder.data.filtering import repetition_reason

_CLOSED_FENCE = re.compile(r"```([A-Za-z0-9_+-]*)[ \t]*\n(.*?)```", re.DOTALL)
_OPEN_FENCE = re.compile(r"```([A-Za-z0-9_+-]*)[ \t]*\n(.*)\Z", re.DOTALL)


def extract_code(text: str, language: str = "python") -> str:
    """Return the first matching fenced block, even if a later fence is cut off."""
    blocks = _CLOSED_FENCE.findall(text)
    if not blocks:
        opened = _OPEN_FENCE.search(text)
        blocks = [opened.groups()] if opened else []
    if not blocks:
        return text.strip()
    wanted = {language.lower(), ""}
    if language.lower() == "python":
        wanted.update({"py", "python3"})
    for name, body in blocks:
        if name.lower() in wanted:
            return body.strip()
    return blocks[-1][1].strip()


def python_syntax_valid(code: str) -> bool:
    candidate = code.strip()
    if not candidate:
        return False
    for version in (candidate, textwrap.dedent(candidate)):
        try:
            ast.parse(version)
        except SyntaxError:
            continue
        else:
            return True
    return False


def is_repetitive(text: str) -> bool:
    return repetition_reason(text) == "repetitive"


def static_matches(text: str, required: list[str], forbidden: list[str] | None = None) -> bool:
    folded = text.lower()
    if any(item.lower() not in folded for item in required):
        return False
    if forbidden and any(item.lower() in folded for item in forbidden):
        return False
    return True
