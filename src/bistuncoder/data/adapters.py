"""Map local dataset rows into the shared chat schema.

Field names were taken from the files under datasets/raw. Nothing here runs
the code stored in those rows.
"""

from __future__ import annotations

from bistuncoder.data.schemas import Sample

FENCE_LANGUAGE = {
    "python": "python",
    "javascript": "javascript",
    "typescript": "typescript",
    "go": "go",
    "php": "php",
}


class Mapped:
    def __init__(self, sample: Sample | None, reason: str | None = None):
        self.sample = sample
        self.reason = reason


def _sample(
    *,
    user: str,
    assistant: str,
    source: str,
    source_id: str,
    group_id: str,
    language: str | None,
    weight: float,
    extra: dict | None = None,
) -> Sample:
    return Sample(
        messages=[
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ],
        source=source,
        source_id=source_id,
        group_id=group_id,
        language=language,
        weight=weight,
        extra=extra or {},
    )


def map_magicoder(row: dict, *, weight: float) -> Mapped:
    problem = row.get("problem")
    solution = row.get("solution")
    if not isinstance(problem, str) or not isinstance(solution, str):
        return Mapped(None, "missing_fields")
    language = row.get("lang")
    language = language if isinstance(language, str) and language else None
    source_id = str(row.get("index", ""))
    if not source_id:
        return Mapped(None, "missing_fields")
    return Mapped(
        _sample(
            user=problem,
            assistant=solution,
            source="magicoder",
            source_id=source_id,
            group_id=f"magicoder:{source_id}",
            language=language,
            weight=weight,
            extra={"dataset": "ise-uiuc/Magicoder-OSS-Instruct-75K"},
        )
    )


def map_opencoder_educational(row: dict, *, weight: float, row_number: int) -> Mapped:
    instruction = row.get("instruction")
    output = row.get("output")
    code = row.get("code") if isinstance(row.get("code"), str) else ""
    if not isinstance(instruction, str) or not instruction.strip():
        return Mapped(None, "missing_fields")
    assistant = output if isinstance(output, str) else ""
    if code.strip() and code.strip() not in assistant:
        assistant = f"{assistant.rstrip()}\n\n```python\n{code.strip()}\n```".strip()
    if not assistant.strip():
        return Mapped(None, "missing_fields")
    source_id = str(row.get("seq_id", row_number))
    return Mapped(
        _sample(
            user=instruction,
            assistant=assistant,
            source="opencoder",
            source_id=f"educational_instruct:{source_id}",
            group_id=f"opencoder:educational_instruct:{source_id}",
            language="python",
            weight=weight,
            extra={
                "dataset": "OpenCoder-LLM/opc-sft-stage2",
                "configuration": "educational_instruct",
            },
        )
    )


def map_opencoder_package(row: dict, *, weight: float, row_number: int) -> Mapped:
    instruction = row.get("instruction")
    output = row.get("output")
    if not isinstance(instruction, str) or not isinstance(output, str):
        return Mapped(None, "missing_fields")
    source_id = str(row_number)
    return Mapped(
        _sample(
            user=instruction,
            assistant=output,
            source="opencoder",
            source_id=f"package_instruct:{source_id}",
            group_id=f"opencoder:package_instruct:{source_id}",
            language=None,
            weight=weight,
            extra={
                "dataset": "OpenCoder-LLM/opc-sft-stage2",
                "configuration": "package_instruct",
                "tag": row.get("tag"),
            },
        )
    )


def map_commitpack(row: dict, *, language: str, weight: float) -> Mapped:
    old = row.get("old_contents")
    new = row.get("new_contents")
    message = row.get("message") if isinstance(row.get("message"), str) else ""
    if not message.strip() and isinstance(row.get("subject"), str):
        message = row["subject"]
    if not isinstance(old, str) or not isinstance(new, str) or not message.strip():
        return Mapped(None, "missing_fields")
    if not new.strip():
        return Mapped(None, "empty")
    if old == new:
        return Mapped(None, "unchanged_file")
    if len(old) + len(new) > 100_000:
        return Mapped(None, "too_long")
    filename = row.get("new_file") or row.get("old_file") or "unknown"
    fence = FENCE_LANGUAGE[language]
    if old.strip():
        user = (
            f"Edit the {language} file `{filename}` so it matches this commit message.\n\n"
            f"Commit message:\n{message.strip()}\n\n"
            f"Existing file:\n```{fence}\n{old.rstrip()}\n```"
        )
    else:
        user = (
            f"Create the {language} file `{filename}` for this commit message.\n\n"
            f"Commit message:\n{message.strip()}"
        )
    assistant = f"```{fence}\n{new.rstrip()}\n```"
    commit = str(row.get("commit") or "")
    path = str(row.get("old_file") or row.get("new_file") or "")
    source_id = f"{language}:{commit}:{path}"
    group_id = f"commitpack:{commit or source_id}"
    return Mapped(
        _sample(
            user=user,
            assistant=assistant,
            source="commitpackft",
            source_id=source_id,
            group_id=group_id,
            language=language,
            weight=weight,
            extra={
                "dataset": "bigcode/commitpackft",
                "commit": commit,
                "license": row.get("license"),
                "file": path,
            },
        )
    )


def map_messages_file(row: dict, *, source: str, weight: float, row_number: int) -> Mapped:
    messages = row.get("messages")
    if not isinstance(messages, list):
        return Mapped(None, "missing_fields")
    user = next(
        (
            message.get("content")
            for message in messages
            if isinstance(message, dict) and message.get("role") == "user"
        ),
        "",
    )
    source_id = f"{source}:{row_number}"
    sample = Sample(
        messages=[
            {"role": message.get("role"), "content": message.get("content")}
            for message in messages
            if isinstance(message, dict)
        ],
        source=source,
        source_id=source_id,
        group_id=source_id,
        language=None,
        weight=weight,
        extra={"dataset": source},
    )
    if isinstance(user, str) and user:
        sample.group_id = f"{source}:{user[:80]}"
    return Mapped(sample)
