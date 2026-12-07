"""Shared conversational record shape for supervised fine-tuning."""

from __future__ import annotations

from dataclasses import dataclass, field

ALLOWED_ROLES = ("system", "user", "assistant")


@dataclass
class Sample:
    messages: list[dict]
    source: str
    source_id: str
    group_id: str
    language: str | None = None
    weight: float = 1.0
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        provenance = {
            "source": self.source,
            "source_id": self.source_id,
            "group_id": self.group_id,
            "language": self.language,
            "weight": self.weight,
        }
        provenance.update(self.extra)
        return {"messages": self.messages, "provenance": provenance}


def validate_messages(messages) -> list[str]:
    """Return structural errors. An empty list means the conversation is usable."""
    errors: list[str] = []
    if not isinstance(messages, list) or not messages:
        return ["messages must be a non-empty list"]
    seen_system = False
    seen_user = False
    previous = None
    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            errors.append(f"message {index} is not an object")
            continue
        role = message.get("role")
        content = message.get("content")
        if role not in ALLOWED_ROLES:
            errors.append(f"message {index} has role {role!r}")
            continue
        if not isinstance(content, str) or not content.strip():
            errors.append(f"message {index} has empty content")
            continue
        if role == "system":
            if index != 0 or seen_system:
                errors.append("system message must be a single first turn")
            seen_system = True
        elif role == "user":
            seen_user = True
            if previous == "user":
                errors.append("two user messages in a row")
        elif role == "assistant":
            if not seen_user:
                errors.append("assistant message before a user message")
            if previous == "assistant":
                errors.append("two assistant messages in a row")
        previous = role
    if not seen_user:
        errors.append("missing user message")
    if previous != "assistant":
        errors.append("conversation must end with an assistant message")
    return errors


def validate_record(record: dict) -> list[str]:
    if not isinstance(record, dict):
        return ["record is not an object"]
    errors = validate_messages(record.get("messages"))
    provenance = record.get("provenance")
    if not isinstance(provenance, dict):
        errors.append("missing provenance")
        return errors
    for key in ("source", "source_id", "group_id"):
        if not provenance.get(key):
            errors.append(f"provenance.{key} is missing")
    return errors
