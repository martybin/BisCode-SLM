"""Screen mapped samples before they enter the training split."""

from __future__ import annotations

from collections.abc import Callable

from bistuncoder.data.deduplication import DuplicateIndex
from bistuncoder.data.filtering import (
    fence_blocks,
    python_fence_reason,
    repetition_reason,
    secret_reason,
)
from bistuncoder.data.schemas import Sample, validate_messages

TokenCounter = Callable[[list[dict]], int]


def user_and_assistant(sample: Sample) -> tuple[str, str]:
    users = [message["content"] for message in sample.messages if message["role"] == "user"]
    assistants = [
        message["content"] for message in sample.messages if message["role"] == "assistant"
    ]
    return "\n".join(users), "\n".join(assistants)


def screen_sample(
    sample: Sample,
    *,
    duplicates: DuplicateIndex,
    token_counter: TokenCounter,
    max_seq_length: int,
    contamination,
    require_code_block: bool,
    strict_secrets: bool,
) -> str | None:
    """Return a reject reason, or None when the sample is kept.

    Over-long conversations are dropped whole. The assistant is not truncated.
    """
    errors = validate_messages(sample.messages)
    if errors:
        return "invalid_roles"
    user, assistant = user_and_assistant(sample)
    if not user.strip() or not assistant.strip():
        return "empty"
    if "\x00" in user or "\x00" in assistant:
        return "binary"
    combined = f"{user}\n{assistant}"
    if secret_reason(combined, strict=strict_secrets):
        return "sensitive"
    if len(combined) > 100_000:
        return "too_long"
    if repetition_reason(assistant):
        return "repetitive"
    blocks = fence_blocks(assistant)
    if blocks is None:
        return "invalid_code_block"
    if require_code_block and not blocks:
        return "missing_code"
    syntax = python_fence_reason(assistant)
    if syntax:
        return syntax
    if contamination is not None and contamination.matches(combined):
        return "benchmark_contamination"
    token_count = token_counter(sample.messages)
    if token_count > max_seq_length:
        return "too_long"
    return duplicates.reason(user, assistant)
