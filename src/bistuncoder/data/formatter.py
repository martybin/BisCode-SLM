"""Attach the shared system prompt without changing code or Unicode text."""

from __future__ import annotations

from bistuncoder.data.schemas import Sample


def with_system_prompt(messages: list[dict], system_prompt: str) -> list[dict]:
    cleaned = []
    for message in messages:
        content = message.get("content")
        if not isinstance(content, str):
            continue
        cleaned.append({"role": message.get("role"), "content": content})
    if cleaned and cleaned[0].get("role") == "system":
        cleaned[0] = {"role": "system", "content": system_prompt}
        return cleaned
    return [{"role": "system", "content": system_prompt}, *cleaned]


def apply_system_prompt(sample: Sample, system_prompt: str) -> Sample:
    sample.messages = with_system_prompt(sample.messages, system_prompt)
    return sample
