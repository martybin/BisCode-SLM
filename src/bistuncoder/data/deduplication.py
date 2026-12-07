"""Exact and near-duplicate detection over instruction text."""

from __future__ import annotations

import hashlib
import re

_WORD_RE = re.compile(r"\w+", re.UNICODE)


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def exact_key(user: str, assistant: str) -> str:
    digest = hashlib.sha256(normalize_text(user).encode("utf-8")).hexdigest()
    return digest


def response_key(assistant: str) -> str | None:
    normalized = normalize_text(assistant)
    if len(normalized) < 120:
        return None
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def _tokens(text: str) -> list[str]:
    return _WORD_RE.findall(text.lower())


def simhash(text: str) -> int | None:
    tokens = _tokens(text)
    if len(tokens) < 6:
        return None
    grams = (
        [" ".join(tokens)]
        if len(tokens) < 4
        else [" ".join(tokens[index : index + 4]) for index in range(len(tokens) - 3)]
    )
    bits = [0] * 64
    for gram in grams:
        value = int(hashlib.md5(gram.encode("utf-8")).hexdigest()[:16], 16)
        for index in range(64):
            bits[index] += 1 if (value >> index) & 1 else -1
    fingerprint = 0
    for index, bit in enumerate(bits):
        if bit >= 0:
            fingerprint |= 1 << index
    return fingerprint


class DuplicateIndex:
    """Drop repeated instructions, long repeated answers, and close paraphrases."""

    def __init__(self, hamming: int = 3):
        self.hamming = hamming
        self.instructions: set[str] = set()
        self.responses: set[str] = set()
        self.bands: list[dict[int, list[int]]] = [{} for _ in range(4)]

    def reason(self, user: str, assistant: str) -> str | None:
        instruction = exact_key(user, assistant)
        if instruction in self.instructions:
            return "duplicate"
        answer = response_key(assistant)
        if answer is not None and answer in self.responses:
            return "duplicate"
        fingerprint = simhash(user)
        if fingerprint is not None and self._near(fingerprint):
            return "near_duplicate"
        self.instructions.add(instruction)
        if answer is not None:
            self.responses.add(answer)
        if fingerprint is not None:
            self._remember(fingerprint)
        return None

    def _near(self, fingerprint: int) -> bool:
        for band_index in range(4):
            band = (fingerprint >> (16 * band_index)) & 0xFFFF
            for previous in self.bands[band_index].get(band, []):
                if (fingerprint ^ previous).bit_count() <= self.hamming:
                    return True
        return False

    def _remember(self, fingerprint: int) -> None:
        for band_index in range(4):
            band = (fingerprint >> (16 * band_index)) & 0xFFFF
            bucket = self.bands[band_index].setdefault(band, [])
            if len(bucket) < 32:
                bucket.append(fingerprint)
