"""Pack a local JSONL corpus into training rows.

The validation path is rejected. Rows are stored as tensors so a 46-million-token
corpus does not keep a Python integer per token.
"""

from __future__ import annotations

from pathlib import Path

import torch

from codeslm.tokenizer.bpe import CodeTokenizer
from codeslm.tokenizer.cli import read_jsonl_contents
from codeslm.training.trainer import IGNORE_INDEX, Batch

def pack_jsonl(
    path: Path,
    tokenizer: CodeTokenizer,
    *,
    seq_len: int,
    limit_documents: int | None = None,
) -> dict[str, torch.Tensor]:
    """Encode documents and pack them to fixed-length rows."""
    if seq_len < 2:
        raise ValueError("seq_len must be at least 2")
    documents = read_jsonl_contents(path)
    if limit_documents is not None:
        documents = documents[:limit_documents]
    pad_id = tokenizer.token_id("pad")
    columns: dict[str, list[torch.Tensor]] = {
        "input_ids": [],
        "labels": [],
        "attention_mask": [],
        "position_ids": [],
        "block_ids": [],
    }
    current_ids: list[int] = []
    current_positions: list[int] = []
    current_blocks: list[int] = []
    next_block = 0

    def emit() -> None:
        gap = seq_len - len(current_ids)
        ids = current_ids + [pad_id] * gap
        positions = current_positions + [0] * gap
        blocks = current_blocks + [-1] * gap
        mask = [1] * len(current_ids) + [0] * gap
        labels = [_label_at(ids, blocks, mask, index, seq_len) for index in range(seq_len)]
        columns["input_ids"].append(torch.tensor(ids, dtype=torch.long))
        columns["labels"].append(torch.tensor(labels, dtype=torch.long))
        columns["attention_mask"].append(torch.tensor(mask, dtype=torch.long))
        columns["position_ids"].append(torch.tensor(positions, dtype=torch.long))
        columns["block_ids"].append(torch.tensor(blocks, dtype=torch.long))
        current_ids.clear()
        current_positions.clear()
        current_blocks.clear()

    for text in documents:
        row = tokenizer.encode(text, add_eos=True)
        if not row:
            continue
        offset = 0
        block = next_block
        next_block += 1
        while offset < len(row):
            space = seq_len - len(current_ids)
            if space == 0:
                emit()
                space = seq_len
            take = min(space, len(row) - offset)
            for step in range(take):
                current_ids.append(row[offset + step])
                current_positions.append(offset + step)
                current_blocks.append(block)
            offset += take
            if len(current_ids) == seq_len:
                emit()
    if current_ids:
        emit()
    if not columns["input_ids"]:
        raise ValueError("corpus packed to zero rows")
    return {name: torch.stack(values) for name, values in columns.items()}


def iterate_batches(
    packed: dict[str, torch.Tensor],
    *,
    micro_batch_size: int,
    start_row: int = 0,
):
    """Yield micro-batches from ``start_row`` so a resumed run can skip finished rows."""
    count = packed["input_ids"].shape[0]
    row = start_row
    while row < count:
        end = min(row + micro_batch_size, count)
        yield Batch(
            input_ids=packed["input_ids"][row:end],
            labels=packed["labels"][row:end],
            attention_mask=packed["attention_mask"][row:end],
            position_ids=packed["position_ids"][row:end],
            block_ids=packed["block_ids"][row:end],
        )
        row = end


def _label_at(ids: list[int], blocks: list[int], mask: list[int], index: int, seq_len: int) -> int:
    if index + 1 >= seq_len or mask[index] == 0 or mask[index + 1] == 0:
        return IGNORE_INDEX
    if blocks[index] < 0 or blocks[index] != blocks[index + 1]:
        return IGNORE_INDEX
    return ids[index + 1]
