"""Assistant-only labels for conversational supervised fine-tuning.

System and user tokens, and padding, are set to -100. Assistant response tokens
and the assistant end-of-turn token stay in the loss.
"""

from __future__ import annotations

from trl.chat_template_utils import get_training_chat_template


def assistant_labels(tokenizer, messages: list[dict]) -> dict[str, list[int]]:
    template = get_training_chat_template(tokenizer, require_prefix_preservation=False)
    encoded = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        return_dict=True,
        return_assistant_tokens_mask=True,
        chat_template=template,
        add_generation_prompt=False,
    )
    input_ids = [int(token) for token in encoded["input_ids"]]
    mask = [int(flag) for flag in encoded["assistant_masks"]]
    if len(input_ids) != len(mask):
        raise ValueError("Assistant mask length does not match the token ids.")
    if sum(mask) == 0:
        raise ValueError("The sample has no assistant tokens to train on.")
    labels = [token if flag else -100 for token, flag in zip(input_ids, mask, strict=True)]
    return {"input_ids": input_ids, "assistant_masks": mask, "labels": labels}


def fits_without_truncating_assistant(tokenizer, messages: list[dict], max_length: int) -> bool:
    """True when the full conversation, including the assistant response, fits."""
    labeled = assistant_labels(tokenizer, messages)
    return len(labeled["input_ids"]) <= max_length
