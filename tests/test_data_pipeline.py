"""Schema, mapping, cleaning, duplicates, Persian text, and leakage."""

from __future__ import annotations

import json
from pathlib import Path

from bistuncoder.data.adapters import map_commitpack, map_magicoder, map_messages_file, map_opencoder_educational
from bistuncoder.data.cleaning import screen_sample
from bistuncoder.data.contamination import ContaminationIndex
from bistuncoder.data.deduplication import DuplicateIndex, normalize_text
from bistuncoder.data.formatter import with_system_prompt
from bistuncoder.data.registry import allocate_ints, load_data_config, profile_caps
from bistuncoder.data.schemas import Sample, validate_messages, validate_record
from bistuncoder.data.splitting import assign_splits, split_name
from bistuncoder.utils.hardware import find_project_root

ROOT = find_project_root(Path(__file__).resolve())
SYSTEM = "You are BistunCoder, an expert coding assistant."


def _tokens(messages: list[dict]) -> int:
    return sum(len(message["content"]) for message in messages) // 4


def _sample(user: str, assistant: str, source_id: str = "1", group_id: str | None = None) -> Sample:
    return Sample(
        messages=with_system_prompt(
            [
                {"role": "user", "content": user},
                {"role": "assistant", "content": assistant},
            ],
            SYSTEM,
        ),
        source="fixture",
        source_id=source_id,
        group_id=group_id or source_id,
    )


def _screen(sample: Sample, duplicates: DuplicateIndex | None = None, contamination=None, **kwargs):
    return screen_sample(
        sample,
        duplicates=duplicates or DuplicateIndex(),
        token_counter=kwargs.get("token_counter", _tokens),
        max_seq_length=kwargs.get("max_seq_length", 1024),
        contamination=contamination,
        require_code_block=kwargs.get("require_code_block", True),
        strict_secrets=kwargs.get("strict_secrets", False),
    )


def test_magicoder_fields_map_to_user_and_assistant():
    mapped = map_magicoder(
        {
            "index": 7,
            "lang": "python",
            "problem": "Write a function.",
            "solution": "```python\ndef reverse_string(value):\n    return value[::-1]\n```",
        },
        weight=5,
    )
    sample = mapped.sample
    assert sample is not None
    assert sample.messages[0]["content"] == "Write a function."
    assert "return value[::-1]" in sample.messages[1]["content"]
    assert sample.language == "python"
    assert sample.source == "magicoder"
    assert "    return value[::-1]" in sample.messages[1]["content"]


def test_opencoder_educational_uses_instruction_and_output():
    mapped = map_opencoder_educational(
        {
            "seq_id": 3,
            "instruction": "Write a palindrome check.",
            "output": "Use slicing.",
            "code": "def is_palindrome(s):\n    return s == s[::-1]",
        },
        weight=3,
        row_number=1,
    )
    sample = mapped.sample
    assert sample is not None
    assert sample.messages[0]["content"] == "Write a palindrome check."
    assert "def is_palindrome" in sample.messages[1]["content"]
    assert sample.extra["configuration"] == "educational_instruct"


def test_commitpack_keeps_the_commit_message_and_the_edit():
    mapped = map_commitpack(
        {
            "commit": "abc",
            "old_file": "app.py",
            "new_file": "app.py",
            "old_contents": "def value():\n    return 1\n",
            "new_contents": "def value():\n    return 2\n",
            "message": "Declare queues when broker is instantiated\n",
            "lang": "Python",
            "license": "bsd-3-clause",
        },
        language="python",
        weight=2,
    )
    sample = mapped.sample
    assert sample is not None
    user = sample.messages[0]["content"]
    assistant = sample.messages[1]["content"]
    assert "Declare queues when broker is instantiated" in user
    assert "Fix the bug" not in user
    assert "return 1" in user
    assert "return 2" in assistant
    assert sample.group_id == "commitpack:abc"
    assert sample.extra["license"] == "bsd-3-clause"


def test_unchanged_commit_is_rejected():
    mapped = map_commitpack(
        {
            "commit": "abc",
            "old_contents": "same\n",
            "new_contents": "same\n",
            "message": "touch file",
        },
        language="python",
        weight=1,
    )
    assert mapped.sample is None
    assert mapped.reason == "unchanged_file"


def test_role_sequence_rejects_assistant_before_user():
    errors = validate_messages(
        [
            {"role": "assistant", "content": "def f():\n    return 1"},
            {"role": "user", "content": "write a function"},
        ]
    )
    assert any("before a user" in error for error in errors)


def test_empty_and_secret_and_python_syntax_filters():
    duplicates = DuplicateIndex()
    empty = _sample("Write code", "   ")
    assert _screen(empty, duplicates, require_code_block=False) == "invalid_roles"
    secret = _sample(
        "Show the key",
        "```python\nkey = '-----BEGIN PRIVATE KEY-----\\nabc\\n'\n```",
    )
    # The assistant fence is not valid python and also contains a private key.
    reason = _screen(secret, duplicates)
    assert reason in {"sensitive", "invalid_python"}
    broken = _sample("Write code", "```python\ndef broken(:\n    return 1\n```")
    assert _screen(broken, duplicates) == "invalid_python"
    valid = _sample("Write code", "```python\ndef value():\n    return 1\n```")
    assert _screen(valid, duplicates) is None


def test_exact_and_near_duplicates():
    duplicates = DuplicateIndex()
    first = _sample("Write a function that reverses a string", "```python\ndef rev(v):\n    return v[::-1]\n```", "a")
    assert _screen(first, duplicates) is None
    second = _sample("Write a function that reverses a string", "```python\ndef rev(v):\n    return v[::-1]\n```", "b")
    assert _screen(second, duplicates) == "duplicate"
    words = " ".join(f"token{index}" for index in range(40))
    changed = " ".join(f"token{index}" for index in range(39)) + " tokenX"
    user_a = f"Implement the following specification. {words}"
    user_b = f"Implement the following specification. {changed}"
    assistant = "```python\ndef value():\n    return 1\n```"
    near = DuplicateIndex()
    assert _screen(_sample(user_a, assistant, "n1"), near) is None
    assert _screen(_sample(user_b, assistant, "n2"), near) == "near_duplicate"
    assert normalize_text("A\n  B") == "a b"


def test_persian_unicode_and_indentation_round_trip(tmp_path: Path):
    mapped = map_messages_file(
        {
            "messages": [
                {"role": "user", "content": "یک تابع پایتون برای تشخیص عدد اول بنویس."},
                {
                    "role": "assistant",
                    "content": "def is_prime(n):\n    if n < 2:\n        return False\n    return True",
                },
            ]
        },
        source="persian_coding",
        weight=1,
        row_number=0,
    )
    sample = mapped.sample
    assert sample is not None
    sample.messages = with_system_prompt(sample.messages, SYSTEM)
    assert _screen(sample, require_code_block=False) is None
    path = tmp_path / "persian.jsonl"
    path.write_text(json.dumps(sample.to_dict(), ensure_ascii=False) + "\n", encoding="utf-8")
    raw = path.read_text(encoding="utf-8")
    assert "تشخیص عدد اول" in raw
    assert "\\u" not in raw
    restored = json.loads(raw)
    assert "    if n < 2:" in restored["messages"][2]["content"]
    assert validate_record(restored) == []


def test_grouped_split_is_stable_and_does_not_leak():
    samples = []
    for index in range(6):
        group = "same" if index < 2 else f"group-{index}"
        samples.append(
            Sample(
                messages=[{"role": "user", "content": "x"}, {"role": "assistant", "content": "y"}],
                source="fixture",
                source_id=str(index),
                group_id=group,
            )
        )
    first = assign_splits(samples, seed=42, val_ratio=0.05, test_ratio=0.05)
    second = assign_splits(samples, seed=42, val_ratio=0.05, test_ratio=0.05)
    assert [sample.source_id for rows in first.values() for sample in rows] == [
        sample.source_id for rows in second.values() for sample in rows
    ]
    homes = {}
    for split, rows in first.items():
        for sample in rows:
            assert homes.setdefault(sample.group_id, split) == split
    assert split_name("same", seed=42, val_ratio=0.05, test_ratio=0.05) == split_name(
        "same", seed=42, val_ratio=0.05, test_ratio=0.05
    )


def test_benchmark_ngram_detects_a_copied_prompt():
    prompt = (
        "from typing import List\n\n"
        "def has_close_elements(numbers: List[float], threshold: float) -> bool:\n"
        "    Check if in given list of numbers, are any two numbers closer to each other"
    )
    index = ContaminationIndex([prompt])
    copied = _sample(prompt, "```python\ndef has_close_elements(numbers):\n    return False\n```")
    assert _screen(copied, contamination=index) == "benchmark_contamination"
    original = _sample(
        "Write a function that adds two integers.",
        "```python\ndef add(a, b):\n    return a + b\n```",
    )
    assert _screen(original, contamination=index) is None


def test_profile_caps_follow_weights_and_leave_stack_smol_out():
    config = load_data_config(ROOT / "configs" / "datasets.yaml")
    assert config["datasets"]["stack_smol"]["enabled"] is False
    caps = profile_caps(config, "starter", reserved=1)
    assert caps["persian_coding"] is None
    assert caps["magicoder"] + caps["opencoder"] + caps["commitpackft"] == 2999
    assert caps["magicoder"] > caps["opencoder"] > caps["commitpackft"]
    assigned = allocate_ints(3000, {"magicoder": 5, "opencoder": 3, "commitpackft": 2}, {
        "magicoder": 5000,
        "opencoder": 3000,
        "commitpackft": 2000,
    })
    assert assigned == {"magicoder": 1500, "opencoder": 900, "commitpackft": 600}


def test_local_benchmarks_build_an_overlap_index():
    from bistuncoder.data.contamination import load_benchmark_texts

    texts = load_benchmark_texts(ROOT)
    assert any("has_close_elements" in text for text in texts)
    assert len(texts) > 100


def test_overlong_sample_is_dropped_instead_of_truncated():
    sample = _sample(
        "Write a long function",
        "```python\ndef value():\n    return 1\n```",
    )
    reason = _screen(sample, token_counter=lambda messages: 5000, max_seq_length=1024)
    assert reason == "too_long"
    assert sample.messages[-1]["content"].startswith("```python")
