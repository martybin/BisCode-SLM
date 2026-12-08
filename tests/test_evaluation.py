"""Sandbox isolation and scoring. The base model is not loaded here."""

from __future__ import annotations

import json
from pathlib import Path

from bistuncoder.data.registry import load_data_config
from bistuncoder.evaluation.benchmarks import (
    build_python_program,
    load_custom_tasks,
    score_completion,
)
from bistuncoder.evaluation.code_quality import extract_code, is_repetitive, python_syntax_valid
from bistuncoder.evaluation.comparison import compare_reports
from bistuncoder.evaluation.sandbox import run_python, sandbox_backend
from bistuncoder.utils.hardware import find_project_root

ROOT = find_project_root(Path(__file__).resolve())


def test_bubblewrap_is_available_and_runs_python():
    assert sandbox_backend() == "bubblewrap"
    result = run_python("print(2 + 2)\n")
    assert result.passed
    assert result.stdout.strip() == "4"
    assert result.sandbox == "bubblewrap"


def test_sandbox_cannot_read_a_host_file_or_open_the_network(tmp_path: Path):
    secret = tmp_path / "secret.txt"
    secret.write_text("top-secret", encoding="utf-8")
    read_host = run_python(f"print(open({str(secret)!r}, encoding='utf-8').read())\n")
    assert not read_host.passed
    assert "top-secret" not in read_host.stdout
    networked = run_python(
        "import socket\n"
        "sock = socket.socket()\n"
        "sock.settimeout(2)\n"
        "sock.connect(('1.1.1.1', 80))\n"
        "print('connected')\n",
        wall_seconds=4,
    )
    assert not networked.passed
    assert "connected" not in networked.stdout


def test_extract_code_keeps_the_first_block_when_a_later_fence_is_cut_off():
    text = (
        "توضیح\n```python\ndef max_value(items):\n    return max(items)\n```\n"
        "```python\nprint(max_value([1"
    )
    assert extract_code(text) == "def max_value(items):\n    return max(items)"


def test_extract_code_and_reject_invalid_python():
    text = "Here is the function:\n```python\ndef reverse_words(text):\n    return ' '.join(text.split()[::-1])\n```\n"
    code = extract_code(text)
    assert code.startswith("def reverse_words")
    assert python_syntax_valid(code)
    assert not python_syntax_valid("def broken(:\n    return 1\n")
    assert is_repetitive("\n".join(["same line"] * 10))


def test_custom_tasks_cover_the_configured_suites_and_are_not_training_data():
    tasks = load_custom_tasks(ROOT)
    suites = {task["suite"] for task in tasks}
    assert suites == {
        "python_functions",
        "fastapi",
        "sql",
        "javascript",
        "typescript",
        "golang",
        "laravel",
        "debugging",
        "persian_coding",
    }
    config = load_data_config(ROOT / "configs" / "datasets.yaml")
    for spec in config["datasets"].values():
        location = str(spec.get("path") or spec.get("local_path") or "")
        assert "evaluation/custom" not in location
    persian = next(task for task in tasks if task["suite"] == "persian_coding")
    assert "max_value" in persian["prompt"]
    assert "is_prime" not in persian["prompt"]


def test_a_correct_python_completion_passes_in_the_sandbox():
    task = {
        "id": "unit/add",
        "suite": "python_functions",
        "language": "python",
        "execution": "python",
        "tests": "assert add(1, 2) == 3\n",
    }
    completion = "```python\ndef add(a, b):\n    return a + b\n```"
    scored = score_completion(task, completion, execute=True)
    assert scored["syntax_valid"] is True
    assert scored["passed"] is True
    assert scored["execution"]["sandbox"] == "bubblewrap"
    program = build_python_program(task, completion)
    assert "assert add(1, 2) == 3" in program


def _sample(task_id: str, suite: str, passed):
    return {"id": task_id, "suite": suite, "passed": passed}


def _report(passed_by_suite: dict, *, limit: int = 5, adapter: str | None = None) -> dict:
    suites = {}
    for name, rows in passed_by_suite.items():
        samples = [_sample(task_id, name, value) for task_id, value in rows]
        scored = [sample["passed"] for sample in samples if isinstance(sample["passed"], bool)]
        suites[name] = {
            "n": len(samples),
            "passed": sum(1 for value in scored if value),
            "samples": samples,
            "repetition_rate": 0.0,
        }
    return {
        "model_id": "Qwen/Qwen2.5-Coder-7B-Instruct",
        "adapter": adapter,
        "limit": limit,
        "max_new_tokens": 256,
        "english_custom_pass_rate": 1.0,
        "persian_custom_pass_rate": 1.0,
        "tokens_per_second": 20.0,
        "suites": suites,
    }


def test_static_sql_score_and_single_report_comparison():
    task = {
        "id": "sql/active_accounts",
        "suite": "sql",
        "language": "sql",
        "execution": "static",
        "static_contains": ["select", "name", "from", "accounts"],
    }
    scored = score_completion(
        task,
        "SELECT name FROM accounts WHERE active = 1;",
        execute=True,
    )
    assert scored["passed"] is True
    assert scored["execution"] is None
    comparison = compare_reports({"model_id": "Qwen/Qwen2.5-Coder-7B-Instruct"}, None)
    assert comparison["compared"] is False
    assert comparison["improved"] is None


def test_comparison_counts_only_shared_scored_tasks():
    rows = {
        "humaneval": [("HumanEval/0", True), ("HumanEval/1", False)],
        "mbpp": [("mbpp/11", True)],
        "custom": [("persian_coding/max_value", True)],
        "held_out": [("held_out/a", True), ("held_out/b", None)],
    }
    base = _report(rows)
    gained = _report(
        {
            **rows,
            "humaneval": [("HumanEval/0", True), ("HumanEval/1", True)],
            "held_out": [("held_out/a", False), ("held_out/b", None)],
        },
        adapter="adapters/smoke",
    )
    comparison = compare_reports(base, gained)
    assert comparison["compared"] is True
    assert comparison["improved"] is True
    assert comparison["regressed"] is False
    assert comparison["base_passed"] == 3
    assert comparison["adapted_passed"] == 4
    assert comparison["gained"] == ["HumanEval/1"]
    assert comparison["suites"]["held_out"]["lost"] == ["held_out/a"]

    lost = _report(
        {**rows, "mbpp": [("mbpp/11", False)]},
        adapter="adapters/smoke",
    )
    regression = compare_reports(base, lost)
    assert regression["improved"] is False
    assert regression["regressed"] is True
    assert regression["lost"] == ["mbpp/11"]

    mixed = _report(
        {
            **rows,
            "humaneval": [("HumanEval/0", True), ("HumanEval/1", True)],
            "mbpp": [("mbpp/11", False)],
        },
        adapter="adapters/smoke",
    )
    both = compare_reports(base, mixed)
    assert both["compared"] is True
    assert both["improved"] is False
    assert both["regressed"] is False
    assert both["gained"] == ["HumanEval/1"]
    assert both["lost"] == ["mbpp/11"]


def test_comparison_refuses_a_different_limit_or_task_list():
    rows = {
        "humaneval": [("HumanEval/0", True)],
        "mbpp": [("mbpp/11", True)],
        "custom": [("persian_coding/max_value", True)],
        "held_out": [("held_out/a", None)],
    }
    base = _report(rows, limit=5)
    other_limit = _report(rows, limit=10, adapter="adapters/smoke")
    refused = compare_reports(base, other_limit)
    assert refused["compared"] is False
    assert refused["improved"] is None
    assert "limits differ" in refused["reason"]

    other_tasks = _report(
        {**rows, "humaneval": [("HumanEval/9", True)]},
        adapter="adapters/smoke",
    )
    refused_tasks = compare_reports(base, other_tasks)
    assert refused_tasks["compared"] is False
    assert "task ids differ" in refused_tasks["reason"]
