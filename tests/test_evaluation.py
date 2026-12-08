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
