"""Load held-out tasks and score one model completion.

HumanEval and MBPP answers stay in the evaluation files. They are not written
into the training split by this module.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pyarrow.parquet as pq

from bistuncoder.evaluation.code_quality import extract_code, python_syntax_valid, static_matches
from bistuncoder.evaluation.sandbox import SandboxResult, SandboxUnavailable, run_python


def load_custom_tasks(project_root: Path) -> list[dict]:
    path = project_root / "datasets" / "evaluation" / "custom" / "tasks.jsonl"
    tasks = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            tasks.append(json.loads(line))
    return tasks


def load_humaneval(project_root: Path, limit: int | None) -> list[dict]:
    path = (
        project_root
        / "datasets"
        / "evaluation"
        / "humaneval"
        / "openai_humaneval"
        / "test-00000-of-00001.parquet"
    )
    rows = pq.ParquetFile(path).read().to_pylist()
    rows.sort(key=lambda row: int(str(row["task_id"]).split("/")[-1]))
    if limit is not None:
        rows = rows[:limit]
    tasks = []
    for row in rows:
        tasks.append(
            {
                "id": row["task_id"],
                "suite": "humaneval",
                "language": "python",
                "prompt": (
                    "Complete this Python function. Put the full function in one "
                    f"python code block.\n\n{row['prompt']}"
                ),
                "execution": "python",
                "entry_point": row["entry_point"],
                "humaneval_prompt": row["prompt"],
                "humaneval_test": row["test"],
            }
        )
    return tasks


def load_mbpp(project_root: Path, limit: int | None) -> list[dict]:
    path = (
        project_root
        / "datasets"
        / "evaluation"
        / "mbpp"
        / "sanitized"
        / "test-00000-of-00001.parquet"
    )
    rows = pq.ParquetFile(path).read().to_pylist()
    rows.sort(key=lambda row: int(row["task_id"]))
    if limit is not None:
        rows = rows[:limit]
    tasks = []
    for row in rows:
        tests = "\n".join(row["test_list"])
        imports = "\n".join(row.get("test_imports") or [])
        name_match = re.search(r"assert\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", tests)
        function_name = name_match.group(1) if name_match else None
        name_line = f"Name the function {function_name}.\n" if function_name else ""
        tasks.append(
            {
                "id": f"mbpp/{row['task_id']}",
                "suite": "mbpp",
                "language": "python",
                "prompt": (
                    f"{row['prompt']}\n\n{name_line}"
                    "Put the full Python function in one python code block."
                ),
                "execution": "python",
                "mbpp_tests": f"{imports}\n{tests}".strip(),
            }
        )
    return tasks


def load_held_out(project_root: Path, limit: int | None) -> list[dict]:
    path = project_root / "datasets" / "processed" / "starter" / "test.jsonl"
    if not path.is_file():
        return []
    tasks = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        user = next(
            message["content"]
            for message in record["messages"]
            if message["role"] == "user"
        )
        tasks.append(
            {
                "id": f"held_out/{record['provenance']['source_id']}",
                "suite": "held_out",
                "language": record["provenance"].get("language") or "unknown",
                "prompt": user,
                "execution": "static",
            }
        )
    if limit is not None and len(tasks) > limit > 0:
        tasks = [tasks[int(index * len(tasks) / limit)] for index in range(limit)]
    return tasks


def build_python_program(task: dict, completion: str) -> str:
    code = extract_code(completion, "python")
    if task["suite"] == "humaneval":
        if f"def {task['entry_point']}" not in code:
            code = task["humaneval_prompt"].rstrip() + "\n" + code
        return f"{code.rstrip()}\n\n{task['humaneval_test']}\ncheck({task['entry_point']})\n"
    if task["suite"] == "mbpp":
        return f"{code.rstrip()}\n\n{task['mbpp_tests']}\n"
    tests = task.get("tests") or ""
    return f"{code.rstrip()}\n\n{tests}\n"


def score_completion(task: dict, completion: str, *, execute: bool) -> dict:
    """Score one completion. Python tests run only inside the sandbox."""
    language = task.get("language") or "python"
    code = extract_code(completion, language if language != "python" else "python")
    syntax = None
    if language == "python" or task.get("execution") == "python" or "```python" in completion.lower():
        syntax = python_syntax_valid(extract_code(completion, "python"))
    static_ok = None
    if task.get("static_contains"):
        static_ok = static_matches(
            completion,
            task["static_contains"],
            task.get("static_excludes"),
        )
    execution = None
    if task.get("execution") == "python":
        if not execute:
            execution = {"ran": False, "passed": None, "reason": "dynamic execution disabled"}
        else:
            try:
                result = run_python(build_python_program(task, completion))
            except SandboxUnavailable as exc:
                execution = {"ran": False, "passed": None, "reason": str(exc)}
            else:
                execution = _execution_record(result)
    passed = _task_passed(task, syntax, static_ok, execution)
    return {
        "id": task["id"],
        "suite": task["suite"],
        "syntax_valid": syntax,
        "static_ok": static_ok,
        "execution": execution,
        "passed": passed,
        "completion_preview": completion[:1000],
    }


def _execution_record(result: SandboxResult) -> dict:
    return {
        "ran": True,
        "passed": result.passed,
        "returncode": result.returncode,
        "timed_out": result.timed_out,
        "sandbox": result.sandbox,
        "stderr_preview": result.stderr[:500],
    }


def _task_passed(task: dict, syntax, static_ok, execution) -> bool | None:
    if task.get("execution") == "python":
        if not execution or not execution.get("ran"):
            return syntax
        return bool(execution.get("passed"))
    if static_ok is not None:
        return bool(static_ok)
    return syntax
