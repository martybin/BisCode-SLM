#!/usr/bin/env python3
"""Complete a few prompts from the one-pass checkpoint and score them.

This does not train and does not download data. Known tasks are executed
against their expected return values. Any other function that parses is called
with zeros so a crash is visible.
"""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch

from codeslm.evaluation import FunctionCase, FunctionTest, check_syntax
from codeslm.evaluation.python_eval import execute_function
from codeslm.inference import generate, load_model
from codeslm.tokenizer.bpe import CodeTokenizer

PROMPTS = (
    (
        "add",
        "def add(a, b):\n    \"\"\"Return the sum of a and b.\"\"\"\n",
        (FunctionTest((1, 2), 3), FunctionTest((2, -1), 1)),
    ),
    (
        "factorial",
        "def factorial(n):\n    if n <= 1:\n        return 1\n",
        (FunctionTest((5,), 120), FunctionTest((1,), 1)),
    ),
    (
        "loop",
        "for i in range(3):\n    ",
        (),
    ),
    (
        "def",
        "def ",
        (),
    ),
)


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(
        root / "configs/model/base.yaml",
        root / "checkpoints/base-one-pass/step_00000705.pt",
        device,
    )
    tokenizer = CodeTokenizer.load(root / "tokenizer/codeparrot-32k")
    samples = []
    for name, prompt, tests in PROMPTS:
        completion = generate(
            model,
            tokenizer,
            prompt,
            max_new_tokens=80,
            temperature=0.0,
        )
        source = prompt + completion.text
        syntax = check_syntax(source)
        record = {
            "name": name,
            "prompt": prompt,
            "completion": completion.text,
            "new_tokens": len(completion.token_ids),
            "stopped_on_eos": completion.stopped_on_eos,
            "syntax_ok": syntax.ok,
            "syntax_error": syntax.error,
            "execution": None,
        }
        if syntax.ok:
            record["execution"] = _execute_parsed(name, source, tests)
        samples.append(record)
        print(f"--- {name} syntax={syntax.ok} tokens={len(completion.token_ids)}")
        print(source)
        if record["execution"] is not None:
            execution = record["execution"]
            print(f"execution {execution['status']} passed {execution['tests_passed']}/{execution['tests']} {execution['error']}")
        print()
    syntax_ok = sum(sample["syntax_ok"] for sample in samples)
    summary = {
        "checkpoint": "checkpoints/base-one-pass/step_00000705.pt",
        "prompts": len(samples),
        "syntax_ok": syntax_ok,
        "syntax_error_rate": (len(samples) - syntax_ok) / len(samples),
        "samples": samples,
    }
    output = root / "logs/base-one-pass/samples.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"syntax_ok {syntax_ok}/{len(samples)}")
    print(f"wrote {output}")
    return 0


def _execute_parsed(name: str, source: str, known_tests: tuple[FunctionTest, ...]) -> dict[str, object]:
    tree = ast.parse(source)
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
    if not functions:
        return {"status": "no_function", "tests": 0, "tests_passed": 0, "error": ""}
    function = functions[0]
    tests = known_tests
    if not tests:
        tests = (FunctionTest(tuple(0 for _ in function.args.args), {"probe": True}),)
    result = execute_function(
        FunctionCase(name=name, source=source, function=function.name, tests=tests),
        timeout=2.0,
    )
    status = result.status
    if not known_tests and status == "failed":
        status = "ran"
    return {
        "function": function.name,
        "status": status,
        "tests": result.tests,
        "tests_passed": result.tests_passed,
        "error": result.error,
    }


if __name__ == "__main__":
    raise SystemExit(main())
