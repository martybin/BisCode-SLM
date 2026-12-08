"""Compare a base evaluation report with an adapter report.

A lower training loss is not an improvement. The decision uses HumanEval,
MBPP, and the custom tasks that both reports scored with a pass or a fail.
Held-out syntax checks are listed beside that decision.
"""

from __future__ import annotations

import json
from pathlib import Path

PRIMARY_SUITES = ("humaneval", "mbpp", "custom")
ALL_SUITES = ("held_out", "humaneval", "mbpp", "custom")


def compare_reports(base: dict, adapted: dict | None) -> dict:
    if adapted is None:
        return {
            "compared": False,
            "improved": None,
            "regressed": None,
            "reason": "Only the original model has been evaluated.",
        }
    problems: list[str] = []
    if base.get("model_id") != adapted.get("model_id"):
        problems.append(
            f"model ids differ ({base.get('model_id')} vs {adapted.get('model_id')})"
        )
    if base.get("limit") != adapted.get("limit"):
        problems.append(f"limits differ ({base.get('limit')} vs {adapted.get('limit')})")
    if base.get("max_new_tokens") != adapted.get("max_new_tokens"):
        problems.append(
            "max_new_tokens differs "
            f"({base.get('max_new_tokens')} vs {adapted.get('max_new_tokens')})"
        )
    if not adapted.get("adapter"):
        problems.append("the second report has no adapter")
    suites: dict[str, dict] = {}
    for name in ALL_SUITES:
        base_suite = (base.get("suites") or {}).get(name)
        adapted_suite = (adapted.get("suites") or {}).get(name)
        if not isinstance(base_suite, dict) or not isinstance(adapted_suite, dict):
            problems.append(f"{name} is missing from one report")
            continue
        base_map = _passed_by_id(base_suite)
        adapted_map = _passed_by_id(adapted_suite)
        if set(base_map) != set(adapted_map):
            problems.append(f"{name} task ids differ")
        both = [
            task_id
            for task_id in sorted(set(base_map) & set(adapted_map))
            if isinstance(base_map[task_id], bool) and isinstance(adapted_map[task_id], bool)
        ]
        gained = [task_id for task_id in both if adapted_map[task_id] and not base_map[task_id]]
        lost = [task_id for task_id in both if base_map[task_id] and not adapted_map[task_id]]
        suites[name] = {
            "scored": len(both),
            "base_passed": sum(1 for task_id in both if base_map[task_id]),
            "adapted_passed": sum(1 for task_id in both if adapted_map[task_id]),
            "gained": gained,
            "lost": lost,
            "base_repetition_rate": base_suite.get("repetition_rate"),
            "adapted_repetition_rate": adapted_suite.get("repetition_rate"),
        }
    if problems:
        return {
            "compared": False,
            "improved": None,
            "regressed": None,
            "reason": "The reports cannot be compared: " + "; ".join(problems) + ".",
            "suites": suites,
        }
    gained = [task_id for name in PRIMARY_SUITES for task_id in suites[name]["gained"]]
    lost = [task_id for name in PRIMARY_SUITES for task_id in suites[name]["lost"]]
    base_passed = sum(suites[name]["base_passed"] for name in PRIMARY_SUITES)
    adapted_passed = sum(suites[name]["adapted_passed"] for name in PRIMARY_SUITES)
    scored = sum(suites[name]["scored"] for name in PRIMARY_SUITES)
    score = f"Scored passes went from {base_passed}/{scored} to {adapted_passed}/{scored}."
    if gained and not lost:
        improved, regressed = True, False
        reason = score
    elif lost and not gained:
        improved, regressed = False, True
        reason = score
    elif gained and lost:
        improved, regressed = False, False
        reason = score + " Some scored tasks were gained and some were lost."
    else:
        improved, regressed = False, False
        reason = f"Scored passes stayed at {base_passed}/{scored}."
    return {
        "compared": True,
        "improved": improved,
        "regressed": regressed,
        "reason": reason,
        "base_model_id": base.get("model_id"),
        "adapted_model_id": adapted.get("model_id"),
        "adapter": adapted.get("adapter"),
        "scored_suites": list(PRIMARY_SUITES),
        "base_passed": base_passed,
        "adapted_passed": adapted_passed,
        "scored": scored,
        "gained": gained,
        "lost": lost,
        "suites": suites,
        "english_custom_pass_rate": {
            "base": base.get("english_custom_pass_rate"),
            "adapted": adapted.get("english_custom_pass_rate"),
        },
        "persian_custom_pass_rate": {
            "base": base.get("persian_custom_pass_rate"),
            "adapted": adapted.get("persian_custom_pass_rate"),
        },
        "base_tokens_per_second": base.get("tokens_per_second"),
        "adapted_tokens_per_second": adapted.get("tokens_per_second"),
        "held_out_note": (
            "Held-out rows are separate. A syntax result there is not one of the scored passes."
        ),
    }


def _passed_by_id(suite: dict) -> dict[str, bool | None]:
    samples = suite.get("samples") or []
    return {sample["id"]: sample.get("passed") for sample in samples}


def load_and_compare(project_root: Path, adapter: str) -> dict:
    from bistuncoder.evaluation.runner import EvaluationError
    from bistuncoder.inference.chat import resolve_adapter_dir

    base_path = project_root / "outputs" / "evaluation" / "base.json"
    adapter_dir = resolve_adapter_dir(project_root, adapter)
    adapted_path = project_root / "outputs" / "evaluation" / f"{adapter_dir.name}.json"
    if not base_path.is_file():
        raise EvaluationError(
            "No base report at outputs/evaluation/base.json. "
            "Run bistuncoder evaluate --base --limit 5 first. Nothing was compared."
        )
    if not adapted_path.is_file():
        raise EvaluationError(
            f"No adapter report at {adapted_path}. "
            f"Run bistuncoder evaluate --adapter {adapter} --limit 5 first. "
            "Nothing was compared."
        )
    base = json.loads(base_path.read_text(encoding="utf-8"))
    adapted = json.loads(adapted_path.read_text(encoding="utf-8"))
    comparison = compare_reports(base, adapted)
    output = project_root / "outputs" / "evaluation" / f"comparison-{adapter_dir.name}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(comparison, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    comparison["output_path"] = str(output)
    comparison["base_report"] = str(base_path)
    comparison["adapter_report"] = str(adapted_path)
    return comparison
