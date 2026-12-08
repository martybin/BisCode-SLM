"""Compare two evaluation reports.

Phase 6 records the original model only. A higher or lower training loss is
not an improvement until a second report exists.
"""

from __future__ import annotations


def compare_reports(base: dict, adapted: dict | None) -> dict:
    if adapted is None:
        return {
            "compared": False,
            "improved": None,
            "regressed": None,
            "reason": "Only the original model has been evaluated.",
        }
    return {
        "compared": True,
        "base_model_id": base.get("model_id"),
        "adapted_model_id": adapted.get("model_id"),
        "improved": None,
        "regressed": None,
        "reason": "Adapter comparison is recorded in phase 11.",
    }
