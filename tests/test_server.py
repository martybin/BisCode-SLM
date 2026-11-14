"""Chat prefix and save-path checks. The 168M checkpoint is not loaded."""

from pathlib import Path

import pytest

from codeslm.inference.errors import InferenceError
from codeslm.inference.server import completion_prefix, safe_destination


def test_natural_language_becomes_a_code_prefix() -> None:
    prefix = completion_prefix("یک ماشین حساب ساده")
    assert prefix.startswith("# یک ماشین حساب ساده\n")
    assert prefix.endswith("def ")


def test_code_prefix_is_kept() -> None:
    assert completion_prefix("def add(a, b):") == "def add(a, b):\n"


def test_save_path_must_stay_inside_the_project(tmp_path: Path) -> None:
    destination = safe_destination(str(tmp_path), "pkg/calculator.py")
    assert destination == (tmp_path / "pkg/calculator.py").resolve()
    with pytest.raises(InferenceError):
        safe_destination(str(tmp_path), "../outside.py")
