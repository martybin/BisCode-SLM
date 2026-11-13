"""End-to-end CPU smoke. No download and no GPU training."""

import math
from pathlib import Path

from codeslm.smoke import run_cpu_smoke

ROOT = Path(__file__).resolve().parents[1]


def test_cpu_smoke_connects_filter_train_generate_and_execute(tmp_path: Path) -> None:
    result = run_cpu_smoke(tmp_path, project_root=ROOT)
    assert result.train_kept == 1
    assert result.validation_kept == 1
    assert result.excluded == 3
    assert math.isfinite(result.loss)
    assert math.isfinite(result.perplexity)
    assert 1 <= result.generated_tokens <= 4
    assert result.execution_status == "passed"
    assert result.checkpoint.is_file()
    assert (tmp_path / "reports" / "license_report.json").is_file()
    assert (tmp_path / "reports" / "decisions.jsonl").is_file()
    assert (tmp_path / "tokenizer" / "tokenizer.json").is_file()
