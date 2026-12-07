"""Prepare a deterministic supervised dataset from the local snapshots."""

from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

from bistuncoder.data.adapters import (
    map_commitpack,
    map_magicoder,
    map_messages_file,
    map_opencoder_educational,
    map_opencoder_package,
)
from bistuncoder.data.cleaning import screen_sample
from bistuncoder.data.contamination import ContaminationIndex, load_benchmark_texts
from bistuncoder.data.deduplication import DuplicateIndex
from bistuncoder.data.downloader import require_present, snapshot_status
from bistuncoder.data.formatter import apply_system_prompt
from bistuncoder.data.registry import load_data_config, profile_caps
from bistuncoder.data.schemas import Sample
from bistuncoder.data.splitting import assign_splits
from bistuncoder.data.validation import iter_jsonl, processed_dir, validate_processed
from bistuncoder.models.loader import resolve_local_dir
from bistuncoder.models.registry import project_selection


class PrepareError(RuntimeError):
    """Preparation stopped before writing a split."""


def build_token_counter(project_root: Path):
    """Count chat tokens with the configured model's tokenizer."""
    from transformers import AutoTokenizer

    selection = project_selection(project_root)
    path = resolve_local_dir(project_root, selection)
    if not (path / "tokenizer_config.json").is_file():
        raise PrepareError(
            f"Tokenizer files are missing at {path}. "
            "Run `bistuncoder model download` before preparing data."
        )
    tokenizer = AutoTokenizer.from_pretrained(
        path,
        trust_remote_code=False,
        local_files_only=True,
    )

    def count(messages: list[dict]) -> int:
        rendered = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
        )
        return len(tokenizer.encode(rendered, add_special_tokens=False))

    return count, "qwen2_tokenizer"


def _seeded_groups(samples: list[Sample], cap: int, seed: int) -> list[Sample]:
    if cap < 0:
        return []
    groups: dict[str, list[Sample]] = {}
    for sample in samples:
        groups.setdefault(sample.group_id, []).append(sample)
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    chosen: list[Sample] = []
    for key in keys:
        members = groups[key]
        if len(chosen) + len(members) > cap:
            if not chosen and len(members) > cap:
                return members[:cap]
            continue
        chosen.extend(members)
        if len(chosen) == cap:
            break
    return chosen


def _accept(sample: Sample, tools: dict, reasons: Counter, *, require_code: bool, strict: bool):
    apply_system_prompt(sample, tools["system_prompt"])
    reason = screen_sample(
        sample,
        duplicates=tools["duplicates"],
        token_counter=tools["token_counter"],
        max_seq_length=tools["max_seq_length"],
        contamination=tools["contamination"],
        require_code_block=require_code,
        strict_secrets=strict,
    )
    if reason:
        reasons[reason] += 1
        return None
    return sample


def _rows_from_jsonl(path: Path):
    for line_number, record, error in iter_jsonl(path):
        if error or record is None:
            yield None, error or "invalid_json"
        else:
            yield record, None


def _collect_magicoder(root: Path, spec: dict, tools: dict, cap: int) -> tuple[list[Sample], Counter]:
    path = root / spec["local_path"] / "data-oss_instruct-decontaminated.jsonl"
    reasons: Counter = Counter()
    kept: list[Sample] = []
    weight = float(spec.get("weight", 1))
    languages = spec.get("languages")
    allowed = None if not languages else {str(item).lower() for item in languages}
    seen = 0
    for row, error in _rows_from_jsonl(path):
        seen += 1
        if tools.get("progress") and seen % 20000 == 0:
            tools["progress"](f"magicoder scanned {seen}, kept {len(kept)}")
        if error:
            reasons[error] += 1
            continue
        mapped = map_magicoder(row, weight=weight)
        if mapped.sample is None:
            reasons[mapped.reason or "rejected"] += 1
            continue
        if allowed is not None and (mapped.sample.language or "").lower() not in allowed:
            reasons["language_filtered"] += 1
            continue
        accepted = _accept(mapped.sample, tools, reasons, require_code=True, strict=False)
        if accepted is not None:
            kept.append(accepted)
    return _seeded_groups(kept, cap, tools["seed"]), reasons


def _parquet_rows(paths: list[Path], columns: list[str]):
    for path in paths:
        file = pq.ParquetFile(path)
        names = [column for column in columns if column in file.schema_arrow.names]
        number = 0
        for batch in file.iter_batches(batch_size=256, columns=names):
            for row in batch.to_pylist():
                yield number, row
                number += 1


def _collect_opencoder(root: Path, spec: dict, tools: dict, cap: int) -> tuple[list[Sample], Counter]:
    base = root / spec["local_path"]
    weights = spec.get("configuration_weights") or {
        "educational_instruct": 0.6,
        "package_instruct": 0.4,
    }
    from bistuncoder.data.registry import allocate_ints

    maxima = {name: cap for name in weights}
    shares = allocate_ints(cap, {name: float(value) for name, value in weights.items()}, maxima)
    reasons: Counter = Counter()
    weight = float(spec.get("weight", 1))
    pools: dict[str, list[Sample]] = {}
    educational_paths = sorted((base / "educational_instruct").glob("*.parquet"))
    package_paths = sorted((base / "package_instruct").glob("*.parquet"))
    pools["educational_instruct"] = []
    for number, row in _parquet_rows(
        educational_paths,
        ["seq_id", "instruction", "output", "code", "entry_point"],
    ):
        if tools.get("progress") and number and number % 20000 == 0:
            tools["progress"](f"opencoder educational scanned {number}")
        mapped = map_opencoder_educational(row, weight=weight, row_number=number)
        if mapped.sample is None:
            reasons[mapped.reason or "rejected"] += 1
            continue
        accepted = _accept(mapped.sample, tools, reasons, require_code=True, strict=False)
        if accepted is not None:
            pools["educational_instruct"].append(accepted)
    pools["package_instruct"] = []
    for number, row in _parquet_rows(package_paths, ["instruction", "output", "tag"]):
        if tools.get("progress") and number and number % 20000 == 0:
            tools["progress"](f"opencoder package scanned {number}")
        mapped = map_opencoder_package(row, weight=weight, row_number=number)
        if mapped.sample is None:
            reasons[mapped.reason or "rejected"] += 1
            continue
        accepted = _accept(mapped.sample, tools, reasons, require_code=True, strict=False)
        if accepted is not None:
            pools["package_instruct"].append(accepted)
    kept: list[Sample] = []
    unused = cap
    for name in ("educational_instruct", "package_instruct"):
        share = min(shares.get(name, 0), len(pools[name]), unused)
        chosen = _seeded_groups(pools[name], share, tools["seed"] + len(name))
        kept.extend(chosen)
        unused -= len(chosen)
    if unused > 0:
        chosen_ids = {id(sample) for sample in kept}
        rest = [
            sample
            for pool in pools.values()
            for sample in pool
            if id(sample) not in chosen_ids
        ]
        kept.extend(_seeded_groups(rest, unused, tools["seed"] + 17))
    return kept, reasons


def _collect_commitpack(root: Path, spec: dict, tools: dict, cap: int) -> tuple[list[Sample], Counter]:
    languages = [str(language) for language in spec.get("languages", [])]
    from bistuncoder.data.registry import allocate_ints

    shares = allocate_ints(cap, {language: 1.0 for language in languages}, {language: cap for language in languages})
    reasons: Counter = Counter()
    weight = float(spec.get("weight", 1))
    kept: list[Sample] = []
    unused = cap
    pools: dict[str, list[Sample]] = {}
    for language in languages:
        path = root / spec["local_path"] / "data" / language / "data.jsonl"
        pool: list[Sample] = []
        seen = 0
        for row, error in _rows_from_jsonl(path):
            seen += 1
            if tools.get("progress") and seen % 20000 == 0:
                tools["progress"](f"commitpack {language} scanned {seen}, kept {len(pool)}")
            if error:
                reasons[error] += 1
                continue
            mapped = map_commitpack(row, language=language, weight=weight)
            if mapped.sample is None:
                reasons[mapped.reason or "rejected"] += 1
                continue
            accepted = _accept(mapped.sample, tools, reasons, require_code=True, strict=False)
            if accepted is not None:
                pool.append(accepted)
        pools[language] = pool
        chosen = _seeded_groups(pool, min(shares[language], unused), tools["seed"] + len(language))
        kept.extend(chosen)
        unused -= len(chosen)
    if unused > 0:
        chosen_ids = {id(sample) for sample in kept}
        rest = [
            sample
            for pool in pools.values()
            for sample in pool
            if id(sample) not in chosen_ids
        ]
        kept.extend(_seeded_groups(rest, unused, tools["seed"] + 19))
    return kept, reasons


def _collect_messages(root: Path, name: str, spec: dict, tools: dict, *, strict: bool) -> tuple[list[Sample], Counter]:
    path = root / spec["path"]
    reasons: Counter = Counter()
    kept: list[Sample] = []
    if not path.is_file():
        reasons["missing_file"] += 1
        return kept, reasons
    weight = float(spec.get("weight", 1))
    for number, (row, error) in enumerate(_rows_from_jsonl(path)):
        if error:
            reasons[error] += 1
            continue
        mapped = map_messages_file(row, source=name, weight=weight, row_number=number)
        if mapped.sample is None:
            reasons[mapped.reason or "rejected"] += 1
            continue
        accepted = _accept(mapped.sample, tools, reasons, require_code=False, strict=strict)
        if accepted is not None:
            kept.append(accepted)
    return kept, reasons


def _write_jsonl(path: Path, samples: list[Sample]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for sample in samples:
            handle.write(json.dumps(sample.to_dict(), ensure_ascii=False))
            handle.write("\n")


def prepare_dataset(project_root: Path, profile: str, *, progress=None) -> dict:
    config = load_data_config(project_root / "configs" / "datasets.yaml")
    specs = dict(config["datasets"])
    require_present(project_root, ["magicoder", "opencoder", "commitpackft", "persian_coding"])
    defaults = config["defaults"]
    token_counter, counter_name = build_token_counter(project_root)
    benchmark_texts = load_benchmark_texts(project_root)
    tools = {
        "system_prompt": defaults["system_prompt"],
        "duplicates": DuplicateIndex(),
        "token_counter": token_counter,
        "max_seq_length": int(defaults["max_seq_length"]),
        "contamination": ContaminationIndex(benchmark_texts),
        "seed": int(defaults["seed"]),
    }
    if progress:
        progress(f"Benchmark overlap index: {len(tools['contamination'].grams)} word sequences")
    custom_names = [
        name
        for name, spec in specs.items()
        if spec.get("enabled") and spec.get("include_all")
    ]
    custom: list[Sample] = []
    rejected = {}
    for name in custom_names:
        rows, reasons = _collect_messages(
            project_root,
            name,
            specs[name],
            tools,
            strict=bool(specs[name].get("strip_secrets")),
        )
        custom.extend(rows)
        rejected[name] = dict(reasons)
        if progress:
            progress(f"{name}: kept {len(rows)}")
    caps = profile_caps(config, profile, reserved=len(custom))
    collected = list(custom)
    collectors = {
        "magicoder": _collect_magicoder,
        "opencoder": _collect_opencoder,
        "commitpackft": _collect_commitpack,
    }
    for name, collector in collectors.items():
        cap = caps.get(name)
        if not cap:
            rejected.setdefault(name, {})
            continue
        if progress:
            progress(f"{name}: scanning up to {cap} kept samples")
            tools["progress"] = progress
        rows, reasons = collector(project_root, specs[name], tools, int(cap))
        collected.extend(rows)
        rejected[name] = dict(reasons)
        if progress:
            progress(f"{name}: kept {len(rows)} (rejected {sum(reasons.values())})")
    splits = assign_splits(
        collected,
        seed=int(defaults["seed"]),
        val_ratio=float(defaults["val_ratio"]),
        test_ratio=float(defaults["test_ratio"]),
    )
    directory = processed_dir(project_root, profile)
    for split_name, rows in splits.items():
        _write_jsonl(directory / f"{split_name}.jsonl", rows)
    by_source = Counter(sample.source for sample in collected)
    by_language = Counter(sample.language or "unknown" for sample in collected)
    stats = {
        "profile": profile,
        "max_seq_length": tools["max_seq_length"],
        "token_counter": counter_name,
        "seed": tools["seed"],
        "benchmark_texts": len(benchmark_texts),
        "benchmark_ngrams": len(tools["contamination"].grams),
        "caps": {key: value for key, value in caps.items()},
        "rejected": rejected,
        "kept": len(collected),
        "by_source": dict(by_source),
        "by_language": dict(by_language),
        "splits": {name: len(rows) for name, rows in splits.items()},
        "output_dir": str(directory),
        "allow_remote_code": False,
    }
    (directory / "stats.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    checked = validate_processed(project_root, profile)
    stats["validation_ok"] = checked["ok"]
    if not checked["ok"]:
        raise PrepareError("Prepared dataset failed validation: " + "; ".join(checked["errors"][:10]))
    return stats


def preview_records(project_root: Path, profile: str, *, split: str, limit: int) -> list[dict]:
    path = processed_dir(project_root, profile) / f"{split}.jsonl"
    if not path.is_file():
        raise PrepareError(f"Missing {path}. Run `bistuncoder data prepare --profile {profile}`.")
    rows = []
    for _, record, error in iter_jsonl(path):
        if error or record is None:
            continue
        rows.append(record)
        if len(rows) >= limit:
            break
    return rows


def dataset_download_report(project_root: Path) -> dict:
    report = snapshot_status(project_root)
    report["note"] = (
        "Local static files are used. Dataset loading scripts are not executed."
    )
    return report
