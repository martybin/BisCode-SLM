"""Dataset config: caps, weights, and local snapshot paths."""

from __future__ import annotations

from pathlib import Path

import yaml

CONTINUED_PRETRAINING = "continued_pretraining"


class DataConfigError(ValueError):
    """The dataset config cannot be used as written."""


def load_data_config(path: Path) -> dict:
    if not path.is_file():
        raise DataConfigError(f"Missing dataset config: {path}")
    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise DataConfigError(f"{path} must be a mapping.")
    if not isinstance(loaded.get("datasets"), dict):
        raise DataConfigError(f"{path} is missing datasets.")
    if loaded.get("defaults", {}).get("allow_remote_code") is not False:
        raise DataConfigError("defaults.allow_remote_code must be false.")
    return loaded


def supervised_datasets(config: dict) -> list[tuple[str, dict]]:
    """Enabled chat datasets. Raw continued-pretraining sets stay out."""
    selected = []
    for name, spec in config["datasets"].items():
        if not spec.get("enabled", False):
            continue
        if spec.get("objective") == CONTINUED_PRETRAINING or spec.get("format") == "raw_source":
            continue
        selected.append((name, spec))
    return selected


def allocate_ints(total: int, weights: dict[str, float], maxima: dict[str, int]) -> dict[str, int]:
    """Split `total` by weight without passing a dataset maximum."""
    if total < 0:
        raise DataConfigError(f"Sample budget must be >= 0, got {total}.")
    names = [name for name in weights if maxima.get(name, 0) > 0 and weights[name] > 0]
    if not names or total == 0:
        return {name: 0 for name in weights}
    weight_sum = sum(weights[name] for name in names)
    raw = {name: total * weights[name] / weight_sum for name in names}
    assigned = {name: min(maxima[name], int(raw[name])) for name in names}
    leftover = total - sum(assigned.values())
    fractional = sorted(names, key=lambda name: (raw[name] - int(raw[name]), name), reverse=True)
    while leftover > 0:
        progressed = False
        for name in fractional:
            if leftover <= 0:
                break
            if assigned[name] < maxima[name]:
                assigned[name] += 1
                leftover -= 1
                progressed = True
        if not progressed:
            break
    for name in weights:
        assigned.setdefault(name, 0)
    return assigned


def profile_caps(config: dict, profile: str, reserved: int = 0) -> dict[str, int | None]:
    """Per-dataset caps for one profile.

    `None` means keep every record that passes the filters (custom sets).
    `reserved` is the number of include-all records already accepted, so the
    weighted sources fill the rest of the profile budget.
    """
    if profile not in config.get("profiles", {}):
        known = ", ".join(config.get("profiles", {}))
        raise DataConfigError(f"Unknown profile {profile!r}. Known profiles: {known}.")
    total = config["profiles"][profile].get("max_samples_total")
    weighted: dict[str, float] = {}
    maxima: dict[str, int] = {}
    include_all: list[str] = []
    for name, spec in supervised_datasets(config):
        if spec.get("include_all"):
            include_all.append(name)
            continue
        maximum = spec.get("max_samples")
        if maximum is None:
            raise DataConfigError(f"{name} needs max_samples when include_all is false.")
        weighted[name] = float(spec.get("weight", 1))
        maxima[name] = int(maximum)
    caps: dict[str, int | None] = {name: None for name in include_all}
    if total is None:
        caps.update({name: maxima[name] for name in weighted})
        return caps
    remaining = max(0, int(total) - reserved)
    caps.update(allocate_ints(remaining, weighted, maxima))
    return caps
