"""Locate local dataset snapshots. Remote dataset scripts are never run."""

from __future__ import annotations

from pathlib import Path

from bistuncoder.data.registry import DataConfigError, load_data_config, supervised_datasets


class DatasetNotFoundError(FileNotFoundError):
    """A configured dataset snapshot is not on disk."""


def _files(root: Path, spec: dict, name: str) -> list[Path]:
    local = spec.get("local_path") or spec.get("path")
    if local is None:
        raise DataConfigError(f"{name} has no local_path or path.")
    path = Path(local)
    if not path.is_absolute():
        path = root / path
    if name == "magicoder":
        return [path / "data-oss_instruct-decontaminated.jsonl"]
    if name == "opencoder":
        found = []
        for config_name in spec.get("configurations", []):
            directory = path / config_name
            found.extend(sorted(directory.glob("*.parquet")) if directory.is_dir() else [])
        return found
    if name == "commitpackft":
        return [
            path / "data" / language / "data.jsonl"
            for language in spec.get("languages", [])
        ]
    return [path]


def snapshot_status(project_root: Path) -> dict:
    config = load_data_config(project_root / "configs" / "datasets.yaml")
    reports = []
    for name, spec in config["datasets"].items():
        if spec.get("objective") == "continued_pretraining" or not spec.get("enabled", False):
            reports.append(
                {
                    "name": name,
                    "enabled": bool(spec.get("enabled", False)),
                    "status": "disabled",
                    "files": [],
                }
            )
            continue
        files = _files(project_root, spec, name)
        present = [str(path.relative_to(project_root)) for path in files if path.is_file()]
        missing = [str(path.relative_to(project_root)) for path in files if not path.is_file()]
        reports.append(
            {
                "name": name,
                "enabled": True,
                "hub_id": spec.get("hub_id"),
                "status": "present" if files and not missing else "missing",
                "files": present,
                "missing": missing,
                "bytes": sum(path.stat().st_size for path in files if path.is_file()),
            }
        )
    return {"datasets": reports, "allow_remote_code": False}


def ensure_local_datasets(project_root: Path, *, download: bool) -> dict:
    """Report local files. Download only the missing static files, never *.py."""
    status = snapshot_status(project_root)
    missing = [
        item
        for item in status["datasets"]
        if item["enabled"] and item["status"] == "missing" and item["name"] != "company_coding"
    ]
    # An empty company file is still "present" when the path exists. A missing
    # optional custom file is reported and not fetched from the Hub.
    if not missing or not download:
        status["downloaded"] = []
        return status
    config = load_data_config(project_root / "configs" / "datasets.yaml")
    specs = dict(supervised_datasets(config))
    from huggingface_hub import snapshot_download

    downloaded = []
    for item in missing:
        spec = specs.get(item["name"]) or config["datasets"].get(item["name"])
        hub_id = spec.get("hub_id") if spec else None
        if not hub_id:
            continue
        local = project_root / spec["local_path"]
        local.mkdir(parents=True, exist_ok=True)
        snapshot_download(
            repo_id=hub_id,
            repo_type="dataset",
            local_dir=str(local),
            allow_patterns=_allow_patterns(item["name"], spec),
            ignore_patterns=["*.py", "*.bin", "*.pickle", "*.pkl"],
        )
        downloaded.append(hub_id)
    refreshed = snapshot_status(project_root)
    refreshed["downloaded"] = downloaded
    return refreshed


def _allow_patterns(name: str, spec: dict) -> list[str]:
    if name == "magicoder":
        return ["data-oss_instruct-decontaminated.jsonl", "README.md"]
    if name == "opencoder":
        return [f"{config_name}/*.parquet" for config_name in spec.get("configurations", [])]
    if name == "commitpackft":
        return [f"data/{language}/data.jsonl" for language in spec.get("languages", [])]
    return ["*.jsonl", "*.parquet", "*.md"]


def require_present(project_root: Path, names: list[str]) -> None:
    status = snapshot_status(project_root)
    by_name = {item["name"]: item for item in status["datasets"]}
    missing = []
    for name in names:
        item = by_name.get(name)
        if item is None or item["status"] != "present":
            missing.append(name)
    if missing:
        raise DatasetNotFoundError(
            "Missing local dataset files for: "
            + ", ".join(missing)
            + ". Run `bistuncoder data download` or place the static files under datasets/raw."
        )
