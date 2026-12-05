from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


BACKEND_DIR = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = BACKEND_DIR / "dashboard_config.json"
EXAMPLE_CONFIG_PATH = BACKEND_DIR / "dashboard_config.example.json"


@dataclass(frozen=True)
class DashboardConfig:
    project_dir: Path
    data_dir: Path
    conda_python: Path
    credentials_path: Path
    manifest_path: Path
    sleep_seconds: float = 0.5


def _resolve_path(value: str | Path, base_dir: Path) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    return (base_dir / path).resolve()


def load_config(config_path: Path = DEFAULT_CONFIG_PATH) -> DashboardConfig:
    source_path = config_path if config_path.exists() else EXAMPLE_CONFIG_PATH
    raw: dict[str, Any] = json.loads(source_path.read_text(encoding="utf-8"))
    base_dir = source_path.parent

    project_dir = _resolve_path(raw.get("project_dir", ".."), base_dir)
    data_dir = _resolve_path(raw.get("data_dir", "../data_full"), base_dir)
    conda_python = _resolve_path(raw.get("conda_python", "python"), base_dir)
    credentials_path = _resolve_path(raw.get("credentials_path", "../config/statiz_credentials.json"), base_dir)
    manifest_path = _resolve_path(raw.get("manifest_path", "../data_full/model_outputs/enhanced_v1/enhanced_manifest.json"), base_dir)
    sleep_seconds = float(raw.get("sleep_seconds", 0.5))

    return DashboardConfig(
        project_dir=project_dir,
        data_dir=data_dir,
        conda_python=conda_python,
        credentials_path=credentials_path,
        manifest_path=manifest_path,
        sleep_seconds=sleep_seconds,
    )
