from __future__ import annotations

"""Helpers for resolving the project root and shared output folders.

These utilities let notebooks and scripts run from different working directories while still
finding the same code and output paths.
"""

import os
import sys
from pathlib import Path
from typing import Any


PROJECT_DIR_ENV = "STATIZ_PROJECT_DIR"
DEFAULT_OUTPUT_DIR_NAME = "outputs"


def _clean_project_dir(value: Any) -> str:
    """Normalize empty / placeholder directory inputs into a clean string."""
    if value is None:
        return ""
    text = str(value).strip()
    return "" if text in {"", "."} else text


def resolve_project_dir(project_dir: str | Path | None = None) -> Path:
    """Resolve the project directory from an explicit argument, env var, or this file location."""
    configured = _clean_project_dir(project_dir)
    if not configured:
        configured = _clean_project_dir(os.environ.get(PROJECT_DIR_ENV))

    if configured:
        return Path(configured).expanduser().resolve()

    return Path(__file__).resolve().parent


def ensure_project_dir_on_sys_path(project_dir: str | Path | None = None) -> Path:
    """Make sure the resolved project directory is importable in the current Python process."""
    resolved = resolve_project_dir(project_dir)
    if str(resolved) not in sys.path:
        sys.path.insert(0, str(resolved))
    return resolved


def get_output_dir(
    project_dir: str | Path | None = None,
    output_dir_name: str = DEFAULT_OUTPUT_DIR_NAME,
) -> Path:
    """Return the shared output directory, creating it when needed."""
    resolved = resolve_project_dir(project_dir)
    output_dir = resolved / output_dir_name
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir
