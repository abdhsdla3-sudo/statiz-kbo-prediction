"""Validate the exact source-only publication allowlist without reading local data."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import re
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN_SUFFIXES = {
    ".csv", ".tsv", ".parquet", ".xlsx", ".xls", ".pdf", ".ipynb",
    ".joblib", ".pkl", ".pickle", ".zip", ".png", ".jpg", ".log",
}
FORBIDDEN_PARTS = {
    "data", "data_full", "data_full_backtest_0524", "outputs",
    "model_outputs", "predictions", "node_modules", "dist", "__pycache__",
}


def main() -> int:
    errors: list[str] = []
    lines = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    allowed = {
        line[2:] for line in lines
        if line.startswith("!/") and not line.endswith("/")
    }
    if not lines or "*" not in lines:
        errors.append("Missing deny-by-default gitignore rule")

    for name in sorted(allowed):
        path = ROOT / name
        if path.suffix.lower() in FORBIDDEN_SUFFIXES or FORBIDDEN_PARTS.intersection(path.relative_to(ROOT).parts):
            errors.append(f"Forbidden publication path: {name}")
        if not path.is_file():
            errors.append(f"Missing allowlisted file: {name}")
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            errors.append(f"Invalid UTF-8: {name}")
            continue
        if "\ufffd" in text or "\x00" in text:
            errors.append(f"Invalid text character: {name}")
        if path.name != "package-lock.json" and re.search(r"(?<![0-9a-fA-F])[0-9a-fA-F]{32,64}(?![0-9a-fA-F])", text):
            errors.append(f"Potential embedded credential: {name} (value withheld)")
        if path.suffix == ".py":
            tree = ast.parse(text, filename=name)
            for node in ast.walk(tree):
                if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                    for target in node.targets:
                        if isinstance(target, ast.Name) and target.id.upper() in {"API_KEY", "SECRET", "STATIZ_API_KEY", "STATIZ_API_SECRET"}:
                            if node.value.value and not node.value.value.startswith("YOUR_"):
                                errors.append(f"Hardcoded credential assignment: {name}:{node.lineno}")
        elif path.suffix == ".json":
            value = json.loads(text)
            if "credentials" in path.name:
                if not isinstance(value, dict) or any(not isinstance(v, str) or not v.startswith("YOUR_") for v in value.values()):
                    errors.append(f"Non-placeholder credentials: {name}")

    if (ROOT / ".git").exists():
        result = subprocess.run(
            ["git", "ls-files", "-z"], cwd=ROOT, check=True, capture_output=True,
        )
        tracked = set(result.stdout.decode("utf-8").rstrip("\x00").split("\x00")) - {""}
        errors.extend(f"Tracked file outside allowlist: {name}" for name in sorted(tracked - allowed))

    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 1
    print(f"PASS: {len(allowed)} allowlisted UTF-8 source/documentation files; no forbidden publication paths or credential patterns")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
