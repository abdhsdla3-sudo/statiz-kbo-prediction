from __future__ import annotations

import json
import os
import re
import time
import hmac
import hashlib
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping
from urllib.parse import quote, urlencode


BASE_URL = "https://api.statiz.co.kr/baseballApi"
SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_CREDENTIALS_PATH = SCRIPT_DIR / "config" / "statiz_credentials.json"


def repair_mojibake(text: str) -> str:
    """Repair UTF-8 text that was decoded as latin-1 in some API error bodies."""
    if not any(marker in text for marker in ("ì", "ë", "ê", "í")):
        return text
    try:
        return text.encode("latin-1").decode("utf-8")
    except UnicodeError:
        return text


def normalize_query(params: Mapping[str, Any]) -> str:
    safe = "-_ !~*'()"
    return "&".join(
        f"{quote(str(key), safe=safe)}={quote(str(params[key]), safe=safe)}"
        for key in sorted(params.keys())
    )


def make_signature(secret: str, payload: str) -> str:
    return hmac.new(
        secret.encode("utf-8"),
        payload.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()


def load_credentials(
    notebook_path: str | Path | None = None,
    credentials_path: str | Path | None = DEFAULT_CREDENTIALS_PATH,
    api_key: str | None = None,
    secret: str | None = None,
) -> tuple[str, str]:
    if api_key and secret:
        return api_key, secret

    api_key = os.environ.get("STATIZ_API_KEY")
    secret = os.environ.get("STATIZ_API_SECRET")
    if api_key and secret:
        return api_key, secret

    if credentials_path is not None:
        credentials_file = Path(credentials_path)
        if credentials_file.exists():
            credentials = json.loads(credentials_file.read_text(encoding="utf-8-sig"))
            api_key = credentials.get("api_key") or credentials.get("API_KEY")
            secret = credentials.get("api_secret") or credentials.get("secret") or credentials.get("SECRET")
            if api_key and secret:
                return str(api_key), str(secret)
            raise RuntimeError(
                f"Credentials file must contain api_key and api_secret fields: {credentials_file}"
            )
        if credentials_file != DEFAULT_CREDENTIALS_PATH:
            raise FileNotFoundError(f"Credentials file not found: {credentials_file}")

    if notebook_path is None:
        raise RuntimeError(
            "STATIZ_API_KEY / STATIZ_API_SECRET environment variables are not set, "
            f"credentials file was not found at {DEFAULT_CREDENTIALS_PATH}, "
            "and no notebook path was provided for credential fallback."
        )

    notebook_file = Path(notebook_path)
    if not notebook_file.exists():
        raise FileNotFoundError(f"Notebook not found: {notebook_file}")

    notebook = json.loads(notebook_file.read_text(encoding="utf-8"))
    code_blob = "\n".join(
        "".join(cell.get("source", []))
        for cell in notebook.get("cells", [])
        if cell.get("cell_type") == "code"
    )

    key_match = re.search(r'API_KEY\s*=\s*["\']([^"\']+)["\']', code_blob)
    secret_match = re.search(r'SECRET\s*=\s*["\']([^"\']+)["\']', code_blob)
    if not key_match or not secret_match:
        raise RuntimeError(
            "Could not find API_KEY / SECRET assignments in the notebook. "
            "Set STATIZ_API_KEY and STATIZ_API_SECRET environment variables instead."
        )

    return key_match.group(1), secret_match.group(1)


@dataclass
class StatizApiClient:
    api_key: str
    secret: str
    sleep_seconds: float = 0.1
    timeout_seconds: float = 30.0
    base_url: str = BASE_URL
    _last_request_started_at: float | None = field(default=None, init=False, repr=False)

    def _throttle(self) -> None:
        if self._last_request_started_at is None:
            return

        elapsed = time.monotonic() - self._last_request_started_at
        remaining = self.sleep_seconds - elapsed
        if remaining > 0:
            time.sleep(remaining)

    def request_json(
        self,
        path: str,
        params: Mapping[str, Any] | None = None,
        method: str = "GET",
    ) -> dict[str, Any]:
        method = method.upper()
        path = path.lstrip("/")
        params = params or {}

        self._throttle()

        normalized = "" if method == "POST" else normalize_query(params)
        timestamp = str(int(time.time()))
        payload = f"{method}|{path}|{normalized}|{timestamp}"
        signature = make_signature(self.secret, payload)

        headers = {
            "X-API-KEY": self.api_key,
            "X-TIMESTAMP": timestamp,
            "X-SIGNATURE": signature,
        }

        url = f"{self.base_url.rstrip('/')}/{path}"
        body_bytes = None
        if method == "GET":
            if normalized:
                url = f"{url}?{normalized}"
        elif method == "POST":
            body_bytes = urlencode(params).encode("utf-8")
            headers["Content-Type"] = "application/x-www-form-urlencoded"
        else:
            raise ValueError(f"Unsupported HTTP method: {method}")

        request = urllib.request.Request(
            url,
            data=body_bytes,
            method=method,
            headers=headers,
        )

        self._last_request_started_at = time.monotonic()

        try:
            with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                body = repair_mojibake(response.read().decode("utf-8", errors="replace"))
        except urllib.error.HTTPError as exc:
            body = repair_mojibake(exc.read().decode("utf-8", errors="replace"))
            raise RuntimeError(
                f"HTTP {exc.code} while requesting {path} with params {dict(params)}: {body}"
            ) from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(
                f"Network error while requesting {path} with params {dict(params)}: {exc}"
            ) from exc

        try:
            parsed = json.loads(body)
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                f"Response from {path} was not valid JSON. First 500 chars: {body[:500]}"
            ) from exc

        if not isinstance(parsed, dict):
            raise RuntimeError(
                f"Unexpected JSON type from {path}: {type(parsed).__name__}"
            )

        return parsed
