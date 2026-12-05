from __future__ import annotations

"""Thin Statiz API wrapper used by the feature-building and training pipelines.

The client centralizes request signing, retry logic, and DataFrame conversion so the rest of the
codebase can focus on baseball features rather than HTTP details.
"""

import hashlib
import hmac
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any

import pandas as pd


SAFE_CHARS = "-_.!~*'()"


def _normalize_query(params: dict[str, Any] | None) -> str:
    """Convert a parameter dict into the exact sorted query string expected by the signature logic."""
    if not params:
        return ""
    return "&".join(
        f"{urllib.parse.quote(str(key), safe=SAFE_CHARS)}="
        f"{urllib.parse.quote(str(params[key]), safe=SAFE_CHARS)}"
        for key in sorted(params.keys())
        if params[key] is not None
    )


def _make_signature(secret: str, payload: str) -> str:
    """Build the HMAC signature required by the Statiz API."""
    return hmac.new(
        secret.encode("utf-8"),
        payload.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()


def _as_yyyymmdd(target_date: str | date | datetime) -> str:
    """Normalize date-like inputs to the API's YYYY-MM-DD format."""
    if isinstance(target_date, datetime):
        return target_date.strftime("%Y-%m-%d")
    if isinstance(target_date, date):
        return target_date.isoformat()
    return str(target_date)


def _as_year(target_year: int | str | date | datetime | None) -> str | None:
    """Normalize year-like inputs while preserving `None` for optional API params."""
    if target_year is None:
        return None
    if isinstance(target_year, datetime):
        return target_year.strftime("%Y")
    if isinstance(target_year, date):
        return target_year.strftime("%Y")
    return str(target_year)


def _flatten_mapping_records(data: dict[str, Any]) -> pd.DataFrame:
    """Flatten Statiz mapping-style payloads into a row-wise DataFrame."""
    records: list[dict[str, Any]] = []
    for key, value in data.items():
        if isinstance(value, dict):
            row = {"record_id": key}
            row.update(value)
            records.append(row)
    return pd.DataFrame(records)


@dataclass
class StatizCredentials:
    """Connection settings and retry policy for a Statiz API session."""
    api_key: str
    secret: str
    base_url: str = "https://api.statiz.co.kr/baseballApi"
    min_interval_seconds: float = 5.0
    max_retries: int = 8
    retry_backoff_seconds: float = 10.0


class StatizAPIClient:
    """HTTP client for the Statiz prediction endpoints used in this project."""
    def __init__(
        self,
        api_key: str,
        secret: str,
        base_url: str = "https://api.statiz.co.kr/baseballApi",
        min_interval_seconds: float = 5.0,
        max_retries: int = 8,
        retry_backoff_seconds: float = 10.0,
    ) -> None:
        self.credentials = StatizCredentials(
            api_key=api_key,
            secret=secret,
            base_url=base_url,
            min_interval_seconds=min_interval_seconds,
            max_retries=max_retries,
            retry_backoff_seconds=retry_backoff_seconds,
        )
        self._last_request_started_at = 0.0

    def _respect_rate_limit(self) -> None:
        """Sleep just enough to keep consecutive requests above the configured interval."""
        elapsed = time.monotonic() - self._last_request_started_at
        remaining = self.credentials.min_interval_seconds - elapsed
        if remaining > 0:
            time.sleep(remaining)

    def _retry_sleep_seconds(self, exc: urllib.error.HTTPError, attempt: int) -> float:
        """Choose a backoff delay, honoring `Retry-After` when Statiz provides it."""
        retry_after = None
        if getattr(exc, "headers", None) is not None:
            retry_after = exc.headers.get("Retry-After")

        if retry_after is not None:
            try:
                return max(float(retry_after), self.credentials.min_interval_seconds)
            except ValueError:
                pass

        return max(
            self.credentials.retry_backoff_seconds * attempt,
            self.credentials.min_interval_seconds,
        )

    def request_json(
        self,
        path: str,
        params: dict[str, Any] | None = None,
        method: str = "GET",
        timeout: int = 30,
    ) -> dict[str, Any]:
        """Send a signed Statiz request and return the decoded JSON payload."""
        method = method.upper()
        normalized = _normalize_query(params)
        url = f"{self.credentials.base_url}/{path}"
        body = ""
        for attempt in range(1, self.credentials.max_retries + 1):
            timestamp = str(int(time.time()))
            payload = f"{method}|{path}|{normalized}|{timestamp}"
            signature = _make_signature(self.credentials.secret, payload)
            request_body: bytes | None = None
            headers = {
                "X-API-KEY": self.credentials.api_key,
                "X-TIMESTAMP": timestamp,
                "X-SIGNATURE": signature,
            }

            if method == "GET":
                request_url = url
                if normalized:
                    request_url = f"{request_url}?{normalized}"
            else:
                request_url = url
                headers["Content-Type"] = "application/x-www-form-urlencoded"
                request_body = normalized.encode("utf-8")

            request = urllib.request.Request(
                url=request_url,
                method=method,
                headers=headers,
                data=request_body,
            )

            self._respect_rate_limit()
            self._last_request_started_at = time.monotonic()
            try:
                with urllib.request.urlopen(request, timeout=timeout) as response:
                    body = response.read().decode("utf-8", errors="replace")
                break
            except urllib.error.HTTPError as exc:
                error_body = exc.read().decode("utf-8", errors="replace")
                if exc.code == 429 and attempt < self.credentials.max_retries:
                    time.sleep(self._retry_sleep_seconds(exc, attempt))
                    continue
                raise RuntimeError(f"Statiz API HTTP {exc.code}: {error_body}") from exc
            except urllib.error.URLError as exc:
                raise RuntimeError(f"Statiz API connection failed: {exc}") from exc

        try:
            return json.loads(body)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"Statiz API returned non-JSON response: {body[:200]}") from exc

    def get_game_schedule(self, target_date: str | date | datetime) -> pd.DataFrame:
        """Return the schedule rows for a single target date."""
        text_date = _as_yyyymmdd(target_date)
        year, month, day = text_date.split("-")
        raw = self.request_json(
            "prediction/gameSchedule",
            {"year": year, "month": str(int(month)), "day": str(int(day))},
        )

        key = f"{int(month):02d}{int(day):02d}"
        records = raw.get(key, [])
        schedule_df = pd.DataFrame.from_records(records)
        if not schedule_df.empty and "s_no" in schedule_df.columns:
            schedule_df = schedule_df.sort_values("s_no").reset_index(drop=True)
        return schedule_df

    def get_game_lineup(self, game_id: int | str) -> pd.DataFrame:
        """Return the game lineup as one flat DataFrame across both teams."""
        raw = self.request_json("prediction/gameLineup", {"s_no": str(game_id)})

        records: list[dict[str, Any]] = []
        for outer_key, players in raw.items():
            if not isinstance(players, list):
                continue
            for player in players:
                if not isinstance(player, dict):
                    continue
                row = {"team_key": outer_key}
                row.update(player)
                records.append(row)

        lineup_df = pd.DataFrame.from_records(records)
        if not lineup_df.empty and "battingOrder" in lineup_df.columns:
            lineup_df["battingOrder"] = pd.to_numeric(lineup_df["battingOrder"], errors="coerce")
        return lineup_df

    def get_game_boxscore(self, game_id: int | str) -> dict[str, Any]:
        """Return the raw boxscore plus convenient DataFrame/dict views."""
        raw = self.request_json("prediction/gameBoxscore", {"s_no": str(game_id)})
        score_board = pd.DataFrame(raw.get("scoreBoard", []))
        game_info = raw.get("gameInfo", {})
        return {"score_board": score_board, "game_info": game_info, "raw": raw}

    def get_player_roster(
        self,
        target_date: str | date | datetime,
        code: int | str | None = None,
        team_code: int | str | None = None,
    ) -> pd.DataFrame:
        """Return the roster snapshot for a given date and optional team filter."""
        params: dict[str, Any] = {"date": _as_yyyymmdd(target_date)}
        if code is not None:
            params["code"] = str(code)
        if team_code is not None:
            params["t_code"] = str(team_code)

        raw = self.request_json("prediction/playerRoster", params)
        records = raw.get("players", [])
        if not isinstance(records, list):
            records = []
        return pd.DataFrame.from_records(records)

    def get_player_season(self, player_id: int | str) -> dict[str, Any]:
        """Return the season-level profile payload for one player."""
        return self.request_json("prediction/playerSeason", {"p_no": str(player_id)})

    def get_player_day(self, player_id: int | str, year: int | str) -> pd.DataFrame:
        """Return one player's game log for a season as a flat DataFrame."""
        raw = self.request_json("prediction/playerDay", {"p_no": str(player_id), "year": str(year)})
        return _flatten_mapping_records(raw)

    def get_player_situation(self, player_id: int | str, year: int | str, si: int | str) -> dict[str, Any]:
        """Return split stats (vs hand, stadium, day/night, etc.) for one player."""
        return self.request_json(
            "prediction/playerSituation",
            {"p_no": str(player_id), "year": str(year), "si": str(si)},
        )

    def get_team_record(self, **params: Any) -> dict[str, Any]:
        """Return the raw team record payload for the requested split / time window."""
        cleaned = {key: value for key, value in params.items() if value is not None}
        if "year" in cleaned:
            cleaned["year"] = _as_year(cleaned["year"])
        if "sy" in cleaned:
            cleaned["sy"] = _as_year(cleaned["sy"])
        if "ey" in cleaned:
            cleaned["ey"] = _as_year(cleaned["ey"])
        return self.request_json("prediction/teamRecord", cleaned)

    def get_team_record_frames(self, **params: Any) -> dict[str, pd.DataFrame]:
        """Return the team record payload with each section converted to a DataFrame."""
        raw = self.get_team_record(**params)
        frames: dict[str, pd.DataFrame] = {}
        for key, value in raw.items():
            if isinstance(value, list):
                frames[key] = pd.DataFrame.from_records(
                    [item for item in value if isinstance(item, dict)]
                )
            elif isinstance(value, dict):
                frames[key] = _flatten_mapping_records(value)
        return frames

    def build_save_prediction_payload(self, game_id: int | str, percent: float) -> dict[str, Any]:
        """Format the POST body for submitting a prediction back to Statiz."""
        rounded = float(f"{percent:.2f}")
        if rounded == 50.00:
            rounded = 50.01
        return {"s_no": int(game_id), "percent": rounded}
