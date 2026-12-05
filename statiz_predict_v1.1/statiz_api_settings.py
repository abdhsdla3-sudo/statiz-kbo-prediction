from __future__ import annotations

"""Read local credentials from environment variables; never commit real values."""

import os

STATIZ_API_KEY = os.environ.get("STATIZ_API_KEY", "")
STATIZ_API_SECRET = os.environ.get("STATIZ_API_SECRET", "")
STATIZ_BASE_URL = "https://api.statiz.co.kr/baseballApi"
