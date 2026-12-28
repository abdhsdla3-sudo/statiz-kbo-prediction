# %% [markdown]
# # Statiz Matchup Model Training - Today lineup only
#
# Build historical features from the Statiz APIs, train a time-aware classifier, and score today's lineup

# %%
from pathlib import Path
import os
import sys
import pandas as pd
import datetime as dt
import pytz

PROJECT_DIR_OVERRIDE = ""
BOOTSTRAP_DIR = Path(PROJECT_DIR_OVERRIDE or os.environ.get("STATIZ_PROJECT_DIR", "")).expanduser().resolve()
CODE_DIR = BOOTSTRAP_DIR if str(BOOTSTRAP_DIR) != "" else Path.cwd()
OUTPUT_DIR = CODE_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("CODE_DIR:", CODE_DIR)
print("OUTPUT_DIR:", OUTPUT_DIR)

# %%
# API config placeholders
API_KEY = os.environ.get("STATIZ_API_KEY", "")
API_SECRET = os.environ.get("STATIZ_API_SECRET", "")
BASE_URL = "https://api.statiz.co.kr/baseballApi"
min_interval_seconds = 1
max_retries = 8
retry_backoff_seconds = 10

# Today in Korea Standard Time
today_kst = dt.datetime.now(pytz.timezone("Asia/Seoul"))
predict_date_today = today_kst.strftime("%Y-%m-%d")
history_start_date = (today_kst - dt.timedelta(days=30)).strftime("%Y-%m-%d")
history_end_date = predict_date_today

history_output = OUTPUT_DIR / f"statiz_history_{history_start_date}_{history_end_date}.csv"
prediction_output = OUTPUT_DIR / f"statiz_predictions_{predict_date_today}.csv"
prediction_json_output = OUTPUT_DIR / f"statiz_predictions_{predict_date_today}.json"

print({"predict_date_today": predict_date_today, "history_start_date": history_start_date, "history_end_date": history_end_date})

# %%
# Runtime objects (placeholders)
client = None  # replace with StatizAPIClient(api_key=API_KEY, secret=API_SECRET, base_url=BASE_URL, ... )
feature_builder = None  # replace with your runtime feature builder
model_config = None  # replace with your runtime model config

print("Initialized placeholders. Replace with real runtime objects to execute.")

# %%
# Today lineup retrieval (requires real client)
roster_today_ids = set()
try:
    lineup_df = client.get_lineup_for_date(predict_date_today)  # replace with actual method
    roster_today_ids = set(map(str, lineup_df["player_id"].astype(str).tolist()))
    print("오늘 라인업 선수수:", len(roster_today_ids))
except Exception as e:
    print("라인업 불러오기 실패; 필터를 건너뜀. 에러:", e)

# %%
# Build historical feature table
history_df = None
try:
    history_df = build_feature_history(
        client=client,
        start_date=history_start_date,
        end_date=history_end_date,
        builder=feature_builder,
        model_config=model_config,
        verbose=True,
    )
    print("history_df shape:", history_df.shape)
except Exception as e:
    history_df = pd.DataFrame()
    print("history build failed:", e)

# %%
# Filter for today's lineup if roster_today_ids available
if isinstance(history_df, pd.DataFrame) and roster_today_ids:
    history_df_today = history_df[history_df["player_id"].astype(str).isin(roster_today_ids)].copy()
else:
    history_df_today = history_df.copy() if isinstance(history_df, pd.DataFrame) else pd.DataFrame()
print("history_df_today shape:", getattr(history_df_today, "shape", None))

# %%
# Prediction for today using filtered data if available
prediction_today = None
try:
    if isinstance(history_df_today, pd.DataFrame) and not history_df_today.empty:
        prediction_today = predict_with_bundle(
            client=client,
            config=model_config,
            data_frame=history_df_today,
            prediction_date=predict_date_today,
        )
        prediction_today.to_csv(prediction_output, index=False)
        prediction_today.to_json(prediction_json_output, orient="records")
        print("오늘 예측 저장 완료:", prediction_output)
    else:
        print("history_df_today 비어 있어 예측 생략")
except Exception as e:
    print("오늘 예측 실행 중 오류:", e)

# %%
print("오늘 날짜:", predict_date_today)
print("출력 경로: ", OUTPUT_DIR)
