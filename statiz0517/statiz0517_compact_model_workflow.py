# 노트북의 셀을 그대로 옮긴 파일입니다. 실행 결과는 포함하지 않습니다.
# VS Code나 Jupyter에서 이 파일이 있는 폴더를 기준으로 셀 단위로 실행하세요.

from IPython.display import display

# %% [markdown]
# # STATIZ 0517 Compact Model
#
# 변수를 과하게 늘리지 않고, 우리가 믿을 만한 핵심 신호만 사용해서 홈팀 승률을 예측하는 노트북입니다.
#
# 사용 피처 방향:
# - 팀 최근 흐름: 최근 13경기, 최근 7경기
# - 타선: 선발 라인업 타자별 최근 25타석, 1~3 / 4~6 / 7~9 / 전체
# - 선발투수: 시즌 성적 + 최근 3선발
# - 불펜: 시즌 성적 + 최근 1/3/7일 피로도
# - 기본 상황: 구장, 연전 번호
#
# 모델은 `logistic`, `random_forest`, `hist_gradient_boosting`, 설치되어 있으면 `xgboost`, `lightgbm`까지 비교한 뒤 선택합니다.

# %%
from pathlib import Path
import os
import sys
import importlib
import subprocess
from datetime import date, timedelta

PROJECT_DIR = Path.cwd()
SOURCE_DATA_DIR = PROJECT_DIR / "data"
OUTPUT_DIR = PROJECT_DIR / "outputs" / "compact_model"
CREDENTIALS_PATH = PROJECT_DIR / "config" / "statiz_credentials.json"


TARGET_DATE = "2026-05-28"
START_YEAR = 2023
TRAIN_START_YEAR = 2023
TRAIN_END_YEAR = 2025

# logloss: 확률 안정성 중심, accuracy: 맞힌 경기 수 중심
SELECT_BY = "logloss"
RANDOM_STATE = 42

# True이면 데이터 최신화 셀을 실행했을 때 Statiz API를 호출합니다.
RUN_DATA_UPDATE = True
UPDATE_START_DATE = None  # None이면 기존 raw_games.csv의 마지막 날짜 다음 날부터 TARGET_DATE까지 수집
SLEEP_SECONDS = 0.3
MAX_RETRIES = 3
RETRY_SLEEP_SECONDS = 5.0
REFRESH_RECENT_DAYS = 1  # 빠른 예측용: TARGET_DATE 포함 최근 2일을 다시 확인. 필요하면 3으로 늘리세요.
UPDATE_PLAYER_DAYS = True  # False면 일정/라인업만 빠르게 갱신. 전날 선수 기록까지 새로 반영하려면 True.

# 제출 CSV/모델 파일 저장 여부입니다. 자동 제출만 할 거면 False여도 됩니다.
SAVE_OUTPUTS = False

ALLOW_EQUAL_50 = False
SUBMIT_SLEEP_SECONDS = 0.5

os.chdir(PROJECT_DIR)
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

required_files = [
    SOURCE_DATA_DIR / "raw_games.csv",
    SOURCE_DATA_DIR / "raw_lineups.csv",
    SOURCE_DATA_DIR / "raw_batter_day.csv",
    SOURCE_DATA_DIR / "raw_pitcher_day.csv",
    PROJECT_DIR / "collect_raw_data.py",
    PROJECT_DIR / "statiz_api_client.py",
    CREDENTIALS_PATH,
]
missing = [str(path) for path in required_files if not path.exists()]
if missing:
    raise FileNotFoundError("Missing required source files:\n" + "\n".join(missing))

print("project_dir =", PROJECT_DIR)
print("source_data_dir =", SOURCE_DATA_DIR)
print("output_dir =", OUTPUT_DIR)

# %%
import statiz0517_compact_model as compact_model

importlib.reload(compact_model)
print("module loaded")

# %% [markdown]
# ## 1. 데이터 최신화
#
# `TARGET_DATE`까지 필요한 일정과 라인업을 Statiz API로 수집합니다.
#
# - 기본값은 빠른 예측용입니다: `UPDATE_PLAYER_DAYS=False`이면 타자/투수 일별 성적 재수집을 건너뜁니다.
# - 라인업 공개 직후 최종 제출할 때는 보통 이 빠른 모드가 적합합니다.
# - 전날 경기 선수 기록까지 새로 반영하고 싶으면 설정 셀에서 `UPDATE_PLAYER_DAYS=True`로 바꾼 뒤 실행하세요. 이 경우 API 호출이 많아져 오래 걸립니다.
# - `REFRESH_RECENT_DAYS=1`이면 오늘과 어제 일정/라인업을 다시 확인합니다. 오래된 빈 데이터가 의심되면 3으로 늘리면 됩니다.

# %%
import statiz0517_data_update as data_update

importlib.reload(data_update)

refresh_result = data_update.refresh_data_to_target_date(
    project_dir=PROJECT_DIR,
    data_dir=SOURCE_DATA_DIR,
    credentials_path=CREDENTIALS_PATH,
    target_date=TARGET_DATE,
    update_start_date=UPDATE_START_DATE,
    refresh_recent_days=REFRESH_RECENT_DAYS,
    sleep_seconds=SLEEP_SECONDS,
    max_retries=MAX_RETRIES,
    retry_sleep_seconds=RETRY_SLEEP_SECONDS,
    run_data_update=RUN_DATA_UPDATE,
    collect_player_days=UPDATE_PLAYER_DAYS,
)

refresh_result

# %% [markdown]
# ## 1-1. 당일 경기 데이터 확인
#
# `TARGET_DATE` 경기 일정, 선발투수, 라인업이 잘 들어왔는지 확인합니다. 라인업 공개 전이면 `lineup_ready=False`가 나올 수 있습니다.

# %%
target_data_check = data_update.check_target_date_data(SOURCE_DATA_DIR, TARGET_DATE)

display(target_data_check["summary"])
display(target_data_check["games"])

if bool(target_data_check["ready"]):
    print("TARGET_DATE 경기 데이터가 예측 가능한 상태입니다.")
else:
    print("아직 일정/선발투수/라인업 중 부족한 항목이 있습니다.")
    print("라인업 공개 전이면 정상일 수 있고, 공개 후에는 데이터 최신화 셀을 한 번 더 실행하세요.")

# %% [markdown]
# ## 2. 피처 테이블 생성
#
# 이 셀은 경기별로 예측에 필요한 변수를 만듭니다. 같은 날짜 경기 결과는 사용하지 않고, 경기 전까지의 데이터만 사용합니다.

# %%
feature_table = compact_model.build_feature_table(
    source_data_dir=SOURCE_DATA_DIR,
    start_year=START_YEAR,
)

feature_columns, numeric_features, categorical_features = compact_model.get_feature_columns(feature_table)

print("feature_table shape =", feature_table.shape)
print("feature_count =", len(feature_columns))
print("numeric_features =", len(numeric_features))
print("categorical_features =", len(categorical_features))
print("date_range =", feature_table["game_date"].min(), "->", feature_table["game_date"].max())
display(feature_table.groupby("season").size().rename("games"))
display(feature_table[["s_no", "game_date", "awayTeam", "homeTeam", "awaySPName", "homeSPName", "home_win", "has_result"]].tail(10))

# %% [markdown]
# ## 3. 모델 비교
#
# `2023 -> 2024`, `2023~2024 -> 2025` 방식으로 연도별 검증을 합니다. 기본 선택 기준은 확률 품질을 보는 `logloss`입니다.

# %%
metrics, best_model_name, feature_columns, numeric_features, categorical_features = compact_model.evaluate_models(
    feature_table=feature_table,
    train_start_year=TRAIN_START_YEAR,
    train_end_year=TRAIN_END_YEAR,
    select_by=SELECT_BY,
    random_state=RANDOM_STATE,
)

print("best_model_name =", best_model_name)
display(metrics)

# %% [markdown]
# ## 4. 최종 모델 학습
#
# 검증에서 선택된 모델을 `TRAIN_START_YEAR ~ TRAIN_END_YEAR` 전체 데이터로 다시 학습합니다.

# %%
pipeline = compact_model.fit_final_model(
    feature_table=feature_table,
    best_model_name=best_model_name,
    numeric_features=numeric_features,
    categorical_features=categorical_features,
    train_start_year=TRAIN_START_YEAR,
    train_end_year=TRAIN_END_YEAR,
    random_state=RANDOM_STATE,
)

print("final model fitted:", best_model_name)

# %% [markdown]
# ## 5. 타깃 날짜 예측
#
# `TARGET_DATE`에 해당하는 경기의 홈팀 승률을 예측합니다. 데이터에 해당 날짜 경기와 라인업이 있어야 합니다.

# %%
predictions = compact_model.predict_target_date(
    feature_table=feature_table,
    pipeline=pipeline,
    feature_columns=feature_columns,
    target_date=TARGET_DATE,
    best_model_name=best_model_name,
)

display(predictions)

# %% [markdown]
# ## 6. 제출 미리보기 및 선택 저장
#
# 제출에 필요한 `s_no`, `percent` 표를 만듭니다. `SAVE_OUTPUTS=True`일 때만 CSV와 모델 파일을 저장합니다.

# %%
submission = predictions[["s_no", "pred_home_win_pct"]].rename(columns={"pred_home_win_pct": "percent"}).copy()
submission["percent"] = submission["percent"].round(2)
submission = submission.sort_values("s_no").reset_index(drop=True)

if not submission["percent"].between(0.01, 99.99).all():
    raise ValueError("percent는 0.01 이상 99.99 이하만 제출 가능합니다.")
if not ALLOW_EQUAL_50 and submission["percent"].eq(50.00).any():
    raise ValueError("percent=50.00은 대회 제출에서 실패 처리될 수 있어 막아뒀습니다.")

display(submission)

if SAVE_OUTPUTS:
    model_path, submission_path = compact_model.save_outputs(
        output_dir=OUTPUT_DIR,
        feature_table=feature_table,
        metrics=metrics,
        pipeline=pipeline,
        predictions=predictions,
        target_date=TARGET_DATE,
    )
    print("model_path =", model_path)
    print("submission_path =", submission_path)
else:
    print("SAVE_OUTPUTS=False: CSV 저장은 건너뛰고, 아래 자동 제출 셀에서 submission 표를 바로 사용합니다.")

# %% [markdown]
# ## 7. 사용 피처 확인
#
# 이번 모델이 실제로 어떤 변수들을 쓰는지 확인하는 선택 셀입니다. 매일 예측할 때는 건너뛰어도 됩니다.

# %%
print("feature_count =", len(feature_columns))
for column in feature_columns:
    print(column)

# %% [markdown]
# ## 8. 스탯티즈 자동 제출
#
# 노트북의 마지막 셀입니다. 이 셀을 실행하면 바로 Statiz `prediction/savePrediction` API로 실제 제출됩니다.
#
# 제출하지 않을 거면 이 마지막 셀만 실행하지 않으면 됩니다.

# %%
# from statiz_api_client import StatizApiClient, load_credentials
# from submit_predictions import submit_rows

# if "submission" not in globals():
#     raise RuntimeError("먼저 '제출 미리보기 및 선택 저장' 셀을 실행해서 submission 표를 만들어야 합니다.")

# print("실제 제출을 시작합니다.")
# print("TARGET_DATE =", TARGET_DATE)
# display(submission)

# api_key, secret = load_credentials(credentials_path=CREDENTIALS_PATH)
# client = StatizApiClient(api_key=api_key, secret=secret, sleep_seconds=SUBMIT_SLEEP_SECONDS)
# submit_result = submit_rows(submission, client=client, submit=True)

# display(submit_result)

# if SAVE_OUTPUTS:
#     OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
#     log_path = OUTPUT_DIR / f"submission_api_log_{TARGET_DATE}_submitted.csv"
#     submit_result.to_csv(log_path, index=False, encoding="utf-8-sig")
#     print("submission_log_path =", log_path)

# %% [markdown]
# # 자동제출 14시 이후

# %%
# # After-14: predict/prepare only games whose teams did not play at 14:00.
# import pandas as pd

# if "predictions" not in globals():
#     raise RuntimeError("Run the target-date prediction cell first.")

# schedule = pd.read_csv(SOURCE_DATA_DIR / "raw_games.csv", low_memory=False)
# schedule["game_date"] = pd.to_datetime(
#     pd.to_numeric(schedule["gameDate"], errors="coerce"),
#     unit="s",
#     errors="coerce",
# ).dt.normalize()

# target_day = pd.Timestamp(TARGET_DATE).normalize()
# target_schedule = schedule.loc[schedule["game_date"].eq(target_day)].copy()
# if target_schedule.empty:
#     raise ValueError(f"No schedule rows found for TARGET_DATE={TARGET_DATE}")

# game_times = target_schedule.get("hm", pd.Series("", index=target_schedule.index)).fillna("").astype(str)
# early_games = target_schedule.loc[game_times.str.startswith("14:")].copy()

# excluded_team_codes: set[int] = set()
# if not early_games.empty:
#     excluded_team_codes.update(pd.to_numeric(early_games["awayTeam"], errors="coerce").dropna().astype(int))
#     excluded_team_codes.update(pd.to_numeric(early_games["homeTeam"], errors="coerce").dropna().astype(int))

# away_team_codes = pd.to_numeric(predictions["awayTeam"], errors="coerce").astype("Int64")
# home_team_codes = pd.to_numeric(predictions["homeTeam"], errors="coerce").astype("Int64")
# exclude_mask = away_team_codes.isin(excluded_team_codes) | home_team_codes.isin(excluded_team_codes)

# excluded_predictions = predictions.loc[exclude_mask].sort_values("s_no").reset_index(drop=True)
# remaining_predictions = predictions.loc[~exclude_mask].sort_values("s_no").reset_index(drop=True)

# remaining_submission = (
#     remaining_predictions[["s_no", "pred_home_win_pct"]]
#     .rename(columns={"pred_home_win_pct": "percent"})
#     .copy()
# )
# remaining_submission["percent"] = remaining_submission["percent"].round(2)
# remaining_submission = remaining_submission.sort_values("s_no").reset_index(drop=True)

# print("excluded_14_team_codes =", sorted(excluded_team_codes))
# print(f"remaining_games = {len(remaining_predictions)} / {len(predictions)}")

# print("14:00-team games excluded from this remaining submission:")
# display(excluded_predictions)

# print("Remaining predictions:")
# display(remaining_predictions)

# print("Remaining submission table:")
# display(remaining_submission)

# if SAVE_OUTPUTS:
#     OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
#     remaining_prediction_path = OUTPUT_DIR / f"predictions_{TARGET_DATE}_excluding_14_teams.csv"
#     remaining_submission_path = OUTPUT_DIR / f"submission_ready_{TARGET_DATE}_excluding_14_teams.csv"
#     remaining_predictions.to_csv(remaining_prediction_path, index=False, encoding="utf-8-sig")
#     remaining_submission.to_csv(remaining_submission_path, index=False, encoding="utf-8-sig")
#     print("remaining_prediction_path =", remaining_prediction_path)
#     print("remaining_submission_path =", remaining_submission_path)

# %%
# # Submit only the remaining games after excluding teams that played at 14:00.
# from statiz_api_client import StatizApiClient, load_credentials
# from submit_predictions import submit_rows

# if "remaining_submission" not in globals():
#     raise RuntimeError("Run the previous After-14 remaining submission cell first.")

# remaining_submission_to_submit = remaining_submission.copy()
# remaining_submission_to_submit["s_no"] = pd.to_numeric(remaining_submission_to_submit["s_no"], errors="coerce")
# remaining_submission_to_submit["percent"] = pd.to_numeric(remaining_submission_to_submit["percent"], errors="coerce").round(2)
# remaining_submission_to_submit = remaining_submission_to_submit.dropna(subset=["s_no", "percent"]).copy()
# remaining_submission_to_submit["s_no"] = remaining_submission_to_submit["s_no"].astype(int)
# remaining_submission_to_submit = remaining_submission_to_submit.sort_values("s_no").drop_duplicates("s_no", keep="last").reset_index(drop=True)

# if remaining_submission_to_submit.empty:
#     raise RuntimeError("No remaining games to submit.")
# if not remaining_submission_to_submit["percent"].between(0.01, 99.99).all():
#     raise ValueError("percent must be between 0.01 and 99.99.")
# if not ALLOW_EQUAL_50 and remaining_submission_to_submit["percent"].eq(50.00).any():
#     raise ValueError("percent=50.00 is treated as failed prediction by contest rules.")

# print("Submitting remaining games only.")
# print("TARGET_DATE =", TARGET_DATE)
# display(remaining_submission_to_submit)

# api_key, secret = load_credentials(credentials_path=CREDENTIALS_PATH)
# client = StatizApiClient(api_key=api_key, secret=secret, sleep_seconds=SUBMIT_SLEEP_SECONDS)
# remaining_submit_result = submit_rows(remaining_submission_to_submit, client=client, submit=True)

# display(remaining_submit_result)

# OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
# remaining_submission_log_path = OUTPUT_DIR / f"submission_api_log_{TARGET_DATE}_excluding_14_teams_submitted.csv"
# remaining_submit_result.to_csv(remaining_submission_log_path, index=False, encoding="utf-8-sig")
# print("remaining_submission_log_path =", remaining_submission_log_path)
