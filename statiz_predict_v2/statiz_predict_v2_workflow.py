# 노트북의 셀을 그대로 옮긴 파일입니다. 실행 결과는 포함하지 않습니다.
# VS Code나 Jupyter에서 이 파일이 있는 폴더를 기준으로 셀 단위로 실행하세요.

from IPython.display import display

# %% [markdown]
# # Statiz Predict v2 Workflow
#
# 친구가 준 `statiz_predict_v2_api_code_minimal` 모델을 주피터에서 실행하기 위한 운영용 노트북입니다.
#
# 우리 원래 방식처럼 아래 흐름으로 구성했습니다.
#
# - 당일 경기/라인업 공개 여부 확인
# - 최근 데이터 수집 및 예측 실행
# - 예측 결과 확인
# - 경기 시작 시간별로 제출표 분리
# - 선택한 시간대만 dry-run 또는 실제 제출

# %% [markdown]
# ## 0. 설정
#
# `TARGET_DATE`만 예측하려는 날짜로 바꾸면 됩니다. 특정 시간대 경기만 제출하려면 아래 `SUBMIT_GAME_TIME`에 `"14:00"`, `"17:00"`, `"18:30"`처럼 입력하세요.

# %%
from pathlib import Path
import os
import sys
import subprocess
import json
import importlib
import pandas as pd

PROJECT_DIR = Path.cwd()
DATA_DIR = PROJECT_DIR / "data_full"
PREDICTION_DIR = DATA_DIR / "predictions"
CREDENTIALS_PATH = PROJECT_DIR / "config" / "statiz_credentials.json"
MANIFEST_PATH = DATA_DIR / "model_outputs" / "enhanced_fs_mi100_plus_lineup_acc" / "enhanced_manifest.json"

TARGET_DATE = "2026-09-17"
LOOKBACK_DAYS = 14

# API 호출 간격입니다. 서버 제한이 걸리면 1.0으로 올리고, 빠르게 돌리고 싶으면 0.5~0.7 정도를 씁니다.
SLEEP_SECONDS = 0.7
MAX_RETRIES = 3
RETRY_SLEEP_SECONDS = 5.0

# 이미 수집된 데이터로 예측만 다시 하고 싶을 때 True.
SKIP_COLLECTION = False

# 추가 상황별 피처까지 새로 수집하고 싶을 때만 True. 오래 걸릴 수 있습니다.
COLLECT_PLAYER_SITUATION = False

# None이면 전체 경기 제출표를 사용합니다. 특정 시간대만 제출하려면 "14:00", "17:00", "18:30"처럼 입력하세요.
SUBMIT_GAME_TIME = None
os.chdir(PROJECT_DIR)
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

required_files = [
    PROJECT_DIR / "run_daily_enhanced_prediction.py",
    PROJECT_DIR / "predict_game_day.py",
    PROJECT_DIR / "submit_predictions.py",
    CREDENTIALS_PATH,
    MANIFEST_PATH,
]
missing_files = [str(path) for path in required_files if not path.exists()]
if missing_files:
    raise FileNotFoundError("Missing required files:\n" + "\n".join(missing_files))

print("PROJECT_DIR =", PROJECT_DIR)
print("DATA_DIR =", DATA_DIR)
print("TARGET_DATE =", TARGET_DATE)
print("SUBMIT_GAME_TIME =", SUBMIT_GAME_TIME)

# %% [markdown]
# ## 1. 모델 파일 확인
#
# 저장된 모델과 manifest가 정상적으로 잡히는지 확인합니다.

# %%
manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
model_path = Path(manifest["best_model_path"])
if not model_path.is_absolute():
    model_path = PROJECT_DIR / model_path

print("scenario =", manifest.get("scenario"))
print("best_model =", manifest.get("best_model"))
print("best_candidate =", manifest.get("best_candidate"))
print("model_input_columns =", len(manifest.get("model_input_columns", [])))
print("model_path =", model_path)
print("model_exists =", model_path.exists())

if not model_path.exists():
    raise FileNotFoundError(model_path)

# %% [markdown]
# ## 2. 당일 경기/라인업 공개 여부 확인
#
# 예측을 돌리기 전에 Statiz API에서 당일 경기와 공식 라인업이 얼마나 들어와 있는지 확인합니다.
#
# 라인업이 아직 안 나온 경기는 예측 단계에서 이전 경기 라인업을 대체로 사용할 수 있습니다.

# %%
import predict_game_day as predict_module
from statiz_api_client import StatizApiClient, load_credentials

importlib.reload(predict_module)

api_key, secret = load_credentials(credentials_path=CREDENTIALS_PATH)
client = StatizApiClient(api_key=api_key, secret=secret, sleep_seconds=SLEEP_SECONDS)
target_day = pd.Timestamp(TARGET_DATE).date()

live_games = predict_module.fetch_target_games(client, target_day)
live_lineups = predict_module.fetch_live_target_lineups(client, live_games)

if live_lineups.empty:
    lineup_counts = pd.DataFrame(columns=["s_no", "t_code", "lineup_count"])
else:
    batter_rows = live_lineups.loc[predict_module.live_batter_lineup_mask(live_lineups)].copy()
    lineup_counts = (
        batter_rows.groupby(["s_no", "t_code"], as_index=False)
        .size()
        .rename(columns={"size": "lineup_count"})
    )

status = live_games[["s_no", "game_date", "hm", "awayTeam", "homeTeam", "awaySPName", "homeSPName"]].copy()
status["awayTeamName"] = status["awayTeam"].map(predict_module.TEAM_NAME_MAP).fillna(status["awayTeam"].astype(str))
status["homeTeamName"] = status["homeTeam"].map(predict_module.TEAM_NAME_MAP).fillna(status["homeTeam"].astype(str))
status["game_time"] = status["hm"].astype(str).str.slice(0, 5)

for side in ["away", "home"]:
    team_col = f"{side}Team"
    count_col = f"{side}_lineup_count"
    counts = lineup_counts.rename(columns={"t_code": team_col, "lineup_count": count_col})[["s_no", team_col, count_col]]
    status = status.merge(counts, on=["s_no", team_col], how="left")
    status[count_col] = status[count_col].fillna(0).astype(int)

status["away_lineup_ready"] = status["away_lineup_count"].ge(9)
status["home_lineup_ready"] = status["home_lineup_count"].ge(9)
status["lineup_ready"] = status["away_lineup_ready"] & status["home_lineup_ready"]

display_columns = [
    "s_no", "game_time", "awayTeamName", "homeTeamName", "awaySPName", "homeSPName",
    "away_lineup_count", "home_lineup_count", "lineup_ready",
]
display(status[display_columns].sort_values(["game_time", "s_no"]).reset_index(drop=True))

time_summary = status.groupby("game_time", as_index=False).agg(
    games=("s_no", "count"),
    ready_games=("lineup_ready", "sum"),
)
time_summary["missing_lineup_games"] = time_summary["games"] - time_summary["ready_games"]
display(time_summary)

# %% [markdown]
# ## 3. 데이터 수집 및 예측 실행
#
# 최근 `LOOKBACK_DAYS`일 데이터를 API로 수집한 뒤 `TARGET_DATE` 경기를 예측합니다.
#
# 라인업이 없는 팀은 코드 내부에서 이전 경기 라인업을 찾아 대체합니다.

# %%
def run_step(command):
    print("실행 명령:")
    print(" ".join(map(str, command)))
    completed = subprocess.run(command, cwd=PROJECT_DIR)
    if completed.returncode != 0:
        raise subprocess.CalledProcessError(completed.returncode, command)

command = [
    sys.executable,
    "run_daily_enhanced_prediction.py",
    "--target-date", TARGET_DATE,
    "--lookback-days", str(LOOKBACK_DAYS),
    "--data-dir", str(DATA_DIR),
    "--training-data-dir", str(DATA_DIR),
    "--credentials-path", str(CREDENTIALS_PATH),
    "--manifest-path", str(MANIFEST_PATH),
    "--sleep-seconds", str(SLEEP_SECONDS),
    "--max-retries", str(MAX_RETRIES),
    "--retry-sleep-seconds", str(RETRY_SLEEP_SECONDS),
]

if SKIP_COLLECTION:
    command.append("--skip-collection")
if COLLECT_PLAYER_SITUATION:
    command.append("--collect-player-situation")

run_step(command)

# %% [markdown]
# ## 4. 예측 결과 확인
#
# `predictions_날짜.csv`와 `submission_ready_날짜.csv`를 불러옵니다. 라인업을 당일 공식으로 썼는지, 이전 경기 라인업으로 대체했는지도 같이 확인합니다.

# %%
predictions_path = PREDICTION_DIR / f"predictions_{TARGET_DATE}.csv"
submission_path = PREDICTION_DIR / f"submission_ready_{TARGET_DATE}.csv"

if not predictions_path.exists():
    raise FileNotFoundError(predictions_path)
if not submission_path.exists():
    raise FileNotFoundError(submission_path)

predictions = pd.read_csv(predictions_path, encoding="utf-8-sig")
submission = pd.read_csv(submission_path, encoding="utf-8-sig")

def normalize_game_time(value):
    if pd.isna(value):
        return "unknown"
    text = str(value).strip()
    if text.isdigit():
        text = text.zfill(4)
        return f"{text[:2]}:{text[2:]}"
    return text[:5]

def lineup_source_label(value, used_previous=False):
    if value == "official_today":
        return "당일 공식 라인업"
    if value == "previous_game" or bool(used_previous):
        return "이전 경기 라인업 대체"
    if value == "missing":
        return "라인업 없음"
    if pd.notna(value):
        return str(value)
    return "확인 불가"

predictions["game_time"] = predictions["hm"].map(normalize_game_time) if "hm" in predictions.columns else "unknown"
for side in ["away", "home"]:
    source_col = f"{side}_lineup_source"
    previous_col = f"{side}_used_previous_lineup"
    label_col = f"{side}_lineup_status_ko"
    if source_col in predictions.columns:
        predictions[label_col] = predictions.apply(
            lambda row: lineup_source_label(row.get(source_col), row.get(previous_col, False)),
            axis=1,
        )

preview_columns = [
    "s_no", "game_time", "awayTeamName", "homeTeamName", "awaySPName", "homeSPName",
    "away_lineup_status_ko", "away_lineup_source_date",
    "home_lineup_status_ko", "home_lineup_source_date",
    "pred_home_win_pct", "pick",
]
preview_columns = [column for column in preview_columns if column in predictions.columns]

print("predictions_path =", predictions_path)
print("submission_path =", submission_path)
display(predictions[preview_columns].sort_values(["game_time", "s_no"]).reset_index(drop=True))
display(submission)

# %% [markdown]
# ## 5. 경기 시간별 제출표 분리
#
# `14:00`, `17:00`, `18:30`처럼 경기 시작 시간별로 제출 CSV를 따로 만듭니다. 한 경기만 먼저 마감되는 날에는 해당 시간대만 먼저 제출할 수 있습니다.

# %%
time_slot_submission_paths = {}
time_slot_rows = []

for game_time, group in predictions.sort_values(["game_time", "s_no"]).groupby("game_time", sort=True):
    slot_submission = group[["s_no", "pred_home_win_pct"]].rename(columns={"pred_home_win_pct": "homeWinPct"}).copy()
    slot_submission["homeWinPct"] = pd.to_numeric(slot_submission["homeWinPct"], errors="coerce").round(2)
    safe_time = str(game_time).replace(":", "")
    slot_path = PREDICTION_DIR / f"submission_ready_{TARGET_DATE}_{safe_time}.csv"
    slot_submission.to_csv(slot_path, index=False, encoding="utf-8-sig")
    time_slot_submission_paths[str(game_time)] = slot_path
    time_slot_rows.append({
        "game_time": str(game_time),
        "games": len(slot_submission),
        "submission_path": str(slot_path),
    })

time_slot_summary = pd.DataFrame(time_slot_rows)
display(time_slot_summary)

for game_time, slot_path in time_slot_submission_paths.items():
    print(f"\n[{game_time}] {slot_path}")
    display(pd.read_csv(slot_path, encoding="utf-8-sig"))

# %% [markdown]
# ## 6. 제출 대상 선택
#
# `SUBMIT_GAME_TIME=None`이면 전체 경기 제출표를 사용합니다. 특정 시간대만 제출하려면 설정 셀에서 `SUBMIT_GAME_TIME="14:00"`처럼 바꾼 뒤 이 셀부터 다시 실행하세요.

# %%
if SUBMIT_GAME_TIME is None:
    selected_submission_path = submission_path
    print("제출 대상: 전체 경기")
else:
    if SUBMIT_GAME_TIME not in time_slot_submission_paths:
        available = ", ".join(time_slot_submission_paths.keys())
        raise ValueError(f"SUBMIT_GAME_TIME={SUBMIT_GAME_TIME!r} 없음. 가능한 값: {available}")
    selected_submission_path = time_slot_submission_paths[SUBMIT_GAME_TIME]
    print("제출 대상 시간대 =", SUBMIT_GAME_TIME)

selected_submission = pd.read_csv(selected_submission_path, encoding="utf-8-sig")
print("selected_submission_path =", selected_submission_path)
display(selected_submission)

# %% [markdown]
# ## 7. 제출 전 dry-run
#
# 실제 제출하지 않고, 선택한 제출표가 정상인지 확인합니다.

# %%
run_step([
    sys.executable,
    "submit_predictions.py",
    "--predictions-path", str(selected_submission_path),
    "--data-dir", str(DATA_DIR),
    "--credentials-path", str(CREDENTIALS_PATH),
    "--skip-closed",
])

# %% [markdown]
# ## 8. 실제 제출
#
# 이 마지막 셀을 실행하면 선택한 제출표가 Statiz API로 실제 제출됩니다.
#
# 제출하지 않을 거면 이 셀은 실행하지 마세요.

# %%
# 실제 제출 셀이라 주석 처리했습니다.
# run_step([
#     sys.executable,
#     "submit_predictions.py",
#     "--predictions-path", str(selected_submission_path),
#     "--data-dir", str(DATA_DIR),
#     "--credentials-path", str(CREDENTIALS_PATH),
#     "--sleep-seconds", "0.5",
#     "--submit",
#     "--skip-closed",
# ])
