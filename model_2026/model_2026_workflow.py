# 노트북의 셀을 그대로 옮긴 파일입니다. 실행 결과는 포함하지 않습니다.
# VS Code나 Jupyter에서 이 파일이 있는 폴더를 기준으로 셀 단위로 실행하세요.

from IPython.display import display

# %% [markdown]
# # 2026 Model Workflow
#
# This notebook is the new workspace for the 2026-only model flow.
#
# Current scope:
# - direct control of `TARGET_DATE`, `START_DATE`, `END_DATE`
# - live schedule / lineup fetch helpers
# - submission preview and submit cell
#
# Next scope:
# - 2026-only window feature builder
# - 2026-only model training and prediction cells

# %%
from pathlib import Path
import os
import sys
import importlib

PROJECT_DIR = Path.cwd()
CODEX_CODE_DIR = PROJECT_DIR.parent / "Codex코드"
DATA_DIR = PROJECT_DIR / "data"
OUTPUT_DIR = PROJECT_DIR / "outputs"

os.chdir(PROJECT_DIR)
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

print(PROJECT_DIR)
print(CODEX_CODE_DIR)

# %%
TARGET_DATE = "2026-05-15"
START_DATE = "2026-04-15"
END_DATE = "2026-05-14"
DRY_RUN = True
SLEEP_SECONDS = 1.0

# %%
import model_2026_utils as model_utils

importlib.reload(model_utils)

SOURCE_DATA_DIR = model_utils.ensure_local_source_data_dir()
SOURCE_MANIFEST = model_utils.read_local_source_manifest()
window = model_utils.WindowConfig.from_strings(TARGET_DATE, START_DATE, END_DATE)
window.validate()
print("SOURCE_DATA_DIR =", SOURCE_DATA_DIR)
print("UPSTREAM_SOURCE_DIR =", SOURCE_MANIFEST.get("upstream_source_dir", ""))
window

# %%
client = model_utils.build_client(sleep_seconds=SLEEP_SECONDS)
target_games = model_utils.fetch_games_for_date(client, window.target_date)
target_games[["s_no", "game_date", "awayTeam", "homeTeam", "awaySPName", "homeSPName"]]

# %%
target_lineups = model_utils.fetch_lineups_for_games(client, target_games)
lineup_status = model_utils.lineup_status_table(target_games, target_lineups)
lineup_status

# %%
window_source = model_utils.load_window_source_data(
    START_DATE,
    END_DATE,
    source_data_dir=SOURCE_DATA_DIR,
)
print("loaded_from =", SOURCE_DATA_DIR)
for name, frame in window_source.items():
    print(name, len(frame))
    if not frame.empty and "game_date" in frame.columns:
        print("  date_range:", frame["game_date"].min(), "->", frame["game_date"].max())

# %% [markdown]
# ## 2026 Window Model Prediction
#
# This step trains a temporary 2026-only model from completed 2026 regular-season games before `TARGET_DATE`.
# For the target-day prediction itself, it uses only the explicit `START_DATE ~ END_DATE` window that you entered above.

# %%
import model_2026_window as window_model

importlib.reload(window_model)

model_result = window_model.fit_and_predict_window_model(
    target_games=target_games,
    target_lineups=target_lineups,
    source_data_dir=SOURCE_DATA_DIR,
    target_date=TARGET_DATE,
    start_date=START_DATE,
    end_date=END_DATE,
)

print("selected_model =", model_result.best_model_name)
print("training_rows =", model_result.training_rows)
display(model_result.metrics)

predictions = (
    model_result.predictions.copy()
    .sort_values(["game_date", "s_no"])
    .reset_index(drop=True)
)

predictions[[
    "game_date",
    "awayTeamName",
    "homeTeamName",
    "awaySPName",
    "homeSPName",
    "pred_home_win_prob",
    "pred_home_win_pct",
    "pick",
    "selected_model",
    "window_start_date",
    "window_end_date",
]]

# %%
submission = model_utils.build_submission_frame(predictions)
submission_path = model_utils.save_submission_csv(submission, TARGET_DATE, OUTPUT_DIR)
print(submission_path)
submission

# %%
submit_result = model_utils.submit_predictions(client, submission, dry_run=DRY_RUN)
submit_result

# %%
submission = model_utils.build_submission_frame(predictions)

submission_path = model_utils.save_submission_csv(
    submission,
    TARGET_DATE,
    OUTPUT_DIR,
)

print("submission_path =", submission_path)
display(submission)

submit_result = model_utils.submit_predictions(
    client,
    submission,
    dry_run=True,   # 제출 테스트만
)

submit_result

# %%
submission = model_utils.build_submission_frame(predictions)

submission_path = model_utils.save_submission_csv(
    submission,
    TARGET_DATE,
    OUTPUT_DIR,
)

print("submission_path =", submission_path)
display(submission)

submit_result = model_utils.submit_predictions(
    client,
    submission,
    dry_run=True,   # 실제 제출할 때만 False로 변경
)

submit_result
