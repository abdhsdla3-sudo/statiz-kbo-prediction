# %% [markdown]
# # Statiz Matchup Model Training
#
# Build historical features from the Statiz APIs, train a time-aware classifier, and score a target date.
#

# %%
from pathlib import Path
import json
import os
import sys

from IPython.display import display
import pandas as pd

PROJECT_DIR_OVERRIDE = ""
BOOTSTRAP_DIR = Path(PROJECT_DIR_OVERRIDE or os.environ.get("STATIZ_PROJECT_DIR", "") or Path.cwd()).expanduser().resolve()
if str(BOOTSTRAP_DIR) not in sys.path:
    sys.path.insert(0, str(BOOTSTRAP_DIR))

from statiz_project_paths import ensure_project_dir_on_sys_path, get_output_dir

CODE_DIR = ensure_project_dir_on_sys_path(PROJECT_DIR_OVERRIDE or None)
OUTPUT_DIR = get_output_dir(PROJECT_DIR_OVERRIDE or None)

{
    "project_dir": str(CODE_DIR),
    "output_dir": str(OUTPUT_DIR),
}

# %%
from statiz_api_client import StatizAPIClient
from statiz_live_feature_pipeline import FeatureBuilderConfig, StatizFeatureBuilder
from statiz_model_pipeline import (
    ModelConfig,
    build_feature_history,
    build_prediction_json_payload,
    predict_with_bundle,
    prepare_model_frame,
    train_matchup_model,
)

# %% [markdown]
# ## API Credentials And Dates
#
# Fill your Statiz API credentials and the training / prediction dates below.
#

# %%
API_KEY = os.environ.get("STATIZ_API_KEY", "")
API_SECRET = os.environ.get("STATIZ_API_SECRET", "")
BASE_URL = "https://api.statiz.co.kr/baseballApi"

min_interval_seconds = 1.0
max_retries = 8
retry_backoff_seconds = 10.0

history_start_date = "2025-09-28"
history_end_date = "2025-10-26"
predict_date = "2026-03-29"

history_output = OUTPUT_DIR / f"statiz_history_{history_start_date}_{history_end_date}.csv"
prediction_output = OUTPUT_DIR / f"statiz_predictions_{predict_date}.csv"
prediction_json_output = OUTPUT_DIR / f"statiz_predictions_{predict_date}.json"

# %%
client = StatizAPIClient(
    api_key=API_KEY,
    secret=API_SECRET,
    base_url=BASE_URL,
    min_interval_seconds=min_interval_seconds,
    max_retries=max_retries,
    retry_backoff_seconds=retry_backoff_seconds,
)

feature_builder = StatizFeatureBuilder(
    client=client,
    config=FeatureBuilderConfig(
        roster_code=1,
        recent_pitcher_games=3,
        recent_batter_days=7,
        bullpen_fresh_days=3,
        bullpen_recent_days=7,
        team_record_period="D30",
    ),
)

model_config = ModelConfig(
    random_state=42,
    n_splits=3,
    min_training_rows=20,
    sleep_seconds=0.0,
    ignore_build_errors=True,
)

print({
    "min_interval_seconds": min_interval_seconds,
    "max_retries": max_retries,
    "retry_backoff_seconds": retry_backoff_seconds,
    "history_start_date": history_start_date,
    "history_end_date": history_end_date,
    "predict_date": predict_date,
})

# %% [markdown]
# ## Build Historical Feature Table
#
# This step can take a while because it calls several APIs for each game date.
#

# %%
history_df = build_feature_history(
    client=client,
    start_date=history_start_date,
    end_date=history_end_date,
    builder=feature_builder,
    model_config=model_config,
    verbose=True,
)

display(history_df.head())
display(history_df.tail())
history_df.shape

# %%
prepared_train_df = prepare_model_frame(history_df)
print(f"raw rows: {len(history_df)}")
print(f"labeled rows: {len(prepared_train_df)}")
display(prepared_train_df.head())
prepared_train_df[["target_date", "game_id", "home_win_label"]].tail()

# %%
history_df.to_csv(history_output, index=False, encoding="utf-8-sig")
history_output

# %% [markdown]
# ## Train And Compare Models
#
# The notebook compares the available models with time-series cross validation and fits the best one on the full labeled history.
#

# %%
bundle = train_matchup_model(history_df, model_config=model_config)
print("best model:", bundle.best_model_name)
display(bundle.metrics_df)

# %% [markdown]
# ## Score A Target Date
#
# This builds the feature table for a target date and applies the trained model.
#

# %%
predict_feature_df = feature_builder.build_feature_table(predict_date)
display(predict_feature_df)
predict_feature_df.shape

# %%
prediction_df = predict_with_bundle(bundle, predict_feature_df)
display_columns = [
    "target_date",
    "game_id",
    "away_team_code",
    "home_team_code",
    "pred_home_win_probability",
    "pred_home_win",
    "pred_model_name",
    "lineup_source",
]
display(prediction_df.reindex(columns=display_columns))

# %%
prediction_df.to_csv(prediction_output, index=False, encoding="utf-8-sig")
prediction_output

# %%
prediction_payload = build_prediction_json_payload(
    bundle=bundle,
    prediction_df=prediction_df,
    history_start_date=history_start_date,
    history_end_date=history_end_date,
    predict_date=predict_date,
)

with open(prediction_json_output, "w", encoding="utf-8") as fp:
    json.dump(prediction_payload, fp, ensure_ascii=False, indent=2)

print(json.dumps(prediction_payload, ensure_ascii=False, indent=2))
prediction_json_output

# %% [markdown]
# ## Notes
#
# - If `lightgbm` or `xgboost` are installed later, the training module will automatically include them.
# - In the current environment, the model falls back to `HistGradientBoosting`, `RandomForest`, `LogisticRegression`, and a soft-voting ensemble.
# - If a date returns no scheduled games, the prediction frame will simply be empty.
#
