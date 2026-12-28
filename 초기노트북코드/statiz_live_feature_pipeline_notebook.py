# %% [markdown]
# # Statiz Live Feature Builder
#
# Build the matchup feature table for a target date using the Statiz prediction APIs.
#

# %%
from pathlib import Path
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
from statiz_live_feature_pipeline import FEATURE_COLUMNS, StatizFeatureBuilder, FeatureBuilderConfig

# %% [markdown]
# ## API Credentials
#
# Fill your Statiz API credentials below.
#

# %%
API_KEY = ""
API_SECRET = ""
BASE_URL = "https://api.statiz.co.kr/baseballApi"
min_interval_seconds = 5.0
max_retries = 8
retry_backoff_seconds = 10.0

client = StatizAPIClient(
    api_key=API_KEY,
    secret=API_SECRET,
    base_url=BASE_URL,
    min_interval_seconds=min_interval_seconds,
    max_retries=max_retries,
    retry_backoff_seconds=retry_backoff_seconds,
)
builder = StatizFeatureBuilder(client=client, config=FeatureBuilderConfig())

# %% [markdown]
# ## Build Features
#
# Run the next cell to create one row per game for the selected date.
#

# %%
target_date = "2025-04-25"
output_path = OUTPUT_DIR / f"statiz_features_{target_date}.csv"

schedule_df = client.get_game_schedule(target_date)
print(f"scheduled games: {len(schedule_df)}")
display(schedule_df)

feature_df = builder.build_feature_table(target_date)
display(feature_df)
feature_df.shape

# %%
display_columns = [
    "game_id",
    "away_team_code",
    "home_team_code",
    "sp_fip_adv",
    "sp_whip_adv",
    "sp_kbb_adv",
    "sp_hr9_adv",
    "sp_qs_rate_adv",
    "sp_recent3_era_adv",
    "sp_recent3_whip_adv",
    "sp_rest_days_adv",
    "lineup_avg_wrcplus_adv",
    "lineup_avg_obp_adv",
    "lineup_avg_slg_adv",
    "lineup_avg_bbk_adv",
    "lineup_sum_waroff_adv",
    "lineup_vs_spHand_ops_adv",
    "lineup_recent7_ops_adv",
    "team_batting_ops_d30_adv",
    "team_pitching_era_d30_adv",
    "team_pitching_whip_d30_adv",
    "bullpen_fresh_adv",
    "bullpen_recent7_era_adv",
    "stadium_code",
    "weather_code",
    "temperature",
    "humidity",
    "wind_speed",
    "rain_probability",
    "lineup_source",
    "home_win_label",
]

if feature_df.empty:
    print("No games or no feature rows were returned for this date.")
    print("Available columns:", FEATURE_COLUMNS)
else:
    display(feature_df.reindex(columns=display_columns))

# %%
feature_df.to_csv(output_path, index=False, encoding="utf-8-sig")
output_path

# %% [markdown]
# ## Notes
#
# - `lineup_source = confirmed` means the notebook used the announced lineup.
# - `lineup_source = mixed` means one side used a confirmed lineup and the other used roster fallback.
# - `lineup_source = roster_fallback` means the lineup had to be estimated from the roster and season stats.
#
