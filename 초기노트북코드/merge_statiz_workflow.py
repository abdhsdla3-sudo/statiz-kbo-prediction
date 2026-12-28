# %% [markdown]
# # Statiz 모델 합치기 실행 노트북
#
# 이 노트북은 statiz_model_training.ipynb, statiz_model_pipeline.py, statiz_live_feature_pipeline.py를 하나의 실행 가능한 노트북으로 합친 래퍼입니다. 필요한 패키지와 API 키를 설정하고, 로스터와 데이터 파이프라인을 연결합니다.

# %%
from pathlib import Path
import pandas as pd
import sys
import os

print('환경 경로:', Path.cwd())

try:
    from statiz_api_client import StatizAPIClient
    from statiz_live_feature_pipeline import FeatureBuilderConfig, StatizFeatureBuilder, FEATURE_COLUMNS
    from statiz_model_pipeline import ModelConfig, train_matchup_model, prepare_model_frame, build_feature_history, predict_with_bundle, build_prediction_json_payload
except Exception as e:
    print('모듈 임포트 시도 실패:', e)

# %%
ROSTER_CSV_PATH = r"LG_batters_2025.csv"
OUTPUT_DIR = Path(r"outputs")

try:
    roster_df = pd.read_csv(ROSTER_CSV_PATH)
    print('로스터 샘플:\n', roster_df.head(), 'shape=', roster_df.shape)
except Exception as e:
    print('로스터 파일 로드 실패:', e)

# %%
API_KEY = os.environ.get("STATIZ_API_KEY", "")
API_SECRET = os.environ.get("STATIZ_API_SECRET", "")
BASE_URL = "https://api.statiz.co.kr/baseballApi"
min_interval_seconds = 1
max_retries = 8
retry_backoff_seconds = 10

try:
    client = StatizAPIClient(
        api_key=API_KEY,
        secret=API_SECRET,
        base_url=BASE_URL,
        min_interval_seconds=min_interval_seconds,
        max_retries=max_retries,
        retry_backoff_seconds=retry_backoff_seconds,
    )
    print('API 클라이언트 초기화 완료')
except Exception as e:
    print('API 클라이언트 초기화 실패:', e)
    client = None

# %%
feature_config = FeatureBuilderConfig(
    roster_code=1,
    recent_pitcher_games=3,
    recent_batter_days=7,
    bullpen_fresh_days=3,
    bullpen_recent_days=7,
    team_record_period="D30",
)
feature_builder = StatizFeatureBuilder(client=client, config=feature_config) if client is not None else None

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
    "history_start_date": "2025-09-28",
    "history_end_date": "2025-10-26",
    "predict_date": "2026-03-29",
})

# %%
history_df = build_feature_history(
    client=client,
    start_date='2025-09-28',
    end_date='2025-10-26',
    builder=feature_builder,
    model_config=model_config,
    verbose=True,
)
print(history_df.head(), history_df.shape)

# %%
bundle = train_matchup_model(feature_df=history_df, model_config=model_config)
print('Best model:', bundle.best_model_name)
print(bundle.metrics_df.head())

# %%
# Prediction input: for demonstration, reuse history_df; in practice, provide upcoming game data
prediction_input_df = history_df.copy()
pred_json = build_prediction_json_payload(
    bundle=bundle,
    prediction_df=prediction_input_df,
    history_start_date='2025-09-28',
    history_end_date='2025-10-26',
    predict_date='2026-03-29',
)
print('Prediction payload keys:', list(pred_json.keys()))

# %%
# Attempt to merge with roster, using a common key if present
join_keys = [c for c in ['sp_id','home_sp_id','away_sp_id','player_id','id','roster_id'] if c in roster_df.columns]
if join_keys:
    key = join_keys[0]
    if key in history_df.columns:
        merged = roster_df.merge(history_df, left_on=key, right_on=key, how='left')
    else:
        merged = roster_df.copy()
else:
    merged = roster_df.copy()

OUTPUT_MERGED = OUTPUT_DIR / 'LG_batters_2025_with_statiz.csv'
OUTPUT_MERGED.parent.mkdir(parents=True, exist_ok=True)
try:
    merged.to_csv(OUTPUT_MERGED, index=False)
    print('Merged data saved to', OUTPUT_MERGED)
except Exception as e:
    print('저장 실패:', e)

# %% [markdown]
# 다음 단계
# - API 키를 발급받아 API_KEY/API_SECRET에 채워넣으세요.
# - 로스터 경로와 출력 디렉토리는 필요에 따라 수정 가능합니다.
# - 실제 운영 환경에서는 prediction_input_df를 선수 로스터와 향후 경기 데이터로 채워 주시고, predict_with_bundle를 통해 예측을 생성합니다.
