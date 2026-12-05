# 실행 안내 (Windows cmd)

공개본에는 데이터·학습 모델이 없습니다. 아래 명령은 이용 권한이 있는 데이터와 API 인증정보를 별도로 준비한 경우를 위한 구현 참고입니다. 대회 종료 후 실제 수집·제출 동작은 검증하지 않았습니다.

## Python 환경

저장소 루트에서 실행합니다.

```cmd
python -m venv .venv
.venv\Scripts\activate.bat
python -m pip install -r requirements.txt
```

CatBoost 실험이 필요할 때만 `statiz_predict_v2/requirements-optional.txt`를 추가 설치합니다.

## 인증 설정

`statiz_predict_v2`와 `statiz_predict_v2_api_code_minimal`은 각 폴더의 `config/statiz_credentials.example.json`을 로컬 `statiz_credentials.json`으로 복사해 값을 입력하거나, 다음 환경변수를 이용합니다.

```cmd
set STATIZ_API_KEY=YOUR_STATIZ_API_KEY
set STATIZ_API_SECRET=YOUR_STATIZ_API_SECRET
```

`statiz_predict_v1`, `statiz_predict_v1.1`도 환경변수를 이용합니다. 초기 코드는 과거 노트북·로컬 파일을 참조할 수 있으므로 보관용으로 참고하세요.

## v2 학습과 예측

권한을 확보한 수집 데이터를 `statiz_predict_v2/data`에 준비한 뒤 실행합니다. 원본 코드의 필수 입력 형식은 `collect_raw_data.py`, `build_training_base.py`에서 확인할 수 있습니다.

```cmd
cd statiz_predict_v2
python build_training_base.py --data-dir data
python train_enhanced_models.py --data-dir data --scenario-name enhanced_v1 --calibration-method sigmoid
```

학습 후 생성된 `data/model_outputs/enhanced_v1/enhanced_manifest.json`의 `best_model_path`를 확인하고 `MODEL_FILE.joblib`을 실제 파일명으로 바꿉니다. 예시 날짜도 준비한 데이터에 맞춥니다.

```cmd
python predict_game_day.py --date 2026-06-10 --model-path data\model_outputs\enhanced_v1\MODEL_FILE.joblib --manifest-path data\model_outputs\enhanced_v1\enhanced_manifest.json --data-dir data
```

수집 및 제출 옵션은 각 스크립트의 `--help`로 확인할 수 있습니다. 공개본 준비 과정에서는 수집이나 실제 제출을 실행하지 않았습니다.

## 대시보드

저장소 루트의 가상환경을 활성화한 상태에서 백엔드 설정 예제를 복사합니다. `conda_python`은 현재 사용하는 Python 실행 파일 경로로, 데이터와 manifest 경로는 직접 준비한 파일로 수정합니다.

```cmd
python -m pip install -r statiz_predict_v2\backend\requirements.txt
copy statiz_predict_v2\backend\dashboard_config.example.json statiz_predict_v2\backend\dashboard_config.json
cd statiz_predict_v2\backend
python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

별도 cmd 창에서 프론트엔드를 실행합니다. Vite 7의 Node.js 요구사항에 맞는 환경을 사용합니다.

```cmd
cd statiz_predict_v2\frontend
npm ci
npm run dev -- --host 127.0.0.1
```

브라우저에서 `http://127.0.0.1:5173`에 접속합니다. 데이터나 모델을 준비하지 않으면 수집·예측 화면을 끝까지 실행할 수 없습니다.

## 정적 검증

```cmd
python scripts\check_public_release.py
python -m compileall -q Codex코드 statiz_predict_v1 statiz_predict_v1.1 statiz_predict_v2 statiz_predict_v2_api_code_minimal
cd statiz_predict_v2\frontend
npm ci
npm run build
```
