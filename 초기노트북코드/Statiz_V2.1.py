# %%
import pandas as pd
import json
import time
import hmac
import hashlib
import os
import requests
from urllib.parse import quote

# 1. 설정
API_KEY = os.environ.get("STATIZ_API_KEY", "")
SECRET  = os.environ.get("STATIZ_API_SECRET", "")
METHOD = "GET"
PATH_SEASON = "prediction/playerSeason"
BASE_URL = "https://api.statiz.co.kr/baseballApi"
CALL_DELAY = 5

# 2. 2025년 데이터만 추출 및 행 삭제 함수
def dataframe_from_playerSeason_json(data: dict) -> pd.DataFrame:
    frames = []
    for key in ["basic", "deepen"]:
        lst = data.get(key, {}).get("list", [])
        if lst:
            temp_df = pd.DataFrame(lst)
            year_col = 'year' if 'year' in temp_df.columns else 'gyear'
            if year_col in temp_df.columns:
                # 2025년이 아닌 행은 아예 삭제 (NaN 방지)
                temp_df = temp_df[temp_df[year_col].astype(str) == "2025"].copy()
                if not temp_df.empty:
                    frames.append(temp_df)

    if not frames: return pd.DataFrame()

    # 가로로 합친 후 중복 컬럼 제거
    df = pd.concat(frames, axis=1)
    df = df.loc[:, ~df.columns.duplicated()]

    # 최종적으로 한 번 더 2025년 체크
    final_y = 'year' if 'year' in df.columns else 'gyear'
    if final_y in df.columns:
        df = df[df[final_y].astype(str) == "2025"]
    return df

# 3. API 호출 함수 (서명 포함)
def fetch_player_season(p_no: str) -> dict:
    query = {"p_no": p_no}
    safe = "-_.!~*'()"
    normalized = "&".join(f"{quote(str(k), safe=safe)}={quote(str(v), safe=safe)}" for k, v in sorted(query.items()))
    timestamp = str(int(time.time()))
    payload = f"{METHOD}|{PATH_SEASON}|{normalized}|{timestamp}"
    signature = hmac.new(SECRET.encode("utf-8"), payload.encode("utf-8"), hashlib.sha256).hexdigest()

    url = f"{BASE_URL}/{PATH_SEASON}?{normalized}"
    headers = {"X-API-KEY": API_KEY, "X-TIMESTAMP": timestamp, "X-SIGNATURE": signature, "User-Agent": "Mozilla/5.0"}

    try:
        resp = requests.get(url, headers=headers, timeout=30)
        if resp.status_code == 429:
            wait = int(resp.headers.get("Retry-After", 70))
            print(f"\n[!] 과부하 대기 ({wait}초)...")
            time.sleep(wait)
            return fetch_player_season(p_no)
        return resp.json() if resp.status_code == 200 else {}
    except:
        return {}

# 4. 데이터 수집 실행 (ParserError 방지 로직 추가)
def collect_team_data(roster_dict, output_csv="HE_Batting_Roster.csv"):
    p_nos = [str(v['p_no']) for v in roster_dict.values()]
    total_players = len(p_nos)
    estimated_minutes = (total_players * (CALL_DELAY + 2)) / 60  # 대기시간 + 응답여유시간 2초

    print(f"🚀 데이터 수집을 시작합니다. (대상: {total_players}명)")
    print(f"⏱️ 예상 소요 시간: 약 {estimated_minutes:.1f}분 (설정된 간격: {CALL_DELAY}초)")
    print("=" * 50)

    for i, pid in enumerate(p_nos):
        # 파일이 존재할 때만 중복 체크 실행
        if os.path.exists(output_csv):
            try:
                # 에러가 난 줄은 무시하고 p_no 컬럼만 읽어서 중복 확인
                existing = pd.read_csv(output_csv, usecols=['p_no'], encoding='utf-8-sig', on_bad_lines='skip')
                if int(pid) in existing['p_no'].values:
                    print(f"[{i+1}/{len(p_nos)}] p_no {pid}: Skip")
                    continue
            except Exception:
                pass # 파일 읽기 실패 시 중복 체크 건너뛰고 진행

        print(f"[{i+1}/{len(p_nos)}] p_no {pid} 수집 중...", end=" ", flush=True)
        data = fetch_player_season(pid)
        df_p = dataframe_from_playerSeason_json(data)

        if not df_p.empty:
            df_p["p_no"] = pid
            header_opt = not os.path.exists(output_csv)
            # 데이터를 파일에 추가
            df_p.to_csv(output_csv, mode='a', index=False, header=header_opt, encoding='utf-8-sig')
            print("완료")
            # 5초는 너무 위험할 수 있으니 조금만 더 여유를 주세요 (최소 10초 권장)
            if i < len(p_nos) - 1: time.sleep(CALL_DELAY)
        else:
            print("2025년 데이터 없음")

    # [핵심 수정] 마지막에 파일을 읽을 때 에러 줄을 무시하도록 설정
    if os.path.exists(output_csv):
        print("\n데이터를 통합하여 불러오는 중...")
        return pd.read_csv(output_csv, encoding='utf-8-sig', on_bad_lines='skip')
    else:
        return pd.DataFrame()

# 5. 메인 실행
if __name__ == "__main__":
    roster_data = {}  # 선수 명단은 공개본에서 제외. 예: {"0": {"name": "선수이름", "p_no": 0}}


    final_df = collect_team_data(roster_data)
    print("\n--- 모든 수집 작업 종료 ---")

# %%
final_df
