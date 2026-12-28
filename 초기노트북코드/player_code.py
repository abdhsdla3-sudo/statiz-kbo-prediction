# %%
import pandas as pd
import time
import hmac
import hashlib
import urllib.request
import json
import os
from urllib.parse import quote

# 1. 인증 및 경로 설정
API_KEY = os.environ.get("STATIZ_API_KEY", "")
SECRET  = os.environ.get("STATIZ_API_SECRET", "")

# [수정] 저장 위치 고정 (원하시는 경로로 변경하세요)
SAVE_PATH = r"."
if not os.path.exists(SAVE_PATH):
    os.makedirs(SAVE_PATH)

# [설정] 10개 구단 코드 리스트 (삼성, 기아, 롯데, 엘지, 두산, 한화, SSG, 키움, NC, KT)
TEAM_CODES = ["1001", "2002", "3001", "5002", "6002", "7002", "9002", "10001", "11001", "12001"]
DATE_FIXED = "2025-09-16" # 2025년 날짜 고정
METHOD = "GET"
PATH = "prediction/playerRoster"

# 인증 관련 함수들
def normalize_query(params: dict) -> str:
    safe = "-_.!~*'()"
    return "&".join(f"{quote(str(k), safe=safe)}={quote(str(params[k]), safe=safe)}" for k in sorted(params.keys()))

def make_signature(secret: str, payload: str) -> str:
    return hmac.new(secret.encode("utf-8"), payload.encode("utf-8"), hashlib.sha256).hexdigest()

all_teams_data = []

print("데이터 추출을 시작합니다...")

# 2. 10개 구단 반복문 실행
for t_code in TEAM_CODES:
    QUERY = {"date": DATE_FIXED, "code": "1", "t_code": t_code} # 1군 기준

    normalized = normalize_query(QUERY)
    timestamp = str(int(time.time()))
    payload = f"{METHOD}|{PATH}|{normalized}|{timestamp}"
    signature = make_signature(SECRET, payload)

    url = f"https://api.statiz.co.kr/baseballApi/{PATH}?{normalized}"
    headers = {"X-API-KEY": API_KEY, "X-TIMESTAMP": timestamp, "X-SIGNATURE": signature}

    try:
        req = urllib.request.Request(url, method=METHOD, headers=headers)
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))

            if data and (data.get("result_cd") == 100 or "0" in data):
                for key in data:
                    if isinstance(data[key], dict) and "p_no" in data[key]:
                        all_teams_data.append({
                            "구단코드": t_code,
                            "선수이름": data[key].get("name"),
                            "선수코드": data[key].get("p_no")
                        })
                print(f"구단 {t_code}: 추출 완료")
            else:
                print(f"구단 {t_code}: 데이터 없음")

        # API 과부하 방지를 위한 짧은 휴식
        time.sleep(0.5)

    except Exception as e:
        print(f"구단 {t_code} 오류: {e}")

# 3. 데이터프레임 생성 및 저장
if all_teams_data:
    final_df = pd.DataFrame(all_teams_data)
    # 중복 제거 (선수코드 기준)
    final_df = final_df.drop_duplicates(subset=["선수코드"]).reset_index(drop=True)

    # 엑셀 파일 저장
    excel_file = os.path.join(SAVE_PATH, f"KBO_All_Players_{DATE_FIXED}.xlsx")
    final_df.to_excel(excel_file, index=False)

    print("\n" + "="*50)
    print(f"최종 저장 위치: {excel_file}")
    print(f"총 추출된 선수 수: {len(final_df)}명")
    print("="*50)
else:
    print("추출된 데이터가 없습니다.")

# %%
import pandas as pd
import time
import hmac
import hashlib
import urllib.request
import json
import os
import requests
from urllib.parse import quote

# 1. 설정
API_KEY = os.environ.get("STATIZ_API_KEY", "")
SECRET  = os.environ.get("STATIZ_API_SECRET", "")
SAVE_PATH = r"."
DATE_FIXED = "2025-09-16"
CALL_DELAY = 5

# 팀 코드 리스트 (10개 구단)
TEAM_CODES = ["1001", "2002", "3001", "5002", "6002", "7002", "9002", "10001", "11001", "12001"]

# 파일 경로
input_file = os.path.join(SAVE_PATH, "KBO_All_Players_Code_2025.xlsx")
output_file = os.path.join(SAVE_PATH, "KBO_All_Season_Stats_2025.xlsx")

# 인증 및 유틸리티 함수
def normalize_query(params: dict) -> str:
    safe = "-_.!~*'()"
    return "&".join(f"{quote(str(k), safe=safe)}={quote(str(v), safe=safe)}" for k, v in sorted(params.items()))

def make_signature(secret: str, payload: str) -> str:
    return hmac.new(secret.encode("utf-8"), payload.encode("utf-8"), hashlib.sha256).hexdigest()

# 2. [1단계] 1군/2군 통합 명단 추출 (KBO_All_Players_Code_2025.xlsx 생성)
def collect_all_player_codes():
    all_players = []
    print("📋 10개 구단 1군 및 2군 명단 수집을 시작합니다...")

    for t_code in TEAM_CODES:
        for team_type in ["1", "2"]: # 1: 1군, 2: 2군
            type_name = "1군" if team_type == "1" else "2군"
            QUERY = {"date": DATE_FIXED, "code": team_type, "t_code": t_code}

            normalized = normalize_query(QUERY)
            timestamp = str(int(time.time()))
            payload = f"GET|prediction/playerRoster|{normalized}|{timestamp}"
            signature = make_signature(SECRET, payload)

            url = f"https://api.statiz.co.kr/baseballApi/prediction/playerRoster?{normalized}"
            headers = {"X-API-KEY": API_KEY, "X-TIMESTAMP": timestamp, "X-SIGNATURE": signature}

            try:
                req = urllib.request.Request(url, headers=headers)
                with urllib.request.urlopen(req, timeout=30) as resp:
                    data = json.loads(resp.read().decode("utf-8", errors="replace"))
                    if data and (data.get("result_cd") == 100 or "0" in data):
                        for key in data:
                            if isinstance(data[key], dict) and "p_no" in data[key]:
                                all_players.append({
                                    "구단코드": t_code,
                                    "소속": type_name,
                                    "선수이름": data[key].get("name"),
                                    "선수코드": data[key].get("p_no")
                                })
                        print(f"구단 {t_code} {type_name}: 완료")
                    time.sleep(0.5)
            except Exception as e:
                print(f"구단 {t_code} {type_name} 오류: {e}")

    df = pd.DataFrame(all_players)
    # 선수코드 기준으로 중복 제거 (1/2군 중복 등록 방지)
    df = df.drop_duplicates(subset=["선수코드"]).sort_values(by=["구단코드", "선수이름"]).reset_index(drop=True)
    df.to_excel(input_file, index=False)
    print(f"✅ 통합 명단 저장 완료: {input_file} (총 {len(df)}명)")
    return df

# 3. [2단계] 성적 수집 (Statiz_V2.1 로직 기반)
# (이전에 드린 성적 수집 로직과 동일하되, 위에서 만든 명단을 사용함)

if __name__ == "__main__":
    # 1. 명단 먼저 뽑기
    player_df = collect_all_player_codes()

    # 2. 성적 수집 시작 (이전 코드의 수집 루프 실행)
    # ... (생략된 성적 수집 루프가 player_df를 사용하여 실행됨)

# %%
import pandas as pd
import time
import hmac
import hashlib
import urllib.request
import json
import os
from urllib.parse import quote

# 1. 인증 및 경로 설정
API_KEY = os.environ.get("STATIZ_API_KEY", "")
SECRET  = os.environ.get("STATIZ_API_SECRET", "")

# 저장 위치 고정
SAVE_PATH = r"."
if not os.path.exists(SAVE_PATH):
    os.makedirs(SAVE_PATH)

# 구단 정보 (파일명에 사용하기 위해 이름도 추가)
TEAMS = {
    "1001": "삼성", "2002": "기아", "3001": "롯데", "5002": "엘지", "6002": "두산",
    "7002": "한화", "9002": "SSG", "10001": "키움", "11001": "NC", "12001": "KT"
}
DATE_FIXED = "2025-09-16"

def normalize_query(params: dict) -> str:
    safe = "-_.!~*'()"
    return "&".join(f"{quote(str(k), safe=safe)}={quote(str(v), safe=safe)}" for k, v in sorted(params.items()))

def make_signature(secret: str, payload: str) -> str:
    return hmac.new(secret.encode("utf-8"), payload.encode("utf-8"), hashlib.sha256).hexdigest()

print("🚀 구단별 1·2군 통합 명단 수집을 시작합니다.")

# 2. 구단별 반복 실행
for t_code, t_name in TEAMS.items():
    team_players = []

    # 각 구단에 대해 1군(1)과 2군(2) 데이터를 모두 가져옴
    for team_type in ["1", "2"]:
        QUERY = {"date": DATE_FIXED, "code": team_type, "t_code": t_code}

        normalized = normalize_query(QUERY)
        timestamp = str(int(time.time()))
        payload = f"GET|prediction/playerRoster|{normalized}|{timestamp}"
        signature = make_signature(SECRET, payload)

        url = f"https://api.statiz.co.kr/baseballApi/prediction/playerRoster?{normalized}"
        headers = {"X-API-KEY": API_KEY, "X-TIMESTAMP": timestamp, "X-SIGNATURE": signature}

        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="replace"))

                if data and (data.get("result_cd") == 100 or "0" in data):
                    for key in data:
                        if isinstance(data[key], dict) and "p_no" in data[key]:
                            team_players.append({
                                "구단명": t_name,
                                "구단코드": t_code,
                                "선수이름": data[key].get("name"),
                                "선수코드": data[key].get("p_no")
                            })
            time.sleep(0.3) # API 간격 조절
        except Exception as e:
            print(f"[{t_name}] 수집 중 오류: {e}")

    # 3. 구단별 데이터프레임 생성 및 중복 제거
    if team_players:
        df = pd.DataFrame(team_players)
        # 1군/2군 중복 선수 제거 (선수코드 기준)
        df = df.drop_duplicates(subset=["선수코드"]).sort_values(by="선수이름").reset_index(drop=True)

        # 파일 저장 (예: 삼성_Players_2025.xlsx)
        file_name = f"{t_name}_Players_2025.xlsx"
        full_path = os.path.join(SAVE_PATH, file_name)
        df.to_excel(full_path, index=False)

        print(f"✅ {t_name} 완료: {len(df)}명 저장됨")
    else:
        print(f"❌ {t_name} 데이터 없음")

print("\n" + "="*50)
print(f"모든 구단 파일이 '{SAVE_PATH}'에 저장되었습니다.")
print("="*50)

# %%
import pandas as pd
import time
import hmac
import hashlib
import urllib.request
import json
import os
from urllib.parse import quote

# 1. 인증 및 경로 설정
API_KEY = os.environ.get("STATIZ_API_KEY", "")
SECRET  = os.environ.get("STATIZ_API_SECRET", "")

SAVE_PATH = r"."
if not os.path.exists(SAVE_PATH):
    os.makedirs(SAVE_PATH)

TEAMS = {
    "1001": "삼성", "2002": "기아", "3001": "롯데", "5002": "엘지", "6002": "두산",
    "7002": "한화", "9002": "SSG", "10001": "키움", "11001": "NC", "12001": "KT"
}
DATE_FIXED = "2025-09-16"

def normalize_query(params: dict) -> str:
    safe = "-_.!~*'()"
    return "&".join(f"{quote(str(k), safe=safe)}={quote(str(v), safe=safe)}" for k, v in sorted(params.items()))

def make_signature(secret: str, payload: str) -> str:
    return hmac.new(secret.encode("utf-8"), payload.encode("utf-8"), hashlib.sha256).hexdigest()

output_file = os.path.join(SAVE_PATH, f"KBO_All_Teams_Sheets_{DATE_FIXED}.xlsx")

print("🚀 구단별 시트 통합 작업을 시작합니다. 엑셀 파일이 열려있다면 닫아주세요.")

try:
    # 엑셀 쓰기 엔진 설정
    with pd.ExcelWriter(output_file, engine='openpyxl') as writer:
        for t_code, t_name in TEAMS.items():
            team_players = []
            print(f"[{t_name}] 수집 중...", end=" ", flush=True)

            for team_type in ["1", "2"]:
                QUERY = {"date": DATE_FIXED, "code": team_type, "t_code": t_code}
                normalized = normalize_query(QUERY)
                timestamp = str(int(time.time()))
                payload = f"GET|prediction/playerRoster|{normalized}|{timestamp}"
                signature = make_signature(SECRET, payload)

                url = f"https://api.statiz.co.kr/baseballApi/prediction/playerRoster?{normalized}"
                headers = {"X-API-KEY": API_KEY, "X-TIMESTAMP": timestamp, "X-SIGNATURE": signature}

                try:
                    req = urllib.request.Request(url, headers=headers)
                    with urllib.request.urlopen(req, timeout=30) as resp:
                        data = json.loads(resp.read().decode("utf-8", errors="replace"))
                        if data and (isinstance(data, dict)):
                            for key, val in data.items():
                                if isinstance(val, dict) and "p_no" in val:
                                    team_players.append({
                                        "구단명": t_name,
                                        "선수이름": val.get("name"),
                                        "선수코드": val.get("p_no")
                                    })
                    time.sleep(0.3)
                except Exception as e:
                    print(f"\n[!] {t_name} API 호출 오류: {e}")

            # 데이터가 있을 때만 시트 생성
            if team_players:
                df = pd.DataFrame(team_players)
                df = df.drop_duplicates(subset=["선수코드"]).sort_values(by="선수이름").reset_index(drop=True)
                df.to_excel(writer, sheet_name=t_name, index=False)
                print(f"완료 ({len(df)}명)")
            else:
                print("데이터 없음")

    print("\n" + "="*50)
    print(f"✅ 파일 저장 성공: {output_file}")
    print("="*50)

except PermissionError:
    print("\n[❌ 오류] 엑셀 파일이 다른 프로그램에서 열려 있습니다. 파일을 닫고 다시 실행하세요.")
except Exception as e:
    print(f"\n[❌ 기타 오류] {e}")
