# %%
import pandas as pd
import time
import hmac, hashlib, urllib.request, json, os
from urllib.parse import quote

API_KEY = os.environ.get("STATIZ_API_KEY", "")
SECRET  = os.environ.get("STATIZ_API_SECRET", "")

SAVE_PATH = r"."
os.makedirs(SAVE_PATH, exist_ok=True)

TEAM_CODES = ["1001","2002","3001","5002","6002","7002","9002","10001","11001","12001"]

DATE_FIXED = "2025-03-22"  # ✅ 날짜

METHOD = "GET"
PATH = "prediction/playerRoster"

def normalize_query(params):
    safe = "-_.!~*'()"
    return "&".join(
        f"{quote(str(k), safe=safe)}={quote(str(v), safe=safe)}"
        for k, v in sorted(params.items())
    )

def make_signature(secret, payload):
    return hmac.new(secret.encode("utf-8"),
                    payload.encode("utf-8"),
                    hashlib.sha256).hexdigest()

players_dict = {}

print("🚀 선수 코드 수집 시작")

for t_code in TEAM_CODES:
    for team_type in ["1", "2"]:

        QUERY = {"date": DATE_FIXED, "code": team_type, "t_code": t_code}
        normalized = normalize_query(QUERY)

        timestamp = str(int(time.time()))  # ✅ 초 단위

        payload = f"{METHOD}|{PATH}|{normalized}|{timestamp}"
        signature = make_signature(SECRET, payload)

        url = f"https://api.statiz.co.kr/baseballApi/{PATH}?{normalized}"
        headers = {
            "X-API-KEY": API_KEY,
            "X-TIMESTAMP": timestamp,
            "X-SIGNATURE": signature
        }

        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="replace"))

                # ✅ 최소 검증만 수행 (문제였던 조건 제거)
                if not isinstance(data, dict):
                    print("❌ API 응답 오류")
                    exit()

                for _, val in data.items():
                    if isinstance(val, dict) and "p_no" in val:
                        pid = val.get("p_no")

                        if pid not in players_dict:
                            players_dict[pid] = {
                                "선수코드": pid,
                                "선수이름": val.get("name"),
                                "구단": t_code
                            }

            print(f"구단 {t_code}-{team_type} 완료 ({len(players_dict)}명)")
            time.sleep(5)  # ✅ 안정용 딜레이

        except Exception as e:
            print(f"❌ 요청 오류: {e}")
            exit()

# ✅ 데이터 확인
if not players_dict:
    print("❌ 수집된 데이터 없음")
    exit()

# ✅ DataFrame 생성
df = pd.DataFrame(players_dict.values())
df = df.sort_values(by=["구단", "선수이름"]).reset_index(drop=True)

# ✅ 저장
file_path = os.path.join(SAVE_PATH, "KBO_2025_All_Player_Code.xlsx")
df.to_excel(file_path, index=False)

print("\n" + "="*50)
print(f"✅ 저장 완료: {file_path}")
print(f"총 선수 수: {len(df)}명")
print("="*50)

# %%
import pandas as pd
import time
import hmac, hashlib, urllib.request, json, os
from urllib.parse import quote

API_KEY = os.environ.get("STATIZ_API_KEY", "")
SECRET  = os.environ.get("STATIZ_API_SECRET", "")

SAVE_PATH = r"."
os.makedirs(SAVE_PATH, exist_ok=True)

TEAM_CODES = ["1001","2002","3001","5002","6002","7002","9002","10001","11001","12001"]

TEAM_MAP = {
    "1001": "삼성", "2002": "기아", "3001": "롯데", "5002": "엘지",
    "6002": "두산", "7002": "한화", "9002": "SSG",
    "10001": "키움", "11001": "NC", "12001": "KT"
}

DATE_LIST = [
    "2025-03-22",
    "2025-05-15",
    "2025-07-01",
    "2025-08-15",
    "2025-10-01"
]

METHOD = "GET"
PATH = "prediction/playerRoster"

def normalize_query(params):
    safe = "-_.!~*'()"
    return "&".join(
        f"{quote(str(k), safe=safe)}={quote(str(v), safe=safe)}"
        for k, v in sorted(params.items())
    )

def make_signature(secret, payload):
    return hmac.new(secret.encode("utf-8"),
                    payload.encode("utf-8"),
                    hashlib.sha256).hexdigest()

players_dict = {}

print("🚀 선수 수집 시작")

# ✅ 데이터 수집
for date in DATE_LIST:
    print(f"\n📅 {date}")

    for t_code in TEAM_CODES:
        for team_type in ["1", "2"]:

            QUERY = {"date": date, "code": team_type, "t_code": t_code}
            normalized = normalize_query(QUERY)

            timestamp = str(int(time.time()))
            payload = f"{METHOD}|{PATH}|{normalized}|{timestamp}"
            signature = make_signature(SECRET, payload)

            url = f"https://api.statiz.co.kr/baseballApi/{PATH}?{normalized}"
            headers = {
                "X-API-KEY": API_KEY,
                "X-TIMESTAMP": timestamp,
                "X-SIGNATURE": signature
            }

            try:
                req = urllib.request.Request(url, headers=headers)
                with urllib.request.urlopen(req, timeout=30) as resp:
                    data = json.loads(resp.read().decode("utf-8", errors="replace"))

                    if isinstance(data, dict):
                        for _, val in data.items():
                            if isinstance(val, dict) and "p_no" in val:
                                pid = val.get("p_no")

                                if pid not in players_dict:
                                    players_dict[pid] = {
                                        "선수코드": pid,
                                        "선수이름": val.get("name"),
                                        "구단": TEAM_MAP.get(t_code, t_code),
                                        "count": 1
                                    }
                                else:
                                    players_dict[pid]["count"] += 1

                print(f"{t_code}-{team_type} 완료 ({len(players_dict)}명)")
                time.sleep(0.5)

            except Exception as e:
                print(f"❌ 오류: {e}")
                time.sleep(1)
                continue

# ✅ 데이터 확인
if not players_dict:
    print("❌ 수집된 데이터 없음")
    exit()

df = pd.DataFrame(players_dict.values())

# ✅ 전체 로스터
roster_df = df.copy()

# ✅ 출전 선수 (2회 이상 등장)
active_df = df[df["count"] >= 2].copy()

# ✅ 미출전 선수 (1회만 등장)
inactive_df = df[df["count"] < 2].copy()

# ✅ count 제거
roster_df = roster_df.drop(columns=["count"])
active_df = active_df.drop(columns=["count"])
inactive_df = inactive_df.drop(columns=["count"])

# ✅ 정렬
roster_df = roster_df.sort_values(by=["구단", "선수이름"]).reset_index(drop=True)
active_df = active_df.sort_values(by=["구단", "선수이름"]).reset_index(drop=True)
inactive_df = inactive_df.sort_values(by=["구단", "선수이름"]).reset_index(drop=True)

# ✅ 엑셀 저장
output_file = os.path.join(SAVE_PATH, "KBO_Player_Compare.xlsx")

with pd.ExcelWriter(output_file, engine='openpyxl') as writer:
    roster_df.to_excel(writer, sheet_name="전체로스터", index=False)
    active_df.to_excel(writer, sheet_name="출전선수", index=False)
    inactive_df.to_excel(writer, sheet_name="미출전선수", index=False)

print("\n" + "="*50)
print(f"✅ 저장 완료: {output_file}")
print(f"전체: {len(roster_df)}명")
print(f"출전: {len(active_df)}명")
print(f"미출전: {len(inactive_df)}명")
print("="*50)
