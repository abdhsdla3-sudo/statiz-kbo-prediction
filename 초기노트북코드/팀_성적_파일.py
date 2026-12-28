# %%
import pandas as pd
import time
import hmac, hashlib, urllib.request, json, os
from urllib.parse import quote

API_KEY = os.environ.get("STATIZ_API_KEY", "")
SECRET  = os.environ.get("STATIZ_API_SECRET", "")

SAVE_PATH = r"."
os.makedirs(SAVE_PATH, exist_ok=True)

# ✅ LG 팀 코드
TEAM_CODE = "12001"
TEAM_NAME = "KT"

DATE = "2025-07-01"  # ✅ 시즌 중 날짜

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

print("🚀 선수코드 수집 시작")

# ✅ 1군 + 2군
for team_type in ["1", "2"]:

    QUERY = {
        "date": DATE,
        "code": team_type,
        "t_code": TEAM_CODE
    }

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
                                "구단": TEAM_NAME
                            }

        print(f"{TEAM_NAME} {team_type}군 완료 ({len(players_dict)}명)")
        time.sleep(0.5)

    except Exception as e:
        print(f"❌ 오류: {e}")
        continue

# ✅ 데이터 없으면 종료
if not players_dict:
    print("❌ 선수 수집 실패")
    exit()

df = pd.DataFrame(players_dict.values())
df = df.sort_values(by="선수이름").reset_index(drop=True)

# ✅ 저장
output_file = os.path.join(SAVE_PATH, "KT_players.xlsx")
df.to_excel(output_file, index=False)

print("\n✅  선수코드 생성 완료")
print(f"총 선수 수: {len(df)}명")

# %%
import pandas as pd
import time
import hmac, hashlib, urllib.request, urllib.error, json, os
from urllib.parse import quote

API_KEY = os.environ.get("STATIZ_API_KEY", "")
SECRET  = os.environ.get("STATIZ_API_SECRET", "")
SAVE_PATH = r"."

input_file = os.path.join(SAVE_PATH, "키움_players.xlsx")
output_file = os.path.join(SAVE_PATH, "키움_2025_stats.xlsx")

df = pd.read_excel(input_file)

METHOD = "GET"
PATH = "prediction/playerSeason"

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

all_players = []

print("🚀 LG 성적 수집 시작")

for i, row in df.iterrows():
    pcode = row["선수코드"]

    QUERY = {
        "p_no": pcode,
        "year": "2025"
    }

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

            frames = []

            # ✅ 핵심: basic + deepen 파싱
            for key in ["basic", "deepen"]:
                lst = data.get(key, {}).get("list", [])
                if lst:
                    temp_df = pd.DataFrame(lst)

                    year_col = "year" if "year" in temp_df.columns else "gyear"
                    if year_col in temp_df.columns:
                        temp_df = temp_df[temp_df[year_col].astype(str) == "2025"]

                    if not temp_df.empty:
                        frames.append(temp_df)

            if not frames:
                continue

            df_p = pd.concat(frames, axis=1)
            df_p = df_p.loc[:, ~df_p.columns.duplicated()]

            df_p["선수코드"] = pcode
            df_p["선수이름"] = row["선수이름"]

            all_players.append(df_p)

        if i % 10 == 0:
            print(f"{i}/{len(df)} 진행중...")

        # ✅ 속도 조절 (429 방지)
        time.sleep(1)

    except urllib.error.HTTPError as e:
        if e.code == 429:
            print("⏳ 429 발생 → 60초 대기")
            time.sleep(60)
            continue
        else:
            print(f"❌ HTTP 오류: {e}")
            continue

    except Exception as e:
        print(f"❌ 오류: {e}")
        continue

# ✅ 데이터 없으면 종료
if not all_players:
    print("❌ 데이터 없음 (year 확인 필요)")
    exit()

# ✅ 통합
result_df = pd.concat(all_players, ignore_index=True)

# ✅ 숫자 변환 (핵심)
if "PA" in result_df.columns:
    result_df["PA"] = pd.to_numeric(result_df["PA"], errors="coerce")

if "IP" in result_df.columns:
    result_df["IP"] = pd.to_numeric(result_df["IP"], errors="coerce")

# ✅ 타자 / 투수 분리
batters = result_df[result_df["PA"] > 0] if "PA" in result_df.columns else pd.DataFrame()
pitchers = result_df[result_df["IP"] > 0] if "IP" in result_df.columns else pd.DataFrame()

# ✅ 저장
with pd.ExcelWriter(output_file, engine='openpyxl') as writer:
    result_df.to_excel(writer, sheet_name="전체", index=False)

    if not batters.empty:
        batters.to_excel(writer, sheet_name="타자", index=False)

    if not pitchers.empty:
        pitchers.to_excel(writer, sheet_name="투수", index=False)

print("\n✅ LG 완료")
print(f"전체: {len(result_df)} / 타자: {len(batters)} / 투수: {len(pitchers)}")

# %% [markdown]
# # LG

# %%
import pandas as pd
import time
import hmac, hashlib, urllib.request, urllib.error, json, os
from urllib.parse import quote

API_KEY = os.environ.get("STATIZ_API_KEY", "")
SECRET  = os.environ.get("STATIZ_API_SECRET", "")

SAVE_PATH = r"."

input_file = os.path.join(SAVE_PATH, "키움_players.xlsx")

# ✅ 저장 파일명
excel_file = os.path.join(SAVE_PATH, "LG_2025_stats.xlsx")
csv_file = os.path.join(SAVE_PATH, "LG_2025_stats.csv")

df = pd.read_excel(input_file)

METHOD = "GET"
PATH = "prediction/playerSeason"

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

all_players = []

print("🚀 LG 성적 수집 시작")

for i, row in df.iterrows():
    pcode = row["선수코드"]

    QUERY = {
        "p_no": pcode,
        "year": "2025"
    }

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

            frames = []

            for key in ["basic", "deepen"]:
                lst = data.get(key, {}).get("list", [])
                if lst:
                    temp_df = pd.DataFrame(lst)

                    year_col = "year" if "year" in temp_df.columns else "gyear"
                    if year_col in temp_df.columns:
                        temp_df = temp_df[temp_df[year_col].astype(str) == "2025"]

                    if not temp_df.empty:
                        frames.append(temp_df)

            if not frames:
                continue

            df_p = pd.concat(frames, axis=1)
            df_p = df_p.loc[:, ~df_p.columns.duplicated()]

            df_p["선수코드"] = pcode
            df_p["선수이름"] = row["선수이름"]

            all_players.append(df_p)

        if i % 10 == 0:
            print(f"{i}/{len(df)} 진행중...")

        time.sleep(1)

    except urllib.error.HTTPError as e:
        if e.code == 429:
            print("⏳ 429 발생 → 60초 대기")
            time.sleep(60)
            continue
        else:
            print(f"❌ HTTP 오류: {e}")
            continue

    except Exception as e:
        print(f"❌ 오류: {e}")
        continue

# ✅ 데이터 확인
if not all_players:
    print("❌ 데이터 없음")
    exit()

# ✅ 통합
result_df = pd.concat(all_players, ignore_index=True)

# ✅ 숫자 변환
if "PA" in result_df.columns:
    result_df["PA"] = pd.to_numeric(result_df["PA"], errors="coerce")

if "IP" in result_df.columns:
    result_df["IP"] = pd.to_numeric(result_df["IP"], errors="coerce")

# ✅ 분리
batters = result_df[result_df["PA"] > 0] if "PA" in result_df.columns else pd.DataFrame()
pitchers = result_df[result_df["IP"] > 0] if "IP" in result_df.columns else pd.DataFrame()

# ✅ ✅ 엑셀 저장
with pd.ExcelWriter(excel_file, engine='openpyxl') as writer:
    result_df.to_excel(writer, sheet_name="전체", index=False)

    if not batters.empty:
        batters.to_excel(writer, sheet_name="타자", index=False)

    if not pitchers.empty:
        pitchers.to_excel(writer, sheet_name="투수", index=False)

# ✅ ✅ CSV 저장
result_df.to_csv(csv_file, index=False, encoding="utf-8-sig")

# (옵션) 타자/투수 따로 CSV
if not batters.empty:
    batters.to_csv(os.path.join(SAVE_PATH, "LG_batters_2025.csv"), index=False, encoding="utf-8-sig")

if not pitchers.empty:
    pitchers.to_csv(os.path.join(SAVE_PATH, "LG_pitchers_2025.csv"), index=False, encoding="utf-8-sig")

print("\n" + "="*50)
print("✅ 저장 완료")
print(f"엑셀: {excel_file}")
print(f"CSV: {csv_file}")
print(f"전체: {len(result_df)} / 타자: {len(batters)} / 투수: {len(pitchers)}")
print("="*50)

# %% [markdown]
# # 롯데

# %%
import pandas as pd
import time
import hmac, hashlib, urllib.request, urllib.error, json, os
from urllib.parse import quote

API_KEY = os.environ.get("STATIZ_API_KEY", "")
SECRET  = os.environ.get("STATIZ_API_SECRET", "")

SAVE_PATH = r"."

input_file = os.path.join(SAVE_PATH, "롯데_players.xlsx")

# ✅ 저장 파일명
excel_file = os.path.join(SAVE_PATH, "롯데_2025_stats.xlsx")
csv_file = os.path.join(SAVE_PATH, "롯데_2025_stats.csv")

df = pd.read_excel(input_file)

METHOD = "GET"
PATH = "prediction/playerSeason"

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

all_players = []

print("🚀 성적 수집 시작")

for i, row in df.iterrows():
    pcode = row["선수코드"]

    QUERY = {
        "p_no": pcode,
        "year": "2025"
    }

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

            frames = []

            for key in ["basic", "deepen"]:
                lst = data.get(key, {}).get("list", [])
                if lst:
                    temp_df = pd.DataFrame(lst)

                    year_col = "year" if "year" in temp_df.columns else "gyear"
                    if year_col in temp_df.columns:
                        temp_df = temp_df[temp_df[year_col].astype(str) == "2025"]

                    if not temp_df.empty:
                        frames.append(temp_df)

            if not frames:
                continue

            df_p = pd.concat(frames, axis=1)
            df_p = df_p.loc[:, ~df_p.columns.duplicated()]

            df_p["선수코드"] = pcode
            df_p["선수이름"] = row["선수이름"]

            all_players.append(df_p)

        if i % 10 == 0:
            print(f"{i}/{len(df)} 진행중...")

        time.sleep(1)

    except urllib.error.HTTPError as e:
        if e.code == 429:
            print("⏳ 429 발생 → 60초 대기")
            time.sleep(60)
            continue
        else:
            print(f"❌ HTTP 오류: {e}")
            continue

    except Exception as e:
        print(f"❌ 오류: {e}")
        continue

# ✅ 데이터 확인
if not all_players:
    print("❌ 데이터 없음")
    exit()

# ✅ 통합
result_df = pd.concat(all_players, ignore_index=True)

# ✅ 숫자 변환
if "PA" in result_df.columns:
    result_df["PA"] = pd.to_numeric(result_df["PA"], errors="coerce")

if "IP" in result_df.columns:
    result_df["IP"] = pd.to_numeric(result_df["IP"], errors="coerce")

# ✅ 분리
batters = result_df[result_df["PA"] > 0] if "PA" in result_df.columns else pd.DataFrame()
pitchers = result_df[result_df["IP"] > 0] if "IP" in result_df.columns else pd.DataFrame()

# ✅ ✅ 엑셀 저장
with pd.ExcelWriter(excel_file, engine='openpyxl') as writer:
    result_df.to_excel(writer, sheet_name="전체", index=False)

    if not batters.empty:
        batters.to_excel(writer, sheet_name="타자", index=False)

    if not pitchers.empty:
        pitchers.to_excel(writer, sheet_name="투수", index=False)

# ✅ ✅ CSV 저장
result_df.to_csv(csv_file, index=False, encoding="utf-8-sig")

# (옵션) 타자/투수 따로 CSV
if not batters.empty:
    batters.to_csv(os.path.join(SAVE_PATH, "롯데_batters_2025.csv"), index=False, encoding="utf-8-sig")

if not pitchers.empty:
    pitchers.to_csv(os.path.join(SAVE_PATH, "롯데_pitchers_2025.csv"), index=False, encoding="utf-8-sig")

print("\n" + "="*50)
print("✅ 저장 완료")
print(f"엑셀: {excel_file}")
print(f"CSV: {csv_file}")
print(f"전체: {len(result_df)} / 타자: {len(batters)} / 투수: {len(pitchers)}")
print("="*50)

# %%
import pandas as pd
import time
import hmac, hashlib, urllib.request, urllib.error, json, os
from urllib.parse import quote

API_KEY = os.environ.get("STATIZ_API_KEY", "")
SECRET  = os.environ.get("STATIZ_API_SECRET", "")

SAVE_PATH = r"."

input_file = os.path.join(SAVE_PATH, "KT_players.xlsx")

# ✅ 저장 파일명
excel_file = os.path.join(SAVE_PATH, "KT_2025_stats.xlsx")
csv_file = os.path.join(SAVE_PATH, "KT_2025_stats.csv")

df = pd.read_excel(input_file)

METHOD = "GET"
PATH = "prediction/playerSeason"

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

all_players = []

print("🚀 성적 수집 시작")

for i, row in df.iterrows():
    pcode = row["선수코드"]

    QUERY = {
        "p_no": pcode,
        "year": "2025"
    }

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

            frames = []

            for key in ["basic", "deepen"]:
                lst = data.get(key, {}).get("list", [])
                if lst:
                    temp_df = pd.DataFrame(lst)

                    year_col = "year" if "year" in temp_df.columns else "gyear"
                    if year_col in temp_df.columns:
                        temp_df = temp_df[temp_df[year_col].astype(str) == "2025"]

                    if not temp_df.empty:
                        frames.append(temp_df)

            if not frames:
                continue

            df_p = pd.concat(frames, axis=1)
            df_p = df_p.loc[:, ~df_p.columns.duplicated()]

            df_p["선수코드"] = pcode
            df_p["선수이름"] = row["선수이름"]

            all_players.append(df_p)

        if i % 10 == 0:
            print(f"{i}/{len(df)} 진행중...")

        time.sleep(1)

    except urllib.error.HTTPError as e:
        if e.code == 429:
            print("⏳ 429 발생 → 60초 대기")
            time.sleep(60)
            continue
        else:
            print(f"❌ HTTP 오류: {e}")
            continue

    except Exception as e:
        print(f"❌ 오류: {e}")
        continue

# ✅ 데이터 확인
if not all_players:
    print("❌ 데이터 없음")
    exit()

# ✅ 통합
result_df = pd.concat(all_players, ignore_index=True)

# ✅ 숫자 변환
if "PA" in result_df.columns:
    result_df["PA"] = pd.to_numeric(result_df["PA"], errors="coerce")

if "IP" in result_df.columns:
    result_df["IP"] = pd.to_numeric(result_df["IP"], errors="coerce")

# ✅ 분리
batters = result_df[result_df["PA"] > 0] if "PA" in result_df.columns else pd.DataFrame()
pitchers = result_df[result_df["IP"] > 0] if "IP" in result_df.columns else pd.DataFrame()

# ✅ ✅ 엑셀 저장
with pd.ExcelWriter(excel_file, engine='openpyxl') as writer:
    result_df.to_excel(writer, sheet_name="전체", index=False)

    if not batters.empty:
        batters.to_excel(writer, sheet_name="타자", index=False)

    if not pitchers.empty:
        pitchers.to_excel(writer, sheet_name="투수", index=False)

# ✅ ✅ CSV 저장
result_df.to_csv(csv_file, index=False, encoding="utf-8-sig")

# (옵션) 타자/투수 따로 CSV
if not batters.empty:
    batters.to_csv(os.path.join(SAVE_PATH, "KT_batters_2025.csv"), index=False, encoding="utf-8-sig")

if not pitchers.empty:
    pitchers.to_csv(os.path.join(SAVE_PATH, "KT_pitchers_2025.csv"), index=False, encoding="utf-8-sig")

print("\n" + "="*50)
print("✅ 저장 완료")
print(f"엑셀: {excel_file}")
print(f"CSV: {csv_file}")
print(f"전체: {len(result_df)} / 타자: {len(batters)} / 투수: {len(pitchers)}")
print("="*50)
