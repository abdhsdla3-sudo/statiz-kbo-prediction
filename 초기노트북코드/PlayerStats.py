# %%
import pandas as pd
import time
import hmac
import hashlib
import os
import requests
from urllib.parse import quote

API_KEY = os.environ.get("STATIZ_API_KEY", "")
SECRET  = os.environ.get("STATIZ_API_SECRET", "")
METHOD = "GET"
PATH_SEASON = "prediction/playerSeason"
BASE_URL = "https://api.statiz.co.kr/baseballApi"
CALL_DELAY = 5

def dataframe_from_playerSeason_json(data: dict) -> pd.DataFrame:
    frames = []

    for key in ["basic", "deepen"]:
        lst = data.get(key, {}).get("list", [])
        if lst:
            temp_df = pd.DataFrame(lst)
            year_col = "year" if "year" in temp_df.columns else "gyear"
            if year_col in temp_df.columns:
                temp_df = temp_df[temp_df[year_col].astype(str) == "2025"].copy()
                if not temp_df.empty:
                    frames.append(temp_df)

    if not frames:
        return pd.DataFrame()

    df = pd.concat(frames, axis=1)
    df = df.loc[:, ~df.columns.duplicated()]

    final_y = "year" if "year" in df.columns else "gyear"
    if final_y in df.columns:
        df = df[df[final_y].astype(str) == "2025"]

    return df

def fetch_player_season(p_no: str) -> dict:
    query = {"p_no": p_no}
    safe = "-_.!~*'()"
    normalized = "&".join(
        f"{quote(str(k), safe=safe)}={quote(str(v), safe=safe)}"
        for k, v in sorted(query.items())
    )

    timestamp = str(int(time.time()))
    payload = f"{METHOD}|{PATH_SEASON}|{normalized}|{timestamp}"
    signature = hmac.new(
        SECRET.encode("utf-8"),
        payload.encode("utf-8"),
        hashlib.sha256
    ).hexdigest()

    url = f"{BASE_URL}/{PATH_SEASON}?{normalized}"
    headers = {
        "X-API-KEY": API_KEY,
        "X-TIMESTAMP": timestamp,
        "X-SIGNATURE": signature,
        "User-Agent": "Mozilla/5.0"
    }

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

def collect_team_data(roster_dict, output_csv="롯데_Batting_Roster.csv"):
    p_nos = [str(v["p_no"]) for v in roster_dict.values()]
    total_players = len(p_nos)
    estimated_minutes = (total_players * (CALL_DELAY + 2)) / 60

    print(f"🚀 데이터 수집을 시작합니다. (대상: {total_players}명)")
    print(f"⏱️ 예상 소요 시간: 약 {estimated_minutes:.1f}분 (설정된 간격: {CALL_DELAY}초)")
    print("=" * 50)

    for i, pid in enumerate(p_nos):
        if os.path.exists(output_csv):
            try:
                existing = pd.read_csv(
                    output_csv,
                    usecols=["p_no"],
                    encoding="utf-8-sig",
                    on_bad_lines="skip"
                )
                existing_pnos = existing["p_no"].astype(str).values
                if str(pid) in existing_pnos:
                    print(f"[{i+1}/{len(p_nos)}] p_no {pid}: Skip")
                    continue
            except Exception:
                pass

        print(f"[{i+1}/{len(p_nos)}] p_no {pid} 수집 중...", end=" ", flush=True)
        data = fetch_player_season(pid)
        df_p = dataframe_from_playerSeason_json(data)

        if not df_p.empty:
            df_p["p_no"] = pid
            header_opt = not os.path.exists(output_csv)
            df_p.to_csv(
                output_csv,
                mode="a",
                index=False,
                header=header_opt,
                encoding="utf-8-sig"
            )
            print("완료")

            if i < len(p_nos) - 1:
                time.sleep(CALL_DELAY)
        else:
            print("2025년 데이터 없음")

    if os.path.exists(output_csv):
        print("\n데이터를 통합하여 불러오는 중...")
        return pd.read_csv(output_csv, encoding="utf-8-sig", on_bad_lines="skip")
    else:
        return pd.DataFrame()

if __name__ == "__main__":
    base_path = r"Player_data"
    csv_path = os.path.join(base_path, "롯데_batters_2025.csv")
    output_csv = os.path.join(base_path, "롯데_Batting_Roster.csv")

    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"CSV 파일을 찾을 수 없습니다: {csv_path}")

    lg_df = pd.read_csv(csv_path, encoding="utf-8-sig")

    lg_df = (
        lg_df[["p_name", "p_no"]]
        .dropna(subset=["p_name", "p_no"])
        .drop_duplicates(subset=["p_no"])
        .reset_index(drop=True)
    )

    roster_data = {
        str(i): {
            "name": row["p_name"],
            "p_no": int(float(row["p_no"]))
        }
        for i, row in lg_df.iterrows()
    }

    print("불러온 선수 수:", len(roster_data))
    print(roster_data)

    final_df = collect_team_data(roster_data, output_csv=output_csv)
    print("\n--- 모든 수집 작업 종료 ---")
    print(final_df.head())

# %%
import pandas as pd
import time
import hmac
import hashlib
import os
import requests
from urllib.parse import quote

API_KEY = os.environ.get("STATIZ_API_KEY", "")
SECRET  = os.environ.get("STATIZ_API_SECRET", "")
METHOD = "GET"
PATH_SEASON = "prediction/playerSeason"
BASE_URL = "https://api.statiz.co.kr/baseballApi"
CALL_DELAY = 5

def dataframe_from_playerSeason_json(data: dict) -> pd.DataFrame:
    frames = []

    for key in ["basic", "deepen"]:
        lst = data.get(key, {}).get("list", [])
        if lst:
            temp_df = pd.DataFrame(lst)
            year_col = "year" if "year" in temp_df.columns else "gyear"
            if year_col in temp_df.columns:
                temp_df = temp_df[temp_df[year_col].astype(str) == "2025"].copy()
                if not temp_df.empty:
                    frames.append(temp_df)

    if not frames:
        return pd.DataFrame()

    df = pd.concat(frames, axis=1)
    df = df.loc[:, ~df.columns.duplicated()]

    final_y = "year" if "year" in df.columns else "gyear"
    if final_y in df.columns:
        df = df[df[final_y].astype(str) == "2025"]

    return df

def fetch_player_season(p_no: str) -> dict:
    query = {"p_no": p_no}
    safe = "-_.!~*'()"
    normalized = "&".join(
        f"{quote(str(k), safe=safe)}={quote(str(v), safe=safe)}"
        for k, v in sorted(query.items())
    )

    timestamp = str(int(time.time()))
    payload = f"{METHOD}|{PATH_SEASON}|{normalized}|{timestamp}"
    signature = hmac.new(
        SECRET.encode("utf-8"),
        payload.encode("utf-8"),
        hashlib.sha256
    ).hexdigest()

    url = f"{BASE_URL}/{PATH_SEASON}?{normalized}"
    headers = {
        "X-API-KEY": API_KEY,
        "X-TIMESTAMP": timestamp,
        "X-SIGNATURE": signature,
        "User-Agent": "Mozilla/5.0"
    }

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

def collect_team_data(roster_dict, output_csv):
    p_nos = [str(v["p_no"]) for v in roster_dict.values()]
    total_players = len(p_nos)
    estimated_minutes = (total_players * (CALL_DELAY + 2)) / 60

    print(f"🚀 데이터 수집을 시작합니다. (대상: {total_players}명)")
    print(f"⏱️ 예상 소요 시간: 약 {estimated_minutes:.1f}분 (설정된 간격: {CALL_DELAY}초)")
    print("=" * 50)

    for i, pid in enumerate(p_nos):
        if os.path.exists(output_csv):
            try:
                existing = pd.read_csv(
                    output_csv,
                    usecols=["p_no"],
                    encoding="utf-8-sig",
                    on_bad_lines="skip"
                )
                existing_pnos = existing["p_no"].astype(str).values
                if str(pid) in existing_pnos:
                    print(f"[{i+1}/{len(p_nos)}] p_no {pid}: Skip")
                    continue
            except Exception:
                pass

        print(f"[{i+1}/{len(p_nos)}] p_no {pid} 수집 중...", end=" ", flush=True)
        data = fetch_player_season(pid)
        df_p = dataframe_from_playerSeason_json(data)

        if not df_p.empty:
            df_p["p_no"] = pid
            header_opt = not os.path.exists(output_csv)
            df_p.to_csv(
                output_csv,
                mode="a",
                index=False,
                header=header_opt,
                encoding="utf-8-sig"
            )
            print("완료")

            if i < len(p_nos) - 1:
                time.sleep(CALL_DELAY)
        else:
            print("2025년 데이터 없음")

    if os.path.exists(output_csv):
        print("\n데이터를 통합하여 불러오는 중...")
        return pd.read_csv(output_csv, encoding="utf-8-sig", on_bad_lines="skip")
    else:
        return pd.DataFrame()

if __name__ == "__main__":
    base_path = r"Player_data"
    csv_path = os.path.join(base_path, "KT_batters_2025.csv")
    output_csv = os.path.join(base_path, "KT_Batting_Roster.csv")
    final_save_csv = os.path.join(base_path, "KT_Batting_Roster_final.csv")

    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"CSV 파일을 찾을 수 없습니다: {csv_path}")

    lg_df = pd.read_csv(csv_path, encoding="utf-8-sig")

    lg_df = (
        lg_df[["p_name", "p_no"]]
        .dropna(subset=["p_name", "p_no"])
        .drop_duplicates(subset=["p_no"])
        .reset_index(drop=True)
    )

    roster_data = {
        str(i): {
            "name": row["p_name"],
            "p_no": int(float(row["p_no"]))
        }
        for i, row in lg_df.iterrows()
    }

    print("불러온 선수 수:", len(roster_data))
    print(roster_data)

    final_df = collect_team_data(roster_data, output_csv=output_csv)

    if not final_df.empty:
        final_df.to_csv(final_save_csv, index=False, encoding="utf-8-sig")
        print(f"\n최종 CSV 저장 완료: {final_save_csv}")
    else:
        print("\n저장할 데이터가 없습니다.")

    print("\n--- 모든 수집 작업 종료 ---")
    print(final_df.head())

# %%
import pandas as pd
import time
import hmac
import hashlib
import os
import requests
from urllib.parse import quote

API_KEY = os.environ.get("STATIZ_API_KEY", "")
SECRET  = os.environ.get("STATIZ_API_SECRET", "")
METHOD = "GET"
PATH_SEASON = "prediction/playerSeason"
BASE_URL = "https://api.statiz.co.kr/baseballApi"
CALL_DELAY = 5

def dataframe_from_playerSeason_json(data: dict) -> pd.DataFrame:
    frames = []

    for key in ["basic", "deepen"]:
        lst = data.get(key, {}).get("list", [])
        if lst:
            temp_df = pd.DataFrame(lst)
            year_col = "year" if "year" in temp_df.columns else "gyear"
            if year_col in temp_df.columns:
                temp_df = temp_df[temp_df[year_col].astype(str) == "2025"].copy()
                if not temp_df.empty:
                    frames.append(temp_df)

    if not frames:
        return pd.DataFrame()

    df = pd.concat(frames, axis=1)
    df = df.loc[:, ~df.columns.duplicated()]

    final_y = "year" if "year" in df.columns else "gyear"
    if final_y in df.columns:
        df = df[df[final_y].astype(str) == "2025"]

    return df

def fetch_player_season(p_no: str) -> dict:
    query = {"p_no": p_no}
    safe = "-_.!~*'()"
    normalized = "&".join(
        f"{quote(str(k), safe=safe)}={quote(str(v), safe=safe)}"
        for k, v in sorted(query.items())
    )

    timestamp = str(int(time.time()))
    payload = f"{METHOD}|{PATH_SEASON}|{normalized}|{timestamp}"
    signature = hmac.new(
        SECRET.encode("utf-8"),
        payload.encode("utf-8"),
        hashlib.sha256
    ).hexdigest()

    url = f"{BASE_URL}/{PATH_SEASON}?{normalized}"
    headers = {
        "X-API-KEY": API_KEY,
        "X-TIMESTAMP": timestamp,
        "X-SIGNATURE": signature,
        "User-Agent": "Mozilla/5.0"
    }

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

def collect_team_data(roster_dict, output_csv):
    p_nos = [str(v["p_no"]) for v in roster_dict.values()]
    total_players = len(p_nos)
    estimated_minutes = (total_players * (CALL_DELAY + 2)) / 60

    print(f"🚀 데이터 수집을 시작합니다. (대상: {total_players}명)")
    print(f"⏱️ 예상 소요 시간: 약 {estimated_minutes:.1f}분 (설정된 간격: {CALL_DELAY}초)")
    print("=" * 50)

    for i, pid in enumerate(p_nos):
        if os.path.exists(output_csv):
            try:
                existing = pd.read_csv(
                    output_csv,
                    usecols=["p_no"],
                    encoding="utf-8-sig",
                    on_bad_lines="skip"
                )
                existing_pnos = existing["p_no"].astype(str).values
                if str(pid) in existing_pnos:
                    print(f"[{i+1}/{len(p_nos)}] p_no {pid}: Skip")
                    continue
            except Exception:
                pass

        print(f"[{i+1}/{len(p_nos)}] p_no {pid} 수집 중...", end=" ", flush=True)
        data = fetch_player_season(pid)
        df_p = dataframe_from_playerSeason_json(data)

        if not df_p.empty:
            df_p["p_no"] = pid
            header_opt = not os.path.exists(output_csv)
            df_p.to_csv(
                output_csv,
                mode="a",
                index=False,
                header=header_opt,
                encoding="utf-8-sig"
            )
            print("완료")

            if i < len(p_nos) - 1:
                time.sleep(CALL_DELAY)
        else:
            print("2025년 데이터 없음")

    if os.path.exists(output_csv):
        print("\n데이터를 통합하여 불러오는 중...")
        return pd.read_csv(output_csv, encoding="utf-8-sig", on_bad_lines="skip")
    else:
        return pd.DataFrame()

if __name__ == "__main__":
    base_path = r"Player_data"
    csv_path = os.path.join(base_path, "KT_pitchers_2025.csv")
    output_csv = os.path.join(base_path, "KT_pitchers_Roster.csv")
    final_save_csv = os.path.join(base_path, "KT_pitchers_Roster_final.csv")

    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"CSV 파일을 찾을 수 없습니다: {csv_path}")

    lg_df = pd.read_csv(csv_path, encoding="utf-8-sig")

    lg_df = (
        lg_df[["p_name", "p_no"]]
        .dropna(subset=["p_name", "p_no"])
        .drop_duplicates(subset=["p_no"])
        .reset_index(drop=True)
    )

    roster_data = {
        str(i): {
            "name": row["p_name"],
            "p_no": int(float(row["p_no"]))
        }
        for i, row in lg_df.iterrows()
    }

    print("불러온 선수 수:", len(roster_data))
    print(roster_data)

    final_df = collect_team_data(roster_data, output_csv=output_csv)

    if not final_df.empty:
        final_df.to_csv(final_save_csv, index=False, encoding="utf-8-sig")
        print(f"\n최종 CSV 저장 완료: {final_save_csv}")
    else:
        print("\n저장할 데이터가 없습니다.")

    print("\n--- 모든 수집 작업 종료 ---")
    print(final_df.head())
