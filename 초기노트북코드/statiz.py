import os

# %%
import pandas as pd
import time
import hmac
import hashlib
import urllib.request
from urllib.parse import quote

API_KEY = os.environ.get("STATIZ_API_KEY", "")
SECRET  = os.environ.get("STATIZ_API_SECRET", "")

METHOD = "GET"
PATH   = str(input("원하는 api 경로를 입력하시오"))

if PATH == "prediction/playerRoster":
    date = str(input("날짜 (ex 2025-05-31)"))
    code = str(input("1군 / 2군 (1: 1군, 2: 2군)"))
    t_code = str(input("팀 코드 1001 삼성,2002 기아,3001 롯데,5002 엘지,6002 두산,7002 한화,9002 ssg,10001 키움,11001 nc,12001 kt"))

    QUERY  = {"date": date, "code": code, "t_code":t_code}

elif PATH == "prediction/playerSeason":
    p_no = str(input("선수번호"))

    QUERY  = {"p_no":p_no}

elif PATH == "prediction/playerSituation":
    p_no = str(input("선수번호"))
    year = str(input("년도"))
    si = str(input("시간별: 1, 구장별: 2, (주자/이닝/상황): 3, 볼카운트: 4, 유형: 5" ))

    QUERY  = {"p_no":p_no, "year":year, "si":si}

elif PATH == "prediction/teamRecord":
    m2 = str(input("타입 (기본값: batting), batting 또는 pitching")) # Y
    year = str(input("년도")) # N
    sy = str(input("시작년도")) # N
    ey = str(input("끝년도")) # N
    # pe = str(input("기간별 (기본값 전체, D30: 30일, F: 전반기, S: 후반기, M3: 3월, ..., M11: 11월, I: 기간 입력시 )")) # N
    # we = str(input("요일 (기본값 전체, 1: 월, 2: 화, ..., 7: 일, D: 화~목, E: 금~일)")) # Y
    # hr = str(input("낮/밤 (기본값 전체, D: 낮, N: 밤, 2: ~2시, 3: ~3시, 4: ~4시, 5: ~5시, 6: 5시~, 7: 6시~)")) # N
    # ha = str(input("홈/원정 (기본값 전체, H: 홈, N:원정)")) # N
    # ct = str(input("상대팀별 (기본값 전체, 1: 삼성, 2: KIA, 3: 롯데, 5: LG, 6: 두산, 7: 한화, 9: SK+SSG, 11: 히+넥+키, 12: NC, 13: KT)")) # N
    # st = str(input("구장별 (기본값 전체, 1001:잠실 , 1003:고척, 2001:인천, 2002: 수원, 4003: 대전, 7003: 대구, 6001: 광주,8001: 사직, 8005:창원, 3001: 청주, 5001: 군산, 7002: 포항, 8003: 울산)")) # N
    # ii = str(input("이닝별 (기본값 전체 , 1~9: 각회, F: 1~3회, M:4~6회, L:7~9회, E: 연장)")) # Y
    # oo = str(input("아웃카운트별 (기본값 전체 , N : 0아웃, 1: 1아웃, 2: 2아웃, 10 : 0,1 아웃 , 20: 0, 2아웃, 12: 1,2 아웃)")) # N
    # rr = str(input("주자상황(기본값 전체 , 1: 있음, 20000: 없음, R: 득점권, 20001: 1루, 20010: 2루, 20100: 3루, 20011: 1,2루, 20101: 1,3루, 20110: 2,3루, 20111: 만루, 01: 1루ON, 02: 2루ON, 03: 3루ON)")) # N
    # bc = str(input("볼카운트별(기본값 전체 , 1000 : 0B 0S , 1010 : 1B 0S, 1020: 2B 0S, 1030: 3B 0S, 1001: 0B 1S, 1002: 0B 2S, 1011: 1B 1S, 1012: 1B 2S, 1021: 2B 1S, 1022: 2B 2S, 1031: 3B 1S, 1032: 3B 2S)")) # N
    # pt = str(input("상대투구타입별(기본값 전체, R:우타, L:좌타, 1:우완정통파, 2:우완언더, 3:좌완정통파, 4:좌완언더)")) # N

    # QUERY  = {"t_code":t_code, "m2":m2, "year":year, "sy":sy, "ey":ey, "pe":pe, "we":we, "hr":hr, "ha":ha, "ct":ct, "st":st, "ii":ii, "oo":oo, "rr":rr, "bc":bc, "pt":pt}
    QUERY  = {"m2":m2, "year":year, "sy":sy, "ey":ey}

elif PATH == "prediction/playerDay":
    p_no = str(input("선수번호"))
    year = str(input("년도"))

    QUERY = {"p_no":p_no, "year":year}

elif PATH == "prediction/gameBoxscore":
    s_no = str(input("경기번호"))

    QUERY = {"s_no":s_no}

elif PATH == "prediction/gameSchedule":
    year = str(input("년도"))
    month = str(input("월"))
    day = str(input("일"))

    QUERY = {"year":year, "month":month, "day":day}

elif PATH =="prediction/gameLineup":
    s_no = str(input("경기번호"))

    QUERY = {"s_no":s_no}

# timestamp를 고정하면(아래 FIXED_TS) Node/PHP 결과와 "완전 동일" 비교 가능
FIXED_TS = None  # 예: "1700000000" 로 바꾸면 고정

def normalize_query(params: dict) -> str:
    # Postman/Node: encodeURIComponent 계열에 맞춤
    # 안전문자: -_.!~*'()
    safe = "-_.!~*'()"
    return "&".join(
        f"{quote(str(k), safe=safe)}={quote(str(params[k]), safe=safe)}"
        for k in sorted(params.keys())
    )

def make_signature(secret: str, payload: str) -> str:
    return hmac.new(
        secret.encode("utf-8"),
        payload.encode("utf-8"),
        hashlib.sha256
    ).hexdigest()

normalized = normalize_query(QUERY)
timestamp = FIXED_TS or str(int(time.time()))
payload = f"{METHOD}|{PATH}|{normalized}|{timestamp}"
signature = make_signature(SECRET, payload)

url = f"https://api.statiz.co.kr/baseballApi/{PATH}"
if normalized:
    url += f"?{normalized}"

headers = {
    "X-API-KEY": API_KEY,
    "X-TIMESTAMP": timestamp,
    "X-SIGNATURE": signature,
}

print("payload:", payload)
print("signature:", signature)
print("url:", url)

req = urllib.request.Request(url, method=METHOD, headers=headers)
with urllib.request.urlopen(req, timeout=30) as resp:
    body = resp.read().decode("utf-8", errors="replace")
    print("http_code:", resp.status)
    print(body)

# %%
import json

with urllib.request.urlopen(req, timeout=30) as resp:
    body = resp.read().decode("utf-8", errors="replace")
    http_code = resp.status
    print("http_code:", http_code)
    print(body)

    # 1) JSON 파싱하여 파이썬 객체로 저장
    try:
        data = json.loads(body)
    except json.JSONDecodeError:
        data = None  # 파싱 실패 시 처리 로직 작성

# data 변수를 이후에 사용
print(type(data), data is not None)

# %%
data
