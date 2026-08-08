#!/usr/bin/env python
"""
대기질·기상 시계열 수집기 (서울 강남 / 뉴욕 브롱크스).

실행할 때마다 각 사이트의 "현재" 대기질 + 기상을 CSV 에 1행씩 append 한다.
반복(매시) 실행으로 시계열이 축적되어야 계절성·기상-대기질 상관 분석이 가능하다.

출력
  dataset/out/timeseries/<site_id>.csv          누적 시계열(헤더는 최초 1회)
  dataset/out/timeseries/raw/<site>_<UTC>.json  원본 응답 보존(재현성)

수집 경로(키가 없어도 반드시 동작한다)
  서울  1) SEOUL_API_KEY 있으면 열린데이터광장 ListAirQualityByDistrictService (25개 자치구)
        2) 없으면 sample 키로 동일 API 호출 (실시간이지만 5개 자치구 한정)
        3) 그것도 실패하면 저장소 루트의 로컬 스냅샷 JSON
  뉴욕  대기질 1) AIRNOW_API_KEY → AirNow  2) OPENAQ_API_KEY → OpenAQ v3
              3) 둘 다 없으면 NYCCAS 연평균(measure=annual_mean)
        기상   NWS api.weather.gov / KLGA (키 불필요)

중복 방지: 같은 (ts_utc, site, unit_id) 조합이 CSV 에 이미 있으면 skip.
네트워크 실패는 치명적이지 않다. 부분 성공을 기록하고 항상 exit 0.

사용법
  python dataset/collect_timeseries.py                # 두 사이트 1회 수집
  python dataset/collect_timeseries.py --site nyc_bronx
  python dataset/collect_timeseries.py --list         # 축적 현황 요약
"""

import argparse
import csv
import json
import os
import sys
import time
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import requests

# ---------------------------------------------------------------- 경로/상수
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT_DIR = os.path.join(HERE, "out", "timeseries")
RAW_DIR = os.path.join(OUT_DIR, "raw")
SEOUL_LOCAL_JSON = os.path.join(ROOT, "서울시 실시간 자치구별 대기환경 현황.json")

UA = "city3DMap-dataset/1.0 (KSEF high-school research; contact: cac.kikim@gmail.com)"
HEADERS = {"User-Agent": UA, "Accept": "application/json"}

# CSV 컬럼(순서 고정 — 계약)
COLUMNS = [
    "ts_utc", "ts_local", "site", "unit_id", "unit_name", "measure", "source",
    "pm25", "pm10", "o3", "no2", "so2", "co", "aqi", "grade_order",
    "wind_dir_deg", "wind_speed_ms", "temp_c", "humidity_pct", "pressure_hpa",
]

SITES = {
    "seoul_gangnam": {"tz": "Asia/Seoul", "label": "서울 강남역"},
    "nyc_bronx": {"tz": "America/New_York", "label": "뉴욕 브롱크스"},
}

# 서울 열린데이터광장 실시간 자치구별 대기환경 현황
SEOUL_API = "http://openapi.seoul.go.kr:8088/{key}/json/ListAirQualityByDistrictService/{s}/{e}/"
SEOUL_SERVICE = "ListAirQualityByDistrictService"

# 뉴욕
NWS_OBS = "https://api.weather.gov/stations/{stn}/observations/latest"
NWS_STATION = "KLGA"
AIRNOW_OBS = "https://www.airnowapi.org/aq/observation/latLong/current/"
OPENAQ_LOCATIONS = "https://api.openaq.org/v3/locations"
NYCCAS = "https://data.cityofnewyork.us/resource/c3uy-2p5r.json"
BRONX_CENTER = (40.8447819, -73.8648268)

# ---------------------------------------------------------------- EPA AQI
# 구현은 저장소 루트 aqi.py 한 곳에만 둔다(단일 진실원천).
# 예전에는 이 파일이 독자 표를 갖고 있어 절단(truncation) 규칙 누락 + 은행가반올림 탓에
# 웹 데이터(aqi.py)/프론트(util.js)와 최대 1 만큼 어긋난 AQI 를 CSV 에 기록했다.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import aqi as _aqi                                          # noqa: E402

AQI_BREAKPOINTS = _aqi.AQI_BREAKPOINTS
aqi_from = _aqi.aqi_from          # 농도 -> EPA AQI(0..500 정수)


def overall_aqi(vals):
    """오염물질 dict → 최대 부분지수(EPA 정의). 계산 가능한 게 없으면 None."""
    return _aqi.overall_aqi(vals)[0]


def grade_order(aqi_value):
    """0=좋음(0-50) 1=보통(51-100) 2=나쁨(101-150) 3=매우나쁨(151+). 결측이면 None."""
    if aqi_value is None:
        return None
    return _aqi.grade_from_aqi(aqi_value)[0]


# ---------------------------------------------------------------- 유틸
def num(x):
    """문자열/None → float. 빈 값·비수치는 None."""
    if x is None:
        return None
    if isinstance(x, (int, float)):
        return float(x)
    s = str(x).strip()
    if s == "" or s in ("-", "N/A", "null"):
        return None
    try:
        return float(s)
    except ValueError:
        return None


def get(url, *, params=None, headers=None, timeout=25, tries=3, backoff=2.0):
    """GET + 지수 백오프 재시도. 끝까지 실패하면 None 을 돌려준다(예외 없음)."""
    h = dict(HEADERS)
    if headers:
        h.update(headers)
    for i in range(tries):
        try:
            r = requests.get(url, params=params, headers=h, timeout=timeout)
            r.raise_for_status()
            return r
        except requests.RequestException as ex:
            if i < tries - 1:
                wait = backoff ** i
                print(f"    재시도 {i + 1}/{tries - 1} ({wait:.0f}s): {ex}")
                time.sleep(wait)
            else:
                print(f"    실패: {url} → {ex}")
    return None


def iso_utc(dt):
    """datetime → 'YYYY-MM-DDTHH:MM:SSZ'."""
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def to_local(ts_utc_str, tzname):
    """UTC ISO 문자열 → 사이트 현지시각 ISO(오프셋 포함)."""
    try:
        dt = datetime.strptime(ts_utc_str, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    except ValueError:
        return ""
    return dt.astimezone(ZoneInfo(tzname)).strftime("%Y-%m-%dT%H:%M:%S%z")


def blank_row(site, ts_utc, unit_id, unit_name, measure, source):
    """모든 관측 컬럼이 비어 있는 기본 행."""
    row = {c: "" for c in COLUMNS}
    row.update(ts_utc=ts_utc, ts_local=to_local(ts_utc, SITES[site]["tz"]), site=site,
               unit_id=unit_id, unit_name=unit_name, measure=measure, source=source)
    return row


def fill_air(row, vals):
    """오염물질 dict 를 행에 채우고 aqi/grade_order 를 계산한다.

    재현성: CSV 에 **기록할 값(소수 4자리)** 으로 AQI 를 계산한다. 원시 full precision
    으로 계산하면 CSV 의 농도로 재계산했을 때 AQI 가 달라져 검증이 실패한다.
    소수 4자리는 web/data/*/districts.json 의 저장 정밀도와 동일하다.
    """
    kept = {}
    for k in ("pm25", "pm10", "o3", "no2", "so2", "co"):
        v = vals.get(k)
        v = None if v is None else round(float(v), 4)
        kept[k] = v
        row[k] = "" if v is None else v
    a = overall_aqi(kept)
    row["aqi"] = "" if a is None else a
    g = grade_order(a)
    row["grade_order"] = "" if g is None else g
    return row


def fill_wx(row, wx):
    """기상 dict 를 행에 채운다(None 은 빈칸)."""
    if not wx:
        return row
    for k in ("wind_dir_deg", "wind_speed_ms", "temp_c", "humidity_pct", "pressure_hpa"):
        v = wx.get(k)
        row[k] = "" if v is None else round(float(v), 2)
    return row


def save_raw(site, tag, payload):
    """원본 응답을 raw/ 에 보존한다(재현성·감사용)."""
    os.makedirs(RAW_DIR, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = os.path.join(RAW_DIR, f"{site}_{tag}_{stamp}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=1)
    return path


# ---------------------------------------------------------------- 서울
SEOUL_GRADE_ORDER = {"좋음": 0, "보통": 1, "나쁨": 2, "매우나쁨": 3}


def _seoul_rows_from_api(rows, source):
    """열린데이터광장/로컬 스냅샷의 공통 레코드 → CSV 행 목록."""
    out = []
    for r in rows:
        u = {k.upper(): v for k, v in r.items()}
        ymd = str(u.get("MSRMT_YMD") or u.get("MSRMT_DT") or "").strip()
        ts = _seoul_ts(ymd)
        if not ts:
            continue
        row = blank_row("seoul_gangnam", ts,
                        str(u.get("MSRSTN_PBADMS_CD") or u.get("MSRSTN_NM") or ""),
                        str(u.get("MSRSTN_NM") or ""), "realtime", source)
        # 원본 단위: PM/FPM = ug/m3, OZON/NTDX/SPDX = ppm(→ppb), CBMX = ppm
        vals = {
            "pm10": num(u.get("PM")),
            "pm25": num(u.get("FPM")),
            "o3": None if num(u.get("OZON")) is None else num(u.get("OZON")) * 1000.0,
            "no2": None if num(u.get("NTDX")) is None else num(u.get("NTDX")) * 1000.0,
            "so2": None if num(u.get("SPDX")) is None else num(u.get("SPDX")) * 1000.0,
            "co": num(u.get("CBMX")),
        }
        fill_air(row, vals)
        # 서울은 대응 실시간 기상 소스를 두지 않는다(계약: windSource=null) → 기상 컬럼 공백
        out.append(row)
    return out


def _seoul_ts(ymd):
    """'202608071900'(KST) → UTC ISO 문자열."""
    if len(ymd) < 12 or not ymd[:12].isdigit():
        return ""
    dt = datetime.strptime(ymd[:12], "%Y%m%d%H%M").replace(tzinfo=ZoneInfo("Asia/Seoul"))
    return iso_utc(dt)


def collect_seoul():
    """서울 25개 자치구 실시간 대기환경. (행목록, 경로설명) 반환."""
    key = os.environ.get("SEOUL_API_KEY", "").strip()
    # 1) 정식 키 → 25개 전부
    if key:
        url = SEOUL_API.format(key=key, s=1, e=25)
        r = get(url)
        if r is not None:
            try:
                data = r.json()
            except ValueError:
                data = None
            body = (data or {}).get(SEOUL_SERVICE)
            if body and body.get("RESULT", {}).get("CODE") == "INFO-000":
                save_raw("seoul_gangnam", "air", data)
                return _seoul_rows_from_api(body.get("row", []), "seoul_openapi"), "열린데이터광장 API(키)"
            print(f"    API 응답 이상: {json.dumps(data, ensure_ascii=False)[:200]}")

    # 2) 키 없음 → sample 키(실시간이지만 1회 최대 5건)
    r = get(SEOUL_API.format(key="sample", s=1, e=5))
    if r is not None:
        try:
            data = r.json()
        except ValueError:
            data = None
        body = (data or {}).get(SEOUL_SERVICE)
        if body and body.get("RESULT", {}).get("CODE") == "INFO-000":
            save_raw("seoul_gangnam", "air", data)
            return (_seoul_rows_from_api(body.get("row", []), "seoul_openapi_sample"),
                    "열린데이터광장 API(sample 키, 5개 자치구 한정)")

    # 3) 로컬 스냅샷 폴백 — 오프라인에서도 반드시 동작
    if os.path.exists(SEOUL_LOCAL_JSON):
        with open(SEOUL_LOCAL_JSON, encoding="utf-8") as f:
            data = json.load(f)
        return _seoul_rows_from_api(data.get("DATA", []), "local_snapshot"), "로컬 스냅샷 파일"
    return [], "수집 실패"


# ---------------------------------------------------------------- 뉴욕 기상(NWS)
def collect_nws():
    """KLGA 최신 관측 → (기상 dict, ts_utc, 원본). 실패 시 (None, None, None)."""
    r = get(NWS_OBS.format(stn=NWS_STATION), headers={"Accept": "application/geo+json"})
    if r is None:
        return None, None, None
    try:
        data = r.json()
    except ValueError:
        return None, None, None
    p = data.get("properties", {})

    def val(key):
        d = p.get(key) or {}
        return d.get("value")

    kmh = val("windSpeed")
    pa = val("barometricPressure")
    wx = {
        "wind_dir_deg": val("windDirection"),
        "wind_speed_ms": None if kmh is None else kmh / 3.6,
        "temp_c": val("temperature"),
        "humidity_pct": val("relativeHumidity"),
        "pressure_hpa": None if pa is None else pa / 100.0,
    }
    ts = p.get("timestamp") or ""
    try:
        ts_utc = iso_utc(datetime.fromisoformat(ts))
    except ValueError:
        ts_utc = iso_utc(datetime.now(timezone.utc))
    return wx, ts_utc, data


# ---------------------------------------------------------------- 뉴욕 대기질
def collect_airnow(ts_hint):
    """AirNow(키 필요) 실시간 관측. 실패/무키면 None."""
    key = os.environ.get("AIRNOW_API_KEY", "").strip()
    if not key:
        return None
    lat, lon = BRONX_CENTER
    r = get(AIRNOW_OBS, params={"format": "application/json", "latitude": lat,
                                "longitude": lon, "distance": 25, "API_KEY": key})
    if r is None:
        return None
    try:
        obs = r.json()
    except ValueError:
        return None
    if not isinstance(obs, list) or not obs:
        return None
    save_raw("nyc_bronx", "airnow", obs)

    vals, aqis, ts, area = {}, [], ts_hint, "AirNow reporting area"
    pmap = {"PM2.5": "pm25", "PM10": "pm10", "O3": "o3", "NO2": "no2", "SO2": "so2", "CO": "co"}
    for o in obs:
        k = pmap.get(o.get("ParameterName"))
        if k:
            # AirNow 는 농도가 아닌 AQI 를 준다 → aqi 는 그대로, 농도는 역산하지 않는다.
            a = num(o.get("AQI"))
            if a is not None and a >= 0:
                aqis.append(int(a))
        area = o.get("ReportingArea") or area
        d, h = o.get("DateObserved", "").strip(), o.get("HourObserved")
        if d and h is not None:
            try:
                dt = datetime.strptime(f"{d} {int(h):02d}", "%Y-%m-%d %H")
                ts = iso_utc(dt.replace(tzinfo=ZoneInfo("America/New_York")))
            except ValueError:
                pass
    if not aqis:
        return None
    row = blank_row("nyc_bronx", ts, f"AIRNOW:{area}", area, "realtime", "airnow")
    fill_air(row, vals)          # 농도는 미제공 → 공백
    row["aqi"] = max(aqis)
    row["grade_order"] = grade_order(max(aqis))
    return [row]


def collect_openaq(ts_hint):
    """OpenAQ v3 실시간 관측. v3 는 X-API-Key 가 필수라 키 없으면 None."""
    key = os.environ.get("OPENAQ_API_KEY", "").strip()
    if not key:
        return None
    lat, lon = BRONX_CENTER
    r = get(OPENAQ_LOCATIONS, params={"coordinates": f"{lat},{lon}", "radius": 15000,
                                      "limit": 20}, headers={"X-API-Key": key})
    if r is None:
        return None
    try:
        locs = (r.json() or {}).get("results", [])
    except ValueError:
        return None
    if not locs:
        return None

    pmap = {"pm25": "pm25", "pm10": "pm10", "o3": "o3", "no2": "no2", "so2": "so2", "co": "co"}
    out, raw = [], []
    for loc in locs[:5]:
        lr = get(f"{OPENAQ_LOCATIONS}/{loc.get('id')}/latest", headers={"X-API-Key": key})
        if lr is None:
            continue
        try:
            res = (lr.json() or {}).get("results", [])
        except ValueError:
            continue
        raw.append({"location": loc, "latest": res})
        sensors = {s.get("id"): s for s in loc.get("sensors", [])}
        vals, ts = {}, ts_hint
        for m in res:
            s = sensors.get(m.get("sensorsId")) or {}
            pname = ((s.get("parameter") or {}).get("name") or "").lower()
            k = pmap.get(pname)
            if k and num(m.get("value")) is not None:
                vals[k] = num(m.get("value"))
            t = (m.get("datetime") or {}).get("utc")
            if t:
                ts = t.replace("+00:00", "Z")
        # OpenAQ 는 ppm 단위를 줄 수 있다 → ppb 로 변환
        for k in ("o3", "no2", "so2"):
            if vals.get(k) is not None and vals[k] < 1.0:
                vals[k] *= 1000.0
        if not vals:
            continue
        row = blank_row("nyc_bronx", ts, f"OPENAQ:{loc.get('id')}",
                        loc.get("name") or "", "realtime", "openaq_v3")
        out.append(fill_air(row, vals))
    if raw:
        save_raw("nyc_bronx", "openaq", raw)
    return out or None


def collect_nyccas():
    """NYCCAS 연평균(커뮤니티 디스트릭트 201..212). 시간해상도 없음(연 1점)."""
    want = {"Fine particles (PM 2.5)": ("pm25", "Annual mean"),
            "Nitrogen dioxide (NO2)": ("no2", "Annual mean"),
            "Ozone (O3)": ("o3", "Summer mean")}
    names = ",".join(f"'{n}'" for n in want)
    r = get(NYCCAS, params={
        "$select": "name,measure,measure_info,geo_join_id,geo_place_name,time_period,data_value",
        "$where": (f"geo_type_name='CD' AND geo_join_id between '201' and '212' "
                   f"AND name in({names})"),
        "$limit": 5000})
    if r is None:
        return []
    try:
        rows = r.json()
    except ValueError:
        return []
    if not rows:
        return []
    save_raw("nyc_bronx", "nyccas", rows)

    # 지표별 최신 time_period 만 사용
    latest = {}
    for x in rows:
        k = want.get(x.get("name"))
        if not k or x.get("measure") != k[1]:
            continue
        tp = str(x.get("time_period", ""))
        if not tp[:4].isdigit():
            continue
        latest[k[0]] = max(latest.get(k[0], ""), tp[:4])

    units = {}
    for x in rows:
        k = want.get(x.get("name"))
        if not k or x.get("measure") != k[1]:
            continue
        metric, tp = k[0], str(x.get("time_period", ""))[:4]
        if tp != latest.get(metric):
            continue
        uid = str(x.get("geo_join_id"))
        u = units.setdefault(uid, {"name": x.get("geo_place_name") or uid, "vals": {}, "yr": tp})
        u["vals"][metric] = num(x.get("data_value"))
        u["yr"] = max(u["yr"], tp)

    out = []
    for uid, u in sorted(units.items()):
        ts = f"{u['yr']}-01-01T00:00:00Z"      # 연평균 → 해당 연도 시작으로 고정(중복 방지 키)
        row = blank_row("nyc_bronx", ts, f"CD:{uid}", u["name"], "annual_mean", "nyccas")
        row["ts_local"] = f"{u['yr']}-01-01T00:00:00"   # 연 표식이라 시간대 변환하지 않는다
        out.append(fill_air(row, u["vals"]))
    return out


def collect_nyc():
    """뉴욕: 기상(NWS) + 대기질(AirNow→OpenAQ→NYCCAS). (행목록, 경로설명)."""
    wx, wx_ts, wx_raw = collect_nws()
    now = iso_utc(datetime.now(timezone.utc))
    rows, notes = [], []

    if wx:
        save_raw("nyc_bronx", "nws", wx_raw)
        wrow = blank_row("nyc_bronx", wx_ts or now, f"STATION:{NWS_STATION}",
                         "LaGuardia Airport (KLGA)", "realtime", "nws")
        rows.append(fill_wx(wrow, wx))
        notes.append("NWS/KLGA 기상")
    else:
        notes.append("기상 실패")

    air = collect_airnow(wx_ts or now)
    if air:
        notes.append("AirNow 대기질")
    else:
        air = collect_openaq(wx_ts or now)
        if air:
            notes.append("OpenAQ v3 대기질")
    if air is None:
        air = collect_nyccas()
        if air:
            notes.append("NYCCAS 연평균(annual_mean)")
        else:
            notes.append("대기질 실패")

    # 실시간 대기질 행에는 동시각 기상을 함께 붙여 상관분석을 쉽게 한다.
    for row in air:
        if row["measure"] == "realtime":
            fill_wx(row, wx)
    rows.extend(air)
    return rows, " + ".join(notes)


# ---------------------------------------------------------------- CSV I/O
def csv_path(site):
    return os.path.join(OUT_DIR, f"{site}.csv")


def existing_keys(site):
    """이미 기록된 (ts_utc, unit_id) 집합 — 중복 방지용."""
    path, keys = csv_path(site), set()
    if not os.path.exists(path):
        return keys
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            keys.add((r.get("ts_utc", ""), r.get("unit_id", "")))
    return keys


def append_rows(site, rows):
    """중복을 뺀 나머지를 append. (기록수, 스킵수) 반환."""
    os.makedirs(OUT_DIR, exist_ok=True)
    path = csv_path(site)
    seen = existing_keys(site)
    fresh, skipped = [], 0
    for row in rows:
        k = (row["ts_utc"], row["unit_id"])
        if k in seen:
            skipped += 1
            continue
        seen.add(k)
        fresh.append(row)
    if fresh:
        new_file = not os.path.exists(path)
        with open(path, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
            if new_file:
                w.writeheader()
            w.writerows(fresh)
    return len(fresh), skipped


# ---------------------------------------------------------------- 명령
COLLECTORS = {"seoul_gangnam": collect_seoul, "nyc_bronx": collect_nyc}


def cmd_once(sites):
    total = 0
    for site in sites:
        print(f"[{site}] {SITES[site]['label']} 수집 중…")
        try:
            rows, note = COLLECTORS[site]()
        except Exception as ex:                      # 부분 실패를 전체 실패로 만들지 않는다
            print(f"  예외 발생(무시): {ex}")
            rows, note = [], "예외"
        if not rows:
            print(f"  기록 없음 ({note})")
            continue
        n, skip = append_rows(site, rows)
        total += n
        print(f"  경로: {note}")
        print(f"  신규 {n}행 / 중복 skip {skip}행 → {csv_path(site)}")
    print(f"완료: 총 {total}행 추가")


def cmd_list():
    """축적 현황 요약."""
    print(f"{'site':<16}{'rows':>7}{'units':>7}{'measures':>22}  기간(UTC)")
    print("-" * 86)
    for site in SITES:
        path = csv_path(site)
        if not os.path.exists(path):
            print(f"{site:<16}{'-':>7}{'-':>7}{'(파일 없음)':>22}")
            continue
        with open(path, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        if not rows:
            print(f"{site:<16}{0:>7}")
            continue
        ts = sorted(r["ts_utc"] for r in rows if r.get("ts_utc"))
        units = {r["unit_id"] for r in rows}
        meas = sorted({f"{r['measure']}/{r['source']}" for r in rows})
        print(f"{site:<16}{len(rows):>7}{len(units):>7}{len(meas):>22}  {ts[0]} ~ {ts[-1]}")
        for m in meas:
            print(f"{'':<16}  · {m}")
    raw = sorted(os.listdir(RAW_DIR)) if os.path.isdir(RAW_DIR) else []
    print(f"\n원본 스냅샷: {len(raw)}개 ({RAW_DIR})")


def cmd_recompute(sites, dry=False):
    """이미 쌓인 CSV 의 aqi/grade_order 를 기록된 농도로 다시 계산한다.

    AQI 산정식(aqi.py)이 수정되면 과거 행이 옛 값을 그대로 갖고 있어
    '저장된 농도로 재계산하면 저장된 aqi 와 다르다' 는 재현성 결함이 남는다.
    농도·기상 열은 손대지 않고 aqi/grade_order 두 열만 갱신한다.
    """
    for site in sites:
        path = csv_path(site)
        if not os.path.exists(path):
            print(f"[{site}] 파일 없음 → 건너뜀")
            continue
        with open(path, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        changed = 0
        for r in rows:
            # AirNow 경로는 농도가 아니라 AQI 를 직접 받는다 → 재계산 대상 아님
            if r.get("source") == "airnow":
                continue
            vals = {}
            for k in ("pm25", "pm10", "o3", "no2", "so2", "co"):
                v = r.get(k, "")
                vals[k] = None if v in ("", None) else float(v)
            if all(v is None for v in vals.values()):
                continue
            a = overall_aqi(vals)
            g = grade_order(a)
            new_a = "" if a is None else str(a)
            new_g = "" if g is None else str(g)
            if r.get("aqi", "") != new_a or r.get("grade_order", "") != new_g:
                changed += 1
                r["aqi"], r["grade_order"] = new_a, new_g
        print(f"[{site}] {len(rows)}행 중 {changed}행 갱신" + (" (dry-run)" if dry else ""))
        if changed and not dry:
            with open(path, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
                w.writeheader()
                w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description="대기질·기상 시계열 수집기")
    ap.add_argument("--site", choices=list(SITES), help="특정 사이트만 수집(기본: 전체)")
    ap.add_argument("--once", action="store_true", help="1회 수집(기본 동작)")
    ap.add_argument("--list", action="store_true", help="축적 현황 요약 출력")
    ap.add_argument("--recompute-aqi", action="store_true",
                    help="기존 CSV 의 aqi/grade_order 를 기록된 농도로 재계산(산정식 수정 후)")
    ap.add_argument("--dry-run", action="store_true", help="--recompute-aqi 를 쓰기 없이 확인만")
    a = ap.parse_args()

    if a.list:
        cmd_list()
        return 0
    if a.recompute_aqi:
        cmd_recompute([a.site] if a.site else list(SITES), dry=a.dry_run)
        return 0
    cmd_once([a.site] if a.site else list(SITES))
    return 0


if __name__ == "__main__":
    sys.exit(main())
