"""
뉴욕(브롱크스) 데이터 수집기.

엔드포인트(모두 무인증, 2026-08 실호출 확인):
  · 건물 footprint  https://data.cityofnewyork.us/resource/5zhs-2jue.geojson
      within_box(the_geom, north, west, south, east)  ← 인자 순서 주의
      height_roof / ground_elevation 단위는 **피트** → x0.3048 로 미터 변환
  · 커뮤니티 디스트릭트 경계 https://data.cityofnewyork.us/resource/5crt-au7u.geojson
      boro_cd 는 숫자형. 브롱크스 = 201..212
  · 대기질(NYCCAS)  https://data.cityofnewyork.us/resource/c3uy-2p5r.json
      geo_type_name='CD', geo_join_id(문자열) 이 boro_cd 와 일치.
      **실시간이 아니라 연평균/계절평균**이다.
  · 실시간 풍향/풍속 https://api.weather.gov/stations/KLGA/observations/latest

좌표계: three.js y-up. 동쪽 +x, 북쪽 -z (fetch_data.make_projector 와 동일).
"""

import math
import time

import requests

import aqi

# ---------------------------------------------------------------- 상수
BUILDINGS_URL = "https://data.cityofnewyork.us/resource/5zhs-2jue.geojson"
CD_GEO_URL = "https://data.cityofnewyork.us/resource/5crt-au7u.geojson"
NYCCAS_URL = "https://data.cityofnewyork.us/resource/c3uy-2p5r.json"
NWS_URL = "https://api.weather.gov/stations/{station}/observations/latest"

HEADERS = {"User-Agent": "city3DMap/1.0 (educational 3D map demo)"}
FT_TO_M = 0.3048
PAGE_LIMIT = 50000
BRONX_CD_MIN, BRONX_CD_MAX = 201, 212

DEFAULT_LEVELS = 3
METERS_PER_LEVEL = 3.3

# NYCCAS 지표(name, measure) → districts.json 필드
NYCCAS_METRICS = {
    "pm25": ("Fine particles (PM 2.5)", "Annual mean"),          # mcg/m3
    "no2": ("Nitrogen dioxide (NO2)", "Annual mean"),            # ppb
    "o3": ("Ozone (O3)", "Summer mean"),                         # ppb
}
NYCCAS_EXTRA = {
    "pm25_summer": ("Fine particles (PM 2.5)", "Summer mean"),
    "pm25_winter": ("Fine particles (PM 2.5)", "Winter mean"),
    "traffic_density": ("Traffic density", "Million miles"),     # per square mile
}
# 천식 응급실 방문율은 CD 단위 집계가 없다(Borough/UHF42/Citywide 만 존재)
# → 브롱크스 자치구 값을 12개 CD 에 공통 적용하고 extra 에 단위를 명시한다.
ASTHMA_NAME = "Asthma emergency department visits due to PM2.5"
ASTHMA_MEASURE = "Estimated annual rate (age 18+)"
BRONX_BOROUGH_ID = "1"

# 브롱크스 12개 커뮤니티 디스트릭트 한글 표기
CD_NAME_KO = {
    201: "모트헤이븐·멜로즈", 202: "헌츠포인트·롱우드", 203: "모리사니아·크로토나",
    204: "하이브리지·콩코스", 205: "포덤·유니버시티하이츠", 206: "벨몬트·이스트트레몬트",
    207: "킹스브리지하이츠·베드퍼드", 208: "리버데일·필드스턴", 209: "파크체스터·사운드뷰",
    210: "스록스넥·코옵시티", 211: "모리스파크·브롱크스데일", 212: "윌리엄스브리지·베이체스터",
}


# ---------------------------------------------------------------- HTTP
def _get(url, params=None, *, timeout=90, tries=5, backoff=2.0):
    """GET + 지수 백오프 재시도. 무인증 Socrata 는 throttle(429) 이 잦다."""
    last = None
    for i in range(tries):
        try:
            r = requests.get(url, params=params, headers=HEADERS, timeout=timeout)
            r.raise_for_status()
            return r
        except requests.RequestException as ex:
            last = ex
            code = getattr(getattr(ex, "response", None), "status_code", None)
            if i < tries - 1:
                wait = backoff ** i
                print(f"   재시도 {i+1}/{tries-1} ({wait:.0f}s 대기, {code or 'timeout'})")
                time.sleep(wait)
    raise last


def _num(v):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(f) else f


# ---------------------------------------------------------------- 건물
def _outer_rings(geom):
    """MultiPolygon/Polygon → 각 폴리곤의 첫 링(외곽링) 리스트."""
    t = (geom or {}).get("type")
    c = (geom or {}).get("coordinates") or []
    if t == "MultiPolygon":
        return [poly[0] for poly in c if poly]
    if t == "Polygon":
        return [c[0]] if c else []
    return []


def fetch_buildings_nyc(proj, s, w, n, e, *, page_limit=PAGE_LIMIT, max_pages=None):
    """
    NYC Building Footprints → 계약 3 스키마 리스트.
    within_box 인자 순서는 (north, west, south, east).
    page_limit/max_pages 는 스모크 테스트용(기본값은 전량 수집).
    """
    where = f"within_box(the_geom,{n},{w},{s},{e})"
    out = []
    offset = 0
    page = 0
    while True:
        params = {
            "$select": "the_geom,height_roof,ground_elevation,construction_year,bin",
            "$where": where,
            "$order": "bin",          # 페이지네이션 안정성 확보용
            "$limit": page_limit,
            "$offset": offset,
        }
        r = _get(BUILDINGS_URL, params)
        feats = r.json().get("features", [])
        page += 1
        print(f"   페이지 {page}: {len(feats)}건 (offset={offset})")
        if not feats:
            break
        for f in feats:
            p = f.get("properties") or {}
            h_ft = _num(p.get("height_roof"))
            h = (h_ft or 0.0) * FT_TO_M
            if h <= 0.5:                      # 결측/0 → 기본 층수로 대체
                h = DEFAULT_LEVELS * METERS_PER_LEVEL
            year = p.get("construction_year") or ""
            for outer in _outer_rings(f.get("geometry")):
                ring = [proj(lon, lat) for lon, lat in outer]
                if len(ring) >= 2 and ring[0] == ring[-1]:
                    ring = ring[:-1]
                if len(ring) < 3:
                    continue
                out.append({
                    "footprint": [[round(x, 2), round(z, 2)] for x, z in ring],
                    "height": round(h, 2),
                    "minHeight": 0.0,
                    "name": "",
                    "type": "yes",
                    "levels": "",
                    "yearBuilt": str(year),
                    "bin": str(p.get("bin") or ""),
                })
        if len(feats) < page_limit or (max_pages is not None and page >= max_pages):
            break
        offset += page_limit
    print(f"  NYC 건물 {len(out)}개 (피트→미터 x{FT_TO_M})")
    return out


# ---------------------------------------------------------------- 대기질(NYCCAS)
def _latest_period(name, measure, geo_type="CD"):
    """해당 지표의 가장 최신 time_period 문자열."""
    r = _get(NYCCAS_URL, {
        "$select": "time_period,start_date",
        "$where": f"name='{name}' and measure='{measure}' and geo_type_name='{geo_type}'",
        "$group": "time_period,start_date",
        "$order": "start_date DESC",
        "$limit": 1,
    })
    rows = r.json()
    return rows[0]["time_period"] if rows else None


def _cd_values(name, measure):
    """(최신연도, {geo_join_id(int): value}, {id: geo_place_name})."""
    period = _latest_period(name, measure)
    if period is None:
        return None, {}, {}
    r = _get(NYCCAS_URL, {
        "$select": "geo_join_id,geo_place_name,data_value",
        "$where": (f"name='{name}' and measure='{measure}' and geo_type_name='CD' "
                   f"and time_period='{period}'"),
        "$limit": 5000,
    })
    vals, names = {}, {}
    for row in r.json():
        try:
            gid = int(row["geo_join_id"])
        except (KeyError, TypeError, ValueError):
            continue
        if not (BRONX_CD_MIN <= gid <= BRONX_CD_MAX):
            continue
        vals[gid] = _num(row.get("data_value"))
        names[gid] = row.get("geo_place_name", "")
    return period, vals, names


def _borough_asthma():
    """CD 단위가 없는 천식 지표 → 브롱크스 자치구 값으로 대체. (period, value)."""
    period = _latest_period(ASTHMA_NAME, ASTHMA_MEASURE, geo_type="Borough")
    if period is None:
        return None, None
    r = _get(NYCCAS_URL, {
        "$select": "data_value",
        "$where": (f"name='{ASTHMA_NAME}' and measure='{ASTHMA_MEASURE}' "
                   f"and geo_type_name='Borough' and geo_join_id='{BRONX_BOROUGH_ID}' "
                   f"and time_period='{period}'"),
        "$limit": 1,
    })
    rows = r.json()
    return period, (_num(rows[0]["data_value"]) if rows else None)


def fetch_districts_nyc(proj):
    """
    브롱크스 12개 커뮤니티 디스트릭트 경계 + NYCCAS 최신 연평균 → 계약 4 스키마.
    proj 는 대기환경 씬 중심 기준 투영 함수.
    """
    print("  CD 경계...")
    r = _get(CD_GEO_URL, {"$where": f"boro_cd between {BRONX_CD_MIN} and {BRONX_CD_MAX}",
                          "$limit": 100})
    feats = r.json().get("features", [])
    print(f"   경계 {len(feats)}개")

    print("  NYCCAS 지표...")
    metrics, periods, place_names = {}, {}, {}
    for key, (name, measure) in list(NYCCAS_METRICS.items()) + list(NYCCAS_EXTRA.items()):
        period, vals, names = _cd_values(name, measure)
        metrics[key] = vals
        periods[key] = period
        place_names.update({k: v for k, v in names.items() if v})
        print(f"   {key:16s} {period or '없음':10s} {len(vals)}개 CD")
    asthma_period, asthma_val = _borough_asthma()
    print(f"   asthma_ed_rate   {asthma_period or '없음':10s} 자치구값 {asthma_val}")

    main_period = periods.get("pm25") or ""
    src = "NYC DOHMH NYCCAS (Environment & Health Data Portal)"

    districts = []
    for f in feats:
        props = f.get("properties") or {}
        gid = int(float(props.get("boro_cd")))
        rings, all_pts = [], []
        for outer in _outer_rings(f.get("geometry")):
            ring = [proj(lon, lat) for lon, lat in outer]
            rings.append([[round(x, 1), round(z, 1)] for x, z in ring])
            all_pts.extend(ring)
        if not all_pts:
            continue
        cx = sum(p[0] for p in all_pts) / len(all_pts)
        cz = sum(p[1] for p in all_pts) / len(all_pts)

        # 재현성: districts.json 에 **저장할 값** 으로 AQI 를 계산한다.
        # 원시 full precision 으로 계산하면 저장값으로 재계산했을 때 AQI 가 달라진다.
        # 정밀도 4자리는 dataset/collect_timeseries.py 의 CSV 정밀도와 동일하게 맞춘 것이다.
        #   2자리로 자르면 pm25 6.7954 -> 6.80 이 되어 EPA 절단(6.7 vs 6.8) 이 바뀌고
        #   같은 CD 가 districts.json 38 / timeseries.csv 37 로 갈라진다.
        rnd = lambda v: None if v is None else round(float(v), 4)
        pm25 = rnd(metrics["pm25"].get(gid))
        no2 = rnd(metrics["no2"].get(gid))
        o3 = rnd(metrics["o3"].get(gid))
        a, dom = aqi.overall_aqi({"pm25": pm25, "no2": no2, "o3": o3})
        order, ko, en = aqi.grade_from_aqi(a)

        name_en = place_names.get(gid) or f"Bronx CD{gid - 200}"
        districts.append({
            "name": f"{CD_NAME_KO.get(gid, 'CD')} (CD{gid - 200})",
            "nameEn": name_en,
            "rings": rings,
            "centroid": [round(cx, 1), round(cz, 1)],
            "aqi": a,
            "grade": ko,            # NYC 는 CAI 가 없어 grade 도 EPA AQI 등급이다
            "gradeEn": en,
            "gradeOrder": order,
            "aqiGrade": ko,         # 서울과 키 구성을 맞춘다(서울은 grade=CAI 라 값이 다름)
            "cai": None,
            "pm10": None,
            "pm25": pm25,
            "o3": o3,
            "no2": no2,
            "so2": None,
            "co": None,
            "crst": dom or "",
            "time": main_period,
            "source": src,
            "measure": "annual_mean",
            "extra": {
                "boro_cd": gid,
                "pm25_summer": metrics["pm25_summer"].get(gid),
                "pm25_winter": metrics["pm25_winter"].get(gid),
                "traffic_density": metrics["traffic_density"].get(gid),
                "traffic_density_period": periods.get("traffic_density"),
                "traffic_density_unit": "Million miles per square mile",
                "asthma_ed_rate": asthma_val,
                "asthma_ed_period": asthma_period,
                "asthma_ed_unit": "per 100,000 adults (자치구 단위 값)",
                "periods": {k: periods.get(k) for k in NYCCAS_METRICS},
            },
        })
    districts.sort(key=lambda d: d["extra"]["boro_cd"])
    return districts


# ---------------------------------------------------------------- 실시간 바람(NWS)
def fetch_wind_nws(station="KLGA"):
    """계약 5 의 wind 객체. 실패하면 None(치명적 오류 아님)."""
    try:
        r = _get(NWS_URL.format(station=station), timeout=30, tries=3)
        p = r.json().get("properties") or {}
        d = (p.get("windDirection") or {}).get("value")
        v = (p.get("windSpeed") or {}).get("value")       # km/h
        if d is None and v is None:
            return None
        return {
            "dirDeg": round(float(d), 1) if d is not None else None,
            "speedMs": round(float(v) / 3.6, 2) if v is not None else None,
            "tempC": (p.get("temperature") or {}).get("value"),
            "station": station,
            "time": p.get("timestamp", ""),
            "source": "NWS",
        }
    except Exception as ex:
        print(f"   ⚠ NWS 관측 실패({ex}) → wind=null")
        return None
