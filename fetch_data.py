"""
멀티사이트 3D 지도 + 대기환경 시각화 데이터 수집.

사이트 정의는 sites_config.SITES 에 있다(현재 서울 강남역 / 뉴욕 브롱크스).

생성물(web/data/<site_id>/):
  buildings.json   건물 footprint + 높이 + 바닥고도
  terrain.json     건물영역 지형 고도격자
  satellite.jpg    건물영역 위성 텍스처(ESRI World Imagery 타일 스티칭)
  satellite.json   위성 이미지의 지리적 범위(UV 매핑용)
  districts.json   행정단위 경계 + 대기환경(EPA AQI 정규화 포함)
  meta.json        씬 메타데이터 + 실시간 바람
그리고 web/data/sites.json (사이트 인덱스).

사용:
  python fetch_data.py                      모든 사이트
  python fetch_data.py --site nyc_bronx     한 사이트만
  python fetch_data.py --skip-satellite --skip-buildings   기존 파일 재사용(부분 재시도)

좌표계: three.js y=up. 동쪽 +x, 북쪽 -z, 고도 +y(meter).
"""

import argparse
import io
import json
import math
import os
import time

import numpy as np
import requests
from PIL import Image

import aqi
import sites_config
import sources_nyc

# ---------------------------------------------------------------- 설정
TERRAIN_GRID = 192
DEFAULT_LEVELS = 3
METERS_PER_LEVEL = 3.3

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_ROOT = os.path.join(BASE_DIR, "web", "data")
AIR_JSON = os.path.join(BASE_DIR, "서울시 실시간 자치구별 대기환경 현황.json")
DISTRICTS_GEO_URL = ("https://raw.githubusercontent.com/southkorea/seoul-maps/master/"
                     "kostat/2013/json/seoul_municipalities_geo_simple.json")
TERRAIN_TILE_URL = "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png"
SAT_TILE_URL = ("https://server.arcgisonline.com/ArcGIS/rest/services/"
                "World_Imagery/MapServer/tile/{z}/{y}/{x}")
# Overpass 는 공개 서버라 자주 504/429 로 붐빔 → 여러 미러를 순서대로 시도한다.
OVERPASS_MIRRORS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
]
HEADERS = {"User-Agent": "city3DMap/1.0 (educational 3D map demo)"}

M_PER_DEG_LAT = 110540.0


# ---------------------------------------------------------------- HTTP 재시도 유틸
def _sleep(sec):
    """time.sleep 래퍼 — 백오프 대기."""
    time.sleep(sec)


def get_with_retry(url, *, timeout=30, tries=4, backoff=2.0, ok404=False):
    """GET 요청 + 지수 백오프 재시도. 마지막 시도까지 실패하면 예외를 올린다."""
    last = None
    for i in range(tries):
        try:
            r = requests.get(url, headers=HEADERS, timeout=timeout)
            if ok404 and r.status_code == 404:
                return r
            r.raise_for_status()
            return r
        except requests.RequestException as ex:
            last = ex
            if i < tries - 1:
                wait = backoff ** i
                print(f"   재시도 {i+1}/{tries-1} ({wait:.0f}s 대기): {ex}")
                _sleep(wait)
    raise last


def overpass_post(query, *, timeout=180, tries_per_mirror=2, backoff=3.0):
    """Overpass 쿼리를 여러 미러에 순차 시도. 504/429/타임아웃에 강하다."""
    last = None
    for mirror in OVERPASS_MIRRORS:
        for i in range(tries_per_mirror):
            try:
                r = requests.post(mirror, data={"data": query}, headers=HEADERS, timeout=timeout)
                r.raise_for_status()
                return r
            except requests.RequestException as ex:
                last = ex
                code = getattr(getattr(ex, "response", None), "status_code", None)
                where = mirror.split("//", 1)[-1].split("/", 1)[0]
                print(f"   Overpass {where} 실패({code or 'timeout'}), "
                      f"시도 {i+1}/{tries_per_mirror}")
                if i < tries_per_mirror - 1:
                    _sleep(backoff ** i)
    raise last


def m_per_deg_lon(lat):
    return 111320.0 * math.cos(math.radians(lat))


# ---------------------------------------------------------------- 투영
def make_projector(lat0, lon0):
    mlon = m_per_deg_lon(lat0)

    def proj(lon, lat):
        return (lon - lon0) * mlon, -(lat - lat0) * M_PER_DEG_LAT
    return proj


def bbox(lat0, lon0, radius):
    dlat = radius / M_PER_DEG_LAT
    dlon = radius / m_per_deg_lon(lat0)
    return (lat0 - dlat, lon0 - dlon, lat0 + dlat, lon0 + dlon)  # S,W,N,E


def dist_m(lat0, lon0, lat, lon):
    """중심에서의 평면근사 거리(m) — 랜드마크 반경 판정용."""
    dx = (lon - lon0) * m_per_deg_lon(lat0)
    dz = (lat - lat0) * M_PER_DEG_LAT
    return math.hypot(dx, dz)


# ---------------------------------------------------------------- 타일 math
def deg_to_tile_xy(lon, lat, z):
    n = 2.0 ** z
    x = (lon + 180.0) / 360.0 * n
    lat_rad = math.radians(lat)
    y = (1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n
    return x, y


def tile_xy_to_deg(x, y, z):
    n = 2.0 ** z
    lon = x / n * 360.0 - 180.0
    lat = math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * y / n))))
    return lon, lat


# ---------------------------------------------------------------- 지형(DEM)
def fetch_terrain_tiles(z, s, w, n, e):
    x0, y0 = deg_to_tile_xy(w, n, z)
    x1, y1 = deg_to_tile_xy(e, s, z)
    tx0, tx1 = int(math.floor(x0)), int(math.floor(x1))
    ty0, ty1 = int(math.floor(y0)), int(math.floor(y1))
    tiles = {}
    for tx in range(tx0, tx1 + 1):
        for ty in range(ty0, ty1 + 1):
            r = get_with_retry(TERRAIN_TILE_URL.format(z=z, x=tx, y=ty), timeout=30)
            tiles[(tx, ty)] = np.asarray(Image.open(io.BytesIO(r.content)).convert("RGB"), dtype=np.float64)
    print(f"  지형 타일 {len(tiles)}개")
    return tiles


def sample_elevation(tiles, z, lon, lat):
    fx, fy = deg_to_tile_xy(lon, lat, z)
    tx, ty = int(math.floor(fx)), int(math.floor(fy))
    arr = tiles.get((tx, ty))
    if arr is None:
        return 0.0
    h, w, _ = arr.shape
    x0 = min(max(int((fx - tx) * w), 0), w - 1)
    y0 = min(max(int((fy - ty) * h), 0), h - 1)
    r, g, b = arr[y0, x0]
    return (r * 256.0 + g + b / 256.0) - 32768.0


def build_terrain(tiles, z, proj, s, w, n, e, lat0, lon0):
    g = TERRAIN_GRID
    lons = np.linspace(w, e, g)
    lats = np.linspace(n, s, g)
    heights = np.zeros((g, g))
    for j, lat in enumerate(lats):
        for i, lon in enumerate(lons):
            heights[j, i] = sample_elevation(tiles, z, lon, lat)
    xw, _ = proj(w, lat0)
    xe, _ = proj(e, lat0)
    _, zn = proj(lon0, n)
    _, zs = proj(lon0, s)
    return {"nx": g, "nz": g, "minX": xw, "maxX": xe, "minZ": zn, "maxZ": zs, "heights": heights}


# ---------------------------------------------------------------- 위성 텍스처
def fetch_satellite(z, s, w, n, e):
    """bbox 를 덮는 ESRI 위성 타일들을 스티칭 → (PIL.Image, geo범위)."""
    x0f, y0f = deg_to_tile_xy(w, n, z)   # 좌상단
    x1f, y1f = deg_to_tile_xy(e, s, z)   # 우하단
    tx0, tx1 = int(math.floor(x0f)), int(math.floor(x1f))
    ty0, ty1 = int(math.floor(y0f)), int(math.floor(y1f))
    cols, rows = tx1 - tx0 + 1, ty1 - ty0 + 1
    canvas = Image.new("RGB", (cols * 256, rows * 256))
    total = cols * rows
    got = 0
    for ix, tx in enumerate(range(tx0, tx1 + 1)):
        for iy, ty in enumerate(range(ty0, ty1 + 1)):
            try:
                r = get_with_retry(SAT_TILE_URL.format(z=z, x=tx, y=ty), timeout=30, tries=3)
                tile = Image.open(io.BytesIO(r.content)).convert("RGB")
                canvas.paste(tile, (ix * 256, iy * 256))
                got += 1
            except Exception as ex:
                print(f"   타일 실패 {z}/{tx}/{ty}: {ex}")
    print(f"  위성 타일 {got}/{total}개 스티칭 ({canvas.size[0]}x{canvas.size[1]})")
    # 스티칭 이미지의 지리적 범위(타일 경계 정렬)
    img_w_lon, img_n_lat = tile_xy_to_deg(tx0, ty0, z)
    img_e_lon, img_s_lat = tile_xy_to_deg(tx1 + 1, ty1 + 1, z)
    # 다운스케일(파일 용량 절감, 최대 2048px)
    maxdim = 2048
    if max(canvas.size) > maxdim:
        scale = maxdim / max(canvas.size)
        canvas = canvas.resize((int(canvas.size[0] * scale), int(canvas.size[1] * scale)), Image.LANCZOS)
    bounds = {"west": img_w_lon, "east": img_e_lon, "south": img_s_lat, "north": img_n_lat}
    return canvas, bounds


# ---------------------------------------------------------------- 건물(OSM)
def parse_height(tags):
    h = tags.get("height")
    if h:
        try:
            return float(str(h).split()[0].replace(",", "."))
        except ValueError:
            pass
    lv = tags.get("building:levels")
    if lv:
        try:
            return float(str(lv).split(";")[0]) * METERS_PER_LEVEL
        except ValueError:
            pass
    return DEFAULT_LEVELS * METERS_PER_LEVEL


def parse_min_height(tags):
    for key, mul in (("min_height", 1.0), ("building:min_level", METERS_PER_LEVEL)):
        v = tags.get(key)
        if v:
            try:
                return float(str(v).split()[0]) * mul
            except ValueError:
                pass
    return 0.0


def fetch_buildings(proj, s, w, n, e):
    query = f'[out:json][timeout:120];(way["building"]({s},{w},{n},{e}););out geom;'
    r = overpass_post(query, timeout=180)
    out = []
    for el in r.json().get("elements", []):
        if el.get("type") != "way" or "geometry" not in el:
            continue
        geom = el["geometry"]
        if len(geom) < 4:
            continue
        ring = [proj(p["lon"], p["lat"]) for p in geom]
        if ring[0] == ring[-1]:
            ring = ring[:-1]
        if len(ring) < 3:
            continue
        tags = el.get("tags", {})
        name = tags.get("name") or tags.get("name:ko") or ""
        out.append({
            "footprint": [[round(x, 2), round(z, 2)] for x, z in ring],
            "height": round(parse_height(tags), 2),
            "minHeight": round(parse_min_height(tags), 2),
            "name": name,
            "type": tags.get("building", "yes"),
            "levels": tags.get("building:levels", ""),
        })
    return out


# ---------------------------------------------------------------- 대기환경(서울)
GRADE_ORDER = {"좋음": 0, "보통": 1, "나쁨": 2, "매우나쁨": 3}
SEOUL_SOURCE = "서울열린데이터광장 실시간 자치구별 대기환경 현황"


def load_air_quality():
    with open(AIR_JSON, encoding="utf-8") as f:
        d = json.load(f)
    by_name = {}
    for row in d["DATA"]:
        name = row.get("msrstn_nm") or row.get("MSRSTN_NM")
        if name:
            by_name[name] = row
    return by_name


def fetch_districts(proj_seoul):
    """
    서울 25개 자치구 경계 + 실시간 대기환경 → 계약 4 스키마.
    원본 ozon/ntdx/spdx 는 ppm 이므로 x1000 하여 ppb 로 저장한다(cbmx=CO 는 ppm 유지).
    """
    r = get_with_retry(DISTRICTS_GEO_URL, timeout=60)
    geo = r.json()
    air = load_air_quality()

    def num(v):
        try:
            return float(v)
        except (TypeError, ValueError):
            return None

    def ppb(v):
        n = num(v)
        return None if n is None else round(n * 1000.0, 1)

    districts = []
    for feat in geo["features"]:
        name = feat["properties"]["name"]
        gtype = feat["geometry"]["type"]
        coords = feat["geometry"]["coordinates"]
        polys = coords if gtype == "MultiPolygon" else [coords]
        rings = []           # 각 폴리곤의 외곽링(로컬좌표)
        all_pts = []
        for poly in polys:
            outer = poly[0]
            ring = [proj_seoul(lon, lat) for lon, lat in outer]
            rings.append([[round(x, 1), round(z, 1)] for x, z in ring])
            all_pts.extend(ring)
        cx = sum(p[0] for p in all_pts) / len(all_pts)
        cz = sum(p[1] for p in all_pts) / len(all_pts)

        a = air.get(name, {})
        vals = {
            "pm10": num(a.get("pm")),
            "pm25": num(a.get("fpm")),
            "o3": ppb(a.get("ozon")),      # ppm -> ppb
            "no2": ppb(a.get("ntdx")),     # ppm -> ppb
            "so2": ppb(a.get("spdx")),     # ppm -> ppb
            "co": num(a.get("cbmx")),      # ppm 유지
        }
        cai_grade = a.get("cai_grd", "")
        epa_aqi, dominant = aqi.overall_aqi(vals)
        order, aqi_ko, grade_en = aqi.grade_from_aqi(epa_aqi)
        rec = {
            "name": name,
            "nameEn": sites_config.SEOUL_GU_EN.get(name, name),
            "rings": rings,
            "centroid": [round(cx, 1), round(cz, 1)],
            "aqi": epa_aqi,
            # 주의: grade 는 **CAI 등급**, gradeOrder/gradeEn 은 **EPA AQI 등급**이다(계약 4).
            # 두 지수의 등급 경계가 달라 실제로 25개 중 10개가 CAI '보통' / AQI '좋음' 이다.
            # 혼동을 없애기 위해 EPA 등급 한글 문자열을 aqiGrade 로 따로 명시한다.
            "grade": cai_grade,                 # 기존 CAI 등급 문자열 유지
            "gradeEn": grade_en,                # EPA AQI 등급(영문)
            "gradeOrder": order,                # EPA AQI 기준 0..3
            "aqiGrade": aqi_ko,                 # EPA AQI 등급(한글) — grade 와 다를 수 있다
            "cai": num(a.get("cai")),
            "pm10": vals["pm10"],
            "pm25": vals["pm25"],
            "o3": vals["o3"],
            "no2": vals["no2"],
            "so2": vals["so2"],
            "co": vals["co"],
            "crst": a.get("crst_sbstn", ""),
            "time": a.get("msrmt_ymd", ""),
            "source": SEOUL_SOURCE,
            "measure": "realtime",
            "extra": {
                "caiGrade": cai_grade,
                "caiGradeOrder": GRADE_ORDER.get(cai_grade, -1),
                "aqiDominant": dominant or "",
                "units": {"pm10": "ug/m3", "pm25": "ug/m3", "o3": "ppb",
                          "no2": "ppb", "so2": "ppb", "co": "ppm"},
            },
        }
        districts.append(rec)
    return districts


# ---------------------------------------------------------------- 저장 유틸
def _dump(out_dir, name, obj, indent=None):
    sep = (",", ":") if indent is None else None
    with open(os.path.join(out_dir, name), "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, separators=sep, indent=indent)


def _load_prev(out_dir, name):
    p = os.path.join(out_dir, name)
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def site_landmarks(site):
    """랜드마크에 사이트 반경 밖 여부(outside)와 중심거리(distM)를 부여."""
    c = site["center"]
    out = []
    for lm in site["landmarks"]:
        d = dist_m(c["lat"], c["lon"], lm["lat"], lm["lon"])
        rec = dict(lm)
        rec["distM"] = round(d)
        if d > site["radius_m"]:
            rec["outside"] = True
        out.append(rec)
    return out


# ---------------------------------------------------------------- 사이트 1개 처리
def build_site(site, *, skip_satellite=False, skip_buildings=False):
    sid = site["id"]
    out_dir = os.path.join(OUT_ROOT, sid)
    os.makedirs(out_dir, exist_ok=True)

    c = site["center"]
    lat0, lon0 = c["lat"], c["lon"]
    radius = float(site["radius_m"])
    tz, sz = site["terrain_zoom"], site["sat_zoom"]

    proj = make_projector(lat0, lon0)
    s, w, n, e = bbox(lat0, lon0, radius)
    print(f"\n=== [{sid}] {site['label']} ===")
    print(f"건물 bbox: S{s:.5f} W{w:.5f} N{n:.5f} E{e:.5f}")

    print("\n[1/6] 지형 DEM...")
    tiles = fetch_terrain_tiles(tz, s, w, n, e)
    terrain = build_terrain(tiles, tz, proj, s, w, n, e, lat0, lon0)

    print("\n[2/6] 위성 텍스처...")
    sat_size = None
    if skip_satellite and _load_prev(out_dir, "satellite.json"):
        sat_bounds = _load_prev(out_dir, "satellite.json")
        print("  --skip-satellite → 기존 satellite.json 재사용")
    else:
        sat_img, sat_bounds = fetch_satellite(sz, s, w, n, e)
        sat_img.save(os.path.join(out_dir, "satellite.jpg"), quality=86, optimize=True)
        sat_size = sat_img.size

    print("\n[3/6] 건물...")
    buildings = None
    if skip_buildings:
        buildings = _load_prev(out_dir, "buildings.json")
        if buildings is not None:
            print(f"  --skip-buildings → 기존 buildings.json 재사용 ({len(buildings)}개)")
    if buildings is None:
        t0 = time.time()
        try:
            if site["buildings_source"] == "nyc_socrata":
                buildings = sources_nyc.fetch_buildings_nyc(proj, s, w, n, e)
            else:
                buildings = fetch_buildings(proj, s, w, n, e)
            print(f"  건물 {len(buildings)}개 ({time.time()-t0:.1f}s)")
        except Exception as ex:
            # 원본 서버가 실패해도 기존 데이터가 있으면 유지하고 계속 진행
            buildings = _load_prev(out_dir, "buildings.json")
            if buildings is not None:
                print(f"  ⚠ 건물 수집 실패({ex}) → 기존 buildings.json 재사용 ({len(buildings)}개)")
            else:
                raise SystemExit(
                    f"\n[{sid}] 건물 데이터를 가져오지 못했습니다: {ex}\n"
                    f"  잠시 후 다시 실행하거나 web/data/{sid}/buildings.json 이 있는지 확인하세요."
                )

    print("\n[4/6] 행정단위 + 대기환경...")
    ac = site["air_center"]
    proj_air = make_projector(ac["lat"], ac["lon"])
    if site["air_source"] == "nyc_nyccas":
        districts = sources_nyc.fetch_districts_nyc(proj_air)
    else:
        districts = fetch_districts(proj_air)
    graded = [d for d in districts if d["aqi"] is not None]
    print(f"  {site['airUnitName']} {len(districts)}개, 대기질 매핑 {len(graded)}개")

    print("\n[5/6] 실시간 바람...")
    wind = None
    ws = site.get("windSource")
    if ws and ws.startswith("nws:"):
        wind = sources_nyc.fetch_wind_nws(ws.split(":", 1)[1])
        print(f"  {wind if wind else '없음'}")
    else:
        print("  대응 소스 없음 → null")

    print("\n[6/6] 정규화 & 저장...")
    base_elev = float(terrain["heights"].min())
    terrain["heights"] = terrain["heights"] - base_elev
    mlon = m_per_deg_lon(lat0)
    for b in buildings:
        cx = sum(p[0] for p in b["footprint"]) / len(b["footprint"])
        cz = sum(p[1] for p in b["footprint"]) / len(b["footprint"])
        lon = lon0 + cx / mlon
        lat = lat0 - cz / M_PER_DEG_LAT
        b["baseElevation"] = round(sample_elevation(tiles, tz, lon, lat) - base_elev, 2)

    air_time = next((d["time"] for d in districts if d["time"]), "")
    air_src = next((d.get("source", "") for d in districts if d.get("source")), "")
    meta = {
        "site": {"id": sid, "label": site["label"], "labelEn": site["labelEn"], "flag": site["flag"]},
        "building": {"center": {"lat": lat0, "lon": lon0}, "radius_m": radius,
                     "bbox": {"south": s, "west": w, "north": n, "east": e},
                     "satBounds": sat_bounds, "buildingCount": len(buildings)},
        # districtCount 는 기존 프론트 호환용(unitCount 와 동일 값)
        "air": {"center": {"lat": ac["lat"], "lon": ac["lon"]},
                "unitCount": len(districts), "districtCount": len(districts),
                "measuredAt": air_time, "source": air_src, "measure": site["airMeasure"]},
        "wind": wind,
    }
    _dump(out_dir, "meta.json", meta, indent=2)
    _dump(out_dir, "buildings.json", buildings)
    _dump(out_dir, "terrain.json", {
        "nx": terrain["nx"], "nz": terrain["nz"],
        "minX": round(terrain["minX"], 2), "maxX": round(terrain["maxX"], 2),
        "minZ": round(terrain["minZ"], 2), "maxZ": round(terrain["maxZ"], 2),
        "heights": [round(float(v), 2) for v in terrain["heights"].ravel()],
    })
    _dump(out_dir, "satellite.json", sat_bounds, indent=2)
    _dump(out_dir, "districts.json", districts)

    print(f"\n완료 → {out_dir}")
    print(f"  건물 {len(buildings)} · 지형 {terrain['nx']}² · "
          f"위성 {sat_size or '재사용'} · {site['airUnitName']} {len(districts)}")
    print(f"  대기측정시각: {air_time} ({site['airMeasure']})")
    return meta


def refresh_districts(site):
    """대기환경(+바람)만 재수집해 districts.json / meta.json 의 air·wind 만 갱신한다.

    지형·위성·건물은 그대로 두므로 대기질 갱신(또는 AQI 산정식 수정 후 재생성)을
    네트워크 부담 없이 반복할 수 있다. 기존 meta.json 이 없으면 사용할 수 없다.
    """
    sid = site["id"]
    out_dir = os.path.join(OUT_ROOT, sid)
    meta = _load_prev(out_dir, "meta.json")
    if meta is None:
        raise SystemExit(f"[{sid}] meta.json 이 없습니다 — 먼저 전체 수집을 실행하세요.")

    print(f"\n=== [{sid}] {site['label']} — 대기환경만 재수집 ===")
    ac = site["air_center"]
    proj_air = make_projector(ac["lat"], ac["lon"])
    if site["air_source"] == "nyc_nyccas":
        districts = sources_nyc.fetch_districts_nyc(proj_air)
    else:
        districts = fetch_districts(proj_air)
    graded = [d for d in districts if d["aqi"] is not None]
    print(f"  {site['airUnitName']} {len(districts)}개, 대기질 매핑 {len(graded)}개")

    wind = None
    ws = site.get("windSource")
    if ws and ws.startswith("nws:"):
        wind = sources_nyc.fetch_wind_nws(ws.split(":", 1)[1])
        print(f"  바람: {wind if wind else '없음'}")

    air_time = next((d["time"] for d in districts if d["time"]), "")
    air_src = next((d.get("source", "") for d in districts if d.get("source")), "")
    meta["air"] = {"center": {"lat": ac["lat"], "lon": ac["lon"]},
                   "unitCount": len(districts), "districtCount": len(districts),
                   "measuredAt": air_time, "source": air_src, "measure": site["airMeasure"]}
    if wind is not None or site.get("windSource"):
        meta["wind"] = wind
    _dump(out_dir, "meta.json", meta, indent=2)
    _dump(out_dir, "districts.json", districts)
    aq = [d["aqi"] for d in graded]
    print(f"  저장 완료 → {out_dir} (AQI {min(aq)}~{max(aq)}, 측정 {air_time})")
    return districts


def write_sites_index():
    """web/data/sites.json (계약 2)."""
    os.makedirs(OUT_ROOT, exist_ok=True)
    idx = [sites_config.public_site(s, site_landmarks(s)) for s in sites_config.SITES]
    _dump(OUT_ROOT, "sites.json", idx, indent=2)
    print(f"\nsites.json → {len(idx)}개 사이트")
    return idx


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description="멀티사이트 3D 지도/대기환경 데이터 수집")
    ap.add_argument("--site", choices=sites_config.SITE_IDS,
                    help="한 사이트만 수집(생략 시 전체)")
    ap.add_argument("--skip-satellite", action="store_true",
                    help="위성 타일 재수집 생략(기존 satellite.json/jpg 재사용)")
    ap.add_argument("--skip-buildings", action="store_true",
                    help="건물 재수집 생략(기존 buildings.json 재사용)")
    ap.add_argument("--index-only", action="store_true",
                    help="sites.json 만 생성하고 종료")
    ap.add_argument("--districts-only", action="store_true",
                    help="대기환경(+바람)만 재수집 — 지형/위성/건물은 기존 파일 유지")
    args = ap.parse_args()

    write_sites_index()
    if args.index_only:
        return

    targets = [sites_config.get_site(args.site)] if args.site else sites_config.SITES
    for site in targets:
        if args.districts_only:
            refresh_districts(site)
        else:
            build_site(site, skip_satellite=args.skip_satellite,
                       skip_buildings=args.skip_buildings)


if __name__ == "__main__":
    main()
