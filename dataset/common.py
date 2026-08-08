"""연구용 데이터셋 공용 유틸 — 사이트 로딩 / 기하 / 래스터화 / AQI 정규화.

의존성: numpy + 표준 라이브러리만 (shapely·pandas 사용 금지).
좌표계: three.js y-up 로컬 미터. 동쪽 +x, 북쪽 -z (= 남쪽 +z).
"""
import json
import math
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "web", "data")

M_PER_DEG_LAT = 110540.0          # fetch_data.py 와 동일 상수 (변경 금지)


# ---------------------------------------------------------------- 투영
def m_per_deg_lon(lat):
    return 111320.0 * math.cos(math.radians(lat))


def make_projector(lat0, lon0):
    """(lon,lat) -> (x,z) 로컬미터. fetch_data.make_projector 와 동일해야 한다."""
    mlon = m_per_deg_lon(lat0)

    def proj(lon, lat):
        return (lon - lon0) * mlon, -(lat - lat0) * M_PER_DEG_LAT
    return proj


def make_unprojector(lat0, lon0):
    """(x,z) 로컬미터 -> (lon,lat). make_projector 의 역변환."""
    mlon = m_per_deg_lon(lat0)

    def unproj(x, z):
        return lon0 + x / mlon, lat0 - z / M_PER_DEG_LAT
    return unproj


def local_to_local(x, z, from_center, to_center):
    """A사이트 로컬미터 -> 위경도 -> B사이트 로컬미터 (넘파이 배열 허용)."""
    lat = from_center[0] - np.asarray(z) / M_PER_DEG_LAT
    lon = from_center[1] + np.asarray(x) / m_per_deg_lon(from_center[0])
    x2 = (lon - to_center[1]) * m_per_deg_lon(to_center[0])
    z2 = -(lat - to_center[0]) * M_PER_DEG_LAT
    return x2, z2


# ---------------------------------------------------------------- 사이트 로딩
SITE_FILES = ("meta", "buildings", "terrain", "districts")


LEGACY_SITE = "seoul_gangnam"      # 루트 web/data/*.json 은 강남 데이터다


def site_dir(site_id):
    """web/data/<id>/ 가 있으면 그것을, 없으면 (강남 한정) 레거시 web/data/ 루트를 반환."""
    d = os.path.join(DATA_DIR, site_id)
    if os.path.isdir(d) and os.path.exists(os.path.join(d, "buildings.json")):
        return d, False
    if site_id == LEGACY_SITE and os.path.exists(os.path.join(DATA_DIR, "buildings.json")):
        return DATA_DIR, True      # 개발용 폴백 (다른 사이트에는 절대 적용하지 않는다)
    raise FileNotFoundError(f"사이트 데이터 없음: {d}/buildings.json")


def list_sites():
    """sites.json 이 있으면 그 id 목록, 없으면 디렉터리 스캔 -> 그래도 없으면 레거시."""
    p = os.path.join(DATA_DIR, "sites.json")
    if os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            return [s["id"] for s in json.load(f)]
    ids = [n for n in sorted(os.listdir(DATA_DIR))
           if os.path.isdir(os.path.join(DATA_DIR, n))
           and os.path.exists(os.path.join(DATA_DIR, n, "buildings.json"))]
    return ids or ["seoul_gangnam"]


def _load_json(path, default=None):
    if not os.path.exists(path):
        return default
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_site(site_id):
    """meta, buildings, terrain, districts 를 읽어 dict 로 반환.

    web/data/<site_id>/ 가 없으면 레거시 web/data/*.json 으로 폴백한다(개발용).
    반환 meta 에는 항상 site.id / building.center / air.center 가 채워진다.
    """
    d, legacy = site_dir(site_id)
    meta = _load_json(os.path.join(d, "meta.json"), {}) or {}
    buildings = _load_json(os.path.join(d, "buildings.json"), []) or []
    terrain = _load_json(os.path.join(d, "terrain.json"), None)
    districts = _load_json(os.path.join(d, "districts.json"), []) or []

    meta.setdefault("site", {})
    meta["site"].setdefault("id", site_id)
    meta["site"].setdefault("label", site_id)
    b = meta.setdefault("building", {})
    b.setdefault("center", {"lat": 37.4979, "lon": 127.0276})
    b.setdefault("radius_m", 1300.0)
    a = meta.setdefault("air", {})
    a.setdefault("center", {"lat": 37.5665, "lon": 126.9780})
    a.setdefault("measure", "annual_mean" if site_id.startswith("nyc") else "realtime")
    return {"site_id": site_id, "meta": meta, "buildings": buildings,
            "terrain": terrain, "districts": districts, "legacy": legacy, "dir": d}


# ---------------------------------------------------------------- 다각형 기하
def poly_area(pts):
    """shoelace 면적(부호 없음, m²). pts=[[x,z],...]"""
    a = np.asarray(pts, dtype=float)
    if len(a) < 3:
        return 0.0
    x, z = a[:, 0], a[:, 1]
    return abs(float(np.dot(x, np.roll(z, -1)) - np.dot(z, np.roll(x, -1)))) * 0.5


def poly_perimeter(pts):
    """폐다각형 둘레(m)."""
    a = np.asarray(pts, dtype=float)
    if len(a) < 2:
        return 0.0
    d = np.roll(a, -1, axis=0) - a
    return float(np.sum(np.hypot(d[:, 0], d[:, 1])))


def poly_centroid(pts):
    """면적 가중 중심(면적 0 이면 정점 평균)."""
    a = np.asarray(pts, dtype=float)
    if len(a) < 3:
        return float(a[:, 0].mean()), float(a[:, 1].mean())
    x, z = a[:, 0], a[:, 1]
    x1, z1 = np.roll(x, -1), np.roll(z, -1)
    cr = x * z1 - x1 * z
    A = cr.sum() * 0.5
    if abs(A) < 1e-9:
        return float(x.mean()), float(z.mean())
    return float(((x + x1) * cr).sum() / (6 * A)), float(((z + z1) * cr).sum() / (6 * A))


def point_in_poly(px, pz, pts):
    """ray casting 점-다각형 포함 판정 (스칼라)."""
    a = np.asarray(pts, dtype=float)
    x, z = a[:, 0], a[:, 1]
    x1, z1 = np.roll(x, -1), np.roll(z, -1)
    cond = (z > pz) != (z1 > pz)
    with np.errstate(divide="ignore", invalid="ignore"):
        xi = np.where(cond, (x1 - x) * (pz - z) / np.where(z1 == z, 1e-12, z1 - z) + x, np.inf)
    return bool(np.count_nonzero(cond & (px < xi)) % 2)


def points_in_poly(px, pz, pts):
    """ray casting 벡터화판. px,pz 는 같은 shape 배열 -> bool 배열."""
    a = np.asarray(pts, dtype=float)
    if len(a) < 3:
        return np.zeros(np.shape(px), dtype=bool)
    px = np.asarray(px, dtype=float)
    pz = np.asarray(pz, dtype=float)
    inside = np.zeros(px.shape, dtype=bool)
    x, z = a[:, 0], a[:, 1]
    x1, z1 = np.roll(x, -1), np.roll(z, -1)
    for k in range(len(a)):
        z0k, z1k = z[k], z1[k]
        if z0k == z1k:
            continue
        cond = (z0k > pz) != (z1k > pz)
        if not cond.any():
            continue
        xi = (x1[k] - x[k]) * (pz - z0k) / (z1k - z0k) + x[k]
        inside ^= cond & (px < xi)
    return inside


def points_in_rings(px, pz, rings):
    """멀티폴리곤(외곽링 목록) 포함 판정 — 어느 한 링에라도 들면 True."""
    out = np.zeros(np.shape(px), dtype=bool)
    for r in rings:
        out |= points_in_poly(px, pz, r)
    return out


def rings_bbox(rings):
    xs = [p[0] for r in rings for p in r]
    zs = [p[1] for r in rings for p in r]
    return min(xs), min(zs), max(xs), max(zs)


# ---------------------------------------------------------------- 래스터화
def rasterize_buildings(buildings, x_min, z_min, nx, nz, dxg, key="height"):
    """건물 목록 -> 옥상고도 래스터 H[nz,nx] (m).

    geometries.gangnam_block() 의 방식을 정밀화한 것:
    bbox 채우기 대신 **각 발자국 다각형을 정확히 스캔변환**하고, 겹치면 max 를 취한다.
    행 인덱스 j 는 z 증가(북->남), 열 인덱스 i 는 x 증가(서->동) 방향이다.
    셀 중심 좌표: x = x_min+(i+0.5)*dxg, z = z_min+(j+0.5)*dxg

    반환: (H, occ)  occ 는 건물이 점유한 셀 bool 래스터.
    """
    H = np.zeros((nz, nx), dtype=np.float32)
    occ = np.zeros((nz, nx), dtype=bool)
    for b in buildings:
        fp = b.get("footprint") or []
        if len(fp) < 3:
            continue
        top = float(b.get(key) or 0.0)
        a = np.asarray(fp, dtype=float)
        i0 = int(math.floor((a[:, 0].min() - x_min) / dxg))
        i1 = int(math.ceil((a[:, 0].max() - x_min) / dxg))
        j0 = int(math.floor((a[:, 1].min() - z_min) / dxg))
        j1 = int(math.ceil((a[:, 1].max() - z_min) / dxg))
        i0, i1 = max(0, i0), min(nx, i1 + 1)
        j0, j1 = max(0, j0), min(nz, j1 + 1)
        if i1 <= i0 or j1 <= j0:
            continue
        xs = x_min + (np.arange(i0, i1) + 0.5) * dxg
        zs = z_min + (np.arange(j0, j1) + 0.5) * dxg
        X, Z = np.meshgrid(xs, zs)
        m = points_in_poly(X, Z, a)
        if not m.any():
            # 셀보다 작은 건물: 중심 셀 하나에 찍어 손실을 막는다
            cx, cz = poly_centroid(a)
            ci = int((cx - x_min) / dxg)
            cj = int((cz - z_min) / dxg)
            if 0 <= ci < nx and 0 <= cj < nz:
                H[cj, ci] = max(H[cj, ci], top)
                occ[cj, ci] = True
            continue
        sub = H[j0:j1, i0:i1]
        np.maximum(sub, np.where(m, top, 0.0).astype(np.float32), out=sub)
        occ[j0:j1, i0:i1] |= m
    return H, occ


def sample_terrain(terrain, x, z):
    """terrain.json 격자에서 (x,z) 고도 bilinear 샘플. 배열 입력 허용."""
    if not terrain:
        return np.zeros(np.shape(x), dtype=float)
    nx, nz = int(terrain["nx"]), int(terrain["nz"])
    Hm = np.asarray(terrain["heights"], dtype=float).reshape(nz, nx)
    x0, x1 = float(terrain["minX"]), float(terrain["maxX"])
    z0, z1 = float(terrain["minZ"]), float(terrain["maxZ"])
    fx = np.clip((np.asarray(x, dtype=float) - x0) / (x1 - x0) * (nx - 1), 0, nx - 1.001)
    fz = np.clip((np.asarray(z, dtype=float) - z0) / (z1 - z0) * (nz - 1), 0, nz - 1.001)
    i = fx.astype(int) if np.ndim(fx) else int(fx)
    j = fz.astype(int) if np.ndim(fz) else int(fz)
    tx, tz = fx - i, fz - j
    a = Hm[j, i] * (1 - tx) + Hm[j, i + 1] * tx
    b = Hm[j + 1, i] * (1 - tx) + Hm[j + 1, i + 1] * tx
    return a * (1 - tz) + b * tz


# ---------------------------------------------------------------- 형태계수 (Macdonald)
# Macdonald, R.W., Griffiths, R.F., Hall, D.J. (1998)
#   "An improved method for the estimation of surface roughness of obstacle arrays"
#   Atmospheric Environment 32(11), 1857-1864. doi:10.1016/S1352-2310(97)00403-2
# 원논문 식 (23)/(26):
#   zd/H = 1 + A^(-lambda_p) * (lambda_p - 1)
#   z0/H = (1 - zd/H) * exp{ -[ 0.5 * beta * (Cd/kappa^2) * (1 - zd/H) * lambda_f ]^(-0.5) }
# 상수: A=4.43, beta=1.0 은 Hall et al.(1996) 풍동 **엇갈림(staggered) 배열** 적합값,
#       Cd=1.2 (건물 항력계수), kappa=0.4 (von Karman).
# 검증 출처(웹): Kent et al., "Aerodynamic roughness parameters in cities: inclusion of
#   vegetation", J. Wind Eng. Ind. Aerodyn. 169 (2017) — 위 상수·형태를 그대로 재수록.
#   (A=4.43, beta=1.0 "empirical constants for staggered arrays fit to the wind tunnel
#    data of Hall et al. (1996)", C_Db=1.2, kappa=0.4)
MAC_A, MAC_BETA, MAC_CD, MAC_KAPPA = 4.43, 1.0, 1.2, 0.4


def macdonald_zd_over_h(lambda_p, A=MAC_A):
    """zd/H (무차원). lambda_p 0->0, 1->1 로 단조."""
    lp = np.clip(np.asarray(lambda_p, dtype=float), 0.0, 1.0)
    return 1.0 + np.power(A, -lp) * (lp - 1.0)


def macdonald_z0_over_h(lambda_p, lambda_f, A=MAC_A, beta=MAC_BETA,
                        Cd=MAC_CD, kappa=MAC_KAPPA):
    """z0/H (무차원). lambda_f<=0 또는 zd/H>=1 이면 0."""
    zdh = macdonald_zd_over_h(lambda_p, A)
    one = 1.0 - zdh
    lf = np.asarray(lambda_f, dtype=float)
    inner = 0.5 * beta * (Cd / kappa ** 2) * one * lf
    ok = (inner > 1e-12) & (one > 1e-12)
    out = np.zeros(np.broadcast(zdh, lf).shape, dtype=float)
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        val = one * np.exp(-np.power(np.where(ok, inner, 1.0), -0.5))
    return np.where(ok, val, out)


# ---------------------------------------------------------------- EPA AQI 정규화
# 구현은 저장소 루트 aqi.py 한 곳에만 둔다(단일 진실원천).
# 이전에는 이 파일이 독자 구현을 갖고 있었고, EPA 절단(truncation) 누락 + SO2 표가
# 304 ppb 에서 끊긴 탓에 같은 자치구가 웹 데이터와 연구 데이터셋에서 서로 다른 AQI 를
# 갖는 문제가 있었다(강동구 43 vs 42.6 등). 이제 aqi.py 를 그대로 재수출한다.
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
import aqi as _aqi                                          # noqa: E402

AQI_BREAKPOINTS = _aqi.AQI_BREAKPOINTS
O3_1H_BREAKPOINTS = _aqi.O3_1H_BREAKPOINTS
GRADES = _aqi.GRADES
aqi_from = _aqi.aqi_from                 # 농도 -> EPA AQI 정수(0..500)
grade_from_aqi = _aqi.grade_from_aqi     # AQI -> (order 0..3, 한글, 영문)


def aqi_overall(rec):
    """district 레코드 -> 부지수 최댓값 AQI. 하나도 없으면 None.

    주의: breakpoint 원표는 24h/8h/1h 평균 기준이다. 본 데이터셋은 서울(실시간 1시간)과
    뉴욕(연평균/계절평균)을 **같은 색스케일로 비교**하기 위한 정규화 용도로만 쓴다.
    평균화 시간이 다르므로 도시 간 절대 비교는 참고용이다(README 한계 항목 참조).
    """
    return _aqi.overall_aqi(rec)[0]


def normalize_district(rec):
    """districts.json 레코드를 계약4 단위(ppb/ug/m3/ppm)로 정규화한 사본 반환.

    신규 포맷(계약4: aqi/measure 키 보유)은 이미 ppb 이므로 그대로 두고,
    레거시 서울 포맷(o3/no2/so2 가 ppm, aqi·measure 없음)만 x1000 하여 ppb 로 맞춘다.
    → districts.json 생성 측은 계약4대로 aqi·measure 키를 **반드시** 포함해야 한다
      (없으면 이미 ppb 인 값에 x1000 이 한 번 더 걸린다).
    """
    r = dict(rec)
    legacy = "aqi" not in rec and "measure" not in rec
    if legacy:
        for k in ("o3", "no2", "so2"):
            v = r.get(k)
            if v is not None:
                r[k] = float(v) * 1000.0
    if r.get("aqi") is None:
        r["aqi"] = aqi_overall(r)
    return r


def jdump(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
