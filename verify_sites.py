"""
수집 결과 무결성 검증(계약 2~5). 읽기 전용 — 어떤 파일도 수정하지 않는다.

  python verify_sites.py
종료코드 0=전체 통과, 1=실패 항목 있음.
"""

import json
import os
import sys

import numpy as np
from PIL import Image

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "web", "data")

FAILS = []
NOTES = []


def chk(cond, label, detail=""):
    tag = "OK  " if cond else "FAIL"
    if not cond:
        FAILS.append(f"{label} {detail}")
    print(f"  {tag} {label}" + (f"  {detail}" if detail else ""))
    return cond


def load(sid, name):
    with open(os.path.join(DATA, sid, name), encoding="utf-8") as f:
        return json.load(f)


def fsize(sid, name):
    p = os.path.join(DATA, sid, name)
    return os.path.getsize(p) if os.path.exists(p) else -1


def human(n):
    for u in ("B", "KB", "MB"):
        if n < 1024 or u == "MB":
            return f"{n:.1f}{u}" if u != "B" else f"{n}B"
        n /= 1024.0


# ---------------------------------------------------------------- sites.json (계약 2)
def verify_sites_index():
    print("\n[sites.json] 계약 2")
    idx = json.load(open(os.path.join(DATA, "sites.json"), encoding="utf-8"))
    chk(isinstance(idx, list) and len(idx) == 2, "사이트 2개", f"n={len(idx)}")
    ids = [s.get("id") for s in idx]
    chk(ids == ["seoul_gangnam", "nyc_bronx"], "site_id 정확", str(ids))
    req = ("id", "label", "labelEn", "flag", "center", "radius_m", "airLabel",
           "airUnitName", "airMeasure", "buildingTitle", "landmarks", "windSource")
    for s in idx:
        miss = [k for k in req if k not in s]
        chk(not miss, f"{s['id']} 필수키", f"결측={miss}")
        lms = s["landmarks"]
        chk(4 <= len(lms) <= 6, f"{s['id']} 랜드마크 4~6개", f"n={len(lms)}")
        bad = [l["name"] for l in lms
               if l.get("distM", 0) > s["radius_m"] and not l.get("outside")]
        chk(not bad, f"{s['id']} outside 플래그 정합", f"누락={bad}")
        inside = [l["name"] for l in lms if not l.get("outside")]
        NOTES.append(f"{s['id']}: 반경내 랜드마크 {len(inside)}/{len(lms)}")
    return idx


# ---------------------------------------------------------------- buildings.json (계약 3)
def verify_buildings(sid, radius, expect_ft_converted):
    print(f"\n[{sid}/buildings.json] 계약 3  ({human(fsize(sid,'buildings.json'))})")
    b = load(sid, "buildings.json")
    chk(len(b) > 0, "건물 존재", f"n={len(b)}")

    h = np.array([x["height"] for x in b], dtype=float)
    mh = np.array([x["minHeight"] for x in b], dtype=float)
    be = np.array([x["baseElevation"] for x in b], dtype=float)
    chk(np.isfinite(h).all() and np.isfinite(mh).all() and np.isfinite(be).all(),
        "height/minHeight/baseElevation NaN 없음")
    chk((h > 0).all(), "height 전부 양수", f"min={h.min():.2f}")

    keys = ("footprint", "height", "minHeight", "name", "type", "levels", "baseElevation")
    miss = {k for x in b for k in keys if k not in x}
    chk(not miss, "계약 3 필수 필드", f"결측={sorted(miss)}")

    xs = np.array([p[0] for x in b for p in x["footprint"]], dtype=float)
    zs = np.array([p[1] for x in b for p in x["footprint"]], dtype=float)
    chk(np.isfinite(xs).all() and np.isfinite(zs).all(), "footprint 좌표 NaN 없음")
    lim = radius * 1.15
    inside = float(np.mean((np.abs(xs) <= lim) & (np.abs(zs) <= lim)))
    chk(inside > 0.99, f"footprint 좌표 ±{radius}m 근방",
        f"범위내 {inside*100:.2f}%  x[{xs.min():.0f},{xs.max():.0f}] z[{zs.min():.0f},{zs.max():.0f}]")
    ring3 = all(len(x["footprint"]) >= 3 for x in b)
    chk(ring3, "모든 링 3점 이상")

    if expect_ft_converted:
        # 피트->미터 변환 누락 시 최대 높이가 200m 근방으로 튄다
        chk(h.max() < 120, "피트→미터 변환됨(max<120m)", f"max={h.max():.2f}m")
        chk(7.0 < np.median(h) < 11.0, "중앙값 8.5m 근방", f"median={np.median(h):.2f}m")

    stat = {"n": len(b), "min": h.min(), "p25": np.percentile(h, 25),
            "median": np.median(h), "mean": h.mean(), "p75": np.percentile(h, 75),
            "p95": np.percentile(h, 95), "p99": np.percentile(h, 99), "max": h.max(),
            "base_min": be.min(), "base_max": be.max()}
    print(f"       높이 median={stat['median']:.2f} mean={stat['mean']:.2f} "
          f"max={stat['max']:.2f} / baseElevation [{be.min():.2f}, {be.max():.2f}]")
    return stat


# ---------------------------------------------------------------- terrain.json
def verify_terrain(sid):
    print(f"\n[{sid}/terrain.json]  ({human(fsize(sid,'terrain.json'))})")
    t = load(sid, "terrain.json")
    nx, nz = t["nx"], t["nz"]
    hs = np.array(t["heights"], dtype=float)
    chk(len(hs) == nx * nz, "heights 길이 = nx*nz", f"{len(hs)} vs {nx}x{nz}={nx*nz}")
    chk(np.isfinite(hs).all(), "heights NaN 없음")
    chk(abs(hs.min()) < 1e-6, "최소값 0 (정규화됨)", f"min={hs.min()}")
    chk(t["minX"] < t["maxX"] and t["minZ"] < t["maxZ"], "격자 범위 유효",
        f"x[{t['minX']:.0f},{t['maxX']:.0f}] z[{t['minZ']:.0f},{t['maxZ']:.0f}]")
    print(f"       기복 {hs.min():.2f}~{hs.max():.2f}m (nx={nx}, nz={nz})")
    return {"nx": nx, "nz": nz, "relief": hs.max()}


# ---------------------------------------------------------------- districts.json (계약 4)
def verify_districts(sid, expect_n, measure, ppb_check):
    print(f"\n[{sid}/districts.json] 계약 4  ({human(fsize(sid,'districts.json'))})")
    d = load(sid, "districts.json")
    chk(len(d) == expect_n, f"{expect_n}개 행정단위", f"n={len(d)}")
    keys = ("name", "nameEn", "rings", "centroid", "aqi", "grade", "gradeOrder",
            "cai", "pm10", "pm25", "o3", "no2", "so2", "co", "crst", "time",
            "source", "measure", "extra")
    miss = {k for x in d for k in keys if k not in x}
    chk(not miss, "계약 4 필수 필드", f"결측={sorted(miss)}")
    chk(all(x["measure"] == measure for x in d), f"measure='{measure}'")
    chk(all(x["aqi"] is not None for x in d), "aqi 전부 채워짐",
        f"결측={sum(1 for x in d if x['aqi'] is None)}")
    aq = [x["aqi"] for x in d if x["aqi"] is not None]
    chk(all(0 <= a <= 500 for a in aq), "aqi 0..500 범위", f"[{min(aq)}, {max(aq)}]")
    chk(all(x["gradeOrder"] in (0, 1, 2, 3) for x in d), "gradeOrder 0..3")
    xs = [p[0] for x in d for r in x["rings"] for p in r]
    zs = [p[1] for x in d for r in x["rings"] for p in r]
    chk(len(xs) > 0 and all(np.isfinite(xs)) and all(np.isfinite(zs)), "rings 좌표 유효")
    chk(all(len(r) >= 3 for x in d for r in x["rings"]), "모든 rings 링 3점 이상")
    print(f"       rings 범위 x[{min(xs):.0f},{max(xs):.0f}]m z[{min(zs):.0f},{max(zs):.0f}]m "
          f"({len(xs)}점)")
    print(f"       AQI [{min(aq)}, {max(aq)}]  time={d[0]['time']}")

    # 단위 검증: o3/no2 가 ppb 스케일인지(ppm 이면 0.0x 수준이 된다)
    for k in ("o3", "no2"):
        v = [x[k] for x in d if x[k] is not None]
        if not v:
            print(f"       {k}: 전부 null(사이트 미지원)")
            continue
        if ppb_check:
            chk(min(v) > 1.0, f"{k} 단위 ppb", f"[{min(v):.2f}, {max(v):.2f}]")
        else:
            print(f"       {k} [{min(v):.2f}, {max(v):.2f}]")
    for k in ("pm10", "pm25", "so2", "co"):
        v = [x[k] for x in d if x[k] is not None]
        print(f"       {k}: {len(v)}/{len(d)}개 값" +
              (f" [{min(v):.2f}, {max(v):.2f}]" if v else " (전부 null)"))
    return {"n": len(d), "aqi_min": min(aq), "aqi_max": max(aq)}


# ---------------------------------------------------------------- satellite
def verify_satellite(sid, bbox):
    print(f"\n[{sid}/satellite.*]  jpg={human(fsize(sid,'satellite.jpg'))} "
          f"json={fsize(sid,'satellite.json')}B")
    p = os.path.join(DATA, sid, "satellite.jpg")
    try:
        im = Image.open(p)
        im.load()
        chk(True, "satellite.jpg 열림", f"{im.size[0]}x{im.size[1]} {im.mode}")
        arr = np.asarray(im.convert("L"), dtype=np.float64)
        chk(arr.std() > 5.0, "위성 이미지 비어있지 않음(표준편차)", f"std={arr.std():.1f}")
    except Exception as ex:
        chk(False, "satellite.jpg 열림", str(ex))
        return None
    sb = load(sid, "satellite.json")
    chk(set(sb) == {"west", "east", "south", "north"}, "satellite.json 키", str(sorted(sb)))
    chk(sb["west"] < sb["east"] and sb["south"] < sb["north"], "bounds 방향 유효")
    # 위성 bounds 는 타일 경계 정렬이라 건물 bbox 를 포함해야 한다
    chk(sb["west"] <= bbox["west"] and sb["east"] >= bbox["east"] and
        sb["south"] <= bbox["south"] and sb["north"] >= bbox["north"],
        "satBounds 가 건물 bbox 를 포함")
    print(f"       W{sb['west']:.5f} E{sb['east']:.5f} S{sb['south']:.5f} N{sb['north']:.5f}")
    return im.size


# ---------------------------------------------------------------- meta.json (계약 5)
def verify_meta(sid, expect_wind):
    print(f"\n[{sid}/meta.json] 계약 5  ({fsize(sid,'meta.json')}B)")
    m = load(sid, "meta.json")
    chk(set(m) == {"site", "building", "air", "wind"}, "최상위 키", str(sorted(m)))
    chk(set(m["site"]) == {"id", "label", "labelEn", "flag"}, "site 키")
    chk(m["site"]["id"] == sid, "site.id 일치", m["site"]["id"])
    bkeys = {"center", "radius_m", "bbox", "satBounds", "buildingCount"}
    chk(set(m["building"]) == bkeys, "building 키", str(sorted(m["building"])))
    chk(set(m["building"]["bbox"]) == {"south", "west", "north", "east"}, "bbox 키")
    akeys = {"center", "unitCount", "districtCount", "measuredAt", "source", "measure"}
    chk(set(m["air"]) == akeys, "air 키", str(sorted(m["air"])))
    chk(m["air"]["districtCount"] == m["air"]["unitCount"],
        "districtCount == unitCount (하위호환)", str(m["air"]["districtCount"]))
    if expect_wind:
        w = m["wind"]
        chk(isinstance(w, dict), "wind 채워짐", str(w))
        if isinstance(w, dict):
            chk(w.get("dirDeg") is not None and w.get("speedMs") is not None,
                "wind dirDeg/speedMs 실측", f"{w.get('dirDeg')}deg {w.get('speedMs')}m/s")
            chk(w.get("source") == "NWS" and w.get("station"), "wind 출처 NWS",
                f"{w.get('station')} @ {w.get('time')}")
    else:
        chk(m["wind"] is None, "wind = null (대응 소스 없음)")
    return m


# ---------------------------------------------------------------- 실행
def main():
    idx = verify_sites_index()
    by_id = {s["id"]: s for s in idx}
    stats = {}

    print("\n" + "=" * 66)
    print("서울 강남역 (seoul_gangnam)")
    print("=" * 66)
    ms = verify_meta("seoul_gangnam", expect_wind=False)
    stats["seoul"] = verify_buildings("seoul_gangnam", by_id["seoul_gangnam"]["radius_m"],
                                      expect_ft_converted=False)
    verify_terrain("seoul_gangnam")
    verify_districts("seoul_gangnam", 25, "realtime", ppb_check=True)
    verify_satellite("seoul_gangnam", ms["building"]["bbox"])

    print("\n" + "=" * 66)
    print("뉴욕 브롱크스 (nyc_bronx)")
    print("=" * 66)
    mn = verify_meta("nyc_bronx", expect_wind=True)
    c = mn["building"]["center"]
    chk(40.83 < c["lat"] < 40.86 and -73.89 < c["lon"] < -73.84,
        "meta 중심이 브롱크스 좌표", f"{c['lat']}, {c['lon']}")
    stats["nyc"] = verify_buildings("nyc_bronx", by_id["nyc_bronx"]["radius_m"],
                                    expect_ft_converted=True)
    verify_terrain("nyc_bronx")
    verify_districts("nyc_bronx", 12, "annual_mean", ppb_check=True)
    verify_satellite("nyc_bronx", mn["building"]["bbox"])

    # ------------------------------------------------ 건물 높이 비교표(논문용)
    print("\n" + "=" * 66)
    print("건물 높이 분포 비교 (단위: m)")
    print("=" * 66)
    rows = [("건물 수", "n", "{:,.0f}"), ("최소", "min", "{:.2f}"),
            ("25 백분위", "p25", "{:.2f}"), ("중앙값", "median", "{:.2f}"),
            ("평균", "mean", "{:.2f}"), ("75 백분위", "p75", "{:.2f}"),
            ("95 백분위", "p95", "{:.2f}"), ("99 백분위", "p99", "{:.2f}"),
            ("최대", "max", "{:.2f}")]
    print(f"  {'항목':<12s}{'서울 강남역':>16s}{'뉴욕 브롱크스':>16s}")
    print("  " + "-" * 44)
    for label, key, fmt in rows:
        a = fmt.format(stats["seoul"][key])
        b = fmt.format(stats["nyc"][key])
        print(f"  {label:<12s}{a:>16s}{b:>16s}")

    print("\n" + "=" * 66)
    for n in NOTES:
        print("  · " + n)
    if FAILS:
        print(f"\n  실패 {len(FAILS)}건:")
        for f in FAILS:
            print("   - " + f)
        return 1
    print("\n  전체 검증 통과")
    return 0


if __name__ == "__main__":
    sys.exit(main())
