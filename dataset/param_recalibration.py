#!/usr/bin/env python3
"""h₀ × C 결합 재보정 — 표적은 **부호역전**.

문제
----
진단모델은 두 개의 높이/거리 스케일 상수를 쓴다.

    감속:  Shelter = max(0,(L_w−d)/L_w) · min(1, Δh/h₀),  L_w = k_w·Δh
           Stag    = max(0,(L_s−d)/L_s) · min(1, Δh/h₀),  L_s = k_s·Δh
    가속:  Conf    = (1 − latL/C) + (1 − latR/C),   latL,latR = 측면 첫 차폐거리(상한 C)

h₀=110 m 은 저층도시에서 감속항을 죽이고(min(1,8/110)=0.073), C=75 m 는 저층고밀
도시에서 **거의 모든 셀이 협착 조건을 만족**하게 만들어 밀도가 높을수록 가속이
커지는 비물리적 거동을 낳는다. 그 결과가 부호역전이다:

    corr(λp, ventilation_index) = 강남 +0.686 / 브롱크스 +0.866   (물리적으로 음이어야 함)

선행 단계에서 h₀ 단독 재보정으로는 이 부호를 못 뒤집는다는 것이 확인됐다
(h₀=1.80·Δh̄ 에서도 +0.498/+0.375, h₀→0 에서도 +0.171/+0.095).
이 스크립트는 **C 를 함께 움직이는 2차원 탐색**으로 부호역전이 해소 가능한지,
그리고 해소가 CFD 정합도를 얼마나 대가로 요구하는지를 정량화한다.

두 목적함수는 절대 하나로 합치지 않는다
--------------------------------------
 (가) CFD 정합도 — 자체 2D CFD 기준장 대비 pearson 등. 논문 기존 5형상 재현이 가드.
 (나) 부호 정합성 — corr(λp, ventilation_index) < 0. **CFD 와 완전히 독립인
      물리 제약**이다. morphology 파이프라인(반경 1300 m, 4 m 라스터 650², 8방위,
      slice 2 m, 100 m 셀 집계)과 동일 절차로 계산한다.
합쳐서 스칼라 하나로 만들면 "어느 쪽을 얼마나 포기했는지"가 사라진다.

핵심 최적화 — Conf 의 C-성분분해
--------------------------------
Shelter/Stag 가 h₀ 에 대해 성분분해되는 것(선행 h0_recalibration.py)과 **같은 방식으로
Conf 도 C 에 대해 성분분해된다**. 측면 마칭은 d = lat_step, 2·lat_step, … ≤ C 를 훑어
첫 차폐를 찾으므로, 상한을 C_MAX(=400 m)로 한 번만 마칭해 첫 차폐거리 lat★ 를 캐시하면
임의의 C ≤ C_MAX 에 대해

    latL(C) = min(lat★, C)          (미차폐면 lat★=∞ → latL=C)

가 **정확히** 성립한다. 즉 (h₀, C) 2차원 격자 전체가 마칭 1회 + 순수 numpy 연산으로
재구성된다. verify_decomposition() 이 이 동치를 DM.speedup_field 와 대조해 실측한다
(측정 결과 최대 절대오차 0.00e+00).

읽기 전용 원칙
-------------
research/validation/ 과 paper/ 는 한 바이트도 건드리지 않는다. CFD 기준장은
dataset/out/cfd_pairs_fields.npz + 선행 단계의 스크래치 캐시를 재사용하며 **재계산하지
않는다**. diagnostic_model.P 는 사본으로만 쓴다. 형상빌더·지표·형태지표 계산은
export_cfd_pairs.py / build_morphology.py / h0_recalibration.py 에서 import 해 재사용한다.

산출물
------
    dataset/out/param_sweep.csv        2D 스윕 전수(규칙 조합 × 지표)
    dataset/out/param_candidates.json  후보 정밀평가 · 파레토 · 스케일점검 · 메타
    dataset/out/summary_param.md       한국어 리포트

실행:
    .venv/bin/python dataset/param_recalibration.py
    .venv/bin/python dataset/param_recalibration.py --quick   # 보조창·정밀평가 축소
"""
import argparse
import csv
import hashlib
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "research", "validation"))

import export_cfd_pairs as EX        # noqa: E402  형상빌더·CFD·지표 (재사용, 수정금지)
import diagnostic_model as DM        # noqa: E402  진단모델 (읽기전용)
import h0_recalibration as H0        # noqa: E402  선행 단계 성분분해 (읽기전용 재사용)
import common as CM                  # noqa: E402  사이트 로더·래스터화
import build_morphology as BM        # noqa: E402  morphology 파이프라인 (읽기전용 재사용)

OUT_DIR = os.path.join(ROOT, "dataset", "out")
RESULTS_JSON = os.path.join(ROOT, "research", "validation", "results.json")
SCRATCH = os.environ.get(
    "H0_SCRATCH",
    "/private/tmp/claude-501/-Users-k1-Documents-Vision-vision2026--------city3DMap/"
    "98c86076-cdda-4485-a8c5-899ea9bb8ad5/scratchpad")

WIND = 270.0
SLICES = [2.0, 10.0, 30.0]           # CFD 창 슬라이스 (npz 에 있는 것)
SYNTH = ["single", "aligned", "staggered", "canyon"]
CITIES = ["gangnam", "bronx"]
SITE_OF = {"gangnam": "seoul_gangnam", "bronx": "nyc_bronx"}

# 논문에 실린 기존 5형상 baseline pearson  [F8]
PAPER_R = dict(single=0.3319, aligned=0.2422, staggered=0.2001,
               canyon=0.7614, gangnam=0.2721)
GUARD_DR = -0.02                     # 하드 제약 1
GUARD_COMBOS = [("single", 2.0, "bbox"), ("aligned", 2.0, "bbox"),
                ("staggered", 2.0, "bbox"), ("canyon", 2.0, "bbox"),
                ("gangnam", 2.0, "bbox")]
GUARD_TAGS = [f"{a}|h{b:g}|{c}" for a, b, c in GUARD_COMBOS]
POLY_TAGS = ["gangnam|h2|poly", "bronx|h2|poly"]     # 실도시 목적함수

C_MAX = 400.0        # 측면 마칭 상한(성분분해 유효 상한). C 후보는 전부 이 이하.
C_FLOOR = 9.0        # = lat_step. 이보다 작으면 마칭이 한 발도 못 딛어 Conf ≡ 0 으로 퇴화.
C_APP_MIN = 27.0     # 앱 이식 하한(= lat_step × 3표본). 이 아래는 latL/latR 이 계조를 잃는다.
# 부호 제약의 '실질' 문턱. corr < 0 만 요구하면 −0.0004 같은 값도 통과하는데, 그건
# 부호가 뒤집힌 게 아니라 상관이 사라진 것이다. 여유를 둔 판정을 병기한다.
SIGN_STRICT = -0.10

# morphology 창 (부호 목적함수) — build_morphology.py 와 동일 조건
MORPH_R = 1300.0     # 반경 (m) → 도메인 2600 m
MORPH_GRID = 100.0   # 셀 (m)
MORPH_RASTER = 4.0   # 라스터 (m)
MORPH_SLICE = 2.0
MORPH_DIRS = BM.DIRS  # 8방위

P0 = {k: DM.P[k] for k in ("a_ch", "a_wk", "a_st", "a_rf")}      # 논문 계수(동결)


# ============================================================================
# 1. (h₀, C) 동시 무관 성분분해 — CFD 창
# ============================================================================
def _march_lat_first(H, dx, X, Y, ex, ey, step, blk, c_max=C_MAX):
    """측면 첫 차폐거리 lat★ (미차폐 = +inf). C 상한을 걸지 않고 한 번만 마칭한다.

    DM.speedup_field 의 측면 루프는 `d = lat_step; while d <= C` 이므로 상한만 다르다.
    따라서 임의의 C ≤ c_max 에 대해 latL(C) = min(lat★, C) 가 정확히 성립한다
    (lat★ > C 이면 그 C 에서는 미차폐이므로 latL = C, lat★ ≤ C 이면 그대로 lat★).
    """
    lat = np.full(X.shape, np.inf)
    found = np.zeros(X.shape, dtype=bool)
    d = step
    while d <= c_max:
        h = EX.sample_bilinear(H, dx, X + ex * d, Y + ey * d)
        hit = (~found) & (h > blk)
        if hit.any():
            lat[hit] = d
            found |= hit
        d += step
    return lat


def decompose(H, dx, wind_dir=WIND, slice_h=2.0, p=DM.P, c_max=C_MAX):
    """진단모델을 h₀·C 양쪽에 무관한 성분으로 분해.

    h₀ 관련(shel_geom/shel_dh/stag_geom/stag_dh)은 선행 h0_recalibration.decompose 와
    동일하게 _march_first 를 재사용하고, C 관련만 latL★/latR★ 로 바꾼다.
    """
    ny, nx = H.shape
    ii, jj = np.meshgrid(np.arange(nx), np.arange(ny))
    X = (ii + 0.5) * dx
    Y = (jj + 0.5) * dx
    (wx, wy), (ux, uy), (px, py) = EX.wind_vectors(wind_dir)
    blk = slice_h + 4.0

    d_up, h_up = H0._march_first(H, dx, X, Y, ux, uy, p["L_up"], p["d_step"], blk)
    dh_w = h_up - slice_h
    Lw = p["k_w"] * dh_w
    with np.errstate(invalid="ignore", divide="ignore"):
        shel_geom = np.clip((Lw - d_up) / Lw, 0.0, None)
    shel_geom = np.nan_to_num(shel_geom, nan=0.0)
    shel_dh = np.nan_to_num(dh_w, nan=0.0)

    d_dn, h_dn = H0._march_first(H, dx, X, Y, wx, wy, p["L_dn"], p["d_step"], blk)
    dh_s = h_dn - slice_h
    Ls = p["k_s"] * dh_s
    with np.errstate(invalid="ignore", divide="ignore"):
        stag_geom = np.clip((Ls - d_dn) / Ls, 0.0, None)
    stag_geom = np.nan_to_num(stag_geom, nan=0.0)
    stag_dh = np.nan_to_num(dh_s, nan=0.0)

    latL = _march_lat_first(H, dx, X, Y, px, py, p["lat_step"], blk, c_max)
    latR = _march_lat_first(H, dx, X, Y, -px, -py, p["lat_step"], blk, c_max)

    here = EX.sample_bilinear(H, dx, X, Y)
    Roof = np.where((here > 6) & (here <= slice_h + 4) & ((slice_h - here) < p["r_h"]),
                    1 - (slice_h - here) / p["r_h"], 0.0)

    return dict(open=H <= slice_h, latL=latL, latR=latR, Roof=Roof,
                shel_geom=shel_geom, shel_dh=shel_dh,
                stag_geom=stag_geom, stag_dh=stag_dh)


def field_from(cp, h0, cdist, coef, p=DM.P):
    """성분 + (h₀, C) + 계수 → 진단 풍속비 격자. h0=None → min(1,Δh/h₀) ≡ 1(정규화 제거)."""
    if h0 is None:
        f_w = (cp["shel_dh"] > 0).astype(float)
        f_s = (cp["stag_dh"] > 0).astype(float)
    else:
        f_w = np.minimum(1.0, cp["shel_dh"] / h0)
        f_s = np.minimum(1.0, cp["stag_dh"] / h0)
    Sh = cp["shel_geom"] * f_w
    St = cp["stag_geom"] * f_s
    lL = np.minimum(cp["latL"], cdist)
    lR = np.minimum(cp["latR"], cdist)
    Conf = (1 - lL / cdist) + (1 - lR / cdist)
    S = (1 + coef["a_ch"] * Conf - coef["a_wk"] * Sh
         - coef["a_st"] * St + coef["a_rf"] * cp["Roof"])
    S = np.clip(S, p["S_min"], p["S_max"])
    out = np.full(S.shape, np.nan)
    out[cp["open"]] = S[cp["open"]]
    return out


def verify_decomposition(combos, probes=None):
    """성분 재구성 ≡ DM.speedup_field 인지 **여러 (h₀,C) 조합에서** 실측 대조.

    선행 단계는 C=75 고정에서만 확인했다. 이번엔 C 를 움직이므로 C < 75, C > 75,
    C=C_MAX 근방, h₀ 제거까지 포함해 확인해야 성분분해가 정당화된다.
    """
    probes = probes or [(110.0, 75.0), (110.0, 30.0), (13.5, 150.0),
                        (None, 45.0), (30.0, 20.0), (110.0, 395.0)]
    rep = []
    for (key, sh, raster), c in sorted(combos.items()):
        if sh != 2.0:
            continue
        for h0, cd in probes:
            p = dict(DM.P)
            # h0=None(정규화 제거)은 원 모델에 표현이 없다 → min(1,Δh/h₀)=1 이 되는
            # 극소값으로 대체해 동치를 확인한다(Δh>4 가 보장되므로 0/0 은 없다).
            p["h0"] = 1e-300 if h0 is None else h0
            p["C"] = cd
            S_ref = DM.speedup_field(c["H"], c["dx"], wind_dir_deg=WIND, slice_h=sh, p=p)
            S_new = field_from(c["comp"], h0, cd, P0)
            m = ~np.isnan(S_ref) & ~np.isnan(S_new)
            rep.append(dict(case=key, raster=raster, slice_h=sh,
                            h0=(None if h0 is None else float(h0)), C=float(cd),
                            max_abs_diff=float(np.max(np.abs(S_ref[m] - S_new[m]))),
                            nan_mismatch=int(np.sum(np.isnan(S_ref) != np.isnan(S_new))),
                            n=int(m.sum())))
    return rep


# ============================================================================
# 2. CFD 창 조합 로드 (기준장 재사용 — CFD 재계산 0회 목표)
# ============================================================================
def _href_of(H, slice_h, comp):
    dh = H[H > slice_h] - slice_h
    d = dict(mean=float(dh.mean()) if dh.size else 0.0,
             p95=float(np.percentile(dh, 95)) if dh.size else 0.0,
             max=float(dh.max()) if dh.size else 0.0,
             n_solid=int(dh.size))
    sd = comp["shel_dh"][comp["open"] & (comp["shel_geom"] > 0)]
    d["shel_dh_mean"] = float(sd.mean()) if sd.size else 0.0
    return d


def load_combos(use_poly=True, verbose=True):
    """(case, slice, raster) → CFD 기준장 + (h₀,C) 무관 성분.

    bbox 18조합은 dataset/out/cfd_pairs_fields.npz 를, poly 6조합은 선행 단계가 남긴
    스크래치 캐시(h0_poly_cfd.npz)를 재사용한다. 캐시가 없을 때만 CFD 를 푼다.
    """
    z = np.load(os.path.join(OUT_DIR, "cfd_pairs_fields.npz"))
    combos = {}
    n_new_cfd = 0

    def add(key, sh, raster, H, dx, S_cfd, src):
        cp = decompose(H, dx, WIND, sh)
        rv = EX.reference_validity(H, S_cfd, sh)
        href = _href_of(H, sh, cp)
        degen = href["n_solid"] == 0
        g = "퇴화" if degen else H0.grade_of(rv)
        combos[(key, sh, raster)] = dict(
            key=key, slice_h=sh, raster=raster, H=H, dx=dx, S_cfd=S_cfd, comp=cp,
            rv=rv, grade=g, w=(0.0 if degen else H0.GRADE_W.get(g, 0.0)),
            href=href, cfd_src=src)

    for key in SYNTH + CITIES:
        for sh in SLICES:
            tag = f"{key}|h{sh:g}|d270"
            add(key, sh, "bbox", z[f"{tag}|H"].astype(float),
                3.0 if key in SYNTH else 6.0, z[f"{tag}|S_cfd"].astype(float), "npz(재사용)")
    if verbose:
        print(f"[load] bbox {len(SYNTH+CITIES)*len(SLICES)}조합 npz 재사용 (CFD 0회)")

    if use_poly:
        cache = os.path.join(SCRATCH, "h0_poly_cfd.npz")
        have = {}
        if os.path.exists(cache):
            zz = np.load(cache)
            have = {k: zz[k] for k in zz.files}
            if verbose:
                print(f"[load] poly CFD 스크래치 캐시 {len(have)}건 재사용")
        new = dict(have)
        for key in CITIES:
            built = EX.build_case(key, quick=False, span=520.0, raster="poly")
            if built is None:
                print(f"[warn] {key} poly 빌드 실패 — 건너뜀")
                continue
            H, dx = built[0], built[1]
            for sh in SLICES:
                nm = f"{key}|h{sh:g}|poly|S_cfd"
                if nm in have:
                    S_cfd, src = have[nm].astype(float), "scratch-cache"
                else:
                    t0 = time.time()
                    S_cfd, steps = EX.run_cfd(H, dx, sh, WIND, quick=False)
                    new[nm] = S_cfd.astype(np.float32)
                    n_new_cfd += 1
                    src = f"CFD 신규({time.time()-t0:.1f}s)"
                    if verbose:
                        print(f"[cfd ] {key} poly h{sh:g}: {src}")
                add(key, sh, "poly", H.copy(), dx, S_cfd, src)
        if len(new) != len(have):
            os.makedirs(SCRATCH, exist_ok=True)
            np.savez_compressed(cache, **new)
    return combos, n_new_cfd


# ============================================================================
# 3. 지표
# ============================================================================
def light(S_cfd, S_dia, dead=EX.DEAD):
    """스캔용 경량 지표. 정의는 EX.metrics/EX.aux_metrics 와 동일(spearman 만 생략).

    [F5](c) — wake_recall 은 편향 산물이 될 수 있으므로 decel_precision·bias 를 항상 같이 낸다.
    """
    m = ~np.isnan(S_cfd) & ~np.isnan(S_dia)
    a, b = S_cfd[m], S_dia[m]
    nan = float("nan")
    if a.size < 3 or a.std() == 0 or b.std() == 0:
        return dict(pearson=nan, rmse=nan, bias=nan, wake_recall=nan,
                    decel_precision=nan, decel_f1=nan, diag_decel_frac=nan)
    sa = np.where(a > 1 + dead, 1, np.where(a < 1 - dead, -1, 0))
    sb = np.where(b > 1 + dead, 1, np.where(b < 1 - dead, -1, 0))
    da, db = sa == -1, sb == -1
    return dict(pearson=float(np.corrcoef(a, b)[0, 1]),
                rmse=float(np.sqrt(np.mean((a - b) ** 2))),
                bias=float(np.mean(b - a)),
                wake_recall=float(np.mean(db[da])) if da.sum() else nan,
                decel_precision=float(np.mean(da[db])) if db.sum() else nan,
                decel_f1=EX._f1(da, db),
                diag_decel_frac=float(np.mean(db)))


def full_metrics(S_cfd, S_dia):
    m = EX.metrics(S_cfd, S_dia)
    a = EX.aux_metrics(S_cfd, S_dia) or {}
    out = {k: m[k] for k in ["n", "pearson", "spearman", "rmse", "mae", "bias",
                             "fac2", "hit", "dir_agree", "wake_recall"]}
    out["dir_agree_uncond"] = a.get("dir_agree_uncond", float("nan"))
    out["decel_precision"] = a.get("decel_precision", float("nan"))
    out["decel_f1"] = a.get("decel_f1", float("nan"))
    out["active_frac"] = a.get("active_frac", float("nan"))
    cs = a.get("cell_share", {})
    out["cfd_decel_frac"] = cs.get("cfd", {}).get("decel", float("nan"))
    out["diag_decel_frac"] = cs.get("diag", {}).get("decel", float("nan"))
    return {k: H0._finite(v) if k != "n" else v for k, v in out.items()}


# ============================================================================
# 4. 부호 목적함수 — morphology 창 (CFD 와 완전 독립)
# ============================================================================
def _march_parts_morph(H, dx, dirx, diry, blk, slice_h, L, step, k_len):
    """BM._march 의 h₀-무관 성분판. 값 = geom · min(1, Δh/h₀) 이므로 geom 과 Δh 를 분리."""
    geom = np.zeros_like(H)
    dho = np.zeros_like(H)
    done = np.zeros(H.shape, dtype=bool)
    d = step
    while d <= L + 1e-9:
        h = BM._sample_off(H, dirx * d / dx, diry * d / dx)
        hit = (~done) & (h > blk)
        if hit.any():
            dh = h[hit] - np.float32(slice_h)
            Lw = np.float32(k_len) * dh
            geom[hit] = np.maximum(np.float32(0.0), (Lw - np.float32(d)) / Lw)
            dho[hit] = dh
            done |= hit
            if done.all():
                break
        d += step
    return geom, dho


def _lat_first_morph(H, dx, dirx, diry, blk, step, c_max=C_MAX):
    """BM._lateral 의 C-무관 성분판. 미차폐는 큰 상수(SENT)로 두고 나중에 min(·,C)."""
    sent = np.float32(1e9)
    lat = np.full(H.shape, sent, dtype=np.float32)
    done = np.zeros(H.shape, dtype=bool)
    d = step
    while d <= c_max + 1e-9:
        h = BM._sample_off(H, dirx * d / dx, diry * d / dx)
        hit = (~done) & (h > blk)
        if hit.any():
            lat[hit] = np.float32(d)
            done |= hit
            if done.all():
                break
        d += step
    return lat


def build_morph_window(site_id, radius=MORPH_R, grid_m=MORPH_GRID,
                       raster_target=MORPH_RASTER, slice_h=MORPH_SLICE, verbose=True):
    """build_morphology.build_site 와 **동일 절차**로 λp 와 풍속장 성분을 만든다.

    다른 점은 단 하나 — speedup_field_vec 를 (h₀,C) 무관 성분으로 분해해 캐시한다는 것.
    래스터화·셀집계·행렬 방향(+y=북 뒤집기)·8방위·slice 2 m 는 전부 원본과 같다.
    """
    t0 = time.time()
    site = CM.load_site(site_id)
    meta, blds = site["meta"], site["buildings"]
    ncell = int(math.ceil(2 * radius / grid_m))
    half = ncell * grid_m / 2.0
    sub = max(1, int(round(grid_m / raster_target)))
    rdx = grid_m / sub
    nx = nz = ncell * sub
    sel = []
    for b in blds:
        fp = b.get("footprint") or []
        if len(fp) < 3:
            continue
        cx, cz = CM.poly_centroid(fp)
        if abs(cx) <= half and abs(cz) <= half:
            sel.append(b)
    H, occ = CM.rasterize_buildings(sel, -half, -half, nx, nz, rdx)
    agg = BM.Agg(ncell, sub)
    lam_p = np.clip(agg.sum(occ) * rdx * rdx / (grid_m * grid_m), 0.0, 1.0)

    Hy = np.ascontiguousarray(H[::-1], dtype=np.float32)   # +y=북 행순서(원본과 동일)
    mask = Hy > slice_h
    here = BM._sample_off(Hy, 0.0, 0.0)
    gap = np.float32(slice_h) - here
    roof = np.where((here > 6) & (here <= slice_h + 4) & (gap < DM.P["r_h"]),
                    1 - gap / DM.P["r_h"], 0.0).astype(np.float32)
    blk = np.float32(slice_h + 4.0)
    comps = {}
    for d in MORPH_DIRS:
        r = math.radians(float(d))
        wx, wy = -math.sin(r), -math.cos(r)
        ux, uy = -wx, -wy
        px, py = -wy, wx
        sg, sdh = _march_parts_morph(Hy, rdx, ux, uy, blk, slice_h,
                                     DM.P["L_up"], DM.P["d_step"], DM.P["k_w"])
        tg, tdh = _march_parts_morph(Hy, rdx, wx, wy, blk, slice_h,
                                     DM.P["L_dn"], DM.P["d_step"], DM.P["k_s"])
        lL = _lat_first_morph(Hy, rdx, px, py, blk, DM.P["lat_step"])
        lR = _lat_first_morph(Hy, rdx, -px, -py, blk, DM.P["lat_step"])
        comps[d] = (sg, sdh, tg, tdh, lL, lR)
    dh = Hy[Hy > slice_h] - slice_h
    href = dict(mean=float(dh.mean()), p95=float(np.percentile(dh, 95)),
                max=float(dh.max()), n_solid=int(dh.size))
    if verbose:
        print(f"[morph] {site_id} R={radius:.0f}m {nx}×{nz}@{rdx:g}m cells={ncell}² "
              f"bld={len(sel)} Δh̄={href['mean']:.2f} ({time.time()-t0:.1f}s)")
    return dict(site=site_id, radius=radius, ncell=ncell, rdx=rdx, agg=agg,
                lam_p=lam_p, comps=comps, roof=roof, mask=mask, href=href,
                slice_h=slice_h, n_bld=len(sel))


def vent_field(mw, h0, cdist, coef=P0, p=DM.P):
    """8방위 평균 셀평균 풍속비 = ventilation_index (build_morphology 정의 그대로)."""
    acc = np.zeros((mw["ncell"], mw["ncell"]))
    sh = mw["slice_h"]
    for d in MORPH_DIRS:
        sg, sdh, tg, tdh, lL, lR = mw["comps"][d]
        if h0 is None:
            fw = (sdh > 0).astype(np.float32)
            fs = (tdh > 0).astype(np.float32)
        else:
            fw = np.minimum(np.float32(1.0), sdh / h0)
            fs = np.minimum(np.float32(1.0), tdh / h0)
        shel = sg * fw
        stag = tg * fs
        a = np.minimum(lL, np.float32(cdist))
        b = np.minimum(lR, np.float32(cdist))
        conf = (1 - a / cdist) + (1 - b / cdist)
        s = (1 + conf * coef["a_ch"] - shel * coef["a_wk"]
             - stag * coef["a_st"] + roof_term(mw, coef))
        S = np.clip(s, p["S_min"], p["S_max"]).astype(np.float32)
        S[mw["mask"]] = np.nan
        acc += BM.cell_stats(mw["agg"], S)[0][::-1]     # Sy(+y=북) → 원 행순서 복귀
    return acc / len(MORPH_DIRS)


def roof_term(mw, coef):
    return mw["roof"] * coef["a_rf"]


def sign_corr(mw, h0, cdist, coef=P0):
    """corr(λp, ventilation_index). 물리적으로 **음**이어야 한다(고밀 → 환기 나쁨)."""
    v = vent_field(mw, h0, cdist, coef).ravel()
    lp = mw["lam_p"].ravel()
    m = np.isfinite(v) & np.isfinite(lp)
    if m.sum() < 3 or np.std(v[m]) == 0:
        return float("nan"), float("nan"), int(m.sum())
    return (float(np.corrcoef(lp[m], v[m])[0, 1]), float(np.nanmean(v)), int(m.sum()))


# ============================================================================
# 5. 규칙 정의 · 인스턴스화
# ============================================================================
# h₀ 규칙: 110 고정 / k·Δh̄ (검증된 권고 k=1.80 포함, k 재탐색) / 정규화 제거
H0_RULES = (
    [dict(id="h110", kind="fixed", stat=None, theta=110.0, label="h₀ = 110 m (현행)")]
    + [dict(id=f"hk{k:g}", kind="adaptive", stat="mean", theta=k,
            label=f"h₀ = {k:g}·Δh̄") for k in
       (4.0, 3.0, 2.4, 1.80, 1.2, 0.9, 0.6, 0.4, 0.2)]
    + [dict(id="hnone", kind="removed", stat=None, theta=None,
            label="h₀ → 0 (정규화 제거)")]
)
# C 규칙: 75 고정 / m·Δh̄ / m·Δh(p95) / 절대상수 재탐색
C_RULES = (
    [dict(id="C75", kind="fixed", stat=None, theta=75.0, label="C = 75 m (현행)")]
    + [dict(id=f"Cm{m:g}", kind="adaptive", stat="mean", theta=m,
            label=f"C = {m:g}·Δh̄") for m in (6.0, 4.0, 3.0, 2.0, 1.5, 1.0, 0.7, 0.5)]
    + [dict(id=f"Cp{m:g}", kind="adaptive", stat="p95", theta=m,
            label=f"C = {m:g}·Δh(p95)") for m in (1.5, 1.0, 0.6, 0.3)]
    + [dict(id=f"Ca{c:g}", kind="fixed", stat=None, theta=float(c),
            label=f"C = {c:g} m") for c in (150.0, 100.0, 50.0, 40.0, 30.0, 20.0)]
)


def h0_value(rule, href):
    if rule["kind"] == "removed":
        return None
    if rule["kind"] == "fixed":
        return float(rule["theta"])
    return max(1e-3, float(rule["theta"]) * href[rule["stat"]])


def c_value(rule, href):
    """C_FLOOR(=lat_step) 로 하한을 건다. 그 아래는 Conf ≡ 0 으로 퇴화해 규칙이 무의미."""
    v = float(rule["theta"]) if rule["kind"] == "fixed" else float(rule["theta"]) * href[rule["stat"]]
    return min(C_MAX, max(C_FLOOR, v))


# ============================================================================
# 6. 2D 스윕
# ============================================================================
def sweep2d(combos, morphs, verbose=True):
    rows = []
    tags = GUARD_TAGS + POLY_TAGS
    cmb = {f"{k[0]}|h{k[1]:g}|{k[2]}": v for k, v in combos.items()}
    # 부호 목적함수는 사이트별로 성분이 이미 메모리에 있으므로 조합마다 즉시 평가한다.
    n = len(H0_RULES) * len(C_RULES)
    t0 = time.time()
    k = 0
    for hr in H0_RULES:
        for cr in C_RULES:
            k += 1
            row = dict(h0_rule=hr["id"], h0_kind=hr["kind"], h0_stat=hr["stat"] or "",
                       h0_theta=("" if hr["theta"] is None else hr["theta"]),
                       h0_label=hr["label"],
                       C_rule=cr["id"], C_kind=cr["kind"], C_stat=cr["stat"] or "",
                       C_theta=cr["theta"], C_label=cr["label"])
            # (가) CFD 정합도
            drs = {}
            for tag in tags:
                c = cmb.get(tag)
                if c is None:
                    continue
                h0 = h0_value(hr, c["href"])
                cd = c_value(cr, c["href"])
                m = light(c["S_cfd"], field_from(c["comp"], h0, cd, P0))
                case = tag.split("|")[0]
                suf = case if tag in GUARD_TAGS else f"{case}_poly"
                row[f"r_{suf}"] = m["pearson"]
                if tag in GUARD_TAGS:
                    drs[case] = m["pearson"] - PAPER_R[case]
                    row[f"dr_{case}"] = drs[case]
                else:
                    for kk in ("rmse", "bias", "wake_recall", "decel_precision",
                               "decel_f1", "diag_decel_frac"):
                        row[f"{kk}_{suf}"] = m[kk]
                    row[f"h0_app_{suf}"] = (None if h0 is None else h0)
                    row[f"C_app_{suf}"] = cd
            row["min_dr"] = min(drs.values())
            row["binding_case"] = min(drs, key=drs.get)
            row["guard_ok"] = bool(row["min_dr"] >= GUARD_DR)
            row["obj_poly_mean"] = float(np.mean([row.get("r_gangnam_poly", np.nan),
                                                  row.get("r_bronx_poly", np.nan)]))
            # (나) 부호 정합성 — CFD 와 무관
            cs = {}
            for site_key, mw in morphs.items():
                h0m = h0_value(hr, mw["href"])
                cdm = c_value(cr, mw["href"])
                r, vm, ncell = sign_corr(mw, h0m, cdm)
                cs[site_key] = r
                row[f"corr_{site_key}"] = r
                row[f"vent_mean_{site_key}"] = vm
                row[f"h0_morph_{site_key}"] = (None if h0m is None else h0m)
                row[f"C_morph_{site_key}"] = cdm
            row["max_corr"] = max(cs.values())
            row["sign_ok"] = bool(all(v < 0 for v in cs.values()))
            row["sign_ok_strict"] = bool(all(v <= SIGN_STRICT for v in cs.values()))
            row["feasible"] = bool(row["guard_ok"] and row["sign_ok"])
            row["feasible_strict"] = bool(row["guard_ok"] and row["sign_ok_strict"])
            # Conf 가 만들어낼 수 있는 **0 이 아닌 값의 가짓수**.
            # latL 은 {lat_step, 2·lat_step, …} 중 C 미만인 값에서만 C 보다 작아지고,
            # 그때만 (1−latL/C) > 0 이다. 따라서 유효 계조 수 = ceil(C/lat_step) − 1.
            #   0 → Conf ≡ 0 (협착항 완전 소멸: 재보정이 아니라 항 제거)
            #   1~2 → Conf 가 사실상 이진/삼진 지시자로 퇴화(연속 계조 없음)
            c_all = [row.get(k) for k in ("C_morph_gangnam", "C_morph_bronx",
                                          "C_app_gangnam_poly", "C_app_bronx_poly")
                     if row.get(k) is not None]
            row["C_min_applied"] = min(c_all) if c_all else None
            row["lat_levels_min"] = (int(math.ceil(min(c_all) / DM.P["lat_step"])) - 1
                                     if c_all else None)
            row["C_degenerate"] = bool(row["lat_levels_min"] is not None
                                       and row["lat_levels_min"] < 1)
            row["C_coarse"] = bool(row["lat_levels_min"] is not None
                                   and row["lat_levels_min"] <= 2)
            row["C_app_ok"] = bool(row["C_min_applied"] is not None
                                   and row["C_min_applied"] >= C_APP_MIN)
            rows.append(row)
            if verbose and (k % 20 == 0 or k == n):
                el = time.time() - t0
                print(f"  스윕 {k:4d}/{n}  ({el:5.1f}s, 남은 ~{el/k*(n-k):5.1f}s)", flush=True)
    return rows


SWEEP_COLS = (["h0_rule", "h0_kind", "h0_stat", "h0_theta", "h0_label",
               "C_rule", "C_kind", "C_stat", "C_theta", "C_label"]
              + [f"r_{c}" for c in ("single", "aligned", "staggered", "canyon", "gangnam")]
              + [f"dr_{c}" for c in ("single", "aligned", "staggered", "canyon", "gangnam")]
              + ["min_dr", "binding_case", "guard_ok",
                 "r_gangnam_poly", "r_bronx_poly", "obj_poly_mean",
                 "rmse_bronx_poly", "bias_bronx_poly", "wake_recall_bronx_poly",
                 "decel_precision_bronx_poly", "decel_f1_bronx_poly",
                 "diag_decel_frac_bronx_poly",
                 "rmse_gangnam_poly", "bias_gangnam_poly", "wake_recall_gangnam_poly",
                 "decel_precision_gangnam_poly", "decel_f1_gangnam_poly",
                 "diag_decel_frac_gangnam_poly",
                 "h0_app_gangnam_poly", "C_app_gangnam_poly",
                 "h0_app_bronx_poly", "C_app_bronx_poly",
                 "corr_gangnam", "corr_bronx", "max_corr", "sign_ok", "sign_ok_strict",
                 "vent_mean_gangnam", "vent_mean_bronx",
                 "h0_morph_gangnam", "C_morph_gangnam",
                 "h0_morph_bronx", "C_morph_bronx",
                 "feasible", "feasible_strict",
                 "C_min_applied", "lat_levels_min", "C_degenerate", "C_coarse",
                 "C_app_ok"])


def write_sweep_csv(rows, path):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=SWEEP_COLS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            o = {}
            for k in SWEEP_COLS:
                v = r.get(k, "")
                if isinstance(v, float) and not math.isfinite(v):
                    v = ""
                o[k] = v
            w.writerow(o)


# ============================================================================
# 7. 제약 최적화 · 파레토
# ============================================================================
def pareto_front(rows):
    """(min_dr ↑, max_corr ↓) 의 비지배 집합.

    두 하드 제약이 동시에 만족되지 않을 때 '어느 쪽을 얼마나 완화해야 하는지'를 보여준다.
    """
    pts = [r for r in rows if math.isfinite(r["min_dr"]) and math.isfinite(r["max_corr"])]
    front = []
    for a in pts:
        dominated = False
        for b in pts:
            if b is a:
                continue
            if (b["min_dr"] >= a["min_dr"] and b["max_corr"] <= a["max_corr"]
                    and (b["min_dr"] > a["min_dr"] or b["max_corr"] < a["max_corr"])):
                dominated = True
                break
        if not dominated:
            front.append(a)
    return sorted(front, key=lambda r: -r["min_dr"])


def relaxation_curve(rows, thresholds):
    """가드 문턱을 t 로 완화했을 때 달성 가능한 최소 max_corr (= 부호 최선)."""
    out = []
    for t in thresholds:
        ok = [r for r in rows if r["min_dr"] >= t]
        if not ok:
            out.append(dict(guard_threshold=t, n=0, best_max_corr=None, best=None))
            continue
        b = min(ok, key=lambda r: r["max_corr"])
        out.append(dict(guard_threshold=t, n=len(ok), best_max_corr=b["max_corr"],
                        best=f"{b['h0_rule']}×{b['C_rule']}",
                        best_min_dr=b["min_dr"],
                        corr_gangnam=b["corr_gangnam"], corr_bronx=b["corr_bronx"],
                        obj_poly_mean=b["obj_poly_mean"]))
    return out


def sign_cost_curve(rows, targets):
    """부호 제약을 max_corr ≤ t 로 요구했을 때 감수해야 하는 최대 min_dr (= CFD 최선)."""
    out = []
    for t in targets:
        ok = [r for r in rows if math.isfinite(r["max_corr"]) and r["max_corr"] <= t]
        if not ok:
            out.append(dict(corr_target=t, n=0, best_min_dr=None, best=None))
            continue
        b = max(ok, key=lambda r: r["min_dr"])
        out.append(dict(corr_target=t, n=len(ok), best_min_dr=b["min_dr"],
                        best=f"{b['h0_rule']}×{b['C_rule']}",
                        binding_case=b["binding_case"],
                        max_corr=b["max_corr"], obj_poly_mean=b["obj_poly_mean"]))
    return out


def c_hypothesis_test(morphs, verbose=True):
    """가설 검정: **C 는 대표높이에 비례해야 하는가?**

    과제가 세운 가설은 C = m·Δh̄ (또는 m·H_ref) 이다. 이게 맞다면 두 사이트에서
    부호 목적함수를 최적화하는 **m 이 같아야** 하고, 절대 C 는 Δh̄ 비율만큼(강남/브롱크스
    ≈ 2.7배) 벌어져야 한다. 반대로 최적 **절대 C 가 같고 m 이 벌어진다면** 가설은 기각되고
    C 는 대표높이가 아니라 다른 무엇(가로폭·격자간격 등 절대 길이)에 묶여 있다는 뜻이다.

    퇴화 구간(C ≤ lat_step, Conf ≡ 0)을 빼야 판정이 의미를 갖는다. C 를 0 으로 보내면
    어느 사이트든 corr 이 내려가므로, 퇴화를 허용하면 가설은 자동으로 '절대 C=0' 을 고른다.
    """
    'argmin C 를 쓰면 안 된다 — corr 은 C 에 대해 단조증가라 어떤 사이트든 격자 하한을 '
    '고르고, 두 사이트가 같은 하한에 붙는 것을 "절대상수 지지"로 착각하게 된다. '
    '대신 **부호가 뒤집히는 임계 C**(corr = 0 교차점)를 사이트별로 구해 비교한다. '
    '비례가설이 옳다면 C_crit 비 ≈ Δh̄ 비 여야 한다.'
    cgrid = [10.0, 15.0, 20.0, 25.0, 30.0, 40.0, 50.0, 60.0, 75.0, 100.0, 150.0,
             200.0, 300.0, 400.0]
    h0_variants = [("h₀ = 110 m (현행)", "fixed", 110.0),
                   ("h₀ = 1.80·Δh̄", "adaptive", 1.80),
                   ("h₀ → 0 (정규화 제거)", "removed", None)]

    def _crit(mw, h0):
        """corr(C) = 0 교차점을 굵은 스캔 + 이분법으로. 교차 없으면 None."""
        f = lambda c: sign_corr(mw, h0, c)[0]
        vals = [(c, f(c)) for c in cgrid]
        lo = hi = None
        for (c0, v0), (c1, v1) in zip(vals, vals[1:]):
            if v0 < 0 <= v1:
                lo, hi = (c0, v0), (c1, v1)
                break
        if lo is None:
            return None, vals
        a, b = lo[0], hi[0]
        for _ in range(20):
            m = 0.5 * (a + b)
            if f(m) < 0:
                a = m
            else:
                b = m
        return 0.5 * (a + b), vals

    out = []
    for label, kind, th in h0_variants:
        rec = dict(h0_rule=label, crit={}, curves={})
        for city, mw in morphs.items():
            dhb = mw["href"]["mean"]
            h0 = (None if kind == "removed" else (th if kind == "fixed" else th * dhb))
            cc, vals = _crit(mw, h0)
            rec["curves"][city] = [dict(C=c, corr=v) for c, v in vals]
            rec["crit"][city] = dict(
                C_crit=cc, dh_bar=dhb,
                m_crit=(None if cc is None else cc / dhb),
                # 임계 C 가 퇴화/이진 구간에 있으면 그 값 자체를 크게 신뢰하면 안 된다
                lat_levels=(None if cc is None
                            else int(math.ceil(cc / DM.P["lat_step"])) - 1))
        # **방향을 살린** 비교. max/min 으로 뭉개면 '어느 사이트가 더 큰가'가 사라져
        # 크기만 맞고 방향이 반대인 경우를 '지지'로 오판한다(실제로 그런 경우가 있다).
        order = sorted(rec["crit"], key=lambda c: -rec["crit"][c]["dh_bar"])
        hi, lo = order[0], order[-1]          # hi = Δh̄ 큰 사이트(고층), lo = 저층
        rec["hi_site"], rec["lo_site"] = hi, lo
        chi, clo = rec["crit"][hi]["C_crit"], rec["crit"][lo]["C_crit"]
        if chi is not None and clo is not None and clo > 0:
            rec["ratio_C_crit"] = float(chi / clo)            # 실측 (고층/저층)
            rec["pred_proportional"] = float(rec["crit"][hi]["dh_bar"]
                                             / rec["crit"][lo]["dh_bar"])
            rec["pred_absolute"] = 1.0
            rec["err_proportional"] = abs(math.log(rec["ratio_C_crit"])
                                          - math.log(rec["pred_proportional"]))
            rec["err_absolute"] = abs(math.log(rec["ratio_C_crit"]))
            rec["order_inverted"] = bool(rec["ratio_C_crit"] < 1.0)
            rec["verdict"] = ("비례가설 지지" if rec["err_proportional"] < rec["err_absolute"]
                              else "비례가설 기각(절대 길이에 가까움)")
            if rec["order_inverted"]:
                rec["verdict"] = "비례가설 기각 · 크기 순서가 예측과 반대"
        else:
            rec["verdict"] = "판정불가(교차 없음)"
        out.append(rec)
        if verbose:
            cc = {c: v["C_crit"] for c, v in rec["crit"].items()}
            print(f"    [C가설] {label:22s} 임계C " +
                  " / ".join(f"{c}={('—' if cc[c] is None else f'{cc[c]:.1f}m')}"
                             for c in cc) + f"  → {rec['verdict']}")
    return dict(c_grid=cgrid,
                note=("판정은 corr(C)=0 **임계 C** 로 한다. argmin C 는 corr 이 C 에 대해 "
                      "단조증가라 항상 격자 하한을 골라 검정이 성립하지 않는다."),
                variants=out)


def term_ablation(morphs):
    """부호역전을 만드는 항이 무엇인지 항 단위로 끈다 — 진단(diagnosis)이지 후보가 아니다.

    corr(λp, vent) 의 부호는 '밀도가 오를 때 vent 가 오르나 내리나'이다. 네 항 중
    밀도와 함께 커지는 것은 협착 가속(Conf)뿐이므로, Conf 를 끄면 부호가 어떻게 되는지가
    원인 규명의 핵심 실험이다. 계수를 0 으로 두는 것은 파라미터 재보정이 아니라
    **항 제거**이므로 후보 목록에는 넣지 않는다.
    """
    cases = [
        ("전체(현행)", dict(P0), 110.0, 75.0),
        ("협착항 제거 a_ch=0", {**P0, "a_ch": 0.0}, 110.0, 75.0),
        ("옥상항 제거 a_rf=0", {**P0, "a_rf": 0.0}, 110.0, 75.0),
        ("감속항 제거 a_wk=a_st=0", {**P0, "a_wk": 0.0, "a_st": 0.0}, 110.0, 75.0),
        ("협착항만 a_wk=a_st=a_rf=0", {**P0, "a_wk": 0.0, "a_st": 0.0, "a_rf": 0.0},
         110.0, 75.0),
        ("협착항 제거 + h₀→0", {**P0, "a_ch": 0.0}, None, 75.0),
    ]
    out = []
    for name, coef, h0, cd in cases:
        row = dict(name=name, coef=coef, h0=h0, C=cd)
        for city, mw in morphs.items():
            r, vm, _ = sign_corr(mw, h0, cd, coef)
            row[f"corr_{city}"] = r
            row[f"vent_{city}"] = vm
        out.append(row)
    return out


# ============================================================================
# 8. 계수 재적합 (선택 후보 한정)
# ============================================================================
def fit_coefs(combos, hr, cr, fit_keys):
    """동일 절차 가중 nnls 로 (a_ch,a_wk,a_st,a_rf) 재적합.

    h0_recalibration.fit_coefs 와 같은 가중(등급 w, 셀별 w/n)·같은 부호제약(nnls)이되,
    설계행렬의 Conf 열이 C 규칙에 따라 달라진다는 점만 다르다.
    """
    from scipy.optimize import nnls
    Xs, Ys, Ws = [], [], []
    for k in fit_keys:
        c = combos[k]
        if c["w"] <= 0:
            continue
        cp = c["comp"]
        m = cp["open"] & ~np.isnan(c["S_cfd"])
        n = int(m.sum())
        if n == 0:
            continue
        h0 = h0_value(hr, c["href"])
        cd = c_value(cr, c["href"])
        if h0 is None:
            Sh = cp["shel_geom"][m] * (cp["shel_dh"][m] > 0)
            St = cp["stag_geom"][m] * (cp["stag_dh"][m] > 0)
        else:
            Sh = cp["shel_geom"][m] * np.minimum(1.0, cp["shel_dh"][m] / h0)
            St = cp["stag_geom"][m] * np.minimum(1.0, cp["stag_dh"][m] / h0)
        lL = np.minimum(cp["latL"][m], cd)
        lR = np.minimum(cp["latR"][m], cd)
        Conf = (1 - lL / cd) + (1 - lR / cd)
        Xs.append(np.stack([Conf, -Sh, -St, cp["Roof"][m]], 1))
        Ys.append(c["S_cfd"][m] - 1.0)
        Ws.append(np.full(n, c["w"] / n))
    X = np.concatenate(Xs); Y = np.concatenate(Ys); W = np.concatenate(Ws)
    sw = np.sqrt(W)[:, None]
    coef, _ = nnls(X * sw, Y * sw[:, 0])
    return dict(a_ch=float(coef[0]), a_wk=float(coef[1]),
                a_st=float(coef[2]), a_rf=float(coef[3]))


# ============================================================================
# 9. 후보 정밀평가
# ============================================================================
def evaluate_candidate(name, hr, cr, coef, combos, morphs, note=""):
    out = dict(id=name, note=note, coef=coef,
               h0_rule=hr["id"], h0_label=hr["label"], h0_theta=hr["theta"],
               C_rule=cr["id"], C_label=cr["label"], C_theta=cr["theta"],
               by_combo={}, sign={})
    for k, c in sorted(combos.items()):
        h0 = h0_value(hr, c["href"])
        cd = c_value(cr, c["href"])
        S = field_from(c["comp"], h0, cd, coef)
        tag = f"{k[0]}|h{k[1]:g}|{k[2]}"
        out["by_combo"][tag] = dict(case=k[0], slice_h=k[1], raster=k[2],
                                    grade=c["grade"], weight=c["w"],
                                    h0_applied=(None if h0 is None else float(h0)),
                                    C_applied=float(cd),
                                    lambda_blockage=c["rv"]["lambda_blockage"],
                                    **full_metrics(c["S_cfd"], S))
    for site_key, mw in morphs.items():
        h0m = h0_value(hr, mw["href"])
        cdm = c_value(cr, mw["href"])
        r, vm, ncell = sign_corr(mw, h0m, cdm, coef)
        out["sign"][site_key] = dict(corr=r, vent_mean=vm, n_cells=ncell,
                                     h0_applied=(None if h0m is None else float(h0m)),
                                     C_applied=float(cdm),
                                     dh_bar=mw["href"]["mean"])
    g = {}
    for tag in GUARD_TAGS:
        case = tag.split("|")[0]
        r = out["by_combo"][tag]["pearson"]
        g[case] = dict(pearson=r, paper=PAPER_R[case], d_vs_paper=r - PAPER_R[case])
    out["guard"] = dict(rows=g, min_dr=min(v["d_vs_paper"] for v in g.values()),
                        binding=min(g, key=lambda c: g[c]["d_vs_paper"]),
                        passed=bool(min(v["d_vs_paper"] for v in g.values()) >= GUARD_DR))
    out["sign_ok"] = bool(all(v["corr"] < 0 for v in out["sign"].values()))
    out["feasible"] = bool(out["guard"]["passed"] and out["sign_ok"])
    return out


# ============================================================================
# 10. 스케일 불변성  [F5](d)
# ============================================================================
def scale_check(combos, morphs, morphs_small, verbose=True):
    """같은 규칙이 창 크기에 따라 다른 절대 파라미터를 낳는가 — 실측.

    검증창(520 m poly), 보조창(1300 m), morphology 창(2600 m) 세 곳에서
    같은 규칙(k, m)이 만들어내는 h₀·C 를 나란히 놓고, 부호 목적함수의 최적 (k,m) 이
    창 크기에 따라 이동하는지도 본다.
    """
    out = dict(dh_bar={}, opt_shift={})
    for city in CITIES:
        c = combos.get((city, 2.0, "poly"))
        row = dict(win_520_poly=(c["href"]["mean"] if c else None),
                   win_2600_morph=morphs[city]["href"]["mean"])
        if morphs_small and city in morphs_small:
            row["win_1300_morph"] = morphs_small[city]["href"]["mean"]
        row["h0_at_k1.80"] = {k: (None if v is None else 1.80 * v)
                              for k, v in row.items()}
        out["dh_bar"][city] = row
    # 부호 목적 최적 (k, m) 을 창별로 재탐색
    kgrid = [None, 0.2, 0.4, 0.6, 0.9, 1.2, 1.80, 2.4, 3.0, 4.0]
    mgrid = [0.5, 0.7, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
    for label, mset in (("win_2600", morphs), ("win_1300", morphs_small)):
        if not mset:
            continue
        res = {}
        for city, mw in mset.items():
            best = best_app = None
            for kk in kgrid:
                for mm in mgrid:
                    h0 = None if kk is None else max(1e-3, kk * mw["href"]["mean"])
                    cd = min(C_MAX, max(C_FLOOR, mm * mw["href"]["mean"]))
                    r, _, _ = sign_corr(mw, h0, cd)
                    if best is None or r < best[0]:
                        best = (r, kk, mm, h0, cd)
                    # 앱 이식 가능(측면 표본 3개 이상) 영역으로 제한한 최적
                    if cd >= C_APP_MIN and (best_app is None or r < best_app[0]):
                        best_app = (r, kk, mm, h0, cd)
            res[city] = dict(corr=best[0], k=best[1], m=best[2], h0=best[3], C=best[4],
                             # 격자 끝/하한에 붙었는가 = 최적이 절단(censored)됐는가
                             censored_k=bool(best[1] == kgrid[1] or best[1] is None),
                             censored_m=bool(best[2] == min(mgrid)),
                             C_at_floor=bool(abs(best[4] - C_FLOOR) < 1e-9),
                             lat_levels=int(math.ceil(best[4] / DM.P["lat_step"])) - 1)
            if best_app:
                res[city]["best_app_ok"] = dict(corr=best_app[0], k=best_app[1],
                                                m=best_app[2], h0=best_app[3],
                                                C=best_app[4])
            # 고정 규칙(k=1.80, m=1.5)이 이 창에서 내는 값
            h0f = 1.80 * mw["href"]["mean"]
            cdf = min(C_MAX, max(C_FLOOR, 1.5 * mw["href"]["mean"]))
            res[city]["at_k1.80_m1.5"] = dict(
                corr=sign_corr(mw, h0f, cdf)[0], h0=h0f, C=cdf)
        out["opt_shift"][label] = res
        if verbose:
            print(f"[scale] {label}: " + " / ".join(
                f"{c} 최적 k={v['k']} m={v['m']} corr={v['corr']:+.3f}"
                for c, v in res.items()))
    return out


# ============================================================================
# 11. 리포트
# ============================================================================
def _n(v, nd=3, dash="—"):
    if v is None:
        return dash
    try:
        f = float(v)
    except (TypeError, ValueError):
        return str(v)
    return f"{f:.{nd}f}" if math.isfinite(f) else dash


def _s(v, nd=3, dash="—"):
    """부호 명시 포맷. 부호가 결론인 표에서는 '+' 를 반드시 보이게 한다."""
    if v is None:
        return dash
    try:
        f = float(v)
    except (TypeError, ValueError):
        return str(v)
    return f"{f:+.{nd}f}" if math.isfinite(f) else dash


def _heat(rows, value_key, fmt="%+.3f", mark=None):
    """h₀ 규칙(행) × C 규칙(열) 텍스트 히트맵."""
    hids = [r["id"] for r in H0_RULES]
    cids = [r["id"] for r in C_RULES]
    idx = {(r["h0_rule"], r["C_rule"]): r for r in rows}
    L = ["| h₀ \\ C | " + " | ".join(cids) + " |",
         "|---|" + "---|" * len(cids)]
    for h in hids:
        cells = []
        for c in cids:
            r = idx.get((h, c))
            if r is None or not math.isfinite(r.get(value_key, float("nan"))):
                cells.append("—")
                continue
            s = fmt % r[value_key]
            if mark and mark(r):
                s = f"**{s}**"
            cells.append(s)
        L.append(f"| {h} | " + " | ".join(cells) + " |")
    return L


def write_summary(path, rows, cands, front, relax, signcost, scale, ver, meta, morphs,
                  ablation, chyp):
    L = []
    ap = L.append
    feas = [r for r in rows if r["feasible"]]
    guard_ok = [r for r in rows if r["guard_ok"]]
    sign_ok = [r for r in rows if r["sign_ok"]]
    sign_strict = [r for r in rows if r["sign_ok_strict"]]
    feas_strict = [r for r in rows if r["feasible_strict"]]
    ap("# h₀ × C 결합 재보정 — 부호역전은 해소되는가")
    ap("")
    ap(f"생성: `dataset/param_recalibration.py` · {meta['generated_at']}")
    ap("")
    ap("## 0. 한 줄 결론")
    ap("")
    if feas:
        best = max(feas, key=lambda r: r["obj_poly_mean"])
        ap(f"- **제약 만족 영역이 존재한다.** 전체 {len(rows)}조합 중 {len(feas)}조합이 "
           f"가드(Δr ≥ {GUARD_DR})와 부호(두 사이트 모두 corr < 0)를 동시에 만족한다. "
           f"실도시 pearson 최대는 `{best['h0_rule']} × {best['C_rule']}` "
           f"(강남-poly {_n(best['r_gangnam_poly'])} / 브롱크스-poly {_n(best['r_bronx_poly'])}).")
    else:
        ap(f"- **제약 만족 영역은 존재하지 않는다(공집합).** 전체 {len(rows)}조합 중 "
           f"가드 통과 {len(guard_ok)}조합, 부호 통과 {len(sign_ok)}조합인데 **교집합이 0** 이다"
           f"(부호를 corr ≤ {SIGN_STRICT:+.2f} 로 엄격히 요구하면 부호 통과 "
           f"{len(sign_strict)}조합, 교집합 {len(feas_strict)}).")
        ap("- 즉 이 모델형(4항 선형결합 + 두 스케일 상수)에서는 "
           "*CFD 기존 형상 재현*과 *밀도–환기 부호*를 동시에 만족시키는 (h₀, C) 가 없다. "
           "억지로 승자를 만들지 않고 아래에 파레토 트레이드오프를 제시한다.")
        ap("- 원인은 8절의 항 단위 절제(ablation)로 특정된다 — 양의 상관을 만드는 것은 "
           "**협착 가속항 Conf 하나**이고, C 를 줄여 그 항을 약화시키는 것과 협곡의 가속을 "
           "재현하는 것이 같은 손잡이다.")
    ap("")
    ap("## 1. 방법 — Conf 의 C-성분분해가 성립한다")
    ap("")
    ap("측면 마칭은 `d = lat_step, 2·lat_step, … ≤ C` 를 훑어 첫 차폐를 찾는다. 상한만 "
       f"C_MAX(={C_MAX:g} m)로 늘려 한 번 마칭해 첫 차폐거리 `lat★` 를 캐시하면, 임의의 "
       "C ≤ C_MAX 에 대해 `latL(C) = min(lat★, C)` 가 **정확히** 성립한다. "
       "따라서 (h₀, C) 2차원 전체가 마칭 1회 + 순수 numpy 로 재구성된다.")
    ap("")
    ap("검증 — 성분 재구성 vs `DM.speedup_field` 직접 계산 (여러 (h₀,C) 프로브):")
    ap("")
    ap("| 조합 수 | 최대 절대오차 | NaN 불일치 |")
    ap("|---|---|---|")
    ap(f"| {len(ver)} | {max(v['max_abs_diff'] for v in ver):.3e} | "
       f"{sum(v['nan_mismatch'] for v in ver)} |")
    ap("")
    ap("프로브에는 C < 75, C > 75, C ≈ C_MAX, h₀ 정규화 제거가 모두 포함된다 — "
       "즉 C 스윕 전 구간에서 성분분해가 근사가 아니라 **항등**이다. "
       "CFD 기준장은 한 번도 재계산하지 않았다"
       f"(신규 CFD 호출 {meta['n_new_cfd']}회).")
    ap("")
    ap("## 2. 두 목적함수 (합치지 않음)")
    ap("")
    ap("| | 정의 | 데이터 | 판정 |")
    ap("|---|---|---|---|")
    ap("| (가) CFD 정합도 | 자체 2D CFD 기준장 대비 pearson 등 | 검증창 520 m, 풍향 270°, "
       "합성 4형상 + 실도시 2곳(bbox/poly) | 기존 5형상 Δr ≥ −0.02 (하드) · 실도시 poly "
       "pearson 최대화 (목적) |")
    ap("| (나) 부호 정합성 | corr(λp, ventilation_index) | morphology 창 2600 m, 4 m 라스터 "
       "650², 8방위, slice 2 m, 100 m 셀 676개 | 두 사이트 모두 corr < 0 (하드) |")
    ap("")
    ap("(나)는 CFD 를 전혀 쓰지 않는다. **독립 물리 제약**이다 — 고밀일수록 환기가 나빠야 한다.")
    ap("")
    ap("재현 확인 — 현행 파라미터(h₀=110, C=75)에서 이 파이프라인이 내는 값:")
    ap("")
    base = [r for r in rows if r["h0_rule"] == "h110" and r["C_rule"] == "C75"][0]
    ap("| 사이트 | corr(λp,vent) | 기존 산출물(morphology.csv) | vent 평균 | Δh̄(2600 m 창) |")
    ap("|---|---|---|---|---|")
    ap(f"| 강남 | {_s(base['corr_gangnam'],4)} | +0.6861 | {_n(base['vent_mean_gangnam'],4)} | "
       f"{_n(morphs['gangnam']['href']['mean'],2)} m |")
    ap(f"| 브롱크스 | {_s(base['corr_bronx'],4)} | +0.8660 | {_n(base['vent_mean_bronx'],4)} | "
       f"{_n(morphs['bronx']['href']['mean'],2)} m |")
    ap("")
    ap("소수 넷째 자리까지 일치한다 — 이 스크립트의 부호 목적함수는 기존 morphology "
       "산출물과 **같은 수를 내는 재구현**이지 다른 정의가 아니다.")
    ap("")
    ap("## 3. 2D 스윕 히트맵")
    ap("")
    ap("규칙 표기: `hk1.8` = h₀ = 1.80·Δh̄ / `hnone` = 정규화 제거 / "
       "`Cm1.5` = C = 1.5·Δh̄ / `Cp0.6` = C = 0.6·Δh(p95) / `Ca30` = C = 30 m 절대. "
       "Δh̄·Δh(p95) 는 **적용 도메인마다 다시 계산**된다(형상별·창별).")
    ap("")
    ap("### 3.1 corr(λp, vent) — 강남 (음수여야 함)")
    ap("")
    L += _heat(rows, "corr_gangnam", mark=lambda r: r["corr_gangnam"] < 0)
    ap("")
    ap("### 3.2 corr(λp, vent) — 브롱크스 (음수여야 함)")
    ap("")
    L += _heat(rows, "corr_bronx", mark=lambda r: r["corr_bronx"] < 0)
    ap("")
    ap("### 3.3 기존 5형상 최소 Δpearson (가드: ≥ −0.020)")
    ap("")
    L += _heat(rows, "min_dr", mark=lambda r: r["guard_ok"])
    ap("")
    ap("### 3.4 실도시 poly pearson 평균 (목적함수)")
    ap("")
    L += _heat(rows, "obj_poly_mean", fmt="%.3f")
    ap("")
    ap("### 3.5 제약 만족 영역")
    ap("")
    ap(f"`G` = 가드만 통과 · `S` = 부호 통과(엄격, 두 사이트 corr ≤ {SIGN_STRICT:+.2f}) · "
       "`s` = 부호 통과(느슨, corr < 0 이지만 −0.10 보다 큼 — 부호가 뒤집혔다기보다 "
       "상관이 사라진 상태) · `◎` = 가드+부호 동시 · `·` = 둘 다 실패 · "
       "`†` = 적용 C 가 lat_step(9 m) 미만이라 Conf ≡ 0 으로 **퇴화**(재보정이 아니라 항 제거)")

    def sym(r):
        if r["guard_ok"] and r["sign_ok"]:
            s = "◎"
        elif r["guard_ok"]:
            s = "G"
        elif r["sign_ok_strict"]:
            s = "S"
        elif r["sign_ok"]:
            s = "s"
        else:
            s = "·"
        return s + ("†" if r["C_degenerate"] else "")
    ap("")
    hids = [r["id"] for r in H0_RULES]
    cids = [r["id"] for r in C_RULES]
    idx = {(r["h0_rule"], r["C_rule"]): r for r in rows}
    ap("| h₀ \\ C | " + " | ".join(cids) + " |")
    ap("|---|" + "---|" * len(cids))
    for h in hids:
        ap(f"| {h} | " + " | ".join(sym(idx[(h, c)]) for c in cids) + " |")
    ap("")
    ap(f"- 가드 통과 {len(guard_ok)} / 부호 통과(느슨) {len(sign_ok)} / "
       f"부호 통과(엄격) {len(sign_strict)} / **교집합 {len(feas)}** (엄격 기준 "
       f"{len(feas_strict)}) — 전체 {len(rows)}")
    n_deg = sum(1 for r in rows if r["C_degenerate"])
    n_coarse = sum(1 for r in rows if r["C_coarse"])
    ap(f"- 퇴화(†) {n_deg}조합 · Conf 계조가 2단계 이하로 이진화된 조합 {n_coarse}조합. "
       "부호가 뒤집힌 칸의 상당수가 여기에 속한다 — '**C 를 재보정했다**'가 아니라 "
       "'**협착항을 껐다**'에 가깝다는 뜻이므로 해석에 주의해야 한다.")
    if not feas:
        ap("- 두 영역은 히트맵 위에서 **정반대 구석**에 있다. 부호를 뒤집으려면 h₀ 를 "
           "작게(정규화 약화) **그리고** C 를 작게(협착 판정거리 축소) 해야 하는데, "
           "그 방향이 정확히 협곡의 가속 재현을 무너뜨린다.")
    ap("")
    ap("## 4. 가드를 무너뜨리는 형상")
    ap("")
    bind = {}
    for r in rows:
        bind[r["binding_case"]] = bind.get(r["binding_case"], 0) + 1
    ap("| 최악 형상 | 조합 수 | 비율 |")
    ap("|---|---|---|")
    for k, v in sorted(bind.items(), key=lambda kv: -kv[1]):
        ap(f"| {k} | {v} | {v/len(rows)*100:.1f}% |")
    ap("")
    ap("## 5. 파레토 트레이드오프")
    ap("")
    ap("축: **min Δr**(기존 5형상 최악 열화, 클수록 좋음) vs **max corr**(두 사이트 중 "
       "나쁜 쪽 부호상관, 작을수록 좋음). 아래는 비지배 집합이다.")
    ap("")
    ap("| h₀ 규칙 | C 규칙 | min Δr | 최악 형상 | corr 강남 | corr 브롱크스 | max corr | "
       "poly r 평균 | 가드 | 부호 |")
    ap("|---|---|---|---|---|---|---|---|---|---|")
    for r in front:
        ap(f"| {r['h0_label']} | {r['C_label']} | {_s(r['min_dr'])} | {r['binding_case']} | "
           f"{_s(r['corr_gangnam'], 4)} | {_s(r['corr_bronx'], 4)} | {_s(r['max_corr'], 4)} | "
           f"{_n(r['obj_poly_mean'])} | {'○' if r['guard_ok'] else '×'} | "
           f"{'○' if r['sign_ok_strict'] else ('△' if r['sign_ok'] else '×')} |")
    ap("")
    ap("부호 열: `○` = 두 사이트 corr ≤ −0.10 · `△` = corr < 0 이지만 −0.10 보다 커서 "
       "**부호 뒤집힘이라 부르기 어려움** · `×` = 양수. 파레토 무릎에서 강남 corr 이 "
       "−0.0004 같은 값으로 '통과'하는 칸이 있는데, 이는 밀도–환기 상관이 **소멸**한 것이지 "
       "물리적으로 옳은 음의 상관이 복원된 것이 아니다.")
    ap("")
    ap("### 5.1 가드를 얼마나 완화하면 부호가 뒤집히나")
    ap("")
    ap("| 가드 문턱 min Δr ≥ | 통과 조합 | 달성 가능한 최소 max corr | 그때의 규칙 | "
       "corr 강남 | corr 브롱크스 |")
    ap("|---|---|---|---|---|---|")
    for x in relax:
        if x["n"] == 0:
            ap(f"| {x['guard_threshold']:+.3f} | 0 | — | — | — | — |")
        else:
            ap(f"| {x['guard_threshold']:+.3f} | {x['n']} | {_s(x['best_max_corr'], 4)} | "
               f"{x['best']} | {_s(x['corr_gangnam'], 4)} | {_s(x['corr_bronx'], 4)} |")
    ap("")
    ap("### 5.2 부호를 요구하면 CFD 를 얼마나 잃나")
    ap("")
    ap("| 요구 max corr ≤ | 통과 조합 | 달성 가능한 최대 min Δr | 최악 형상 | 그때의 규칙 | "
       "poly r 평균 |")
    ap("|---|---|---|---|---|---|")
    for x in signcost:
        if x["n"] == 0:
            ap(f"| {x['corr_target']:+.2f} | 0 | — | — | — | — |")
        else:
            ap(f"| {x['corr_target']:+.2f} | {x['n']} | {_s(x['best_min_dr'])} | "
               f"{x['binding_case']} | {x['best']} | {_n(x['obj_poly_mean'])} |")
    ap("")
    ap("## 6. 후보 정밀평가")
    ap("")
    ap("| 후보 | 규칙 | single | aligned | staggered | canyon | gangnam(bbox) | min Δr | "
       "가드 |")
    ap("|---|---|---|---|---|---|---|---|---|")
    for c in cands:
        g = c["guard"]["rows"]
        ap(f"| **{c['id']}** | {c['h0_label']} · {c['C_label']} | "
           + " | ".join(f"{_n(g[k]['pearson'])} ({g[k]['d_vs_paper']:+.3f})"
                        for k in ("single", "aligned", "staggered", "canyon", "gangnam"))
           + f" | {_s(c['guard']['min_dr'])} | {'○' if c['guard']['passed'] else '×'} |")
    ap("")
    ap("### 6.1 실도시 poly 성능 — wake_recall 은 헤드라인 아님  [F5](c)")
    ap("")
    ap("| 후보 | 사이트 | pearson | rmse | bias | decel_precision | decel_f1 | wake_recall | "
       "진단 감속셀 비율 | h₀ 적용 | C 적용 |")
    ap("|---|---|---|---|---|---|---|---|---|---|---|")
    for c in cands:
        for tag, nm in (("gangnam|h2|poly", "강남"), ("bronx|h2|poly", "브롱크스")):
            b = c["by_combo"].get(tag)
            if not b:
                continue
            ap(f"| **{c['id']}** | {nm} | {_n(b['pearson'])} | {_n(b['rmse'])} | "
               f"{_n(b['bias'])} | {_n(b['decel_precision'])} | {_n(b['decel_f1'])} | "
               f"{_n(b['wake_recall'])} | {_n(b['diag_decel_frac'])} | "
               f"{_n(b['h0_applied'],1)} | {_n(b['C_applied'],1)} |")
    ap("")
    ap("`wake_recall` 은 '진단이 감속이라 찍는 셀이 많아지기만 해도' 올라간다. "
       "같은 줄의 `decel_precision` 과 `진단 감속셀 비율` 을 함께 읽어야 한다 — "
       "비율이 커지는데 precision 이 떨어지면 그 recall 은 편향 산물이다.")
    ap("")
    ap("### 6.2 부호 상관")
    ap("")
    ap("| 후보 | corr 강남 | corr 브롱크스 | 부호 | h₀(강남/브롱크스, 2600 m 창) | "
       "C(강남/브롱크스) |")
    ap("|---|---|---|---|---|---|")
    for c in cands:
        s = c["sign"]
        strict = all(v["corr"] <= SIGN_STRICT for v in s.values())
        ap(f"| **{c['id']}** | {_s(s['gangnam']['corr'], 4)} | {_s(s['bronx']['corr'], 4)} | "
           f"{'○' if strict else ('△' if c['sign_ok'] else '×')} | "
           f"{_n(s['gangnam']['h0_applied'],1)} / {_n(s['bronx']['h0_applied'],1)} | "
           f"{_n(s['gangnam']['C_applied'],1)} / {_n(s['bronx']['C_applied'],1)} |")
    ap("")
    ap("**계수 재적합은 부호를 개선하지 않는다** — 오히려 악화시킨다. 재적합은 CFD 잔차만 "
       "최소화하는데, CFD 정합을 위해 a_ch 를 키우는 방향이 곧 부호를 양수로 미는 방향이기 "
       "때문이다. 부호 제약을 적합 목적에 넣지 않는 한 계수 재적합은 해법이 아니다.")
    ap("")
    ap("### 6.3 항 단위 절제 — 양의 상관은 어느 항이 만드는가")
    ap("")
    ap("파라미터가 아니라 **항**을 끄는 진단 실험이다(후보가 아니다). h₀=110, C=75 고정.")
    ap("")
    ap("| 끈 항 | corr 강남 | corr 브롱크스 | vent 평균 강남 | vent 평균 브롱크스 |")
    ap("|---|---|---|---|---|")
    for r in ablation:
        ap(f"| {r['name']} | {_s(r['corr_gangnam'], 4)} | {_s(r['corr_bronx'], 4)} | "
           f"{_n(r['vent_gangnam'], 4)} | {_n(r['vent_bronx'], 4)} |")
    ap("")
    ap("협착 가속항(Conf)을 끄는 것만으로 두 사이트의 부호가 뒤집힌다면, 부호역전의 원인은 "
       "h₀ 도 계수도 아니라 **Conf 의 정의 자체**다. C 는 그 항의 유일한 스케일이므로 "
       "C 를 줄이는 것은 '항을 끄는 방향으로 연속적으로 이동하는 것'과 같고, 그래서 "
       "C 를 충분히 줄이면 부호는 반드시 뒤집히지만 그때는 협곡 가속도 같이 사라진다.")
    ap("")
    ap("## 7. 스케일 불변성 점검  [F5](d)")
    ap("")
    ap("적응형 규칙은 Δh̄ 를 통해 창 크기에 의존한다. 같은 규칙이 창마다 다른 절대값을 낳는다:")
    ap("")
    ap("| 사이트 | Δh̄ 검증창 520 m | Δh̄ 보조창 1300 m | Δh̄ morph 창 2600 m | "
       "h₀=1.80·Δh̄ (520 / 2600) |")
    ap("|---|---|---|---|---|")
    for city in CITIES:
        d = scale["dh_bar"][city]
        ap(f"| {city} | {_n(d.get('win_520_poly'),2)} | {_n(d.get('win_1300_morph'),2)} | "
           f"{_n(d.get('win_2600_morph'),2)} | "
           f"{_n(1.80*d['win_520_poly'] if d.get('win_520_poly') else None,1)} / "
           f"{_n(1.80*d['win_2600_morph'],1)} |")
    ap("")
    if scale.get("opt_shift"):
        ap("부호 목적함수의 최적 (k, m) 도 창마다 이동한다:")
        ap("")
        ap("| 창 | 사이트 | 최적 k | 최적 m | 그때 corr | h₀ | C | Conf 계조 | 절단 | "
           "고정규칙(k=1.80,m=1.5)에서의 corr |")
        ap("|---|---|---|---|---|---|---|---|---|---|")
        for win, res in scale["opt_shift"].items():
            for city, v in res.items():
                cen = []
                if v.get("censored_k"):
                    cen.append("k 격자끝")
                if v.get("censored_m"):
                    cen.append("m 격자끝")
                if v.get("C_at_floor"):
                    cen.append("C 하한")
                ap(f"| {win} | {city} | {v['k'] if v['k'] is not None else '제거'} | "
                   f"{v['m']} | {_s(v['corr'])} | {_n(v['h0'],1)} | {_n(v['C'],1)} | "
                   f"{v['lat_levels']} | {'·'.join(cen) or '—'} | "
                   f"{_s(v['at_k1.80_m1.5']['corr'])} |")
        ap("")
        ap("최적 (k, m) 이 **격자 끝과 C 하한에 붙어 있다**. 즉 부호 목적함수 단독으로는 "
           "내부 최적이 존재하지 않고 '협착항을 끌 수 있는 만큼 꺼라'로 발산한다 — "
           "부호만 보고 파라미터를 고르면 안 된다는 뜻이다. 앱 이식 가능 영역"
           f"(C ≥ {C_APP_MIN:g} m)으로 제한한 최적은 다음과 같다:")
        ap("")
        ap("| 창 | 사이트 | 최적 k | 최적 m | corr | h₀ | C |")
        ap("|---|---|---|---|---|---|---|")
        for win, res in scale["opt_shift"].items():
            for city, v in res.items():
                b = v.get("best_app_ok")
                if not b:
                    ap(f"| {win} | {city} | — | — | — | — | — |")
                    continue
                ap(f"| {win} | {city} | {b['k'] if b['k'] is not None else '제거'} | "
                   f"{b['m']} | {_s(b['corr'])} | {_n(b['h0'],1)} | {_n(b['C'],1)} |")
        ap("")
    ap("→ **규칙은 스케일 불변이 아니다.** 같은 k·m 을 써도 창을 바꾸면 적용 파라미터가 "
       "바뀌고, 부호 상관값도 따라 바뀐다. 규칙을 쓸 때는 '어느 창에서 계산한 Δh̄ 인가'를 "
       "반드시 함께 명시해야 한다. 게다가 창을 키울 때 Δh̄ 가 움직이는 **방향조차 사이트마다 "
       "반대**다(강남 40.4 → 29.1 감소, 브롱크스 7.5 → 10.7 증가). 즉 창 의존성은 상수 배율로 "
       "흡수되지 않는다.")
    ap("")
    ap("## 7b. 가설 검정 — C 는 대표높이에 비례하는가")
    ap("")
    ap("과제가 세운 가설은 `C = m·Δh̄` 다. 검정 지표는 **부호가 뒤집히는 임계 C**"
       "(corr(λp,vent) = 0 교차점)로 잡는다. 비례가설이 옳다면 두 사이트의 C_crit 비가 "
       "Δh̄ 비와 같아야 하고, 절대길이 가설이 옳다면 C_crit 비가 1 이어야 한다.")
    ap("")
    ap("> **왜 argmin C 를 쓰지 않는가** — corr 은 C 에 대해 단조증가라 어느 사이트든 "
       "허용격자의 하한을 고른다. 두 사이트가 같은 하한에 붙는 것을 '절대상수 지지'로 "
       "읽으면 격자 설정이 결론을 만든 셈이 된다. 임계점은 격자 하한에 의존하지 않는다.")
    ap("")
    ap("| h₀ 설정 | 사이트 | Δh̄ | 임계 C (corr=0) | 환산 m = C_crit/Δh̄ | Conf 계조 |")
    ap("|---|---|---|---|---|---|")
    for v in chyp["variants"]:
        for city, b in v["crit"].items():
            ap(f"| {v['h0_rule']} | {city} | {_n(b['dh_bar'],2)} m | "
               f"{_n(b['C_crit'],1)} m | {_n(b['m_crit'],2)} | "
               f"{'—' if b['lat_levels'] is None else b['lat_levels']} |")
    ap("")
    ap("`Conf 계조`가 1~2 면 임계 C 가 이미 협착항이 이진화되는 구간에 있다는 뜻이다 — "
       "값 자체보다 **두 사이트의 대소관계**를 읽어야 한다. h₀ → 0 행은 계조가 충분히 "
       "남아 있어 가장 신뢰할 만하다.")
    ap("")
    ap("| h₀ 설정 | C_crit 비 (고층/저층, 실측) | 비례가설의 예측 | 절대가설의 예측 | 판정 |")
    ap("|---|---|---|---|---|")
    for v in chyp["variants"]:
        if "ratio_C_crit" not in v:
            ap(f"| {v['h0_rule']} | — | — | — | {v['verdict']} |")
            continue
        ap(f"| {v['h0_rule']} | {v['ratio_C_crit']:.2f}배 | "
           f"{v['pred_proportional']:.2f}배 | 1.00배 | **{v['verdict']}** |")
    ap("")
    ap("비는 **방향을 살려** 고층(강남, Δh̄ 큼) ÷ 저층(브롱크스, Δh̄ 작음)으로 잡았다. "
       "max/min 으로 뭉개면 '크기는 맞는데 방향이 반대'인 경우를 지지로 오판한다.")
    ap("")
    inv = [v for v in chyp["variants"] if v.get("order_inverted")]
    rej = [v for v in chyp["variants"] if v.get("verdict", "").startswith("비례가설 기각")]
    ap(f"→ 세 h₀ 설정 **{len(rej)}개 모두에서 비례가설이 기각**된다"
       + (f" (그중 {len(inv)}개는 실측 비가 1 미만, 즉 예측과 **반대 방향**)" if inv else "")
       + ".")
    if inv:
        ap("")
        ap("방향이 반대라는 것이 결정적이다 — 비례가설은 '고층 사이트일수록 큰 C' 를 "
           "예측하는데, 실측은 **저층 사이트가 더 큰 임계 C 를 요구한다**"
           f"(예: h₀ → 0 에서 강남 {_n(chyp['variants'][2]['crit']['gangnam']['C_crit'],1)} m "
           f"< 브롱크스 {_n(chyp['variants'][2]['crit']['bronx']['C_crit'],1)} m). "
           "즉 `C = m·Δh̄` 규칙은 저층 도시에서 C 를 *줄이는데*, 부호를 고치려면 "
           "*늘려야* 한다. 가설은 지지되지 않을 뿐 아니라 **처방의 부호가 틀렸다.**")
    ap("")
    ap("이는 Conf 를 H/W 종횡비로 다시 쓰자는 8절의 제안과 정합적이다 — 그 경우 높이는 "
       "분자에 들어가고 분모 W 는 절대 가로폭이 되므로, '높이가 낮을수록 가속이 줄어든다'가 "
       "자동으로 성립한다. 지금 모델은 높이를 분모에도 분자에도 넣지 않은 채 측면 거리만 "
       "보기 때문에 저층고밀이 고층협곡과 구별되지 않는다.")
    ap("")
    ap("## 8. 권고")
    ap("")
    if feas:
        best = max(feas, key=lambda r: r["obj_poly_mean"])
        ap(f"- **권고: h₀ = {best['h0_label']} · C = {best['C_label']}**")
    else:
        ap("**단일 권고안을 제시하지 않는다.** 하드 제약 두 개가 공존 불가이기 때문이다. "
           "대신 무엇을 하려는지에 따라 갈라 쓴다.")
        ap("")
        ap("| 용도 | 권고 | 근거 |")
        ap("|---|---|---|")
        gbest = max(guard_ok, key=lambda r: r["obj_poly_mean"]) if guard_ok else None
        sbest = (max(sign_strict, key=lambda r: r["min_dr"]) if sign_strict
                 else (max(sign_ok, key=lambda r: r["min_dr"]) if sign_ok else None))
        if gbest:
            ap(f"| CFD 정합(논문 4장 검증) | {gbest['h0_label']} · {gbest['C_label']} | "
               f"min Δr {_s(gbest['min_dr'])}, poly r 평균 {_n(gbest['obj_poly_mean'])}. "
               f"단 corr 는 {_s(gbest['corr_gangnam'])}/{_s(gbest['corr_bronx'])} 로 "
               "여전히 양수 — 이 설정으로 환기 우열을 주장하면 안 된다 |")
        if sbest:
            ap(f"| 부호 정합(환기지수 해석) | {sbest['h0_label']} · {sbest['C_label']} | "
               f"corr {_s(sbest['corr_gangnam'])}/{_s(sbest['corr_bronx'])} 로 두 사이트 "
               f"모두 음수. 대가는 min Δr {_s(sbest['min_dr'])} "
               f"({sbest['binding_case']} 붕괴)"
               + (" · 적용 C 가 만드는 Conf 계조가 "
                  f"{sbest['lat_levels_min']}단계뿐이라 사실상 이진 지시자"
                  if sbest["C_coarse"] else "")
               + " |")
        ap("")
        ap("- 즉 **현행 모델형으로는 환기지수를 도시 간 비교에 쓸 수 없다**는 것이 이번 "
           "단계의 실질 결론이다. C 를 대표높이에 비례시키는 가설은 부호를 뒤집는 데 "
           "'기여'는 하지만(단독으로는 h₀ 만큼도 못 뒤집는다), 그 정도까지 C 를 줄이면 "
           "협착 가속항이 사실상 꺼져 협곡 재현이 무너진다.")
        ap("- **모델형을 바꾸지 않으면 해가 없다.** 이 결론이 가리키는 다음 수는 파라미터가 "
           "아니라 구조다: (i) Conf 를 '측면거리'가 아니라 '거리/높이 종횡비 H/W' 의 함수로 "
           "다시 쓰기 — 협곡은 H/W 가 커서 가속하고 저층고밀은 H/W 가 작아 가속하지 않게 "
           "되므로 두 요구가 충돌하지 않는다. (ii) 환기지수를 8방위 평균 풍속비 대신 "
           "체류시간·환기율 형태로 재정의하기. 둘 다 이번 단계의 범위 밖이다.")
    ap("")
    ap("## 9. 채택 시 논문에서 고쳐야 할 서술 (정정문 초안용)")
    ap("")
    for i, s in enumerate(meta["paper_fixes"], 1):
        ap(f"{i}. {s}")
    ap("")
    ap("## 10. 한계")
    ap("")
    for s in meta["limits"]:
        ap(f"- {s}")
    ap("")
    ap("---")
    ap("")
    ap(f"`research/validation/results.json` md5 = `{meta['results_md5']}` "
       f"({'불변 확인' if meta['results_md5_unchanged'] else '⚠ 변경됨'})")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


# ============================================================================
# 12. main
# ============================================================================
def _md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 16), b""):
            h.update(c)
    return h.hexdigest()


RESULTS_MD5_EXPECT = "d388db506c971e6cbe974bec78e50c1a"


def _jsonable(o):
    """numpy 스칼라/불리언/배열을 JSON 원시타입으로. (문자열로 뭉개지 않는다)"""
    if isinstance(o, (np.floating,)):
        v = float(o)
        return v if math.isfinite(v) else None
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, float) and not math.isfinite(o):
        return None
    return str(o)


def main():
    ap = argparse.ArgumentParser(description="h₀ × C 결합 재보정")
    ap.add_argument("--quick", action="store_true", help="보조창(1300 m) 생략")
    ap.add_argument("--no-poly", action="store_true", help="poly 조합 생략(빠름)")
    a = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    t_all = time.time()
    md5_before = _md5(RESULTS_JSON)

    print("[1] CFD 창 조합 로드 + (h₀,C) 성분분해 …")
    combos, n_new_cfd = load_combos(use_poly=not a.no_poly)
    print(f"    조합 {len(combos)}개")

    print("[2] 성분분해 항등 검증 (여러 (h₀,C) 프로브) …")
    ver = verify_decomposition(combos)
    print(f"    최대 절대오차 {max(v['max_abs_diff'] for v in ver):.3e} / "
          f"NaN 불일치 {sum(v['nan_mismatch'] for v in ver)} ({len(ver)} 프로브)")

    print("[3] morphology 창(2600 m) 성분분해 …")
    morphs = {c: build_morph_window(SITE_OF[c]) for c in CITIES}
    for c in CITIES:
        morphs[c]["site_key"] = c
    morphs = {c: morphs[c] for c in CITIES}
    b = {c: sign_corr(morphs[c], 110.0, 75.0) for c in CITIES}
    print("    현행(h₀=110,C=75) 재현: " + " / ".join(
        f"{c} corr={b[c][0]:+.4f} vent={b[c][1]:.4f} n={b[c][2]}" for c in CITIES))

    morphs_small = None
    if not a.quick:
        print("[3b] 보조창(1300 m) 성분분해 — 스케일 불변성 점검용 …")
        morphs_small = {c: build_morph_window(SITE_OF[c], radius=650.0) for c in CITIES}

    print("[4] 2D 스윕 …")
    rows = sweep2d(combos, morphs)
    write_sweep_csv(rows, os.path.join(OUT_DIR, "param_sweep.csv"))
    feas = [r for r in rows if r["feasible"]]
    guard_ok = [r for r in rows if r["guard_ok"]]
    sign_ok = [r for r in rows if r["sign_ok"]]
    print(f"    전체 {len(rows)} · 가드통과 {len(guard_ok)} · 부호통과 {len(sign_ok)} · "
          f"**교집합 {len(feas)}**")

    print("[5] 파레토 · 완화곡선 …")
    front = pareto_front(rows)
    relax = relaxation_curve(rows, [0.0, -0.01, -0.02, -0.05, -0.10, -0.15,
                                    -0.20, -0.30, -0.50, -1.0])
    signcost = sign_cost_curve(rows, [0.0, -0.05, -0.10, -0.20, -0.30, -0.40])

    print("[6] 스케일 불변성 · 항 단위 절제 …")
    scale = scale_check(combos, morphs, morphs_small)
    ablation = term_ablation(morphs)
    chyp = c_hypothesis_test(morphs)
    for r in ablation:
        print(f"    [절제] {r['name']:26s} corr={r['corr_gangnam']:+.4f}/"
              f"{r['corr_bronx']:+.4f}")

    print("[7] 후보 정밀평가 …")
    R = {r["id"]: r for r in H0_RULES}
    Cr = {r["id"]: r for r in C_RULES}
    picks = [("현행 A0", R["h110"], Cr["C75"], P0, "논문 baseline (h₀=110, C=75, 계수 동결)"),
             ("h0단독 권고", R["hk1.8"], Cr["C75"], P0, "선행 단계 권고안 — C 는 그대로"),
             ("h0+C 적응", R["hk1.8"], Cr["Cm1.5"], P0, "h₀·C 를 동시에 Δh̄ 에 비례"),
             ("정규화제거+C30", R["hnone"], Cr["Ca30"], P0, "[F6] 부호가 뒤집히는 조건")]
    # 가드 통과 중 실도시 최선 / 부호 통과 중 가드 최선 / 파레토 무릎을 자동 추가
    def _add(row, name, note):
        if row is None:
            return
        picks.append((name, R[row["h0_rule"]], Cr[row["C_rule"]], P0, note))
    _add(max(guard_ok, key=lambda r: r["obj_poly_mean"]) if guard_ok else None,
         "가드최선", "가드 통과 중 실도시 poly pearson 최대")
    sign_strict = [r for r in rows if r["sign_ok_strict"]]
    _add(max(sign_ok, key=lambda r: r["min_dr"]) if sign_ok else None,
         "부호최선", "부호 통과(느슨, corr<0) 중 가드 손실 최소")
    _add(max(sign_strict, key=lambda r: r["min_dr"]) if sign_strict else None,
         "부호최선(엄격)", f"두 사이트 corr ≤ {SIGN_STRICT} 중 가드 손실 최소")
    if feas:
        _add(max(feas, key=lambda r: r["obj_poly_mean"]), "제약만족최선",
             "가드+부호 동시 만족 중 실도시 poly pearson 최대")
    seen, uniq = set(), []
    for nm, hr, cr, coef, note in picks:
        k = (hr["id"], cr["id"])
        if k in seen:
            continue
        seen.add(k)
        uniq.append((nm, hr, cr, coef, note))
    cands = [evaluate_candidate(nm, hr, cr, coef, combos, morphs, note)
             for nm, hr, cr, coef, note in uniq]

    # 계수 재적합 변형 — '계수를 다시 맞추면 되지 않나'를 실측으로 닫는다
    print("[8] 계수 재적합 변형 …")
    fit_keys = [k for k in combos if combos[k]["w"] > 0]
    for nm, hr, cr, _, note in uniq:
        if nm in ("현행 A0",):
            continue
        try:
            coef = fit_coefs(combos, hr, cr, fit_keys)
        except Exception as e:
            print(f"    [warn] {nm} 재적합 실패: {e}")
            continue
        cands.append(evaluate_candidate(nm + "/재적합", hr, cr, coef, combos, morphs,
                                        note + " · 4계수 가중 nnls 재적합"))
    for c in cands:
        print(f"    [{c['id']:16s}] minΔr={c['guard']['min_dr']:+.3f}({c['guard']['binding']}) "
              f"corr={c['sign']['gangnam']['corr']:+.3f}/{c['sign']['bronx']['corr']:+.3f} "
              f"feasible={c['feasible']}")

    md5_after = _md5(RESULTS_JSON)
    meta = dict(
        generated_at=time.strftime("%Y-%m-%d %H:%M:%S"),
        elapsed_s=round(time.time() - t_all, 1),
        n_new_cfd=n_new_cfd,
        results_md5=md5_after,
        results_md5_unchanged=bool(md5_after == md5_before == RESULTS_MD5_EXPECT),
        guard_dr=GUARD_DR, paper_r=PAPER_R,
        c_max=C_MAX, c_floor=C_FLOOR, c_app_min=C_APP_MIN,
        coef_frozen=P0,
        morph=dict(radius_m=MORPH_R, grid_m=MORPH_GRID, raster_m=MORPH_RASTER,
                   dirs=list(MORPH_DIRS), slice_h=MORPH_SLICE,
                   n_cells={c: int(morphs[c]["ncell"] ** 2) for c in CITIES}),
        n_rows=len(rows), n_guard_ok=len(guard_ok), n_sign_ok=len(sign_ok),
        n_feasible=len(feas),
        paper_fixes=[
            "**환기지수 서술** — 논문이 ventilation_index/stagnation_potential 로 두 도시의 "
            "환기 우열을 비교한 부분은 철회해야 한다. 어떤 (h₀, C) 조합에서도 CFD 재현을 "
            "지키면서 corr(λp, vent) 를 음수로 만들 수 없었다.",
            "**h₀ = 110 m 의 지위** — 전역 물리상수가 아니라 강남 인스턴스의 동결값이다"
            "(웹앱은 이미 hScale = clamp(h_p98 × 1.2, 30, 220) 로 사이트 적응형).",
            "**C = 75 m 의 지위** — 마찬가지로 튜닝값이며, 저층고밀 도시에서는 거의 모든 셀이 "
            "협착 조건을 만족해 밀도–가속 사이에 인공 양의 상관을 만든다.",
            "**'C 를 대표높이에 비례시킨다'는 처방을 쓰지 말 것** — 부호가 뒤집히는 임계 C 를 "
            "사이트별로 재 보면 비례가설이 예측하는 크기 순서와 실측 순서가 반대다. "
            "비례 규칙은 저층 도시에서 C 를 줄이는데, 실제로 필요한 것은 늘리는 것이다.",
            "**적응형 규칙의 창 의존성** — h₀ = k·Δh̄ 를 쓴다면 Δh̄ 를 어느 창에서 계산했는지 "
            "명시해야 한다(520 m 창과 2600 m 창이 서로 다른 값을 준다).",
            "**wake_recall 서술** — 브롱크스 회복을 wake_recall 단독으로 주장하면 안 된다. "
            "decel_precision·진단 감속셀 비율과 함께 제시할 것.",
            "**부호역전의 원인 귀속** — 항 단위 절제 결과 양의 상관을 만드는 것은 협착 "
            "가속항(Conf) 단독이다. 따라서 이를 '파라미터 보정으로 해결 가능한 문제'로 "
            "서술해서는 안 되고, Conf 의 정의(측면거리 기반)가 저층고밀 도시에 부적합하다는 "
            "**모델형의 한계**로 서술해야 한다.",
        ],
        limits=[
            "CFD 기준장은 2D·풍향 270° 단일이고 검증창은 520 m 한 블록이다. 부호 목적함수는 "
            "8방위·2600 m 이므로 두 목적함수의 표본이 애초에 같지 않다.",
            "협곡 기준장은 '부분유효'(λ=0.557, 연속성 0.903)인데도 가드를 사실상 혼자 "
            "결정한다. 협곡 기준장 품질이 개선되면 파레토 곡선 전체가 이동할 수 있다.",
            "부호 목적함수는 corr(λp, vent) 라는 **선형 상관 하나**다. 비선형 의존이나 "
            "고층·저층 구간별 부호까지 보장하지 않는다.",
            f"C 는 lat_step(={DM.P['lat_step']:g} m) 보다 작아지면 Conf 가 항등 0 으로 퇴화하므로 "
            f"하한 {C_FLOOR:g} m 를 걸었다. 앱 이식 관점의 실질 하한은 3표본을 확보하는 "
            f"{C_APP_MIN:g} m 다.",
            "계수 재적합은 CFD 정합도(SSE)만 최소화한다. 부호 제약은 적합에 들어가지 않으므로 "
            "재적합이 부호를 개선한다는 보장이 없다(실측도 그렇다).",
            "부호를 뒤집는 조합 상당수는 적용 C 가 lat_step 의 0~2배라 Conf 가 퇴화하거나 "
            "이진화된다. 이 영역의 '성공'은 재보정이 아니라 항 제거에 가깝다 — "
            "스윕 CSV 의 C_degenerate·lat_levels_min 열로 구분해 두었다.",
            "부호 목적함수의 최적이 격자 끝과 C 하한에 붙어 절단(censored)돼 있다. "
            "즉 부호만 보면 '협착항을 최대한 꺼라'로 발산하므로, 부호 단독으로 파라미터를 "
            "고르는 것은 원리적으로 불가능하다.",
        ])

    out = dict(meta=meta, verify_decomposition=ver,
               rules=dict(h0=H0_RULES, C=C_RULES),
               baseline_reproduction={c: dict(corr=b[c][0], vent_mean=b[c][1],
                                              n_cells=b[c][2]) for c in CITIES},
               sweep_summary=dict(
                   n=len(rows), n_guard_ok=len(guard_ok), n_sign_ok=len(sign_ok),
                   n_sign_ok_strict=sum(1 for r in rows if r["sign_ok_strict"]),
                   n_feasible=len(feas),
                   n_feasible_strict=sum(1 for r in rows if r["feasible_strict"]),
                   n_C_degenerate=sum(1 for r in rows if r["C_degenerate"]),
                   sign_strict_threshold=SIGN_STRICT),
               pareto_front=front, relaxation_curve=relax, sign_cost_curve=signcost,
               scale_check=scale, term_ablation=ablation,
               c_proportionality_test=chyp, candidates=cands)
    with open(os.path.join(OUT_DIR, "param_candidates.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, default=_jsonable)

    write_summary(os.path.join(OUT_DIR, "summary_param.md"), rows, cands, front,
                  relax, signcost, scale, ver, meta, morphs, ablation, chyp)

    print(f"\n[완료] {meta['elapsed_s']}s")
    print(f"  dataset/out/param_sweep.csv        ({len(rows)}행)")
    print(f"  dataset/out/param_candidates.json  ({len(cands)}후보)")
    print(f"  dataset/out/summary_param.md")
    print(f"  results.json md5 {md5_after} "
          f"({'불변' if meta['results_md5_unchanged'] else '⚠ 변경'})")


if __name__ == "__main__":
    main()
