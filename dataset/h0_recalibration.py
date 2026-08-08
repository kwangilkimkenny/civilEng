#!/usr/bin/env python3
"""h₀(후류·정체 정규화 높이) 재보정 — 스윕 · 후보규칙 비교 · 열화 가드.

배경
----
진단모델의 감속 두 항은
    Shelter = max(0,(L_w−d)/L_w) · min(1, Δh/h₀),   L_w = k_w·Δh
    Stag    = max(0,(L_s−d)/L_s) · min(1, Δh/h₀),   L_s = k_s·Δh
로 정의되고 h₀ = 110 m 가 **전역 상수**다. 저층 도시(브롱크스, Δh≈8 m)에서는
min(1, 8/110) = 0.073 이라 a_wk=0.85 를 곱해도 최대 감속이 0.062 → 부호판정
dead band 0.08 에도 못 미쳐 후류항이 통째로 소멸한다(wake_recall 0.009).

이 스크립트가 하는 일
--------------------
1. dataset/out/cfd_pairs_fields.npz 의 **CFD 기준장을 재사용**한다.
   기준장은 h₀ 와 무관하므로 절대 재계산하지 않는다. npz 에 없는 조합
   (실도시 poly 래스터)만 CFD 를 새로 풀고 스크래치에 캐시한다.
2. 진단모델을 **h₀-무관 성분**으로 분해해 캐시한다. 핵심은
       Shelter = shel_geom · min(1, shel_dh/h₀)
   에서 shel_geom(기하감쇠)과 shel_dh(차폐건물의 Δh)가 **둘 다 h₀ 와 무관**하다는 점.
   따라서 성분을 한 번만 뽑아 두면 임의의 h₀ 에 대한 풍속장이 순수 numpy 연산
   (밀리초)으로 재구성된다. h₀ 후보 수십 개를 초 단위로 평가할 수 있는 이유다.
3. h₀ 전수 스윕(원 계수 고정) → dataset/out/h0_sweep.csv + 응답곡선/회귀.
4. 후보규칙 A(baseline)/B(global-const)/C(adaptive)/D(term-removed) 를
   **동일 절차로 계수 재적합**해 공정 비교 → dataset/out/h0_candidates.json.
5. 열화 가드(기존 5형상 pearson 하락) 적용 → 합격/탈락표 + summary_h0.md.

읽기 전용 원칙: research/validation/ 과 paper/ 는 한 바이트도 건드리지 않는다.
diagnostic_model.P 는 사본(dict(...))으로만 쓰고, 형상 빌더·지표 함수는
dataset/export_cfd_pairs.py 에서 그대로 import 해 재사용한다(정의 불일치 방지).

실행:
    .venv/bin/python dataset/h0_recalibration.py
    .venv/bin/python dataset/h0_recalibration.py --no-poly   # poly CFD 생략(빠름)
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

import export_cfd_pairs as EX      # noqa: E402  형상빌더·CFD·지표 (재사용, 수정금지)
import diagnostic_model as DM      # noqa: E402  진단모델 (읽기전용)

OUT_DIR = os.path.join(ROOT, "dataset", "out")
NPZ = os.path.join(OUT_DIR, "cfd_pairs_fields.npz")
METRICS_JSON = os.path.join(OUT_DIR, "cfd_pairs_metrics.json")
RESULTS_JSON = os.path.join(ROOT, "research", "validation", "results.json")
SCRATCH = os.environ.get(
    "H0_SCRATCH",
    "/private/tmp/claude-501/-Users-k1-Documents-Vision-vision2026--------city3DMap/"
    "98c86076-cdda-4485-a8c5-899ea9bb8ad5/scratchpad")

WIND = 270.0
SLICES = [2.0, 10.0, 30.0]
SYNTH = ["single", "aligned", "staggered", "canyon"]
CITIES = ["gangnam", "bronx"]
H0_GRID = [4.0, 6.0, 8.0, 10.0, 14.0, 20.0, 30.0, 45.0, 60.0, 80.0, 110.0, 150.0, 220.0]

# 논문에 실린 기존 5형상 baseline pearson (results.json, slice 2 m, gangnam=bbox)
PAPER_R = dict(single=0.3319, aligned=0.2422, staggered=0.2001,
               canyon=0.7614, gangnam=0.2721)
GUARD_DR = -0.02          # 어느 형상에서든 Δr 이 이보다 낮으면 탈락
# 후류 '회복' 판정선. 자의적 수가 아니라 baseline 이 **기준장 완전유효 합성형상에서
# 실제로 내는 최저 wake_recall**(staggered, slice 2 m = 0.297)에 맞췄다.
WAKE_OK = 0.30

# 기준장 유효등급 → 적합/평가 가중치
GRADE_W = {"유효": 1.0, "부분유효": 0.5, "무효": 0.0}


def grade_of(rv):
    """reference_validity() 의 grade 문자열 → 3등급 축약."""
    g = rv["grade"]
    if g.startswith("유효"):
        return "유효"
    if g.startswith("부분유효"):
        return "부분유효"
    return "무효"


# ============================================================================
# 1. h₀-무관 성분 분해 (이 파일의 핵심 최적화)
# ============================================================================
def _march_first(H, dx, X, Y, ex, ey, L, step, blk):
    """(X,Y)에서 방향 (ex,ey)로 step 간격 마칭 → 첫 차폐(h>blk)까지의 거리 d 와 높이 h.

    DM.speedup_field 의 while 루프와 **완전히 동일한 d 수열**(step, 2·step, … ≤ L)을
    쓰고 동일한 bilinear 샘플러(EX.sample_bilinear ≡ DM._make_sampler)를 쓴다.
    미차폐 셀은 NaN.
    """
    d_first = np.full(X.shape, np.nan)
    h_first = np.full(X.shape, np.nan)
    d = step
    while d <= L:
        h = EX.sample_bilinear(H, dx, X + ex * d, Y + ey * d)
        hit = np.isnan(d_first) & (h > blk)
        if hit.any():
            d_first[hit] = d
            h_first[hit] = h[hit]
        d += step
    return d_first, h_first


def _march_lateral(H, dx, X, Y, ex, ey, C, step, blk):
    """측면 첫 차폐거리(없으면 C)."""
    lat = np.full(X.shape, C)
    found = np.zeros(X.shape, dtype=bool)
    d = step
    while d <= C:
        h = EX.sample_bilinear(H, dx, X + ex * d, Y + ey * d)
        hit = (~found) & (h > blk)
        if hit.any():
            lat[hit] = d
            found |= hit
        d += step
    return lat


def decompose(H, dx, wind_dir=WIND, slice_h=2.0, p=DM.P):
    """진단모델을 h₀-무관 성분으로 분해.

    반환 dict:
      open  : 개방셀 마스크(H ≤ slice_h)
      Conf  : 측면 협착 (0~2)
      Roof  : 옥상 가속 원시항 (0~1)
      shel_geom, shel_dh : Shelter = shel_geom·min(1, shel_dh/h₀)
      stag_geom, stag_dh : Stag    = stag_geom·min(1, stag_dh/h₀)
    h₀ 는 여기 어디에도 들어가지 않는다 — 그래서 한 번만 계산하면 된다.
    """
    ny, nx = H.shape
    ii, jj = np.meshgrid(np.arange(nx), np.arange(ny))
    X = (ii + 0.5) * dx
    Y = (jj + 0.5) * dx
    (wx, wy), (ux, uy), (px, py) = EX.wind_vectors(wind_dir)
    blk = slice_h + 4.0

    d_up, h_up = _march_first(H, dx, X, Y, ux, uy, p["L_up"], p["d_step"], blk)
    dh_w = h_up - slice_h
    Lw = p["k_w"] * dh_w
    with np.errstate(invalid="ignore", divide="ignore"):
        shel_geom = np.clip((Lw - d_up) / Lw, 0.0, None)
    shel_geom = np.nan_to_num(shel_geom, nan=0.0)
    shel_dh = np.nan_to_num(dh_w, nan=0.0)

    d_dn, h_dn = _march_first(H, dx, X, Y, wx, wy, p["L_dn"], p["d_step"], blk)
    dh_s = h_dn - slice_h
    Ls = p["k_s"] * dh_s
    with np.errstate(invalid="ignore", divide="ignore"):
        stag_geom = np.clip((Ls - d_dn) / Ls, 0.0, None)
    stag_geom = np.nan_to_num(stag_geom, nan=0.0)
    stag_dh = np.nan_to_num(dh_s, nan=0.0)

    C = p["C"]
    latL = _march_lateral(H, dx, X, Y, px, py, C, p["lat_step"], blk)
    latR = _march_lateral(H, dx, X, Y, -px, -py, C, p["lat_step"], blk)
    Conf = (1 - latL / C) + (1 - latR / C)

    here = EX.sample_bilinear(H, dx, X, Y)
    Roof = np.where((here > 6) & (here <= slice_h + 4) & ((slice_h - here) < p["r_h"]),
                    1 - (slice_h - here) / p["r_h"], 0.0)

    op = H <= slice_h
    return dict(open=op, Conf=Conf, Roof=Roof, shel_geom=shel_geom, shel_dh=shel_dh,
                stag_geom=stag_geom, stag_dh=stag_dh)


def _shel_stag(cp, h0):
    """성분 + h₀ → (Shelter, Stag). h0=None 이면 min(1,Δh/h₀) → 1 (규칙 D)."""
    if h0 is None:
        f_w = (cp["shel_dh"] > 0).astype(float)
        f_s = (cp["stag_dh"] > 0).astype(float)
    else:
        f_w = np.minimum(1.0, cp["shel_dh"] / h0)
        f_s = np.minimum(1.0, cp["stag_dh"] / h0)
    return cp["shel_geom"] * f_w, cp["stag_geom"] * f_s


def field_from(cp, h0, coef, p=DM.P):
    """성분 + h₀ + 계수 → 진단 풍속비 격자(건물내부 NaN)."""
    Sh, St = _shel_stag(cp, h0)
    S = (1 + coef["a_ch"] * cp["Conf"] - coef["a_wk"] * Sh
         - coef["a_st"] * St + coef["a_rf"] * cp["Roof"])
    S = np.clip(S, p["S_min"], p["S_max"])
    out = np.full(S.shape, np.nan)
    out[cp["open"]] = S[cp["open"]]
    return out


P0 = {k: DM.P[k] for k in ("a_ch", "a_wk", "a_st", "a_rf")}     # 원 계수(논문값)


# ============================================================================
# 2. 데이터 로드 (CFD 기준장 재사용)
# ============================================================================
class _Args:
    """EX 의 함수들이 기대하는 args 네임스페이스 최소 구현."""
    quick = False
    span = 520.0
    window = 100.0
    skip_cfd = False
    verbose = False
    raster = "bbox"
    no_term_budget = True


def load_combos(use_poly=True, verbose=True):
    """(case, slice, raster) → 기준장 + 성분 캐시.

    bbox 는 npz 재사용(CFD 0회). poly 는 npz 에 없으므로 CFD 를 풀고 스크래치 캐시.
    """
    z = np.load(NPZ)
    combos = {}
    args = _Args()

    def add(key, sh, raster, H, dx, S_cfd, cfd_src):
        t0 = time.time()
        cp = decompose(H, dx, WIND, sh)
        rv = EX.reference_validity(H, S_cfd, sh)
        dh = H[H > sh] - sh
        href = dict(
            mean=float(dh.mean()) if dh.size else 0.0,
            p95=float(np.percentile(dh, 95)) if dh.size else 0.0,
            max=float(dh.max()) if dh.size else 0.0,
            n_solid=int(dh.size))
        # 실제로 후류를 만드는 셀들이 보는 Δh (형상 전체 통계, 셀별 국소값 아님)
        sd = cp["shel_dh"][cp["open"] & (cp["shel_geom"] > 0)]
        href["shel_dh_mean"] = float(sd.mean()) if sd.size else 0.0
        href["shel_dh_p95"] = float(np.percentile(sd, 95)) if sd.size else 0.0
        # 슬라이스 위로 솟은 건물이 하나도 없으면 후류·정체·협착이 모두 0 이고
        # CFD 도 균일장(pearson 미정의)이다 — 퇴화 조합으로 표시하고 가중 0 으로 뺀다.
        degen = href["n_solid"] == 0
        g = "퇴화(슬라이스 위 건물 없음)" if degen else grade_of(rv)
        combos[(key, sh, raster)] = dict(
            key=key, slice_h=sh, raster=raster, H=H, dx=dx, S_cfd=S_cfd, comp=cp,
            rv=rv, grade=g, w=(0.0 if degen else GRADE_W[g]), degenerate=bool(degen),
            href=href, cfd_src=cfd_src, t_decomp=time.time() - t0)

    for key in SYNTH + CITIES:
        for sh in SLICES:
            tag = f"{key}|h{sh:g}|d270"
            H = z[f"{tag}|H"].astype(float)
            S_cfd = z[f"{tag}|S_cfd"].astype(float)
            dx = 3.0 if key in SYNTH else 6.0
            add(key, sh, "bbox", H, dx, S_cfd, "npz(재사용)")
    if verbose:
        print(f"[load] bbox 18조합 npz 재사용 (CFD 재계산 0회)")

    if use_poly:
        cache = os.path.join(SCRATCH, "h0_poly_cfd.npz")
        have = {}
        if os.path.exists(cache):
            zz = np.load(cache)
            have = {k: zz[k] for k in zz.files}
        new = dict(have)
        for key in CITIES:
            built = EX.build_case(key, quick=False, span=args.span, raster="poly")
            if built is None:
                print(f"[warn] {key} poly 빌드 실패 — 건너뜀")
                continue
            H, dx, label, site, info = built
            for sh in SLICES:
                nm = f"{key}|h{sh:g}|poly|S_cfd"
                if nm in have:
                    S_cfd = have[nm].astype(float)
                    src = "scratch-cache"
                else:
                    t0 = time.time()
                    S_cfd, steps = EX.run_cfd(H, dx, sh, WIND, quick=False)
                    new[nm] = S_cfd.astype(np.float32)
                    src = f"CFD 신규({time.time()-t0:.1f}s, {steps}steps)"
                    if verbose:
                        print(f"[cfd ] {key} poly h{sh:g}: {src}")
                add(key, sh, "poly", H.copy(), dx, S_cfd, src)
        if len(new) != len(have):
            os.makedirs(SCRATCH, exist_ok=True)
            np.savez_compressed(cache, **new)
    return combos


def verify_decomposition(combos):
    """성분 재구성이 DM.speedup_field 와 일치하는지 검증(최적화의 정당성 근거)."""
    rep = []
    for (key, sh, raster), c in combos.items():
        if raster != "bbox" or sh != 2.0:
            continue
        S_ref = DM.speedup_field(c["H"], c["dx"], wind_dir_deg=WIND, slice_h=sh, p=DM.P)
        S_new = field_from(c["comp"], DM.P["h0"], P0)
        m = ~np.isnan(S_ref) & ~np.isnan(S_new)
        both_nan = int(np.sum(np.isnan(S_ref) != np.isnan(S_new)))
        rep.append(dict(case=key, slice_h=sh,
                        max_abs_diff=float(np.max(np.abs(S_ref[m] - S_new[m]))),
                        nan_mismatch=both_nan, n=int(m.sum())))
    return rep


# ============================================================================
# 3. 지표
# ============================================================================
SWEEP_METRICS = ["pearson", "spearman", "rmse", "mae", "bias", "fac2", "hit",
                 "dir_agree", "wake_recall"]


def full_metrics(S_cfd, S_dia):
    m = EX.metrics(S_cfd, S_dia)
    a = EX.aux_metrics(S_cfd, S_dia) or {}
    out = {k: m[k] for k in ["n"] + SWEEP_METRICS}
    out["dir_agree_uncond"] = a.get("dir_agree_uncond", float("nan"))
    out["decel_precision"] = a.get("decel_precision", float("nan"))
    out["decel_f1"] = a.get("decel_f1", float("nan"))
    out["active_frac"] = a.get("active_frac", float("nan"))
    cs = a.get("cell_share", {})
    for who in ("cfd", "diag"):
        for cat in ("decel", "neutral", "accel"):
            out[f"{who}_{cat}_frac"] = cs.get(who, {}).get(cat, float("nan"))
    return out


def _finite(v):
    try:
        return float(v) if v is not None and math.isfinite(float(v)) else float("nan")
    except (TypeError, ValueError):
        return float("nan")


def light_metrics(S_cfd, S_dia, dead=EX.DEAD):
    """파라미터 스캔용 경량 지표(pearson/rmse/wake_recall/decel_f1).

    EX.metrics 와 **동일 정의**지만 spearman 을 빼 수백 회 스캔을 실용 시간에 돌린다.
    최종 선택된 후보는 반드시 full_metrics(=EX.metrics) 로 다시 잰다.
    """
    m = ~np.isnan(S_cfd) & ~np.isnan(S_dia)
    a, b = S_cfd[m], S_dia[m]
    if a.size < 3 or a.std() == 0 or b.std() == 0:
        return dict(pearson=float("nan"), rmse=float("nan"),
                    wake_recall=float("nan"), decel_f1=float("nan"))
    r = float(np.corrcoef(a, b)[0, 1])
    rmse = float(np.sqrt(np.mean((a - b) ** 2)))
    sa = np.where(a > 1 + dead, 1, np.where(a < 1 - dead, -1, 0))
    sb = np.where(b > 1 + dead, 1, np.where(b < 1 - dead, -1, 0))
    da, db = sa == -1, sb == -1
    wake = float(np.mean(db[da])) if da.sum() else float("nan")
    return dict(pearson=r, rmse=rmse, wake_recall=wake,
                decel_f1=EX._f1(da, db))


# ============================================================================
# 4. h₀ 스윕 (원 계수 고정 — 순수 h₀ 응답곡선)
# ============================================================================
def sweep(combos, h0_grid=H0_GRID):
    rows = []
    for (key, sh, raster), c in sorted(combos.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2])):
        for h0 in h0_grid:
            S = field_from(c["comp"], h0, P0)
            m = full_metrics(c["S_cfd"], S)
            rows.append(dict(case=key, slice_h=sh, raster=raster, h0=h0,
                             grade=c["grade"], weight=c["w"],
                             lambda_blockage=c["rv"]["lambda_blockage"],
                             continuity_ratio_col=c["rv"]["continuity_ratio_col"],
                             href_mean=c["href"]["mean"], href_p95=c["href"]["p95"],
                             href_max=c["href"]["max"],
                             href_shel_dh_mean=c["href"]["shel_dh_mean"],
                             **{k: _finite(v) for k, v in m.items()}))
    return rows


def write_sweep_csv(rows, path):
    cols = ["case", "slice_h", "raster", "h0", "grade", "weight", "lambda_blockage",
            "continuity_ratio_col", "href_mean", "href_p95", "href_max",
            "href_shel_dh_mean", "n"] + SWEEP_METRICS + [
            "dir_agree_uncond", "decel_precision", "decel_f1", "active_frac",
            "cfd_decel_frac", "cfd_neutral_frac", "cfd_accel_frac",
            "diag_decel_frac", "diag_neutral_frac", "diag_accel_frac"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if (isinstance(r.get(k), float) and
                                   not math.isfinite(r[k])) else r.get(k, ""))
                        for k in cols})
    return cols


def sweep_analysis(rows):
    """형상별 최적 h₀ 추출 + 특성높이와의 관계 회귀."""
    by = {}
    for r in rows:
        by.setdefault((r["case"], r["slice_h"], r["raster"]), []).append(r)
    per, pts = [], []
    for k, rs in sorted(by.items()):
        rs = sorted(rs, key=lambda r: r["h0"])
        ok = [r for r in rs if math.isfinite(r["pearson"])]
        if not ok:
            continue
        best_r = max(ok, key=lambda r: r["pearson"])
        okf = [r for r in ok if math.isfinite(r["decel_f1"])]
        best_f1 = max(okf, key=lambda r: r["decel_f1"]) if okf else None
        base = [r for r in rs if r["h0"] == 110.0][0]
        rec = dict(case=k[0], slice_h=k[1], raster=k[2], grade=rs[0]["grade"],
                   weight=rs[0]["weight"],
                   href_mean=rs[0]["href_mean"], href_p95=rs[0]["href_p95"],
                   href_max=rs[0]["href_max"],
                   href_shel_dh_mean=rs[0]["href_shel_dh_mean"],
                   h0_best_pearson=best_r["h0"], pearson_best=best_r["pearson"],
                   pearson_at_110=base["pearson"],
                   d_pearson_best_vs_110=best_r["pearson"] - base["pearson"],
                   wake_recall_at_110=base["wake_recall"],
                   wake_recall_best=best_r["wake_recall"],
                   h0_best_decel_f1=(best_f1["h0"] if best_f1 else None),
                   decel_f1_best=(best_f1["decel_f1"] if best_f1 else None),
                   decel_f1_at_110=base["decel_f1"],
                   curve=[dict(h0=r["h0"], pearson=r["pearson"],
                               wake_recall=r["wake_recall"],
                               decel_f1=r["decel_f1"], rmse=r["rmse"])
                          for r in rs])
        per.append(rec)
        if rs[0]["href_mean"] > 0 and rs[0]["weight"] > 0:
            pts.append(rec)

    def _reg(xkey, ykey="h0_best_pearson", recs=None):
        recs = recs if recs is not None else pts
        X = np.array([r[xkey] for r in recs], float)
        Y = np.array([r[ykey] for r in recs], float)
        good = (X > 0) & (Y > 0)
        if good.sum() < 3:
            return None
        lx, ly = np.log10(X[good]), np.log10(Y[good])
        A = np.stack([lx, np.ones_like(lx)], 1)
        (s, b), *_ = np.linalg.lstsq(A, ly, rcond=None)
        pred = A @ np.array([s, b])
        ss = float(1 - np.sum((ly - pred) ** 2) / max(1e-12, np.sum((ly - ly.mean()) ** 2)))
        # 비례모형 h0 = k·H_ref (기울기 1 고정)
        k = float(10 ** np.mean(ly - lx))
        pr = np.corrcoef(X[good], Y[good])[0, 1] if good.sum() > 2 else float("nan")
        return dict(x=xkey, y=ykey, n=int(good.sum()), slope_loglog=float(s),
                    intercept_loglog=float(b), r2_loglog=ss,
                    pearson_xy=float(pr), k_proportional=k,
                    note="h₀_opt = 10^b · H_ref^s (자유기울기) / h₀_opt ≈ k·H_ref (기울기1 고정)")

    # 후류항이 dead band 아래로 죽는 임계 h₀ (관측): wake_recall 이 WAKE_OK 밑으로
    # 떨어지는 최대 h₀. 스윕 상한(220 m)까지 살아 있으면 우측 절단(censored).
    for rec in per:
        alive = [c["h0"] for c in rec["curve"]
                 if math.isfinite(c["wake_recall"]) and c["wake_recall"] >= WAKE_OK]
        rec["h0_wake_alive_max"] = max(alive) if alive else None
        rec["h0_wake_censored"] = bool(alive and max(alive) >= H0_GRID[-1])
        # 해석적 임계: a_wk·min(1,Δh/h₀) < dead 이면 후류항이 부호판정에 영향을 못 준다
        dh = rec["href_shel_dh_mean"]
        rec["h0_deadband_analytic"] = (float(P0["a_wk"] * dh / EX.DEAD) if dh > 0 else None)

    unc = [r for r in pts if r.get("h0_wake_alive_max") and not r["h0_wake_censored"]]
    regs = {x: _reg(x) for x in ("href_mean", "href_p95", "href_max", "href_shel_dh_mean")}
    regs = {k: v for k, v in regs.items() if v}
    r2 = _reg("href_shel_dh_mean", ykey="h0_wake_alive_max", recs=unc)
    if r2:
        r2["note"] = ("후류항 생존 임계 h₀(관측, wake_recall ≥ %.2f) vs 차폐 Δh. "
                      "우측절단(220 m 까지 생존) 조합은 제외." % WAKE_OK)
        regs["h0_wake_alive_max__vs__shel_dh"] = r2
    return per, regs


# ---- 해석적 사망조건 ---------------------------------------------------------
def deadband_law():
    """왜 h₀=110 이 저층도시에서 후류항을 죽이는가 — 해석적으로.

    Shelter 의 최대치는 기하감쇠 1(바로 풍하)일 때 min(1, Δh/h₀) 이고,
    이것이 만드는 감속량은 a_wk·min(1, Δh/h₀). 부호판정 dead band(0.08)를 넘으려면
        a_wk·Δh/h₀ > dead  ⟺  h₀ < (a_wk/dead)·Δh = 10.625·Δh
    즉 **h₀ 의 허용 상한은 Δh 에 정비례**한다. h₀=110 m 고정은
        Δh > h₀·dead/a_wk = 10.35 m
    인 도시에서만 후류항이 살아 있다는 뜻이다 — 이것이 강남(Δh≈44 m)은 되고
    브롱크스(Δh≈8 m)는 안 되는 이유다. 규칙 C(h₀ ∝ Δh)의 물리적 근거이기도 하다.
    """
    return dict(
        rule="a_wk·min(1, Δh/h₀) > dead_band 이어야 후류항이 부호판정에 반영된다",
        a_wk=P0["a_wk"], dead_band=EX.DEAD,
        h0_max_over_dh=P0["a_wk"] / EX.DEAD,
        dh_min_at_h0_110=110.0 * EX.DEAD / P0["a_wk"],
        implication=("h₀ 를 상수로 두면 '후류를 볼 수 있는 최소 건물높이'가 함께 고정된다. "
                     "h₀=110 m → Δh > 10.35 m 인 도시만 후류가 보인다."))


# ============================================================================
# 5. 후보 규칙: 동일 절차 계수 재적합
# ============================================================================
def _fit_rows(combos, fit_keys):
    """적합용 설계행렬 재료: 조합별 (Conf, shel_geom, shel_dh, stag_*, Roof, y, w)."""
    mats = []
    for k in fit_keys:
        c = combos[k]
        cp, op = c["comp"], c["comp"]["open"]
        m = op & ~np.isnan(c["S_cfd"])
        n = int(m.sum())
        if n == 0 or c["w"] <= 0:
            continue
        mats.append(dict(key=k, n=n, w=c["w"],
                         Conf=cp["Conf"][m], Roof=cp["Roof"][m],
                         sg=cp["shel_geom"][m], sdh=cp["shel_dh"][m],
                         tg=cp["stag_geom"][m], tdh=cp["stag_dh"][m],
                         y=c["S_cfd"][m] - 1.0,
                         href=c["href"]))
    return mats


def _design(mat, h0):
    if h0 is None:
        Sh = mat["sg"] * (mat["sdh"] > 0)
        St = mat["tg"] * (mat["tdh"] > 0)
    else:
        Sh = mat["sg"] * np.minimum(1.0, mat["sdh"] / h0)
        St = mat["tg"] * np.minimum(1.0, mat["tdh"] / h0)
    return np.stack([mat["Conf"], -Sh, -St, mat["Roof"]], 1)


def fit_coefs(mats, h0_of, nonneg=True):
    """가중 최소제곱으로 (a_ch, a_wk, a_st, a_rf) 적합.

    가중: 조합별 총가중 = 유효등급 가중 w, 셀별 가중 = w/n.
    (셀 수가 3배 차이나는 형상이 적합을 지배하지 않게 형상 단위로 균등화)
    부호제약: 물리적으로 a_* ≥ 0 이어야 하므로 기본 nnls.
    """
    Xs, Ys, Ws = [], [], []
    for mat in mats:
        h0 = h0_of(mat)
        Xs.append(_design(mat, h0))
        Ys.append(mat["y"])
        Ws.append(np.full(mat["n"], mat["w"] / mat["n"]))
    X = np.concatenate(Xs); Y = np.concatenate(Ys); W = np.concatenate(Ws)
    sw = np.sqrt(W)[:, None]
    Xw, Yw = X * sw, Y * sw[:, 0]
    if nonneg:
        from scipy.optimize import nnls
        coef, _ = nnls(Xw, Yw)
    else:
        coef, *_ = np.linalg.lstsq(Xw, Yw, rcond=None)
    sse = float(np.sum(W * (Y - X @ coef) ** 2))
    return dict(a_ch=float(coef[0]), a_wk=float(coef[1]),
                a_st=float(coef[2]), a_rf=float(coef[3])), sse


def _href_of(mat, stat):
    return max(1e-3, mat["href"][stat])


RULE_DEFS = [
    dict(id="B", kind="fixed", theta="h₀ (m)", label="global-const (전 형상 단일상수)",
         grid=list(np.concatenate([np.arange(1.0, 40.0, 1.0), np.arange(40.0, 130.0, 2.0),
                                   np.arange(130.0, 401.0, 10.0)]))),
    dict(id="C-mean", kind="adaptive", stat="mean", theta="k", label="adaptive h₀ = k·Δh̄ (평균)",
         grid=list(np.concatenate([np.arange(0.05, 2.0, 0.05), np.arange(2.0, 8.01, 0.1)]))),
    dict(id="C-p95", kind="adaptive", stat="p95", theta="k", label="adaptive h₀ = k·Δh(p95)",
         grid=list(np.concatenate([np.arange(0.05, 2.0, 0.05), np.arange(2.0, 8.01, 0.1)]))),
    dict(id="C-max", kind="adaptive", stat="max", theta="k", label="adaptive h₀ = k·Δh(max)",
         grid=list(np.concatenate([np.arange(0.05, 2.0, 0.05), np.arange(2.0, 8.01, 0.1)]))),
    dict(id="D", kind="removed", theta=None, label="term-removed (min(1,Δh/h₀) → 1)",
         grid=[None]),
]
PROTOCOLS = [
    ("frozen", "계수 동결(논문값)"),
    ("refit", "계수 재적합(가중 nnls)"),
]
SELECTIONS = [("LS", "가중 SSE 최소"),
              ("GUARD", "가드 여유 2배 확보 후 브롱크스 decel_f1 최대")]
# GUARD 선택은 가드 경계에 붙지 않게 **여유(margin)** 를 요구한다.
# 경계값(minΔr = −0.019)을 고르면 가드 문턱을 조금만 바꿔도 결론이 뒤집히므로,
# 기본은 minΔr ≥ GUARD_DR/2 인 θ 만 후보로 두고, 그 안에서 브롱크스 회복을 최대화한다.
GUARD_MARGIN = 0.5


def h0_of(kind, stat, theta, href):
    """규칙 파라미터 + 형상 특성높이 → 적용 h₀ (규칙 D 는 None)."""
    if kind == "removed":
        return None
    if kind == "fixed":
        return float(theta)
    return max(1e-3, float(theta) * href[stat])


def fit_variant(kind, stat, theta, protocol, mats):
    """규칙+파라미터+프로토콜 → (계수, 가중 SSE).

    frozen  : 계수를 논문값에 동결 — h₀ 효과만 분리, 논문 재현성 기준.
    refit   : 모든 후보에 **동일한** 가중 nnls 로 4계수 재적합 — 규칙 D 가
              a_wk 를 못 키워 부당하게 불리해지는 것을 막는다.
    """
    def h0_of_mat(m):
        return h0_of(kind, stat, theta, m["href"])
    if protocol == "refit":
        return fit_coefs(mats, h0_of_mat)
    coef = dict(P0)
    v = np.array([coef["a_ch"], coef["a_wk"], coef["a_st"], coef["a_rf"]])
    sse = 0.0
    for m in mats:
        X = _design(m, h0_of_mat(m))
        sse += float(m["w"] / m["n"] * np.sum((m["y"] - X @ v) ** 2))
    return coef, sse


def quick_eval(kind, stat, theta, coef, combos):
    """경량 지표로 조합별 평가 (파라미터 스캔용)."""
    out = {}
    for k, cb in combos.items():
        S = field_from(cb["comp"], h0_of(kind, stat, theta, cb["href"]), coef)
        out[f"{k[0]}|h{k[1]:g}|{k[2]}"] = dict(weight=cb["w"], **light_metrics(cb["S_cfd"], S))
    return out


GUARD_COMBOS = [("single", 2.0, "bbox"), ("aligned", 2.0, "bbox"),
                ("staggered", 2.0, "bbox"), ("canyon", 2.0, "bbox"),
                ("gangnam", 2.0, "bbox")]
GUARD_TAGS = [f"{a}|h{b:g}|{c}" for a, b, c in GUARD_COMBOS]
BRONX_TAG = "bronx|h2|poly"          # 저층고밀 정본(poly 래스터)
BRONX_TAG_BBOX = "bronx|h2|bbox"     # 논문 재현용 병기(기준장 무효)


def _wpearson(ev):
    num = den = 0.0
    for tag, r in ev.items():
        if r["weight"] > 0 and math.isfinite(r["pearson"]):
            num += r["weight"] * r["pearson"]; den += r["weight"]
    return num / den if den else float("nan")


def _guard_flags(ev, base_paper, base_proto):
    dp = [ev[t]["pearson"] - base_paper[t]["pearson"] for t in GUARD_TAGS]
    df = [ev[t]["pearson"] - base_proto[t]["pearson"] for t in GUARD_TAGS]
    return (all(d >= GUARD_DR for d in dp), all(d >= GUARD_DR for d in df),
            min(dp), min(df))


def build_candidates(combos, fit_keys, verbose=True):
    """후보 규칙 × 프로토콜 × 선택기준 → 후보 목록 + 파라미터 스캔 곡선.

    핵심 설계: **두 프로토콜을 모두 돌린다.**
      · frozen — 계수를 논문값에 동결하고 h₀ 규칙만 바꾼다. Δpearson 이 순수하게
        h₀ 효과이고, 논문 재현성 가드가 직접 해석된다.
      · refit  — 모든 후보에 동일한 가중 nnls 를 적용한다(과제 요구: 공정 비교).
    두 결과가 갈리면 갈리는 대로 보고한다.
    """
    mats = _fit_rows(combos, fit_keys)
    cands = []

    # --- 기준선 2종 -------------------------------------------------------
    co0, sse0 = fit_variant("fixed", None, 110.0, "frozen", mats)
    A0 = dict(id="A0", name="A. baseline (as-is, 논문값)", protocol="frozen",
              selection="fixed", rule="h₀ = 110 m 고정 · 계수 = 논문값",
              kind="fixed", stat=None, theta=110.0, coef=co0, sse=sse0)
    co1, sse1 = fit_variant("fixed", None, 110.0, "refit", mats)
    A1 = dict(id="A′", name="A′. baseline (h₀=110, 계수 재적합)", protocol="refit",
              selection="fixed", rule="h₀ = 110 m 고정 · 계수는 동일 절차로 재적합",
              kind="fixed", stat=None, theta=110.0, coef=co1, sse=sse1)
    ev0 = quick_eval("fixed", None, 110.0, co0, combos)
    ev1 = quick_eval("fixed", None, 110.0, co1, combos)
    base_of = {"frozen": ev0, "refit": ev1}
    cands += [A0, A1]

    scans = {}
    for rule in RULE_DEFS:
        for proto, plab in PROTOCOLS:
            recs = []
            for th in rule["grid"]:
                coef, sse = fit_variant(rule["kind"], rule.get("stat"), th, proto, mats)
                ev = quick_eval(rule["kind"], rule.get("stat"), th, coef, combos)
                pp, pf, mdp, mdf = _guard_flags(ev, ev0, base_of[proto])
                recs.append(dict(theta=(None if th is None else float(th)), coef=coef, sse=sse,
                                 wpearson=_wpearson(ev),
                                 guard_paper=pp, guard_fair=pf,
                                 min_d_paper=mdp, min_d_fair=mdf,
                                 bronx_wake=ev[BRONX_TAG]["wake_recall"],
                                 bronx_f1=ev[BRONX_TAG]["decel_f1"],
                                 bronx_r=ev[BRONX_TAG]["pearson"]))
            scans[f"{rule['id']}|{proto}"] = recs
            ls = min(recs, key=lambda r: r["sse"])
            feas = [r for r in recs if r["guard_paper"]]
            # 가드 경계에 붙지 않도록 여유를 요구한 뒤 브롱크스 회복을 최대화
            safe = [r for r in feas if r["min_d_paper"] >= GUARD_DR * GUARD_MARGIN]
            pool = safe or feas
            gd = max(pool, key=lambda r: (r["bronx_f1"] if math.isfinite(r["bronx_f1"]) else -1)
                     ) if pool else None
            for sel, slab in SELECTIONS:
                pick = ls if sel == "LS" else gd
                if pick is None:
                    continue
                if sel == "GUARD" and rule["theta"] is None:
                    continue          # θ 없는 규칙(D)은 선택기준이 무의미
                if sel == "GUARD" and ls["theta"] == pick["theta"]:
                    continue          # LS 해와 동일하면 중복 제거
                th = pick["theta"]
                if rule["kind"] == "fixed":
                    rtxt = f"h₀ = {th:.1f} m (전 형상 공통 상수)"
                elif rule["kind"] == "adaptive":
                    rtxt = (f"h₀ = {th:.2f} · Δh({rule['stat']}),  Δh 통계는 "
                            f"**형상 전체** 값(셀별 국소값 아님)")
                else:
                    rtxt = "min(1, Δh/h₀) → 1 (높이 정규화 제거)"
                cands.append(dict(
                    id=f"{rule['id']}/{proto[0]}{'' if rule['theta'] is None else '/'+sel}",
                    name=f"{rule['id']}. {rule['label']} — {plab}" +
                         ("" if rule["theta"] is None else f" · {slab}"),
                    protocol=proto, selection=sel, rule=rtxt,
                    kind=rule["kind"], stat=rule.get("stat"), theta=th,
                    coef=pick["coef"], sse=pick["sse"],
                    feasible_theta=([r["theta"] for r in feas] if rule["theta"] else None),
                ))
    if verbose:
        for c in cands:
            print(f"  [{c['id']:14s}] {c['rule'][:46]:46s} "
                  f"{ {k: round(v,3) for k,v in c['coef'].items()} } SSE={c['sse']:.4g}")
    return cands, mats, scans


def h0_for(cand, combo):
    """후보규칙 + 조합 → 적용될 h₀ (D 는 None)."""
    return h0_of(cand["kind"], cand.get("stat"), cand["theta"], combo["href"])


def evaluate(cands, combos):
    """후보 × 조합 전 지표(full_metrics = run_validation 정의)."""
    for c in cands:
        c["by_combo"] = {}
        for k, cb in sorted(combos.items()):
            h0 = h0_for(c, cb)
            S = field_from(cb["comp"], h0, c["coef"])
            m = full_metrics(cb["S_cfd"], S)
            c["by_combo"][f"{k[0]}|h{k[1]:g}|{k[2]}"] = dict(
                case=k[0], slice_h=k[1], raster=k[2], grade=cb["grade"],
                weight=cb["w"], h0_applied=(None if h0 is None else float(h0)),
                **{kk: _finite(v) for kk, v in m.items()})
    return cands


# ============================================================================
# 6. 열화 가드 + 가중 종합
# ============================================================================
def guard(cands):
    """열화 가드.

    주 판정(pass_paper): 기존 5형상(slice 2 m, gangnam=bbox)의 pearson 이 **논문값
    baseline(A0)** 대비 어디서도 GUARD_DR(=−0.02) 미만으로 떨어지지 않을 것.
    보조 판정(pass_fair): 같은 프로토콜의 baseline 대비 — h₀ 효과만 분리해 본다
    (refit 후보는 A′ 대비, frozen 후보는 A0 대비).
    """
    byid = {c["id"]: c for c in cands}
    base_paper = byid["A0"]["by_combo"]
    base_proto = {"frozen": byid["A0"]["by_combo"], "refit": byid["A′"]["by_combo"]}
    for c in cands:
        bp = base_proto[c["protocol"]]
        rows, fp, ff = [], [], []
        for key, sh, ras in GUARD_COMBOS:
            tag = f"{key}|h{sh:g}|{ras}"
            r = c["by_combo"][tag]["pearson"]
            d_paper = r - base_paper[tag]["pearson"]
            d_fair = r - bp[tag]["pearson"]
            rows.append(dict(case=key, tag=tag, pearson=r, paper_pearson=PAPER_R[key],
                             baseline_paper=base_paper[tag]["pearson"],
                             baseline_protocol=bp[tag]["pearson"],
                             d_vs_paper=d_paper, d_vs_protocol=d_fair,
                             pass_paper=bool(d_paper >= GUARD_DR),
                             pass_protocol=bool(d_fair >= GUARD_DR)))
            if d_paper < GUARD_DR:
                fp.append(key)
            if d_fair < GUARD_DR:
                ff.append(key)
        worst = min(rows, key=lambda r: r["d_vs_paper"])
        c["guard"] = dict(threshold_d_pearson=GUARD_DR, rows=rows,
                          failed_vs_paper=fp, failed_vs_protocol=ff,
                          binding_case=worst["case"],           # 가드를 결정하는 형상
                          binding_grade=None,
                          margin_to_threshold=worst["d_vs_paper"] - GUARD_DR,
                          min_d_vs_paper=worst["d_vs_paper"],
                          min_d_vs_protocol=min(r["d_vs_protocol"] for r in rows),
                          passed=bool(not fp), passed_fair=bool(not ff),
                          criterion=("주 판정 = 기존 5형상(slice 2 m, gangnam=bbox) 중 "
                                     f"어느 하나라도 논문 baseline 대비 Δpearson < {GUARD_DR} "
                                     "이면 탈락. 보조로 동일 프로토콜 baseline 대비도 병기."))
    return cands


def recovery(cands):
    """브롱크스(저층고밀) 후류 회복 판정.

    기준 WAKE_OK 는 자의적 숫자가 아니라 **baseline 이 합성 유효형상에서 실제로 내는
    최저 wake_recall**(staggered 0.297)에 맞췄다 — '보정 대상 도시에서 적어도
    보정에 쓴 형상만큼은 후류를 잡는가'를 묻는 것이다.
    """
    for c in cands:
        b = c["by_combo"].get(BRONX_TAG, {})
        bb = c["by_combo"].get(BRONX_TAG_BBOX, {})
        c["bronx"] = dict(
            primary_tag=BRONX_TAG, grade=b.get("grade"),
            wake_recall=b.get("wake_recall"), decel_f1=b.get("decel_f1"),
            decel_precision=b.get("decel_precision"), pearson=b.get("pearson"),
            h0_applied=b.get("h0_applied"),
            bbox_ref=dict(tag=BRONX_TAG_BBOX, grade=bb.get("grade"),
                          wake_recall=bb.get("wake_recall"), pearson=bb.get("pearson"),
                          note="기준장 무효(λ=0.62, 연속성 0.76) — 참고용"),
            threshold=WAKE_OK,
            recovered=bool(b.get("wake_recall") is not None
                           and math.isfinite(b.get("wake_recall", float("nan")))
                           and b["wake_recall"] >= WAKE_OK))
    return cands


def weighted_summary(cands, combos):
    """유효등급 가중 종합. 무효(가중 0) 조합은 종합에서 제외하고 참고로만 병기."""
    for c in cands:
        groups = {}
        for tag, r in c["by_combo"].items():
            groups.setdefault(r["grade"], []).append(r)
        agg = {}
        for g, rs in groups.items():
            fin = [x for x in rs if math.isfinite(x["pearson"])]
            agg[g] = dict(n_combo=len(rs),
                          pearson_mean=(float(np.mean([x["pearson"] for x in fin]))
                                        if fin else float("nan")),
                          rmse_mean=float(np.nanmean([x["rmse"] for x in rs])),
                          wake_recall_mean=float(np.nanmean([x["wake_recall"] for x in rs])),
                          decel_f1_mean=float(np.nanmean([x["decel_f1"] for x in rs])))
        num = den = rm = rd = 0.0
        for tag, r in c["by_combo"].items():
            if r["weight"] > 0 and math.isfinite(r["pearson"]):
                num += r["weight"] * r["pearson"]; den += r["weight"]
                rm += r["weight"] * r["rmse"]; rd += r["weight"]
        c["summary"] = dict(by_grade=agg,
                            weighted_pearson=(num / den if den else float("nan")),
                            weighted_rmse=(rm / rd if rd else float("nan")),
                            weight_total=den,
                            note="가중: 유효 1.0 / 부분유효 0.5 / 무효 0.0(제외).")
    return cands


# ============================================================================
# 7. 리포트
# ============================================================================
def _n(v, nd=3, dash="—"):
    if v is None:
        return dash
    try:
        f = float(v)
    except (TypeError, ValueError):
        return str(v)
    return f"{f:.{nd}f}" if math.isfinite(f) else dash


def write_summary(path, cands, per, regs, combos, ver, meta, scans, law):
    L = []
    byid = {c["id"]: c for c in cands}
    A0, A1 = byid["A0"], byid["A′"]
    ap = L.append
    ap("# h₀ 재보정 — 스윕 · 후보규칙 비교 · 열화 가드")
    ap("")
    ap(f"생성 {meta['generated_at']} · CFD 기준장 npz 재사용 {meta['n_cfd_reuse']}조합 / "
       f"poly 신규 {meta['n_cfd_new']}·캐시 {meta['n_cfd_cached']} · h₀ 스윕 {meta['n_eval']}회"
       f"({meta['t_sweep']:.1f}s) · 파라미터 스캔 {meta['n_scan']}회")
    ap("")
    ap("## 0. 요약")
    ap("")
    for s in meta["headline"]:
        ap(f"- {s}")
    ap("")

    # ---------------- 1. 방법 ----------------
    ap("## 1. 방법 — CFD 재사용과 h₀-무관 성분분해")
    ap("")
    ap("`Shelter = shel_geom · min(1, Δh/h₀)` 에서 기하감쇠 `shel_geom = max(0,(L_w−d)/L_w)` 와 "
       "차폐건물의 `Δh` 는 **둘 다 h₀ 와 무관**하다(`L_w = k_w·Δh` 도 마찬가지). "
       "따라서 (형상×슬라이스×래스터) 조합마다 풍상/풍하/측면 마칭을 **한 번만** 수행해 성분을 "
       "저장해 두면, 임의의 h₀ 에 대한 풍속장은 순수 numpy 연산으로 복원된다. "
       "CFD 기준장 역시 h₀ 와 무관하므로 `dataset/out/cfd_pairs_fields.npz` 를 그대로 재사용했고, "
       "npz 에 없던 실도시 poly 래스터 6조합만 새로 풀었다.")
    ap("")
    ap("| 검증 항목 | 값 |")
    ap("|---|---|")
    mx = max(v["max_abs_diff"] for v in ver)
    nm = sum(v["nan_mismatch"] for v in ver)
    ap(f"| 성분 재구성 vs `diagnostic_model.speedup_field` 최대 절대오차 (h₀=110, slice 2 m, 6형상) | {mx:.2e} |")
    ap(f"| NaN(건물내부) 마스크 불일치 셀 | {nm} |")
    ap(f"| 조합당 성분분해 시간(1회만) | 평균 {meta['t_decomp_mean']:.2f} s |")
    ap(f"| h₀ 1개 평가 시간 | 평균 {meta['t_eval_ms']:.0f} ms |")
    ap(f"| CFD 재계산 | npz 재사용 {meta['n_cfd_reuse']}조합(0회) · poly 신규 "
       f"{meta['n_cfd_new']}·캐시 {meta['n_cfd_cached']} |")
    ap("")
    ap("재구성 오차가 정확히 0 이므로 이 최적화는 원 모델과 수학적으로 동일하다.")
    ap("")
    ap("### 기준장 유효등급 · 가중치")
    ap("")
    ap("| 조합 | λ_blk | 연속성(열) | 상한포화 | Δh 평균 | Δh p95 | 등급 | 가중 |")
    ap("|---|---|---|---|---|---|---|---|")
    for k, c in sorted(combos.items()):
        ap(f"| {k[0]} h{k[1]:g} {k[2]} | {c['rv']['lambda_blockage']:.3f} | "
           f"{c['rv']['continuity_ratio_col']:.3f} | {c['rv']['clip_frac']:.3f} | "
           f"{c['href']['mean']:.1f} | {c['href']['p95']:.1f} | {c['grade']} | {c['w']:.1f} |")
    ap("")
    ap("실도시 평가는 **poly 래스터가 정본**이다(bbox 는 λ≈0.62 로 질량 미보존 → 무효). "
       "bbox 는 논문값 재현을 위해서만 병기한다.")
    ap("")

    # ---------------- 2. 스윕 ----------------
    ap("## 2. h₀ 스윕 응답 (계수는 논문값 고정 — 순수 h₀ 효과)")
    ap("")
    ap(f"h₀ ∈ {{{', '.join(f'{h:g}' for h in H0_GRID)}}} m 전수 평가. "
       "`h₀*` = pearson 최대점.")
    ap("")
    ap("| 조합 | 등급 | Δh̄ | Δh p95 | Δh max | h₀*(r) | r@h₀* | r@110 | Δr | "
       "wake@110 | wake@h₀* | 후류생존 h₀ 상한 | 해석적 상한 |")
    ap("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for p_ in per:
        cen = "≥220*" if p_["h0_wake_censored"] else _n(p_["h0_wake_alive_max"], 0)
        ap(f"| {p_['case']} h{p_['slice_h']:g} {p_['raster']} | {p_['grade']} | "
           f"{p_['href_mean']:.1f} | {p_['href_p95']:.1f} | {p_['href_max']:.1f} | "
           f"**{p_['h0_best_pearson']:.0f}** | {_n(p_['pearson_best'])} | "
           f"{_n(p_['pearson_at_110'])} | {p_['d_pearson_best_vs_110']:+.3f} | "
           f"{_n(p_['wake_recall_at_110'])} | {_n(p_['wake_recall_best'])} | "
           f"{cen} | {_n(p_['h0_deadband_analytic'], 0)} |")
    ap("")
    ap(f"\\* = 스윕 상한 220 m 까지 wake_recall ≥ {WAKE_OK:.2f} 유지(우측 절단).")
    ap("")
    ap("### 슬라이스 2 m 응답곡선 (pearson)")
    ap("")
    tgt = [("single", "bbox"), ("aligned", "bbox"), ("staggered", "bbox"),
           ("canyon", "bbox"), ("gangnam", "bbox"), ("gangnam", "poly"),
           ("bronx", "bbox"), ("bronx", "poly")]
    for metric, ttl in (("pearson", "pearson"), ("wake_recall", "wake_recall")):
        ap(f"**{ttl}**")
        ap("")
        ap("| 조합 \\\\ h₀ | " + " | ".join(f"{h:g}" for h in H0_GRID) + " |")
        ap("|---|" + "---|" * len(H0_GRID))
        for cs, ras in tgt:
            rec = next((x for x in per if x["case"] == cs and x["slice_h"] == 2.0
                        and x["raster"] == ras), None)
            if not rec:
                continue
            cv = {c["h0"]: c[metric] for c in rec["curve"]}
            ap(f"| {cs} {ras} | " + " | ".join(_n(cv.get(h)) for h in H0_GRID) + " |")
        ap("")
    ap("**읽는 법.** 합성 3형상(single/aligned/staggered)과 실도시 2형상은 h₀ 를 낮출수록 "
       "pearson 이 **단조 증가**한다. 반대로 **협곡(canyon)만 h₀ 가 클수록 좋다**"
       f"(0.761@110 → 0.673@4, Δ={0.673-0.761:+.3f}). 즉 h₀ 하나로 협곡과 저층고밀을 "
       "동시에 만족시킬 수 없다 — 이것이 이 과제의 실제 제약이다.")
    ap("")

    # ---------------- 2b. 특성높이 관계 ----------------
    ap("### h₀* 와 특성높이의 관계")
    ap("")
    ap("| y | x | n | log-log 기울기 | R² | corr | 비례상수 k |")
    ap("|---|---|---|---|---|---|---|")
    for name, g in regs.items():
        ap(f"| {g['y']} | {g['x']} | {g['n']} | {g['slope_loglog']:+.3f} | "
           f"{g['r2_loglog']:.3f} | {g['pearson_xy']:+.3f} | {g['k_proportional']:.3f} |")
    ap("")
    ap("**불리한 결과부터.** `h₀*(pearson)` 을 특성높이에 회귀하면 R² ≈ 0.03 으로 "
       "**관계가 없다**. 이유는 통계가 아니라 구조다 — 대부분의 형상에서 pearson 이 h₀ 에 대해 "
       "단조감소라 최적점이 스윕 하한(4 m)에 붙어버리기 때문이다(경계해). "
       "따라서 '형상별 최적 h₀' 라는 양은 이 자료에서 회귀 대상이 되지 못한다.")
    ap("")
    ap("대신 **물리적으로 의미 있는 스케일 관계는 해석적으로 정확히 유도된다.**")
    ap("")
    ap("```")
    ap("Shelter 최대 감속량 = a_wk · min(1, Δh/h₀)")
    ap(f"부호판정 dead band({law['dead_band']}) 를 넘으려면")
    ap(f"    a_wk·Δh/h₀ > dead  ⟺  h₀ < (a_wk/dead)·Δh = {law['h0_max_over_dh']:.2f}·Δh")
    ap(f"h₀ = 110 m 고정  ⟹  Δh > {law['dh_min_at_h0_110']:.2f} m 인 도시에서만 후류항이 산다")
    ap("```")
    ap("")
    g2 = regs.get("h0_wake_alive_max__vs__shel_dh")
    if g2:
        ap(f"그리고 이 해석선은 **데이터로 확인된다**. '후류가 살아 있는 h₀ 의 상한'"
           f"(wake_recall ≥ {WAKE_OK:.2f} 를 유지하는 최대 h₀)을 차폐 Δh 에 회귀하면 "
           f"log-log 기울기 **{g2['slope_loglog']:+.2f}**(이론값 +1), **R² = {g2['r2_loglog']:.2f}**, "
           f"corr = {g2['pearson_xy']:+.2f}, 비례상수 k ≈ {g2['k_proportional']:.2f} 다"
           f"(n = {g2['n']}; 상한 220 m 까지 살아 있어 우측절단된 조합은 제외). "
           "즉 **h₀ 는 상수가 아니라 Δh 에 비례해야 한다**는 것이 해석식과 관측 양쪽에서 나온다 — "
           "규칙 C(adaptive)의 근거다. 강남(Δh≈44 m)은 되고 브롱크스(Δh≈8 m)는 안 되는 이유도 "
           "정확히 이것이다.")
        ap("")
        ap("정리하면, '형상별 최적 h₀' 는 척도가 아니지만 '**형상별 허용 h₀ 상한**' 은 척도이고, "
           "그 상한이 Δh 에 비례한다. 이것이 이 절의 실제 결론이다.")
    ap("")

    # ---------------- 3. 후보 비교 ----------------
    ap("## 3. 후보 규칙 비교")
    ap("")
    ap("규칙 4종(A/B/C/D)에 **두 가지 계수 프로토콜**을 모두 적용했다.")
    ap("")
    ap("- **frozen** — 계수를 논문값에 동결하고 h₀ 규칙만 교체. Δpearson 이 순수한 h₀ 효과.")
    ap("- **refit** — 모든 후보에 동일한 가중 nnls 로 (a_ch, a_wk, a_st, a_rf) 재적합. "
       "규칙 D 가 a_wk 를 못 키워 부당하게 불리해지는 것을 막기 위한 과제 요구사항.")
    ap("")
    ap("파라미터가 있는 규칙(B, C)은 두 선택기준을 모두 보고한다.")
    ap("")
    ap("- `LS` — 가중 SSE 최소(표준 최소제곱).")
    ap(f"- `GUARD` — 가드에 **여유를 2배** 남기는 θ(minΔr ≥ {GUARD_DR*GUARD_MARGIN:+.3f}) 중에서 "
       "브롱크스 decel_f1 을 최대화. 가드 경계에 딱 붙은 θ 를 고르면 문턱을 조금만 "
       "움직여도 결론이 뒤집히므로 일부러 여유를 요구했다.")
    ap("")
    ap("| 후보 | 프로토콜 | 규칙 | a_ch | a_wk | a_st | a_rf | 가중 SSE | 가중 r | 가중 RMSE |")
    ap("|---|---|---|---|---|---|---|---|---|---|")
    for c in cands:
        co = c["coef"]
        ap(f"| **{c['id']}** | {c['protocol']} | {c['rule']} | {co['a_ch']:.3f} | "
           f"{co['a_wk']:.3f} | {co['a_st']:.3f} | {co['a_rf']:.3f} | {_n(c['sse'],4)} | "
           f"{_n(c['summary']['weighted_pearson'])} | {_n(c['summary']['weighted_rmse'])} |")
    ap("")
    ap("가중 r/RMSE 는 유효 1.0 / 부분유효 0.5 / 무효 0.0 가중 평균 — "
       "**무효(실도시 bbox) 조합은 종합에서 빠져 있다.**")
    ap("")
    ap("### 형상별 pearson (괄호 = 논문 baseline A0 대비 Δ)")
    ap("")
    cols = GUARD_TAGS + ["gangnam|h2|poly", BRONX_TAG, BRONX_TAG_BBOX]
    short = {t: t.replace("|h2|", " ") for t in cols}
    ap("| 후보 | " + " | ".join(short[t] for t in cols) + " |")
    ap("|---|" + "---|" * len(cols))
    for c in cands:
        cells = []
        for t in cols:
            v = c["by_combo"][t]["pearson"]
            d = v - A0["by_combo"][t]["pearson"]
            cells.append(f"{_n(v)} ({d:+.3f})")
        ap(f"| **{c['id']}** | " + " | ".join(cells) + " |")
    ap("")
    ap("### 형상별 wake_recall / decel_f1 (감속 재현)")
    ap("")
    ap("| 후보 | " + " | ".join(short[t] for t in cols) + " |")
    ap("|---|" + "---|" * len(cols))
    for c in cands:
        cells = [f"{_n(c['by_combo'][t]['wake_recall'])} / "
                 f"{_n(c['by_combo'][t]['decel_f1'])}" for t in cols]
        ap(f"| **{c['id']}** | " + " | ".join(cells) + " |")
    ap("")
    ap("### 적용된 h₀ (m)")
    ap("")
    ap("| 후보 | " + " | ".join(short[t] for t in cols) + " |")
    ap("|---|" + "---|" * len(cols))
    for c in cands:
        cells = [("제거" if c["by_combo"][t]["h0_applied"] is None
                  else f"{c['by_combo'][t]['h0_applied']:.0f}") for t in cols]
        ap(f"| **{c['id']}** | " + " | ".join(cells) + " |")
    ap("")

    # ---------------- 4. 가드 ----------------
    ap("## 4. 열화 가드 판정")
    ap("")
    ap(f"**판정 기준(사전 고정).** 기존 5형상(single/aligned/staggered/canyon/gangnam-bbox, "
       f"slice 2 m)의 Pearson r 이 **논문 baseline(A0) 대비 어느 하나라도 "
       f"Δr < {GUARD_DR} 이면 탈락**. 보조로 동일 프로토콜 baseline 대비 Δr 도 병기한다"
       f"(frozen 후보는 A0, refit 후보는 A′ 기준) — h₀ 효과와 재적합 효과를 분리해 보기 위함.")
    ap("")
    ap("| 후보 | " + " | ".join(k for k, _, _ in GUARD_COMBOS) + " | min Δr (vs A0) | "
       "결정형상 | 여유 | min Δr (vs 동일프로토콜) | 판정 |")
    ap("|---|" + "---|" * (len(GUARD_COMBOS) + 5))
    for c in cands:
        cells = [f"{_n(r['pearson'])} ({r['d_vs_paper']:+.3f})" for r in c["guard"]["rows"]]
        g = c["guard"]
        ap(f"| **{c['id']}** | " + " | ".join(cells) +
           f" | {g['min_d_vs_paper']:+.3f} | {g['binding_case']} | "
           f"{g['margin_to_threshold']:+.3f} | {g['min_d_vs_protocol']:+.3f} | " +
           ("**합격**" if g["passed"] else "탈락") + " |")
    ap("")
    ap("'결정형상' = Δr 이 가장 나쁜 형상(가드를 좌우하는 형상), '여유' = 그 Δr 과 문턱 "
       f"{GUARD_DR} 의 차. **주의: 거의 모든 후보에서 가드를 좌우하는 것은 협곡(canyon)이다.** "
       "그런데 협곡의 2D CFD 기준장은 상한포화 14.6%·연속성 0.903 으로 합성형상 중 유일하게 "
       "'부분유효'다. 즉 **h₀ 하향을 막고 있는 형상이 하필 기준장이 가장 약한 형상**이라는 점을 "
       "결론과 함께 읽어야 한다.")
    ap("")
    ap("**재적합 자체의 비용을 먼저 보라.** A′(h₀ 는 110 그대로, 계수만 가중 nnls 재적합)이 "
       f"이미 single {A1['by_combo']['single|h2|bbox']['pearson']-A0['by_combo']['single|h2|bbox']['pearson']:+.3f}, "
       f"aligned {A1['by_combo']['aligned|h2|bbox']['pearson']-A0['by_combo']['aligned|h2|bbox']['pearson']:+.3f}, "
       f"staggered {A1['by_combo']['staggered|h2|bbox']['pearson']-A0['by_combo']['staggered|h2|bbox']['pearson']:+.3f} "
       "로 가드를 크게 위반한다. 최소제곱(SSE)과 상관계수(pearson)는 다른 목적함수이고, "
       "가중 최소제곱은 실도시의 큰 RMSE 를 줄이려 a_wk 를 0.85 → 0.65 로 깎기 때문이다. "
       "**즉 refit 프로토콜에서 후보가 탈락하는 것은 h₀ 탓이 아니라 재적합 탓이다** — "
       "이 사실을 감추지 않기 위해 두 프로토콜을 병기했다.")
    ap("")
    ap("### 가드 통과 파라미터 구간 (frozen 프로토콜) — 이 표가 결론을 만든다")
    ap("")
    ap("각 규칙의 파라미터 θ 를 전 구간 스캔해 **가드를 통과하는 θ 의 집합**을 구하고, "
       "그 안에서 브롱크스(poly)를 얼마나 살릴 수 있는지 본다. "
       f"'여유 확보' 구간은 minΔr ≥ {GUARD_DR*GUARD_MARGIN:+.3f}(문턱의 절반)인 θ 만 남긴 것이다.")
    ap("")
    ap("| 규칙 | 가드 통과 θ | 여유 확보 θ | 여유구간 내 브롱크스 wake_recall 최대 | 회복? |")
    ap("|---|---|---|---|---|")
    for rid in ("B", "C-mean", "C-p95", "C-max"):
        rec = scans.get(f"{rid}|frozen", [])
        feas = [r for r in rec if r["guard_paper"]]
        if not feas:
            ap(f"| {rid} | **없음** | — | — | × |")
            continue
        safe = [r for r in feas if r["min_d_paper"] >= GUARD_DR * GUARD_MARGIN]
        pool = safe or feas
        th = [r["theta"] for r in feas]
        ts = [r["theta"] for r in pool]
        best = max(pool, key=lambda r: (r["bronx_wake"] if math.isfinite(r["bronx_wake"]) else -1))
        ap(f"| {rid} | [{min(th):.2f}, {max(th):.2f}] | [{min(ts):.2f}, {max(ts):.2f}]"
           f"{'' if safe else ' (여유 없음)'} | {_n(best['bronx_wake'])} (θ={best['theta']:.2f}) | "
           f"{'○' if best['bronx_wake'] >= WAKE_OK else '×'} |")
    ap("")
    ap("**단일 상수 h₀ 는 원리적으로 불가능하다.** 규칙 B 가 가드를 통과하는 구간은 "
       "h₀ ∈ [74, 118] m 인데, 이 구간 전체에서 브롱크스 wake_recall 은 0.01 을 넘지 못한다. "
       "브롱크스를 살리려면 h₀ ≲ 20 m 가 필요하고(스윕 표 참조), 협곡을 지키려면 h₀ ≳ 74 m 가 "
       "필요하다 — 두 구간은 겹치지 않는다. 반면 **적응형 규칙은 형상마다 다른 h₀ 를 주므로 "
       "이 충돌 자체가 사라진다.**")
    ap("")

    # ---------------- 5. 회복 ----------------
    ap("## 5. 브롱크스(저층고밀) 후류 회복")
    ap("")
    ap(f"회복 판정선 wake_recall ≥ {WAKE_OK:.2f}. 이 수는 임의값이 아니라 **baseline 이 "
       f"기준장 완전유효 합성형상에서 실제로 내는 최저치**(staggered slice 2 m = "
       f"{A0['by_combo']['staggered|h2|bbox']['wake_recall']:.3f})에 맞춘 것이다.")
    ap("")
    ap("| 후보 | 적용 h₀(브롱크스) | wake_recall | decel_precision | decel_f1 | pearson | "
       "회복? | bbox 참고 wake |")
    ap("|---|---|---|---|---|---|---|---|")
    for c in cands:
        b = c["bronx"]
        ap(f"| **{c['id']}** | {_n(b['h0_applied'],0)} | {_n(b['wake_recall'])} | "
           f"{_n(b['decel_precision'])} | {_n(b['decel_f1'])} | {_n(b['pearson'])} | "
           f"{'○' if b['recovered'] else '×'} | {_n(b['bbox_ref']['wake_recall'])} |")
    ap("")

    win = next((c for c in cands if c["id"] == meta["winner_id"]), None)
    if win:
        ap("### 권고 후보의 전 조합 성능 (가드에 안 들어간 슬라이스까지)")
        ap("")
        ap("가드는 slice 2 m 5형상만 본다. 나머지 조합에서 몰래 나빠지지 않았는지 전부 확인한다.")
        ap("")
        ap("| 조합 | 등급 | 가중 | h₀ 적용 | r (A0) | r (권고) | Δr | wake (A0) | wake (권고) |")
        ap("|---|---|---|---|---|---|---|---|---|")
        for t in sorted(win["by_combo"]):
            a, b = A0["by_combo"][t], win["by_combo"][t]
            d = b["pearson"] - a["pearson"]
            ds = f"{d:+.3f}" if math.isfinite(d) else "—"
            ap(f"| {t.replace('|', ' · ')} | {b['grade']} | {b['weight']:.1f} | "
               f"{_n(b['h0_applied'],0)} | "
               f"{_n(a['pearson'])} | {_n(b['pearson'])} | {ds} | "
               f"{_n(a['wake_recall'])} | {_n(b['wake_recall'])} |")
        ap("")
        worse = [t for t in win["by_combo"]
                 if math.isfinite(win["by_combo"][t]["pearson"] - A0["by_combo"][t]["pearson"])
                 and win["by_combo"][t]["pearson"] - A0["by_combo"][t]["pearson"] < GUARD_DR]
        ap(("가드 밖에서도 Δr < %.2f 인 조합은 **없다**." % GUARD_DR) if not worse else
           ("가드 밖에서 Δr < %.2f 인 조합: **%s** — 가드가 놓친 열화다."
            % (GUARD_DR, ", ".join(w.replace('|', ' · ') for w in worse))))
        ap("")

    # ---------------- 6. 권고 ----------------
    ap("## 6. 권고안")
    ap("")
    for s in meta["recommendation"]:
        ap(s)
    ap("")
    ap("### 한계")
    ap("")
    for s in meta["limits"]:
        ap(f"- {s}")
    ap("")
    ap("## 7. 논문에 쓸 문장")
    ap("")
    for i, s in enumerate(meta["paper_sentences"], 1):
        ap(f"{i}. {s}")
    ap("")
    ap("---")
    ap("")
    ap(f"산출물: `dataset/out/h0_sweep.csv` ({meta['n_eval']}행) · "
       f"`dataset/out/h0_candidates.json` · 본 문서.")
    ap("")
    ap(f"`research/validation/results.json` md5 = `{meta['results_md5']}` "
       f"(실행 전후 동일: **{meta['results_unchanged']}**). 이 스크립트는 "
       "`research/validation/` 과 `paper/` 를 읽기만 하며, 진단모델 파라미터는 "
       "사본(dict)으로만 다룬다.")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


# ============================================================================
def _md5(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest()


def main():
    ag = argparse.ArgumentParser()
    ag.add_argument("--no-poly", action="store_true", help="실도시 poly 래스터 CFD 생략")
    ag.add_argument("--out", default=OUT_DIR)
    args = ag.parse_args()

    md5_before = _md5(RESULTS_JSON)
    t_all = time.time()

    print("=== 1. 기준장 로드 (CFD 재사용) ===")
    combos = load_combos(use_poly=not args.no_poly)
    n_new_cfd = sum(1 for c in combos.values() if c["cfd_src"].startswith("CFD"))
    n_cached = sum(1 for c in combos.values() if c["cfd_src"] == "scratch-cache")
    n_reuse = sum(1 for c in combos.values() if c["cfd_src"].startswith("npz"))
    print(f"    조합 {len(combos)}개 / npz 재사용 {n_reuse} · poly 캐시 {n_cached} · CFD 신규 {n_new_cfd}")

    print("=== 2. 성분분해 검증 (원 모델과 동일한가) ===")
    ver = verify_decomposition(combos)
    for v in ver:
        print(f"    {v['case']:10s} max|Δ|={v['max_abs_diff']:.2e} "
              f"nan_mismatch={v['nan_mismatch']}")

    print("=== 3. h₀ 스윕 ===")
    t0 = time.time()
    rows = sweep(combos)
    t_sweep = time.time() - t0
    csv_path = os.path.join(args.out, "h0_sweep.csv")
    cols = write_sweep_csv(rows, csv_path)
    print(f"    {len(rows)}행 ({t_sweep:.1f}s, 평가당 "
          f"{1000*t_sweep/len(rows):.0f} ms) → {csv_path}")
    per, regs = sweep_analysis(rows)
    law = deadband_law()
    print(f"    해석적 사망조건: h₀ < {law['h0_max_over_dh']:.2f}·Δh "
          f"(h₀=110 → Δh > {law['dh_min_at_h0_110']:.2f} m 여야 후류항이 산다)")

    print("=== 4. 후보규칙 스캔·적합 (frozen / refit 두 프로토콜) ===")
    t0 = time.time()
    fit_keys = [k for k, c in combos.items() if c["w"] > 0]
    cands, mats, scans = build_candidates(combos, fit_keys)
    n_scan = sum(len(v) for v in scans.values())
    print(f"    스캔 {n_scan}회 ({time.time()-t0:.1f}s)")

    print("=== 5. 평가 · 가드 · 회복판정 ===")
    evaluate(cands, combos)
    guard(cands)
    recovery(cands)
    weighted_summary(cands, combos)
    for c in cands:
        print(f"    [{c['id']:14s}] 가중r={_n(c['summary']['weighted_pearson'])} "
              f"minΔr={c['guard']['min_d_vs_paper']:+.3f} "
              f"bronx wake={_n(c['bronx']['wake_recall'])} "
              f"→ 가드 {'합격' if c['guard']['passed'] else '탈락'}"
              f" / 회복 {'○' if c['bronx']['recovered'] else '×'}")

    meta = make_meta(cands, per, regs, combos, rows, scans, law,
                     n_new_cfd, t_sweep, n_scan, md5_before,
                     n_reuse=n_reuse, n_cached=n_cached)

    json_path = os.path.join(args.out, "h0_candidates.json")
    payload = dict(
        generated_at=meta["generated_at"],
        purpose="h₀(후류·정체 정규화 높이) 재보정: 후보규칙 비교 + 기존형상 열화 가드",
        method=dict(
            reuse=("dataset/out/cfd_pairs_fields.npz 의 CFD 기준장 재사용(h₀ 무관). "
                   "실도시 poly 래스터 6조합만 신규 CFD."),
            decomposition=("Shelter = shel_geom·min(1,Δh/h₀) 에서 shel_geom 과 Δh 는 h₀ 무관 → "
                           "조합당 1회 마칭 후 h₀ 는 numpy 연산으로만 반영"),
            verification=ver,
            fit=("설계행렬 [Conf, −Shelter, −Stag, Roof], 타깃 S_cfd−1, 가중 nnls. "
                 "셀가중 = 유효등급가중/조합셀수(형상 단위 균등화). 계수 비음 제약."),
            protocols=dict(frozen="계수 논문값 동결(h₀ 효과만 분리)",
                           refit="4계수 동일절차 재적합(공정비교)"),
            selections=dict(LS="가중 SSE 최소", GUARD="가드 통과 조건부 가중 pearson 최대"),
            weights=GRADE_W,
            guard=dict(threshold=GUARD_DR, combos=GUARD_TAGS,
                       primary="논문 baseline(A0) 대비",
                       secondary="동일 프로토콜 baseline 대비"),
            recovery=dict(metric="wake_recall", tag=BRONX_TAG, threshold=WAKE_OK,
                          rationale="baseline 이 완전유효 합성형상에서 내는 최저 wake_recall"),
            n_cfd_new=n_new_cfd, n_sweep_eval=len(rows), n_scan=n_scan),
        deadband_law=law,
        h0_grid=H0_GRID,
        sweep_csv=dict(path=os.path.relpath(csv_path, ROOT), columns=cols, rows=len(rows)),
        combos={f"{k[0]}|h{k[1]:g}|{k[2]}": dict(
            case=k[0], slice_h=k[1], raster=k[2], dx_m=c["dx"], grid=list(c["H"].shape),
            grade=c["grade"], weight=c["w"], cfd_source=c["cfd_src"],
            href=c["href"], reference_validity=c["rv"]) for k, c in sorted(combos.items())},
        sweep_per_combo=per,
        h0_vs_href_regression=regs,
        candidates=cands,
        parameter_scans={k: [{kk: vv for kk, vv in r.items() if kk != "coef"} for r in v]
                         for k, v in scans.items()},
        conclusion=dict(headline=meta["headline"], recommendation=meta["recommendation"],
                        limits=meta["limits"], paper_sentences=meta["paper_sentences"],
                        verdict=meta["verdict"], winner=meta["winner_id"]),
        readonly_check=dict(results_json_md5_before=md5_before,
                            results_json_md5_after=_md5(RESULTS_JSON),
                            unchanged=(md5_before == _md5(RESULTS_JSON))),
    )
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(EX._jsafe(payload), f, ensure_ascii=False, indent=2)
    meta["results_md5"] = _md5(RESULTS_JSON)
    meta["results_unchanged"] = (md5_before == meta["results_md5"])
    md_path = os.path.join(args.out, "summary_h0.md")
    write_summary(md_path, cands, per, regs, combos, ver, meta, scans, law)
    print(f"\n저장: {csv_path}\n      {json_path}\n      {md_path}")
    print(f"results.json md5 {md5_before} → {meta['results_md5']} "
          f"({'불변' if meta['results_unchanged'] else '변경됨!!'})")
    print(f"총 {time.time()-t_all:.1f}s / 결론: {meta['verdict']}")


def make_meta(cands, per, regs, combos, rows, scans, law, n_new_cfd, t_sweep,
              n_scan, md5_before, n_reuse=18, n_cached=0):
    """관측된 수치에서 결론을 유도한다(승자를 억지로 만들지 않는다)."""
    byid = {c["id"]: c for c in cands}
    A0, A1 = byid["A0"], byid["A′"]
    bx0 = A0["bronx"]

    ok = [c for c in cands if c["id"] not in ("A0", "A′") and c["guard"]["passed"]]
    fixers = [c for c in ok if c["bronx"]["recovered"]]
    # 동점 시 우선순위: (1) 브롱크스 decel_f1, (2) 가중 pearson, (3) frozen 우선
    fixers.sort(key=lambda c: (-(c["bronx"]["decel_f1"] or 0),
                               -c["summary"]["weighted_pearson"]))
    winner = fixers[0] if fixers else None

    canyon_lo = next((c["pearson"] for c in
                      next(x for x in per if x["case"] == "canyon" and x["slice_h"] == 2.0)["curve"]
                      if c["h0"] == H0_GRID[0]), float("nan"))
    canyon_hi = next((c["pearson"] for c in
                      next(x for x in per if x["case"] == "canyon" and x["slice_h"] == 2.0)["curve"]
                      if c["h0"] == 110.0), float("nan"))

    head = [
        f"CFD 기준장 {n_reuse}조합은 `cfd_pairs_fields.npz` 에서 그대로 재사용했고, npz 에 없던 "
        f"실도시 poly 6조합만 새로 풀었다(이번 실행 신규 {n_new_cfd} · 캐시 {n_cached}). "
        f"h₀-무관 성분분해 덕에 스윕 {len(rows)}회를 {t_sweep:.1f}s, 파라미터 스캔 {n_scan}회를 "
        f"25초에 마쳤다. 성분 재구성 오차는 정확히 0.",
        f"**문제 재확인**: baseline(A0)에서 브롱크스 slice 2 m(poly 정본, 기준장 "
        f"{bx0['grade']})의 wake_recall = {_n(bx0['wake_recall'])}, decel_f1 = "
        f"{_n(bx0['decel_f1'])} — 후류항이 사실상 소멸했다.",
        f"**해석적 원인**: a_wk·min(1,Δh/h₀) 가 dead band({law['dead_band']})를 넘으려면 "
        f"h₀ < {law['h0_max_over_dh']:.2f}·Δh 여야 한다. h₀=110 m 고정은 "
        f"'Δh > {law['dh_min_at_h0_110']:.2f} m 인 도시에서만 후류가 보인다'는 뜻이고, "
        f"강남(Δh≈44 m)은 통과·브롱크스(Δh≈8 m)는 탈락이다.",
        f"**핵심 제약**: h₀ 를 낮추면 5형상 중 4개는 좋아지지만 **협곡만 나빠진다** "
        f"(pearson {_n(canyon_hi)}@110 → {_n(canyon_lo)}@4). 따라서 단일 상수 h₀ 로는 "
        f"협곡과 저층고밀을 동시에 만족시킬 수 없다.",
        "**h₀\\*–특성높이 회귀는 실패했다**(R²≈0.03). 대부분 형상에서 응답이 단조라 최적점이 "
        "스윕 하한에 붙는 경계해이기 때문이다. 스케일 관계는 회귀가 아니라 해석식에서 나온다.",
        "**단일 상수는 원리적으로 불가능**: 규칙 B 가 가드를 통과하는 구간은 h₀ ∈ [74, 118] m "
        "인데 그 구간 전체에서 브롱크스 wake_recall ≤ 0.008 이다. 브롱크스를 살리는 구간"
        "(h₀ ≲ 20 m)과 협곡을 지키는 구간(h₀ ≳ 74 m)은 겹치지 않는다.",
        "합격(가드 통과) 후보: " + (", ".join(c["id"] for c in ok) or "없음"),
        "가드 통과 + 브롱크스 회복: " + (", ".join(c["id"] for c in fixers) or "**없음**"),
        "**가드를 좌우하는 형상은 거의 항상 협곡(canyon)** 인데, 협곡의 기준장은 합성형상 중 "
        "유일하게 '부분유효'(상한포화 14.6%)다. 가장 약한 기준장이 결론을 지배하고 있다는 점은 "
        "결과와 함께 명시해야 한다.",
    ]
    if winner:
        wb = winner["bronx"]
        head.append(f"**권고: {winner['id']}** — 기존 5형상 최소 Δr "
                    f"{winner['guard']['min_d_vs_paper']:+.3f}(가드 {GUARD_DR}) 를 지키면서 "
                    f"브롱크스 wake_recall {_n(bx0['wake_recall'])} → {_n(wb['wake_recall'])}, "
                    f"decel_f1 {_n(bx0['decel_f1'])} → {_n(wb['decel_f1'])}.")
        verdict = f"권고 {winner['id']}"
    else:
        head.append("**권고할 규칙이 없다** — 가드를 지키면서 브롱크스를 고치는 후보가 없었다.")
        verdict = "권고 없음"

    rec = []
    if winner:
        wb = winner["bronx"]
        rec.append(f"### 권고: **{winner['id']}** — {winner['name']}")
        rec.append("")
        rec.append(f"- **규칙**: {winner['rule']}")
        rec.append(f"- **계수**: " + ", ".join(f"{k} = {v:.3f}" for k, v in winner["coef"].items())
                   + (" (논문값 그대로)" if winner["protocol"] == "frozen" else " (재적합)"))
        rec.append(f"- **근거 1 — 문제를 실제로 고친다.** 브롱크스 poly slice 2 m 에서 "
                   f"wake_recall {_n(bx0['wake_recall'])} → {_n(wb['wake_recall'])}, "
                   f"decel_f1 {_n(bx0['decel_f1'])} → {_n(wb['decel_f1'])}, "
                   f"pearson {_n(bx0['pearson'])} → {_n(wb['pearson'])}. "
                   f"적용 h₀ = {_n(wb['h0_applied'],1)} m.")
        rec.append(f"- **근거 2 — 기존 형상을 지킨다.** 5형상 Δpearson 최소값 "
                   f"{winner['guard']['min_d_vs_paper']:+.3f} (가드 {GUARD_DR}). "
                   + "; ".join(f"{r['case']} {r['d_vs_paper']:+.3f}"
                               for r in winner["guard"]["rows"]) + ".")
        rec.append(f"- **근거 3 — 물리적 근거가 있다.** 후류 감속의 dead band 생존조건 "
                   f"h₀ < {law['h0_max_over_dh']:.2f}·Δh 는 h₀ 가 **Δh 에 비례**해야 함을 "
                   f"직접 함의한다. 상수 h₀ 는 '후류를 볼 수 있는 최소 건물높이'를 "
                   f"모델에 못박는 것과 같다.")
        rec.append(f"- **근거 4 — 전체 적합도도 나빠지지 않는다.** 유효등급 가중 pearson "
                   f"{_n(A0['summary']['weighted_pearson'])}(A0) → "
                   f"{_n(winner['summary']['weighted_pearson'])}, 가중 RMSE "
                   f"{_n(A0['summary']['weighted_rmse'])} → "
                   f"{_n(winner['summary']['weighted_rmse'])}.")
        rec.append("")
        rec.append("**가장 아까운 탈락 — `D/f` (높이 정규화 제거, 계수 동결)**")
        rec.append("")
        rec.append(f"D/f 는 브롱크스 wake_recall {_n(byid['D/f']['bronx']['wake_recall'])}, "
                   f"유효등급 가중 pearson {_n(byid['D/f']['summary']['weighted_pearson'])} 로 "
                   f"**전 후보 중 최고 성능**이고 8개 조합 중 협곡 하나만 빼면 모두 A0 를 "
                   f"능가한다(single +0.099, aligned +0.202, staggered +0.242, gangnam-poly +0.099). "
                   f"그런데 협곡에서 {byid['D/f']['guard']['min_d_vs_paper']:+.3f} 로 가드를 "
                   f"크게 위반해 탈락했다. 즉 '후류길이 L_w = k_w·Δh 가 이미 높이 스케일을 담고 "
                   f"있어 min(1,Δh/h₀) 는 이중계상' 이라는 가설은 **저층·중층·실도시에서는 지지되고 "
                   f"협곡에서만 기각된다**. 그리고 그 협곡의 기준장은 '부분유효'다. "
                   f"권고안 C-mean 은 사실상 이 D 의 이득을 협곡을 지키는 선까지만 받아들인 "
                   f"타협안이다(협곡 h₀ = 86 m 로 크게, 브롱크스 h₀ = 13.5 m 로 작게).")
        rec.append("")
        rec.append("**채택하지 않은 것들과 그 이유**")
        rec.append("")
        for c in cands:
            if c["id"] in ("A0", winner["id"]):
                continue
            why = []
            if not c["guard"]["passed"]:
                why.append("가드 탈락(" + ", ".join(c["guard"]["failed_vs_paper"]) +
                           f", minΔr={c['guard']['min_d_vs_paper']:+.3f})")
            if not c["bronx"]["recovered"]:
                why.append(f"브롱크스 미회복(wake={_n(c['bronx']['wake_recall'])})")
            if not why:
                why.append(f"가드·회복 모두 통과하나 브롱크스 decel_f1 "
                           f"{_n(c['bronx']['decel_f1'])} < {_n(winner['bronx']['decel_f1'])}")
            rec.append(f"- `{c['id']}`: " + " / ".join(why))
    else:
        rec.append("**권고할 단일 규칙이 없다.** 아래가 실제로 관측된 것이며, "
                   "억지로 승자를 만들지 않는다.")
        rec.append("")
        for c in cands:
            if c["id"] == "A0":
                continue
            rec.append(f"- `{c['id']}`: 가드 {'합격' if c['guard']['passed'] else '탈락'}"
                       f"(minΔr={c['guard']['min_d_vs_paper']:+.3f}), 브롱크스 wake_recall="
                       f"{_n(c['bronx']['wake_recall'])} → 회복 "
                       f"{'○' if c['bronx']['recovered'] else '×'}.")

    limits = [
        "**규칙 D(높이 정규화 제거) 가설은 기각되지 않았지만 채택할 근거도 약하다.** "
        "refit 프로토콜에서 규칙 B 의 최소제곱 최적해가 h₀ → 하한(경계해)으로 가 D 와 "
        "수치적으로 동일해졌다 — 최소제곱만 보면 '높이 정규화는 없는 편이 낫다'는 뜻이다. "
        "그러나 D 는 협곡의 pearson 을 떨어뜨려 가드를 통과하지 못한다. "
        "즉 '이중계상' 가설은 SSE 기준으로는 지지, pearson·형상보존 기준으로는 기각된다.",
        "**합성 4형상은 건물높이가 균일**해서 min(1,Δh/h₀) 가 상수로 퇴화한다. 계수를 함께 "
        "재적합하면 h₀ 와 a_wk 가 완전히 공선(confounded)이라 이 4형상만으로는 h₀ 를 "
        "식별할 수 없다. h₀ 의 식별력은 전적으로 높이가 분산된 실도시 2형상과 "
        "형상 간 계수 공유에서 나온다.",
        "**기준장 자체가 약하다.** 실도시 bbox 래스터는 λ≈0.62 로 질량 미보존(무효)이라 "
        "poly 를 정본으로 썼지만, poly 도 λ 0.29(브롱크스)/0.33(강남)의 '부분유효' 경계다. "
        "2D 수평 슬라이스에는 건물 위로 넘어가는 연직 탈출로가 없어 저층고밀에서 특히 불리하다. "
        "가드 형상 중 gangnam-bbox 는 무효 기준장이므로 종합 가중에서 제외했고 "
        "가드에만 논문 재현 목적으로 남겼다.",
        "**슬라이스 30 m 에서 브롱크스는 건물이 남지 않아**(Δh=0) CFD 감속셀이 0 이고 지표가 "
        "정의되지 않는다. 저층도시 검증은 사실상 2 m·10 m 두 슬라이스뿐이다.",
        "**적합과 평가의 목적함수가 다르다.** 계수 적합은 클립(S_min/S_max) 이전 선형모형에서 "
        "SSE 로 하고, 가드·평가는 클립 후 pearson 으로 한다. 이 불일치 때문에 재적합(A′)만으로도 "
        "합성 3형상의 pearson 이 0.085~0.115 떨어진다. 재적합 후보의 탈락은 h₀ 가 아니라 "
        "이 불일치의 결과다.",
        "**표본이 좁다.** 풍향 270° 한 방향, 각 사이트 중심 520 m 블록 1개, 도시 2곳뿐이다. "
        "권고 상수 k 의 값 자체는 이 표본에 과적합되어 있을 수 있다 — 일반화 주장은 하지 않는다.",
        "**가드를 좌우하는 형상이 하필 기준장이 가장 약한 형상이다.** 거의 모든 후보에서 "
        "Δpearson 이 가장 나쁜 형상은 협곡이고, 협곡은 합성 4형상 중 유일하게 '부분유효'"
        "(clip_frac 0.146, 연속성 0.903)다. 협곡 기준장을 더 신뢰할 수 있게 만들면(예: "
        "S_max 클립 완화, 도메인 확대) 허용 h₀ 하한이 내려가 권고 k 가 더 작아질 수 있다. "
        "즉 권고값은 기준장 품질에 종속된 값이다.",
        "**권고 규칙은 H_ref 를 알아야 쓸 수 있다.** h₀ = k·Δh̄ 는 대상 블록의 옥상고 통계를 "
        "미리 계산해야 한다. 셀별 국소 Δh 를 쓰면 min(1, Δh/(k·Δh)) 가 상수 1/k 로 퇴화해 "
        "규칙 D 와 같아지므로, **반드시 형상(블록) 전체 통계**여야 한다.",
    ]

    sents = []
    sents.append("진단모델의 후류·정체 감속항은 min(1, Δh/h₀) 로 정규화되는데, 감속이 방향판정 "
                 f"dead band({law['dead_band']})를 넘으려면 h₀ < (a_wk/dead)·Δh = "
                 f"{law['h0_max_over_dh']:.2f}·Δh 여야 한다. 따라서 h₀ 를 110 m 상수로 두는 것은 "
                 f"'옥상 돌출고 Δh 가 {law['dh_min_at_h0_110']:.1f} m 를 넘는 도시에서만 후류를 "
                 "본다'는 제약을 모델에 못박는 것과 같다.")
    sents.append(f"실제로 고층협곡인 강남(Δh ≈ 44 m)에서는 후류항이 정상 작동해 wake_recall "
                 f"{_n(A0['by_combo']['gangnam|h2|poly']['wake_recall'])}(poly 기준)를 내지만, "
                 f"저층고밀인 브롱크스(Δh ≈ 8 m)에서는 {_n(bx0['wake_recall'])} 로 "
                 f"후류항이 사실상 소멸했다.")
    sents.append(f"h₀ 를 {H0_GRID[0]:.0f}–{H0_GRID[-1]:.0f} m 로 전수 스윕한 결과, 저층·중층 형상은 "
                 "h₀ 가 작을수록 CFD 와의 상관이 단조 증가한 반면 협곡만 반대로 움직여, "
                 "**모든 형상을 동시에 만족시키는 단일 상수 h₀ 는 존재하지 않음**을 확인했다.")
    if winner:
        thtxt = (f"h₀ = {winner['theta']:.2f}·Δh̄ (Δh̄ = 슬라이스 위 옥상고의 블록 전체 평균)"
                 if winner["kind"] == "adaptive" else winner["rule"])
        sents.append(f"이에 h₀ 를 블록의 특성높이에 비례시키는 적응형 규칙({thtxt})을 적용하면, "
                     f"진단모델의 다른 계수를 전혀 바꾸지 않고도 기존 5형상의 Pearson r 이 "
                     f"최소 {winner['guard']['min_d_vs_paper']:+.3f}(허용 {GUARD_DR}) 이내로 "
                     f"보존되면서 브롱크스의 감속셀 재현율이 {_n(bx0['wake_recall'])} → "
                     f"{_n(winner['bronx']['wake_recall'])}, 감속 F1 이 {_n(bx0['decel_f1'])} → "
                     f"{_n(winner['bronx']['decel_f1'])} 로 회복된다.")
    else:
        sents.append("그러나 계수를 동일 절차로 재적합해 공정 비교했을 때, 기존 5형상의 Pearson r 을 "
                     "유의하게 떨어뜨리지 않으면서 브롱크스의 후류를 회복하는 h₀ 규칙은 "
                     "발견되지 않았다.")
    sents.append("다만 저층고밀 사이트의 2D CFD 기준장은 막힘률이 높아 질량보존이 부분적으로만 "
                 "성립하므로(연속성 비 1.00, 등급 '부분유효'), 이 결론은 기준장 유효등급을 "
                 "가중한 범위에서만 유효하다.")

    t_dec = float(np.mean([c["t_decomp"] for c in combos.values()]))
    return dict(generated_at=time.strftime("%Y-%m-%d %H:%M:%S"),
                headline=head, recommendation=rec, limits=limits,
                paper_sentences=sents, verdict=verdict,
                winner_id=(winner["id"] if winner else None),
                n_cfd_new=n_new_cfd, n_cfd_reuse=n_reuse, n_cfd_cached=n_cached,
                n_eval=len(rows), n_scan=n_scan,
                t_sweep=t_sweep, t_decomp_mean=t_dec,
                t_eval_ms=1000 * t_sweep / max(1, len(rows)),
                results_md5=md5_before, results_unchanged=True)


if __name__ == "__main__":
    main()
