"""
진단모델 v3 — 해석적 광선추적(exact) 코어 + 전면 재산출.

무엇을 고치는가
--------------
research/validation/diagnostic_model.py 의 `_make_sampler` 는 건물 옥상고 격자 H 를
**bilinear 로 보간**해서 읽는다. 그런데 H 는 셀 안에서 상수인 **계단형(piecewise-constant)
래스터**다. 건물 벽은 램프가 아니라 계단이다. 계단형 격자에 bilinear 를 씌우면
모든 건물 경계에 폭 dx 의 **인공 램프(fringe)** 가 생긴다:

        실제 H            bilinear 가 보는 H
      ────┐              ────╲
          │60 m              ╲ 60 m
      ────┘              ─────╲────
        벽(계단)            폭 dx 의 가짜 경사

레이마칭의 차폐 판정은 `h > blk = slice_h + 4` 다. 램프 위에서 이 문턱을 처음 넘으면
그 지점의 h 는 **진짜 옥상고가 아니라 램프 중간값**이다. 그러면

    Δh = h − slice_h  가 과소평가되고
    후류길이 L_w = k_w·Δh 가 같은 비율로 짧아지고
    Shelter = max(0,(L_w−d)/L_w)·min(1,Δh/h₀) 가 붕괴한다.

d_step ≫ dx 면 마칭이 램프를 **건너뛰어** 건물 내부(정확한 h)를 읽으므로 증상이 숨는다.
d_step ≲ dx 면 반드시 램프에 걸린다. 그래서 게재 설정 d_step=14 m(dx=3~6 m)는
"우연히 램프를 건너뛰는 평활화 길이"로 기능하고 있었고, 스텝을 정밀화할수록
지표가 **나빠지는** 가짜 발산이 관측됐다. 스텝→0 극한은 수렴값이 아니라 퇴화 극한이었다.

고치는 방법이 하나가 아니다 — 세 모드를 전부 산출한다
-----------------------------------------------------
  v2  bilinear + 스텝마칭 : 게재값. Δh 가 틀리고(램프), d 도 스텝 배수.
  v3n nearest  + 스텝마칭 : Δh 는 정확해지지만 **d 는 여전히 스텝 배수로 양자화**된다.
                            → d_step 축 변동폭이 0 이 아니라 0.002~0.039 남고,
                              표본점이 셀 경계에 착지하면 floor() 타이브레이크에
                              부동소수점 오차가 개입한다(최근접이 새로 들여온 취약성).
  v3  exact(해석적 광선추적, Amanatides-Woo DDA)  ← **채택**
                            광선이 지나는 셀을 빠짐없이 순서대로 방문한다.
                            h = 첫 건물셀의 참값, d = 그 셀 입사면(= 벽면)까지의 정확거리.
                            d_step·lat_step 이 **정의에서 사라진다**:
                            스텝 축 변동폭은 '작다'가 아니라 구조적으로 **정확히 0**,
                            타이브레이크도 없다. 계단형 격자에 대한 차폐질의의 정확해이며
                            최근접은 그 이산 근사다. 자유파라미터가 2개 줄어든다.

이 파일이 하는 일
----------------
1. v2 / v3n / v3 를 **같은 코드에서 스위치**로 선택.
   v2 모드가 results.json 을 소수 4자리까지 재현하는지 먼저 검증한다(못 하면 이식 오류).
2. 수렴성 — (lat_step × d_step) 6×6 × 6형상 × slice{2,10} × raster{bbox,poly}
   전수 스윕 → out/v3_convergence.csv. 라스터 해상도 dx 축도 함께.
   ⚠ 수렴하는 것은 **스텝 축뿐**이다. dx 축은 v3 에서도 수렴하지 않으며, 지배적
     이산화 오차원이 스텝에서 dx 로 옮겨간 것이다. 그대로 보고한다.
3. 정식 지표표 — 6형상 × slice{2,10,30} × raster → out/v3_metrics.json.
   ⚠ pearson 단독이 아니라 **11지표 전부**를 산출하고 악화 지표를 센다.
     v3 는 감속을 더 많이 예측하므로 wake_recall↑ 과 decel_precision↓ 이 상충한다.
4. 램프 아티팩트 정량 — 첫 차폐 Δh, 차폐셀 비율, 유효 후류길이 L_w 분포.
5. out/summary_v3.md 작성 + results.json md5 불변 확인.

지키는 것
--------
· research/validation/ 는 **읽기 전용**. results.json(md5 d388db50…)은 건드리지 않는다.
· CFD 기준장은 **재계산하지 않는다** — dataset/out/cfd_pairs_fields.npz 와
  스크래치 poly 캐시(h0_poly_cfd.npz)만 재사용한다.
· 파라미터(h0/C/a_*/Conf 정식화)는 **바꾸지 않는다**. 샘플러만 바꾸고 재측정한다.

사용:
  python dataset/model_v3.py              # 전체
  python dataset/model_v3.py --quick      # 스텝격자 축소(디버그)
  python dataset/model_v3.py --verify-only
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

import diagnostic_model as DM          # noqa: E402  원본 진단모델 (읽기전용 · P 와 등가성 검증용)
import export_cfd_pairs as EX          # noqa: E402  형상빌더·지표정의·기준장 유효성 (읽기전용)
import param_recalibration as PR       # noqa: E402  full_metrics (지표정의 일치) (읽기전용)
import h0_recalibration as H0          # noqa: E402  grade_of (읽기전용)

OUT_DIR = os.path.join(ROOT, "dataset", "out")
CSV_PATH = os.path.join(OUT_DIR, "v3_convergence.csv")
JSON_PATH = os.path.join(OUT_DIR, "v3_metrics.json")
MD_PATH = os.path.join(OUT_DIR, "summary_v3.md")
VAL_DIR = os.path.join(ROOT, "research", "validation")
RESULTS_JSON = os.path.join(VAL_DIR, "results.json")
RESULTS_MD5 = "d388db506c971e6cbe974bec78e50c1a"
SCRATCH = os.environ.get(
    "H0_SCRATCH",
    "/private/tmp/claude-501/-Users-k1-Documents-Vision-vision2026--------city3DMap/"
    "98c86076-cdda-4485-a8c5-899ea9bb8ad5/scratchpad")
POLY_CACHE = os.path.join(SCRATCH, "h0_poly_cfd.npz")

WIND = 270.0
SYNTH = ["single", "aligned", "staggered", "canyon"]
CITIES = ["gangnam", "bronx"]
CASES = SYNTH + CITIES
SLICES_SWEEP = [2.0, 10.0]             # 수렴 스윕 (게재값은 2 m)
SLICES_TABLE = [2.0, 10.0, 30.0]       # 정식 지표표

LAT_STEPS = [9.0, 6.0, 4.0, 3.0, 2.0, 1.5]
D_STEPS = [14.0, 10.0, 7.0, 5.0, 3.0, 2.0]
BASE_STEPS = (9.0, 14.0)               # 논문·앱 현행 기본값
FINE_STEPS = (1.5, 2.0)                # 최정밀 = v3 의 수렴 기준점
DX_LIST = [8.0, 6.0, 4.0, 3.0]         # 라스터 해상도 축

# 논문 게재 pearson (results.json, slice 2 m, 실도시는 bbox)
PAPER = {
    "single":    dict(pearson=0.3319, spearman=0.3933, rmse=0.4215, bias=-0.1235,
                      fac2=0.9053, dir_agree=0.9094, wake_recall=0.4381, n=18800),
    "aligned":   dict(pearson=0.2422, spearman=0.3304, rmse=0.4845, bias=-0.0715,
                      fac2=0.8366, dir_agree=0.7624, wake_recall=0.3394, n=30704),
    "staggered": dict(pearson=0.2001, spearman=0.2631, rmse=0.4913, bias=-0.0563,
                      fac2=0.8385, dir_agree=0.7396, wake_recall=0.2972, n=30704),
    "canyon":    dict(pearson=0.7614, spearman=0.7151, rmse=0.3846, bias=-0.1844,
                      fac2=0.9401, dir_agree=0.8687, wake_recall=0.9150, n=12400),
    "gangnam":   dict(pearson=0.2721, spearman=0.2888, rmse=1.0091, bias=-0.7920,
                      fac2=0.5564, dir_agree=0.6098, wake_recall=0.6657, n=2809),
}

SPREAD_OK = 0.05        # v3 변동폭 판정선 (스텝격자 전체 max−min)
SPREAD_TIGHT = 0.02


# ============================================================================
# 0. 파라미터 — 원본과 동일함을 import 시점에 강제
# ============================================================================
P = dict(DM.P)
_P_REF = dict(a_ch=0.42, a_wk=0.85, a_st=0.60, a_rf=0.34, k_w=8.0, k_s=2.2,
              h0=110.0, C=75.0, r_h=22.0, L_up=320.0, L_dn=180.0,
              d_step=14.0, lat_step=9.0, S_min=0.05, S_max=2.2)
assert P == _P_REF, f"diagnostic_model.P 가 변경됐다 — v3 는 파라미터를 바꾸지 않는다: {P}"


# ============================================================================
# 1. 샘플러 — 이 파일의 유일한 실질 변경점
# ============================================================================
def sample_bilinear(H, dx, X, Y):
    """[v2] 이중선형 샘플. DM._make_sampler 와 정확히 동일(격자밖=0, 경계셀=셀값)."""
    return EX.sample_bilinear(H, dx, X, Y)


def sample_nearest(H, dx, X, Y):
    """[v3] 계단형(셀내부 상수) 샘플. 셀 i 는 [i·dx,(i+1)·dx). 격자 밖 = 0.

    건물 벽은 계단이므로 이것이 H 의 정의에 충실한 읽기다. bilinear 가 만드는
    폭 dx 의 인공 램프가 존재하지 않는다.
    """
    ny, nx = H.shape
    X = np.asarray(X, dtype=float); Y = np.asarray(Y, dtype=float)
    i = np.floor(X / dx).astype(np.int64)
    j = np.floor(Y / dx).astype(np.int64)
    ok = (i >= 0) & (i < nx) & (j >= 0) & (j < ny)
    out = np.zeros(X.shape, dtype=float)
    ii = np.clip(i, 0, nx - 1); jj = np.clip(j, 0, ny - 1)
    out[ok] = H[jj[ok], ii[ok]]
    return out


# `here`(옥상가속 판정) 용 점샘플러. v3n·v3 는 둘 다 셀 정확값을 쓴다.
SAMPLERS = {"v2": sample_bilinear, "v3n": sample_nearest, "v3": sample_nearest}
MODE_LABEL = {"v2": "bilinear(원본) + 스텝마칭",
              "v3n": "nearest(계단형) + 스텝마칭",
              "v3": "exact(해석적 광선추적, 스텝 없음)"}
MODES = ("v2", "v3n", "v3")
EXACT_MODES = ("v3",)          # 스텝 파라미터를 갖지 않는 모드


def _sampler(mode):
    if mode not in SAMPLERS:
        raise ValueError(f"mode 는 {MODES} 중 하나: {mode}")
    return SAMPLERS[mode]


def is_exact(mode):
    return mode in EXACT_MODES


# ============================================================================
# 2. 레이마칭 — DM.speedup_field 의 while 루프와 동일한 d 수열(step,2·step,…≤L)
# ============================================================================
def march_first(H, dx, X, Y, ex, ey, L, step, blk, mode):
    """(X,Y) 에서 (ex,ey) 방향 첫 차폐(h>blk)까지의 거리 d 와 그때의 높이 h. 미차폐=NaN."""
    smp = _sampler(mode)
    d_first = np.full(X.shape, np.nan)
    h_first = np.full(X.shape, np.nan)
    d = step
    while d <= L:
        h = smp(H, dx, X + ex * d, Y + ey * d)
        hit = np.isnan(d_first) & (h > blk)
        if hit.any():
            d_first[hit] = d
            h_first[hit] = h[hit]
        d += step
    return d_first, h_first


def march_lateral(H, dx, X, Y, ex, ey, C, step, blk, mode):
    """측면 첫 차폐거리. 미차폐 = C (DM 과 동일)."""
    smp = _sampler(mode)
    lat = np.full(X.shape, float(C))
    found = np.zeros(X.shape, dtype=bool)
    d = step
    while d <= C:
        h = smp(H, dx, X + ex * d, Y + ey * d)
        hit = (~found) & (h > blk)
        if hit.any():
            lat[hit] = d
            found |= hit
        d += step
    return lat


# --- 2b. 해석적 광선추적(exact) — 스텝 파라미터가 **없는** 마칭 -------------
#
# 왜 최근접만으로는 부족한가
# --------------------------
# 최근접은 램프를 없애 Δh 를 정확히 복원하지만, **거리 d 는 여전히 스텝의 배수로
# 양자화된다**. 그래서 d_step 축 변동폭이 0 이 아니라 0.002~0.039 만큼 남는다.
# 게다가 표본점이 셀 경계에 정확히 착지하면(dx=6, lat_step=9 → 9k/6=1.5k, 홀수 k 전부)
# floor() 의 타이브레이크가 부동소수점 오차에 좌우된다 — 최근접이 새로 들여온 취약성이다.
#
# exact 는 Amanatides–Woo 격자순회(DDA)로 광선이 지나는 셀을 **빠짐없이 순서대로**
# 방문한다. 따라서
#   · 첫 차폐셀 = 광선이 실제로 처음 만나는 건물셀 (건너뜀·중복 없음)
#   · h        = 그 셀의 H 값 (진짜 옥상고. 램프 없음)
#   · d        = 그 셀의 **입사면까지의 정확한 거리** (양자화 없음)
# 이 되어 d_step·lat_step 이 정의 자체에서 사라진다. 스텝 축 변동폭은 "작다"가 아니라
# **구조적으로 정확히 0** 이다. 셀 경계 타이브레이크도 없다(경계는 순회의 일부다).
#
# 계단형 격자 H 에 대한 차폐질의의 정확해이므로, 최근접은 이것의 이산 근사에 해당한다.
TIE_TOL = 1e-9      # 모서리 동시교차 판정 상대허용오차 (아래 주석 참조)


def _gather0(H, j, i):
    """H[j,i] — 격자 밖은 0(zero-pad)."""
    ny, nx = H.shape
    ok = (i >= 0) & (i < nx) & (j >= 0) & (j < ny)
    out = np.zeros(np.broadcast(i, j).shape, dtype=float)
    out[ok] = H[np.clip(j, 0, ny - 1)[ok], np.clip(i, 0, nx - 1)[ok]]
    return out


def march_first_exact(H, dx, X, Y, ex, ey, L, blk):
    """(X,Y)에서 (ex,ey) 방향 첫 차폐셀까지의 정확거리 d 와 진짜 옥상고 h. 미차폐=NaN.

    d 는 차폐셀 **입사면**까지의 거리(= 건물 벽면까지의 실제 거리)다.
    격자 밖은 H=0(zero-pad) 이므로 차폐가 아니며, 볼록 영역이라 한 번 나가면 재진입 없다.

    ── 모서리 동시교차(코너 타이) 처리 ─────────────────────────────────────────
    광선이 정확히 격자 모서리를 지나면 tmx == tmy 다(45° 배수 풍향에서 **항상** 발생한다).
    이때 "x 를 먼저 밟느냐 y 를 먼저 밟느냐"로 방문 셀집합이 갈린다:
        x 먼저 → {(i+si, j), (i+si, j+sj)}      y 먼저 → {(i, j+sj), (i+si, j+sj)}
    두 집합은 다르다. 그런데 tmx−tmy 는 부동소수점상 1e-15 수준의 잡음이라 **어느 쪽이
    먼저인지가 구현·컴파일러에 따라 뒤집힌다**. 실제로 JS↔Py 대조에서 canyon 45° 의
    한 점이 d=37.5 m vs 192.3 m 로 갈렸다(7.1e-15 차이가 원인).
    → 부동소수점 비교에 맡기지 않고 **고정 규약**을 쓴다: 타이에서는 두 직교 이웃을
      같은 거리 t 에서 `x 이웃 → y 이웃` 순으로 판정한 뒤 대각으로 전진한다.
      결정론적이고, 세 구현(model_v3 / build_morphology.ray_sequence / airOverlay.rayFirst)
      이 **같은 규약**을 쓴다. 물리적으로도 옳다 — 모서리에서 맞닿은 건물 사이에는
      빠져나갈 틈이 없으므로 차폐로 보는 것이 맞다(보수적).
    """
    ny, nx = H.shape
    X = np.asarray(X, dtype=float); Y = np.asarray(Y, dtype=float)
    i = np.floor(X / dx).astype(np.int64)
    j = np.floor(Y / dx).astype(np.int64)
    si, sj = int(np.sign(ex)), int(np.sign(ey))
    tdx = dx / abs(ex) if ex != 0 else np.inf
    tdy = dx / abs(ey) if ey != 0 else np.inf
    if ex > 0:
        tmx = ((i + 1) * dx - X) / ex
    elif ex < 0:
        tmx = (i * dx - X) / ex
    else:
        tmx = np.full(X.shape, np.inf)
    if ey > 0:
        tmy = ((j + 1) * dx - Y) / ey
    elif ey < 0:
        tmy = (j * dx - Y) / ey
    else:
        tmy = np.full(X.shape, np.inf)
    d_first = np.full(X.shape, np.nan)
    h_first = np.full(X.shape, np.nan)
    act = np.ones(X.shape, dtype=bool)
    nmax = int(np.ceil(L / dx) * 2) + 4          # 대각선 최악 순회 셀 수 상한

    def record(mask, t, h):
        if mask.any():
            d_first[mask] = t[mask]
            h_first[mask] = h[mask]

    for _ in range(nmax):
        if not act.any():
            break
        t = np.minimum(tmx, tmy)
        act &= (t <= L)
        if not act.any():
            break
        # 모서리 동시교차 (양쪽 모두 유한할 때만 가능)
        fin = np.isfinite(tmx) & np.isfinite(tmy)
        tie = act & fin & (np.abs(tmx - tmy)
                           <= TIE_TOL * np.maximum(np.abs(tmx), np.abs(tmy)))
        if tie.any():
            for hh in (_gather0(H, j, i + si), _gather0(H, j + sj, i)):
                hit = tie & (hh > blk)
                record(hit, t, hh)
                act &= ~hit
                tie &= ~hit
        sx_ = act & ~tie & (tmx <= tmy)
        sy_ = act & ~tie & ~sx_
        adv_x = sx_ | tie                         # 타이는 x·y 동시 전진(대각)
        adv_y = sy_ | tie
        i = np.where(adv_x, i + si, i)
        tmx = np.where(adv_x, tmx + tdx, tmx)
        j = np.where(adv_y, j + sj, j)
        tmy = np.where(adv_y, tmy + tdy, tmy)
        act &= (i >= 0) & (i < nx) & (j >= 0) & (j < ny)
        if not act.any():
            break
        h = H[np.clip(j, 0, ny - 1), np.clip(i, 0, nx - 1)]
        hit = act & (h > blk)
        record(hit, t, h)
        act &= ~hit
    return d_first, h_first


def march_lateral_exact(H, dx, X, Y, ex, ey, C, blk):
    """측면 첫 차폐까지의 정확거리. 미차폐 = C."""
    d, _ = march_first_exact(H, dx, X, Y, ex, ey, C, blk)
    return np.where(np.isnan(d), float(C), d)


# ============================================================================
# 3. 성분분해 (축분리) — 마칭은 d_step 축과 lat_step 축에 독립이므로
#    6×6=36 조합에 36회가 아니라 6+6=12회 마칭이면 충분하다.
# ============================================================================
def _cell_coords(H, dx):
    ny, nx = H.shape
    ii, jj = np.meshgrid(np.arange(nx), np.arange(ny))
    return (ii + 0.5) * dx, (jj + 0.5) * dx


def stream_parts(H, dx, X, Y, slice_h, d_step, mode, p=None):
    """상류(후류)·하류(정체) 마칭 성분 — d_step 에만 의존.

    mode='v3'(exact)면 d_step 은 **무시된다**(해석적 광선추적에는 스텝이 없다).
    호출부를 바꾸지 않고 같은 스윕 코드를 통과시키기 위해 인자만 남겨둔 것이다.
    """
    p = p or P
    blk = slice_h + 4.0
    (wx, wy), (ux, uy), _ = EX.wind_vectors(WIND)
    if is_exact(mode):
        d_up, h_up = march_first_exact(H, dx, X, Y, ux, uy, p["L_up"], blk)
    else:
        d_up, h_up = march_first(H, dx, X, Y, ux, uy, p["L_up"], d_step, blk, mode)
    dh_w = h_up - slice_h
    with np.errstate(invalid="ignore", divide="ignore"):
        shel_geom = np.clip((p["k_w"] * dh_w - d_up) / (p["k_w"] * dh_w), 0.0, None)
    if is_exact(mode):
        d_dn, h_dn = march_first_exact(H, dx, X, Y, wx, wy, p["L_dn"], blk)
    else:
        d_dn, h_dn = march_first(H, dx, X, Y, wx, wy, p["L_dn"], d_step, blk, mode)
    dh_s = h_dn - slice_h
    with np.errstate(invalid="ignore", divide="ignore"):
        stag_geom = np.clip((p["k_s"] * dh_s - d_dn) / (p["k_s"] * dh_s), 0.0, None)
    return dict(shel_geom=np.nan_to_num(shel_geom, nan=0.0),
                shel_dh=np.nan_to_num(dh_w, nan=0.0),
                shel_d=d_up,                      # NaN 유지 (미차폐 구분용)
                stag_geom=np.nan_to_num(stag_geom, nan=0.0),
                stag_dh=np.nan_to_num(dh_s, nan=0.0))


def lat_parts(H, dx, X, Y, slice_h, lat_step, mode, C=None, p=None):
    """측면 협착 마칭 성분 — lat_step 에만 의존. mode='v3'(exact)면 lat_step 무시."""
    p = p or P
    C = p["C"] if C is None else C
    blk = slice_h + 4.0
    _, _, (px, py) = EX.wind_vectors(WIND)
    if is_exact(mode):
        return (march_lateral_exact(H, dx, X, Y, px, py, C, blk),
                march_lateral_exact(H, dx, X, Y, -px, -py, C, blk))
    latL = march_lateral(H, dx, X, Y, px, py, C, lat_step, blk, mode)
    latR = march_lateral(H, dx, X, Y, -px, -py, C, lat_step, blk, mode)
    return latL, latR


def static_parts(H, dx, X, Y, slice_h, mode, p=None):
    """스텝과 무관한 성분(옥상가속·개방마스크). `here` 샘플러도 모드를 따른다."""
    p = p or P
    here = _sampler(mode)(H, dx, X, Y)
    Roof = np.where((here > 6) & (here <= slice_h + 4) & ((slice_h - here) < p["r_h"]),
                    1 - (slice_h - here) / p["r_h"], 0.0)
    return dict(open=(H <= slice_h), Roof=Roof, here=here)


def field_of(st, lat, ro, p=None, h0=None, C=None):
    """성분 → 진단 풍속비 격자. run_validation._field_from_components 와 동일한 식."""
    p = p or P
    h0 = p["h0"] if h0 is None else h0
    C = p["C"] if C is None else C
    latL, latR = lat
    f_w = np.minimum(1.0, st["shel_dh"] / h0)
    f_s = np.minimum(1.0, st["stag_dh"] / h0)
    Conf = (1 - latL / C) + (1 - latR / C)
    S = (1 + p["a_ch"] * Conf
         - p["a_wk"] * st["shel_geom"] * f_w
         - p["a_st"] * st["stag_geom"] * f_s
         + p["a_rf"] * ro["Roof"])
    S = np.clip(S, p["S_min"], p["S_max"])
    out = np.full(S.shape, np.nan)
    out[ro["open"]] = S[ro["open"]]
    return out


def speedup_field(H, dx, wind_dir_deg=WIND, slice_h=2.0, p=None, mode="v3",
                  d_step=None, lat_step=None):
    """진단 풍속비 격자 S[ny,nx]. mode='v2' 는 DM.speedup_field 와 완전 동일.

    (풍향은 현재 WIND=270 고정 경로만 검증돼 있다 — EX.wind_vectors 로 일반화 가능.)
    """
    p = dict(p or P)
    if d_step is not None:
        p["d_step"] = d_step
    if lat_step is not None:
        p["lat_step"] = lat_step
    if wind_dir_deg != WIND:
        raise NotImplementedError("현재 검증 경로는 270° 고정")
    X, Y = _cell_coords(H, dx)
    st = stream_parts(H, dx, X, Y, slice_h, p["d_step"], mode, p)
    lt = lat_parts(H, dx, X, Y, slice_h, p["lat_step"], mode, p["C"], p)
    ro = static_parts(H, dx, X, Y, slice_h, mode, p)
    return field_of(st, lt, ro, p)


# ============================================================================
# 4. 램프 아티팩트 진단량
# ============================================================================
def ramp_diag(st, ro, p=None):
    """첫 차폐 Δh · 차폐셀 비율 · 유효 후류길이 L_w 분포.

    · dh_hit_*     : 첫 차폐 지점의 Δh (= 모델이 '본' 옥상고 − 슬라이스). 램프에 걸리면 붕괴.
    · hit_frac     : 개방셀 중 L_up 안에서 차폐를 만난 비율 (기하학적 가림 — 램프와 거의 무관)
    · shelter_frac : 개방셀 중 실제로 후류감속이 걸린 비율 (L_w > d 인 셀)
    · Lw_*         : L_w = k_w·Δh 분포
    · dead_wake_frac: 차폐를 만났는데도 L_w ≤ d 라 후류가 이미 죽은 비율 ← 결함의 직접 증상
    """
    p = p or P
    op = ro["open"]
    d = st["shel_d"]
    hit = op & ~np.isnan(d)
    dh = st["shel_dh"][hit]
    Lw = p["k_w"] * dh
    dd = d[hit]
    sh = op & (st["shel_geom"] > 0)
    dh_s = st["shel_dh"][sh]
    n_op = int(op.sum())

    def q(v, f):
        return float(f(v)) if v.size else float("nan")
    return dict(
        n_open=n_op,
        hit_frac=float(hit.sum() / n_op) if n_op else float("nan"),
        shelter_frac=float(sh.sum() / n_op) if n_op else float("nan"),
        # 살아있는 후류셀(shel_geom>0)만의 Δh — 직전 라운드 [V1] 이 보고한 값의 정의
        dh_shel_mean=q(dh_s, np.mean), dh_shel_med=q(dh_s, np.median),
        Lw_shel_mean=q(p["k_w"] * dh_s, np.mean),
        dh_hit_mean=q(dh, np.mean), dh_hit_med=q(dh, np.median),
        dh_hit_p10=q(dh, lambda v: np.percentile(v, 10)),
        dh_hit_p90=q(dh, lambda v: np.percentile(v, 90)),
        Lw_mean=q(Lw, np.mean), Lw_med=q(Lw, np.median),
        Lw_p10=q(Lw, lambda v: np.percentile(v, 10)),
        Lw_p90=q(Lw, lambda v: np.percentile(v, 90)),
        d_hit_mean=q(dd, np.mean),
        dead_wake_frac=float(np.mean(Lw <= dd)) if dh.size else float("nan"),
    )


# ============================================================================
# 5. 창(window) 로드 — CFD 재계산 0회
# ============================================================================
def load_windows(slices, use_poly=True, verbose=True):
    """(case, slice, raster) → {H, dx, S_cfd, 유효등급, …}. CFD 는 절대 재계산하지 않는다."""
    z = np.load(os.path.join(OUT_DIR, "cfd_pairs_fields.npz"))
    poly = {}
    if use_poly and os.path.exists(POLY_CACHE):
        zz = np.load(POLY_CACHE)
        poly = {k: zz[k] for k in zz.files}
    W = {}

    def add(key, sh, raster, H, dx, S_cfd, src):
        rv = EX.reference_validity(H, S_cfd, sh)
        dh = H[H > sh] - sh
        # 슬라이스 위로 올라오는 건물이 하나도 없으면 기준장·진단장 모두 상수 1.0 →
        # 상관계수가 정의되지 않는다. 성능 판정에 써서는 안 되는 퇴화 창이다.
        degen = (dh.size == 0)
        W[(key, sh, raster)] = dict(
            key=key, slice_h=sh, raster=raster, H=H, dx=dx, S_cfd=S_cfd, src=src,
            grade=("퇴화(건물없음)" if degen else (H0.grade_of(rv) if rv else "무효")),
            degenerate=bool(degen),
            lam=float(rv.get("lambda_blockage", float("nan"))) if rv else float("nan"),
            dhbar=float(dh.mean()) if dh.size else 0.0)

    for key in CASES:
        for sh in slices:
            tag = f"{key}|h{sh:g}|d270"
            if f"{tag}|H" not in z.files:
                continue
            add(key, sh, "bbox", z[f"{tag}|H"].astype(float),
                3.0 if key in SYNTH else 6.0, z[f"{tag}|S_cfd"].astype(float), "npz")
    if use_poly and poly:
        for key in CITIES:
            built = EX.build_case(key, quick=False, span=520.0, raster="poly")
            if built is None:
                continue
            H, dx = built[0], built[1]
            for sh in slices:
                nm = f"{key}|h{sh:g}|poly|S_cfd"
                if nm in poly:
                    add(key, sh, "poly", H.copy(), dx, poly[nm].astype(float), "poly-cache")
    if verbose:
        print(f"[load] 창 {len(W)}개 (CFD 신규계산 0회)")
    return W


# ============================================================================
# 6. v2 재현 검증 — 이식이 옳은가
# ============================================================================
def verify_v2(verbose=True):
    """3중 검증.
    (a) v2 벡터화 코어 ≡ DM.speedup_field (스칼라 원본) — 스텝을 바꿔가며 max|Δ|
    (b) v2 코어가 research/validation/fields_*.npz 의 S_dia 를 비트단위로 재현
    (c) metrics(S_cfd, v2) 가 results.json baseline 을 소수 4자리로 재현
    """
    rep = dict(vs_DM=[], vs_fields=[], vs_results=[], ok=True)
    # (a) 스칼라 원본과의 등가성 (작은 형상으로 충분 — 원본은 순수 파이썬 이중루프라 느리다)
    import geometries as G
    H, dx, _ = G.single_building(dx=6.0, Lx=300, Ly=240)
    for ls, ds in [(9.0, 14.0), (4.0, 7.0), (2.0, 3.0), (1.5, 2.0)]:
        p = dict(P); p["lat_step"] = ls; p["d_step"] = ds
        for sh in (2.0, 10.0):
            S_ref = DM.speedup_field(H, dx, wind_dir_deg=WIND, slice_h=sh, p=p)
            S_new = speedup_field(H, dx, slice_h=sh, p=p, mode="v2")
            m = ~np.isnan(S_ref) & ~np.isnan(S_new)
            mad = float(np.max(np.abs(S_ref[m] - S_new[m]))) if m.any() else 0.0
            nanmis = int(np.sum(np.isnan(S_ref) != np.isnan(S_new)))
            rep["vs_DM"].append(dict(lat_step=ls, d_step=ds, slice_h=sh,
                                     max_abs_diff=mad, nan_mismatch=nanmis))
            if mad > 1e-12 or nanmis:
                rep["ok"] = False
    # (b)(c) 게재 산출물 재현
    res = json.load(open(RESULTS_JSON, encoding="utf-8"))
    for key in ["single", "aligned", "staggered", "canyon", "gangnam"]:
        f = np.load(os.path.join(VAL_DIR, f"fields_{key}.npz"))
        H, dx = f["H"].astype(float), float(f["dx"])
        S_pub, S_cfd = f["S_dia"].astype(float), f["S_cfd"].astype(float)
        S_v2 = speedup_field(H, dx, slice_h=2.0, mode="v2")
        m = ~np.isnan(S_pub) & ~np.isnan(S_v2)
        mad = float(np.max(np.abs(S_pub[m] - S_v2[m]))) if m.any() else 0.0
        nanmis = int(np.sum(np.isnan(S_pub) != np.isnan(S_v2)))
        rep["vs_fields"].append(dict(case=key, max_abs_diff=mad, nan_mismatch=nanmis))
        got = PR.full_metrics(S_cfd, S_v2)
        pub = res["baseline"][key]
        row = dict(case=key)
        bad = False
        for k in ["n", "pearson", "spearman", "rmse", "mae", "bias", "fac2",
                  "hit", "dir_agree", "wake_recall"]:
            row[f"pub_{k}"] = pub[k]
            row[f"v2_{k}"] = got[k]
            if k == "n":
                bad |= (int(pub[k]) != int(got[k]))
            else:
                bad |= (round(float(pub[k]), 4) != round(float(got[k]), 4))
        row["match_4dp"] = not bad
        rep["vs_results"].append(row)
        if bad or mad > 1e-12 or nanmis:
            rep["ok"] = False
    if verbose:
        a = max(r["max_abs_diff"] for r in rep["vs_DM"])
        b = max(r["max_abs_diff"] for r in rep["vs_fields"])
        ok = all(r["match_4dp"] for r in rep["vs_results"])
        print(f"[verify] v2≡DM max|Δ|={a:.3e} · v2≡게재장 max|Δ|={b:.3e} · "
              f"results.json 4자리 재현={'OK' if ok else '실패'}")
    return rep


# ============================================================================
# 7. 수렴 스윕
# ============================================================================
def march_cost(lat_step, d_step, p=None, mode="v3n", dx=None):
    """개방셀 1개당 최악(미차폐) 샘플/셀 수 — 조기종료가 있으므로 상한.

    exact 는 스텝이 아니라 **격자 셀**을 순회하므로 비용이 dx 로 결정된다
    (축정렬 기준 L/dx). dx 를 모르면 검증격자 대표값 6 m 로 가정한다.
    """
    p = p or P
    if is_exact(mode):
        dxa = float(dx or 6.0)
        return int(math.ceil(p["L_up"] / dxa) + math.ceil(p["L_dn"] / dxa)
                   + 2 * math.ceil(p["C"] / dxa))
    return (math.floor(p["L_up"] / d_step) + math.floor(p["L_dn"] / d_step)
            + 2 * math.floor(p["C"] / lat_step))


def sweep(W, lat_steps, d_steps, modes=MODES, verbose=True):
    """스텝격자 전수 스윕. exact 모드는 스텝에 의존하지 않으므로 **한 번만** 계산하고
    같은 값을 모든 스텝칸에 채운다 — CSV 상에서 변동폭이 정확히 0 임이 드러난다."""
    rows = []
    t0 = time.time()
    keys = sorted(W.keys(), key=lambda k: (CASES.index(k[0]), k[1], k[2]))
    for n, k in enumerate(keys, 1):
        c = W[k]
        H, dx, sh = c["H"], c["dx"], c["slice_h"]
        X, Y = _cell_coords(H, dx)
        for mode in modes:
            ro = static_parts(H, dx, X, Y, sh, mode)
            if is_exact(mode):
                st1 = stream_parts(H, dx, X, Y, sh, 0.0, mode)
                lt1 = lat_parts(H, dx, X, Y, sh, 0.0, mode)
                SP = {ds: st1 for ds in d_steps}
                LP = {ls: lt1 for ls in lat_steps}
            else:
                SP = {ds: stream_parts(H, dx, X, Y, sh, ds, mode) for ds in d_steps}
                LP = {ls: lat_parts(H, dx, X, Y, sh, ls, mode) for ls in lat_steps}
            RD = {ds: ramp_diag(SP[ds], ro) for ds in d_steps}
            cached = None
            for ls in lat_steps:
                for ds in d_steps:
                    if is_exact(mode) and cached is not None:
                        m = cached                    # 스텝과 무관 — 재계산 불필요
                    else:
                        S = field_of(SP[ds], LP[ls], ro)
                        m = PR.full_metrics(c["S_cfd"], S)
                        cached = m
                    rows.append(dict(
                        section="cfd", mode=mode, sampler=MODE_LABEL[mode],
                        case=c["key"], slice_h=sh, raster=c["raster"], dx=dx,
                        lat_step=ls, d_step=ds, grade=c["grade"], lam_p=c["lam"],
                        degenerate=c["degenerate"],
                        dhbar=c["dhbar"],
                        march_cost=march_cost(ls, ds, mode=mode, dx=dx),
                        **RD[ds], **m))
        if verbose:
            print(f"  [sweep {n}/{len(keys)}] {k[0]:10s} h{k[1]:g} {k[2]:4s} "
                  f"{H.shape[0]}×{H.shape[1]}  ({time.time()-t0:.1f}s)", flush=True)
    return rows


# --- 수렴 판정 --------------------------------------------------------------
def _sel(rows, **kw):
    return [r for r in rows if all(r.get(k) == v for k, v in kw.items())]


def spread_of(rows, metric="pearson", **kw):
    """스텝격자 전체에서의 (max−min) 변동폭 + 기본값·최정밀값."""
    rs = _sel(rows, **kw)
    v = [float(r[metric]) for r in rs if r.get(metric) is not None and np.isfinite(r[metric])]
    if not v:
        return None
    base = _sel(rows, lat_step=BASE_STEPS[0], d_step=BASE_STEPS[1], **kw)
    fine = _sel(rows, lat_step=FINE_STEPS[0], d_step=FINE_STEPS[1], **kw)
    return dict(n=len(v), min=min(v), max=max(v), spread=max(v) - min(v),
                base=float(base[0][metric]) if base else float("nan"),
                fine=float(fine[0][metric]) if fine else float("nan"))


def axis_spread(rows, metric="pearson", **kw):
    """축별 기여 분해 — d_step 축(lat 고정 9)과 lat_step 축(d 고정 14) 각각의 변동폭."""
    d_only = [float(r[metric]) for r in _sel(rows, lat_step=9.0, **kw)]
    l_only = [float(r[metric]) for r in _sel(rows, d_step=14.0, **kw)]
    return dict(d_axis=(max(d_only) - min(d_only)) if d_only else float("nan"),
                lat_axis=(max(l_only) - min(l_only)) if l_only else float("nan"))


def recommend_steps(rows, mode="v3n", metric="pearson", tol=0.01, slice_h=2.0):
    """v3 에서 최정밀값(1.5/2)과 tol 이내로 일치하면서 march_cost 가 최소인 스텝조합.

    '모든 창에서 동시에' 만족해야 한다 — 한 형상만 맞는 조합은 채택하지 않는다.
    """
    rs = [r for r in _sel(rows, mode=mode, section="cfd") if not r.get("degenerate")]
    wins = sorted({(r["case"], r["slice_h"], r["raster"]) for r in rs})
    ref = {}
    for w in wins:
        f = [r for r in rs if (r["case"], r["slice_h"], r["raster"]) == w
             and r["lat_step"] == FINE_STEPS[0] and r["d_step"] == FINE_STEPS[1]]
        if f and np.isfinite(float(f[0][metric])):
            ref[w] = float(f[0][metric])
    wins = [w for w in wins if w in ref]
    combos = sorted({(r["lat_step"], r["d_step"]) for r in rs})
    out = []
    for ls, ds in combos:
        devs = []
        for w in wins:
            g = [r for r in rs if (r["case"], r["slice_h"], r["raster"]) == w
                 and r["lat_step"] == ls and r["d_step"] == ds]
            if g and w in ref:
                devs.append(abs(float(g[0][metric]) - ref[w]))
        if not devs:
            continue
        out.append(dict(lat_step=ls, d_step=ds, max_dev=max(devs),
                        mean_dev=float(np.mean(devs)), cost=march_cost(ls, ds),
                        pass_tol=bool(max(devs) <= tol)))
    ok = [o for o in out if o["pass_tol"]]
    best = min(ok, key=lambda o: (o["cost"], o["max_dev"])) if ok else \
        min(out, key=lambda o: o["max_dev"])
    return best, out


# ============================================================================
# 8. 라스터 해상도(dx) 축 — CFD 기준장은 고정, 모델 입력 래스터만 바꾼다
# ============================================================================
def _build_at_dx(key, dx):
    """형상 키 → dx 해상도 H. 합성형상은 해석적 정의, 실도시는 bbox 래스터화."""
    import geometries as G
    if key in CITIES:
        fn = EX.gangnam_block if key == "gangnam" else EX.bronx_block
        got = fn(dx=dx, span=520.0, raster="bbox")
        return None if got is None else got[0]
    return G.ALL[key](dx=dx)[0]


def _resample_to(field, dx_src, shape_dst, dx_dst):
    """S_dia(dx_src 격자) → dx_dst 격자로 최근접 재표본. 격자 밖 = NaN."""
    ny, nx = shape_dst
    ii, jj = np.meshgrid(np.arange(nx), np.arange(ny))
    X, Y = (ii + 0.5) * dx_dst, (jj + 0.5) * dx_dst
    i = np.floor(X / dx_src).astype(np.int64)
    j = np.floor(Y / dx_src).astype(np.int64)
    sy, sx = field.shape
    ok = (i >= 0) & (i < sx) & (j >= 0) & (j < sy)
    out = np.full((ny, nx), np.nan)
    out[ok] = field[np.clip(j, 0, sy - 1)[ok], np.clip(i, 0, sx - 1)[ok]]
    return out


def dx_sweep(W, dx_list=DX_LIST, steps=((9.0, 14.0), (1.5, 2.0)), modes=MODES,
             slices=(2.0, 10.0), verbose=True):
    """모델 입력 래스터 해상도 dx 를 바꿔가며 같은 CFD 기준장에 대고 재는 수렴성.

    CFD 는 각 형상의 고유 dx(합성 3 m, 실도시 6 m)에서 한 번 푼 것을 **그대로** 쓴다
    (재계산 금지). 진단모델만 dx 를 바꿔 계산하고 기준장 격자로 최근접 재표본한다.
    이렇게 하면 dx 감도가 순수하게 **모델 쪽 이산화**의 성질로 분리된다.
    """
    rows = []
    for key in CASES:
        for sh in slices:
            ref = W.get((key, sh, "bbox"))
            if ref is None:
                continue
            S_cfd = ref["S_cfd"]
            for dxm in dx_list:
                H = _build_at_dx(key, dxm)
                if H is None:
                    continue
                X, Y = _cell_coords(H, dxm)
                for mode in modes:
                    ro = static_parts(H, dxm, X, Y, sh, mode)
                    for ls, ds in steps:
                        st = stream_parts(H, dxm, X, Y, sh, ds, mode)
                        lt = lat_parts(H, dxm, X, Y, sh, ls, mode)
                        S = field_of(st, lt, ro)
                        Sr = _resample_to(S, dxm, S_cfd.shape, ref["dx"])
                        m = PR.full_metrics(S_cfd, Sr)
                        rd = ramp_diag(st, ro)
                        rows.append(dict(section="dx", mode=mode,
                                         sampler=MODE_LABEL[mode], case=key,
                                         slice_h=sh, raster="bbox", dx=dxm,
                                         lat_step=ls, d_step=ds,
                                         grade=ref["grade"], lam_p=ref["lam"],
                                         dhbar=ref["dhbar"],
                                         march_cost=march_cost(ls, ds, mode=mode,
                                                               dx=dxm),
                                         **rd, **m))
            if verbose:
                print(f"  [dx {key:10s} h{sh:g}] 완료", flush=True)
    return rows


# ============================================================================
# 9. 정식 지표표
# ============================================================================
# 전지표 목록 — Δ 를 pearson 하나로만 보고하면 체리피킹이 된다(적대검증 major#1).
# 아래 11개 전부를 모든 창에 대해 산출하고 CSV/JSON 에 싣는다.
FULL_MET = ["pearson", "spearman", "rmse", "mae", "bias", "fac2", "hit",
            "dir_agree", "dir_agree_uncond", "wake_recall", "decel_precision"]
# 값이 클수록 좋은 지표 / 작을수록 좋은 지표 / 0 에 가까울수록 좋은 지표
MET_BIG = {"pearson", "spearman", "fac2", "hit", "dir_agree", "dir_agree_uncond",
           "wake_recall", "decel_precision"}
MET_SMALL = {"rmse", "mae"}
MET_ZERO = {"bias"}


def met_gain(metric, new, old):
    """지표 방향을 반영한 '개선량'. 양수 = 개선. 비교불가면 NaN."""
    if not (np.isfinite(new) and np.isfinite(old)):
        return float("nan")
    if metric in MET_BIG:
        return float(new - old)
    if metric in MET_SMALL:
        return float(old - new)
    return float(abs(old) - abs(new))          # bias


def headline_table(W, lat_step, d_step, verbose=True):
    """정식 지표표. 한 창에 대해 네 가지 설정을 같은 기준장에 대고 계산한다.

      v2base : bilinear + 게재 스텝(9/14)      = 논문이 실제로 싣고 있는 값
      v2     : bilinear + 권장 스텝(lat/d)      = 스텝 효과를 분리하기 위한 대조
      v3n    : nearest  + 권장 스텝(lat/d)      = 중간 단계(스텝 잔여 자유도 있음)
      v3     : exact 광선추적(스텝 없음)         = **채택본**

    Δ 는 pearson 만이 아니라 FULL_MET 전부에 대해 낸다.
    """
    rows = []
    keys = sorted(W.keys(), key=lambda k: (CASES.index(k[0]), k[1], k[2]))
    for k in keys:
        c = W[k]
        H, dx, sh = c["H"], c["dx"], c["slice_h"]
        X, Y = _cell_coords(H, dx)
        rec = dict(case=c["key"], slice_h=sh, raster=c["raster"], dx=dx,
                   grade=c["grade"], degenerate=c["degenerate"], lam_p=c["lam"],
                   dhbar=c["dhbar"], lat_step=lat_step, d_step=d_step, n=None)
        for mode in MODES:
            ro = static_parts(H, dx, X, Y, sh, mode)
            st = stream_parts(H, dx, X, Y, sh, d_step, mode)
            lt = lat_parts(H, dx, X, Y, sh, lat_step, mode)
            S = field_of(st, lt, ro)
            m = PR.full_metrics(c["S_cfd"], S)
            rec["n"] = m["n"]
            for kk, vv in m.items():
                if kk != "n":
                    rec[f"{mode}_{kk}"] = vv
            for kk, vv in ramp_diag(st, ro).items():
                rec[f"{mode}_{kk}"] = vv
        # 현행 게재/앱 설정(v2 + 9/14) — 논문이 실제로 싣고 있는 값. 대체 전/후 대조용.
        ro = static_parts(H, dx, X, Y, sh, "v2")
        st = stream_parts(H, dx, X, Y, sh, BASE_STEPS[1], "v2")
        lt = lat_parts(H, dx, X, Y, sh, BASE_STEPS[0], "v2")
        mb = PR.full_metrics(c["S_cfd"], field_of(st, lt, ro))
        for kk, vv in mb.items():
            if kk != "n":
                rec[f"v2base_{kk}"] = vv
        for kk in FULL_MET:
            # d_*      : 샘플러 단독효과 (같은 권장스텝 위에서 v2 → v3n)
            # dbase_*  : 게재값 → 채택본(v3 exact) 전체효과  ← 논문 표에 실을 Δ
            # dnear_*  : 채택본이 중간단계(nearest)보다 나은가
            rec[f"d_{kk}"] = rec[f"v3n_{kk}"] - rec[f"v2_{kk}"]
            rec[f"dbase_{kk}"] = rec[f"v3_{kk}"] - rec[f"v2base_{kk}"]
            rec[f"dnear_{kk}"] = rec[f"v3_{kk}"] - rec[f"v3n_{kk}"]
            # 방향 반영 개선량(양수 = 개선). 표에서 '악화한 지표'를 세는 데 쓴다.
            rec[f"gain_{kk}"] = met_gain(kk, rec[f"v3_{kk}"], rec[f"v2base_{kk}"])
        rec["n_metrics_worse"] = int(sum(
            1 for kk in FULL_MET
            if np.isfinite(rec[f"gain_{kk}"]) and rec[f"gain_{kk}"] < -1e-9))
        rec["n_metrics_better"] = int(sum(
            1 for kk in FULL_MET
            if np.isfinite(rec[f"gain_{kk}"]) and rec[f"gain_{kk}"] > 1e-9))
        # 논문 게재값과의 대조 (slice 2 · bbox 행에만 존재)
        if sh == 2.0 and c["raster"] == "bbox" and c["key"] in PAPER:
            for kk, vv in PAPER[c["key"]].items():
                rec[f"paper_{kk}"] = vv
            rec["d_paper_pearson"] = rec["v3_pearson"] - PAPER[c["key"]]["pearson"]
        rows.append(rec)
        if verbose:
            print(f"  [table] {c['key']:10s} h{sh:g} {c['raster']:4s} "
                  f"r: {rec['v2base_pearson']:+.4f} → v3n {rec['v3n_pearson']:+.4f} "
                  f"→ exact {rec['v3_pearson']:+.4f}  "
                  f"(지표 {rec['n_metrics_better']}개 개선/{rec['n_metrics_worse']}개 악화) "
                  f"[{c['grade']}]", flush=True)
    return rows


# ============================================================================
# 10. 출력
# ============================================================================
def write_csv(rows, path):
    cols, seen = [], set()
    for r in rows:
        for k in r:
            if k not in seen:
                seen.add(k); cols.append(k)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None or
                            (isinstance(r.get(k), float) and not np.isfinite(r[k]))
                            else r.get(k)) for k in cols})
    return path


def _md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 16), b""):
            h.update(b)
    return h.hexdigest()


def _f(v, nd=3, dash="—"):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return dash
    return dash if not np.isfinite(v) else f"{v:.{nd}f}"


def _sf(v, nd=3, dash="—"):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return dash
    return dash if not np.isfinite(v) else f"{v:+.{nd}f}"


CASE_KO = dict(single="단일건물(60 m)", aligned="정렬배열 3×3(40 m)",
               staggered="엇갈림배열 3×3(40 m)", canyon="협곡(정렬)",
               gangnam="강남 실블록", bronx="브롱크스 실블록")


def write_summary(path, ver, sweep_rows, dxrows, table, best, cand, meta):
    L = []
    A = L.append
    A("# 진단모델 v3 — 샘플러 결함의 정정(해석적 광선추적)과 전면 재산출\n")
    A(f"생성: {meta['ts']} · Python `{sys.version.split()[0]}` · "
      f"파라미터 **미변경**(h₀={P['h0']:g}, C={P['C']:g}, "
      f"a_ch={P['a_ch']}, a_wk={P['a_wk']}, a_st={P['a_st']}, a_rf={P['a_rf']})\n")
    A(f"CFD 기준장 신규계산 **0회** (`cfd_pairs_fields.npz` + poly 스크래치 캐시 재사용) · "
      f"`results.json` md5 `{meta['results_md5']}` "
      f"{'불변 확인' if meta['results_md5'] == RESULTS_MD5 else '**변경됨 — 경고**'}\n")
    A("\n> **읽는 순서에 대한 경고.** 이 문서의 헤드라인 지표는 pearson 이지만, "
      "pearson 만 보면 결론이 뒤집힌다. §7.5 의 **전지표 대조표**를 반드시 함께 읽어라. "
      "v3 는 감속을 더 많이 예측하는 방향으로 움직이며, 그 결과 재현율 계열(wake_recall)은 "
      "오르고 정밀도·오차 계열(decel_precision·fac2·rmse)은 창에 따라 내려간다.\n")

    # ---------------- 1. 결함 ----------------
    A("\n---\n\n## 1. 무엇이 잘못돼 있었나 — 이중선형 샘플러의 램프 아티팩트\n")
    A("`research/validation/diagnostic_model.py` 의 `_make_sampler` 는 건물 옥상고 격자 "
      "`H` 를 **bilinear 로 보간**해서 읽는다. 그런데 `H` 는 셀 안에서 상수인 "
      "**계단형 래스터**다. 건물 벽은 램프가 아니라 계단이다. "
      "계단형 격자에 bilinear 를 씌우면 모든 건물 경계에 **폭 dx 의 인공 램프**가 생긴다.\n")
    A("```\n"
      "        실제 H (계단)          bilinear 가 보는 H (램프)\n"
      "      ────┐                  ────╲\n"
      "          │ 60 m                  ╲  60 m\n"
      "      ────┘                  ──────╲────\n"
      "        ↑ 벽                   ↑ 폭 dx 의 가짜 경사\n"
      "```\n")
    A("레이마칭의 차폐 판정은 `h > blk = slice_h + 4` 다. 램프 위에서 이 문턱을 처음 넘으면 "
      "거기서 읽은 `h` 는 **진짜 옥상고가 아니라 램프 중간값**이다. 연쇄적으로\n")
    A("```\n"
      "  Δh = h − slice_h            ← 과소평가\n"
      "  L_w = k_w·Δh  (k_w = 8)     ← 같은 비율로 짧아짐\n"
      "  Shelter = max(0,(L_w−d)/L_w)·min(1,Δh/h₀)   ← 즉시 0 으로 붕괴\n"
      "```\n")
    A("결정적으로 이 결함은 **d_step 에 의존해 숨는다**. `d_step ≫ dx` 면 마칭이 램프를 "
      "건너뛰어 건물 내부의 정확한 `h` 를 읽지만, `d_step ≲ dx` 면 반드시 램프에 걸린다. "
      f"게재 설정은 `d_step={BASE_STEPS[1]:g} m`, 라스터는 `dx=3~6 m` 다. "
      "즉 **게재값은 '우연히 램프를 건너뛰는' 평활화 길이에서 산출된 값**이었고, "
      "스텝을 정밀화할수록 지표가 나빠지는 가짜 발산이 관측됐다. "
      "스텝→0 극한은 수렴값이 아니라 **퇴화 극한**이었다.\n")

    A("\n### 1.1 고치는 방법이 하나가 아니다 — 최근접 vs 해석적 광선추적\n")
    A("계단형 격자를 옳게 읽는 방법에는 단계가 있다.\n")
    A("\n| 이름 | 읽는 방식 | Δh | 거리 d | 스텝 파라미터 |")
    A("|---|---|---|---|---|")
    A("| `v2` (게재) | bilinear 보간 + 스텝 마칭 | **틀림**(램프 중간값) | 스텝 배수 | "
      "`d_step`·`lat_step` |")
    A("| `v3n` (최근접) | 셀 상수 샘플 + 스텝 마칭 | 정확 | **스텝 배수(양자화)** | "
      "`d_step`·`lat_step` |")
    A("| **`v3` (채택)** | **해석적 광선추적(DDA)** | **정확** | **정확(벽면까지)** | "
      "**없음** |")
    A("\n최근접은 **Δh 만** 고친다. 거리 `d` 는 여전히 스텝의 배수로 양자화되므로 "
      "`Shelter = max(0,(L_w−d)/L_w)` 안의 `d` 가 스텝에 끌려다니고, d_step 축 변동폭이 "
      "0 이 아니라 0.002~0.039 만큼 남는다. 게다가 표본점이 셀 경계에 정확히 착지하면"
      "(예: `dx=6`, `lat_step=9` → `9k/6 = 1.5k`, 홀수 `k` 전부) `floor()` 의 타이브레이크가 "
      "부동소수점 오차에 좌우된다 — 최근접이 **새로 들여온** 취약성이다.\n")
    A("\n**`v3` 는 Amanatides–Woo 격자순회(DDA)** 로 광선이 지나는 셀을 빠짐없이 순서대로 "
      "방문한다. 첫 차폐셀은 광선이 실제로 처음 만나는 건물셀이고, `h` 는 그 셀의 참값이며, "
      "`d` 는 그 셀 **입사면(= 건물 벽면)까지의 정확한 거리**다. "
      "따라서 `d_step`·`lat_step` 이 **정의에서 사라진다** — 스텝 축 변동폭은 '작다'가 아니라 "
      "**구조적으로 정확히 0** 이고, 셀 경계 타이브레이크도 없다(경계는 순회의 일부다). "
      "계단형 격자에 대한 차폐질의의 **정확해**이므로, 최근접은 이것의 이산 근사에 해당한다. "
      "자유파라미터가 2개 줄어든다는 점이 채택의 핵심 근거다.\n")

    # ---------------- 2. v2 재현 ----------------
    A("\n---\n\n## 2. 먼저: v2 모드가 게재값을 재현하는가\n")
    A("세 모드는 **같은 코드에서 스위치**로 고른다. 이식이 옳다는 증거로 3중 검증을 했다.\n")
    a = max(r["max_abs_diff"] for r in ver["vs_DM"])
    b = max(r["max_abs_diff"] for r in ver["vs_fields"])
    A(f"\n1. **v2 코어 ≡ 원본 `DM.speedup_field`(스칼라 이중루프)** — "
      f"스텝 4조합 × slice{{2,10}} 전부에서 `max|Δ| = {a:.2e}`, NaN 마스크 불일치 0.\n")
    A(f"2. **v2 코어 ≡ 게재 산출물 `research/validation/fields_*.npz` 의 `S_dia`** — "
      f"5형상 전부 `max|Δ| = {b:.2e}`.\n")
    A("3. **지표 재현** — 게재 `results.json` 의 `baseline` 과 소수 4자리 비교:\n")
    A("\n| 형상 | n | pearson (게재→v2) | spearman | rmse | bias | fac2 | 4자리 일치 |")
    A("|---|---:|---|---|---|---|---|:--:|")
    for r in ver["vs_results"]:
        A(f"| {CASE_KO.get(r['case'], r['case'])} | {r['pub_n']} | "
          f"{r['pub_pearson']:.4f} → {r['v2_pearson']:.4f} | "
          f"{r['pub_spearman']:.4f} → {r['v2_spearman']:.4f} | "
          f"{r['pub_rmse']:.4f} → {r['v2_rmse']:.4f} | "
          f"{r['pub_bias']:.4f} → {r['v2_bias']:.4f} | "
          f"{r['pub_fac2']:.4f} → {r['v2_fac2']:.4f} | "
          f"{'✔' if r['match_4dp'] else '✘'} |")
    A(f"\n→ **{'전 항목 일치. 이식은 옳다.' if ver['ok'] else '불일치 발생 — 이식 오류.'}** "
      "따라서 이후의 차이는 전부 샘플러에서 나온 것이다.\n")

    # ---------------- 3. 수렴 ----------------
    A("\n---\n\n## 3. 수렴성\n")
    A(f"스윕: `lat_step` {LAT_STEPS} × `d_step` {D_STEPS} (36조합) × 6형상 × "
      f"slice{{2,10}} × 실도시 raster{{bbox,poly}}. 전 지표가 "
      "`out/v3_convergence.csv` 에 있다. 아래는 pearson 변동폭(스텝격자 전체 max−min).\n")
    A("\n### 3.1 형상별 스텝 변동폭 — v2 vs v3n vs v3(exact)\n")
    A("| 형상 | slice | raster | 유효등급 | v2 변동폭 | v3n 변동폭 | **v3 변동폭** | "
      "v2 기본(9/14) | v3n 기본(9/14) | **v3 값** |")
    A("|---|---:|---|---|---:|---:|---:|---:|---:|---:|")
    wins = sorted({(r["case"], r["slice_h"], r["raster"]) for r in sweep_rows},
                  key=lambda w: (CASES.index(w[0]), w[1], w[2]))
    n_ok = n_tot = 0
    fails, worst2, worstn, worstx = [], 0.0, 0.0, 0.0
    for w in wins:
        s2 = spread_of(sweep_rows, "pearson", mode="v2", section="cfd",
                       case=w[0], slice_h=w[1], raster=w[2])
        sn = spread_of(sweep_rows, "pearson", mode="v3n", section="cfd",
                       case=w[0], slice_h=w[1], raster=w[2])
        sx = spread_of(sweep_rows, "pearson", mode="v3", section="cfd",
                       case=w[0], slice_h=w[1], raster=w[2])
        if not sx:
            continue
        g = [r for r in sweep_rows if (r["case"], r["slice_h"], r["raster"]) == w][0]
        ok = sx["spread"] <= 1e-12
        n_tot += 1; n_ok += int(ok)
        worst2 = max(worst2, s2["spread"]); worstn = max(worstn, sn["spread"])
        worstx = max(worstx, sx["spread"])
        if not ok:
            fails.append((w, sx["spread"]))
        A(f"| {CASE_KO.get(w[0], w[0])} | {w[1]:g} | {w[2]} | {g['grade']} | "
          f"{_f(s2['spread'])} | {_f(sn['spread'])} | **{sx['spread']:.0e}** | "
          f"{_sf(s2['base'],4)} | {_sf(sn['base'],4)} | **{_sf(sx['base'],4)}** |")
    A(f"\n→ 최악 스텝 변동폭: v2 **{worst2:.4f}** → v3n **{worstn:.4f}** → "
      f"v3(exact) **{worstx:.1e}**.")
    if fails:
        A("변동폭이 0 이 아닌 창: " + ", ".join(
            f"{CASE_KO.get(w[0], w[0])}/h{w[1]:g}/{w[2]}({s:.1e})" for w, s in fails) +
          " — exact 는 스텝을 읽지 않으므로 이 값은 0 이어야 한다. 0 이 아니면 버그다.\n")
    else:
        A(f"\n**v3 는 {n_tot}/{n_tot} 창에서 변동폭이 정확히 0 이다.** 근사가 좋아서가 아니라 "
          "스텝 파라미터가 모델 정의에 존재하지 않기 때문이다 — 이것이 v3n(최근접)과의 "
          "질적 차이다. v3n 은 최악 "
          f"{worstn:.4f} 의 잔여 이산화 자유도를 남긴다.\n")

    A("\n### 3.2 어느 축이 문제였나 (변동폭의 축분해, slice 2 m)\n")
    A("| 형상 | raster | v2 d축 | v2 lat축 | v3n d축 | v3n lat축 | v3 d축 | v3 lat축 |")
    A("|---|---|---:|---:|---:|---:|---:|---:|")
    for w in [w for w in wins if w[1] == 2.0]:
        aa = {}
        for mode in MODES:
            aa[mode] = axis_spread(sweep_rows, "pearson", mode=mode, section="cfd",
                                   case=w[0], slice_h=w[1], raster=w[2])
        A(f"| {CASE_KO.get(w[0], w[0])} | {w[2]} | {_f(aa['v2']['d_axis'])} | "
          f"{_f(aa['v2']['lat_axis'])} | {_f(aa['v3n']['d_axis'])} | "
          f"{_f(aa['v3n']['lat_axis'])} | {aa['v3']['d_axis']:.0e} | "
          f"{aa['v3']['lat_axis']:.0e} |")
    A("\n→ v2 의 미수렴은 거의 전적으로 **d_step 축**이다(lat_step 축은 원래 작았다). "
      "d_step 축이 곧 램프 축이라는 사실과 정확히 일치한다. "
      "v3n 은 d축을 크게 줄이지만 완전히 없애지는 못한다(거리 양자화가 남는다). "
      "v3 는 두 축 모두 정확히 0 이다.\n")

    # ---------------- 4. dx ----------------
    A("\n---\n\n## 4. 남아 있는 축 — 라스터 해상도 dx (**수렴하지 않는다**)\n")
    A("> **이 절의 결론을 먼저 쓴다: 수렴 주장은 스텝 축에 한정된다.** "
      "dx 축은 v2·v3n·v3 어디에서도 수렴하지 않으며, v3 에서는 **dx 가 지배적 이산화 "
      "오차원이 된다**(스텝 축을 0 으로 만들었기 때문에 상대적으로도, 절대적으로도).\n")
    A("\nCFD 기준장은 각 형상 고유 해상도에서 한 번 푼 것을 **고정**하고(재계산 금지), "
      "진단모델의 입력 래스터만 `dx ∈ " + str([f'{d:g}' for d in DX_LIST]).replace("'", "") +
      " m` 로 바꿔 계산한 뒤 기준장 격자로 최근접 재표본해 비교했다.\n")
    A("\n이 축에는 두 효과가 섞여 있다: **(a)** 건물 윤곽의 격자 양자화(형상 자체가 거칠어짐), "
      "**(b)** 샘플러의 램프 폭(= dx). (a)는 세 모드가 **똑같이** 겪으므로, "
      "모드 간 dx 감도 **차이**는 순수하게 (b)다. (a)는 샘플러로 고칠 수 없다.\n")
    A(f"\n### 4.1 pearson 의 dx 변동폭 (기본스텝 {BASE_STEPS[0]:g}/{BASE_STEPS[1]:g}, slice 2 m)\n")
    hdr = "| 형상 | " + " | ".join(f"v2 dx={d:g}" for d in DX_LIST) + " | v2 변동폭 | "
    hdr += " | ".join(f"v3 dx={d:g}" for d in DX_LIST) + " | **v3 변동폭** |"
    A(hdr)
    A("|---|" + "---:|" * (2 * len(DX_LIST) + 2))
    dxsp = []
    for key in CASES:
        cells, spreads = [], []
        for mode in ("v2", "v3"):
            vals = []
            for dxm in DX_LIST:
                g = _sel(dxrows, section="dx", mode=mode, case=key, slice_h=2.0,
                         dx=dxm, lat_step=BASE_STEPS[0], d_step=BASE_STEPS[1])
                vals.append(float(g[0]["pearson"]) if g else float("nan"))
            cells.append(vals)
            fv = [v for v in vals if np.isfinite(v)]
            spreads.append(max(fv) - min(fv) if fv else float("nan"))
        dxsp.append((key, spreads[0], spreads[1]))
        A(f"| {CASE_KO.get(key, key)} | " +
          " | ".join(_sf(v) for v in cells[0]) + f" | {_f(spreads[0])} | " +
          " | ".join(_sf(v) for v in cells[1]) + f" | **{_f(spreads[1])}** |")
    better = [k for k, a2, a3 in dxsp if np.isfinite(a2) and np.isfinite(a3) and a3 < a2]
    worse = [(k, a2, a3) for k, a2, a3 in dxsp
             if np.isfinite(a2) and np.isfinite(a3) and a3 >= a2]
    w2 = max((a2 for _, a2, _ in dxsp if np.isfinite(a2)), default=float("nan"))
    w3 = max((a3 for _, _, a3 in dxsp if np.isfinite(a3)), default=float("nan"))
    A(f"\n→ 최악 dx 변동폭은 v2 {_f(w2)} → v3 {_f(w3)}. "
      f"{len(better)}/{len(dxsp)} 형상에서 v3 가 더 둔감하다.")
    if worse:
        A("\n**v3 가 더 크게(또는 같게) 흔들린 형상**: " +
          ", ".join(f"{CASE_KO.get(k, k)}(v2 {a2:.3f} → v3 {a3:.3f})"
                    for k, a2, a3 in worse) +
          ". 실도시는 dx 를 바꾸면 **건물 면적비 자체가 변해** 비교의 전제가 무너진다"
          "(폴리곤을 격자에 담는 비율이 달라진다). 따라서 실도시 dx 행은 "
          "'모델의 dx 감도'가 아니라 '형상 표현의 dx 감도'가 섞인 값이다. "
          "**이 점은 숨기지 않고 그대로 보고한다.**\n")
    else:
        A("\n전 형상에서 v3 가 dx 에 더 둔감하다.\n")
    A(f"\nv3 에 남은 dx 변동폭은 스텝 변동폭(정확히 0)보다 **무조건 크다**. "
      "즉 v3 전환의 효과는 '이산화 오차를 없앴다'가 아니라 "
      "**'지배적 오차원을 통제 가능한 축(dx)으로 옮겼다'** 이다. "
      "dx 는 자료 해상도가 정하는 물리적 제약이고 스텝처럼 임의로 고를 수 있는 값이 "
      "아니므로 이 이동 자체가 이득이지만, **수렴했다고 말할 수는 없다.**\n")
    A(f"\n### 4.2 첫 차폐 Δh 평균(m) 의 dx 의존 (정밀스텝 "
      f"{FINE_STEPS[0]:g}/{FINE_STEPS[1]:g}, slice 2 m)\n")
    A("램프에 확실히 걸리는 정밀스텝에서 본다. v2 가 읽는 Δh 는 "
      "**램프 폭(dx)과 마칭 스텝의 정렬관계**가 결정하므로 dx 에 대해 단조롭지도 않다. "
      "v3 는 건물 실제 높이를 그대로 읽으므로 dx 와 무관해야 한다.\n")
    A("\n| 형상 | " + " | ".join(f"v2 dx={d:g}" for d in DX_LIST) + " | v2 범위 | " +
      " | ".join(f"v3 dx={d:g}" for d in DX_LIST) + " | **v3 범위** |")
    A("|---|" + "---:|" * (2 * len(DX_LIST) + 2))
    for key in CASES:
        cells, rng = [], []
        for mode in ("v2", "v3"):
            vals = []
            for dxm in DX_LIST:
                g = _sel(dxrows, section="dx", mode=mode, case=key, slice_h=2.0,
                         dx=dxm, lat_step=FINE_STEPS[0], d_step=FINE_STEPS[1])
                vals.append(float(g[0]["dh_shel_mean"]) if g else float("nan"))
            cells.append(vals)
            fv = [v for v in vals if np.isfinite(v)]
            rng.append(max(fv) - min(fv) if fv else float("nan"))
        A(f"| {CASE_KO.get(key, key)} | " + " | ".join(_f(v, 1) for v in cells[0]) +
          f" | {_f(rng[0],1)} | " + " | ".join(_f(v, 1) for v in cells[1]) +
          f" | **{_f(rng[1],1)}** |")
    A("\n→ v2 가 '건물이 얼마나 높다고 보는가'가 라스터 해상도에 따라 수 배씩, "
      "그것도 **비단조로** 달라진다. 즉 dx 는 통제되지 않은 자유파라미터였다. "
      "v3 의 Δh 는 합성형상에서 정확히 실제 옥상고−slice 이고 dx 에 완전히 불변이다"
      "(실도시는 폴리곤을 격자에 담는 과정에서만 변한다).\n")

    # ---------------- 5. 램프 정량 ----------------
    A("\n---\n\n## 5. 램프 아티팩트의 크기 — 물리량으로\n")
    A("`d_step` 을 14 m(램프를 건너뜀) → 2 m(램프에 걸림)로 바꿨을 때 "
      "**첫 차폐 지점에서 모델이 읽은 Δh** 가 어떻게 되는지 본다. "
      "차폐셀 비율(기하학적 가림)은 거의 그대로인데 Δh 만 붕괴한다면, "
      "그건 기하가 바뀐 게 아니라 **읽기가 틀린 것**이다.\n")
    A("\n### 5.1 첫 차폐 Δh 평균 (m) — 살아있는 후류셀 기준, slice 2 m, bbox\n")
    A("\n| 형상 | dx | v2 d=14 | v2 d=2 | v2 붕괴율 | v3n d=14 | v3n d=2 | "
      "**v3(exact)** | 실제 Δh̄ |")
    A("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for key in CASES:
        rr = {}
        for mode in MODES:
            for ds in (14.0, 2.0):
                g = _sel(sweep_rows, section="cfd", mode=mode, case=key, slice_h=2.0,
                         raster="bbox", lat_step=9.0, d_step=ds)
                rr[(mode, ds)] = float(g[0]["dh_shel_mean"]) if g else float("nan")
        g0 = _sel(sweep_rows, section="cfd", mode="v3", case=key, slice_h=2.0,
                  raster="bbox", lat_step=9.0, d_step=14.0)
        dhb = float(g0[0]["dhbar"]) if g0 else float("nan")
        drop = ((rr[("v2", 2.0)] / rr[("v2", 14.0)] - 1) * 100
                if rr[("v2", 14.0)] else float("nan"))
        dxv = 3.0 if key in SYNTH else 6.0
        A(f"| {CASE_KO.get(key, key)} | {dxv:g} | {_f(rr[('v2',14.0)],1)} | "
          f"{_f(rr[('v2',2.0)],1)} | {_f(drop,1)}% | {_f(rr[('v3n',14.0)],1)} | "
          f"{_f(rr[('v3n',2.0)],1)} | **{_f(rr[('v3',14.0)],1)}** | {_f(dhb,1)} |")
    A("\n### 5.2 차폐셀 비율 · 유효 후류길이 L_w (slice 2 m, bbox)\n")
    A("| 형상 | 차폐셀비율 v2 d=14 → d=2 | **v3** | L_w 평균(m) v2 d=14 → d=2 | "
      "**v3** | 후류사멸률 v2 d=14 → d=2 | **v3** |")
    A("|---|---|---:|---|---:|---|---:|")
    for key in CASES:
        def gv(mode, ds, col):
            g = _sel(sweep_rows, section="cfd", mode=mode, case=key, slice_h=2.0,
                     raster="bbox", lat_step=9.0, d_step=ds)
            return float(g[0][col]) if g else float("nan")
        A(f"| {CASE_KO.get(key, key)} | "
          f"{_f(gv('v2',14.0,'shelter_frac'))} → {_f(gv('v2',2.0,'shelter_frac'))} | "
          f"**{_f(gv('v3',14.0,'shelter_frac'))}** | "
          f"{_f(gv('v2',14.0,'Lw_mean'),0)} → {_f(gv('v2',2.0,'Lw_mean'),0)} | "
          f"**{_f(gv('v3',14.0,'Lw_mean'),0)}** | "
          f"{_f(gv('v2',14.0,'dead_wake_frac'))} → {_f(gv('v2',2.0,'dead_wake_frac'))} | "
          f"**{_f(gv('v3',14.0,'dead_wake_frac'))}** |")
    A("\n· **차폐셀비율** = 개방셀 중 후류감속이 실제로 걸린 비율. "
      "· **후류사멸률** = 차폐를 만났는데도 `L_w ≤ d` 라 감속이 0 이 된 셀의 비율. "
      "이 값이 v2 에서 스텝 정밀화와 함께 치솟는 것이 결함의 직접 증상이다.\n")
    A("\n> exact 의 후류사멸률이 v2·v3n 보다 **낮은** 이유: exact 의 `d` 는 벽면까지의 "
      "실제 거리라 스텝 배수보다 작다. 즉 건물 바로 뒤 셀에서 후류가 온전히 살아난다. "
      "이것이 exact 가 감속을 더 많이 예측하는 물리적 기전이고, §7.5 에서 보듯 "
      "wake_recall 을 올리는 대신 decel_precision 을 내리는 원인이기도 하다.\n")

    # ---------------- 6. 스텝 ----------------
    A("\n---\n\n## 6. 스텝값 — v3 에서는 **선택할 것이 없다**\n")
    A("채택본 v3(exact)에는 `d_step`·`lat_step` 이 존재하지 않는다. 아래 권장값은 "
      "**중간 단계 v3n(최근접)을 쓸 경우**에만 의미가 있다(예: exact 를 이식할 수 없는 "
      "환경). 기준: v3n 에서 최정밀(1.5/2)과 모든 창에서 동시에 "
      f"|Δr| ≤ {meta['tol']:g} 이면서 `march_cost` 최소.\n")
    A("\n| lat_step | d_step | 최대편차 | 평균편차 | march_cost | 통과 |")
    A("|---:|---:|---:|---:|---:|:--:|")
    for o in sorted(cand, key=lambda o: (o["cost"], o["max_dev"]))[:10]:
        mark = (" ← **권장**" if (o["lat_step"], o["d_step"])
                == (best["lat_step"], best["d_step"]) else "")
        A(f"| {o['lat_step']:g} | {o['d_step']:g} | {_f(o['max_dev'],4)} | "
          f"{_f(o['mean_dev'],4)} | {o['cost']} | {'✔' if o['pass_tol'] else '✘'}{mark} |")
    A(f"\n→ v3n 권장: `lat_step = {best['lat_step']:g} m`, `d_step = {best['d_step']:g} m` "
      f"(최대편차 {best['max_dev']:.4f}).")
    A(f"\nexact 의 비용은 스텝이 아니라 **격자 셀 수**가 정한다: 개방셀당 최악 "
      f"{march_cost(0, 0, mode='v3', dx=6.0)} 셀 순회(dx=6 m 기준), "
      f"{march_cost(0, 0, mode='v3', dx=20.0)} 셀(dx=20 m, 웹앱 격자). "
      f"현행 게재 스텝 9/14 의 비용은 {march_cost(*BASE_STEPS)} 표본이므로, "
      "**웹앱 해상도에서 exact 는 현행보다 오히려 싸다**(조기종료까지 감안하면 더 싸다).\n")

    # ---------------- 7. 정식 지표표 ----------------
    A("\n---\n\n## 7. 정식 지표표 — 논문 표 1 대체안\n")
    A("같은 창·같은 CFD 기준장에 네 설정을 나란히 계산했다.\n")
    A("\n| 열 | 뜻 |")
    A("|---|---|")
    A("| 게재 r | `results.json` 에 실린 값 |")
    A(f"| 현행 v2 | bilinear + 게재 스텝({BASE_STEPS[0]:g}/{BASE_STEPS[1]:g}) — 게재값 재현 |")
    A(f"| v2 동일스텝 | bilinear + 권장 스텝({best['lat_step']:g}/{best['d_step']:g}) |")
    A(f"| v3n | nearest + 권장 스텝({best['lat_step']:g}/{best['d_step']:g}) |")
    A("| **v3** | **exact 광선추적 — 스텝 없음. 채택본** |")
    A("\n**유효등급**은 기준장(2D CFD) 자체의 물리적 유효성이다 — "
      "`무효` 행의 숫자로 모델의 성패를 결론내면 안 된다.\n")
    A("\n### 7.1 slice 2 m (게재 조건)\n")
    A("| 형상 | raster | 유효등급 | λ | n | 게재 r | 현행 v2 r | v2 동일스텝 | v3n r | "
      "**v3 r** | Δ(vs 게재) | 악화지표수/11 |")
    A("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in [r for r in table if r["slice_h"] == 2.0]:
        A(f"| {CASE_KO.get(r['case'], r['case'])} | {r['raster']} | {r['grade']} | "
          f"{_f(r['lam_p'])} | {r['n']} | "
          f"{_f(r.get('paper_pearson'),4)} | {_sf(r['v2base_pearson'],4)} | "
          f"{_sf(r['v2_pearson'],4)} | {_sf(r['v3n_pearson'],4)} | "
          f"**{_sf(r['v3_pearson'],4)}** | {_sf(r['dbase_pearson'],4)} | "
          f"{r['n_metrics_worse']} |")
    A("\n(‘게재 r’ 열과 ‘현행 v2 r’ 열이 일치하는 것이 §2 재현검증의 표 안 확인이다.)\n")
    for n_sec, sh in enumerate([s for s in SLICES_TABLE if s != 2.0], start=2):
        sub = [r for r in table if r["slice_h"] == sh]
        if not sub:
            continue
        A(f"\n### 7.{n_sec} slice {sh:g} m\n")
        A("| 형상 | raster | 유효등급 | λ | n | 현행 v2 r | v3n r | **v3 r** | "
          "Δ(vs 현행) | 악화지표수/11 |")
        A("|---|---|---|---:|---:|---:|---:|---:|---:|---:|")
        for r in sub:
            A(f"| {CASE_KO.get(r['case'], r['case'])} | {r['raster']} | {r['grade']} | "
              f"{_f(r['lam_p'])} | {r['n']} | {_sf(r['v2base_pearson'],4)} | "
              f"{_sf(r['v3n_pearson'],4)} | **{_sf(r['v3_pearson'],4)}** | "
              f"{_sf(r['dbase_pearson'],4)} | {r['n_metrics_worse']} |")

    # ---- 7.5 전지표 (체리피킹 방지) ----
    A("\n### 7.5 전지표 대조 — **pearson 만 보면 틀린다**\n")
    A("적대검증이 지적한 대로, v3 의 개선 주장은 지표 선택에 의존한다. "
      "11개 지표 전부에 대해 `게재값(v2 9/14) → v3(exact)` 의 변화를 방향 보정해 "
      "집계했다(양수 = 개선). 유효등급별로 나눠 본다.\n")
    grade_sets = [("유효", lambda g: g.startswith("완전") or g == "유효"),
                  ("부분유효", lambda g: g.startswith("부분")),
                  ("무효", lambda g: g == "무효")]
    A("\n| 지표 | " + " | ".join(f"{lab} 평균Δ (개선창/전체)" for lab, _ in grade_sets) +
      " | 전체 악화창 |")
    A("|---|" + "---|" * (len(grade_sets) + 1))
    for met in FULL_MET:
        cells = []
        n_worse_all = 0
        for lab, sel in grade_sets:
            sub = [r for r in table if sel(r["grade"]) and not r["degenerate"]]
            gains = [r[f"gain_{met}"] for r in sub if np.isfinite(r[f"gain_{met}"])]
            nb = sum(1 for g in gains if g > 1e-9)
            cells.append(f"{np.mean(gains):+.4f} ({nb}/{len(gains)})" if gains else "—")
        allsub = [r for r in table if not r["degenerate"]]
        n_worse_all = sum(1 for r in allsub
                          if np.isfinite(r[f"gain_{met}"]) and r[f"gain_{met}"] < -1e-9)
        A(f"| `{met}` | " + " | ".join(cells) + f" | **{n_worse_all}/{len(allsub)}** |")
    A("\n**읽는 법**: 값은 '방향 보정 개선량'이다 — `rmse`·`mae` 는 감소가 개선이므로 "
      "부호를 뒤집었고, `bias` 는 |값| 감소가 개선이다. 따라서 표의 양수는 언제나 개선이다.\n")
    A("\n관찰:\n")
    A("· **기준장이 유효한 창에서는 광범위하게 개선**된다 — 이 등급이 모델 성능을 "
      "판정할 수 있는 유일한 등급이다.\n")
    A("· **`wake_recall` 은 크게 오르지만 `decel_precision`·`fac2` 는 내려간다.** "
      "이것은 상충이지 우연이 아니다: v3 는 램프 때문에 죽어 있던 후류를 되살리므로 "
      "감속 셀을 **더 많이** 예측한다. 놓치던 감속은 잡지만(recall↑), "
      "과잉예측도 함께 늘어난다(precision↓). **wake_recall 개선은 공짜가 아니다.**\n")
    A("· 기준장 `무효`·`부분유효` 창에서는 여러 오차지표가 악화한다. "
      "그러나 그 창들은 기준장 자체가 질량보존을 못 하므로 **모델 판정에 쓸 수 없다**. "
      "악화를 근거로 v3 를 기각할 수도, 개선을 근거로 v3 를 정당화할 수도 없다.\n")
    A("\n### 7.6 보조지표 (조건부 지표의 착시 방지, slice 2 m)\n")
    A("`dir_agree` 는 양쪽 모두 자유류를 벗어난 셀에서만 재는 **조건부** 점수라 "
      "기저율을 반영한다. 무조건부 일치율과 감속 정밀도를 병기한다.\n")
    A("\n| 형상 | raster | v2 dir_agree_uncond | v3 | v2 decel_precision | v3 | "
      "v2 bias | v3 bias |")
    A("|---|---|---:|---:|---:|---:|---:|---:|")
    for r in [r for r in table if r["slice_h"] == 2.0]:
        A(f"| {CASE_KO.get(r['case'], r['case'])} | {r['raster']} | "
          f"{_f(r['v2base_dir_agree_uncond'])} | {_f(r['v3_dir_agree_uncond'])} | "
          f"{_f(r['v2base_decel_precision'])} | {_f(r['v3_decel_precision'])} | "
          f"{_sf(r['v2base_bias'])} | {_sf(r['v3_bias'])} |")

    # ---------------- 8. 논문 영향 ----------------
    A("\n---\n\n## 8. 이 변경이 논문 서술에 미치는 영향\n")
    for i, t in enumerate(meta["impacts"], 1):
        A(f"{i}. {t}\n")

    A("\n---\n\n## 9. 범위와 한계\n")
    A("· **파라미터는 하나도 바꾸지 않았다.** h₀·C·a_* · Conf 정식화는 게재값 그대로다. "
      "이전 라운드의 h₀/C/Conf 재보정은 전부 결함 있는 bilinear 위에서 판정된 것이므로 "
      "v3 기반 재판정이 끝나기 전에는 적용하지 않는다. 이 문서는 **재측정 보고**다.\n")
    A("· **수렴은 스텝 축에 한정된다.** dx 축은 수렴하지 않으며(§4), v3 에서는 dx 가 "
      "지배적 이산화 오차원이다. '모델이 수렴했다'고 쓰면 과장이다.\n")
    A("· **개선은 지표 선택에 의존한다**(§7.5). pearson 단독 인용은 체리피킹이다.\n")
    A("· CFD 기준장은 2D 층류다. `무효` 등급 창(λ ≥ 0.321)에서는 기준장 자체가 "
      "질량보존을 못 하므로 그 행의 r 값은 모델 성능이 아니다.\n")
    A("· dx 축 실험은 CFD 를 재계산하지 않으므로 '모델 쪽 이산화 감도'만 분리한다. "
      "기준장까지 함께 dx 를 바꾸는 완전 수렴성은 CFD 재계산이 필요해 범위 밖이다.\n")
    A("· 풍향은 270° 고정 경로만 검증했다(게재 조건과 동일). "
      "exact 코어 자체는 임의 풍향을 지원하며 웹앱·형태지표 파이프라인에서 8방위로 쓰인다.\n")

    A("\n---\n\n## 10. 산출물 · 무결성\n")
    A(f"· `dataset/out/v3_convergence.csv` — 스윕 전 행 ({meta['n_rows']}행)\n")
    A("· `dataset/out/v3_metrics.json` — 검증·수렴요약·정식표·전지표\n")
    A("· `dataset/out/summary_v3.md` — 이 문서\n")
    A("· `dataset/model_v3.py` — v2/v3n/v3 스위치 코어 + 재산출 드라이버\n")
    A(f"\n`research/validation/results.json` md5 = `{meta['results_md5']}` "
      f"(요구값 `{RESULTS_MD5}`) → "
      f"**{'불변' if meta['results_md5'] == RESULTS_MD5 else '변경됨 — 즉시 확인 필요'}**. "
      "`research/validation/` 내 어떤 파일도 수정하지 않았다.\n")
    open(path, "w", encoding="utf-8").write("\n".join(L))
    return path


IMPACTS = [
    "**표 1(검증 지표표)을 통째로 교체해야 한다.** 게재값은 bilinear 샘플러 + d_step=14 m "
    "에서 나온 값이고, 그 조합은 수렴한 값이 아니라 '램프를 우연히 건너뛰는' 특정 설정의 "
    "값이었다. §7 의 v3 표가 대체안이다.",
    "**'스텝을 줄이면 지표가 나빠진다'는 관측을 모델의 한계로 서술하면 안 된다.** "
    "그것은 물리가 아니라 샘플러 버그의 증상이었다. v3 에서는 스텝을 줄여도 값이 변하지 않는다.",
    "**이산화 수렴성 문단을 새로 넣을 수 있다 — 단, 축을 명시해서.** v2 는 pearson 변동폭이 "
    "형상에 따라 0.2~0.3 에 달해 게재값이 수렴값이라는 근거가 없었다. v3(exact)에서는 "
    "**스텝 축 변동폭이 구조적으로 정확히 0** 이다(파라미터가 존재하지 않으므로). "
    "그러나 **라스터 해상도 dx 축은 여전히 수렴하지 않는다**(§4). "
    "'모델이 수렴했다'가 아니라 '스텝 축을 제거하고 지배 오차원을 dx 로 옮겼다'가 정확한 서술이다.",
    "**모델식 서술에 샘플링 규약을 명시해야 한다.** S = clip(1 + a_ch·Conf − a_wk·Wake − "
    "a_st·Stag + a_rf·Roof) 만으로는 부족하다. '옥상고 격자는 셀 내부 상수(계단형)이며 "
    "차폐질의는 격자순회(DDA)로 해석적으로 푼다'가 모델 정의의 일부다. "
    "이것이 빠지면 재현 불가능하다. 동시에 **d_step·lat_step 은 모델 파라미터 목록에서 "
    "삭제해야 한다** — v3 에는 존재하지 않는 값이다(자유파라미터 2개 감소).",
    "**개선 주장에 지표를 붙여야 한다.** pearson 만 인용하면 체리피킹이다(§7.5). "
    "v3 는 감속을 더 많이 예측하므로 wake_recall 은 오르고 decel_precision·fac2 는 "
    "창에 따라 내려간다. '어떤 지표가 얼마나 좋아졌고 어떤 지표가 나빠졌는지'를 함께 써야 한다.",
    "**후류길이 L_w = k_w·Δh 의 해석이 달라진다.** v2 에서는 Δh 가 램프 중간값이라 "
    "L_w 가 체계적으로 짧았고, 그 결과 wake_recall 이 낮게 나왔다. v3 의 wake_recall 로 "
    "'후류 재현 성능' 문장을 다시 써야 한다.",
    "**d_step=14 m 를 '계산비용 절충'으로 정당화한 문장은 삭제 대상이다.** "
    "v2 에서 14 m 는 비용 절충이 아니라 결과를 좌우하는 자유파라미터였고, "
    "v3 에서는 그 파라미터 자체가 없다. 비용은 스텝이 아니라 격자 셀 수가 정한다(§6).",
    "**이전 라운드의 보정 결론(h₀ = 1.80·Δh̄ 조건부 채택, C 재보정 공집합, Conf 재정식화 기각)은 "
    "모두 bilinear 위에서 판정된 것이라 재판정 대상이다.** 이번 라운드는 파라미터를 바꾸지 "
    "않았으므로 그 결론들을 논문에 싣지 말고, v3 기반 재판정 결과를 기다려야 한다.",
    "**웹앱(web/airOverlay.js)의 speedupAt 도 동일 결함을 갖는다.** 이전 대조에서 JS 와 Py 가 "
    "최대절대오차 0.00e+00 로 동치임이 확인됐으므로, 앱 구현 서술도 함께 정정해야 한다"
    "(별도 담당).",
    "**기준장 유효등급을 표에 병기해야 한다.** gangnam/bronx 의 bbox 창은 λ ≈ 0.62 로 "
    "기준장 무효 구간이다. v3 표는 이 등급을 각 행에 달았으므로, 논문도 "
    "'무효 창의 r 로 모델을 평가하지 않는다'를 명시해야 한다.",
]


# ============================================================================
# 11. main
# ============================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="스텝격자 축소(디버그)")
    ap.add_argument("--verify-only", action="store_true")
    ap.add_argument("--skip-dx", action="store_true")
    ap.add_argument("--no-poly", action="store_true")
    ap.add_argument("--tol", type=float, default=0.01)
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    t0 = time.time()
    print("=" * 72)
    print("진단모델 v3 — 샘플러 정정(해석적 광선추적) + 전면 재산출")
    print("=" * 72)

    print("\n## 1. v2 재현 검증")
    ver = verify_v2()
    if not ver["ok"]:
        print("  [FATAL] v2 재현 실패 — 이식이 틀렸다. 중단.")
        for r in ver["vs_results"]:
            if not r["match_4dp"]:
                print("   ", r)
        return 1
    if args.verify_only:
        return 0

    lat_steps = LAT_STEPS if not args.quick else [9.0, 4.0, 1.5]
    d_steps = D_STEPS if not args.quick else [14.0, 5.0, 2.0]

    print("\n## 2. 창 로드 (CFD 재계산 0회)")
    W_sweep = load_windows(SLICES_SWEEP, use_poly=not args.no_poly)
    W_table = load_windows(SLICES_TABLE, use_poly=not args.no_poly)

    print("\n## 3. 수렴 스윕 (v2 × v3)")
    rows = sweep(W_sweep, lat_steps, d_steps)

    dxrows = []
    if not args.skip_dx:
        print("\n## 4. 라스터 해상도(dx) 축")
        dxrows = dx_sweep(W_sweep, steps=((BASE_STEPS[0], BASE_STEPS[1]),
                                          (FINE_STEPS[0], FINE_STEPS[1])))

    all_rows = rows + dxrows
    write_csv(all_rows, CSV_PATH)
    print(f"\n  → {CSV_PATH} ({len(all_rows)}행)")

    print("\n## 5. 권장 스텝")
    best, cand = recommend_steps(rows, tol=args.tol)
    print(f"  권장 lat_step={best['lat_step']:g} d_step={best['d_step']:g} "
          f"(max_dev={best['max_dev']:.4f}, cost={best['cost']})")

    print("\n## 6. 정식 지표표")
    table = headline_table(W_table, best["lat_step"], best["d_step"])

    # ---- 요약 집계 ----
    conv = []
    for w in sorted({(r["case"], r["slice_h"], r["raster"]) for r in rows},
                    key=lambda w: (CASES.index(w[0]), w[1], w[2])):
        e = dict(case=w[0], slice_h=w[1], raster=w[2])
        for mode in MODES:
            s = spread_of(rows, "pearson", mode=mode, section="cfd",
                          case=w[0], slice_h=w[1], raster=w[2])
            a = axis_spread(rows, "pearson", mode=mode, section="cfd",
                            case=w[0], slice_h=w[1], raster=w[2])
            e[mode] = dict(**s, **a) if s else None
        g = [r for r in rows if (r["case"], r["slice_h"], r["raster"]) == w][0]
        e["grade"] = g["grade"]; e["lam_p"] = g["lam_p"]
        conv.append(e)

    md5_now = _md5(RESULTS_JSON)
    meta = dict(ts=time.strftime("%Y-%m-%d %H:%M:%S"), results_md5=md5_now,
                n_rows=len(all_rows), tol=args.tol, impacts=IMPACTS,
                elapsed_s=round(time.time() - t0, 1))

    out = dict(
        meta=dict(**meta,
                  params=P, wind_dir=WIND, lat_steps=lat_steps, d_steps=d_steps,
                  dx_list=DX_LIST, slices_sweep=SLICES_SWEEP,
                  slices_table=SLICES_TABLE,
                  cfd_recomputed=0,
                  modes=list(MODES), mode_labels=MODE_LABEL,
                  adopted="v3",
                  note="파라미터 미변경 · 샘플러만 v2(bilinear+스텝마칭) → "
                       "v3(exact 해석적 광선추적, 스텝 파라미터 없음). "
                       "v3n(nearest+스텝마칭)은 중간단계 대조로만 산출."),
        verification_v2=ver,
        convergence=conv,
        recommended_steps=dict(best=best, candidates=cand, tol=args.tol),
        headline=table,
        dx_axis=dxrows,
        impacts=IMPACTS,
    )
    json.dump(out, open(JSON_PATH, "w", encoding="utf-8"),
              ensure_ascii=False, indent=2, default=float)
    print(f"  → {JSON_PATH}")

    write_summary(MD_PATH, ver, rows, dxrows, table, best, cand, meta)
    print(f"  → {MD_PATH}")

    print("\n## 7. 무결성")
    print(f"  results.json md5 = {md5_now} "
          f"({'불변 OK' if md5_now == RESULTS_MD5 else '**변경됨 — 경고**'})")
    print(f"\n총 {time.time()-t0:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
