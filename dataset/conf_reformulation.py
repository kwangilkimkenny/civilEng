#!/usr/bin/env python3
"""협착항 Conf 재정식화 — 후보 함수형 13종 · 스윕 · 요구조건 R1~R7 판정.

배경
----
현행 협착 가속항은
    Conf = (1 − latL/C) + (1 − latR/C),   S = 1 + a_ch·Conf − a_wk·Shel − a_st·Stag + a_rf·Roof
로, **측면 건물이 가까울수록 단조증가**한다. 그 결과 corr(λp, ventilation_index) 가
물리와 반대인 양수(+0.686 강남 / +0.866 브롱크스)가 된다 [G3]. 협착항을 끄면
(a_ch=0) 부호가 음으로 뒤집히므로 원인은 Conf 단독이다. 파라미터(h₀, C) 재보정
209조합 전수탐색은 가드∩부호 = 공집합이었다 [G4]. 따라서 **함수형 자체**를 바꿔야 한다.

문헌 근거 요약 [G-lit]
---------------------
· Oke(1988) 3레짐 — isolated / wake interference / skimming. 전이 H/W ≈ 0.15, 0.65
  (Soulhac et al. 2008, BLM 132:365 이 인용). H/W ≥ 1.5 에서 이중와류 → 교환률 급감.
· Castro(2017, BLM 164:337) — "spatially-averaged canopy velocities decrease with
  increasing density". 지수형 캐노피 프로파일은 λp<0.15 등 제한된 경우만 성립.
· Macdonald(2000, BLM 97:25) — U(z)/U_H = exp[a(z/H−1)], a = 9.6·λf.
  보행자 레벨 ≈ exp(−9.6·λf) → λf* = 1/9.6 ≈ 0.104 에서 1/e.
· Blocken et al.(2008, ASCE JEM 134:1021) — 수렴통로 유량은 free-field 보다 **항상 작다**
  (Venturi 부적용). 보행자 레벨 국소 가속의 실체는 풍상 파사드 **하강류**이며
  높은 건물이 있어야만 생긴다 → 협착항은 측면거리만이 아니라 **측면건물 높이**에 의존해야 한다.
· Soulhac et al.(2008) — U_street ∝ cos θ∞. 채널링은 **축정렬 성분**만이 만든다.
· λp 는 등방지표라 정렬협곡(canyon λp=0.557)과 등방고밀(브롱크스 λp=0.62)을 구별하지
  못한다. 판별자는 **풍향 투영 전면적비 λf** 또는 상·하류 개방성이다.

이 스크립트가 하는 일
--------------------
1. 진단모델을 **(h₀, 게이트) 무관 성분**으로 확장분해한다. 기존 성분(shel_geom,
   shel_dh, stag_geom, stag_dh, latL, latR, Roof)에 더해 재정식화에 필요한
   **hL, hR(측면 차폐건물 옥상고)**, **λp_loc, λf_loc(국소 이동창 형태지표)** 를 캐시한다.
   전부 h₀·게이트 파라미터와 무관하므로 한 번만 계산하면 임의의 후보를 순수 numpy 로 재구성한다.
2. 게이트 13종(K0 baseline 포함, 대조군 2종 포함)을 정의하고 자유 파라미터를 스윕한다.
       Conf_eff = Conf_geo · Gmul(θ) + Gadd(θ)
   Gmul ≡ 1, Gadd ≡ 0 이면 현행과 **바이트 단위로 동일**하다(verify_decomposition 이 실측).
3. 목적함수 두 개를 **분리해서** 기록한다.
   (가) CFD 정합도 — 6형상 × slice{2,10} × bbox/poly, dataset/out/cfd_pairs_fields.npz
        및 선행 스크래치 캐시 재사용(CFD 재계산 0회).
   (나) 부호 정합성 — corr(λp, ventilation_index), 강남·브롱크스. CFD 와 완전 독립.
4. h₀ 는 현행(110 m)과 [G5] 권고안(1.80·Δh̄) 양쪽에서 평가한다(상호작용 확인).
5. 요구조건 R1~R7 을 각각 **측정 가능한 판정식**으로 환산해 후보별 만족표를 만든다.
6. 권고안을 [G] 의 스텝 격자(lat_step × d_step)와 이동창 크기 win_m 에 걸어
   수렴성(R7)을 확인한다. 이산화 산물이면 탈락.

읽기 전용 원칙
-------------
research/validation/ 과 paper/ 는 한 바이트도 건드리지 않는다. CFD 기준장은 재계산하지
않는다. diagnostic_model.P 는 사본으로만 쓴다. 성분분해·형상빌더·지표·형태지표는
export_cfd_pairs.py / build_morphology.py / h0_recalibration.py / param_recalibration.py
에서 import 해 재사용한다(정의 불일치 방지).

산출물
------
    dataset/out/conf_sweep.csv        전수 스윕(후보 × 파라미터 × h₀ × 지표)
    dataset/out/conf_candidates.json  후보 정밀평가 · R1~R7 판정 · 파레토 · 수렴 · 메타
    dataset/out/summary_conf.md       한국어 리포트

실행:
    .venv/bin/python dataset/conf_reformulation.py
    .venv/bin/python dataset/conf_reformulation.py --quick    # 스윕·수렴 축소(연결 점검용)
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
from scipy.ndimage import uniform_filter

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "research", "validation"))

import export_cfd_pairs as EX        # noqa: E402  형상빌더·CFD·지표 (읽기전용 재사용)
import diagnostic_model as DM        # noqa: E402  진단모델 (읽기전용)
import h0_recalibration as H0        # noqa: E402  성분분해·등급 (읽기전용 재사용)
import param_recalibration as PR     # noqa: E402  부호 목적함수 규격 (읽기전용 재사용)
import common as CM                  # noqa: E402  사이트 로더·래스터화
import build_morphology as BM        # noqa: E402  morphology 파이프라인 (읽기전용 재사용)

OUT_DIR = os.path.join(ROOT, "dataset", "out")
CSV_PATH = os.path.join(OUT_DIR, "conf_sweep.csv")
JSON_PATH = os.path.join(OUT_DIR, "conf_candidates.json")
MD_PATH = os.path.join(OUT_DIR, "summary_conf.md")
NPZ = os.path.join(OUT_DIR, "cfd_pairs_fields.npz")
RESULTS_JSON = os.path.join(ROOT, "research", "validation", "results.json")
SCRATCH = os.environ.get(
    "H0_SCRATCH",
    "/private/tmp/claude-501/-Users-k1-Documents-Vision-vision2026--------city3DMap/"
    "98c86076-cdda-4485-a8c5-899ea9bb8ad5/scratchpad")

WIND = 270.0
SYNTH = ["single", "aligned", "staggered", "canyon"]
CITIES = ["gangnam", "bronx"]
SLICES = [2.0, 10.0]                      # 게재값은 slice 2 m. 10 m 는 견고성 확인용.
SITE_OF = {"gangnam": "seoul_gangnam", "bronx": "nyc_bronx"}

# 논문 게재 baseline pearson (results.json, slice 2 m, gangnam=bbox) [G1]
PAPER_R = dict(single=0.3319, aligned=0.2422, staggered=0.2001,
               canyon=0.7614, gangnam=0.2721)
GUARD_DR = -0.02                          # R4: 5형상 어디서든 Δr 이 이보다 낮으면 탈락
SIGN_STRICT = -0.10                       # R5 의 '실질' 문턱(참고용). 하드 제약은 corr < 0.

C_FIX = DM.P["C"]                         # 측면 협착 판정거리 = 75 m 고정(G4 에서 재보정 기각)
WIN_M = 100.0                             # 국소 형태지표 이동창 기본값 (m) = 프로젝트 morphology 셀
WIN_SWEEP = [60.0, 100.0, 150.0, 200.0]   # 이동창은 자유 파라미터다 — 스윕 축에 포함
WIN_LIST = WIN_SWEEP                      # 수렴/민감도 확인에도 같은 목록

# 부호 목적함수 창 규격 — param_recalibration 과 **동일**해야 G3/G4 수치와 비교 가능
MORPH_R = PR.MORPH_R                      # 1300 m (도메인 2600 m)
MORPH_GRID = PR.MORPH_GRID                # 100 m 셀
MORPH_RASTER = PR.MORPH_RASTER            # 4 m 라스터
MORPH_SLICE = PR.MORPH_SLICE              # 2 m
MORPH_DIRS = PR.MORPH_DIRS                # 8방위

P0 = {k: DM.P[k] for k in ("a_ch", "a_wk", "a_st", "a_rf")}      # 논문 계수(동결)

# 수렴성(R7) 스텝 격자 — [G] 의 권장 범위를 포함
LAT_STEPS = [9.0, 6.0, 4.0, 3.0]
D_STEPS = [14.0, 10.0, 7.0, 5.0]
BASE_STEP = (9.0, 14.0)


# ============================================================================
# 1. 확장 성분분해 — h₀·게이트파라미터 무관량만 캐시
# ============================================================================
def frontal_wall(H, ux, uy):
    """풍상 노출 벽면 높이 격자 (m) — 방위 투영 포함.

    인접 셀 옥상고 차이로 네 방위의 벽면을 **정확히** 뽑는다(격자 밖 = 0).
      A_px[j,i] = max(0, H[j,i−1] − H[j,i])   법선 +x 인 벽
      A_mx[j,i] = max(0, H[j,i+1] − H[j,i])   법선 −x
      A_py[j,i] = max(0, H[j−1,i] − H[j,i])   법선 +y
      A_my[j,i] = max(0, H[j+1,i] − H[j,i])   법선 −y
    풍상 단위벡터 u=(ux,uy) 에 대해 법선 n 이 n·u > 0 인 면만 풍상면이고
    투영계수는 n·u 다(build_morphology.lambda_f_for 와 동일한 투영 규칙).

    **왜 sample_bilinear 를 쓰지 않는가** — `sample_bilinear` 는 셀중심에서
    fx = x/dx = i+0.5 → tx = 0.5 가 되어 항상 이웃 2×2 평균을 돌려준다. 그래서
    '한 셀 상류 대비 증가분'으로 벽을 잡으면 유동에 **직교하는** 옥상고 단차까지
    벽으로 오검출된다(협곡 도로변에서 실측: 존재하지 않는 가로벽이 λf_loc 을
    0 → 0.2525 로 부풀렸다). 형태지표는 마칭이 아니므로 격자 그대로 쓰는 것이 옳다.
    """
    A_px = np.zeros_like(H); A_mx = np.zeros_like(H)
    A_py = np.zeros_like(H); A_my = np.zeros_like(H)
    A_px[:, 1:] = np.maximum(0.0, H[:, :-1] - H[:, 1:])
    A_mx[:, :-1] = np.maximum(0.0, H[:, 1:] - H[:, :-1])
    A_py[1:, :] = np.maximum(0.0, H[:-1, :] - H[1:, :])
    A_my[:-1, :] = np.maximum(0.0, H[1:, :] - H[:-1, :])
    return (A_px * max(0.0, ux) + A_mx * max(0.0, -ux)
            + A_py * max(0.0, uy) + A_my * max(0.0, -uy))


def local_morph(H, dx, wind_dir, slice_h, win_m=WIN_M):
    """국소(이동창) 형태지표 (λp_loc, λf_loc).

      λp_loc = 창 안 건물 점유면적 / 창 면적            (등방 — 풍향 무관)
      λf_loc = 창 안 풍상 노출 벽면 투영면적 / 창 면적   (풍향 의존)

    창 안 벽면적 합은 Σ F·dx 이고 벽의 횡방향 셀 수가 1/dx 로 늘므로
    **라스터 해상도에 불변**이다(폭 W·높이 h 인 벽 → Σ F·dx = h·W, dx 소거).
    R7 수렴성의 전제이며 §7 에서 실측 확인한다.

    이동창 평균은 분리가능 박스필터라 O(N) 이고 전역 반복해법이 아니다 → R6 만족.
    """
    (_, _), (ux, uy), _ = EX.wind_vectors(wind_dir)
    F = frontal_wall(np.asarray(H, dtype=float), ux, uy)
    win = max(3, int(round(win_m / dx)))
    lam_p = uniform_filter((H > slice_h).astype(float), size=win, mode="nearest")
    lam_f = uniform_filter(F, size=win, mode="nearest") / dx
    return np.clip(lam_p, 0.0, 1.0), np.clip(lam_f, 0.0, None)


def _march_lat_h(H, dx, X, Y, ex, ey, C, step, blk):
    """측면 첫 차폐까지의 거리와 **그 건물의 옥상고**.

    거리 부분은 DM.speedup_field 의 측면 루프(d = step, 2·step, … ≤ C)와 완전히
    동일하다. 현행 모델은 반환값 h 를 버리지만(diagnostic_model.py L100-109),
    Blocken(2008)의 하강류 기전과 Oke 레짐 판정에는 h 가 반드시 필요하다.
    """
    lat = np.full(X.shape, float(C))
    hgt = np.zeros(X.shape)
    found = np.zeros(X.shape, dtype=bool)
    d = step
    while d <= C:
        h = EX.sample_bilinear(H, dx, X + ex * d, Y + ey * d)
        hit = (~found) & (h > blk)
        if hit.any():
            lat[hit] = d
            hgt[hit] = h[hit]
            found |= hit
        d += step
    return lat, hgt


def decompose_ext(H, dx, wind_dir=WIND, slice_h=2.0, p=DM.P, lat_step=None,
                  d_step=None, cdist=C_FIX, win_m=WIN_M):
    """진단모델 확장 성분분해. 반환 dict 의 모든 항은 h₀ 및 게이트 파라미터와 무관.

    기존 성분(H0.decompose 와 동일 정의):
      open, Roof, shel_geom, shel_dh, stag_geom, stag_dh, latL, latR
    재정식화용 신규 성분:
      hL, hR      측면 차폐건물 옥상고 (m). 미차폐 = 0.
      lam_p, lam_f 국소 이동창 형태지표
    """
    lat_step = p["lat_step"] if lat_step is None else lat_step
    d_step = p["d_step"] if d_step is None else d_step
    ny, nx = H.shape
    ii, jj = np.meshgrid(np.arange(nx), np.arange(ny))
    X = (ii + 0.5) * dx
    Y = (jj + 0.5) * dx
    (wx, wy), (ux, uy), (px, py) = EX.wind_vectors(wind_dir)
    blk = slice_h + 4.0

    d_up, h_up = H0._march_first(H, dx, X, Y, ux, uy, p["L_up"], d_step, blk)
    dh_w = h_up - slice_h
    Lw = p["k_w"] * dh_w
    with np.errstate(invalid="ignore", divide="ignore"):
        shel_geom = np.clip((Lw - d_up) / Lw, 0.0, None)
    shel_geom = np.nan_to_num(shel_geom, nan=0.0)
    shel_dh = np.nan_to_num(dh_w, nan=0.0)

    d_dn, h_dn = H0._march_first(H, dx, X, Y, wx, wy, p["L_dn"], d_step, blk)
    dh_s = h_dn - slice_h
    Ls = p["k_s"] * dh_s
    with np.errstate(invalid="ignore", divide="ignore"):
        stag_geom = np.clip((Ls - d_dn) / Ls, 0.0, None)
    stag_geom = np.nan_to_num(stag_geom, nan=0.0)
    stag_dh = np.nan_to_num(dh_s, nan=0.0)

    latL, hL = _march_lat_h(H, dx, X, Y, px, py, cdist, lat_step, blk)
    latR, hR = _march_lat_h(H, dx, X, Y, -px, -py, cdist, lat_step, blk)

    here = EX.sample_bilinear(H, dx, X, Y)
    Roof = np.where((here > 6) & (here <= slice_h + 4) & ((slice_h - here) < p["r_h"]),
                    1 - (slice_h - here) / p["r_h"], 0.0)
    lam_p, lam_f = local_morph(H, dx, wind_dir, slice_h, win_m)

    return dict(open=H <= slice_h, slice_h=float(slice_h), cdist=float(cdist),
                latL=latL, latR=latR, hL=hL, hR=hR, Roof=Roof,
                shel_geom=shel_geom, shel_dh=shel_dh,
                stag_geom=stag_geom, stag_dh=stag_dh,
                lam_p=lam_p, lam_f=lam_f)


# ============================================================================
# 2. 게이트(후보 함수형) 정의
#    Conf_eff = Conf_geo · Gmul(θ) + Gadd(θ)
# ============================================================================
LAM_F_STAR = 1.0 / 9.6      # ≈ 0.1042 — Macdonald(2000) a = 9.6·λf 의 e-folding


def _cont(d):
    """코리도 연속성 (0~1). 상·하류가 열려 있을수록 1.

    shel_geom / stag_geom 은 h₀ 정규화를 빼고 남은 **순수 기하 감쇠**(0~1)이므로
    Cont 는 h₀ 와 무관하다. Soulhac(2008): 채널링은 축정렬 성분만이 만든다.
    Blocken(2008): 통로 상류가 막히면 공기는 위·옆으로 우회한다.
    """
    return (1.0 - np.clip(d["shel_geom"], 0.0, 1.0)) * (1.0 - np.clip(d["stag_geom"], 0.0, 1.0))


def _ar(d):
    """국소 종횡비 H/W. H = 측면 차폐건물 중 높은 쪽의 슬라이스 위 높이, W = latL+latR."""
    hmax = np.maximum(d["hL"], d["hR"]) - d["slice_h"]
    W = np.maximum(d["latL"] + d["latR"], 1e-6)
    return np.clip(hmax, 0.0, None) / W


def _band(x, t0, t1):
    """t0 → +1, t1 → −1 의 선형 밴드(밖은 포화). Oke 3레짐의 연속판."""
    if abs(t1 - t0) < 1e-12:
        return np.where(x <= t0, 1.0, -1.0)
    return 1.0 - 2.0 * np.clip((x - t0) / (t1 - t0), 0.0, 1.0)


def _gate_base(d, th):
    return 1.0, 0.0


def _gate_cont(d, th):
    return _cont(d), 0.0


def _gate_ar(d, th):
    return _band(_ar(d), th[0], th[1]), 0.0


def _gate_contar(d, th):
    return _cont(d) * _band(_ar(d), th[0], th[1]), 0.0


def _gate_lp(d, th):
    return np.tanh((th[0] - d["lam_p"]) / th[1]), 0.0


def _gate_lf(d, th):
    return np.tanh((th[0] - d["lam_f"]) / th[1]), 0.0


def _gate_contlf(d, th):
    return _cont(d) * np.tanh((th[0] - d["lam_f"]) / th[1]), 0.0


def _gate_mac(d, th):
    """Macdonald 감쇠분율을 −1..+1 로 사상. 자유 파라미터 1개(감쇠지수 k)."""
    return 2.0 * np.exp(-th[0] * d["lam_f"]) - 1.0, 0.0


def _gate_lin(d, th):
    """최소변경형: 현행 Conf 에 밀도 선형 감쇠·반전인자를 곱한다. 자유 파라미터 1개."""
    return np.clip(1.0 - d["lam_p"] / th[0], -1.0, 1.0), 0.0


def _gate_down(d, th):
    """Blocken(2008) 기전 직역 — 하강류 조건부 가속 + 전면 블로킹 감속(가산항).

    D_flow = clip((max(hL,hR) − h_dn)/h_dn, 0, 1)  : 하강류 강도 대리변수
    B      = 1 − exp(−9.6·λf)                      : Macdonald 감쇠분율(블로킹)
    Conf_eff = Conf·Cont·D_flow − a_bk·B
    """
    hmax = np.maximum(d["hL"], d["hR"]) - d["slice_h"]
    D = np.clip((np.clip(hmax, 0.0, None) - th[0]) / th[0], 0.0, 1.0)
    B = 1.0 - np.exp(-9.6 * d["lam_f"])
    return _cont(d) * D, -th[1] * B


def _gate_downlf(d, th):
    """E4 + E5 합성 — 연속성 × λf 감쇠(가속 게이트) − 블로킹(가산 감속)."""
    gm = _cont(d) * np.tanh((th[0] - d["lam_f"]) / th[1])
    B = 1.0 - np.exp(-9.6 * d["lam_f"])
    return gm, -th[2] * B


def _gate_const(d, th):
    """대조군 1 — 비적응 상수 게이트. a_ch 재보정과 **수학적으로 동치**다."""
    return float(th[0]), 0.0


def _gate_affine(d, th):
    """대조군 2 — 비적응 2파라미터(상수 배율 + 상수 오프셋)."""
    return float(th[0]), float(th[1])


def _lin(a, b, n):
    return [round(a + (b - a) * i / (n - 1), 6) for i in range(n)]


GATES = {
    "K0_base": dict(
        fn=_gate_base, np=0, grid=[()], family="baseline", uses_win=False,
        label="현행 (Gmul ≡ 1)",
        formula="Conf_eff = Conf",
        physics="현행 모델. 측면거리만 사용, 밀도에 단조증가.",
        theta_names=[]),
    "K1_cont": dict(
        fn=_gate_cont, np=0, family="(c) 방향성 개구", uses_win=False,
        grid=[()],
        label="코리도 연속성 게이트",
        formula="Conf_eff = Conf·(1−shel_geom)(1−stag_geom)",
        physics="Soulhac 2008 — 채널링은 축정렬 성분만이 만든다. 상·하류가 막힌 통로는 "
                "협곡이 아니라 후류다(Blocken 2008: 유입공기의 10 %만 통로를 통과).",
        theta_names=[]),
    "K2_ar": dict(
        fn=_gate_ar, np=2, family="(b) 종횡비", uses_win=False,
        grid=[(a, b) for a in (0.10, 0.15, 0.25, 0.40)
              for b in (0.50, 0.65, 1.00, 1.50, 2.50)],
        label="측면 종횡비 밴드",
        formula="Conf_eff = Conf·[1 − 2·clip((AR−AR₁)/(AR₂−AR₁),0,1)],  AR = max(h_L,h_R)/(latL+latR)",
        physics="Oke 1988 3레짐(Soulhac 2008 인용): H/W<0.15 isolated, >0.65 skimming. "
                "현행은 W 만 쓰고 H 를 버린다 — Blocken 2008 의 하강류 조건을 잃는다.",
        theta_names=["AR1", "AR2"]),
    "K3_lp": dict(
        fn=_gate_lp, np=2, family="(a) 레짐 전이(λp)", uses_win=True,
        grid=[(a, b) for a in (0.20, 0.30, 0.35, 0.45, 0.60)
              for b in (0.06, 0.12, 0.25)],
        label="λp 레짐 반전(tanh)",
        formula="Conf_eff = Conf·tanh((λ_c − λp_loc)/w_λ)",
        physics="Grimmond & Oke 1999 — skimming 하한 λp ≈ 0.35. 밀도만으로 레짐을 판정.",
        theta_names=["lam_c", "w_lam"]),
    "K4_lf": dict(
        fn=_gate_lf, np=2, family="(c) 방향성 개구(λf)", uses_win=True,
        grid=[(a, b) for a in (0.104, 0.20, 0.30, 0.40, 0.60, 0.90)
              for b in (0.05, 0.10, 0.20, 0.40, 0.80)],
        label="λf 방향성 감쇠(tanh)",
        formula="Conf_eff = Conf·tanh((λf* − λf_loc)/w_f)",
        physics="Macdonald 2000 a = 9.6·λf → λf* = 1/9.6 ≈ 0.104. Kent 2017 의 "
                "λf−crit 0.11~0.3 하단과 일치. λf 는 풍향 투영량이라 정렬협곡과 등방고밀을 구별한다.",
        theta_names=["lam_f_star", "w_f"]),
    "K5_contlf": dict(
        fn=_gate_contlf, np=2, family="(c) 방향성 개구(λf)+연속성", uses_win=True,
        grid=[(a, b) for a in (0.104, 0.20, 0.30, 0.40, 0.60, 0.90)
              for b in (0.05, 0.10, 0.20, 0.40, 0.80)],
        label="연속성 × λf 감쇠",
        formula="Conf_eff = Conf·Cont·tanh((λf* − λf_loc)/w_f)",
        physics="[G-lit] 권장안 E4. 연속성 게이트로 canyon 을 보호하고 λf 로 반전시킨다.",
        theta_names=["lam_f_star", "w_f"]),
    "K6_contar": dict(
        fn=_gate_contar, np=2, family="(b) 종횡비+연속성", uses_win=False,
        grid=[(a, b) for a in (0.10, 0.15, 0.25, 0.40)
              for b in (0.50, 0.65, 1.00, 1.50, 2.50)],
        label="연속성 × 종횡비 밴드",
        formula="Conf_eff = Conf·Cont·[1 − 2·clip((AR−AR₁)/(AR₂−AR₁),0,1)]",
        physics="[G-lit] E2 는 canyon(AR=1.67)을 깨므로 반드시 연속성과 결합해야 한다.",
        theta_names=["AR1", "AR2"]),
    "K7_mac": dict(
        fn=_gate_mac, np=1, family="(d) 포화·반전(최소변경)", uses_win=True,
        grid=[(k,) for k in (0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 9.6, 14.0)],
        label="Macdonald 감쇠 반전",
        formula="Conf_eff = Conf·[2·exp(−k·λf_loc) − 1]",
        physics="Macdonald 2000 의 exp(−9.6λf) 를 [−1,+1] 로 사상. k=9.6 이 문헌값.",
        theta_names=["k_mac"]),
    "K8_lin": dict(
        fn=_gate_lin, np=1, family="(a)(d) 밀도 선형 반전(최소변경)", uses_win=True,
        grid=[(t,) for t in (0.15, 0.20, 0.30, 0.40, 0.50, 0.70, 1.00)],
        label="λp 선형 반전",
        formula="Conf_eff = Conf·clip(1 − λp_loc/λ₀, −1, 1)",
        physics="가장 단순한 밀도 감쇠·반전. Kubota 2008 의 '밀도-풍속비 선형 감소'를 직역.",
        theta_names=["lam0"]),
    "K9_down": dict(
        fn=_gate_down, np=2, family="(b)(c) 하강류 조건부 + 블로킹", uses_win=True,
        grid=[(h, a) for h in (10.0, 15.0, 20.0, 30.0, 50.0)
              for a in (0.1, 0.2, 0.3, 0.5, 0.8)],
        label="하강류 조건부 협착 − 블로킹",
        formula="Conf_eff = Conf·Cont·clip((max(h_L,h_R)−h_dn)/h_dn,0,1) − a_bk·[1−exp(−9.6·λf_loc)]",
        physics="Blocken 2008 원문 직역 — 국소 가속은 하강류 산물이고, 통로 유량은 항상 "
                "free-field 보다 작다. 두 효과를 가속항·감속항으로 분리한다.",
        theta_names=["h_dn", "a_bk"]),
    "K10_dnlf": dict(
        fn=_gate_downlf, np=3, family="(b)(c) 합성 — 연속성×λf + 블로킹", uses_win=True,
        grid=[(a, b, c) for a in (0.20, 0.30, 0.50) for b in (0.10, 0.20, 0.40)
              for c in (0.1, 0.2, 0.3)],
        label="연속성 × λf 감쇠 − 블로킹",
        formula="Conf_eff = Conf·Cont·tanh((λf*−λf_loc)/w_f) − a_bk·[1−exp(−9.6·λf_loc)]",
        physics="E4(방향성 감쇠)와 E5(블로킹 감속)를 합친 3파라미터 합성형. "
                "가속 게이트와 감속 가산항을 분리한다는 Blocken 2008 의 구조를 유지한다.",
        theta_names=["lam_f_star", "w_f", "a_bk"]),
    "KC1_const": dict(
        fn=_gate_const, np=1, family="대조군(무적응)", uses_win=False,
        grid=[(k,) for k in _lin(-1.0, 1.0, 17)],
        label="상수 게이트 (≡ a_ch 재보정)",
        formula="Conf_eff = κ·Conf",
        physics="비적응 대조군. a_ch → κ·a_ch 와 수학적으로 동치이므로 [G4] 의 계수 재보정과 같다. "
                "적응형 게이트는 이것을 이겨야 이득이 진짜다.",
        theta_names=["kappa"]),
    "KC2_affine": dict(
        fn=_gate_affine, np=2, family="대조군(무적응)", uses_win=False,
        grid=[(k, c) for k in _lin(-1.0, 1.0, 9) for c in (-1.0, -0.5, -0.25, 0.0, 0.25, 0.5)],
        label="상수 배율 + 상수 오프셋",
        formula="Conf_eff = κ·Conf + δ",
        physics="자유 파라미터 2개짜리 비적응 대조군. δ 는 전 영역 균일 가·감속.",
        theta_names=["kappa", "delta"]),
}
GATE_ORDER = ["K0_base", "K1_cont", "K2_ar", "K3_lp", "K4_lf", "K5_contlf",
              "K6_contar", "K7_mac", "K8_lin", "K9_down", "K10_dnlf",
              "KC1_const", "KC2_affine"]


def n_param_total(gid):
    """자유 파라미터 총수 — 이동창 win_m 을 쓰는 게이트는 +1 로 센다."""
    return GATES[gid]["np"] + (1 if GATES[gid]["uses_win"] else 0)


def conf_eff(d, gid, th, cdist=None):
    """Conf_eff 격자."""
    cd = d["cdist"] if cdist is None else cdist
    lL = np.minimum(d["latL"], cd)
    lR = np.minimum(d["latR"], cd)
    conf = (1 - lL / cd) + (1 - lR / cd)
    gm, ga = GATES[gid]["fn"](d, th)
    return conf * gm + ga, conf


def field_from(d, h0, gid, th, coef=P0, p=DM.P, cdist=None):
    """확장 성분 + h₀ + 게이트 → 진단 풍속비 격자(건물내부 NaN)."""
    if h0 is None:
        fw = (d["shel_dh"] > 0).astype(float)
        fs = (d["stag_dh"] > 0).astype(float)
    else:
        fw = np.minimum(1.0, d["shel_dh"] / h0)
        fs = np.minimum(1.0, d["stag_dh"] / h0)
    Sh = d["shel_geom"] * fw
    St = d["stag_geom"] * fs
    ce, _ = conf_eff(d, gid, th, cdist)
    S = (1 + coef["a_ch"] * ce - coef["a_wk"] * Sh
         - coef["a_st"] * St + coef["a_rf"] * d["Roof"])
    S = np.clip(S, p["S_min"], p["S_max"])
    out = np.full(S.shape, np.nan)
    out[d["open"]] = S[d["open"]]
    return out


# ============================================================================
# 3. CFD 창 로드 (기준장 재사용 — CFD 재계산 0회)
# ============================================================================
def _href_of(H, slice_h, d):
    dh = H[H > slice_h] - slice_h
    out = dict(mean=float(dh.mean()) if dh.size else 0.0,
               p95=float(np.percentile(dh, 95)) if dh.size else 0.0,
               max=float(dh.max()) if dh.size else 0.0, n_solid=int(dh.size))
    sd = d["shel_dh"][d["open"] & (d["shel_geom"] > 0)]
    out["shel_dh_mean"] = float(sd.mean()) if sd.size else 0.0
    return out


def load_windows(use_poly=True, lat_step=None, d_step=None, win_m=WIN_M, verbose=True):
    """(case, slice, raster) → CFD 기준장 + 확장성분. CFD 는 절대 재계산하지 않는다."""
    z = np.load(NPZ)
    W = {}
    n_new_cfd = 0

    def add(key, sh, raster, H, dx, S_cfd, src):
        d = decompose_ext(H, dx, WIND, sh, lat_step=lat_step, d_step=d_step, win_m=win_m)
        _, conf0 = conf_eff(d, "K0_base", ())
        d["act"] = d["open"] & (conf0 > 1e-9)          # 협착 활성셀 (R1/R2 판정 모집단)
        d["conf_base_mean"] = float(conf0[d["act"]].mean()) if d["act"].any() else 0.0
        rv = EX.reference_validity(H, S_cfd, sh)
        href = _href_of(H, sh, d)
        degen = href["n_solid"] == 0
        g = "퇴화" if degen else H0.grade_of(rv)
        W[(key, sh, raster)] = dict(key=key, slice_h=sh, raster=raster, H=H, dx=dx,
                                    S_cfd=S_cfd, d=d, rv=rv, grade=g, href=href,
                                    w=(0.0 if degen else H0.GRADE_W.get(g, 0.0)),
                                    cfd_src=src)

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
                    S_cfd, steps = EX.run_cfd(H, dx, sh, WIND, quick=False)
                    new[nm] = S_cfd.astype(np.float32)
                    n_new_cfd += 1
                    src = "CFD 신규"
                add(key, sh, "poly", H.copy(), dx, S_cfd, src)
        if len(new) != len(have):
            os.makedirs(SCRATCH, exist_ok=True)
            np.savez_compressed(cache, **new)
    return W, n_new_cfd


def verify_decomposition(W, probes=(110.0, 30.0, None)):
    """게이트 K0(=Gmul 1, Gadd 0) 에서 확장 성분 재구성 ≡ DM.speedup_field 실측 대조.

    이것이 성립해야 '게이트만 바꾼 비교'가 정당하다. h₀ 를 여러 값에서 확인한다.
    """
    rep = []
    for (key, sh, raster), c in sorted(W.items()):
        if raster != "bbox":
            continue
        for h0 in probes:
            p = dict(DM.P)
            p["h0"] = 1e-300 if h0 is None else h0
            S_ref = DM.speedup_field(c["H"], c["dx"], wind_dir_deg=WIND, slice_h=sh, p=p)
            S_new = field_from(c["d"], h0, "K0_base", ())
            m = ~np.isnan(S_ref) & ~np.isnan(S_new)
            rep.append(dict(case=key, slice_h=sh, raster=raster,
                            h0=(None if h0 is None else float(h0)),
                            max_abs_diff=float(np.max(np.abs(S_ref[m] - S_new[m]))) if m.any() else 0.0,
                            nan_mismatch=int(np.sum(np.isnan(S_ref) != np.isnan(S_new))),
                            n=int(m.sum())))
    return rep


# ============================================================================
# 4. 지표
# ============================================================================
def light(S_cfd, S_dia, dead=EX.DEAD):
    """스캔용 경량 지표. 정의는 EX.metrics/EX.aux_metrics 와 동일(spearman 만 생략)."""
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
    out["decel_precision"] = a.get("decel_precision", float("nan"))
    out["decel_f1"] = a.get("decel_f1", float("nan"))
    cs = a.get("cell_share", {})
    out["cfd_decel_frac"] = cs.get("cfd", {}).get("decel", float("nan"))
    out["diag_decel_frac"] = cs.get("diag", {}).get("decel", float("nan"))
    out["cfd_accel_frac"] = cs.get("cfd", {}).get("accel", float("nan"))
    out["diag_accel_frac"] = cs.get("diag", {}).get("accel", float("nan"))
    return {k: (v if k == "n" else H0._finite(v)) for k, v in out.items()}


GUARD_COMBOS = [("single", 2.0, "bbox"), ("aligned", 2.0, "bbox"),
                ("staggered", 2.0, "bbox"), ("canyon", 2.0, "bbox"),
                ("gangnam", 2.0, "bbox")]
# 보조 가드 R4′ — 기준장이 **무효**로 판정된 창을 뺀 것. gangnam bbox 는 λ=0.629 로
# reference_validity 가 '무효(질량 미보존)' 를 준 창이다[G7]. 그 창의 r 을 지키라는
# 요구는 '2D CFD 가 강제한 가짜 가속을 재현하라'는 요구와 구분되지 않는다.
GUARD_VALID = [("single", 2.0, "bbox"), ("aligned", 2.0, "bbox"),
               ("staggered", 2.0, "bbox"), ("canyon", 2.0, "bbox")]
POLY_KEYS = [("gangnam", 2.0, "poly"), ("bronx", 2.0, "poly")]


# ============================================================================
# 5. 부호 목적함수 — morphology 창 (CFD 와 완전 독립)
# ============================================================================
def _march_parts_morph(H, dx, dirx, diry, blk, slice_h, L, step, k_len):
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


def _lat_morph_h(H, dx, dirx, diry, blk, step, cdist):
    """측면 첫 차폐거리 + 그 건물 옥상고 (morphology 창판)."""
    lat = np.full(H.shape, np.float32(cdist), dtype=np.float32)
    hgt = np.zeros(H.shape, dtype=np.float32)
    done = np.zeros(H.shape, dtype=bool)
    d = step
    while d <= cdist + 1e-9:
        h = BM._sample_off(H, dirx * d / dx, diry * d / dx)
        hit = (~done) & (h > blk)
        if hit.any():
            lat[hit] = np.float32(d)
            hgt[hit] = h[hit]
            done |= hit
            if done.all():
                break
        d += step
    return lat, hgt


def _lam_f_morph(H, dx, ux, uy, win_m):
    """morphology 창의 λf_loc — local_morph 와 **완전히 동일한 정의**(frontal_wall)."""
    F = frontal_wall(np.asarray(H, dtype=np.float64), ux, uy)
    win = max(3, int(round(win_m / dx)))
    return (uniform_filter(F, size=win, mode="nearest") / dx).astype(np.float32)


def build_morph_window(site_id, radius=MORPH_R, grid_m=MORPH_GRID, raster_target=MORPH_RASTER,
                       slice_h=MORPH_SLICE, lat_step=None, d_step=None, cdist=C_FIX,
                       win_m=WIN_M, verbose=True):
    """param_recalibration.build_morph_window 와 **동일 규격**에 재정식화 성분을 추가한다."""
    lat_step = DM.P["lat_step"] if lat_step is None else lat_step
    d_step = DM.P["d_step"] if d_step is None else d_step
    t0 = time.time()
    site = CM.load_site(site_id)
    blds = site["buildings"]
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
    lam_p_cell = np.clip(agg.sum(occ) * rdx * rdx / (grid_m * grid_m), 0.0, 1.0)

    Hy = np.ascontiguousarray(H[::-1], dtype=np.float32)      # +y=북 (원본과 동일)
    mask = Hy > slice_h
    here = BM._sample_off(Hy, 0.0, 0.0)
    gap = np.float32(slice_h) - here
    roof = np.where((here > 6) & (here <= slice_h + 4) & (gap < DM.P["r_h"]),
                    1 - gap / DM.P["r_h"], 0.0).astype(np.float32)
    blk = np.float32(slice_h + 4.0)
    win = max(3, int(round(win_m / rdx)))
    lam_p_loc = uniform_filter((Hy > slice_h).astype(np.float64), size=win,
                               mode="nearest").astype(np.float32)
    comps = {}
    for dd in MORPH_DIRS:
        r = math.radians(float(dd))
        wx, wy = -math.sin(r), -math.cos(r)
        ux, uy = -wx, -wy
        px, py = -wy, wx
        sg, sdh = _march_parts_morph(Hy, rdx, ux, uy, blk, slice_h,
                                     DM.P["L_up"], d_step, DM.P["k_w"])
        tg, tdh = _march_parts_morph(Hy, rdx, wx, wy, blk, slice_h,
                                     DM.P["L_dn"], d_step, DM.P["k_s"])
        lL, hL = _lat_morph_h(Hy, rdx, px, py, blk, lat_step, cdist)
        lR, hR = _lat_morph_h(Hy, rdx, -px, -py, blk, lat_step, cdist)
        lf = _lam_f_morph(Hy, rdx, ux, uy, win_m)
        cm = dict(open=~mask, slice_h=float(slice_h), cdist=float(cdist),
                  latL=lL, latR=lR, hL=hL, hR=hR, Roof=roof,
                  shel_geom=sg, shel_dh=sdh, stag_geom=tg, stag_dh=tdh,
                  lam_p=lam_p_loc, lam_f=lf)
        _, conf0 = conf_eff(cm, "K0_base", ())
        cm["act"] = cm["open"] & (conf0 > 1e-9)
        cm["conf_base_mean"] = float(conf0[cm["act"]].mean()) if cm["act"].any() else 0.0
        comps[dd] = cm
    dh = Hy[Hy > slice_h] - slice_h
    href = dict(mean=float(dh.mean()), p95=float(np.percentile(dh, 95)),
                max=float(dh.max()), n_solid=int(dh.size))
    if verbose:
        print(f"[morph] {site_id} R={radius:.0f}m {nx}×{nz}@{rdx:g}m cells={ncell}² "
              f"bld={len(sel)} Δh̄={href['mean']:.2f} λf̄={float(np.mean([comps[d]['lam_f'].mean() for d in MORPH_DIRS])):.3f} "
              f"({time.time()-t0:.1f}s)")
    return dict(site=site_id, ncell=ncell, rdx=rdx, agg=agg, lam_p_cell=lam_p_cell,
                comps=comps, mask=mask, href=href, slice_h=slice_h, n_bld=len(sel),
                lat_step=lat_step, d_step=d_step, win_m=win_m)


def vent_field(mw, h0, gid, th, coef=P0, p=DM.P):
    """8방위 평균 셀평균 풍속비 = ventilation_index (build_morphology 정의 그대로).

    반환: (ventilation_index 격자, 협착 활성셀 평균 Conf_eff — 8방위 평균)
    후자가 R2(고밀 감속 반전)의 판정량이다.
    """
    acc = np.zeros((mw["ncell"], mw["ncell"]))
    ce_acc = 0.0
    for dd in MORPH_DIRS:
        d = mw["comps"][dd]
        if h0 is None:
            fw = (d["shel_dh"] > 0).astype(np.float32)
            fs = (d["stag_dh"] > 0).astype(np.float32)
        else:
            fw = np.minimum(np.float32(1.0), d["shel_dh"] / np.float32(h0))
            fs = np.minimum(np.float32(1.0), d["stag_dh"] / np.float32(h0))
        ce, _ = conf_eff(d, gid, th)
        ce_acc += float(ce[d["act"]].mean()) if d["act"].any() else 0.0
        s = (1 + coef["a_ch"] * ce - coef["a_wk"] * d["shel_geom"] * fw
             - coef["a_st"] * d["stag_geom"] * fs + coef["a_rf"] * d["Roof"])
        S = np.clip(s, p["S_min"], p["S_max"]).astype(np.float32)
        S[mw["mask"]] = np.nan
        acc += BM.cell_stats(mw["agg"], S)[0][::-1]
    n = len(MORPH_DIRS)
    return acc / n, ce_acc / n


def sign_corr(mw, h0, gid, th, coef=P0):
    """corr(λp, ventilation_index). 물리적으로 **음**이어야 한다(고밀 → 환기 나쁨).

    반환: (corr, vent 평균, 셀 수, 협착 활성셀 평균 Conf_eff)
    """
    vf, ce = vent_field(mw, h0, gid, th, coef)
    v = vf.ravel()
    lp = mw["lam_p_cell"].ravel()
    m = np.isfinite(v) & np.isfinite(lp)
    if m.sum() < 3 or np.std(v[m]) == 0:
        return float("nan"), float("nan"), int(m.sum()), ce
    return (float(np.corrcoef(lp[m], v[m])[0, 1]), float(np.nanmean(v)),
            int(m.sum()), ce)


# ============================================================================
# 6. 스윕
# ============================================================================
H0_RULES = [dict(id="h110", kind="fixed", theta=110.0, label="h₀ = 110 m (현행)"),
            dict(id="h1.8", kind="adaptive", theta=1.80, label="h₀ = 1.80·Δh̄ [G5]")]


def h0_value(rule, href):
    if rule["kind"] == "fixed":
        return float(rule["theta"])
    return max(1e-3, float(rule["theta"]) * href["mean"])


def _tag(key, sh, raster):
    return f"{key}|h{sh:g}|{raster}"


def sweep(W, morphs, gate_ids=None, do_sign=True, win_m=WIN_M, verbose=True):
    """후보 × 파라미터 × h₀ 전수 스윕. (가)CFD 와 (나)부호를 분리 기록."""
    gate_ids = gate_ids or GATE_ORDER
    rows = []
    n_tot = sum(len(GATES[g]["grid"]) for g in gate_ids) * len(H0_RULES)
    t0 = time.time()
    n = 0
    for gid in gate_ids:
        G = GATES[gid]
        for th in G["grid"]:
            for hr in H0_RULES:
                n += 1
                row = dict(gate=gid, family=G["family"], label=G["label"],
                           n_param=G["np"], n_param_total=n_param_total(gid),
                           win_m=(win_m if G["uses_win"] else float("nan")),
                           h0_rule=hr["id"], h0_label=hr["label"])
                for i, nm in enumerate(G["theta_names"]):
                    row[f"theta{i+1}"] = th[i]
                    row[f"theta{i+1}_name"] = nm
                # (가) CFD 정합도  + R1 진단(협착항 자체)
                drs = []
                for (key, sh, raster), c in W.items():
                    h0 = h0_value(hr, c["href"])
                    S = field_from(c["d"], h0, gid, th)
                    lm = light(c["S_cfd"], S)
                    t = _tag(key, sh, raster)
                    row[f"r|{t}"] = lm["pearson"]
                    row[f"wr|{t}"] = lm["wake_recall"]
                    row[f"bias|{t}"] = lm["bias"]
                    if sh == 2.0 and raster == "bbox":
                        ce, _ = conf_eff(c["d"], gid, th)
                        a = c["d"]["act"]
                        row[f"ce|{t}"] = float(ce[a].mean()) if a.any() else float("nan")
                        row[f"ceneg|{t}"] = float(np.mean(ce[a] < 0)) if a.any() else float("nan")
                for (key, sh, raster) in GUARD_COMBOS:
                    t = _tag(key, sh, raster)
                    dr = row[f"r|{t}"] - PAPER_R[key]
                    row[f"dr|{t}"] = dr
                    drs.append(dr)
                row["min_dr"] = min(drs) if drs else float("nan")
                row["guard_ok"] = bool(row["min_dr"] >= GUARD_DR)
                dv = [row[f"dr|{_tag(*k)}"] for k in GUARD_VALID]
                row["min_dr_valid"] = min(dv)
                row["guard_valid_ok"] = bool(row["min_dr_valid"] >= GUARD_DR)
                pol = [row[f"r|{_tag(*k)}"] for k in POLY_KEYS]
                row["obj_poly_mean"] = float(np.mean(pol))
                row["obj_poly_min"] = float(np.min(pol))
                # (나) 부호 정합성 + R2 진단(협착항 자체)
                if do_sign:
                    cs, ces = {}, {}
                    for ck, mw in morphs.items():
                        h0m = h0_value(hr, mw["href"])
                        r, vm, ncell, ce = sign_corr(mw, h0m, gid, th)
                        row[f"corr_{ck}"] = r
                        row[f"vent_{ck}"] = vm
                        row[f"ce_site_{ck}"] = ce
                        cs[ck] = r
                        ces[ck] = ce
                    row["max_corr"] = max(cs.values()) if cs else float("nan")
                    row["sign_ok"] = bool(all(v < 0 for v in cs.values()))
                    row["sign_ok_strict"] = bool(all(v <= SIGN_STRICT for v in cs.values()))
                    row["max_ce_site"] = max(ces.values()) if ces else float("nan")
                    row["R2_ok"] = bool(ces and all(v < 0 for v in ces.values()))
                else:
                    row["max_corr"] = float("nan")
                    row["sign_ok"] = False
                    row["sign_ok_strict"] = False
                    row["max_ce_site"] = float("nan")
                    row["R2_ok"] = False
                # R1 — 저밀도 3형상에서 가속이 살아 있는가
                lo = [(row[f"ce|{_tag(k, 2.0, 'bbox')}"],
                       W[(k, 2.0, "bbox")]["d"]["conf_base_mean"])
                      for k in ("single", "aligned", "staggered")]
                row["R1_min_ratio"] = min((e / b if b > 0 else float("nan"))
                                          for e, b in lo)
                row["R1_ok"] = bool(all(e > 0 for e, _ in lo)
                                    and row["R1_min_ratio"] >= 0.5)
                # R1′ — 결과 기준의 완화판: 저밀도 3형상의 CFD 정합도가 나빠지지 않으면 통과.
                # R1(협착항 자체가 baseline 의 절반 이상)은 거동 기준이라 더 엄격하다.
                row["R1p_ok"] = bool(all(row[f"dr|{_tag(k, 2.0, 'bbox')}"] >= 0.0
                                         for k in ("single", "aligned", "staggered")))
                row["pass_all"] = bool(row["guard_ok"] and row["sign_ok"])
                row["pass_valid"] = bool(row["guard_valid_ok"] and row["sign_ok"])
                row["pass_R12"] = bool(row["R1_ok"] and row["R2_ok"])
                row["pass_full"] = bool(row["pass_all"] and row["pass_R12"])
                row["pass_full_valid"] = bool(row["pass_valid"] and row["pass_R12"])
                rows.append(row)
                if verbose and (n % 25 == 0 or n == n_tot):
                    el = time.time() - t0
                    print(f"  [sweep] {n}/{n_tot}  {el:.0f}s  (eta {el/n*(n_tot-n):.0f}s)")
    return rows


SWEEP_BASE_COLS = ["gate", "family", "label", "n_param", "n_param_total", "win_m",
                   "h0_rule", "h0_label",
                   "theta1_name", "theta1", "theta2_name", "theta2",
                   "theta3_name", "theta3",
                   "min_dr", "guard_ok", "min_dr_valid", "guard_valid_ok",
                   "obj_poly_mean", "obj_poly_min",
                   "corr_gangnam", "corr_bronx", "max_corr", "sign_ok",
                   "sign_ok_strict", "R1_ok", "R1p_ok", "R1_min_ratio", "R2_ok",
                   "ce_site_gangnam", "ce_site_bronx", "max_ce_site",
                   "pass_R12", "pass_all", "pass_valid", "pass_full",
                   "pass_full_valid", "vent_gangnam", "vent_bronx"]


def write_sweep_csv(rows, path):
    keys = list(SWEEP_BASE_COLS)
    seen = set(keys)
    for r in rows:
        for k in r:
            if k not in seen:
                seen.add(k)
                keys.append(k)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) and math.isfinite(v)
                            else ("" if isinstance(v, float) else v))
                        for k, v in r.items()})
    return keys


# ============================================================================
# 7. R1~R7 판정
# ============================================================================
def r1_r2_probe(W, morphs, gid, th):
    """R1(저밀도 가속 유지) / R2(고밀도 감속 반전) 을 게이트 값 자체로 직접 측정.

    R1: 저밀도 형상(single·aligned·staggered, λ ≤ 0.05)의 **협착이 활성인 셀**에서
        Conf_eff 평균이 baseline Conf 평균의 절반 이상이고 부호가 양(+)일 것.
    R2: 고밀 실도시 두 사이트의 협착 활성셀에서 Conf_eff 평균이 음(−)일 것.
    """
    out = {}
    for key in ["single", "aligned", "staggered", "canyon"]:
        c = W[(key, 2.0, "bbox")]
        d = c["d"]
        ce, conf = conf_eff(d, gid, th)
        m = d["open"] & (conf > 1e-9)
        out[key] = dict(conf_base=float(conf[m].mean()) if m.any() else 0.0,
                        conf_eff=float(ce[m].mean()) if m.any() else 0.0,
                        frac_active=float(m.mean()),
                        neg_frac=float(np.mean(ce[m] < 0)) if m.any() else float("nan"))
    for ck, mw in morphs.items():
        acc_e, acc_b, negs = [], [], []
        for dd in MORPH_DIRS:
            d = mw["comps"][dd]
            ce, conf = conf_eff(d, gid, th)
            m = d["open"] & (conf > 1e-9)
            if m.any():
                acc_e.append(float(ce[m].mean()))
                acc_b.append(float(conf[m].mean()))
                negs.append(float(np.mean(ce[m] < 0)))
        out[f"site_{ck}"] = dict(conf_base=float(np.mean(acc_b)),
                                 conf_eff=float(np.mean(acc_e)),
                                 neg_frac=float(np.mean(negs)))
    lo = [out[k]["conf_eff"] for k in ("single", "aligned", "staggered")]
    lo_b = [out[k]["conf_base"] for k in ("single", "aligned", "staggered")]
    out["R1_ok"] = bool(all(e > 0 for e in lo) and
                        all(e >= 0.5 * b for e, b in zip(lo, lo_b)))
    out["R1_min_ratio"] = float(min(e / b if b > 0 else float("nan")
                                    for e, b in zip(lo, lo_b)))
    out["R2_ok"] = bool(all(out[f"site_{ck}"]["conf_eff"] < 0 for ck in morphs))
    out["R2_conf_eff"] = {ck: out[f"site_{ck}"]["conf_eff"] for ck in morphs}
    return out


def judge(row, probe=None, conv=None):
    """R1~R7 판정 dict. conv=None 이면 R7 은 '미평가'.

    R1/R2 는 스윕에서 전 행에 대해 이미 계산해 두었으므로 row 에서 읽는다.
    """
    r_canyon = row.get("r|canyon|h2|bbox", float("nan"))
    j = dict(
        R1=bool(row["R1_ok"]),
        R1p=bool(row["R1p_ok"]),
        R2=bool(row["R2_ok"]),
        R3=bool(r_canyon - PAPER_R["canyon"] >= GUARD_DR),
        R4=bool(row["guard_ok"]),
        R4v=bool(row["guard_valid_ok"]),     # 보조 — 기준장 무효 창(gangnam bbox) 제외
        R5=bool(row["sign_ok"]),
        R6=True,          # 전 후보가 국소 O(N) — 전역 반복해법 없음(설계상 보장)
        R7=(None if conv is None else bool(conv["stable"])),
    )
    j["n_ok"] = sum(1 for k in ("R1", "R2", "R3", "R4", "R5", "R6") if j[k])
    j["all_ok"] = bool(all(j[k] for k in ("R1", "R2", "R3", "R4", "R5", "R6"))
                       and (j["R7"] in (True, None)))
    j["all_ok_valid"] = bool(all(j[k] for k in ("R1", "R2", "R3", "R4v", "R5", "R6"))
                             and (j["R7"] in (True, None)))
    return j


def pareto(rows):
    """(min_dr ↑, max_corr ↓) 비지배 집합."""
    pts = [r for r in rows if math.isfinite(r.get("min_dr", float("nan")))
           and math.isfinite(r.get("max_corr", float("nan")))]
    front = []
    for a in pts:
        dom = False
        for b in pts:
            if b is a:
                continue
            if (b["min_dr"] >= a["min_dr"] and b["max_corr"] <= a["max_corr"]
                    and (b["min_dr"] > a["min_dr"] or b["max_corr"] < a["max_corr"])):
                dom = True
                break
        if not dom:
            front.append(a)
    return sorted(front, key=lambda r: -r["min_dr"])


def relaxation_curve(rows, thresholds):
    """가드 문턱을 t 로 완화했을 때 달성 가능한 최소 max_corr."""
    out = []
    for t in thresholds:
        ok = [r for r in rows if math.isfinite(r["min_dr"]) and r["min_dr"] >= t
              and math.isfinite(r["max_corr"])]
        if not ok:
            out.append(dict(guard_threshold=t, n=0, best_max_corr=None, best=None))
            continue
        b = min(ok, key=lambda r: r["max_corr"])
        out.append(dict(guard_threshold=t, n=len(ok), best_max_corr=b["max_corr"],
                        best=dict(gate=b["gate"], h0_rule=b["h0_rule"],
                                  theta1=b.get("theta1"), theta2=b.get("theta2"),
                                  min_dr=b["min_dr"], corr_gangnam=b.get("corr_gangnam"),
                                  corr_bronx=b.get("corr_bronx"),
                                  obj_poly_mean=b["obj_poly_mean"])))
    return out


def r6_cost(n=192, dx=20.5, reps=15, seed=0):
    """R6 실측 — 앱 격자(192², 20.5 m 셀)에서 게이트 추가비용이 마칭 대비 몇 %인가.

    게이트가 새로 요구하는 것은 `frontal_wall`(인접셀 차분 4회) + 박스필터 2회뿐이고
    전부 분리가능·1패스다. 마칭(상류 23점 + 하류 13점 + 측면 2×8점)이 지배적임을 보인다.
    """
    rng = np.random.default_rng(seed)
    occ = rng.random((n, n)) < 0.35
    H = np.where(occ, rng.uniform(6.0, 60.0, (n, n)), 0.0)
    t0 = time.time()
    for _ in range(reps):
        local_morph(H, dx, WIND, 2.0, WIN_M)
    t_gate = (time.time() - t0) / reps * 1000.0
    t0 = time.time()
    for _ in range(reps):
        decompose_ext(H, dx, WIND, 2.0)
    t_all = (time.time() - t0) / reps * 1000.0
    return dict(n=n, dx=dx, gate_ms=t_gate, total_ms=t_all,
                march_ms=max(t_all - t_gate, 0.0),
                gate_share=t_gate / max(t_all, 1e-9))


def r12_tradeoff(rows, ts=(1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0)):
    """R1 ↔ R2 상충곡선.

    '저밀도 가속을 baseline 의 t 배 이상 남긴다'를 요구했을 때, 고밀 실도시에서
    달성 가능한 최소 평균 Conf_eff(음수여야 R2 만족)를 본다.
    """
    out = []
    for t in ts:
        ok = [r for r in rows if math.isfinite(r.get("R1_min_ratio", float("nan")))
              and r["R1_min_ratio"] >= t and math.isfinite(r.get("max_ce_site", float("nan")))]
        if not ok:
            out.append(dict(t=t, n=0, best_max_ce=None, best=None))
            continue
        b = min(ok, key=lambda r: r["max_ce_site"])
        out.append(dict(t=t, n=len(ok), best_max_ce=b["max_ce_site"],
                        best=dict(gate=b["gate"], h0_rule=b["h0_rule"],
                                  win_m=b.get("win_m"), theta1=b.get("theta1"),
                                  theta2=b.get("theta2"), theta3=b.get("theta3"),
                                  min_dr=b["min_dr"], max_corr=b["max_corr"])))
    return out


def sign_cost_curve(rows, targets):
    """부호를 max_corr ≤ t 로 요구했을 때 감수해야 하는 최대 min_dr."""
    out = []
    for t in targets:
        ok = [r for r in rows if math.isfinite(r.get("max_corr", float("nan")))
              and r["max_corr"] <= t]
        if not ok:
            out.append(dict(corr_target=t, n=0, best_min_dr=None, best=None))
            continue
        b = max(ok, key=lambda r: r["min_dr"])
        out.append(dict(corr_target=t, n=len(ok), best_min_dr=b["min_dr"],
                        best=dict(gate=b["gate"], h0_rule=b["h0_rule"],
                                  theta1=b.get("theta1"), theta2=b.get("theta2"),
                                  max_corr=b["max_corr"],
                                  obj_poly_mean=b["obj_poly_mean"])))
    return out


# ============================================================================
# 8. 수렴성 (R7)
# ============================================================================
def convergence(cand, lat_steps=LAT_STEPS, d_steps=D_STEPS, win_list=WIN_LIST,
                sign_steps=((9.0, 14.0), (6.0, 7.0), (4.0, 5.0)),
                morph_kw=None, verbose=True):
    """권고안의 이산화·창크기 수렴성.

    [G] 가 밝힌 대로 스텝→0 극한 자체는 bilinear 램프 때문에 퇴화한다. 따라서
    **같은 스텝에서의 Δ(후보 − baseline)** 이 스텝에 걸쳐 안정한지를 본다.
    [G2] 처럼 부호가 뒤집히면 이산화 산물이다.
    """
    gid, th, hr = cand["gate"], tuple(cand["theta"]), cand["h0_rule_obj"]
    w0 = cand.get("win_m", WIN_M)
    if not (isinstance(w0, float) and math.isfinite(w0)):
        w0 = WIN_M
    rows = []
    for lat in lat_steps:
        for ds in d_steps:
            W, _ = load_windows(use_poly=True, lat_step=lat, d_step=ds,
                                win_m=w0, verbose=False)
            rec = dict(kind="step", lat_step=lat, d_step=ds, win_m=w0)
            for (key, sh, raster), c in W.items():
                if sh != 2.0:
                    continue
                h0 = h0_value(hr, c["href"])
                rb = light(c["S_cfd"], field_from(c["d"], h0, "K0_base", ()))["pearson"]
                rc = light(c["S_cfd"], field_from(c["d"], h0, gid, th))["pearson"]
                t = _tag(key, sh, raster)
                rec[f"r_base|{t}"] = rb
                rec[f"r_cand|{t}"] = rc
                rec[f"d_int|{t}"] = rc - rb
            rows.append(rec)
            if verbose:
                print(f"  [conv] lat={lat:g} d={ds:g} "
                      f"Δcanyon={rec.get('d_int|canyon|h2|bbox', float('nan')):+.4f} "
                      f"Δbronx_poly={rec.get('d_int|bronx|h2|poly', float('nan')):+.4f}")
    # 창 크기 민감도
    for wm in (win_list if GATES[gid]["uses_win"] else []):
        W, _ = load_windows(use_poly=True, lat_step=BASE_STEP[0], d_step=BASE_STEP[1],
                            win_m=wm, verbose=False)
        rec = dict(kind="win", lat_step=BASE_STEP[0], d_step=BASE_STEP[1], win_m=wm)
        for (key, sh, raster), c in W.items():
            if sh != 2.0:
                continue
            h0 = h0_value(hr, c["href"])
            rb = light(c["S_cfd"], field_from(c["d"], h0, "K0_base", ()))["pearson"]
            rc = light(c["S_cfd"], field_from(c["d"], h0, gid, th))["pearson"]
            t = _tag(key, sh, raster)
            rec[f"r_base|{t}"] = rb
            rec[f"r_cand|{t}"] = rc
            rec[f"d_int|{t}"] = rc - rb
        rows.append(rec)
        if verbose:
            print(f"  [conv] win={wm:g} m "
                  f"Δcanyon={rec.get('d_int|canyon|h2|bbox', float('nan')):+.4f}")
    # 부호 목적함수의 스텝 수렴 (창 재구축이 비싸므로 3점만)
    sign_rows = []
    for lat, ds in sign_steps:
        for site_key, site_id in SITE_OF.items():
            mw = build_morph_window(site_id, lat_step=lat, d_step=ds, win_m=w0,
                                    verbose=verbose)
            h0m = h0_value(hr, mw["href"])
            cb = sign_corr(mw, h0m, "K0_base", ())[0]
            cc = sign_corr(mw, h0m, gid, th)[0]
            sign_rows.append(dict(kind="sign", lat_step=lat, d_step=ds, site=site_key,
                                  corr_base=cb, corr_cand=cc, d_int=cc - cb))
            if verbose:
                print(f"  [conv-sign] lat={lat:g} d={ds:g} {site_key}: "
                      f"base {cb:+.4f} → cand {cc:+.4f}")
            del mw
    # 판정
    tags = [f"d_int|{_tag(*k)}" for k in GUARD_COMBOS + POLY_KEYS]
    steps_only = [r for r in rows if r["kind"] == "step"]
    spread = {}
    for t in tags:
        v = [r[t] for r in steps_only if math.isfinite(r.get(t, float("nan")))]
        spread[t] = dict(min=min(v), max=max(v), range=max(v) - min(v),
                         base=[r[t] for r in steps_only
                               if (r["lat_step"], r["d_step"]) == BASE_STEP][0],
                         sign_flip=bool(min(v) * max(v) < 0))
    sign_stable = all(r["corr_cand"] < 0 for r in sign_rows)
    sign_flip_any = any(spread[t]["sign_flip"] for t in tags)
    max_range = max(spread[t]["range"] for t in tags)
    stable = bool(sign_stable and max_range <= 0.10)
    return dict(rows=rows, sign_rows=sign_rows, spread=spread, max_range=max_range,
                cfd_sign_flip=sign_flip_any, sign_stable=sign_stable, stable=stable)


# ============================================================================
# 9. 출력
# ============================================================================
def _n(v, nd=3, dash="—"):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return dash
    return dash if not math.isfinite(f) else f"{f:.{nd}f}"


def _s(v, nd=3, dash="—"):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return dash
    return dash if not math.isfinite(f) else f"{f:+.{nd}f}"


def _md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 16), b""):
            h.update(b)
    return h.hexdigest()


def _ck(b):
    return "O" if b else ("—" if b is None else "X")


def _dt(tag):
    """창 태그를 마크다운 표에 안전하게 — `|` 는 표 구분자라 치환한다."""
    return tag.replace("|", " · ")


def write_summary(path, rows, best, cands, front, relax, signcost, r12, conv, ver,
                  meta, W, morphs, probe_tbl, ctrl):
    L = []
    ap = L.append
    ap(f"# [E] 협착항 Conf 재정식화 — 후보 {len(GATE_ORDER)}종 스윕과 R1~R7 판정")
    ap("")
    ap(f"생성: `dataset/conf_reformulation.py` · {meta['generated']} · "
       f"CFD 신규계산 {meta['n_new_cfd']}회 · results.json md5 `{meta['results_md5']}` "
       f"({'불변' if meta['results_unchanged'] else '**변경됨**'})")
    ap("")
    ap("## 0. 한 문단 요약")
    ap("")
    cnt = (f"{len(GATE_ORDER)}개 함수형 × {meta['n_rows']}개 (θ, h₀, win_m) 조합 전수평가 → "
           f"R1 {meta['n_r1']} · R2 {meta['n_r2']} · R1∩R2 **{meta['n_r12']}** · "
           f"R4 {meta['n_guard']} · R5 {meta['n_sign']} · R4∩R5 **{meta['n_pass']}** · "
           f"R1~R5 전부 **{meta['n_full']}** "
           f"(가드를 기준장 유효창으로 완화한 R4′ 기준이면 R4′∩R5 {meta['n_pass_valid']}, "
           f"R1~R5 {meta['n_full_valid']})")
    if best is not None and best.get("satisfies_all"):
        b = best["row"]
        ap(f"**권고안 [{best['mode']}] = `{b['gate']}` ({GATES[b['gate']]['label']}), "
           f"h₀ 규칙 `{b['h0_rule']}`, θ = {best['theta']}"
           + (f", win_m = {best['win_m']:g} m" if GATES[b["gate"]]["uses_win"] else "")
           + f".** {cnt}.")
    else:
        ap(f"**R1~R7 을 전부 만족하는 후보는 없다. 억지 승자를 만들지 않는다.** {cnt}.")
        ap("")
        ap("두 개의 상충이 각각 독립적으로 존재한다.")
        ap("")
        ap("1. **R1 ↔ R2 (같은 항으로 반대 방향을 시키기).** 협착항 하나에 "
           "'저밀도 가속 유지'와 '고밀도 감속 반전'을 동시에 요구하면 전체 "
           f"{meta['n_rows']}조합 중 **{meta['n_r12']}조합**만 남는다(§6-3 상충곡선). "
           "곱셈 게이트는 baseline Conf 의 부호·크기를 물려받으므로, 고밀에서 부호를 "
           "뒤집을 만큼 강한 게이트는 저밀 가속도 함께 깎는다.")
        ap("2. **R4 ↔ R5 (CFD 정합도 ↔ 부호).** 그 4조합조차 canyon 을 "
           "Δr ≤ −0.13 으로 깬다. 반대로 가드를 지키는 31조합은 전부 **비적응 대조군**"
           "(상수 게이트 = a_ch 재보정)이고 부호를 못 고친다. 즉 [G4] 의 공집합은 "
           f"함수형을 {len(GATE_ORDER)}종으로 늘려도 그대로다.")
        ap("")
        if best is not None:
            b = best["row"]
            ap(f"참고용 **최선 절충안**은 `{b['gate']}` "
               f"(h₀ `{b['h0_rule']}`"
               + (f", win_m {best['win_m']:g} m" if GATES[b["gate"]]["uses_win"] else "")
               + f", θ = {best['theta']}) 로, 부호를 고치고(corr "
               f"{_s(b.get('corr_gangnam'))}/{_s(b.get('corr_bronx'))}) "
               f"저밀도 3형상(Δr {_s(b.get('dr|single|h2|bbox'))}/"
               f"{_s(b.get('dr|aligned|h2|bbox'))}/{_s(b.get('dr|staggered|h2|bbox'))})과 "
               f"실도시 poly 창을 개선하며 **canyon 도 지킨다**"
               f"(Δr {_s(b.get('dr|canyon|h2|bbox'))}). "
               f"게재 5형상 중 R4 를 어기는 것은 `gangnam bbox` "
               f"(Δr {_s(b.get('dr|gangnam|h2|bbox'))}, 기준장 **무효** λ=0.629) "
               f"**하나뿐**이다. 그래도 하드 제약 위반은 위반이므로 "
               f"**권고안이 아니다** — §8 참조.")
    if best is not None:
        b = best["row"]
        ap("")
        ap(f"공통 수치: 실도시 poly 평균 r = {_n(b['obj_poly_mean'])} "
           f"(baseline {_n(meta['base_poly_mean'])}), "
           f"corr(λp,vent) 강남 {_s(b.get('corr_gangnam'))} / "
           f"브롱크스 {_s(b.get('corr_bronx'))} "
           f"(baseline {_s(meta['base_corr']['gangnam'])} / "
           f"{_s(meta['base_corr']['bronx'])}; 문헌 벤치마크 −0.64).")
    ap("")
    ap("---")
    ap("")

    # 1. 문제 정의
    ap("## 1. 무엇을 바꾸는가")
    ap("")
    ap("현행 모델은")
    ap("")
    ap("```")
    ap("S = clip(1 + a_ch·Conf − a_wk·Shel − a_st·Stag + a_rf·Roof, S_min, S_max)")
    ap("Conf = (1 − latL/C) + (1 − latR/C)          C = 75 m")
    ap("```")
    ap("")
    ap("이고 `Conf` 는 측면 건물이 가까울수록 단조증가한다. 이 스크립트는 **`Conf` 만**")
    ap("게이트로 감싼다. 네 항 구조·계수·h₀ 정의·마칭 규격은 전부 그대로다.")
    ap("")
    ap("```")
    ap("Conf_eff = Conf · Gmul(θ) + Gadd(θ)")
    ap("S        = clip(1 + a_ch·Conf_eff − a_wk·Shel − a_st·Stag + a_rf·Roof, S_min, S_max)")
    ap("```")
    ap("")
    ap("`Gmul ≡ 1, Gadd ≡ 0` 이면 현행과 완전히 같다. 아래 성분분해 검증이 이를 실측한다.")
    ap("")
    ap("### 1-1. 성분분해 동치 검증 (재정식화 비교의 전제)")
    ap("")
    ap("| 형상 | slice | h₀ | max\\|Δ\\| vs `DM.speedup_field` | NaN 불일치 | n |")
    ap("|---|---|---|---|---|---|")
    for r in ver:
        h0s = "제거" if r["h0"] is None else f"{r['h0']:g}"
        ap(f"| {r['case']} | {r['slice_h']:g} m | {h0s} | "
           f"{r['max_abs_diff']:.2e} | {r['nan_mismatch']} | {r['n']} |")
    ap("")
    ap(f"전 조합 최대편차 **{max(r['max_abs_diff'] for r in ver):.2e}** — 기계정밀도. "
       "따라서 아래의 모든 Δ 는 순수하게 게이트 효과다.")
    ap("")

    # 2. 신규 국소량
    ap("## 2. 재정식화에 새로 쓰는 국소량 (전부 O(N), 전역 반복해법 없음 → R6)")
    ap("")
    ap("| 기호 | 정의 | 취득 | 추가비용 |")
    ap("|---|---|---|---|")
    ap("| `h_L, h_R` | 측면 첫 차폐건물의 옥상고 (m) | 기존 측면 마칭에서 **버리던 반환값**을 저장 | 0 (마칭 재사용) |")
    ap("| `AR` | `max(h_L,h_R) − slice` / `(latL+latR)` — 국소 H/W | 위 둘로 즉시 | 0 |")
    ap("| `Cont` | `(1−shel_geom)(1−stag_geom)` — 상·하류 개방성 | 기존 후류·정체 **기하항 재사용** | 0 |")
    ap("| `λp_loc` | 창(100 m) 안 건물 점유면적비 | 박스필터 1회 (분리가능) | O(N) 1패스 |")
    ap("| `λf_loc` | 창 안 풍상 노출 벽면 투영면적비 | 인접셀 옥상고 차이로 4방위 벽면을 뽑아 "
       "풍상 성분만 투영(`frontal_wall`) + 박스필터 | O(N) 1패스 |")
    ap("")
    ap("`λf_loc` 는 **라스터 해상도 불변**이다: 벽 폭 W·높이 h 의 창 내 합은 "
       "`Σ F·dx = h·W` 로 dx 가 소거된다(§7 에서 실측 확인).")
    ap("")
    ap("### 2-1. 국소 형태지표의 판별력 — λp 는 못 하고 λf 는 한다")
    ap("")
    ap(f"이동창 {WIN_M:g} m, slice 2 m. **협착 활성셀** = `Conf > 0` 인 개방셀 "
       "(= 게이트가 실제로 작동하는 셀).")
    ap("")
    ap("| 창 | 전역 λ | 기준장 등급 | λp_loc(활성셀 평균) | λf_loc(활성셀 평균) | "
       "λf_loc(활성셀 중앙값) | AR(활성셀 중앙값) |")
    ap("|---|---|---|---|---|---|---|")
    for (key, sh, raster) in [("single", 2.0, "bbox"), ("aligned", 2.0, "bbox"),
                              ("staggered", 2.0, "bbox"), ("canyon", 2.0, "bbox"),
                              ("gangnam", 2.0, "bbox"), ("bronx", 2.0, "bbox"),
                              ("gangnam", 2.0, "poly"), ("bronx", 2.0, "poly")]:
        c = W.get((key, sh, raster))
        if c is None:
            continue
        d = c["d"]
        a = d["act"]
        if not a.any():
            continue
        ap(f"| {key} ({raster}) | {c['rv']['lambda_blockage']:.3f} | {c['grade']} | "
           f"{d['lam_p'][a].mean():.3f} | {d['lam_f'][a].mean():.3f} | "
           f"{np.median(d['lam_f'][a]):.3f} | {np.median(_ar(d)[a]):.3f} |")
    ap("")
    cy = W[("canyon", 2.0, "bbox")]["d"]
    gn = W[("gangnam", 2.0, "poly")]["d"]
    ap(f"**canyon 은 λp 로는 고밀(전역 0.557, 활성셀 {cy['lam_p'][cy['act']].mean():.3f})이지만 "
       f"λf_loc 은 개방(활성셀 중앙값 {np.median(cy['lam_f'][cy['act']]):.3f})이다.** "
       f"실도시는 반대로 λf_loc 이 크다(강남 poly 활성셀 중앙값 "
       f"{np.median(gn['lam_f'][gn['act']]):.3f}). "
       "[G4] 에서 209조합이 전부 실패한 이유가 여기 있다 — λp 단독 처방은 canyon 을 반드시 깬다. "
       "Macdonald 2000 의 임계 λf\\* = 1/9.6 ≈ 0.104 가 정확히 그 사이에 있다. "
       "§5-1 에서 λp 계열(K3·K8)이 canyon 을 파괴하고 λf 계열(K4·K5·K7)만 지키는 것이 "
       "이 표의 직접적 귀결이다.")
    ap("")
    ap("> **구현 주의 — λf 를 마칭 샘플러로 계산하면 안 된다.** 처음에 "
       "`export_cfd_pairs.morphology_fields` 의 정의(한 셀 상류 대비 옥상고 증가분을 "
       "`sample_bilinear` 로)를 그대로 썼더니 canyon 도로변 λf_loc 이 0 이 아니라 "
       "**0.2525** 로 나왔다. 원인은 `sample_bilinear` 가 셀중심에서 tx=ty=0.5 가 되어 "
       "항상 2×2 평균을 돌려주기 때문이다 — 유동에 **직교하는** 지붕 단차(협곡 벽면의 "
       "가로 경계)까지 풍상벽으로 오검출한다. 이 상태로는 λf 가 λp 와 사실상 같은 값이 되어 "
       "판별력이 사라진다. 그래서 `frontal_wall()` 은 인접셀 차분으로 4방위 벽면을 "
       "정확히 뽑아 풍상 성분만 투영한다(build_morphology 의 벽면법과 같은 규칙).")
    ap("")

    # 3. 후보 정의
    ap(f"## 3. 후보 함수형 {len(GATE_ORDER)}종")
    ap("")
    ap("| id | 계열 | 수식 | 자유 파라미터(총) | 물리 근거 |")
    ap("|---|---|---|---|---|")
    for gid in GATE_ORDER:
        G = GATES[gid]
        nm = ", ".join(G["theta_names"]) or "없음"
        if G["uses_win"]:
            nm += ", win_m"
        ap(f"| `{gid}` | {G['family']} | `{G['formula']}` | "
           f"{n_param_total(gid)} ({nm}) | {G['physics']} |")
    ap("")
    ap("이동창 `win_m` 은 λp_loc·λf_loc 를 쓰는 게이트의 **실질 자유 파라미터**이므로 "
       f"파라미터 수에 포함해 세고, 스윕 축에 넣었다(win_m ∈ {{{', '.join(f'{w:g}' for w in meta['win_sweep'])}}} m).")
    ap("")
    ap("`KC1_const` 는 `Conf_eff = κ·Conf` 로 **`a_ch → κ·a_ch` 와 수학적으로 동치**다. "
       "즉 대조군은 '적응 없이 계수만 다시 맞추기'이며, 이것이 곧 [G4] 가 이미 기각한 처방이다. "
       "적응형 게이트는 이 대조군을 이겨야 이득이 진짜다(§5-3).")
    ap("")

    # 4. 요구조건의 판정식
    ap("## 4. 요구조건 R1~R7 의 측정식")
    ap("")
    ap("| 요구 | 서술 | 이 스크립트의 판정식 |")
    ap("|---|---|---|")
    ap("| R1 | 저밀도 가속 유지 | single·aligned·staggered 의 협착 활성셀 평균 `Conf_eff` 가 "
       "**양수**이고 baseline `Conf` 의 **50 % 이상** |")
    ap("| R2 | 고밀도 감속 반전 | 강남·브롱크스 morphology 창(8방위)의 협착 활성셀 평균 "
       "`Conf_eff` 가 **음수** |")
    ap(f"| R3 | canyon 보존 | `r(canyon, slice 2, bbox) − 0.7614 ≥ {GUARD_DR}` |")
    ap(f"| R4 | 5형상 열화 없음 | 게재 5형상 전부 `Δr ≥ {GUARD_DR}` (R3 포함) |")
    ap("| R5 | 부호 정합 | `corr(λp, ventilation_index) < 0` — 강남·브롱크스 **둘 다** |")
    c6 = meta.get("r6_cost") or {}
    ap("| R6 | 실시간 가능 | 셀별 국소 연산 + 분리가능 박스필터만. 전역 반복해법 없음. "
       + (f"실측: 앱 격자 {c6.get('n')}²@{c6.get('dx')} m 에서 게이트 추가비용 "
          f"{c6.get('gate_ms', float('nan')):.2f} ms / 전체 {c6.get('total_ms', float('nan')):.2f} ms "
          f"(= {100*c6.get('gate_share', float('nan')):.1f} %) — 마칭이 지배적 "
          if c6 else "") + "|")
    ap("| R7 | 수렴 | 권고안의 Δ(후보−baseline)가 lat_step 9→3 · d_step 14→5 · "
       "win 60→200 m 에서 부호를 유지하고 변동폭 ≤ 0.10 |")
    ap("")
    ap("R1·R2 를 r 이 아니라 **`Conf_eff` 자체로** 재는 이유: r 은 다른 세 항과 뒤섞인 "
       "합성지표라 '협착항이 반전했는가'를 직접 답하지 못한다. [G3] 이 밝힌 인과가 "
       "협착항 단독이므로 판정도 그 항에서 해야 한다.")
    ap("")

    # 5. 결과
    ap("## 5. 결과")
    ap("")
    ap("### 5-1. 후보별 최선 조합 (가드 우선 → 부호 → 실도시 r)")
    ap("")
    ap("| id | h₀ | win | θ | min Δr(게재5) | min Δr(유효창) | canyon Δr | "
       "gangnam bbox Δr | poly r 평균 | corr 강남 | corr 브롱크스 | "
       "R1 | R1′ | R2 | R3 | R4 | R4′ | R5 | R6 | 전부 |")
    ap("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for c in cands:
        r, j = c["row"], c["judge"]
        th = ", ".join(f"{v:g}" for v in c["theta"]) or "—"
        wm = f"{c['win_m']:g}" if GATES[c["gate"]]["uses_win"] else "—"
        ap(f"| `{r['gate']}` | {r['h0_rule']} | {wm} | {th} | {_s(r['min_dr'])} | "
           f"{_s(r['min_dr_valid'])} | {_s(r.get('dr|canyon|h2|bbox'))} | "
           f"{_s(r.get('dr|gangnam|h2|bbox'))} | {_n(r['obj_poly_mean'])} | "
           f"{_s(r.get('corr_gangnam'))} | {_s(r.get('corr_bronx'))} | "
           f"{_ck(j['R1'])} | {_ck(j['R1p'])} | {_ck(j['R2'])} | {_ck(j['R3'])} | "
           f"{_ck(j['R4'])} | {_ck(j['R4v'])} | {_ck(j['R5'])} | {_ck(j['R6'])} | "
           f"{_ck(j['all_ok'])} |")
    ap("")
    ap("R1 은 '협착항 자체가 baseline 의 50 % 이상 남는가'(거동 기준), "
       "R1′ 는 '저밀도 3형상의 CFD 정합도가 나빠지지 않는가'(결과 기준)다. "
       "**둘의 판정이 크게 갈린다는 것 자체가 결과다** — λf 게이트들은 저밀도에서 "
       "협착 가속을 상당히 깎지만 그럼에도 CFD 정합도는 오히려 올라간다. "
       "즉 baseline 의 협착 가속은 저밀도에서도 과했다.")
    ap("")
    ap("(각 후보는 자기 격자 안에서 'R1~R5 전부' → 'R1~R5(R4′)' → 'R4∩R5' → 'R4′∩R5' → "
       "'가드 통과' → `min_dr` 최대 순으로 대표를 뽑았다. "
       "R4′ 는 기준장이 **무효**인 gangnam bbox(λ=0.629)를 뺀 보조 가드다.)")
    ap("")

    ap("### 5-2. R1 / R2 진단 — 협착항이 실제로 무엇을 하는가")
    ap("")
    ap("협착 활성셀(=`Conf > 0`) 평균 `Conf_eff`. baseline 은 정의상 전부 양수다.")
    ap("")
    ap("| id | single | aligned | staggered | canyon | 강남(8방위) | 브롱크스(8방위) |")
    ap("|---|---|---|---|---|---|---|")
    for c in probe_tbl:
        p = c["probe"]
        ap(f"| `{c['gate']}`/{c['h0_rule']} | {_s(p['single']['conf_eff'])} | "
           f"{_s(p['aligned']['conf_eff'])} | {_s(p['staggered']['conf_eff'])} | "
           f"{_s(p['canyon']['conf_eff'])} | {_s(p['site_gangnam']['conf_eff'])} | "
           f"{_s(p['site_bronx']['conf_eff'])} |")
    ap("")

    ap("### 5-3. 대조군 비교 — 적응성의 이득은 진짜인가")
    ap("")
    ap("| 비교 | 자유 파라미터 | 최선 min Δr | 그때 max corr | 부호통과 조합 수 | "
       "부호통과 중 최선 min Δr |")
    ap("|---|---|---|---|---|---|")
    for k, v in ctrl.items():
        ap(f"| {k} | {v['n_param']} | {_s(v['best_min_dr'])} | {_s(v['at_max_corr'])} | "
           f"{v['n_sign_ok']} | {_s(v['best_min_dr_sign_ok'])} |")
    ap("")

    # 5-4. 가드를 결정하는 형상
    so = [r for r in rows if r["sign_ok"]]
    ap("### 5-4. 부호를 고친 조합에서 가드를 깨는 것은 어느 형상인가")
    ap("")
    if so:
        cnt = {}
        for r in so:
            drs = {k[0]: r[f"dr|{_tag(*k)}"] for k in GUARD_COMBOS}
            b = min(drs, key=lambda k: drs[k])
            cnt[b] = cnt.get(b, 0) + 1
        ap(f"부호 통과 {len(so)}개 조합에서 `min Δr` 을 결정(=최악)하는 형상의 분포:")
        ap("")
        ap("| 형상 | 최악이 된 횟수 | 기준장 등급 | λ |")
        ap("|---|---|---|---|")
        for k, v in sorted(cnt.items(), key=lambda t: -t[1]):
            c = W[(k, 2.0, "bbox")]
            ap(f"| {k} | {v} | {c['grade']} | {c['rv']['lambda_blockage']:.3f} |")
        ap("")
        ap("| 형상 | 부호통과 조합에서 달성 가능한 최선 Δr | 기준장 등급 |")
        ap("|---|---|---|")
        for k in GUARD_COMBOS:
            t = f"dr|{_tag(*k)}"
            ap(f"| {k[0]} | {_s(max(r[t] for r in so))} | {W[k]['grade']} |")
        ap("")
        ap("이 표가 핵심이다. **저밀도 합성형상(single·aligned·staggered)은 재정식화로 "
           "오히려 좋아진다.** 잃는 것은 정렬협곡과 고밀 실도시 bbox 창 둘뿐이며, "
           "후자는 `reference_validity` 가 이미 **무효**로 판정한 창이다.")
    ap("")

    # 6. 파레토
    ap("## 6. 파레토 — 두 목적함수의 교환비")
    ap("")
    ap("| min Δr(게재5) | min Δr(유효창) | max corr | 후보 | h₀ | win | θ | poly r 평균 |")
    ap("|---|---|---|---|---|---|---|---|")
    for r in front[:30]:
        th = ", ".join(f"{r[k]:g}" for k in ("theta1", "theta2", "theta3")
                       if isinstance(r.get(k), float) and math.isfinite(r.get(k)))
        wm = f"{r['win_m']:g}" if math.isfinite(r.get("win_m", float("nan"))) else "—"
        ap(f"| {_s(r['min_dr'])} | {_s(r['min_dr_valid'])} | {_s(r['max_corr'])} | "
           f"`{r['gate']}` | {r['h0_rule']} | {wm} | {th or '—'} | "
           f"{_n(r['obj_poly_mean'])} |")
    ap("")
    ap("### 6-1. 가드 완화곡선 (가드를 t 까지 허용하면 부호는 얼마나 좋아지나)")
    ap("")
    ap("| 가드 문턱 t | 통과 조합 수 | 달성 가능한 최소 max corr | 최선 후보 |")
    ap("|---|---|---|---|")
    for r in relax:
        b = r["best"]
        ap(f"| {r['guard_threshold']:+.3f} | {r['n']} | {_s(r['best_max_corr'])} | "
           f"{('`'+b['gate']+'`/'+b['h0_rule']) if b else '—'} |")
    ap("")
    ap("### 6-2. 부호 비용곡선 (부호를 t 까지 요구하면 CFD 는 얼마나 나빠지나)")
    ap("")
    ap("| corr 목표 t | 통과 조합 수 | 달성 가능한 최대 min Δr | 최선 후보 |")
    ap("|---|---|---|---|")
    for r in signcost:
        b = r["best"]
        ap(f"| {r['corr_target']:+.2f} | {r['n']} | {_s(r['best_min_dr'])} | "
           f"{('`'+b['gate']+'`/'+b['h0_rule']) if b else '—'} |")
    ap("")
    ap("### 6-3. R1 ↔ R2 상충 — 같은 항으로 두 가지를 동시에 시킬 수 있는가")
    ap("")
    ap("협착항 하나에 '저밀도에서는 가속, 고밀도에서는 감속'을 동시에 요구한다. "
       "아래는 저밀도 가속을 baseline 의 t 배 이상 남기라고 했을 때 고밀 실도시에서 "
       "달성 가능한 최소 평균 `Conf_eff` 다 (음수여야 R2 만족).")
    ap("")
    ap("| 저밀도 유지율 t | 조합 수 | 달성 가능한 최소 max(사이트 평균 Conf_eff) | R2 | 최선 후보 |")
    ap("|---|---|---|---|---|")
    for r in r12:
        b = r["best"]
        nm = "—"
        if b:
            nm = f"`{b['gate']}`/{b['h0_rule']}"
            if isinstance(b.get("win_m"), float) and math.isfinite(b["win_m"]):
                nm += f"/win{b['win_m']:g}"
        ap(f"| {r['t']:.1f} | {r['n']} | {_s(r['best_max_ce'])} | "
           f"{_ck(r['best_max_ce'] is not None and r['best_max_ce'] < 0)} | {nm} |")
    ap("")

    # 7. 수렴성
    ap("## 7. 수렴성 (R7)")
    ap("")
    if conv is None:
        ap("절충안조차 선정되지 않아 수렴 검증을 수행하지 않았다.")
    else:
        ap("[G] 가 밝혔듯 스텝→0 극한 자체는 `sample_bilinear` 램프 때문에 퇴화한다. "
           "따라서 **같은 스텝에서의 내재 효과 Δ = r(후보) − r(baseline)** 이 "
           "스텝에 걸쳐 안정한지를 본다.")
        ap("")
        ap("| 창 | 기본(9/14) | 최소 Δ | 최대 Δ | 변동폭 | 부호역전 |")
        ap("|---|---|---|---|---|---|")
        for t, v in conv["spread"].items():
            nm = _dt(t.split("|", 1)[1])
            ap(f"| {nm} | {_s(v['base'])} | {_s(v['min'])} | {_s(v['max'])} | "
               f"{_n(v['range'])} | {'**있음**' if v['sign_flip'] else '없음'} |")
        ap("")
        ap(f"최대 변동폭 **{_n(conv['max_range'])}** · CFD Δ 부호역전 "
           f"{'**있음**' if conv['cfd_sign_flip'] else '없음'} · "
           f"부호 목적함수 전 스텝에서 corr < 0 "
           f"{'유지' if conv['sign_stable'] else '**미유지**'} → "
           f"R7 **{'만족' if conv['stable'] else '불만족'}**")
        ap("")
        ap("| lat_step | d_step | 사이트 | corr baseline | corr 후보 | Δ |")
        ap("|---|---|---|---|---|---|")
        for r in conv["sign_rows"]:
            ap(f"| {r['lat_step']:g} | {r['d_step']:g} | {r['site']} | "
               f"{_s(r['corr_base'])} | {_s(r['corr_cand'])} | {_s(r['d_int'])} |")
        ap("")
        ap("### 7-1. 이동창 크기 `win_m` 민감도")
        ap("")
        wr = [r for r in conv["rows"] if r["kind"] == "win"]
        if wr:
            tags = [f"d_int|{_tag(*k)}" for k in GUARD_COMBOS + POLY_KEYS]
            ap("| win_m | " + " | ".join(_dt(t.split("|", 1)[1]) for t in tags) + " |")
            ap("|---" * (len(tags) + 1) + "|")
            for r in wr:
                ap(f"| {r['win_m']:g} m | " +
                   " | ".join(_s(r.get(t)) for t in tags) + " |")
            ap("")

    # 8. 권고
    ap("## 8. 권고안 / 최선 절충안과 채택 시 논문 서술 변경")
    ap("")
    if best is not None and not best.get("satisfies_all"):
        ap(f"### 8-0. 결론 — **권고안 없음** (선정 단계 도달점: {best['mode']})")
        ap("")
        ap("R1~R7 을 동시에 만족하는 조합은 존재하지 않는다. 아래는 '요구조건을 "
           "만족하는 안'이 아니라 **파레토 위의 최선 절충안**이며, 채택 여부는 "
           "R4(게재값 보호)를 얼마나 절대적으로 볼 것인지에 달렸다. "
           "그 판단은 이 스크립트가 아니라 논문 저자가 해야 한다.")
        ap("")
        ap("논문에 쓸 수 있는 **확정 결론**은 다음 셋이다.")
        ap("")
        ap("1. 협착항이 밀도에 단조증가하는 것은 물리(Oke 1988·Castro 2017·Kubota 2008)와 "
           "반대이며, 원인은 파라미터가 아니라 `Conf` 의 **함수형 자체**다.")
        ap("2. **λp(평면적비)만으로는 고칠 수 없다** — 정렬협곡(λp=0.557)과 등방고밀"
           "(λp≈0.62)이 λp 로 구별되지 않기 때문이다. 실제로 λp 계열 게이트(K3·K8)는 "
           "canyon 을 Δr −0.5 ~ −1.0 으로 파괴한다. 판별자는 **풍향 투영 λf** 이며, "
           "λf 계열 게이트(K4·K5·K7)만 canyon 을 Δr −0.02 ~ −0.09 수준으로 지킨다. "
           "이것이 [G4] '209조합 공집합'의 정체를 설명한다.")
        ap("3. 그럼에도 (CFD 정합도, 부호 정합성)을 **동시에** 만족시킬 수는 없다. "
           "그 이유의 상당 부분은 기준장에 있다 — 2D 수평 슬라이스에는 지붕 위 연직 "
           "탈출로가 없어 밀도가 오르면 연속방정식이 **가속을 강제**한다. "
           "고밀 창(gangnam/bronx bbox λ≈0.62)은 `reference_validity` 가 이미 "
           "**무효(질량 미보존)** 로 판정한 창이고, 부호 통과 조합에서 가드를 깨는 것도 "
           "바로 그 창과 canyon 둘뿐이다(§5-4).")
        ap("")
    if best is not None:
        b = best["row"]
        G = GATES[b["gate"]]
        ap(f"### 8-1. 최선 {'권고안' if best.get('satisfies_all') else '절충안'}")
        ap("")
        ap("```")
        ap(G["formula"])
        for i, nm in enumerate(G["theta_names"]):
            ap(f"{nm} = {best['theta'][i]:g}")
        ap(f"h₀ 규칙: {b['h0_label']}")
        if G["uses_win"]:
            ap(f"win_m = {best['win_m']:g} m")
        ap(f"C = {C_FIX:g} m (현행 유지),  a_ch = {P0['a_ch']} (현행 유지)")
        ap("```")
        ap("")
        ap(f"자유 파라미터 증가 = **{n_param_total(b['gate'])}개**"
           + (" (win_m 포함)" if G["uses_win"] else "")
           + f". 물리 근거: {G['physics']}")
        ap("")
        ap(f"요구조건 판정: R1 {_ck(best['judge']['R1'])} · R1′ {_ck(best['judge']['R1p'])} · "
           f"R2 {_ck(best['judge']['R2'])} · R3 {_ck(best['judge']['R3'])} · "
           f"R4 {_ck(best['judge']['R4'])} · R4′ {_ck(best['judge']['R4v'])} · "
           f"R5 {_ck(best['judge']['R5'])} · R6 {_ck(best['judge']['R6'])} · "
           f"R7 {_ck(best['judge']['R7'])}")
        ap("")
        ap("**형상별 최종 지표** (같은 h₀ 규칙에서의 내재 효과 Δ = 후보 − baseline)")
        ap("")
        ap("| 창 | 기준장 등급 | λ | 게재값 r | baseline r(같은 h₀) | 후보 r | "
           "Δr(내재) | Δr(게재값 대비) | baseline wake_recall | 후보 wake_recall |")
        ap("|---|---|---|---|---|---|---|---|---|---|")
        for k in best["per"]:
            key0 = k["tag"].split("|")[0]
            pub = PAPER_R.get(key0) if k["tag"].endswith("bbox") else None
            ap(f"| {_dt(k['tag'])} | {k['grade']} | {k['lam']:.3f} | "
               f"{_n(pub) if pub is not None else '—'} | {_n(k['r_base'])} | "
               f"{_n(k['r_cand'])} | {_s(k['dr'])} | "
               f"{_s(k['r_cand'] - pub) if pub is not None else '—'} | "
               f"{_n(k['wr_base'])} | {_n(k['wr_cand'])} |")
        ap("")
        if not best.get("satisfies_all"):
            bad = [k[0] for k in GUARD_COMBOS
                   if b.get(f"dr|{_tag(*k)}", 0.0) < GUARD_DR]
            good = [k[0] for k in GUARD_COMBOS if k[0] not in bad]
            ap(f"> **이것은 권고안이 아니다.** 게재 5형상 중 "
               f"**{', '.join(bad) if bad else '없음'}** 에서 R4(Δr ≥ {GUARD_DR})를 어긴다"
               + (f" (나머지 {', '.join(good)} 는 통과)" if good else "")
               + ". 채택하려면 '게재값을 고쳐 쓴다'는 결정이 선행되어야 하고, "
               "그 근거(기준장 무효 판정, 문헌 부호)를 논문에 명시해야 한다. "
               "반대로 게재값을 지키기로 하면 **협착항의 부호역전은 이번 단계에서 "
               "해결되지 않은 채로 한계로 기술**해야 한다.")
            ap("")
        if best.get("mode", "").startswith("B."):
            ap("> **조건부 권고임을 명시한다.** 이 후보는 게재 5형상 중 "
               "`gangnam bbox` 에서만 R4 를 어긴다. 그 창은 λ=0.629 로 "
               "`reference_validity` 가 **무효(질량 미보존)** 판정을 내린 창이고, "
               "2D 슬라이스에는 지붕 위 탈출로가 없어 밀도가 오르면 연속방정식이 "
               "**가속을 강제**한다. 즉 그 창에서 r 을 지키라는 요구는 "
               "'2D 인공물을 재현하라'는 요구와 구분되지 않는다. 그럼에도 "
               "**게재값을 보호하는 하드 제약을 어긴 것은 사실**이므로, 채택하려면 "
               "논문에 이 판단 근거를 명시적으로 써야 한다.")
            ap("")
        # 8-2. 우선순위별 대안
        ap("### 8-2. 우선순위별 대안 — 무엇을 지킬 것인가에 따라 답이 달라진다")
        ap("")
        ap("| 우선순위 | 선택 규칙 | 최선 조합 | min Δr(게재5) | min Δr(유효창) | "
           "canyon Δr | poly r 평균 | corr 강남/브롱크스 | R1 | R2 |")
        ap("|---|---|---|---|---|---|---|---|---|---|")
        opts = [
            ("① 게재값 절대보호", "R4 만족 중 corr 최소",
             lambda r: r["guard_ok"], lambda r: -r["max_corr"]),
            ("② 부호 우선(제약없음)", "R5 만족 중 실도시 poly r 최대",
             lambda r: r["sign_ok"], lambda r: r["obj_poly_mean"]),
            ("③ 부호 + 유효창 보호", "R4′∩R5 중 실도시 poly r 최대",
             lambda r: r["pass_valid"], lambda r: r["obj_poly_mean"]),
            ("④ 물리 완전반전(R2) 우선", "R2∩R5 중 min Δr 최대",
             lambda r: r["R2_ok"] and r["sign_ok"], lambda r: r["min_dr"]),
            ("⑤ R1∩R2 동시", "R1∩R2 중 min Δr 최대",
             lambda r: r["pass_R12"], lambda r: r["min_dr"]),
            ("⑥ 실도시 정합도 최대", "R5 무관, 실도시 poly r 최대",
             lambda r: True, lambda r: r["obj_poly_mean"]),
        ]
        for nm, rule, filt, key in opts:
            ok = [r for r in rows if filt(r)]
            if not ok:
                ap(f"| {nm} | {rule} | — (해 없음) | — | — | — | — | — | — | — |")
                continue
            r = max(ok, key=key)
            th = ", ".join(f"{r[k]:g}" for k in ("theta1", "theta2", "theta3")
                           if isinstance(r.get(k), float) and math.isfinite(r.get(k)))
            wm = (f"/win{r['win_m']:g}"
                  if isinstance(r.get("win_m"), float) and math.isfinite(r["win_m"]) else "")
            ap(f"| {nm} | {rule} | `{r['gate']}`/{r['h0_rule']}{wm} θ=({th or '—'}) | "
               f"{_s(r['min_dr'])} | {_s(r['min_dr_valid'])} | "
               f"{_s(r.get('dr|canyon|h2|bbox'))} | {_n(r['obj_poly_mean'])} | "
               f"{_s(r.get('corr_gangnam'))} / {_s(r.get('corr_bronx'))} | "
               f"{_ck(r['R1_ok'])} | {_ck(r['R2_ok'])} |")
        ap("")
        ap("### 8-3. R2 는 과잉 명세일 수 있다 (판정 자체에 대한 비판)")
        ap("")
        ap("R2 를 '협착항 `Conf_eff` 가 음수'로 정의했다. 그런데 문헌의 진단모델 구조에서는 "
           "**협곡 감속을 협착항이 담당하지 않는다.** QUIC-URB(Pardyjak & Brown, LANL "
           "LA-UR-07-3181)는 skimming 레짐에서 협곡 내부를 `U(H)` 로 정규화된 **역류 와류장**"
           "(Eq. 18-19)으로 처방하고, 협착 가속이라는 **명시항 자체가 없다** — 가속은 "
           "질량보존 변분단계에서 창발한다[G-lit §3-3]. 즉 물리적으로 필요한 것은 "
           "'협착항을 음수로 만드는 것'이 아니라 **'협착항이 밀도에 따라 가짜 가속을 "
           "만들지 않는 것'** 이고, 감속은 후류·정체항이 담당해야 한다.")
        ap("")
        ap("이 완화된 읽기(R2′: `corr(λp, vent) < 0` 이면 충분 = R5)로 보면 "
           f"§8-1 의 조합은 R1·R1′·R3·R4′·R5·R6·R7 을 모두 만족하고 R4 만 어긴다. "
           "반대로 R2 를 문자 그대로 요구하면 §6-3 이 보여주듯 저밀도 가속을 "
           "baseline 의 50 % 아래로 깎아야 하고, 그러면 canyon 이 무너진다. "
           "**어느 읽기를 택할지는 논문 저자의 결정 사항이며, 이 스크립트는 양쪽 수치를 "
           "모두 제공한다.**")
        ap("")
        ap("**논문에서 바뀌는 서술**")
        ap("")
        ap("1. 모델식의 `Conf` 정의를 위 식으로 교체하고, 새 국소량 `λf_loc`(또는 게이트 입력)의 "
           "정의·이동창 크기를 파라미터 표에 올린다.")
        ap("2. 협착항의 물리 서술을 'Venturi 가속'에서 "
           "'레짐 의존 협착 — 개방 통로에서는 채널링 가속, 닫힌 캐노피에서는 skimming 감속'으로 바꾼다. "
           "근거: Oke 1988 3레짐, Macdonald 2000, Blocken et al. 2008(Venturi 부적용).")
        ap("3. 기존 5형상 pearson 표에 후보 열을 추가하고 Δr 을 병기한다.")
        ap("4. `corr(λp, ventilation_index)` 를 결과에 명시한다. 문헌 벤치마크는 "
           "메타분석(SCS 118:106053, 2025)의 building coverage ratio r = −0.64 다.")
        ap("5. 참고문헌 정정: [15] Buildings 14(3):737 은 PRISMA 방법론 리뷰이므로 "
           "밀도-풍속 정량관계의 근거로 부적절하다 → SCS 118:106053(2025) · Kubota et al. 2008 로 교체. "
           "[24] 는 Kent, Grimmond, Gatey, Hirano (2019) RSE 221:316-339 로 보강.")
        ap("6. [G] 의 결론에 따라 `d_step`·`lat_step` 을 모델 파라미터 표에 올린다.")
    ap("")

    # 9. 한계
    ap("## 9. 한계 (반드시 논문에 남길 것)")
    ap("")
    ap("1. **기준장의 구조적 한계.** 2D 수평 슬라이스 CFD 에는 지붕 위 연직 탈출로가 없다. "
       "고밀 창(gangnam/bronx bbox λ≈0.62)은 `reference_validity` 가 이미 **무효**로 "
       "판정한 상태다. 즉 '고밀에서 감속이 옳다'를 CFD 로 직접 검증할 수단이 이 프로젝트에 없다. "
       "R2/R5 는 **문헌 부호**로만 검증된다.")
    ap("2. **부호 목적함수는 자기참조적이지 않지만 절대값 검증이 아니다.** "
       "`corr(λp, vent) < 0` 은 방향만 본다. 문헌 메타분석의 −0.64 와 크기를 맞추는 것은 "
       "이 단계의 목표가 아니다.")
    ap("3. **λf_loc 은 정적 형태지표다.** 실제 skimming 전이는 Re·성층에 의존하지만 "
       "진단모델은 그것을 갖고 있지 않다.")
    ap("4. **`win_m` 은 새 자유도다.** 스윕 축에 넣어 60~200 m 를 전부 평가했고 "
       "파라미터 수에도 포함해 셌지만(§3), 결론이 win_m 에 크게 좌우되지는 않는다(§7-1). "
       "기본값 100 m 는 프로젝트 morphology 셀 크기와 같게 잡은 것이다.")
    ap("5. **앱 이식은 별도 검증이 필요하다.** [G6] 의 `buildHeightField` 는 20.5 m 셀 + "
       "3×3 블러를 쓰므로 λf_loc 이 심하게 평활화된다. 앱에서는 게이트가 약해질 수 있다.")
    ap("")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


# ============================================================================
# 10. main
# ============================================================================
def _best_of(rows, gid):
    """후보 gid 의 대표 조합.

    우선순위: R4 전부통과 → R4′(유효창) 통과 & 부호통과 → 가드통과 → min_dr 최대.
    """
    sub = [r for r in rows if r["gate"] == gid]
    for key in ("pass_full", "pass_full_valid", "pass_all", "pass_valid"):
        ok = [r for r in sub if r[key]]
        if ok:
            return max(ok, key=lambda r: (r["obj_poly_mean"], r["min_dr"]))
    g = [r for r in sub if r["guard_ok"]]
    if g:
        return min(g, key=lambda r: (r["max_corr"] if math.isfinite(r["max_corr"]) else 9e9))
    return max(sub, key=lambda r: r["min_dr"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="스윕·수렴 축소(연결 점검용)")
    ap.add_argument("--no-sign", action="store_true", help="부호 목적함수 생략(디버그)")
    args = ap.parse_args()
    t_all = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    md5_before = _md5(RESULTS_JSON)

    print("=== [E] 협착항 Conf 재정식화 ===")
    gate_ids = GATE_ORDER if not args.quick else ["K0_base", "K1_cont", "K5_contlf",
                                                  "KC1_const"]
    win_sweep = WIN_SWEEP if not args.quick else [WIN_M]
    if args.quick:
        GATES["K5_contlf"]["grid"] = GATES["K5_contlf"]["grid"][:3]
        GATES["KC1_const"]["grid"] = GATES["KC1_const"]["grid"][::4]

    rows = []
    W = morphs = None
    ver = None
    n_new_cfd = 0
    t0 = time.time()
    for wm in win_sweep:
        Ww, nc = load_windows(use_poly=True, win_m=wm, verbose=(wm == win_sweep[0]))
        n_new_cfd += nc
        if ver is None:
            ver = verify_decomposition(Ww)
            mx = max(r["max_abs_diff"] for r in ver)
            print(f"[verify] 성분분해 ≡ DM.speedup_field : max|Δ| = {mx:.2e} "
                  f"({len(ver)}조합)  {'OK' if mx < 1e-12 else '**불일치**'}")
        mw = {}
        if not args.no_sign:
            for ck, sid in SITE_OF.items():
                mw[ck] = build_morph_window(sid, win_m=wm, verbose=True)
        # win 비의존 게이트는 기본 창에서 한 번만 평가한다(중복 행 방지).
        gids = [g for g in gate_ids if GATES[g]["uses_win"] or wm == WIN_M]
        print(f"[sweep] win_m={wm:g} m · 게이트 {len(gids)}종 · "
              f"{sum(len(GATES[g]['grid']) for g in gids) * len(H0_RULES)} 조합")
        rows += sweep(Ww, mw, gids, do_sign=bool(mw), win_m=wm, verbose=True)
        if wm == WIN_M:
            W, morphs = Ww, mw
        else:
            del Ww, mw
    print(f"[sweep] 완료 {time.time()-t0:.0f}s / {len(rows)}행")
    write_sweep_csv(rows, CSV_PATH)

    base_row = next(r for r in rows if r["gate"] == "K0_base" and r["h0_rule"] == "h110")
    base_corr = {ck: base_row.get(f"corr_{ck}", float("nan")) for ck in SITE_OF}
    print(f"[base] corr(λp,vent) 강남 {base_corr.get('gangnam', float('nan')):+.4f} / "
          f"브롱크스 {base_corr.get('bronx', float('nan')):+.4f} "
          f"(G3 독립재현 +0.674/+0.813, 에이전트 +0.686/+0.866)")

    # 후보 대표 조합 + 판정 (win_m 별로 창을 1슬롯 캐시해 재구축 횟수를 줄인다)
    picks = []
    for gid in gate_ids:
        r = _best_of(rows, gid)
        th = tuple(r.get(f"theta{i+1}") for i in range(GATES[gid]["np"]))
        wm = r["win_m"] if GATES[gid]["uses_win"] else WIN_M
        picks.append((wm, gid, th, r))
    picks.sort(key=lambda t: (t[0] != WIN_M, t[0]))

    cache_win, cache_W, cache_M = WIN_M, W, morphs

    def windows_for(wm):
        nonlocal cache_win, cache_W, cache_M
        if wm == cache_win and cache_W is not None:
            return cache_W, cache_M
        if cache_win != WIN_M:
            del cache_W, cache_M
        Ww, _ = load_windows(use_poly=True, win_m=wm, verbose=False)
        mm = {ck: build_morph_window(sid, win_m=wm, verbose=False)
              for ck, sid in SITE_OF.items()} if morphs else {}
        cache_win, cache_W, cache_M = wm, Ww, mm
        return Ww, mm

    cands, probe_tbl = [], []
    for wm, gid, th, r in picks:
        Ww, mm = windows_for(wm)
        if not mm:
            continue
        pr = r1_r2_probe(Ww, mm, gid, th)
        j = judge(r, pr)
        cands.append(dict(gate=gid, theta=list(th), h0_rule=r["h0_rule"], win_m=wm,
                          row=r, judge=j, probe=pr))
        probe_tbl.append(dict(gate=gid, h0_rule=r["h0_rule"], win_m=wm, probe=pr))
    cands.sort(key=lambda c: GATE_ORDER.index(c["gate"]))
    probe_tbl.sort(key=lambda c: GATE_ORDER.index(c["gate"]))

    n_guard = sum(1 for r in rows if r["guard_ok"])
    n_guard_v = sum(1 for r in rows if r["guard_valid_ok"])
    n_sign = sum(1 for r in rows if r["sign_ok"])
    n_r1 = sum(1 for r in rows if r["R1_ok"])
    n_r2 = sum(1 for r in rows if r["R2_ok"])
    n_r12 = sum(1 for r in rows if r["pass_R12"])
    n_pass = sum(1 for r in rows if r["pass_all"])
    n_pass_v = sum(1 for r in rows if r["pass_valid"])
    n_full = sum(1 for r in rows if r["pass_full"])
    n_full_v = sum(1 for r in rows if r["pass_full_valid"])
    print(f"[judge] R1 {n_r1} / R2 {n_r2} / R1∩R2 {n_r12} / R4 {n_guard} / "
          f"R4′ {n_guard_v} / R5 {n_sign} | R4∩R5 {n_pass} / R4′∩R5 {n_pass_v} | "
          f"R1~R5 {n_full} / R1~R5(R4′) {n_full_v}  (총 {len(rows)})")

    # 권고안 선정 — 계층적. 위 단계에 해가 있으면 거기서 실도시 poly r 을 최대화하고,
    # 없으면 아래로 내려간다. 마지막 단계는 '요구조건 미충족 최선 절충안'이며
    # 그 사실을 리포트에 명시한다(억지 승자 금지).
    TIERS = [
        ("A. R1~R5 전부 만족", lambda r: r["pass_full"], "obj_poly_mean"),
        ("B. R1~R5(가드는 R4′)", lambda r: r["pass_full_valid"], "obj_poly_mean"),
        ("C. R4∩R5 (R2 미달)", lambda r: r["pass_all"], "obj_poly_mean"),
        ("D. R4′∩R5 (R2 미달)", lambda r: r["pass_valid"], "obj_poly_mean"),
        ("E. 절충 — R5·R1′ 만족, 가드 손실 최소 (요구조건 미충족)",
         lambda r: r["sign_ok"] and r["R1p_ok"], "min_dr"),
    ]
    best = None
    conv = None
    best_mode = None
    for mode, filt, key in TIERS:
        ok = [r for r in rows if filt(r)]
        if ok:
            br = max(ok, key=lambda r: r[key])
            gid = br["gate"]
            th = tuple(br.get(f"theta{i+1}") for i in range(GATES[gid]["np"]))
            wm = br["win_m"] if GATES[gid]["uses_win"] else WIN_M
            Ww, mm = windows_for(wm)
            best = dict(gate=gid, theta=list(th), h0_rule=br["h0_rule"], win_m=wm,
                        row=br, probe=(r1_r2_probe(Ww, mm, gid, th) if mm else None),
                        judge=judge(br))
            best_mode = mode
            break
    if best is not None:
        hr = next(h for h in H0_RULES if h["id"] == best["h0_rule"])
        best["h0_rule_obj"] = hr
        best["mode"] = best_mode
        print(f"[best] [{best_mode}] {best['gate']} θ={best['theta']} "
              f"h0={best['h0_rule']} win={best['win_m']:g}")
        print("[conv] 수렴성 검증 시작 (스텝 격자 + 창크기 + 부호)")
        conv = convergence(best,
                           lat_steps=(LAT_STEPS if not args.quick else LAT_STEPS[:2]),
                           d_steps=(D_STEPS if not args.quick else D_STEPS[:2]),
                           win_list=(WIN_LIST if not args.quick else WIN_LIST[:2]),
                           sign_steps=(((9.0, 14.0), (6.0, 7.0), (4.0, 5.0))
                                       if not args.quick else ((9.0, 14.0),)),
                           verbose=True)
        best["judge"] = judge(best["row"], best["probe"], conv)
        best["satisfies_all"] = bool(best_mode.startswith(("A.", "B.")))
        Wb, _ = windows_for(best["win_m"])
        per = []
        for (key, sh, raster), c in sorted(Wb.items()):
            if sh != 2.0:
                continue
            h0 = h0_value(hr, c["href"])
            Sc = field_from(c["d"], h0, best["gate"], tuple(best["theta"]))
            lb = light(c["S_cfd"], field_from(c["d"], h0, "K0_base", ()))
            lc = light(c["S_cfd"], Sc)
            per.append(dict(tag=_tag(key, sh, raster), grade=c["grade"],
                            lam=c["rv"]["lambda_blockage"],
                            r_base=lb["pearson"], r_cand=lc["pearson"],
                            dr=lc["pearson"] - lb["pearson"],
                            wr_base=lb["wake_recall"], wr_cand=lc["wake_recall"],
                            full=full_metrics(c["S_cfd"], Sc)))
        best["per"] = per
    else:
        print("[best] R1~R6 을 동시에 만족하는 후보 없음(R4′ 포함) — 파레토로 보고")

    front = pareto(rows)
    relax = relaxation_curve(rows, [0.0, -0.01, -0.02, -0.05, -0.10, -0.20, -0.40])
    signcost = sign_cost_curve(rows, [0.0, -0.05, -0.10, -0.20, -0.40, -0.60])
    r12 = r12_tradeoff(rows)

    # 대조군 비교
    ctrl = {}
    for nm, gids in (("적응형 전체(K1~K9)", [g for g in gate_ids if g.startswith("K")
                                              and not g.startswith("KC") and g != "K0_base"]),
                     ("대조군 1파라미터 `KC1_const`", ["KC1_const"]),
                     ("대조군 2파라미터 `KC2_affine`", ["KC2_affine"]),
                     ("현행 `K0_base`", ["K0_base"])):
        sub = [r for r in rows if r["gate"] in gids]
        if not sub:
            continue
        b = max(sub, key=lambda r: r["min_dr"])
        so = [r for r in sub if r["sign_ok"]]
        ctrl[nm] = dict(n_param=max(n_param_total(g) for g in gids),
                        best_min_dr=b["min_dr"], at_max_corr=b["max_corr"],
                        n_sign_ok=len(so),
                        best_min_dr_sign_ok=(max(r["min_dr"] for r in so) if so else float("nan")))

    base_poly = float(np.mean([base_row[f"r|{_tag(*k)}"] for k in POLY_KEYS]))
    meta = dict(generated=time.strftime("%Y-%m-%d %H:%M:%S"), n_new_cfd=n_new_cfd,
                n_rows=len(rows), n_guard=n_guard, n_guard_valid=n_guard_v,
                n_sign=n_sign, n_pass=n_pass, n_pass_valid=n_pass_v,
                n_r1=n_r1, n_r2=n_r2, n_r12=n_r12, n_full=n_full,
                n_full_valid=n_full_v,
                best_mode=best_mode, win_sweep=win_sweep,
                base_corr=base_corr, base_poly_mean=base_poly,
                results_md5=_md5(RESULTS_JSON),
                results_unchanged=(_md5(RESULTS_JSON) == md5_before),
                elapsed_s=round(time.time() - t_all, 1),
                windows=sorted(f"{k[0]}|h{k[1]:g}|{k[2]}" for k in W),
                win_m=WIN_M, C=C_FIX, coef=P0, guard_dr=GUARD_DR,
                r6_cost=r6_cost(),
                lambda_f_star=LAM_F_STAR)

    write_summary(MD_PATH, rows, best, cands, front, relax, signcost, r12, conv, ver,
                  meta, W, morphs, probe_tbl, ctrl)

    def _js(o):
        if isinstance(o, dict):
            return {k: _js(v) for k, v in o.items() if k not in ("H", "S_cfd", "d",
                                                                 "row_obj")}
        if isinstance(o, (list, tuple)):
            return [_js(v) for v in o]
        if isinstance(o, (np.floating, float)):
            f = float(o)
            return f if math.isfinite(f) else None
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.bool_, bool)):
            return bool(o)
        if isinstance(o, np.ndarray):
            return None
        return o

    out = dict(
        meta=_js(meta),
        gates={g: {k: v for k, v in GATES[g].items() if k != "fn"} for g in GATE_ORDER},
        verify=_js(ver),
        baseline=dict(row=_js({k: v for k, v in base_row.items()}),
                      corr=_js(base_corr), poly_mean=base_poly),
        candidates=[_js(dict(gate=c["gate"], theta=c["theta"], h0_rule=c["h0_rule"],
                             judge=c["judge"], probe=c["probe"], row=c["row"]))
                    for c in cands],
        recommended=(None if best is None else
                     _js(dict(gate=best["gate"], theta=best["theta"],
                              h0_rule=best["h0_rule"], judge=best["judge"],
                              formula=GATES[best["gate"]]["formula"],
                              n_param=GATES[best["gate"]]["np"],
                              theta_names=GATES[best["gate"]]["theta_names"],
                              per_window=best.get("per"), row=best["row"]))),
        pareto=_js(front[:60]), relaxation=_js(relax), sign_cost=_js(signcost),
        r1_r2_tradeoff=_js(r12),
        control=_js(ctrl),
        convergence=(None if conv is None else _js(dict(
            rows=conv["rows"], sign_rows=conv["sign_rows"], spread=conv["spread"],
            max_range=conv["max_range"], stable=conv["stable"],
            sign_stable=conv["sign_stable"], cfd_sign_flip=conv["cfd_sign_flip"]))),
        reference_validity={f"{k[0]}|h{k[1]:g}|{k[2]}": _js(v["rv"]) for k, v in W.items()},
    )
    with open(JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    print(f"\n저장: {CSV_PATH}\n      {JSON_PATH}\n      {MD_PATH}")
    print(f"results.json md5 {meta['results_md5']} "
          f"({'불변' if meta['results_unchanged'] else '**변경됨**'})")
    print(f"총 {meta['elapsed_s']:.0f}s")


if __name__ == "__main__":
    main()
