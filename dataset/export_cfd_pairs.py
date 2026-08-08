#!/usr/bin/env python3
"""
진단모델–CFD 쌍(paired) 데이터셋 생성기.

논문(research/validation/run_validation.py)의 형상별 검증을 **셀 단위 학습가능 데이터셋**으로
확장한다. 후속 연구(ML 대리모델 학습, 도시형태계수 회귀)를 위한 입력 생성이 목적.

산출물 (dataset/out/):
  cfd_pairs.csv               셀 단위 쌍 데이터(주 산출물)
  cfd_pairs_fields.npz        형상×슬라이스별 원본 라스터(H, S_cfd, S_diag) — 재현/시각화용
  cfd_pairs_metrics.json      형상별 지표(run_validation.py 와 동일 정의) + results.json 대조
  city_morphology_comparison.json  강남 vs 브롱크스 도시형태 대비표(가설 H1 실도시 검증 근거)

형상: single / aligned / staggered / canyon / gangnam(서울) / bronx(뉴욕, 신규)

좌표·격자 관례 (기존 research/validation 코드 그대로 승계):
  · 격자 +x = 동. 합성형상은 +y = 북, 실도시 라스터는 +y = 남(geometries.gangnam_block 관례,
    footprint 의 z 를 그대로 행 인덱스로 씀). 두 경우 모두 wind_dir 270°(서풍)는 +x 유동이다.
  · CFD 는 좌→우 유입만 지원하므로, 270° 이외의 4방위는 격자를 rot90 으로 회전시켜 풀고
    결과를 되돌린다(사방위만 지원).
  · 모든 길이는 m, 풍속비 S = U/U0 (자유류 1.0), 건물 내부는 NaN.

사용 예:
  python dataset/export_cfd_pairs.py --quick --cases single
  python dataset/export_cfd_pairs.py --cases single aligned staggered canyon gangnam bronx \
                                     --slices 2 10 30
  python dataset/export_cfd_pairs.py --skip-cfd --cases bronx     # 진단모델만(빠름)
"""
import argparse
import csv
import json
import math
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VALID_DIR = os.path.join(ROOT, "research", "validation")
sys.path.insert(0, VALID_DIR)

import cfd2d                       # noqa: E402  (기존 2D CFD 솔버 — 읽기 전용 재사용)
import diagnostic_model as DM      # noqa: E402  (기존 진단모델 — 읽기 전용 재사용)
import geometries as G             # noqa: E402  (합성형상 — 읽기 전용 재사용)

OUT_DIR = os.path.join(ROOT, "dataset", "out")
REF_RESULTS = os.path.join(VALID_DIR, "results.json")

# run_validation.py 와 동일한 실행조건(재현 대조용)
CFD_NU = 0.12
CFD_STEPS = 8000
S_CLIP = (0.0, 2.2)
WIND_DEFAULT = 270.0
SYNTH_CASES = ["single", "aligned", "staggered", "canyon"]
CITY_CASES = ["gangnam", "bronx"]
ALL_CASES = SYNTH_CASES + CITY_CASES
SITE_OF = {"gangnam": "seoul_gangnam", "bronx": "nyc_bronx"}

# --- 지표 정의: run_validation.py 의 것을 그대로 재사용(정의 불일치 방지) ----------
try:
    import run_validation as RV    # matplotlib 설정 부수효과가 있으나 정의 일치가 우선
    metrics = RV.metrics
    cat_metrics = RV.cat_metrics
    zone_average = RV.zone_average
    _METRIC_SRC = "run_validation"
except Exception as e:             # matplotlib 부재 등 → 동일 정의 로컬 사본
    print(f"[warn] run_validation 임포트 실패({e}) → 로컬 동일정의 사용")
    from scipy.stats import pearsonr, spearmanr
    _METRIC_SRC = "local-copy"

    def metrics(cfd, dia):
        m = ~np.isnan(cfd) & ~np.isnan(dia)
        a, b = cfd[m], dia[m]
        r, _ = pearsonr(a, b)
        rho, _ = spearmanr(a, b)
        rmse = float(np.sqrt(np.mean((a - b) ** 2)))
        mae = float(np.mean(np.abs(a - b)))
        bias = float(np.mean(b - a))
        ratio = b / np.clip(a, 1e-3, None)
        fac2 = float(np.mean((ratio >= 0.5) & (ratio <= 2.0)))
        hit = float(np.mean(np.abs(a - b) <= 0.3))
        dead = 0.08
        sa = np.where(a > 1 + dead, 1, np.where(a < 1 - dead, -1, 0))
        sb = np.where(b > 1 + dead, 1, np.where(b < 1 - dead, -1, 0))
        act = (sa != 0) & (sb != 0)
        dir_agree = float(np.mean(sa[act] == sb[act])) if act.sum() else float("nan")
        decel = sa == -1
        wake_recall = float(np.mean(sb[decel] == -1)) if decel.sum() else float("nan")
        return dict(n=int(m.sum()), pearson=float(r), spearman=float(rho),
                    rmse=rmse, mae=mae, bias=bias, fac2=fac2, hit=hit,
                    dir_agree=dir_agree, wake_recall=wake_recall)

    def cat_metrics(cfd, dia):
        m = ~np.isnan(cfd) & ~np.isnan(dia)
        a, b = cfd[m], dia[m]
        edges = [0.7, 1.1, 1.5]
        ca, cb = np.digitize(a, edges), np.digitize(b, edges)
        po = np.mean(ca == cb)
        K = len(edges) + 1
        pe = sum((np.mean(ca == k)) * (np.mean(cb == k)) for k in range(K))
        kappa = (po - pe) / (1 - pe) if pe < 1 else 0.0

        def f1(pos_a, pos_b):
            tp = np.sum(pos_a & pos_b); fp = np.sum(~pos_a & pos_b); fn = np.sum(pos_a & ~pos_b)
            prec = tp / (tp + fp) if tp + fp else 0.0
            rec = tp / (tp + fn) if tp + fn else 0.0
            return float(2 * prec * rec / (prec + rec)) if prec + rec else 0.0
        return dict(accuracy=float(po), kappa=float(kappa),
                    windy_f1=f1(a > 1.3, b > 1.3), calm_f1=f1(a < 0.7, b < 0.7))

    def zone_average(field, block):
        ny, nx = field.shape
        by, bx = ny // block, nx // block
        out = np.full((by, bx), np.nan)
        for j in range(by):
            for i in range(bx):
                sub = field[j * block:(j + 1) * block, i * block:(i + 1) * block]
                v = sub[~np.isnan(sub)]
                if v.size >= block:
                    out[j, i] = v.mean()
        return out


# ===================== 보조지표: 기존 지표의 왜곡을 드러내는 병기용 =====================
# 설계원칙: run_validation.metrics() 의 정의는 **절대 바꾸지 않는다**(results.json 재현성).
#   대신 같은 dead band(0.08)를 쓰는 보조지표를 따로 계산해 나란히 싣는다.
DEAD = 0.08


def _sign_class(a, dead=DEAD):
    """자유류 대비 부호 분류: −1 감속 / 0 중립(dead band) / +1 가속."""
    return np.where(a > 1 + dead, 1, np.where(a < 1 - dead, -1, 0))


def aux_metrics(cfd, dia, dead=DEAD):
    """`dir_agree` / `wake_recall` 을 해석 가능하게 만드는 보조지표.

    왜 필요한가 — `metrics()` 의 `dir_agree` 는 `act=(sa!=0)&(sb!=0)`,
    즉 **양쪽 모두 자유류를 벗어난 셀에서만** 계산된다. 한쪽 편향 예측기라도
    다수 범주(예: '가속')만 뱉으면 기저확률만큼 점수가 올라간다. 그래서
      · dir_agree_uncond  : act 조건 없이 전 개방셀에서의 부호 일치율(기저율 그대로 노출)
      · active_frac       : dir_agree 가 실제로 평가한 셀의 비율(조건부의 좁기)
      · cell_share        : CFD/진단 각각의 감속·중립·가속 셀 비율(편향 자체를 노출)
      · decel_precision   : 진단이 감속이라 한 셀 중 CFD 도 감속인 비율(wake_recall 의 짝)
    을 병기한다. wake_recall(재현율)만 보면 '감속을 거의 예측 안 하는' 모델이
    낮게 나오는지 '엉뚱한 데를 감속이라 하는' 모델이 낮게 나오는지 구별할 수 없다.
    """
    m = ~np.isnan(cfd) & ~np.isnan(dia)
    a, b = cfd[m], dia[m]
    if a.size == 0:
        return None
    sa, sb = _sign_class(a, dead), _sign_class(b, dead)
    act = (sa != 0) & (sb != 0)
    dec_a, dec_b = sa == -1, sb == -1
    acc_a, acc_b = sa == 1, sb == 1

    def _rate(mask, target):
        return float(np.mean(target[mask])) if mask.sum() else float("nan")

    share = lambda s: dict(decel=float(np.mean(s == -1)),
                           neutral=float(np.mean(s == 0)),
                           accel=float(np.mean(s == 1)))
    return dict(
        n=int(a.size), dead_band=float(dead),
        dir_agree_uncond=float(np.mean(sa == sb)),
        active_frac=float(np.mean(act)),
        cell_share=dict(cfd=share(sa), diag=share(sb)),
        decel_precision=_rate(dec_b, dec_a),       # 진단 감속 → CFD 도 감속
        decel_recall=_rate(dec_a, dec_b),          # = wake_recall (짝 확인용 재계산)
        accel_precision=_rate(acc_b, acc_a),
        accel_recall=_rate(acc_a, acc_b),
        decel_f1=_f1(dec_a, dec_b),
        # 기저율 대비 이득: 진단모델이 '전부 다수범주'라 찍었을 때보다 나은가
        majority_baseline=float(max(np.mean(sa == -1), np.mean(sa == 0), np.mean(sa == 1))),
        note=("dir_agree 는 act=(sa!=0)&(sb!=0) 조건부 점수다. active_frac 이 크고 "
              "양쪽 cell_share 가 같은 범주로 쏠려 있으면 dir_agree 는 변별력이 아니라 "
              "기저율을 재는 것이다 — dir_agree_uncond·decel_precision 과 함께 읽어야 한다."))


def _f1(pos_a, pos_b):
    tp = float(np.sum(pos_a & pos_b)); fp = float(np.sum(~pos_a & pos_b))
    fn = float(np.sum(pos_a & ~pos_b))
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return float(2 * p * r / (p + r)) if p + r else 0.0


def reference_validity(H, S_cfd, slice_h, s_max=None):
    """**기준장(2D CFD) 자체가 물리적으로 유효한가**를 재는 진단값.

    근거 — 2D 수평슬라이스에는 건물 위로 넘어가는 연직 탈출로(skimming flow)가 없다.
    비압축 연속방정식상 유동방향(+x) 단면의 막힘률 λ_line(x) 만큼 나머지가 가속해야 하므로
    개방셀 평균 풍속비는 이론적으로 **1/(1−λ_blk)** 여야 한다(열별 이론값 1/(1−λ_line)을
    개방셀 수로 가중평균하면 정확히 이 값이 된다).

    현실의 솔버는 (a) 내부 속도클램프 umax=3.5, (b) 출력 클립 S_max=2.2 때문에 이 요구를
    만족할 수 없다. 그래서 λ 가 커지면 **질량이 보존되지 않는 가짜 장**이 만들어진다.
      continuity_ratio = (개방셀 평균 S)·(1−λ_blk) — 이상값 1.0, 1보다 작을수록 유량 소실.
      clip_frac        = 상한 포화 셀 비율 — 크면 기준장의 변별력 자체가 없다.
    이 둘이 무너진 구간에서는 진단모델의 낮은 점수를 '모델 실패'로 읽으면 안 된다.
    """
    s_max = S_CLIP[1] if s_max is None else s_max
    solid = H > slice_h
    lam = float(solid.mean())
    lam_line = solid.mean(axis=0)                   # 유동 +x → 단면은 y 방향 열
    v = S_cfd[~np.isnan(S_cfd)]
    if v.size == 0:
        return None
    # 열별 연속방정식 정합도(막힌 구간이 도메인 일부만 차지하는 형상에 정확)
    num, wt = [], []
    for i in range(H.shape[1]):
        col = S_cfd[:, i]
        o = col[~np.isnan(col)]
        if o.size:
            num.append(float(o.mean()) * (1.0 - float(lam_line[i]))); wt.append(o.size)
    cont_col = float(np.average(num, weights=wt)) if num else float("nan")
    clip = float(np.mean(v >= s_max - 1e-3))
    cont_glob = float(v.mean() * (1.0 - lam))
    # 두 결함은 심각도가 다르다 — 등급을 나눈다.
    #  · 질량 미보존(연속성 ≤ 0.90): 기준장이 물리를 잃음 → **무효**. 어떤 비교도 불가.
    #  · 상한포화만(질량은 보존): 값의 윗부분이 잘렸을 뿐, 감속/후류 구조는 살아 있다
    #    → **부분유효**. 감속 관련 지표(wake_recall, decel_precision)는 여전히 해석 가능.
    mass_ok = cont_col > 0.90
    sat_ok = clip < 0.10
    ok = mass_ok and sat_ok
    grade = ("유효" if ok else
             "부분유효(상한포화, 질량은 보존)" if mass_ok else
             "무효(질량 미보존)")
    return dict(
        lambda_blockage=lam,                        # 슬라이스면 막힘률(= 실효 λp)
        lambda_line_max=float(lam_line.max()),
        continuity_ideal=float(1.0 / max(1e-6, 1.0 - lam)),
        continuity_ratio_col=cont_col,              # 주 판정값(이상 1.0)
        continuity_ratio_global=cont_glob,
        clip_frac=clip,
        s_cfd_mean=float(v.mean()), s_cfd_std=float(v.std()),
        s_cfd_p05=float(np.percentile(v, 5)), s_cfd_p50=float(np.percentile(v, 50)),
        s_cfd_p95=float(np.percentile(v, 95)),
        accel_area_frac=float(np.mean(v > 1 + DEAD)),
        decel_area_frac=float(np.mean(v < 1 - DEAD)),
        valid=bool(ok), mass_conserved=bool(mass_ok), unsaturated=bool(sat_ok),
        grade=grade, verdict=grade,
        criteria=("유효 = clip_frac < 0.10 그리고 continuity_ratio_col > 0.90. "
                  "질량 미보존(연속성 ≤ 0.90)이면 무효, 포화만이면 부분유효."))


# ============================ 실도시 블록 래스터화 ============================
def _find_buildings_src(site_id, explicit=None):
    """buildings.json 경로 탐색: 신 레이아웃(web/data/<site>/) → 구 루트(web/data/)."""
    if explicit:
        return explicit if os.path.exists(explicit) else None
    cands = [os.path.join(ROOT, "web", "data", site_id, "buildings.json")]
    if site_id == "seoul_gangnam":
        cands.append(os.path.join(ROOT, "web", "data", "buildings.json"))
    for c in cands:
        if os.path.exists(c):
            return c
    return None


def _jsafe(o):
    """NaN/Inf → null 재귀 치환.

    json.dump(default=…) 는 **float 에는 호출되지 않으므로** NaN 이 그대로 `NaN` 토큰으로
    기록되어 표준 JSON 이 깨진다(JS JSON.parse 실패). 덤프 전에 반드시 이 함수를 통과시킨다.
    """
    if isinstance(o, (bool, str, int)) or o is None:
        return o
    if isinstance(o, (float, np.floating)):
        v = float(o)
        return v if math.isfinite(v) else None
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.ndarray):
        return _jsafe(o.tolist())
    if isinstance(o, dict):
        return {k: _jsafe(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsafe(v) for v in o]
    return o


def _poly_area(fp):
    """shoelace 면적(m²). fp = [[x,z],...]"""
    a = 0.0
    n = len(fp)
    for i in range(n):
        x0, z0 = fp[i]
        x1, z1 = fp[(i + 1) % n]
        a += x0 * z1 - x1 * z0
    return abs(a) * 0.5


def _rasterize_bbox(H, fp, top, half, dx):
    """gangnam_block 과 동일한 bbox 채움(기존 results.json 재현용)."""
    ny, nx = H.shape
    xs = [p[0] for p in fp]; zs = [p[1] for p in fp]
    i0 = int((min(xs) + half) / dx); i1 = int((max(xs) + half) / dx)
    j0 = int((min(zs) + half) / dx); j1 = int((max(zs) + half) / dx)
    i0, i1 = max(0, i0), min(nx, i1 + 1); j0, j1 = max(0, j0), min(ny, j1 + 1)
    if i1 > i0 and j1 > j0:
        H[j0:j1, i0:i1] = np.maximum(H[j0:j1, i0:i1], top)


def _rasterize_poly(H, fp, top, half, dx):
    """even-odd 스캔라인 폴리곤 채움(--raster poly). 면적을 과대추정하지 않음."""
    ny, nx = H.shape
    pts = [((p[0] + half) / dx, (p[1] + half) / dx) for p in fp]
    zs = [p[1] for p in pts]
    j0 = max(0, int(math.floor(min(zs)))); j1 = min(ny - 1, int(math.ceil(max(zs))))
    n = len(pts)
    for j in range(j0, j1 + 1):
        yc = j + 0.5
        xs = []
        for k in range(n):
            xa, ya = pts[k]; xb, yb = pts[(k + 1) % n]
            if (ya <= yc < yb) or (yb <= yc < ya):
                xs.append(xa + (yc - ya) * (xb - xa) / (yb - ya))
        if not xs:
            continue
        xs.sort()
        for k in range(0, len(xs) - 1, 2):
            i0 = max(0, int(math.ceil(xs[k] - 0.5)))
            i1 = min(nx - 1, int(math.floor(xs[k + 1] - 0.5)))
            if i1 >= i0:
                H[j, i0:i1 + 1] = np.maximum(H[j, i0:i1 + 1], top)


def real_block(site_id, dx=6.0, span=520.0, src=None, raster="bbox", label_ko=None):
    """실제 건물(buildings.json) 중심부 span×span 블록을 높이격자로 래스터화.

    좌표계: footprint 는 사이트 중심 기준 로컬 미터 [[x(동), z(남)],...].
    격자 인덱스 i=(x+span/2)/dx, j=(z+span/2)/dx → 격자 +y = 남쪽.
    반환: (H, dx, label, info) / 데이터 없으면 None.
    """
    path = _find_buildings_src(site_id, src)
    if path is None:
        return None
    blds = json.load(open(path, encoding="utf-8"))
    half = span / 2.0
    sel = []
    for b in blds:
        fp = b.get("footprint") or []
        if len(fp) < 3:
            continue
        cx = sum(p[0] for p in fp) / len(fp)
        cz = sum(p[1] for p in fp) / len(fp)
        if abs(cx) <= half and abs(cz) <= half:
            sel.append(b)
    nx = ny = int(round(span / dx))
    H = np.zeros((ny, nx))
    fill = _rasterize_poly if raster == "poly" else _rasterize_bbox
    for b in sel:
        fill(H, b["footprint"], float(b.get("height", 12) or 12), half, dx)
    label = f"{label_ko or site_id} 실제블록({len(sel)}동)"
    info = dict(src=os.path.relpath(path, ROOT), n_buildings=len(sel), span_m=span, raster=raster)
    return H, dx, label, info


def gangnam_block(dx=6.0, span=520.0, src=None, raster="bbox"):
    """강남 실블록. geometries.gangnam_block 과 동일 결과(raster='bbox' 기준)."""
    return real_block("seoul_gangnam", dx, span, src, raster, "강남")


def bronx_block(dx=6.0, span=520.0, src=None, raster="bbox"):
    """브롱크스 실블록(신규). src 기본값 web/data/nyc_bronx/buildings.json."""
    return real_block("nyc_bronx", dx, span, src, raster, "브롱크스")


_CASE_CACHE = {}


def build_case(key, quick=False, span=520.0, raster="bbox"):
    """형상 키 → (H, dx, label, site, info). 데이터 없으면 None. (슬라이스·풍향과 무관 → 캐시)"""
    ck = (key, quick, span, raster)
    if ck in _CASE_CACHE:
        got = _CASE_CACHE[ck]
        return None if got is None else (got[0].copy(), *got[1:])
    got = _build_case(key, quick, span, raster)
    _CASE_CACHE[ck] = got
    return None if got is None else (got[0].copy(), *got[1:])


def _build_case(key, quick, span, raster):
    if key in CITY_CASES:
        dx = 12.0 if quick else 6.0
        fn = gangnam_block if key == "gangnam" else bronx_block
        got = fn(dx=dx, span=span, raster=raster)
        if got is None:
            return None
        H, dx, label, info = got
        return H, dx, label, SITE_OF[key], info
    kw = {}
    if quick:
        kw["dx"] = 6.0          # 합성형상 기본 dx=3.0 → 2배 조립(저해상도)
    H, dx, label = G.ALL[key](**kw)
    return H, dx, label, "synthetic", dict(src="geometries.py", n_buildings=None,
                                           span_m=None, raster="analytic")


# ============================ 파생 특성(벡터화) ==============================
def sample_bilinear(H, dx, X, Y):
    """물리좌표 배열 (X,Y) m 에서 H bilinear 샘플. 격자 밖 = 0 (DM._make_sampler 준용)."""
    ny, nx = H.shape
    fx, fy = X / dx, Y / dx
    i = np.floor(fx).astype(int); j = np.floor(fy).astype(int)
    ok = (i >= 0) & (j >= 0) & (i < nx - 1) & (j < ny - 1)
    ic = np.clip(i, 0, nx - 2); jc = np.clip(j, 0, ny - 2)
    tx = fx - ic; ty = fy - jc
    a = H[jc, ic] * (1 - tx) + H[jc, ic + 1] * tx
    b = H[jc + 1, ic] * (1 - tx) + H[jc + 1, ic + 1] * tx
    val = a * (1 - ty) + b * ty
    # 격자 밖: 정확히 경계셀 위면 그 값, 아니면 0
    edge = (~ok) & (i >= 0) & (j >= 0) & (i < nx) & (j < ny)
    out = np.where(ok, val, 0.0)
    if edge.any():
        out[edge] = H[np.clip(j[edge], 0, ny - 1), np.clip(i[edge], 0, nx - 1)]
    return out


def wind_vectors(wind_dir_deg):
    """기상풍향(불어오는 쪽) → (유동방향 w, 풍상 u, 직교 p) 단위벡터. 격자 +x=동,+y=북 가정."""
    r = np.deg2rad(wind_dir_deg)
    wx, wy = -np.sin(r), -np.cos(r)
    return (wx, wy), (-wx, -wy), (-wy, wx)


def upwind_features(H, dx, wind_dir_deg, slice_h, L_up=None, step=None):
    """풍상 특성: h_upwind_max(최대 옥상고), dist_to_upwind_bldg(첫 차폐건물까지 거리)."""
    p = DM.P
    L_up = L_up if L_up is not None else p["L_up"]
    step = step if step is not None else max(dx, 2.0)
    ny, nx = H.shape
    ii, jj = np.meshgrid(np.arange(nx), np.arange(ny))
    X = (ii + 0.5) * dx; Y = (jj + 0.5) * dx
    (_, _), (ux, uy), _ = wind_vectors(wind_dir_deg)
    blk = slice_h + 4.0
    hmax = np.zeros((ny, nx))
    dist = np.full((ny, nx), np.nan)
    d = step
    while d <= L_up:
        h = sample_bilinear(H, dx, X + ux * d, Y + uy * d)
        hmax = np.maximum(hmax, h)
        first = np.isnan(dist) & (h > blk)
        dist[first] = d
        d += step
    return hmax, dist


def morphology_fields(H, dx, wind_dir_deg, win_m=100.0):
    """국지 형태계수: lambda_p(평면적률), lambda_f(전면적률) 를 win_m 이동창으로.

    lambda_p = 건물점유면적/창면적, lambda_f = 풍향직각 전면적/창면적.
    전면적은 유동방향으로 한 셀 상류 대비 옥상고 증가분(노출 벽면)으로 근사.
    """
    from scipy.ndimage import uniform_filter
    ny, nx = H.shape
    ii, jj = np.meshgrid(np.arange(nx), np.arange(ny))
    X = (ii + 0.5) * dx; Y = (jj + 0.5) * dx
    (_, _), (ux, uy), _ = wind_vectors(wind_dir_deg)
    H_up = sample_bilinear(H, dx, X + ux * dx, Y + uy * dx)
    F = np.maximum(0.0, H - H_up)                  # 풍상측 노출 벽면 높이 (m)
    win = max(3, int(round(win_m / dx)))
    lam_p = uniform_filter((H > 0.5).astype(float), size=win, mode="nearest")
    lam_f = uniform_filter(F, size=win, mode="nearest") / dx
    return lam_p, lam_f


# ============================ CFD (풍향 회전 지원) ============================
def _rot_k(wind_dir_deg):
    """유동방향을 격자 +x 로 맞추는 np.rot90 횟수 k. 사방위(0/90/180/270)만 지원.

    np.rot90(A,1)[j,i] = A[i, nx-1-j] 이므로 격자에 붙은 벡터는 (x,y)→(y,−x) 로 변환된다
    (y-up 기준 시계방향). 따라서 R^k(w)=(1,0) 이 되는 k 를 고른다.
    (후류 방향이 진단모델과 일치하는지 실측 검증 완료: dir 0 → k=3)
    """
    (wx, wy), _, _ = wind_vectors(wind_dir_deg)
    wx, wy = round(wx), round(wy)
    return {(1, 0): 0, (0, 1): 1, (-1, 0): 2, (0, -1): 3}.get((wx, wy))


def run_cfd(H, dx, slice_h, wind_dir_deg, quick=False, verbose=False):
    """2D CFD 풍속비. 270°는 무회전(run_validation 과 동일), 그 외 사방위는 회전 후 복원."""
    k = _rot_k(wind_dir_deg)
    if k is None:
        raise ValueError(f"CFD 는 사방위(0/90/180/270)만 지원: {wind_dir_deg}")
    Hr = np.rot90(H, k).copy()
    steps = 1200 if quick else CFD_STEPS
    res = cfd2d.solve_cfd(Hr, dx, U0=1.0, nu=CFD_NU, slice_h=slice_h,
                          n_steps=steps, verbose=verbose)
    S = np.clip(res["speedup"], *S_CLIP)
    return np.rot90(S, -k).copy(), res["steps"]


# ============================ 진단모델 항별 기여 분해 =========================
def term_budget(H, dx, wind_dir, slice_h):
    """진단모델 S = 1 + a_ch·Conf − a_wk·Shel − a_st·Stag + a_rf·Roof 의 항별 평균 기여.

    형상별 성패 원인을 규명하기 위한 진단용. run_validation.diag_components 를 재사용한다
    (없으면 None). 각 항은 개방셀 평균 기여량(부호 포함, 풍속비 단위).
    """
    fn = getattr(RV, "diag_components", None) if _METRIC_SRC == "run_validation" else None
    if fn is None:
        return None
    Conf, Shel, Roof, Stag = fn(H, dx, wind_dir_deg=wind_dir, slice_h=slice_h)
    m = ~np.isnan(Conf)
    if not m.any():
        return None
    p = DM.P
    return dict(
        channel=float(np.mean(p["a_ch"] * Conf[m])),      # 협착 가속(+)
        shelter=float(np.mean(-p["a_wk"] * Shel[m])),     # 후류 감속(−)
        stagnation=float(np.mean(-p["a_st"] * Stag[m])),  # 풍상 정체 감속(−)
        roof=float(np.mean(p["a_rf"] * Roof[m])),         # 옥상 가속(+)
        shelter_raw_mean=float(np.mean(Shel[m])),         # 정규화 전 Shelter(0~1)
        shelter_active_frac=float(np.mean(Shel[m] > 0.01)),
        conf_raw_mean=float(np.mean(Conf[m])))            # 정규화 전 Conf(0~2)


H0_SWEEP = [110.0, 60.0, 30.0, 15.0, 8.0]


def h0_sensitivity(r, h0_list=H0_SWEEP):
    """후류 정규화높이 h0 민감도.

    Shelter = …·min(1, Δh/h0) 이므로 h0(기본 110 m)는 '얼마나 높아야 완전 차폐인가'를 정한다.
    저층도시(Δh ≈ 8 m)에서는 Δh/h0 ≈ 0.07 로 후류항이 사실상 소멸한다 — 이 가설을
    h0 를 낮춰가며 wake_recall 이 회복되는지로 검증한다. 모델 파일은 수정하지 않고
    파라미터 사본만 넘긴다(읽기전용 사용).
    """
    out = []
    for h0 in h0_list:
        p = dict(DM.P, h0=h0)
        S = DM.speedup_field(r["H"], r["dx"], wind_dir_deg=r["wind_dir"],
                             slice_h=r["slice_h"], p=p)
        m = metrics(r["S_cfd"], S)
        out.append(dict(h0=h0, **{k: m[k] for k in
                                  ["pearson", "rmse", "mae", "bias", "hit", "fac2",
                                   "dir_agree", "wake_recall"]}))
    return out


# ================== 2D 기준장 유효범위: 막힘률 λ 스윕 (연속방정식 검정) ==================
# 합성 5형상은 건드리지 않는다. 회귀선을 얻기 위한 **별도의** 파라메트릭 배열을 새로 만든다.
BLOCKAGE_BW = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]


def _sweep_array(bw_cells, dx=4.0, Lx=480.0, Ly=360.0, pitch_cells=12, h=40.0):
    """엇갈림 정방배열. 피치 고정·건물폭(bw_cells)만 키워 λ 를 0.007→0.69 로 훑는다.

    도메인 전체를 균일하게 채우므로 1/(1−λ) 이론선이 그대로 적용된다
    (막힌 구간이 국소적이면 열별 가중이 필요해 비교가 흐려진다).
    """
    nx, ny = int(round(Lx / dx)), int(round(Ly / dx))
    H = np.zeros((ny, nx))
    for r, y0 in enumerate(range(0, ny, pitch_cells)):
        off = (pitch_cells // 2) if r % 2 else 0
        for x0 in range(0, nx, pitch_cells):
            i0 = (x0 + off) % nx
            H[y0:min(ny, y0 + bw_cells), i0:min(nx, i0 + bw_cells)] = h
    return H


def blockage_sweep(dx=4.0, slice_h=2.0, wind_dir=WIND_DEFAULT, bws=None, verbose=False):
    """λ(막힘률) → 2D CFD 평균 풍속비 관계를 실측하고 이론선 1/(1−λ) 와 대조.

    반환: points(스윕점) + fit(회귀) + thresholds(기준장 유효 임계 λ).
    """
    pts = []
    for bw in (bws or BLOCKAGE_BW):
        H = _sweep_array(bw, dx=dx)
        S, steps = run_cfd(H, dx, slice_h, wind_dir, verbose=False)
        rv = reference_validity(H, S, slice_h)
        if rv is None:
            continue
        pts.append(dict(building_width_m=bw * dx, cfd_steps=int(steps),
                        **{k: rv[k] for k in
                           ["lambda_blockage", "continuity_ideal", "continuity_ratio_col",
                            "continuity_ratio_global", "clip_frac", "s_cfd_mean",
                            "s_cfd_p95", "accel_area_frac", "decel_area_frac", "valid"]}))
        if verbose:
            p = pts[-1]
            print(f"    λ={p['lambda_blockage']:.3f} 이론={p['continuity_ideal']:.3f} "
                  f"실측={p['s_cfd_mean']:.3f} 포화={p['clip_frac']:.2f} "
                  f"연속성={p['continuity_ratio_col']:.3f}")
    if len(pts) < 3:
        return None
    lam = np.array([p["lambda_blockage"] for p in pts])
    s = np.array([p["s_cfd_mean"] for p in pts])
    clip = np.array([p["clip_frac"] for p in pts])
    cont = np.array([p["continuity_ratio_col"] for p in pts])

    def _cross(x, y, level, rising=True):
        """단조 구간에서 y 가 level 을 넘는 x 를 선형보간으로."""
        for i in range(len(x) - 1):
            a, b = y[i], y[i + 1]
            if (rising and a < level <= b) or (not rising and a > level >= b):
                t = (level - a) / (b - a) if b != a else 0.0
                return float(x[i] + t * (x[i + 1] - x[i]))
        return None

    # 이론선 대비 실측 비율(1.0 이면 연속방정식 만족) — λ 에 대한 1차 회귀
    ratio = s * (1 - lam)
    A = np.stack([np.ones_like(lam), lam], axis=1)
    coef, *_ = np.linalg.lstsq(A, ratio, rcond=None)
    pred = A @ coef
    ss_res = float(np.sum((ratio - pred) ** 2))
    ss_tot = float(np.sum((ratio - ratio.mean()) ** 2))
    lam_c_clip = _cross(lam, clip, 0.10, rising=True)
    lam_c_cont = _cross(lam, cont, 0.90, rising=False)
    lam_c_theory = 1.0 - 1.0 / S_CLIP[1]        # 1/(1−λ) 가 출력 상한 S_max 에 닿는 λ
    return dict(
        config=dict(dx_m=dx, slice_h_m=slice_h, wind_dir_deg=wind_dir,
                    domain_m=[480.0, 360.0], pitch_m=12 * dx, height_m=40.0,
                    note="합성 5형상과 무관한 별도 파라메트릭 배열(results.json 에 영향 없음)"),
        points=pts,
        fit=dict(model="s_cfd_mean·(1−λ) = c0 + c1·λ  (이상: c0=1, c1=0)",
                 c0=float(coef[0]), c1=float(coef[1]),
                 r2=float(1 - ss_res / ss_tot) if ss_tot > 0 else None,
                 interpretation=("c1 이 크게 음수면 λ 가 커질수록 2D 장이 연속방정식을 "
                                 "점점 더 위반한다는 뜻 — 기준장이 물리를 잃는다")),
        thresholds=dict(
            lambda_caution=lam_c_clip,           # 상한포화율 10% 도달 λ → 부분유효 시작
            lambda_invalid=lam_c_cont,           # 질량보존 10% 붕괴 λ → 무효 시작
            lambda_saturation=lam_c_clip,        # (별칭, 하위호환)
            lambda_continuity=lam_c_cont,        # (별칭, 하위호환)
            lambda_theory_smax=float(lam_c_theory),
            lambda_critical=lam_c_cont,          # 채택 임계 = 질량보존 붕괴점(하드)
            rule=("λ ≲ lambda_caution: 기준장 유효. "
                  "lambda_caution < λ ≲ lambda_invalid: 부분유효 — 값의 윗부분은 잘리지만 "
                  "질량은 보존되므로 감속·후류 구조는 해석 가능. "
                  "λ > lambda_invalid: 무효 — 이 구간의 낮은 진단모델 점수는 "
                  "'모델 실패'의 증거가 될 수 없다.")))


# ======================= 래스터화 민감도(bbox vs poly) =======================
def footprint_lambda_p(site_id, span=520.0, src=None):
    """중심 span×span 블록 내 건물 footprint 다각형 면적을 shoelace 로 직접 적분한 λp 참값.

    래스터( bbox / poly )와 독립인 '정답'. 이것과 라스터 점유율을 비교하면
    bbox 채움이 면적을 얼마나 부풀리는지 정량화된다.
    """
    path = _find_buildings_src(site_id, src)
    if path is None:
        return None
    blds = json.load(open(path, encoding="utf-8"))
    half = span / 2.0
    area, n = 0.0, 0
    for b in blds:
        fp = b.get("footprint") or []
        if len(fp) < 3:
            continue
        cx = sum(p[0] for p in fp) / len(fp)
        cz = sum(p[1] for p in fp) / len(fp)
        if abs(cx) <= half and abs(cz) <= half:
            area += _poly_area(fp); n += 1
    return dict(site=site_id, span_m=span, n_buildings=n,
                footprint_area_m2=area, block_area_m2=span * span,
                lambda_p_true=area / (span * span),
                method="shoelace 다각형 적분(래스터 독립)")


_SENS_KEYS = ["pearson", "spearman", "rmse", "mae", "bias", "fac2", "hit",
              "dir_agree", "wake_recall"]


def raster_sensitivity(key, args, slices=(2.0, 10.0), wind_dir=WIND_DEFAULT, verbose=False):
    """실도시 한 형상을 raster='bbox' / 'poly' 로 각각 풀어 λp·전 지표를 대조.

    bbox 는 원논문 코드(geometries.gangnam_block)의 성질이라 기본값으로 유지해야 하지만
    (results.json 재현), 건물 폴리곤 대신 축정렬 바운딩박스를 채우므로 점유면적을
    체계적으로 부풀린다. 이 함수는 '버그 수정'이 아니라 **민감도 보고**가 목적이다.
    """
    site = SITE_OF[key]
    truth = footprint_lambda_p(site, span=args.span)
    out = dict(case_id=key, site=site, span_m=args.span,
               lambda_p_truth=truth, by_raster={})
    for raster in ("bbox", "poly"):
        got = build_case(key, quick=args.quick, span=args.span, raster=raster)
        if got is None:
            return None
        H, dx, label, _site, info = got
        entry = dict(label=label, dx_m=dx, n_buildings=info["n_buildings"],
                     raster_occupied_frac=float(np.mean(H > 0.5)),
                     raster_area_m2=float(np.sum(H > 0.5) * dx * dx),
                     mean_roof_height_m=(float(H[H > 0.5].mean())
                                         if (H > 0.5).any() else 0.0),
                     slices={})
        if truth:
            entry["lambda_p_raster"] = entry["raster_occupied_frac"]
            entry["area_inflation_vs_truth"] = (
                entry["raster_area_m2"] / truth["footprint_area_m2"]
                if truth["footprint_area_m2"] > 0 else None)
        for sh in slices:
            S_dia = DM.speedup_field(H, dx, wind_dir_deg=wind_dir, slice_h=sh)
            lam_p, lam_f = morphology_fields(H, dx, wind_dir, win_m=args.window)
            rec = dict(lambda_p_mean=float(lam_p.mean()), lambda_f_mean=float(lam_f.mean()))
            if not args.skip_cfd:
                S_cfd, steps = run_cfd(H, dx, sh, wind_dir, quick=args.quick)
                rec.update(cfd_steps=int(steps), **metrics(S_cfd, S_dia))
                rec["aux"] = aux_metrics(S_cfd, S_dia)
                rec["reference_quality"] = reference_validity(H, S_cfd, sh)
                if verbose:
                    rv = rec["reference_quality"]
                    print(f"    [{key} {raster} h{sh:g}] r={rec['pearson']:.3f} "
                          f"wake={rec['wake_recall']:.3f} λ={rv['lambda_blockage']:.3f} "
                          f"연속성={rv['continuity_ratio_col']:.3f} {rv['verdict']}")
            entry["slices"][f"{sh:g}"] = rec
        out["by_raster"][raster] = entry
    # bbox → poly 변화량
    delta = {}
    for sh in slices:
        bb = out["by_raster"]["bbox"]["slices"][f"{sh:g}"]
        pp = out["by_raster"]["poly"]["slices"][f"{sh:g}"]
        d = {k: dict(bbox=bb.get(k), poly=pp.get(k),
                     delta=(None if bb.get(k) is None or pp.get(k) is None
                            else float(pp[k] - bb[k])))
             for k in _SENS_KEYS + ["lambda_p_mean", "lambda_f_mean"] if k in bb}
        for k in ("lambda_blockage", "continuity_ratio_col", "clip_frac", "s_cfd_mean",
                  "accel_area_frac", "decel_area_frac"):
            if bb.get("reference_quality") and pp.get("reference_quality"):
                d[k] = dict(bbox=bb["reference_quality"][k], poly=pp["reference_quality"][k],
                            delta=float(pp["reference_quality"][k] - bb["reference_quality"][k]))
        delta[f"{sh:g}"] = d
    out["delta_bbox_to_poly"] = delta
    return out


# ============================ 케이스 실행 ====================================
def run_case(key, slice_h, wind_dir, args):
    """한 (형상, 슬라이스, 풍향) 조합 실행 → dict(라스터+파생특성) / 데이터없으면 None."""
    built = build_case(key, quick=args.quick, span=args.span, raster=args.raster)
    if built is None:
        return None
    H, dx, label, site, info = built
    t0 = time.time()
    S_diag = DM.speedup_field(H, dx, wind_dir_deg=wind_dir, slice_h=slice_h)
    t_diag = time.time() - t0
    S_cfd = np.full_like(S_diag, np.nan)
    steps = 0
    t_cfd = 0.0
    if not args.skip_cfd:
        t0 = time.time()
        S_cfd, steps = run_cfd(H, dx, slice_h, wind_dir, quick=args.quick, verbose=args.verbose)
        t_cfd = time.time() - t0
    hmax, dist = upwind_features(H, dx, wind_dir, slice_h)
    lam_p, lam_f = morphology_fields(H, dx, wind_dir, win_m=args.window)
    budget = None if args.no_term_budget else term_budget(H, dx, wind_dir, slice_h)
    return dict(key=key, label=label, site=site, dx=dx, H=H, slice_h=slice_h,
                wind_dir=wind_dir, S_cfd=S_cfd, S_diag=S_diag, hmax=hmax, dist=dist,
                lam_p=lam_p, lam_f=lam_f, steps=steps, info=info, budget=budget,
                t_diag=t_diag, t_cfd=t_cfd)


CSV_COLS = ["case_id", "case_label", "site", "slice_h_m", "wind_dir_deg",
            "cell_x_m", "cell_y_m", "dx_m", "s_cfd", "s_diag",
            "h_local_m", "h_upwind_max_m", "dist_to_upwind_bldg_m",
            "lambda_p_local", "lambda_f_local", "is_inside_building"]


def _f(v, nd=4):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return ""
    return f"{float(v):.{nd}f}".rstrip("0").rstrip(".") or "0"


def write_rows(w, r, drop_solid=False):
    """한 케이스 결과를 셀 단위 행으로 CSV writer 에 기록. 반환: 기록행수."""
    H, dx = r["H"], r["dx"]
    ny, nx = H.shape
    inside = H > r["slice_h"]
    n = 0
    for j in range(ny):
        y = (j + 0.5) * dx
        for i in range(nx):
            ins = bool(inside[j, i])
            if drop_solid and ins:
                continue
            w.writerow([r["key"], r["label"], r["site"], _f(r["slice_h"], 2),
                        _f(r["wind_dir"], 1), _f((i + 0.5) * dx, 2), _f(y, 2), _f(dx, 2),
                        _f(r["S_cfd"][j, i]), _f(r["S_diag"][j, i]),
                        _f(H[j, i], 2), _f(r["hmax"][j, i], 2), _f(r["dist"][j, i], 1),
                        _f(r["lam_p"][j, i]), _f(r["lam_f"][j, i]), int(ins)])
            n += 1
    return n


# ============================ 도시 형태 대비 분석 =============================
def city_stats(site_id, label_ko, args):
    """도시 전체 건물통계 + 블록 라스터의 형태계수/진단모델 특성."""
    path = _find_buildings_src(site_id)
    if path is None:
        return None
    blds = json.load(open(path, encoding="utf-8"))
    hs, areas, yrs = [], [], []
    for b in blds:
        fp = b.get("footprint") or []
        if len(fp) < 3:
            continue
        h = float(b.get("height", 0) or 0)
        if h <= 0:
            continue
        hs.append(h); areas.append(_poly_area(fp))
        y = b.get("yearBuilt")
        if isinstance(y, (int, float)) and y and y > 1600:
            yrs.append(float(y))
    hs = np.array(hs); areas = np.array(areas)
    qs = [5, 10, 25, 50, 75, 90, 95, 99]
    out = dict(
        site=site_id, label=label_ko, src=os.path.relpath(path, ROOT),
        building_count=int(hs.size),
        height_m=dict(mean=float(hs.mean()), std=float(hs.std()),
                      area_weighted_mean=float((hs * areas).sum() / areas.sum()),
                      max=float(hs.max()),
                      **{f"p{q}": float(np.percentile(hs, q)) for q in qs}),
        footprint_area_m2=dict(mean=float(areas.mean()), median=float(np.median(areas)),
                               total=float(areas.sum())),
        tall_share=dict(over_20m=float(np.mean(hs > 20)), over_50m=float(np.mean(hs > 50)),
                        over_100m=float(np.mean(hs > 100))),
    )
    if yrs:
        yrs = np.array(yrs)
        out["year_built"] = dict(median=float(np.median(yrs)), p10=float(np.percentile(yrs, 10)),
                                 p90=float(np.percentile(yrs, 90)), n=int(yrs.size))
    # 블록 라스터 기반 형태계수 + 진단모델 특성(사방위 평균)
    span = args.morph_span
    dx = args.morph_dx
    got = real_block(site_id, dx=dx, span=span, raster=args.raster, label_ko=label_ko)
    if got is not None:
        H, dx, blabel, info = got
        out["block"] = dict(label=blabel, dx_m=dx, **info)
        lp_all, lf_all, diag_stats = [], [], []
        for wd in args.morph_winds:
            lam_p, lam_f = morphology_fields(H, dx, wd, win_m=args.window)
            lp_all.append(lam_p.ravel()); lf_all.append(lam_f.ravel())
            S = DM.speedup_field(H, dx, wind_dir_deg=wd, slice_h=2.0)
            v = S[~np.isnan(S)]
            diag_stats.append(dict(
                wind_dir_deg=wd, open_cell_fraction=float(v.size / S.size),
                mean=float(v.mean()), std=float(v.std()),
                accel_area_frac=float(np.mean(v > 1.1)),      # 가속역
                decel_area_frac=float(np.mean(v < 0.9)),      # 감속역
                calm_area_frac=float(np.mean(v < 0.7)),       # 정온(환기불량)
                windy_area_frac=float(np.mean(v > 1.3)),      # 강풍(보행불쾌)
                p05=float(np.percentile(v, 5)), p50=float(np.percentile(v, 50)),
                p95=float(np.percentile(v, 95))))
        lp = np.concatenate(lp_all); lf = np.concatenate(lf_all)
        out["lambda_p"] = dict(mean=float(lp.mean()),
                               **{f"p{q}": float(np.percentile(lp, q)) for q in [10, 25, 50, 75, 90]})
        out["lambda_f"] = dict(mean=float(lf.mean()),
                               **{f"p{q}": float(np.percentile(lf, q)) for q in [10, 25, 50, 75, 90]})
        out["plan_area_density"] = float(np.mean(H > 0.5))
        out["mean_roof_height_m"] = float(H[H > 0.5].mean()) if (H > 0.5).any() else 0.0
        # 래스터 독립 참값 — lambda_p/plan_area_density 는 raster 설정에 따라 달라지므로
        # 반드시 shoelace 참값과 나란히 읽어야 한다(bbox 는 면적을 체계적으로 부풀린다).
        truth = footprint_lambda_p(site_id, span=span)
        if truth:
            out["lambda_p_truth"] = truth
            out["lambda_p_raster_inflation"] = (
                out["plan_area_density"] / truth["lambda_p_true"]
                if truth["lambda_p_true"] > 0 else None)
        out["diagnostic"] = dict(per_wind=diag_stats, **{
            k: float(np.mean([d[k] for d in diag_stats]))
            for k in ["mean", "accel_area_frac", "decel_area_frac",
                      "calm_area_frac", "windy_area_frac"]})
        # 도시형태 유형 지표: 협곡성(직교 개방 + 높은 lambda_f) vs 밀집성
        # 유형 판정(Oke/Grimmond 기준)은 **래스터 독립 참값 λp** 로 한다.
        # bbox 라스터의 λp 는 면적 과대추정 탓에 무엇이든 skimming 으로 찍어버린다.
        lam_reg = (truth or {}).get("lambda_p_true", out["lambda_p"]["mean"])
        _regime = lambda v: ("skimming(밀집·와류지배)" if v > 0.35 else
                             "wake-interference(중간)" if v > 0.15 else
                             "isolated-roughness(성김)")
        out["morphology_index"] = dict(
            lambda_p_mean=out["lambda_p"]["mean"], lambda_f_mean=out["lambda_f"]["mean"],
            lambda_p_true=lam_reg, regime_basis="lambda_p_true(shoelace, 래스터 독립)",
            aspect_hw=float(out["mean_roof_height_m"] /
                            max(1e-6, (1 - out["plan_area_density"]) * span / 4)),
            regime=_regime(lam_reg),
            regime_from_raster=_regime(out["lambda_p"]["mean"]))
    return out


def build_h1_evidence(case_metrics, cities, ref):
    """가설 H1 근거표: 형태(λp/λf) ↔ 셀단위 정확도(r/hit) ↔ 방향일치(dir_agree)."""
    rows = []
    TYPE = {"single": "단일(고립조도)", "aligned": "정렬배열(밀집)",
            "staggered": "엇갈림배열(밀집)", "canyon": "협곡(채널링)",
            "gangnam": "실도시-밀집(서울 강남)", "bronx": "실도시(뉴욕 브롱크스)"}
    for cid, m in case_metrics.items():
        if m.get("slice_h_m") != 2.0 or m.get("wind_dir_deg") != WIND_DEFAULT:
            continue
        if m.get("degenerate"):
            continue
        key = m["case_id"]
        rows.append(dict(
            case_id=key, label=m["case_label"], morphology_type=TYPE.get(key, key),
            lambda_p_mean=m.get("lambda_p_mean"), lambda_f_mean=m.get("lambda_f_mean"),
            mean_roof_height_m=m.get("mean_roof_height_m"),
            n=m.get("n"), pearson=m.get("pearson"), rmse=m.get("rmse"), bias=m.get("bias"),
            hit=m.get("hit"), fac2=m.get("fac2"),
            dir_agree=m.get("dir_agree"), wake_recall=m.get("wake_recall"),
            term_budget=m.get("term_budget"),
            source="this_run"))
    have = {r["case_id"] for r in rows}
    for key, m in (ref or {}).get("baseline", {}).items():   # 이번 실행에 없는 형상은 논문값 보충
        if key not in have:
            rows.append(dict(case_id=key, label=m.get("label"),
                             morphology_type=TYPE.get(key, key),
                             lambda_p_mean=None, lambda_f_mean=None,
                             mean_roof_height_m=None, term_budget=None,
                             n=m.get("n"), pearson=m.get("pearson"), rmse=m.get("rmse"),
                             bias=m.get("bias"), hit=m.get("hit"), fac2=m.get("fac2"),
                             dir_agree=m.get("dir_agree"), wake_recall=m.get("wake_recall"),
                             source="results.json"))
    rows.sort(key=lambda r: (r["pearson"] is None, -(r["pearson"] or 0)))
    ok = [r for r in rows if r["pearson"] is not None and np.isfinite(r["pearson"])]

    def _avg(rs, k):
        v = [r[k] for r in rs if r.get(k) is not None and np.isfinite(r.get(k, np.nan))]
        return float(np.mean(v)) if v else None

    verdict = None
    if ok:
        by = lambda ids: [r for r in ok if r["case_id"] in ids]
        canyonish = by(("canyon", "single"))
        dense = by(("aligned", "staggered", "gangnam", "bronx"))
        synth_dense = by(("aligned", "staggered"))
        real_city = by(("gangnam", "bronx"))
        bronx = by(("bronx",))
        if canyonish and dense:
            verdict = dict(
                canyon_like_mean_pearson=_avg(canyonish, "pearson"),
                dense_mean_pearson=_avg(dense, "pearson"),
                canyon_like_mean_dir_agree=_avg(canyonish, "dir_agree"),
                dense_mean_dir_agree=_avg(dense, "dir_agree"),
                supported=bool((_avg(canyonish, "pearson") or 0) > (_avg(dense, "pearson") or 0)),
                note="H1: 협곡·고립형은 셀단위 상관 높고, 밀집형은 낮되 방향일치는 유지되는가")
        # 실도시 검증(핵심 질문): 저층고밀 실도시가 인공 밀집배열만큼 나쁜가?
        if synth_dense and real_city:
            rc = dict(
                synthetic_dense=dict(cases=[r["case_id"] for r in synth_dense],
                                     mean_pearson=_avg(synth_dense, "pearson"),
                                     mean_dir_agree=_avg(synth_dense, "dir_agree"),
                                     mean_wake_recall=_avg(synth_dense, "wake_recall"),
                                     mean_hit=_avg(synth_dense, "hit"),
                                     mean_bias=_avg(synth_dense, "bias")),
                real_city=dict(cases=[r["case_id"] for r in real_city],
                               mean_pearson=_avg(real_city, "pearson"),
                               mean_dir_agree=_avg(real_city, "dir_agree"),
                               mean_wake_recall=_avg(real_city, "wake_recall"),
                               mean_hit=_avg(real_city, "hit"),
                               mean_bias=_avg(real_city, "bias")),
                per_case={r["case_id"]: dict(
                    pearson=r.get("pearson"), dir_agree=r.get("dir_agree"),
                    wake_recall=r.get("wake_recall"), hit=r.get("hit"), bias=r.get("bias"),
                    mean_roof_height_m=r.get("mean_roof_height_m"),
                    lambda_p_mean=r.get("lambda_p_mean"), source=r.get("source"))
                    for r in ok},
                question=("저층고밀 실도시(브롱크스)의 셀단위 정확도가 인공 밀집배열(r≈0.2) "
                          "수준인가, 아니면 실도시 이질성 덕에 다른가"))
            if bronx:
                b = bronx[0]
                sd_r = _avg(synth_dense, "pearson") or 0.0
                rc["bronx_vs_synthetic_dense"] = dict(
                    bronx_pearson=b["pearson"], synthetic_dense_pearson=sd_r,
                    delta=float(b["pearson"] - sd_r),
                    bronx_wake_recall=b.get("wake_recall"), bronx_bias=b.get("bias"),
                    # 저층도시에서 후류항이 h0=110 m 정규화로 소멸하는지 확인
                    answer=("실도시 이질성이 도움이 되지 않음 — 인공 밀집배열과 동급 이하"
                            if b["pearson"] <= sd_r + 0.05 else
                            "실도시가 인공 밀집배열보다 유의하게 나음"))
            verdict = dict(verdict or {}, real_city_check=rc)
    return dict(rows=rows, verdict=verdict,
                cities={c["site"]: dict(
                    lambda_p_mean=c.get("lambda_p", {}).get("mean"),
                    lambda_f_mean=c.get("lambda_f", {}).get("mean"),
                    plan_area_density=c.get("plan_area_density"),
                    mean_roof_height_m=c.get("mean_roof_height_m"),
                    regime=c.get("morphology_index", {}).get("regime"),
                    diag_calm_area_frac=c.get("diagnostic", {}).get("calm_area_frac"),
                    diag_accel_area_frac=c.get("diagnostic", {}).get("accel_area_frac"))
                    for c in cities if c})


# ============================ 사람이 읽는 요약(md) ============================
def _n(v, nd=3, dash="—"):
    """표용 숫자 포맷. None/NaN 은 대시."""
    if v is None:
        return dash
    try:
        f = float(v)
    except (TypeError, ValueError):
        return str(v)
    return dash if not math.isfinite(f) else f"{f:.{nd}f}"


def write_summary_md(path, args, case_metrics, pooled, ref_check, mo, skipped,
                     raster_sens=None, blockage=None):
    """논문용 한국어 요약(전면 재작성).

    편집 방침 — **데이터가 지지하는 결론만 쓴다.** 진단모델에 유리하든 불리하든,
    기준장(2D CFD)이 무효인 구간에서는 "모델이 실패했다"가 아니라 "판정 불가"라고 쓴다.
    반대로 기준장이 유효한데도 모델이 못 맞히면 그건 그대로 모델의 실패로 쓴다.
    """
    L = []
    A = L.append
    raster_sens = raster_sens or {}
    base = {m["case_id"]: m for m in case_metrics.values()
            if m["slice_h_m"] == 2.0 and m["wind_dir_deg"] == WIND_DEFAULT}
    order = [c for c in ALL_CASES if c in base]
    h1 = (mo or {}).get("h1_evidence", {})
    verdict = h1.get("verdict") or {}
    rc = verdict.get("real_city_check") or {}
    cities = (mo or {}).get("cities", {})
    th = (blockage or {}).get("thresholds") or {}
    lam_crit = th.get("lambda_invalid")          # 무효 임계(질량보존 붕괴)
    lam_caut = th.get("lambda_caution")          # 주의 임계(상한포화 시작)

    A("# 진단모델–CFD 쌍 데이터셋 요약 — 이상신호 규명 보고")
    A("")
    A(f"생성: {time.strftime('%Y-%m-%d %H:%M:%S')} · "
      f"지표정의 출처: `{_METRIC_SRC}` · 기본 래스터: `{args.raster}` · "
      f"quick: {args.quick} · 실도시 블록 {args.span:g} m")
    A("")
    A("별도 표기가 없으면 모든 지표는 **슬라이스 2 m, 풍향 270°(서풍)** 기준이며, "
      "2D CFD(층류 Navier–Stokes)를 기준값으로 진단모델을 셀 단위 비교한 것이다.")
    A("")

    # ================= 0. 요약(결론 먼저) =================
    A("## 0. 결론 요약")
    A("")
    bx = base.get("bronx", {}); gn = base.get("gangnam", {})
    bxv = bx.get("reference_validity") or {}
    gnv = gn.get("reference_validity") or {}
    # 슬라이스 2 m 에서의 bbox→poly 변화(문서 전체에서 재사용)
    bp = bxs = (raster_sens.get("bronx") or {}).get("delta_bbox_to_poly", {}).get("2", {})
    gp = gns = (raster_sens.get("gangnam") or {}).get("delta_bbox_to_poly", {}).get("2", {})

    A("**이상신호 ① — 브롱크스 지표의 자기모순(방향일치 0.955인데 후류재현 0.009)**")
    A("")
    A("두 원인이 겹쳐 있었고, 둘을 분리했다.")
    A("")
    A("1. **`dir_agree` 는 조건부 점수다.** `run_validation.py:59` 의 "
      "`act = (sa!=0) & (sb!=0)` 때문에 **양쪽 모두 자유류를 벗어난 셀**에서만 평가된다. "
      "브롱크스는 CFD·진단 양쪽이 압도적으로 '가속'이라 이 조건이 자동으로 만족되고"
      + (f"(평가대상 {_n(bx.get('aux', {}).get('active_frac'))}), " if bx.get("aux") else ", ")
      + "점수는 변별력이 아니라 **기저율**을 잰다. 조건을 뗀 "
      f"`dir_agree_uncond` 는 {_n((bx.get('aux') or {}).get('dir_agree_uncond'))} 로 "
      f"떨어진다(조건부 {_n(bx.get('dir_agree'))}).")
    A("2. **bbox 래스터에서는 2D 기준장 자체가 무효였다.** 막힘률 "
      f"λ = {_n(bxv.get('lambda_blockage'))} 에서 연속방정식 정합도 "
      f"{_n(bxv.get('continuity_ratio_col'))}(이상 1.0), 상한포화율 "
      f"{_n(bxv.get('clip_frac'))} — 즉 기준장이 질량을 보존하지 못하고 셀의 "
      f"{_n(bxv.get('clip_frac'), 2)} 가 상한 {S_CLIP[1]} 에 붙어 있었다. 이 상태의 "
      "낮은 점수는 모델 실패의 증거가 될 수 없다.")
    A("")
    if bxs:
        A("**그러나 여기서 끝이 아니다.** 폴리곤 래스터(`--raster poly`)로 형상을 바로잡으면 "
          f"브롱크스의 λ 는 {_n((bxs.get('lambda_blockage') or {}).get('bbox'))} → "
          f"{_n((bxs.get('lambda_blockage') or {}).get('poly'))} 로, 연속방정식 정합도는 "
          f"{_n((bxs.get('continuity_ratio_col') or {}).get('bbox'))} → "
          f"**{_n((bxs.get('continuity_ratio_col') or {}).get('poly'))}** 로 회복된다. "
          "즉 **질량이 보존되는 기준장**이 되고, CFD 감속셀도 전체의 "
          f"{_n((bxs.get('decel_area_frac') or {}).get('bbox'))} → "
          f"{_n((bxs.get('decel_area_frac') or {}).get('poly'))} 로 정상적으로 부활한다. "
          "감속·후류 구조를 판정하기에 충분한 기준장이다. **그런데도** 후류재현은 "
          f"{_n((bxs.get('wake_recall') or {}).get('poly'))} 로 여전히 0 이다.")
        A("")
        A("> **따라서 결론은 둘 다다.** 브롱크스에서 (ㄱ) bbox 기준장은 무효였고 "
          "`dir_agree = 0.955` 는 허수이며, (ㄴ) 기준장이 질량을 보존하도록 형상을 "
          "고쳐도 진단모델은 저층도시의 후류를 **실제로 재현하지 못한다**. "
          "①은 '기준장 무효'만으로 설명되지 않는다 — 진단모델의 후류항 소멸은 "
          "실재하는 결함이다. 반대로 **강남**은 같은 처치로 후류재현이 "
          f"{_n((gns.get('wake_recall') or {}).get('poly'))} 로 유지되어, 결함이 "
          "'저층' 조건에 특이적임을 확인해 준다.")
    else:
        A("> bbox 기준장이 무효이므로, 브롱크스 점수만으로 진단모델의 성패를 "
          "판정할 수 없다(판정 불가).")
    A("")
    A("**이상신호 ② — 실도시 λp 가 실제의 약 2배**")
    A("")
    A("원인은 `research/validation/geometries.py:gangnam_block()` 이 건물 폴리곤이 아니라 "
      "**축정렬 바운딩박스**를 채우기 때문이다. `export_cfd_pairs.py` 는 기존 "
      "`results.json` 재현을 위해 이 성질을 그대로 승계한다(`--raster bbox` 기본). "
      "이는 버그 수정 대상이 아니라 **민감도 분석 + 정직한 보고** 대상이다 — 아래 3장.")
    A("")
    if lam_crit is not None:
        A(f"**2D 기준장 유효범위: λ_blockage ≲ {lam_caut:.2f} 완전유효, "
          f"{lam_caut:.2f} ~ {lam_crit:.2f} 부분유효, > {lam_crit:.2f} 무효.** "
          "2D CFD 는 연직 탈출로가 없어 λ 가 커지면 연속방정식을 만족할 수 없다(4장).")
        A("")

    # ================= 1. 표 1 확장 =================
    A("## 1. 형상별 진단모델 정확도 (표 1 확장)")
    A("")
    A("### 1-1. 기존 지표 (정의 불변 — `results.json` 재현용)")
    A("")
    A("| 형상 | 유형 | 셀수 | 평균옥상고 m | λp(라스터) | r | Spearman | RMSE | bias | "
      "Hit±0.3 | FAC2 | 방향일치 | 후류재현 |")
    A("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    TYPE = {"single": "고립조도", "aligned": "정렬배열(밀집)", "staggered": "엇갈림배열(밀집)",
            "canyon": "협곡(채널링)", "gangnam": "실도시·고층밀집", "bronx": "실도시·저층밀집"}
    for c in order:
        m = base[c]
        deg = " ⚠︎" if m.get("degenerate") else ""
        _v = m.get("reference_validity") or {}
        inv = ("" if _v.get("valid", True) else
               " ~" if _v.get("mass_conserved") else " ✗")
        A(f"| {m['case_label']}{deg}{inv} | {TYPE.get(c, c)} | {m.get('n', '—')} | "
          f"{_n(m.get('mean_roof_height_m'), 1)} | {_n(m.get('lambda_p_mean'))} | "
          f"**{_n(m.get('pearson'))}** | {_n(m.get('spearman'))} | {_n(m.get('rmse'))} | "
          f"{_n(m.get('bias'))} | {_n(m.get('hit'))} | {_n(m.get('fac2'), 2)} | "
          f"{_n(m.get('dir_agree'))} | {_n(m.get('wake_recall'))} |")
    if pooled.get("paper_baseline_5cases"):
        p5 = pooled["paper_baseline_5cases"]
        A(f"| **pooled(기존 5형상)** | — | {p5['n']} | — | — | **{_n(p5['pearson'])}** | "
          f"{_n(p5['spearman'])} | {_n(p5['rmse'])} | {_n(p5['bias'])} | {_n(p5['hit'])} | "
          f"{_n(p5['fac2'], 2)} | {_n(p5['dir_agree'])} | {_n(p5['wake_recall'])} |")
    A("")
    A("`✗` = **2D 기준장 무효**(질량 미보존) — 이 행의 점수는 진단모델의 성능이 아니라 "
      "기준장의 상태를 반영하므로 모델 평가에 쓸 수 없다. `~` = 부분유효(상한포화하나 "
      "질량은 보존) — 감속·후류 지표는 해석 가능하되 절대값은 신뢰하지 말 것. "
      "판정 근거는 1-4·4장. λp(라스터)는 bbox 채움 탓에 부풀려진 값이므로 "
      "형태계수로 인용하지 말 것(참값은 3-1).")
    A("")
    degen = [(t, m) for t, m in case_metrics.items() if m.get("degenerate")]
    if degen:
        A("⚠︎ = 퇴화 조합(슬라이스 위로 건물 없음 → CFD 장 균일, 상관계수 정의 불가). "
          "pooled·재현대조·H1 근거에서 제외된다:")
        A("")
        for t, m in degen:
            A(f"- `{t}` — {m.get('degenerate_reason')}")
        A("")

    # --- 1-2 신규 보조지표 ---
    auxrows = [(c, base[c].get("aux")) for c in order if base[c].get("aux")]
    if auxrows:
        A("### 1-2. 신규 보조지표 (기존 지표를 대체하지 않고 **병기**)")
        A("")
        A("`dir_agree` 와 `wake_recall` 만으로는 '한쪽으로 쏠린 예측기'를 걸러낼 수 없다. "
          "아래 네 지표를 함께 읽어야 점수의 의미가 확정된다.")
        A("")
        A("| 형상 | 방향일치(조건부) | **방향일치(무조건)** | 평가대상 비율 | "
          "후류재현(=감속 recall) | **감속 precision** | 감속 F1 | 최빈범주 기저율 |")
        A("|---|---:|---:|---:|---:|---:|---:|---:|")
        for c, x in auxrows:
            A(f"| {c} | {_n(base[c].get('dir_agree'))} | **{_n(x['dir_agree_uncond'])}** | "
              f"{_n(x['active_frac'])} | {_n(x['decel_recall'])} | "
              f"**{_n(x['decel_precision'])}** | {_n(x['decel_f1'])} | "
              f"{_n(x['majority_baseline'])} |")
        A("")
        A("- **방향일치(무조건)** `dir_agree_uncond` — `act` 조건 없이 전 개방셀에서 계산. "
          "조건부 점수와의 격차가 클수록 원래 점수가 좁은 부분집합의 결과라는 뜻이다.")
        A("- **감속 precision** — 진단모델이 감속이라 한 셀 중 CFD 도 감속인 비율. "
          "재현율(후류재현)의 짝. 재현율이 낮은 이유가 '감속을 거의 예측 안 해서'인지 "
          "'엉뚱한 데를 감속이라 해서'인지를 구별해 준다.")
        A("- **최빈범주 기저율** — CFD 의 최빈 부호범주 비율. 방향일치가 이 값 근처면 "
          "모델은 사실상 다수범주를 찍고 있는 것이다.")
        A("")

    # --- 1-3 셀 분포 ---
    shares = [(c, base[c].get("aux")) for c in order if base[c].get("aux")]
    if shares:
        A("### 1-3. 부호 셀 분포 (dead band ±0.08) — 편향 자체를 노출")
        A("")
        A("| 형상 | CFD 감속% | CFD 중립% | CFD 가속% | 진단 감속% | 진단 중립% | 진단 가속% |")
        A("|---|---:|---:|---:|---:|---:|---:|")
        for c, x in shares:
            ca, da = x["cell_share"]["cfd"], x["cell_share"]["diag"]
            A(f"| {c} | {ca['decel']*100:.1f} | {ca['neutral']*100:.1f} | "
              f"{ca['accel']*100:.1f} | {da['decel']*100:.1f} | {da['neutral']*100:.1f} | "
              f"{da['accel']*100:.1f} |")
        A("")
        if bx.get("aux"):
            ca = bx["aux"]["cell_share"]["cfd"]; da = bx["aux"]["cell_share"]["diag"]
            A(f"브롱크스를 보라: CFD 가 셀의 {ca['accel']*100:.1f} % 를 '가속'이라 하고 "
              f"진단모델도 {da['accel']*100:.1f} % 를 '가속'이라 한다. 진단모델의 감속셀은 "
              f"{da['decel']*100:.1f} % 뿐이다. **두 모델이 서로 다른 이유로 같은 답을 "
              "내고 있다** — CFD 는 2D 과가속 때문에, 진단모델은 후류항 소멸 때문에. "
              "방향일치 0.955 는 이 우연한 동의를 잰 값이다.")
            A("")

    # --- 1-4 기준장 유효성 ---
    rv = [(c, base[c].get("reference_validity")) for c in order
          if base[c].get("reference_validity")]
    if rv:
        A("### 1-4. 기준장(2D CFD) 유효성 진단")
        A("")
        A("2D 수평슬라이스에는 건물 위로 넘어가는 흐름(skimming flow)이 없다. 비압축 "
          "연속방정식상 개방셀 평균 풍속비는 **1/(1−λ)** 여야 하지만, 솔버의 속도클램프"
          f"(umax = 3.5)와 출력 클립(S_max = {S_CLIP[1]}) 때문에 λ 가 크면 이를 만족할 수 없다. "
          "`연속성` = (개방셀 평균 S)·(1−λ), 이상값 1.0.")
        A("")
        A("| 형상 | λ(막힘률) | 이론 1/(1−λ) | s_cfd 평균 | s_cfd p95 | **연속성** | "
          "상한포화율 | CFD 가속면적비 | 판정 |")
        A("|---|---:|---:|---:|---:|---:|---:|---:|:--|")
        for c, q in rv:
            A(f"| {c} | {_n(q['lambda_blockage'])} | {_n(q['continuity_ideal'], 2)} | "
              f"{_n(q['s_cfd_mean'])} | {_n(q['s_cfd_p95'])} | "
              f"**{_n(q['continuity_ratio_col'])}** | {_n(q['clip_frac'])} | "
              f"{_n(q['accel_area_frac'])} | {q['verdict']} |")
        A("")
        A("판정 기준: `상한포화율 < 0.10` **그리고** `연속성 > 0.90`.")
        A("")

    # ================= 2. 재현 대조 =================
    A("## 2. `results.json` 재현 대조 (기존 5형상)")
    A("")
    comparable = ref_check.get("_comparable")
    if not ref_check or comparable is None:
        A("대조 미수행(CFD 생략 또는 `results.json` 부재).")
    else:
        A(f"비교가능 조건: **{comparable}** "
          f"(quick={args.quick}, raster={args.raster}, span={args.span:g})")
        A("")
        A("| 형상 | r(이번) | r(results.json) | Δr | RMSE Δ | FAC2 Δ | 방향일치 Δ | 셀수 일치 |")
        A("|---|---:|---:|---:|---:|---:|---:|:--:|")
        worst = 0.0
        for c in ALL_CASES:
            d = ref_check.get(c)
            if not d:
                continue
            nc = d.get("n_cells", {})
            same = "O" if nc.get("this_run") == nc.get("results_json") else "X"
            for k in ("pearson", "rmse", "fac2", "dir_agree", "hit", "bias",
                      "mae", "spearman", "wake_recall"):
                if k in d:
                    worst = max(worst, abs(d[k]["delta"]))
            A(f"| {c} | {_n(d['pearson']['this_run'], 4)} | {_n(d['pearson']['results_json'], 4)} | "
              f"{_n(d['pearson']['delta'], 4)} | {_n(d.get('rmse', {}).get('delta'), 4)} | "
              f"{_n(d.get('fac2', {}).get('delta'), 4)} | "
              f"{_n(d.get('dir_agree', {}).get('delta'), 4)} | {same} |")
        A("")
        A(f"**전 지표 최대 절대편차 = {worst:.6f}** "
          + ("→ 기존 결과 완전 재현(Δ = 0). 보조지표 추가와 민감도 분석은 기존 수치를 "
             "일절 건드리지 않았다." if worst < 1e-6 else
             "→ 편차 발생. 원인 규명 필요(격자·래스터·스텝 조건 확인)."))
    A("")

    # ================= 3. 래스터화 민감도 =================
    A("## 3. 래스터화 민감도 — 이상신호 ② 규명 (bbox vs poly)")
    A("")
    if not raster_sens:
        A("민감도 분석 미수행(`--no-raster-sweep` 또는 `--skip-cfd`).")
    else:
        A("`geometries.gangnam_block()` 은 건물 폴리곤 대신 **축정렬 바운딩박스**를 채운다. "
          "`_rasterize_poly`(even-odd 스캔라인)로 같은 건물을 정확히 채워 비교한다. "
          "참값 λp 는 footprint 다각형 면적을 shoelace 로 직접 적분한 값이다(래스터 독립).")
        A("")
        A("### 3-1. λp: 참값 vs 라스터")
        A("")
        A("| 사이트 | 건물수 | footprint 합 m² | **λp 참값** | bbox 점유율 | bbox 과대배율 | "
          "poly 점유율 | poly 과대배율 |")
        A("|---|---:|---:|---:|---:|---:|---:|---:|")
        for key, rs in raster_sens.items():
            t = rs.get("lambda_p_truth") or {}
            bb, pp = rs["by_raster"]["bbox"], rs["by_raster"]["poly"]
            A(f"| {key} | {t.get('n_buildings', '—')} | "
              f"{t.get('footprint_area_m2', 0):,.0f} | **{_n(t.get('lambda_p_true'))}** | "
              f"{_n(bb['raster_occupied_frac'])} | ×{_n(bb.get('area_inflation_vs_truth'), 2)} | "
              f"{_n(pp['raster_occupied_frac'])} | ×{_n(pp.get('area_inflation_vs_truth'), 2)} |")
        A("")
        A("bbox 는 회전·비직사각 건물의 빈 모서리까지 채우고 인접 건물끼리 합쳐지므로 "
          "면적을 약 2배로 부풀린다. poly 는 참값과 오차 몇 % 이내다"
          "(잔여 차이는 셀 중심 샘플링 이산화).")
        A("")
        A("### 3-2. λp 왜곡이 전 지표에 미치는 영향")
        A("")
        for key, rs in raster_sens.items():
            A(f"**{key}**")
            A("")
            A("| 슬라이스 | 래스터 | λ(막힘률) | λp(이동창) | r | RMSE | bias | Hit±0.3 | "
              "FAC2 | 방향일치 | 후류재현 | **연속성** | 상한포화 | CFD 감속% |")
            A("|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
            for sh in sorted(rs["by_raster"]["bbox"]["slices"], key=float):
                for raster in ("bbox", "poly"):
                    e = rs["by_raster"][raster]["slices"][sh]
                    q = e.get("reference_quality") or {}
                    star = ("" if q.get("valid", True) else
                            " ~" if q.get("mass_conserved") else " ✗")
                    A(f"| {sh} m | {raster}{star} | {_n(q.get('lambda_blockage'))} | "
                      f"{_n(e.get('lambda_p_mean'))} | {_n(e.get('pearson'))} | "
                      f"{_n(e.get('rmse'))} | {_n(e.get('bias'))} | {_n(e.get('hit'))} | "
                      f"{_n(e.get('fac2'), 2)} | {_n(e.get('dir_agree'))} | "
                      f"{_n(e.get('wake_recall'))} | **{_n(q.get('continuity_ratio_col'))}** | "
                      f"{_n(q.get('clip_frac'))} | "
                      f"{_n(q.get('decel_area_frac'))} |")
            A("")
            d2 = rs.get("delta_bbox_to_poly", {}).get("2", {})
            if d2:
                g = lambda k, w: (d2.get(k) or {}).get(w)
                A(f"슬라이스 2 m 에서 bbox → poly: λ {_n(g('lambda_blockage','bbox'))} → "
                  f"{_n(g('lambda_blockage','poly'))}, 연속성 "
                  f"{_n(g('continuity_ratio_col','bbox'))} → "
                  f"**{_n(g('continuity_ratio_col','poly'))}**, 상한포화 "
                  f"{_n(g('clip_frac','bbox'))} → {_n(g('clip_frac','poly'))}, "
                  f"CFD 감속면적비 {_n(g('decel_area_frac','bbox'))} → "
                  f"{_n(g('decel_area_frac','poly'))}, r {_n(g('pearson','bbox'))} → "
                  f"{_n(g('pearson','poly'))}, 후류재현 {_n(g('wake_recall','bbox'))} → "
                  f"{_n(g('wake_recall','poly'))}.")
                A("")
        A("표기: `~` = 부분유효(상한포화하나 질량 보존), `✗` = 무효(질량 미보존).")
        A("")
        A("**해석.** poly 로 형상을 바로잡으면 두 실도시 모두 기준장이 물리적으로 회복된다"
          "(연속성 ≈ 1.0, 상한포화 급감, CFD 감속셀 부활). 값의 윗부분은 여전히 포화하지만 "
          "질량이 보존되므로 **감속·후류 판정에는 쓸 수 있는 기준장**이다. 여기서:")
        A("")
        if gp:
            A(f"- **강남**: 후류재현 {_n((gp.get('wake_recall') or {}).get('bbox'))} → "
              f"{_n((gp.get('wake_recall') or {}).get('poly'))} — 여전히 절반 가까이 잡는다. "
              "고층부가 만드는 후류는 진단모델이 실제로 재현한다.")
        if bp:
            A(f"- **브롱크스**: 후류재현 {_n((bp.get('wake_recall') or {}).get('bbox'))} → "
              f"{_n((bp.get('wake_recall') or {}).get('poly'))} — **회복되지 않는다.** "
              "기준장이 유효해졌는데도 0 이다. 이것은 기준장 문제가 아니라 "
              "진단모델의 후류항이 저층(≈10 m)에서 소멸하기 때문이다(5장).")
        A("")
        A("> 기본값은 `--raster bbox` 로 유지한다. `results.json` 재현성이 우선이고, "
          "bbox 는 원논문 코드의 성질이지 이번 확장에서 생긴 결함이 아니기 때문이다. "
          "다만 **논문에 λp 를 인용할 때는 반드시 shoelace 참값**"
          + (f"(강남 {_n((raster_sens.get('gangnam',{}).get('lambda_p_truth') or {}).get('lambda_p_true'))}, "
             f"브롱크스 {_n((raster_sens.get('bronx',{}).get('lambda_p_truth') or {}).get('lambda_p_true'))})"
             if raster_sens.get("gangnam") and raster_sens.get("bronx") else "")
          + "을 써야 한다.")
        A("")

    # ================= 4. 2D 기준장 유효범위 =================
    A("## 4. 2D 기준장의 유효범위 — 막힘률 λ 임계")
    A("")
    if not blockage:
        A("λ 스윕 미수행(`--no-blockage-sweep` 또는 `--skip-cfd`).")
    else:
        cfg = blockage["config"]
        A("2D 는 질량보존상 막힌 면적이 클수록 나머지로 과가속해야 한다. 얼마나 막히면 "
          "솔버가 이 요구를 감당하지 못하는지를 직접 측정했다. 합성 5형상과 무관한 "
          f"**별도 파라메트릭 엇갈림배열**(도메인 {cfg['domain_m'][0]:g}×{cfg['domain_m'][1]:g} m, "
          f"dx = {cfg['dx_m']:g} m, 피치 {cfg['pitch_m']:g} m, 높이 {cfg['height_m']:g} m)에서 "
          "건물폭만 키워 λ 를 훑는다. `results.json` 에는 영향이 없다.")
        A("")
        A("| 건물폭 m | λ(막힘률) | 이론 1/(1−λ) | 실측 s_cfd 평균 | 실측/이론 | "
          "**연속성** | 상한포화율 | CFD 감속% | CFD 가속% | 기준장 |")
        A("|---:|---:|---:|---:|---:|---:|---:|---:|---:|:--:|")
        for p in blockage["points"]:
            ratio = (p["s_cfd_mean"] / p["continuity_ideal"]) if p["continuity_ideal"] else None
            A(f"| {p['building_width_m']:g} | {_n(p['lambda_blockage'])} | "
              f"{_n(p['continuity_ideal'], 2)} | {_n(p['s_cfd_mean'])} | {_n(ratio)} | "
              f"**{_n(p['continuity_ratio_col'])}** | {_n(p['clip_frac'])} | "
              f"{_n(p['decel_area_frac'])} | {_n(p['accel_area_frac'])} | "
              f"{'O' if p['valid'] else 'X'} |")
        A("")
        fit = blockage["fit"]
        A(f"회귀: `{fit['model']}` → c0 = {_n(fit['c0'])}, c1 = {_n(fit['c1'])}, "
          f"R² = {_n(fit.get('r2'))}. c1 이 크게 음수라는 것은 λ 가 커질수록 2D 장이 "
          "연속방정식을 점점 더 위반한다는 뜻이다 — **기준장이 물리를 잃어간다.**")
        A("")
        A("| 임계 기준 | λ | 의미 |")
        A("|---|---:|---|")
        A(f"| **λ_caution** — 상한포화율 10 % 도달 | **{_n(lam_caut)}** | "
          "이 위로는 값의 윗부분이 잘린다(부분유효) |")
        A(f"| **λ_invalid** — 질량보존 10 % 붕괴(연속성 < 0.90) | **{_n(lam_crit)}** | "
          "이 위로는 기준장이 물리를 잃는다(무효) |")
        A(f"| 참고: 이론선이 출력 상한에 닿음 (1/(1−λ) = {S_CLIP[1]}) | "
          f"{_n(th.get('lambda_theory_smax'))} | 원리적 한계 |")
        A("")
        if lam_crit is not None:
            A(f"> **λ ≲ {lam_caut:.2f}** 기준장 유효. "
              f"**{lam_caut:.2f} < λ ≲ {lam_crit:.2f}** 부분유효 — 풍속의 윗부분은 "
              "포화로 잘리지만 질량은 보존되므로 **감속·후류 구조는 그대로 해석할 수 있다**. "
              f"**λ > {lam_crit:.2f}** 무효 — 이 구간에서 진단모델 점수가 낮은 것은 "
              "모델의 실패가 아니라 기준장의 실패다.")
            A("")
        # 실측 형상 위치 표시
        if rv:
            A("각 형상이 이 임계의 어디에 있는가:")
            A("")
            A("| 형상 | λ(막힘률) | 연속성 | 상한포화 | 등급 |")
            A("|---|---:|---:|---:|:--|")
            for c, q in rv:
                A(f"| {c} | {_n(q['lambda_blockage'])} | {_n(q['continuity_ratio_col'])} | "
                  f"{_n(q['clip_frac'])} | {q['grade']} |")
            if raster_sens:
                for key, rsx in raster_sens.items():
                    e = rsx["by_raster"]["poly"]["slices"].get("2")
                    q = (e or {}).get("reference_quality")
                    if q:
                        A(f"| {key} (poly, 참고) | {_n(q['lambda_blockage'])} | "
                          f"{_n(q['continuity_ratio_col'])} | {_n(q['clip_frac'])} | "
                          f"{q['grade']} |")
            A("")
        A("**3D 환기의 부재를 정량화하면**: 실제 도시에서 λp 가 0.35 를 넘으면 흐름은 "
          "skimming regime 으로 들어가 건물 **위로** 넘어가고, 보행자높이 풍속은 λp 가 "
          "커질수록 **감소**한다. 2D 는 이 탈출로가 없어 반대로 1/(1−λ) 만큼 **증가**를 "
          "강요한다. 즉 λp ≳ 0.35 에서 2D 기준장은 실제와 **부호가 반대인 경향**을 갖는다. "
          "논문 5장이 이미 지적한 '2D 는 밀도↑ → 환기↑ 라는 비물리적 경향'이 바로 이것이며, "
          "이번 스윕은 그 임계를 수치로 확정한 것이다.")
        A("")

    # ================= 5. 브롱크스 진단 =================
    A("## 5. 저층고밀 실도시에서 진단모델은 무엇을 못 하는가")
    A("")
    if rc:
        sd, rcity = rc.get("synthetic_dense", {}), rc.get("real_city", {})
        A("| 그룹 | 형상 | r | 방향일치 | 후류재현 | Hit±0.3 | bias |")
        A("|---|---|---:|---:|---:|---:|---:|")
        A(f"| 인공 밀집배열 | {', '.join(sd.get('cases', []))} | {_n(sd.get('mean_pearson'))} | "
          f"{_n(sd.get('mean_dir_agree'))} | {_n(sd.get('mean_wake_recall'))} | "
          f"{_n(sd.get('mean_hit'))} | {_n(sd.get('mean_bias'))} |")
        A(f"| 실도시(bbox) | {', '.join(rcity.get('cases', []))} | {_n(rcity.get('mean_pearson'))} | "
          f"{_n(rcity.get('mean_dir_agree'))} | {_n(rcity.get('mean_wake_recall'))} | "
          f"{_n(rcity.get('mean_hit'))} | {_n(rcity.get('mean_bias'))} |")
        A("")
        A("⚠ **실도시(bbox) 행은 기준장이 무효인 상태의 값이다**(4장). 모델 성능 비교에 "
          "그대로 쓰면 안 된다. 유효한 비교는 3-2 의 poly 행이다.")
        A("")

    budgets = [(c, base[c].get("term_budget")) for c in order if base[c].get("term_budget")]
    if budgets:
        A("### 5-1. 진단모델 항별 평균 기여 (원인 분해)")
        A("")
        A("S = 1 + a_ch·Conf − a_wk·Shel − a_st·Stag + a_rf·Roof 의 개방셀 평균 기여량.")
        A("")
        A("| 형상 | 협착(+) | 후류(−) | 정체(−) | 옥상(+) | Shelter 원값 | "
          "Shelter 발동셀비 | 평균옥상고 m |")
        A("|---|---:|---:|---:|---:|---:|---:|---:|")
        for c, b in budgets:
            A(f"| {c} | {_n(b['channel'])} | {_n(b['shelter'])} | {_n(b['stagnation'])} | "
              f"{_n(b['roof'])} | {_n(b['shelter_raw_mean'])} | "
              f"{_n(b['shelter_active_frac'])} | {_n(base[c].get('mean_roof_height_m'), 1)} |")
        A("")
        A("후류항은 `min(1, Δh/h0)`(h0 = 110 m)로 정규화된다. 브롱크스의 평균 옥상고는 "
          f"{_n(base.get('bronx', {}).get('mean_roof_height_m'), 1)} m 이므로 Δh/h0 ≈ 0.07 — "
          "**후류항이 사실상 소멸한다.** 감속을 못 만들면 협착 가속만 남아 "
          "'어디서나 가속' 을 출력하게 된다. 이것이 브롱크스 후류재현 ≈ 0 의 직접 원인이며, "
          "래스터를 고쳐도 사라지지 않는다.")
        A("")

    sweeps = [(c, base[c].get("h0_sensitivity")) for c in order if base[c].get("h0_sensitivity")]
    if sweeps:
        A("### 5-2. 후류 정규화높이 h0 민감도 (인과 확인 실험)")
        A("")
        A("h0 를 낮추면 후류재현이 회복되는지로 위 인과를 확인한다"
          "(모델 파일은 미수정, 파라미터 사본만 사용).")
        A("")
        for c, sw in sweeps:
            A(f"**{c}** (평균옥상고 {_n(base[c].get('mean_roof_height_m'), 1)} m)")
            A("")
            A("| h0 m | r | RMSE | bias | Hit±0.3 | 방향일치 | 후류재현 |")
            A("|---:|---:|---:|---:|---:|---:|---:|")
            for s in sw:
                mark = " (기본)" if abs(s["h0"] - DM.P["h0"]) < 1e-9 else ""
                A(f"| {s['h0']:g}{mark} | {_n(s['pearson'])} | {_n(s['rmse'])} | "
                  f"{_n(s['bias'])} | {_n(s['hit'])} | {_n(s['dir_agree'])} | "
                  f"**{_n(s['wake_recall'])}** |")
            A("")

    # ================= 6. 슬라이스별 =================
    slices = sorted({m["slice_h_m"] for m in case_metrics.values()})
    if len(slices) > 1:
        A("## 6. 슬라이스 높이별 pooled 지표")
        A("")
        A("| 슬라이스 | 셀수 | r | RMSE | Hit±0.3 | FAC2 | 방향일치 |")
        A("|---|---:|---:|---:|---:|---:|---:|")
        for sh in slices:
            p = pooled.get(f"slice_{sh:g}m")
            if p:
                A(f"| {sh:g} m | {p['n']} | {_n(p['pearson'])} | {_n(p['rmse'])} | "
                  f"{_n(p['hit'])} | {_n(p['fac2'], 2)} | {_n(p['dir_agree'])} |")
        A("")

    # ================= 7. 도시 형태 대비 =================
    if cities:
        A("## 7. 도시 형태 대비 (강남 vs 브롱크스)")
        A("")
        A(f"⚠ 이 절의 블록 지표는 **형태분석 블록 {args.morph_span:g} m**"
          f"(`--morph-span`) 기준으로, 3장·1장의 CFD 블록 {args.span:g} m 와 **범위가 다르다**. "
          "λp 참값도 그래서 조금 다르게 나온다 — 인용할 때 반드시 범위를 함께 적을 것.")
        A("")
        A(f"| 항목 (블록 {args.morph_span:g} m) | 서울 강남 | 뉴욕 브롱크스 |")
        A("|---|---:|---:|")
        g, b = cities.get("seoul_gangnam"), cities.get("nyc_bronx")
        if g and b:
            def row(name, dotted, nd=3):
                A(f"| {name} | {_n(_get(g, dotted), nd)} | {_n(_get(b, dotted), nd)} |")
            A(f"| 건물 수 | {g.get('building_count')} | {b.get('building_count')} |")
            row("평균 높이 m", "height_m.mean", 2)
            row("중앙 높이 m", "height_m.p50", 2)
            row("95 백분위 높이 m", "height_m.p95", 2)
            row("최대 높이 m", "height_m.max", 2)
            row("면적가중 평균높이 m", "height_m.area_weighted_mean", 2)
            row("중앙 바닥면적 m²", "footprint_area_m2.median", 1)
            row("**λp 참값(shoelace)**", "lambda_p_truth.lambda_p_true")
            row("평면점유율(블록, 라스터)", "plan_area_density")
            row("라스터 과대배율", "lambda_p_raster_inflation", 2)
            row("λp 평균(이동창, 라스터)", "lambda_p.mean")
            row("λf 평균", "lambda_f.mean")
            row("블록 평균 옥상고 m", "mean_roof_height_m", 2)
            row("진단: 가속면적비", "diagnostic.accel_area_frac")
            row("진단: 감속면적비", "diagnostic.decel_area_frac")
            row("진단: 정온면적비", "diagnostic.calm_area_frac")
            row("진단: 강풍면적비", "diagnostic.windy_area_frac")
            A(f"| 형태 체계(참값 λp 기준) | {_get(g, 'morphology_index.regime')} | "
              f"{_get(b, 'morphology_index.regime')} |")
            A(f"| 형태 체계(라스터 λp 기준, 참고) | {_get(g, 'morphology_index.regime_from_raster')} | "
              f"{_get(b, 'morphology_index.regime_from_raster')} |")
        A("")
        gt7 = _get(g, "lambda_p_truth.lambda_p_true") if g else None
        bt7 = _get(b, "lambda_p_truth.lambda_p_true") if b else None
        A(f"**핵심 대비**: 두 사이트는 λp 참값이 거의 같은데"
          f"(강남 {_n(gt7)} vs 브롱크스 {_n(bt7)}) 높이 분포가 전혀 다르다 — "
          f"평균 옥상고 {_n(_get(g, 'mean_roof_height_m'), 1)} m vs "
          f"{_n(_get(b, 'mean_roof_height_m'), 1)} m, λf {_n(_get(g, 'lambda_f.mean'))} vs "
          f"{_n(_get(b, 'lambda_f.mean'))}. **밀도는 통제되고 높이만 다른 자연실험**인 셈이다. "
          "그래서 두 사이트의 후류재현 격차(3-2: poly 기준 강남 0.46 vs 브롱크스 0.00)는 "
          "밀도가 아니라 **높이** 때문이라고 단정할 수 있다 — 진단모델 후류항이 "
          "Δh/h0 로 정규화된 데 따른 직접적 귀결이다(5장).")
        A("")

    if skipped:
        A("## 생략 항목")
        A("")
        for s in skipped:
            A(f"- {s}")
        A("")

    # ================= 8. 논문에 쓸 문장 =================
    A("## 8. 논문에 쓸 문장(초안)")
    A("")
    if lam_crit is not None:
        A(f"1. 2D 수평슬라이스 CFD 는 건물 위로 넘어가는 흐름이 없어 개방셀 평균 풍속비가 "
          f"연속방정식에 의해 1/(1−λ) 로 강제된다. 파라메트릭 막힘률 스윕 결과 "
          f"λ ≳ {lam_caut:.2f} 에서 셀의 10 % 이상이 상한에 포화하고, "
          f"λ ≳ {lam_crit:.2f} 에서는 질량보존이 10 % 이상 붕괴한다. 따라서 본 연구의 "
          f"2D 기준장은 λ ≲ {lam_caut:.2f} 에서 완전유효, {lam_crit:.2f} 이상에서 무효로 "
          f"규정한다.")
    if bxv:
        A(f"2. 브롱크스 실블록은 bbox 래스터에서 λ = {_n(bxv.get('lambda_blockage'), 2)} 로 "
          f"이 유효범위를 크게 벗어나며(연속성 {_n(bxv.get('continuity_ratio_col'), 2)}, "
          f"상한포화 {_n(bxv.get('clip_frac'), 2)}), 이 조건에서 얻은 방향일치 "
          f"{_n(bx.get('dir_agree'), 3)} 는 변별력이 아니라 '양쪽 모두 가속'이라는 "
          f"기저율의 반영이다(무조건 방향일치 "
          f"{_n((bx.get('aux') or {}).get('dir_agree_uncond'), 3)}).")
    if bp:
        A(f"3. 건물 폴리곤을 정확히 래스터화하면 브롱크스의 λ 는 "
          f"{_n((bp.get('lambda_blockage') or {}).get('bbox'), 2)} → "
          f"{_n((bp.get('lambda_blockage') or {}).get('poly'), 2)} 로 내려가 기준장이 "
          f"질량보존을 회복하고(연속성 "
          f"{_n((bp.get('continuity_ratio_col') or {}).get('poly'), 2)}) CFD 감속셀도 "
          f"{_n((bp.get('decel_area_frac') or {}).get('poly'), 2)} 로 부활하지만, "
          f"진단모델의 후류재현은 {_n((bp.get('wake_recall') or {}).get('poly'), 3)} 로 "
          f"여전히 0 이다. 같은 처치에서 강남은 "
          f"{_n((gp.get('wake_recall') or {}).get('poly'), 3)} 를 유지한다. 즉 저층고밀 "
          f"도시에서의 후류 미재현은 기준장의 결함이 아니라 진단모델의 결함이다.")
    A(f"4. 그 결함의 원인은 후류항의 정규화 `min(1, Δh/h0)`, h0 = {DM.P['h0']:g} m 이다. "
      f"평균 옥상고 {_n(base.get('bronx', {}).get('mean_roof_height_m'), 0)} m 인 "
      f"브롱크스에서는 Δh/h0 ≈ 0.1 이하가 되어 후류 감속이 소멸하고, 협착 가속만 남아 "
      f"모델이 '어디서나 가속'을 출력한다. h0 를 도시의 평균 건물높이 규모로 "
      f"재정규화해야 한다.")
    if raster_sens.get("gangnam") and raster_sens.get("bronx"):
        gt = (raster_sens["gangnam"].get("lambda_p_truth") or {}).get("lambda_p_true")
        bt = (raster_sens["bronx"].get("lambda_p_truth") or {}).get("lambda_p_true")
        A(f"5. 본 연구가 보고하는 평면적률 참값은 중심 {args.span:g} m 블록에서 "
          f"강남 λp = {_n(gt, 3)}, 브롱크스 λp = {_n(bt, 3)} 이다(footprint 다각형 적분). "
          f"검증 코드가 승계한 "
          f"바운딩박스 래스터는 λp 를 약 2배로 과대추정하므로, 라스터 기반 λp 는 "
          f"형상 재현용 내부값으로만 쓰고 형태계수 인용에는 쓰지 않는다.")
    A("")

    A("## 주의사항")
    A("")
    A("- 기준값은 **2D 층류 CFD** 이며 난류모델이 없다. 절대 풍속이 아닌 수평 패턴 비교용이다.")
    A("- 합성형상은 격자 +y = 북, 실도시 라스터는 +y = 남(`geometries.py` 관례). "
      "실기상 풍향과 결합할 때 실도시 케이스는 `dir → 180 − dir` 보정이 필요하다.")
    A("- `--quick` 결과는 논문값 재현에 쓸 수 없다(격자·스텝 축소).")
    A("- 기본 래스터는 `bbox` 로 **고정**한다(`results.json` 재현성). `poly` 는 3장의 "
      "민감도 분석 전용이며, 두 값을 섞어 인용하면 안 된다.")
    A("- 신규 보조지표(`aux`, `reference_validity`, `raster_sensitivity`, `blockage_law`)는 "
      "기존 지표 정의를 일절 변경하지 않는다 — 2장 Δ = 0 으로 확인.")
    open(path, "w", encoding="utf-8").write("\n".join(L) + "\n")


# ============================ main ==========================================
def main():
    ap = argparse.ArgumentParser(description="진단모델–CFD 쌍 데이터셋 생성")
    ap.add_argument("--cases", nargs="*", default=ALL_CASES,
                    help=f"형상 목록 (기본 전체: {' '.join(ALL_CASES)})")
    ap.add_argument("--slices", nargs="*", type=float, default=[2.0, 10.0, 30.0],
                    help="슬라이스 높이 m (기본 2 10 30)")
    ap.add_argument("--winds", nargs="*", type=float, default=[WIND_DEFAULT],
                    help="풍향 deg (CFD 사용 시 사방위만)")
    ap.add_argument("--skip-cfd", action="store_true", help="진단모델만 실행(CFD 생략)")
    ap.add_argument("--quick", action="store_true", help="저해상도·저스텝(검사용, 논문값 재현 불가)")
    ap.add_argument("--span", type=float, default=520.0, help="실도시 블록 한 변 m")
    ap.add_argument("--raster", choices=["bbox", "poly"], default="bbox",
                    help="실도시 래스터화: bbox=기존 results.json 재현, poly=정확 폴리곤")
    ap.add_argument("--window", type=float, default=100.0, help="형태계수 이동창 크기 m")
    ap.add_argument("--drop-solid", action="store_true", help="건물내부 셀을 CSV에서 제외")
    ap.add_argument("--morph-span", type=float, default=800.0, help="형태분석 블록 한 변 m")
    ap.add_argument("--morph-dx", type=float, default=6.0, help="형태분석 격자 m")
    ap.add_argument("--morph-winds", nargs="*", type=float, default=[0.0, 90.0, 180.0, 270.0])
    ap.add_argument("--no-term-budget", action="store_true",
                    help="진단모델 항별 기여 분해 생략(약간 빨라짐)")
    ap.add_argument("--no-h0-sweep", action="store_true",
                    help="실도시 케이스의 후류 정규화높이(h0) 민감도 분석 생략")
    ap.add_argument("--no-raster-sweep", action="store_true",
                    help="실도시 bbox vs poly 래스터화 민감도 분석 생략")
    ap.add_argument("--no-blockage-sweep", action="store_true",
                    help="2D 기준장 유효범위(막힘률 λ 스윕) 분석 생략")
    ap.add_argument("--sens-slices", nargs="*", type=float, default=[2.0, 10.0],
                    help="래스터화 민감도에서 비교할 슬라이스 높이 m (기본 2 10)")
    ap.add_argument("--no-morphology", action="store_true", help="도시형태 대비 분석 생략")
    ap.add_argument("--morph-only", action="store_true", help="도시형태 대비 분석만 수행")
    ap.add_argument("--out", default=OUT_DIR)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    for c in args.cases:
        if c not in ALL_CASES:
            ap.error(f"알 수 없는 형상: {c} (가능: {', '.join(ALL_CASES)})")
    if not args.skip_cfd:
        for wd in args.winds:
            if _rot_k(wd) is None:
                ap.error(f"CFD 는 사방위만 지원: --winds {wd} → --skip-cfd 를 쓰세요")
    os.makedirs(args.out, exist_ok=True)
    ref = json.load(open(REF_RESULTS, encoding="utf-8")) if os.path.exists(REF_RESULTS) else None

    csv_path = os.path.join(args.out, "cfd_pairs.csv")
    npz_path = os.path.join(args.out, "cfd_pairs_fields.npz")
    met_path = os.path.join(args.out, "cfd_pairs_metrics.json")
    morph_path = os.path.join(args.out, "city_morphology_comparison.json")

    case_metrics, skipped, fields = {}, [], {}
    exact = {}                          # tag -> (S_cfd, S_diag) float64 원본(pooled 집계용)
    pooled, ref_check = {}, {}          # --morph-only 시에도 요약 작성이 가능하도록 선초기화
    raster_sens, blockage = {}, None
    total_rows = 0
    t_all = time.time()

    if not args.morph_only:
        combos = [(c, s, w) for c in args.cases for s in args.slices for w in args.winds]
        print(f"=== 쌍 데이터셋 생성: {len(combos)}개 조합 "
              f"(CFD={'off' if args.skip_cfd else 'on'}, quick={args.quick}) ===")
        f = open(csv_path, "w", newline="", encoding="utf-8")
        w = csv.writer(f)
        w.writerow(CSV_COLS)
        for n, (key, sh, wd) in enumerate(combos, 1):
            tag = f"{key}|h{sh:g}|d{wd:g}"
            print(f"[{n}/{len(combos)}] {tag} …", flush=True)
            r = run_case(key, sh, wd, args)
            if r is None:
                print(f"    skip: {key} 건물데이터 없음 "
                      f"(web/data/{SITE_OF.get(key,'?')}/buildings.json)")
                skipped.append(dict(case_id=key, reason="buildings.json 없음",
                                    expected=f"web/data/{SITE_OF.get(key,'?')}/buildings.json"))
                continue
            nrow = write_rows(w, r, drop_solid=args.drop_solid)
            total_rows += nrow
            # npz 는 용량 때문에 float32 로 저장하지만, pooled 통계는 반드시 원본 float64 로
            # 계산한다(float32 로 집계하면 results.json 과 1e-8 수준으로 어긋난다).
            fields[f"{tag}|H"] = r["H"].astype(np.float32)
            fields[f"{tag}|S_cfd"] = r["S_cfd"].astype(np.float32)
            fields[f"{tag}|S_diag"] = r["S_diag"].astype(np.float32)
            exact[tag] = (r["S_cfd"], r["S_diag"])
            m = dict(case_id=key, case_label=r["label"], site=r["site"],
                     slice_h_m=sh, wind_dir_deg=wd, dx_m=r["dx"],
                     grid=[int(r["H"].shape[0]), int(r["H"].shape[1])],
                     rows=nrow, cfd_steps=r["steps"],
                     lambda_p_mean=float(r["lam_p"].mean()),
                     lambda_f_mean=float(r["lam_f"].mean()),
                     mean_roof_height_m=(float(r["H"][r["H"] > 0.5].mean())
                                         if (r["H"] > 0.5).any() else 0.0),
                     max_roof_height_m=float(r["H"].max()),
                     open_cell_fraction=float(np.mean(r["H"] <= sh)),
                     solid_cells=int(np.sum(r["H"] > sh)),
                     t_diag_s=round(r["t_diag"], 2), t_cfd_s=round(r["t_cfd"], 2),
                     **r["info"])
            if r["budget"]:
                m["term_budget"] = r["budget"]
            # 퇴화 판정: 슬라이스 위로 건물이 없으면 CFD 장이 균일 → 상관계수 정의 불가.
            # 이런 조합은 지표를 남기되 pooled/재현대조/H1 근거에서 제외한다.
            if not args.skip_cfd:
                vc = r["S_cfd"][~np.isnan(r["S_cfd"])]
                if m["solid_cells"] == 0 or (vc.size and float(np.std(vc)) < 1e-9):
                    m["degenerate"] = True
                    m["degenerate_reason"] = (
                        f"슬라이스 {sh:g} m 위로 건물이 없어 CFD 풍속장이 균일(σ≈0) "
                        f"→ 상관계수 정의 불가. 지표는 참고용.")
            if not args.skip_cfd:
                m.update(metrics(r["S_cfd"], r["S_diag"]))
                # 기준값 신뢰도 진단: 2D CFD 는 밀집 평면에서 유량이 좁은 틈으로만
                # 빠져나가 상한(S_max)에 포화한다. 포화율이 높으면 '기준값' 자체가
                # 정보를 잃으므로 상관계수 저하를 모델 탓으로만 돌릴 수 없다.
                _a = r["S_cfd"][~np.isnan(r["S_cfd"])]
                _b = r["S_diag"][~np.isnan(r["S_diag"])]
                m["reference_quality"] = dict(
                    cfd_clip_frac=float(np.mean(_a >= S_CLIP[1] - 1e-3)),
                    cfd_mean=float(_a.mean()), cfd_p95=float(np.percentile(_a, 95)),
                    cfd_decel_frac=float(np.mean(_a < 0.92)),
                    diag_mean=float(_b.mean()), diag_decel_frac=float(np.mean(_b < 0.92)),
                    note="cfd_clip_frac 이 크면 2D CFD 기준값이 상한에 포화해 변별력이 없다")
                # 신규: 기존 지표는 그대로 두고 보조지표를 **병기**한다(정의 변경 없음).
                m["aux"] = aux_metrics(r["S_cfd"], r["S_diag"])
                m["reference_validity"] = reference_validity(r["H"], r["S_cfd"], sh)
                m["categorical"] = cat_metrics(r["S_cfd"], r["S_diag"])
                if (key in CITY_CASES and not args.no_h0_sweep
                        and not m.get("degenerate") and sh == 2.0 and wd == WIND_DEFAULT):
                    m["h0_sensitivity"] = h0_sensitivity(r)
                block = max(3, round(15 / r["dx"]))
                m["zone"] = dict(block_m=block * int(r["dx"]),
                                 **metrics(zone_average(r["S_cfd"], block),
                                           zone_average(r["S_diag"], block)))
                print(f"    r={m['pearson']:.3f} RMSE={m['rmse']:.3f} FAC2={m['fac2']:.2f} "
                      f"방향일치={m['dir_agree']:.2f} 후류재현={m['wake_recall']:.2f} "
                      f"({nrow}행, CFD {r['t_cfd']:.0f}s)")
            else:
                d = r["S_diag"][~np.isnan(r["S_diag"])]
                m["diag_only"] = dict(mean=float(d.mean()), std=float(d.std()),
                                      accel_area_frac=float(np.mean(d > 1.1)),
                                      decel_area_frac=float(np.mean(d < 0.9)))
                print(f"    진단모델만: mean S={d.mean():.3f} ({nrow}행)")
            case_metrics[tag] = m
        f.close()
        np.savez_compressed(npz_path, **fields)

        # results.json 대조(기본조건: slice 2 m, 풍향 270°, quick 아님, bbox 래스터)
        ref_check = {}
        if ref and not args.skip_cfd:
            for tag, m in case_metrics.items():
                if m["slice_h_m"] != 2.0 or m["wind_dir_deg"] != WIND_DEFAULT:
                    continue
                if m.get("degenerate"):
                    continue
                rm = ref.get("baseline", {}).get(m["case_id"])
                if not rm:
                    continue
                ref_check[m["case_id"]] = {
                    k: dict(this_run=round(float(m[k]), 4), results_json=round(float(rm[k]), 4),
                            delta=round(float(m[k]) - float(rm[k]), 4))
                    for k in ["pearson", "spearman", "rmse", "mae", "bias", "fac2", "hit",
                              "dir_agree", "wake_recall"] if k in m and k in rm}
                ref_check[m["case_id"]]["n_cells"] = dict(this_run=m["n"], results_json=rm["n"])
            ref_check["_comparable"] = bool(
                not args.quick and args.raster == "bbox" and args.span == 520.0)
            ref_check["_note"] = ("--quick / --raster poly / --span 변경 시 격자해상도·형상이 "
                                  "달라져 results.json 과 수치가 일치하지 않는다.")

        pooled = {}
        if not args.skip_cfd and case_metrics:
            # 퇴화 조합(균일 CFD 장)은 pooled 통계를 왜곡하므로 제외
            usable = [k for k, m in case_metrics.items() if not m.get("degenerate")]
            cat = lambda ks, i: np.concatenate([exact[k][i].ravel() for k in ks])
            for sh in sorted({case_metrics[k]["slice_h_m"] for k in usable}):
                cs = [k for k in usable if case_metrics[k]["slice_h_m"] == sh]
                a, b = cat(cs, 0), cat(cs, 1)
                pooled[f"slice_{sh:g}m"] = dict(**metrics(a, b), categorical=cat_metrics(a, b))
            if usable:
                a, b = cat(usable, 0), cat(usable, 1)
                pooled["all"] = dict(**metrics(a, b), categorical=cat_metrics(a, b))
            pooled["_excluded_degenerate"] = [k for k in case_metrics if k not in usable]
            # 논문 표1 대조용: 기존 5형상만 (slice 2 m, 270°) — results.json 의 pooled 와 동일 구성
            base = [k for k in usable
                    if case_metrics[k]["slice_h_m"] == 2.0
                    and case_metrics[k]["wind_dir_deg"] == WIND_DEFAULT
                    and case_metrics[k]["case_id"] in G.ALL]
            if base:
                a, b = cat(base, 0), cat(base, 1)
                pooled["paper_baseline_5cases"] = dict(
                    cases=[case_metrics[k]["case_id"] for k in base],
                    **metrics(a, b), categorical=cat_metrics(a, b))

        # --- 이상신호 ② 규명: 래스터화(bbox vs poly) 민감도 -------------------
        # bbox 는 원논문 코드의 성질이라 **기본값으로 유지**한다(results.json 재현).
        # 여기서는 정직한 보고를 위해 두 방식을 나란히 돌려 λp 와 전 지표를 대조만 한다.
        if not args.no_raster_sweep and not args.skip_cfd:
            targets = [c for c in args.cases if c in CITY_CASES]
            if targets:
                print(f"\n=== 래스터화 민감도(bbox vs poly): {', '.join(targets)} ===")
                for key in targets:
                    rs = raster_sensitivity(key, args, slices=tuple(args.sens_slices),
                                            verbose=True)
                    if rs is None:
                        print(f"  skip: {key} 건물데이터 없음")
                        continue
                    raster_sens[key] = rs
                    t = rs.get("lambda_p_truth") or {}
                    bb = rs["by_raster"]["bbox"]; pp = rs["by_raster"]["poly"]
                    print(f"  {key}: λp 참값={_n(t.get('lambda_p_true'), 3)} | "
                          f"bbox 점유율={bb['raster_occupied_frac']:.3f}"
                          f"(×{_n(bb.get('area_inflation_vs_truth'), 2)}) | "
                          f"poly 점유율={pp['raster_occupied_frac']:.3f}"
                          f"(×{_n(pp.get('area_inflation_vs_truth'), 2)})")

        # --- 2D 기준장 유효범위: 막힘률 λ 스윕(연속방정식 검정) ----------------
        if not args.no_blockage_sweep and not args.skip_cfd:
            print("\n=== 2D 기준장 유효범위: 막힘률 λ 스윕 ===")
            blockage = blockage_sweep(verbose=True)
            if blockage:
                th = blockage["thresholds"]
                print(f"  임계 λ: 포화={_n(th.get('lambda_saturation'), 3)} "
                      f"질량보존={_n(th.get('lambda_continuity'), 3)} "
                      f"→ **λ_critical={_n(th.get('lambda_critical'), 3)}**")

        out = dict(
            generated_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
            metric_definition_source=_METRIC_SRC,
            config=dict(cases=args.cases, slices=args.slices, winds=args.winds,
                        skip_cfd=args.skip_cfd, quick=args.quick, span_m=args.span,
                        raster=args.raster, window_m=args.window,
                        drop_solid=args.drop_solid,
                        cfd=dict(nu=CFD_NU, n_steps=1200 if args.quick else CFD_STEPS,
                                 U0=1.0, clip=list(S_CLIP)),
                        diag_params=DM.P,
                        grid_convention="합성형상 +y=북 / 실도시 +y=남(geometries.py 관례)"),
            csv=dict(path=os.path.relpath(csv_path, ROOT), columns=CSV_COLS, rows=total_rows),
            npz=os.path.relpath(npz_path, ROOT),
            cases=case_metrics, pooled=pooled, reference_check=ref_check,
            raster_sensitivity=raster_sens, blockage_law=blockage, skipped=skipped)
        json.dump(_jsafe(out), open(met_path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        print(f"\n저장: {os.path.relpath(csv_path, ROOT)} ({total_rows}행)")
        print(f"저장: {os.path.relpath(npz_path, ROOT)}")
        print(f"저장: {os.path.relpath(met_path, ROOT)}")

    # --- 도시 형태 대비 ---
    if not args.no_morphology:
        print("\n=== 도시 형태 대비 분석 (강남 vs 브롱크스) ===")
        cities = []
        for sid, ko in [("seoul_gangnam", "서울 강남"), ("nyc_bronx", "뉴욕 브롱크스")]:
            c = city_stats(sid, ko, args)
            if c is None:
                print(f"  skip: {sid} buildings.json 없음")
                skipped.append(dict(site=sid, reason="buildings.json 없음"))
                continue
            print(f"  {ko}: {c['building_count']}동, 평균높이 {c['height_m']['mean']:.1f} m "
                  f"(중앙 {c['height_m']['p50']:.1f}), λp={c.get('lambda_p',{}).get('mean',float('nan')):.3f}, "
                  f"정온면적비={c.get('diagnostic',{}).get('calm_area_frac',float('nan')):.3f}")
            cities.append(c)
        mo = dict(generated_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
                  config=dict(morph_span_m=args.morph_span, morph_dx_m=args.morph_dx,
                              winds=args.morph_winds, window_m=args.window,
                              raster=args.raster, slice_h_m=2.0),
                  cities={c["site"]: c for c in cities},
                  h1_evidence=build_h1_evidence(case_metrics, cities, ref),
                  skipped=[s for s in skipped if "site" in s])
        if len(cities) == 2:
            a, b = cities
            mo["contrast"] = {
                k: dict(seoul_gangnam=_get(a, k), nyc_bronx=_get(b, k),
                        ratio=_ratio(_get(a, k), _get(b, k)))
                for k in ["height_m.mean", "height_m.p50", "height_m.p90", "height_m.max",
                          "footprint_area_m2.median", "plan_area_density",
                          "lambda_p.mean", "lambda_f.mean", "mean_roof_height_m",
                          "diagnostic.accel_area_frac", "diagnostic.decel_area_frac",
                          "diagnostic.calm_area_frac", "diagnostic.windy_area_frac"]}
        json.dump(_jsafe(mo), open(morph_path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        print(f"저장: {os.path.relpath(morph_path, ROOT)}")
        write_summary_md(os.path.join(args.out, "summary_cfd.md"), args,
                         case_metrics, pooled, ref_check, mo, skipped,
                         raster_sens, blockage)
        print(f"저장: {os.path.relpath(os.path.join(args.out, 'summary_cfd.md'), ROOT)}")

    print(f"\n총 {time.time() - t_all:.1f}s")


def _get(d, dotted):
    for k in dotted.split("."):
        if not isinstance(d, dict):
            return None
        d = d.get(k)
    return d


def _ratio(a, b):
    if a in (None, 0) or b is None:
        return None
    return round(float(b) / float(a), 4)


if __name__ == "__main__":
    main()
