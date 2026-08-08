#!/usr/bin/env python3
"""연구용 데이터셋 생성 — 도시형태 × 풍속 격자 (사이트별).

산출물
  dataset/out/<site_id>_morphology.csv         100m 격자 셀 단위 (형태·풍속·환기·대기질)
  dataset/out/<site_id>_morphology.columns.json  실제 출력 컬럼 설명
  dataset/out/<site_id>_buildings.csv          건물 단위 형태 지표
  dataset/schema/*.schema.json                 (자동 재생성)

핵심 설계
  · 진단모델(research/validation/diagnostic_model.py)의 셀별 파이썬 루프를 그대로 쓰면
    650x650 x 32조합 = 13.5M 셀에 대해 수 시간이 걸린다. 레이마칭의 탐색 오프셋이
    **모든 셀에서 동일한 상수 변위**라는 점을 이용해, 격자 전체를 한 번에 이동-보간하는
    numpy 벡터화판(speedup_field_vec)으로 재구현했다. 수식·파라미터는 원본과 동일하다.
  · 사이트 전체를 4m 라스터로 한 번 계산한 뒤 100m 셀로 집계한다(셀별 반복 계산 없음).

사용
  python dataset/build_morphology.py                 # 전체 사이트
  python dataset/build_morphology.py --site nyc_bronx
  python dataset/build_morphology.py --dry-run       # 400m 축소 도메인 검증
  python dataset/build_morphology.py --grid 200      # 셀 크기 변경
  python dataset/build_morphology.py --sampler bilinear   # 레거시 v2 재현(대조 전용)
  python dataset/build_morphology.py --sampler nearest    # v3n 중간단계(대조 전용)

v3 변경점 (2026-08, 이번 라운드)
  · 건물 옥상고 격자 H 의 차폐질의를 bilinear+스텝마칭 -> **exact(격자순회 해석해)** 로
    교체했다. H 는 계단형이라 bilinear 는 건물 경계마다 폭 dx 의 인공 램프를 만들고, 그
    위에서 차폐 판정이 걸리면 Δh 와 후류길이 L_w=k_w·Δh 가 함께 붕괴한다
    (_sample_off_nearest docstring 에 증거).
    최근접(v3n)은 Δh 만 고친다 — 거리 d 는 여전히 스텝의 배수로 양자화되므로 스텝 축
    변동폭이 완전히 사라지지 않는다. exact 는 광선이 지나는 셀을 빠짐없이 방문해
    h 와 d 를 **둘 다** 정확히 얻고, 그 결과 d_step·lat_step 이 모델 정의에서 사라진다
    (ray_sequence 참조). 파라미터는 하나도 바꾸지 않았고, 자유파라미터는 2개 줄었다.
  · **지형 샘플링은 그대로 bilinear** 다(연속면이므로 옳다). 완전히 분리된 경로
    (common.sample_terrain)이며 이 변경의 영향을 받지 않는다.
"""
import argparse
import csv
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

# 진단모델 파라미터는 원본 모듈에서 가져온다(단일 진실원천).
sys.path.insert(0, os.path.join(C.ROOT, "research", "validation"))
try:
    from diagnostic_model import P as DM_P            # noqa: E402
except Exception:                                     # pragma: no cover
    DM_P = dict(a_ch=0.42, a_wk=0.85, a_st=0.60, a_rf=0.34, k_w=8.0, k_s=2.2,
                h0=110.0, C=75.0, r_h=22.0, L_up=320.0, L_dn=180.0,
                d_step=14.0, lat_step=9.0, S_min=0.05, S_max=2.2)

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
SCHEMA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "schema")

DIRS = [0, 45, 90, 135, 180, 225, 270, 315]     # 기상 풍향(바람이 불어오는 방향, 도)
SLICES = [2, 10, 40, 90]                        # 평가 높이 (m)
DIR_TAG = {d: f"{d:03d}" for d in DIRS}

# 높이 출처 판정 상수 — fetch_data.py / sources_nyc.py 와 반드시 같아야 한다.
DEFAULT_LEVELS = 3
METERS_PER_LEVEL = 3.3
FALLBACK_H = DEFAULT_LEVELS * METERS_PER_LEVEL      # = 9.9 m
HEIGHT_SOURCES = ("measured", "osm_height", "osm_levels", "default_fallback")


def height_source_of(b):
    """건물 레코드 -> height_m 의 출처 라벨.

    반환값
      'measured'         NYC Building Footprints 의 height_roof(피트)×0.3048.
                         **사진측량(photogrammetry) 실측이며 LiDAR 가 아니다.**
                         (LiDAR 는 같은 데이터셋의 ground_elevation 쪽이다.)
      'osm_height'       OSM `height` 태그를 직접 파싱한 값.
      'osm_levels'       OSM `building:levels` × 3.3 m/층 환산값 (실측 아님).
      'default_fallback' height·levels 가 모두 없어 3층×3.3 m = 9.9 m 상수로 대체한 값.

    판정 근거와 그 한계
      · NYC 레코드는 `bin`(Building Identification Number) 키를 갖는다 — 이것으로 출처를
        구분한다. sources_nyc.py 는 height_roof 가 결측이거나 <=0.5 m 이면 같은 9.9 m
        상수로 대체하므로, height==9.9 인 NYC 건물은 'default_fallback' 이다.
      · 서울(OSM)은 buildings.json 에 `levels` 원문이 보존돼 있어 levels 기반 판정이
        가능하다. 다만 **`height` 태그 원문은 보존돼 있지 않다**. 따라서:
          - levels 가 있고 height == round(levels×3.3, 2) 이면 'osm_levels'
            (parse_height 는 height 태그를 우선하지만, 값 자체가 층수 환산과 같으므로
             값의 성격은 층수 환산이다),
          - levels 가 있고 값이 다르면 height 태그가 존재했다는 뜻이므로 'osm_height',
          - levels 가 없고 height == 9.9 이면 'default_fallback',
          - levels 가 없고 값이 다르면 'osm_height'.
      · ⚠ 근사의 한계: `height=9.9` 를 **명시한** OSM 건물은 'default_fallback' 으로
        오분류된다. 실측상 강남에서 height==9.9 인 3,399동 중 3,392동(99.8%)이 levels
        공란이므로 이 오분류의 상한은 매우 작지만 0 은 아니다. NYC 도 마찬가지로
        실제 옥상고가 정확히 9.90 m(32.48 ft)인 건물은 구분되지 않는다.
    """
    h = float(b.get("height") or 0.0)
    if b.get("bin"):                                     # NYC Building Footprints
        return "default_fallback" if abs(h - FALLBACK_H) < 1e-6 else "measured"
    lv = str(b.get("levels") or "").strip()
    if lv:
        try:
            if abs(h - round(float(lv.split(";")[0]) * METERS_PER_LEVEL, 2)) < 0.011:
                return "osm_levels"
        except ValueError:
            pass
        return "osm_height"
    return "default_fallback" if abs(h - FALLBACK_H) < 1e-6 else "osm_height"


# ================================================================ 진단모델 (벡터화)
def _shift(A, si, sj):
    """A[j+sj, i+si] 를 같은 shape 으로. 격자 밖은 0."""
    ny, nx = A.shape
    out = np.zeros_like(A)
    ys0, ys1 = max(0, sj), min(ny, ny + sj)
    xs0, xs1 = max(0, si), min(nx, nx + si)
    if ys1 <= ys0 or xs1 <= xs0:
        return out
    out[ys0 - sj:ys1 - sj, xs0 - si:xs1 - si] = A[ys0:ys1, xs0:xs1]
    return out


def _sample_off_bilinear(H, ox, oy):
    """[v2 · 레거시] 모든 셀중심에서 (x+ox, y+oy) 지점의 bilinear 샘플 (ox,oy 단위: 셀).

    ⚠ 이 경로는 **건물 옥상고 격자 H 에는 물리적으로 틀렸다.** 아래
    `_sample_off_nearest` 의 주석을 읽어라. 게재값(v2) 재현·대조용으로만 남긴다.

    원본 _make_sampler 와 동일하게 fx=x/dx (셀중심 x=(i+0.5)dx) 기준이므로
    실제 색인공간 오프셋은 0.5+ox 이다.

    격자 밖은 0 으로 두는 zero-pad bilinear 이다. 원본 _make_sampler 는 floor 색인이
    [0,n-2] 를 벗어나면 보간 없이 clamp(H[j0,i0]) 또는 0 을 반환한다 — 자신의 docstring
    ("격자 밖=0")과 어긋나는 구현 quirk 이므로 여기서는 일관된 zero-pad 를 택했다.

    원본과의 차이를 실측 분해한 결과(강남 실데이터, 경계에 106m 건물이 있는 480m 크롭,
    32조합 377,728셀):
      · 경계 semantics 차이  -> 차이>1e-4 인 셀 1.23%   (지배적 요인)
      · float32 vs float64  -> 추가 0.03%              (h>blk 임계 동률에서의 분기 뒤집힘)
    다만 이 차이는 **레이가 도메인 밖으로 나가며 최외곽 띠를 샘플링할 때만** 생기므로
    최종 산출물인 100m 셀 집계에서는 무시할 수준이다. ventilation_index 기준:
      최외곽 링 최대 0.0123(0.22%), 안쪽 2번째 링부터 <=0.0002, 그 이후 0.
    (검증 형상 geometries.py 처럼 경계가 비어 있는 격자에서는 두 구현이 완전히 일치한다.)
    """
    fx, fy = 0.5 + ox, 0.5 + oy
    i0, j0 = int(math.floor(fx)), int(math.floor(fy))
    tx, ty = np.float32(fx - i0), np.float32(fy - j0)
    a = _shift(H, i0, j0) * (1 - tx) + _shift(H, i0 + 1, j0) * tx
    b = _shift(H, i0, j0 + 1) * (1 - tx) + _shift(H, i0 + 1, j0 + 1) * tx
    return a * (1 - ty) + b * ty


def _sample_off_nearest(H, ox, oy):
    """[v3 · 기본] 계단형(piecewise-constant) 샘플. 셀 i 는 [i·dx,(i+1)·dx) 를 상수로 덮는다.

    ── 왜 최근접인가 (샘플러 교체 근거) ────────────────────────────────────────────
    H 는 건물 발자국을 래스터화한 **계단형 옥상고 격자**다. 건물 벽은 수직 계단이지
    경사 램프가 아니다. 그런데 bilinear 로 읽으면 모든 건물 경계에 **폭 dx 의 인공
    램프**가 생긴다. 레이마칭의 차폐 판정 h > blk 이 이 램프 위에서 걸리면 dh 가
    진짜 옥상고가 아니라 램프 중간값이 되고, 후류길이 L_w = k_w·dh 가 함께 붕괴한다.
    d_step(14 m) >> dx(3~6 m) 이면 램프를 우연히 건너뛰지만, d_step <= dx 면 반드시
    걸린다 — 즉 **결과가 이산화 스텝에 좌우되는 미수렴 상태**였다.

    실측 증거(dataset/model_v3.py, 검증형상 5종 + 두 실도시):
      · single(60 m 건물 1동): 차폐셀 비율은 0.076 -> 0.053 로 거의 불변인데
        첫 차폐 Δh 평균이 50.8 -> 22.9 m (−54.8%) 로 붕괴 (d_step 14 -> 2 m).
        최근접에서는 58.0 -> 58.0 m 로 완전 불변이고, 값이 실제 옥상고−슬라이스와 일치.
      · pearson 변동폭(스텝격자 전체 max−min): 최악 0.254 -> 0.039 (≈6배 축소),
        16개 창 전부 <= 0.05 로 수렴.
      · 기준장이 유효한 검증형상 4종은 CFD 상관이 전부 개선:
        single 0.3319->0.3725, aligned 0.2422->0.2948, staggered 0.2001->0.2659,
        canyon 0.7614->0.7874.
    → 최근접이 H 의 정의에 충실한 읽기이며, 스텝→0 극한이 아니라 bilinear 쪽이
      퇴화 극한이었다. d_step=14 는 "우연히 램프를 건너뛰는 평활화 길이"로 기능했다.

    ── 구현 ────────────────────────────────────────────────────────────────────
    셀중심 x=(i+0.5)dx 에서 오프셋 ox(셀 단위)만큼 이동한 지점이 속한 셀은
    floor(i + 0.5 + ox) = i + floor(0.5+ox) 이므로, 모든 셀에서 **같은 정수 변위**다.
    따라서 보간 없이 _shift 한 번이면 된다(조회 1회. bilinear 는 4회 — 성능도 개선).
    격자 밖은 0(_shift 의 zero-pad).

    ⚠ 이 zero-pad 는 dataset/model_v3.py 의 sample_nearest 와 **완전히 동일한**
    semantics 다. bilinear 경로에 있던 경계 quirk 차이(위 참조)가 최근접에서는
    아예 존재하지 않는다 — 정수 변위 + zero-pad 로 정의가 하나뿐이기 때문이다.

    ⚠ **지형(terrain)에는 쓰지 마라.** 지형은 연속면이므로 bilinear 가 옳다.
    지형 샘플링은 common.sample_terrain 이라는 완전히 분리된 경로이며 v3 에서도
    bilinear 그대로다. 이 함수는 오직 건물 옥상고 격자 H 전용이다.
    """
    return _shift(H, int(math.floor(0.5 + ox)), int(math.floor(0.5 + oy)))


# ---------------------------------------------------------------------------
# [v3 · 채택] 해석적 광선추적 (exact / Amanatides-Woo DDA)
# ---------------------------------------------------------------------------
# 최근접은 **Δh 만** 고친다. 거리 d 는 여전히 스텝의 배수로 양자화되므로
# Shelter = max(0,(L_w−d)/L_w) 안의 d 가 d_step 에 끌려다니고, 스텝 축 변동폭이
# 0 이 아니라 0.002~0.039 만큼 남는다. 게다가 표본점이 셀 경계에 정확히 착지하면
# floor() 타이브레이크가 부동소수점 오차에 좌우된다(최근접이 새로 들여온 취약성).
#
# exact 는 광선이 지나는 셀을 빠짐없이 순서대로 방문한다(격자순회). 그래서
#   · 첫 차폐셀 = 광선이 실제로 처음 만나는 건물셀 (건너뜀 없음)
#   · h        = 그 셀의 참값 (램프 없음)
#   · d        = 그 셀 **입사면(= 건물 벽면)까지의 정확한 거리** (양자화 없음)
# 이 되어 d_step·lat_step 이 정의에서 사라진다. 스텝 축 변동폭은 구조적으로 정확히 0.
#
# 핵심 관찰 — 균일격자에서는 per-cell 상태가 필요 없다:
#   모든 셀이 **자기 셀중심에서** 같은 방향으로 출발하므로 각 셀의 광선은 서로의
#   평행이동이다. 즉 방문하는 셀의 (정수변위, 정확거리) 수열이 **전 셀 공통**이다.
#   따라서 수열을 한 번만 만들어 두고 기존 _shift 마칭을 그대로 돌리면 된다.
#   비용은 스텝마칭과 같은 O(L/dx) 이고, 조기종료도 그대로 쓴다.
TIE_TOL = 1e-9      # 모서리 동시교차 판정 상대허용오차


def ray_sequence(dirx, diry, l_max_cells):
    """셀중심에서 (dirx,diry) 방향 광선이 지나는 셀들의 [(di, dj, t), …].

    t 는 그 셀 **입사면**까지의 거리(셀 단위). 거리순 비내림차순.
    l_max_cells 를 넘어가면 멈춘다.

    ── 모서리 동시교차(코너 타이) ──────────────────────────────────────────────
    45° 배수 방향에서는 tmx == tmy 가 **항상** 성립한다. 이때 x 를 먼저 밟느냐
    y 를 먼저 밟느냐로 방문 셀집합이 갈리는데(그 차이가 실제로 차폐 판정을 뒤집는다),
    tmx−tmy 는 부동소수점 잡음(1e-15) 수준이라 비교에 맡기면 구현마다 결과가 달라진다.
    → 고정 규약을 쓴다: 타이에서는 **x 이웃 → y 이웃 → 대각** 순으로 셋을 모두 방문하되
      앞의 둘은 같은 거리 t 를 갖는다. 결정론적이고 보수적이며(모서리로 맞닿은 건물
      사이에는 틈이 없다), dataset/model_v3.py 와 web/airOverlay.js 가 같은 규약을 쓴다.
    """
    inf = float("inf")
    i = j = 0
    ax, ay = abs(dirx), abs(diry)
    tmx = 0.5 / ax if ax > 1e-12 else inf
    tmy = 0.5 / ay if ay > 1e-12 else inf
    tdx = 1.0 / ax if ax > 1e-12 else inf
    tdy = 1.0 / ay if ay > 1e-12 else inf
    si = 1 if dirx > 0 else (-1 if dirx < 0 else 0)
    sj = 1 if diry > 0 else (-1 if diry < 0 else 0)
    out = []
    cap = 6 * int(l_max_cells) + 12                  # 안전판 (무한루프 방지)
    while True:
        t = tmx if tmx <= tmy else tmy
        if not (t <= l_max_cells):
            break
        both = (tmx < inf and tmy < inf
                and abs(tmx - tmy) <= TIE_TOL * max(abs(tmx), abs(tmy)))
        if both:
            out.append((i + si, j, t))               # ① x 이웃
            out.append((i, j + sj, t))               # ② y 이웃
            i += si; j += sj                          # ③ 대각으로 전진
            tmx += tdx; tmy += tdy
            out.append((i, j, t))
        elif tmx <= tmy:
            i += si; tmx += tdx
            out.append((i, j, t))
        else:
            j += sj; tmy += tdy
            out.append((i, j, t))
        if len(out) > cap:
            break
    return out


# 샘플러 레지스트리. 기본은 exact(v3). --sampler 로 nearest / bilinear(v2) 대조 가능.
SAMPLERS = {"nearest": _sample_off_nearest, "bilinear": _sample_off_bilinear}
SAMPLERS["exact"] = _sample_off_nearest       # 점샘플(here)은 셀 정확값
SAMPLER_LABEL = {"exact": "exact(해석적 광선추적, v3)",
                 "nearest": "nearest(계단형, v3n)",
                 "bilinear": "bilinear(원본, v2)"}
SAMPLER_MODE = {"exact": "v3", "nearest": "v3n", "bilinear": "v2"}
SAMPLER = "exact"            # 모듈 기본값


def set_sampler(name):
    """건물 높이격자 H 의 샘플러 선택.

    'exact'(기본, v3) | 'nearest'(v3n 중간단계) | 'bilinear'(v2 레거시 대조).
    """
    global SAMPLER
    if name not in SAMPLERS:
        raise ValueError(f"sampler 는 {sorted(SAMPLERS)} 중 하나: {name}")
    SAMPLER = name
    return SAMPLER


def _sample_off(H, ox, oy, smp=None):
    """건물 높이격자 전용 샘플 디스패처. smp=None 이면 모듈 기본(SAMPLER)."""
    return SAMPLERS[smp or SAMPLER](H, ox, oy)


def _march(H, dx, dirx, diry, blk, slice_h, L, step, k_len, h0, smp=None):
    """풍상/풍하 레이마칭 -> 감속인자 격자 (첫 차폐건물에서 정지).

    shelter = max(0,(L_w-d)/L_w) * min(1, dh/h0),  L_w = k_len*dh

    smp='exact' 면 step 은 **무시되고** 격자순회로 정확히 푼다(거리 d 도 정확).
    """
    if (smp or SAMPLER) == "exact":
        val = np.zeros_like(H)
        done = np.zeros(H.shape, dtype=bool)
        for di, dj, t in ray_sequence(dirx, diry, L / dx):
            d = t * dx
            h = _shift(H, di, dj)
            hit = (~done) & (h > blk)
            if hit.any():
                dh = h[hit] - slice_h
                Lw = k_len * dh
                val[hit] = np.maximum(0.0, (Lw - d) / Lw) * np.minimum(1.0, dh / h0)
                done |= hit
                if done.all():
                    break
        return val
    val = np.zeros_like(H)
    done = np.zeros(H.shape, dtype=bool)
    d = step
    while d <= L + 1e-9:
        h = _sample_off(H, dirx * d / dx, diry * d / dx, smp)
        hit = (~done) & (h > blk)
        if hit.any():
            dh = h[hit] - slice_h
            Lw = k_len * dh
            val[hit] = np.maximum(0.0, (Lw - d) / Lw) * np.minimum(1.0, dh / h0)
            done |= hit
            if done.all():
                break
        d += step
    return val


def _lateral(H, dx, dirx, diry, blk, Cdist, step, smp=None):
    """측면 첫 차폐건물까지의 거리(m). 없으면 Cdist. smp='exact' 면 step 무시(정확거리)."""
    lat = np.full(H.shape, np.float32(Cdist), dtype=np.float32)
    done = np.zeros(H.shape, dtype=bool)
    if (smp or SAMPLER) == "exact":
        for di, dj, t in ray_sequence(dirx, diry, Cdist / dx):
            h = _shift(H, di, dj)
            hit = (~done) & (h > blk)
            if hit.any():
                lat[hit] = np.float32(t * dx)
                done |= hit
                if done.all():
                    break
        return lat
    d = step
    while d <= Cdist + 1e-9:
        h = _sample_off(H, dirx * d / dx, diry * d / dx, smp)
        hit = (~done) & (h > blk)
        if hit.any():
            lat[hit] = d
            done |= hit
            if done.all():
                break
        d += step
    return lat


def speedup_field_vec(H, dx, wind_dir_deg=270.0, slice_h=2.0, p=DM_P, smp=None):
    """진단모델 풍속비 S=U/U0 격자 (numpy 벡터화판).

    H[ny,nx] 는 **+y=북** 행순서. wind_dir_deg 는 기상 관례(바람이 오는 방향).
    건물 내부(H > slice_h)는 NaN.

    smp: 'exact'(기본, v3) | 'nearest'(v3n) | 'bilinear'(레거시 v2). None 이면 모듈 SAMPLER.
    파라미터(P)는 어느 쪽에서도 바뀌지 않는다 — 이번 변경은 **샘플러 하나뿐**이다.
    """
    H = np.ascontiguousarray(H, dtype=np.float32)
    r = math.radians(wind_dir_deg)
    wx, wy = -math.sin(r), -math.cos(r)      # 불어가는 방향
    ux, uy = -wx, -wy                        # 풍상
    px, py = -wy, wx                         # 풍향 직교
    blk = np.float32(slice_h + 4.0)

    shelter = _march(H, dx, ux, uy, blk, slice_h, p['L_up'], p['d_step'], p['k_w'], p['h0'], smp)
    stag = _march(H, dx, wx, wy, blk, slice_h, p['L_dn'], p['d_step'], p['k_s'], p['h0'], smp)
    Cd = p['C']
    latL = _lateral(H, dx, px, py, blk, Cd, p['lat_step'], smp)
    latR = _lateral(H, dx, -px, -py, blk, Cd, p['lat_step'], smp)
    conf = (1 - latL / Cd) + (1 - latR / Cd)

    # 오프셋 0 은 두 샘플러 모두 자기 셀 값이다(bilinear 도 tx=ty=0). 그래도 경로를 통일한다.
    here = _sample_off(H, 0.0, 0.0, smp)
    gap = np.float32(slice_h) - here
    roof = np.where((here > 6) & (here <= slice_h + 4) & (gap < p['r_h']),
                    p['a_rf'] * (1 - gap / p['r_h']), 0.0).astype(np.float32)

    s = 1 + conf * p['a_ch'] - shelter * p['a_wk'] - stag * p['a_st'] + roof
    S = np.clip(s, p['S_min'], p['S_max']).astype(np.float32)
    S[H > slice_h] = np.nan
    return S


# ================================================================ 집계 도우미
class Agg:
    """라스터[nz,nx] -> 100m 셀[ncell,ncell] 블록 집계 (sub x sub 정확 정렬)."""

    def __init__(self, ncell, sub):
        self.ncell, self.sub = ncell, sub

    def _b(self, A):
        n, s = self.ncell, self.sub
        return np.asarray(A).reshape(n, s, n, s)

    def sum(self, A):
        return self._b(A).sum(axis=(1, 3), dtype=np.float64)

    def min(self, A):
        return self._b(A).min(axis=(1, 3))

    def max(self, A):
        return self._b(A).max(axis=(1, 3))


def cell_stats(agg, S):
    """NaN 을 무시한 셀별 (mean, std, min, max). 전부 NaN 인 셀은 NaN."""
    valid = np.isfinite(S)
    cnt = agg.sum(valid)
    s1 = agg.sum(np.where(valid, S, 0.0).astype(np.float64))
    s2 = agg.sum(np.where(valid, S.astype(np.float64) ** 2, 0.0))
    ok = cnt > 0
    mean = np.where(ok, s1 / np.where(ok, cnt, 1), np.nan)
    var = np.where(ok, s2 / np.where(ok, cnt, 1) - mean ** 2, np.nan)
    std = np.sqrt(np.maximum(var, 0.0))
    smin = agg.min(np.where(valid, S, np.float32(np.inf)))
    smax = agg.max(np.where(valid, S, np.float32(-np.inf)))
    smin = np.where(ok, smin, np.nan)
    smax = np.where(ok, smax, np.nan)
    return mean, std, smin, smax


def frontal_area_walls(H, agg, rdx):
    """벽면(높이 점프) 면적을 방위별 4성분으로 셀 집계 -> (Ae, Aw, As, An) m².

    법선 +x(동향), -x(서향), +z(남향), -z(북향) 벽면의 셀별 총면적.
    H 행순서는 z 증가(북->남). 도메인 가장자리는 외부높이 0 으로 처리.
    """
    nz, nx = H.shape
    Hp = np.pad(H.astype(np.float64), ((1, 1), (1, 1)))
    # x 경계 (열 i-1 | i), i=0..nx  -> 경계 nx 는 마지막 열에 접어 넣는다
    left, right = Hp[1:-1, :-1], Hp[1:-1, 1:]
    dE = np.maximum(0.0, left - right)      # 동향벽(왼쪽 건물이 더 높다)
    dW = np.maximum(0.0, right - left)      # 서향벽
    dE = dE[:, :nx] + np.pad(dE[:, nx:nx + 1], ((0, 0), (nx - 1, 0)))
    dW = dW[:, :nx] + np.pad(dW[:, nx:nx + 1], ((0, 0), (nx - 1, 0)))
    # z 경계 (행 j-1 | j)
    up, dn = Hp[:-1, 1:-1], Hp[1:, 1:-1]
    dS = np.maximum(0.0, up - dn)           # 남향벽(북쪽 건물이 더 높다)
    dN = np.maximum(0.0, dn - up)           # 북향벽
    dS = dS[:nz, :] + np.pad(dS[nz:nz + 1, :], ((nz - 1, 0), (0, 0)))
    dN = dN[:nz, :] + np.pad(dN[nz:nz + 1, :], ((nz - 1, 0), (0, 0)))
    return (agg.sum(dE) * rdx, agg.sum(dW) * rdx,
            agg.sum(dS) * rdx, agg.sum(dN) * rdx)


def lambda_f_for(dir_deg, walls, cell_area):
    """방위별 전면면적지수 λf = (풍향을 마주보는 벽면 투영면적)/셀면적.

    풍향 θ(불어오는 방향)의 단위벡터 u=(sinθ, -cosθ)  [x=동, z=남]
    벽면 법선 n 과 n·u > 0 이면 풍상면, 투영계수는 n·u.
    """
    Ae, Aw, As, An = walls
    r = math.radians(dir_deg)
    ux, uz = math.sin(r), -math.cos(r)
    tot = (Ae * max(0.0, ux) + Aw * max(0.0, -ux) +
           As * max(0.0, uz) + An * max(0.0, -uz))
    return tot / cell_area


# ================================================================ 컬럼 스펙
def morphology_columns():
    """(name, type, unit, description, source) 목록."""
    c = [
        ("site", "string", "", "사이트 식별자 (seoul_gangnam | nyc_bronx)", "sites.json"),
        ("cell_i", "integer", "index", "격자 열 index, 서→동 증가", "derived"),
        ("cell_j", "integer", "index", "격자 행 index, 북→남 증가", "derived"),
        ("x_center", "number", "m", "셀 중심의 사이트 로컬 x (동쪽 +)", "derived"),
        ("z_center", "number", "m", "셀 중심의 사이트 로컬 z (남쪽 +)", "derived"),
        ("lat", "number", "deg", "셀 중심 위도 (WGS84)", "derived"),
        ("lon", "number", "deg", "셀 중심 경도 (WGS84)", "derived"),
        ("n_buildings", "integer", "count", "중심점이 셀 안에 있는 건물 수", "buildings.json"),
        ("footprint_area_m2", "number", "m2", "셀 내부 건물 평면 점유면적 (라스터 적산)", "buildings.json"),
        ("lambda_p", "number", "dimensionless", "평면적비 λp = footprint_area/셀면적 (0~1)", "Grimmond&Oke 1999"),
        ("h_mean", "number", "m", "셀 내 건물 높이 산술평균 (중심점 귀속)", "buildings.json"),
        ("h_max", "number", "m", "셀 내 건물 최고높이", "buildings.json"),
        ("h_std", "number", "m", "셀 내 건물 높이 표준편차 (모표준편차)", "buildings.json"),
        ("h_area_weighted_mean", "number", "m", "면적가중 평균높이 = built_volume/footprint_area", "derived"),
        ("built_volume_m3", "number", "m3", "셀 내 건물 체적 (라스터 Σ H·dA)", "derived"),
    ]
    for d in DIRS:
        c.append((f"lambda_f_{DIR_TAG[d]}", "number", "dimensionless",
                  f"풍향 {d}° 전면면적지수 λf (풍상 벽면 투영면적/셀면적, 1 초과 가능)",
                  "Grimmond&Oke 1999 raster wall method"))
    for d in DIRS:
        c.append((f"z0_{DIR_TAG[d]}", "number", "m",
                  f"풍향 {d}° 공기역학적 조도길이 z0 = H·(z0/H), Macdonald et al. 1998",
                  "Macdonald et al. 1998 eq.(26)"))
    for d in DIRS:
        c.append((f"zd_{DIR_TAG[d]}", "number", "m",
                  f"풍향 {d}° 영면변위 zd = H·(zd/H) (λp 만의 함수이므로 방위 불변)",
                  "Macdonald et al. 1998 eq.(23)"))
    c += [
        ("terrain_elev_mean", "number", "m", "셀 내 지형 표고 평균 (도메인 최저점=0 정규화)", "terrain.json"),
        ("terrain_elev_std", "number", "m", "셀 내 지형 표고 표준편차", "terrain.json"),
    ]
    # 출처 문자열은 실제로 쓴 샘플러를 반영한다(기본 v3=exact).
    src = f"diagnostic model {SAMPLER_MODE[SAMPLER]} ({SAMPLER_LABEL[SAMPLER]})"
    for h in SLICES:
        for d in DIRS:
            t = f"h{h}_d{DIR_TAG[d]}"
            c += [
                (f"s_mean_{t}", "number", "dimensionless",
                 f"{h}m 높이·풍향 {d}° 의 셀 평균 풍속비 U/U0 (건물내부 제외)", src),
                (f"s_std_{t}", "number", "dimensionless", f"{h}m·{d}° 셀 내 풍속비 표준편차", src),
                (f"s_min_{t}", "number", "dimensionless", f"{h}m·{d}° 셀 내 풍속비 최솟값", src),
                (f"s_max_{t}", "number", "dimensionless", f"{h}m·{d}° 셀 내 풍속비 최댓값", src),
            ]
    c += [
        ("ventilation_index", "number", "dimensionless",
         "환기지수 = 보행자 2m 슬라이스의 8방위 평균 풍속비", "derived (논문 3.5)"),
        ("stagnation_potential", "number", "dimensionless",
         "오염 정체 잠재도 = 1/max(ventilation_index, 0.05)  (OSPM 원리 C ∝ 1/U)", "derived (논문 3.5)"),
        ("district_name", "string", "", "셀 중심이 속한 행정/통계 단위명", "districts.json"),
        ("aqi", "number", "AQI", "해당 단위의 US EPA AQI (0~500) 정규화값", "districts.json / EPA 40CFR58 AppG"),
        ("pm25", "number", "ug/m3", "초미세먼지 PM2.5 농도", "districts.json"),
        ("no2", "number", "ppb", "이산화질소 NO2 농도", "districts.json"),
        ("o3", "number", "ppb", "오존 O3 농도", "districts.json"),
        ("air_measure", "string", "", "대기질 측정 성격 (realtime | annual_mean)", "meta.json"),
        ("air_observed_at", "string", "",
         "aqi/pm25/no2/o3 의 **관측 시점**. 서울은 YYYYMMDDHHMM 형식의 단일 실시간 "
         "스냅샷(예: 202606241900 = 2026-06-24 19:00 KST), 뉴욕은 NYCCAS 연평균의 "
         "대상 연도(예: 2024). CSV 생성일과 무관하며, 생성일보다 훨씬 오래된 값일 수 "
         "있다. timeseries CSV 와의 조인 키로도 쓴다.", "meta.json air.measuredAt"),
        ("air_source", "string", "", "대기질 원자료 출처 기관·데이터셋명",
         "meta.json air.source"),
    ]
    return c


def buildings_columns():
    return [
        ("site", "string", "", "사이트 식별자", "sites.json"),
        ("idx", "integer", "index", "buildings.json 내 0-기반 순번", "buildings.json"),
        ("lat", "number", "deg", "발자국 중심 위도 (WGS84)", "derived"),
        ("lon", "number", "deg", "발자국 중심 경도 (WGS84)", "derived"),
        ("x", "number", "m", "발자국 중심 로컬 x (동쪽 +)", "buildings.json"),
        ("z", "number", "m", "발자국 중심 로컬 z (남쪽 +)", "buildings.json"),
        ("height_m", "number", "m",
         "옥상까지 높이. 출처가 사이트마다 다르므로 **반드시 height_source 와 함께 읽어라** "
         "(NYC 는 height_roof(ft)×0.3048).", "buildings.json"),
        ("height_source", "string", "",
         "height_m 의 출처: measured(NYC height_roof, 사진측량 실측 — LiDAR 아님) | "
         "osm_height(OSM height 태그) | osm_levels(OSM building:levels×3.3 m 환산, 실측 아님) | "
         "default_fallback(태그가 전혀 없어 3층×3.3 m = 9.9 m 상수로 대체). "
         "판정은 buildings.json 의 bin/levels/height 필드로 사후 추정한 것이며 근사다 "
         "(schema caveats 참조).", "derived from buildings.json"),
        ("height_imputed", "integer", "0/1",
         "height_m 이 관측·신고값이 아니라 **9.9 m 상수 대체값**이면 1 "
         "(= height_source == 'default_fallback'), 아니면 0. "
         "주의: 0 이라고 실측이라는 뜻은 아니다 — osm_levels 는 층수×3.3 m 환산 추정치다.",
         "derived from buildings.json"),
        ("base_elev_m", "number", "m", "기저 지형 표고 (도메인 최저점=0 정규화)", "buildings.json"),
        ("footprint_area_m2", "number", "m2", "발자국 면적 (shoelace)", "derived"),
        ("perimeter_m", "number", "m", "발자국 둘레", "derived"),
        ("compactness", "number", "dimensionless", "형상 조밀도 4πA/P² (원=1, 세장할수록 0)", "derived"),
        ("n_neighbors_50m", "integer", "count", "중심간 거리 50m 이내 이웃 건물 수 (자기 제외)", "derived"),
        ("mean_neighbor_height_m", "number", "m", "50m 이웃 건물 평균높이 (없으면 공란)", "derived"),
        ("max_neighbor_height_m", "number", "m", "50m 이웃 건물 최고높이 (없으면 공란)", "derived"),
        ("district", "string", "", "중심점이 속한 행정/통계 단위명", "districts.json"),
        ("year_built", "integer", "year",
         "준공연도 (NYC construction_year). ⚠ **seoul_gangnam 은 4,572행 전부 공란**이다 "
         "— OSM 에 준공연도 태그를 수집하지 않았기 때문이며, 이 컬럼은 사실상 "
         "nyc_bronx 전용이다(브롱크스 결측 158/9,239 = 1.71%, 범위 1800~2026).",
         "buildings.json"),
    ]


CELL_CAVEATS = [
    "⚠⚠ [최우선] **seoul_gangnam 의 건물 높이 73.5% 는 실측이 아니라 상수 대체값이다.** "
    "seoul_gangnam_buildings.csv 4,572행 중 3,368행(73.67%)의 height_m 이 정확히 9.90 m 이고, "
    "그중 3,361행(73.51%)이 height_source='default_fallback' 으로 판정된다 — OSM 에 height "
    "태그도 building:levels 태그도 없을 때 fetch_data.parse_height 가 돌려주는 3층×3.3 m "
    "폴백 상수다(나머지 7행은 levels='3' 이 명시돼 있어 osm_levels 로 분류된다). "
    "원천 buildings.json 에서도 height==9.9 인 3,399동 중 3,392동(99.8%)이 levels 공란이다. "
    "그 결과 강남 높이 분포는 p5=p25=p50=9.90 m, 고유 높이값 "
    "169개뿐인 계단형이다. 반면 nyc_bronx 는 NYC Building Footprints 의 height_roof 로 "
    "**사진측량(photogrammetry) 실측**이며(LiDAR 아님 — LiDAR 는 ground_elevation 쪽이다) "
    "상수 대체는 29동(0.31%), 고유 높이값 1,370개다. "
    "→ 두 사이트의 '높이 대비'는 사실상 **실측 vs 74% 대체값**의 대비다. 강남 높이 중앙값 "
    "9.90 m 를 대표값으로 인용하지 말라. 높이에서 파생되는 이 파일의 h_mean/h_max/h_std/"
    "h_area_weighted_mean/built_volume_m3/lambda_f/z0/zd/s_*/ventilation_index 전부가 "
    "이 대체값의 영향을 받는다. 건물별 출처는 <site>_buildings.csv 의 height_source / "
    "height_imputed 컬럼에, 사이트별 집계는 <site>_morphology.columns.json 의 "
    "height_source_counts 에 있다.",

    "⚠⚠ [최우선] **이 CSV 의 U/U0 계열은 v3 (exact 해석적 광선추적) 산출물이다 — v2 파일과 "
    "숫자가 다르다.** 건물 옥상고 격자 H 는 계단형인데 v2 는 이것을 bilinear 로 읽어 "
    "건물 경계마다 폭 dx(=4 m)의 인공 램프를 만들었다. 차폐 판정 h>slice+4 가 램프 위에서 "
    "걸리면 Δh 가 실제 옥상고가 아니라 램프 중간값이 되고 후류길이 L_w=k_w·Δh 가 함께 "
    "붕괴한다. 그 결과 v2 는 결과가 레이마칭 스텝 d_step 에 좌우되는 **미수렴** 상태였다. "
    "v3 는 격자순회(DDA)로 차폐를 해석적으로 풀어 Δh 와 거리 d 를 **둘 다** 정확히 얻는다 — "
    "d_step·lat_step 이 모델 정의에서 사라지므로 스텝 축 변동폭이 구조적으로 정확히 0 이다"
    "(검증형상 pearson 스텝 변동폭 최악 v2 0.254 → v3n(nearest) 0.039 → v3(exact) 0). "
    "v3 로 바꾸면서 **파라미터는 하나도 바꾸지 않았다**. "
    "셀 CSV 에서 변한 것은 U/U0 계열(s_*)과 ventilation_index·stagnation_potential "
    "**뿐이다**. 형태 지표(lambda_p/h_*/lambda_f/z0/zd)·지형·대기질 컬럼과 "
    "buildings.csv 는 **바이트 단위로 동일**하다. "
    "v2/v3n/v3 의 실측 대조표(변경 컬럼 수, 풍속비 중앙값, 환기지수, 상관계수)는 "
    "`dataset/out/sampler_comparison.json` 과 `dataset/out/summary_morphology.md` §5 에 "
    "있다 — 값을 여기에 중복 기재하면 재생성 때 어긋나므로 싣지 않는다. "
    "**v2 로 만든 표·그림과 이 CSV 를 섞어 쓰지 말라.** 대조가 필요하면 "
    "`--sampler bilinear`(v2) 또는 `--sampler nearest`(v3n 중간단계)로 재현할 수 있다. "
    "지형(terrain_elev_*)은 연속면이라 v3 에서도 bilinear 그대로이며 값이 바뀌지 않았다.",

    "⚠ **진단모델은 저층 도시에 구조적으로 유리하게 편향돼 있다(h0=110 m 정규화) — "
    "v3 샘플러 수정으로도 해소되지 않았다.** 후류 감속항의 강도가 min(1, Δh/h0), "
    "h0=110 m 로 정규화돼 있어, 옥상고가 10 m 안팎인 도시에서는 Δh/h0 ≈ 0.1 로 감속이 "
    "사실상 소멸한다. 그 결과 사이트 평균 ventilation_index 는 v2·v3n·v3 어느 판에서도 "
    "브롱크스 > 강남 으로 나오는데, 정작 브롱크스가 더 고밀·저층이다"
    "(건물포함셀 lambda_p 중앙값 0.2672 vs 0.2080, h_mean 중앙값 8.34 m vs 23.10 m). "
    "→ **corr(lambda_p, ventilation_index) 는 v3 에서도 양(+)이다** — 세 판 모두 양수이며 "
    "샘플러를 고치면 완화만 될 뿐 부호는 바뀌지 않는다(실측값은 "
    "`dataset/out/sampler_comparison.json` 참조). 즉 **부호 역전은 실재하는 결함이며 "
    "샘플러 버그의 증상이 아니었다.** "
    "이유는 명확하다: 브롱크스의 첫 차폐 Δh 는 v3 에서도 10 m 안팎에 "
    "불과해 Δh/h0 ≈ 0.1 이고, 감속이 살아나려면 h0 자체가 사이트 특성높이에 맞아야 한다. "
    "밀도가 높을수록 환기가 좋아진다는 이 관계는 실재가 아니라 모델 인공물이므로, "
    "ventilation_index / stagnation_potential 로 도시 간 환기 우열을 주장해서는 안 된다. "
    "(별도 규명에서 h0 을 110 m → 8 m 로 낮추면 후류 재현율이 0.009 → 0.680 으로 회복됨을 "
    "확인했으나, **h0 재보정은 이번 라운드에서 적용하지 않았다** — 판정이 조건부였고 "
    "그 판정 자체가 v2 위에서 내려진 것이라 재판정 대상이기 때문이다.)",

    "⚠ **슬라이스 퇴화(degenerate slice): 도메인에 (슬라이스높이 + 4 m) 를 넘는 건물이 없으면 "
    "해당 s_*_h{h}_* 컬럼은 전 행 1.0 / 0.0 이 된다.** 차단 판정 임계가 blk = slice_h + 4 m "
    "이므로 차폐 대상 자체가 없어 감속·가속이 전혀 발생하지 않기 때문이다. 실측: nyc_bronx 는 "
    "최고 건물이 63.94 m < 94 m 라서 h90 슬라이스 32열(s_mean/s_std/s_min/s_max × 8방위)이 "
    "676행 모두 상수(mean/min/max=1.0, std=0.0)다. **이 퇴화는 v3 에서도 그대로다** — "
    "샘플러가 아니라 도메인 최고높이가 원인이기 때문이다(퇴화 컬럼 수 브롱크스 36개, "
    "강남 5개로 v2 와 동일). h40 도 브롱크스는 s_mean 이 정확히 1.0 인 셀·방위 조합이 "
    "v3 64.2%(3,473/5,408) · v2 65.6% 다(강남은 v3 17.9% · v2 17.0%). "
    "이 컬럼들을 그대로 회귀에 넣으면 분산 0 인 설명변수를 넣는 것이다. 사이트별 실제 상수 "
    "컬럼 목록은 <site>_morphology.columns.json 의 degenerate_columns 에 생성 시점 "
    "분산검사로 자동 기록된다.",

    "⚠ **ventilation_index 는 진단모델 4개 항 중 1개(옥상 가속항 a_rf)가 꺼진 채 계산된다.** "
    "roof 항의 적용조건이 (here > 6) and (here <= slice_h + 4) 인데 slice_h=2 m 이면 "
    "6 < here <= 6 이라 **공집합**이다. 실측상 2 m 슬라이스 roof 항은 두 사이트 모두 "
    "mean=0.000000, >0 셀 0.00%(각 422,500 라스터셀)다. **v3 에서도 동일하다** — 조건이 "
    "공집합인 것은 샘플러가 아니라 부등식 자체의 문제이기 때문이다(v3 재측정: 2 m 에서 "
    "mean=0.00000000, >0 셀 0.0000%). 10 m 슬라이스에서는 정상 작동한다(v3 기준 >0 셀 "
    "강남 11.7%, 브롱크스 13.0%). ventilation_index/stagnation_potential 은 2 m "
    "슬라이스로만 정의되므로 이 항이 항상 0 이다. 기계가 읽을 표시는 columns.json 의 "
    "inactive_params 에 있다.",

    "⚠ **대기질은 단일 시점 스냅샷이다.** aqi/pm25/no2/o3 는 이 CSV 의 생성일이 아니라 "
    "air_observed_at 컬럼이 가리키는 시점의 값이다(서울 202606241900 = 2026-06-24 19:00 "
    "단일 실시간 관측, 뉴욕 2024 = NYCCAS 연평균). CSV 생성일과 수 주~수 개월 차이가 날 수 "
    "있으므로 시계열 해석에 쓰지 말고, timeseries CSV 와 조인할 때 air_observed_at 을 "
    "키로 확인하라.",

    "⚠ **사이트별로 사실상 못 쓰는 컬럼이 있다.** seoul_gangnam 의 no2 는 676행 전부 8 ppb "
    "상수다(강남구·서초구의 실시간 NO2 가 우연히 같은 값이었다) — 강남에서 no2 를 변수로 "
    "쓸 수 없다. nyc_bronx 의 no2 는 13.95~15.35 ppb 로 4개 CD 계단형이다. "
    "buildings CSV 의 year_built 는 seoul_gangnam 전 행 결측이다. "
    "생성 시점 실측 기준의 상수 컬럼 전수는 columns.json 의 degenerate_columns 를 보라.",

    "좌표계: three.js y-up 로컬미터. 동쪽 +x, 북쪽 -z(= 남쪽 +z). 원점은 사이트 중심"
    "(meta.building.center). 투영식은 x=(lon-lon0)*111320*cos(lat0), z=-(lat-lat0)*110540.",
    "모든 길이·높이·표고 단위는 미터. NYC 원자료(피트)는 생성 단계에서 ×0.3048 변환된 값이다.",
    "풍속비 U/U0 는 진단모델 **v3**(논문 3.2 + exact 광선추적)의 무차원 출력이며 절대 "
    "풍속이 아니다. 자체 2D CFD 대조 pearson r (괄호는 v2/게재값): 협곡형 0.787(0.761), "
    "단일건물 0.373(0.332), 정렬배열 0.295(0.242), 엇갈림배열 0.266(0.200). "
    "**기준장이 유효한 검증형상 4종은 v3 에서 전부 개선됐지만, 엇갈림·정렬 배열의 절대 "
    "신뢰도는 여전히 낮다**(r<0.3). 실도시 크롭의 r 은 기준장 λ가 커서(강남 bbox 0.629) "
    "무효 구간이므로 모델 평가 근거로 쓰지 말라.",
    "s_* 통계는 셀 내부 라스터(기본 4m) 중 **건물 내부가 아닌 셀**만으로 계산한다. "
    "셀 전체가 건물이면 결측(공란)이다.",
    "lambda_f 는 라스터 벽면법(높이 점프 × 풍향 투영)으로 산출한다. 고층이 밀집한 셀에서는 "
    "1 을 초과할 수 있으며 이는 정상이다.",
    "z0/zd 는 Macdonald et al.(1998) 형태계수법을 **100m 셀 단위**로 적용한 값이다. "
    "원식은 균질한 근린 규모(수백 m~1km) 배열을 전제하므로, 고층 1동이 지배하는 셀에서는 "
    "z0 가 수십 m 로 과대 산출될 수 있다. 근린 규모 해석 시 여러 셀을 평균해 사용하라.",
    "z0/zd 의 특성높이 H 는 면적가중 평균높이(h_area_weighted_mean)를 쓴다. "
    "zd 는 lambda_p 만의 함수이므로 8방위 값이 모두 동일하다(형식 통일 목적).",
    "aqi 는 US EPA breakpoint(현행표, PM2.5 는 2024 개정)로 정규화한 값이며 구현은 "
    "저장소 루트 aqi.py 한 곳뿐이다(웹/데이터셋/프론트 공용). "
    "원 breakpoint 는 24h/8h/1h 평균 기준이므로, 서울(실시간 1시간)·뉴욕(연평균)을 "
    "**같은 색스케일로 비교**하기 위한 근사 정규화로만 해석해야 한다(air_measure 참조). "
    "⚠ 두 사이트의 평균화 시간이 달라 편향 방향이 반대다(서울 1h>8h 상향, 뉴욕 연평균<24h 하향). "
    "서울 41~87 vs 뉴욕 33~40 의 격차 중 상당 부분은 대기질 차이가 아니라 산정방식 인공물이므로 "
    "도시 간 절대 비교를 결론의 근거로 삼지 말 것.",
    "대기질 값은 셀이 속한 행정/통계 단위(자치구·커뮤니티 디스트릭트) 전체의 대표값이며 "
    "셀 단위 실측이 아니다. 형태-대기질 상관 분석 시 공간 자기상관에 주의하라. "
    "실제로 한 사이트 안에 들어오는 단위 수가 매우 적어(강남 2개 자치구, 브롱크스 4개 CD) "
    "aqi/pm25/no2/o3 는 사실상 계단형 상수다 — 셀 단위 회귀의 설명변수로 쓸 수 없다.",
    "district_name/aqi/pm25/no2/o3 가 공란인 셀이 있다. 셀 중심이 어느 단위 폴리곤에도 "
    "들지 않은 경우이며 결측을 보간하지 않았다. nyc_bronx 는 676셀 중 131셀(19.4%)이 "
    "여기 해당하는데, 도메인 북서쪽 Bronx Park(동물원·식물원) 구역이 NYC 의 공원 전용 "
    "유사 CD(boro_cd 226 등)라 수집 대상인 boro_cd 201~212 에서 제외되기 때문이다. "
    "해당 셀들은 lambda_p 평균 0.037, 65셀은 건물 0동으로 실제 공원이 맞다.",
    "도메인 최외곽 셀은 반경 밖 건물이 원자료에 아예 없어 풍상 fetch 가 인위적으로 열려 "
    "있다. 실측상 최외곽 링의 ventilation_index 가 계통적으로 부풀지는 않았으나"
    "(v3: 강남 링0 1.032 < 내부 1.060, 브롱크스 링0 1.201 < 내부 1.232 — 링0 는 밀도 "
    "자체가 낮다. v2 도 각각 1.076<1.122, 1.186<1.224 로 같은 방향), 엄밀한 분석에서는 "
    "최외곽 1~2 링을 제외하는 것을 권장한다.",
]

BLD_CAVEATS = [
    "좌표계·단위는 morphology_cells 와 동일(로컬미터, 동 +x, 남 +z).",
    "x,z 는 발자국 다각형의 면적가중 중심이다.",
    "n_neighbors_50m 및 이웃 통계는 **중심점 간 거리** 50m 기준이며 외벽 간 거리가 아니다. "
    "또한 도메인(사이트 반경) 밖 건물은 집계에서 제외되므로 경계 부근 값은 과소평가된다.",
    "⚠⚠ [최우선] **seoul_gangnam 의 height_m 73.51%(3,361/4,572행, height_source="
    "'default_fallback')는 실측이 아니라 9.90 m 상수 대체값이다.** OSM 에 height 태그도 "
    "building:levels 태그도 없을 때 fetch_data.parse_height 가 3층×3.3 m = 9.9 m 를 "
    "돌려주기 때문이다(height_m 이 정확히 9.90 m 인 행은 3,368행 = 73.67% 이고, 그중 7행은 "
    "levels='3' 이 명시돼 osm_levels 로 분류된다). 그 결과 강남 높이는 "
    "p5=p25=p50=9.90 m, 고유값 169개뿐인 계단형 분포다(평균 19.63 m, p95 69.00 m, "
    "최대 204.00 m 는 실측 태그가 있는 상위 26%가 만든다). "
    "→ **강남 높이 중앙값 9.90 m 를 도시 대표 높이로 인용하지 말라.** 두 도시 높이를 비교할 "
    "때는 상위 분포(p95, 최대, h_area_weighted_mean, lambda_f)처럼 실측값이 지배하는 지표를 "
    "쓰고, 중앙값·p25·최빈값 비교는 무효로 간주하라. 분석 시 height_imputed==0 으로 필터링해 "
    "민감도를 확인할 것을 권장한다.",

    "nyc_bronx 의 height_m 은 NYC Building Footprints 의 height_roof(ft)×0.3048 이며 "
    "**사진측량(photogrammetry) 기반 실측이다 — LiDAR 가 아니다.** (같은 데이터셋에서 LiDAR "
    "유래인 것은 ground_elevation 쪽이며 본 CSV 의 base_elev_m 계열이다.) 문서·논문에서 "
    "브롱크스 높이를 'LiDAR 실측'이라고 쓰지 말 것. 상수 대체는 29동(0.31%)뿐인데, 이는 "
    "sources_nyc.py 가 height_roof 결측 또는 ≤0.5 m 인 건물에 같은 9.9 m 폴백을 적용한 "
    "결과다(height_source='default_fallback').",

    "height_source 판정은 **사후 추정**이며 근사다. buildings.json 에 OSM 의 `levels` 원문은 "
    "보존돼 있지만 `height` 태그 원문은 보존돼 있지 않기 때문에, height==9.9 이고 levels 가 "
    "공란인 건물을 'default_fallback' 으로 판정한다. 따라서 **height=9.9 를 명시한 OSM 건물은 "
    "'default_fallback' 으로 오분류된다.** 오분류 상한은 작다(강남에서 height==9.9 인 3,399동 "
    "중 3,392동 = 99.8%가 levels 공란). NYC 도 실제 옥상고가 정확히 9.90 m(32.48 ft)인 건물은 "
    "구분되지 않는다. 'osm_levels' 는 층수×3.3 m 환산이므로 **실측이 아니다** — "
    "height_imputed==0 을 '실측'과 동일시하지 말라. 엄밀히 실측인 것은 "
    "height_source=='measured' 뿐이다.",

    "year_built 는 **seoul_gangnam 전 행(4,572/4,572 = 100%) 결측**이다. OSM 수집 시 준공연도 "
    "태그를 가져오지 않았기 때문이며, 사실상 nyc_bronx 전용 컬럼이다(브롱크스 결측 "
    "158/9,239 = 1.71%, 범위 1800~2026). 건축연한을 도시 간 비교 변수로 쓸 수 없다.",

    "height_m 은 서울 OSM 태그 기반 추정, 뉴욕은 height_roof(피트)×0.3048 이다 — 출처가 다르다.",
]


def _schema(title, desc, cols, caveats):
    props = {}
    for name, typ, unit, d, src in cols:
        props[name] = {"type": [typ, "null"], "unit": unit, "description": d, "source": src}
    return {
        "$schema": "http://json-schema.org/draft-07/schema#",
        "title": title,
        "description": desc,
        "type": "object",
        "note": "CSV 1행 = 이 객체 1개. 결측은 빈 문자열로 기록된다.",
        "caveats": caveats,
        "references": [
            "Macdonald, R.W., Griffiths, R.F., Hall, D.J. (1998) An improved method for the "
            "estimation of surface roughness of obstacle arrays. Atmos. Environ. 32(11), "
            "1857-1864. doi:10.1016/S1352-2310(97)00403-2  — zd/H, z0/H 식과 A=4.43, "
            "beta=1.0(staggered array, Hall et al. 1996 풍동자료 적합), Cd=1.2, kappa=0.4",
            "Grimmond, C.S.B., Oke, T.R. (1999) Aerodynamic properties of urban areas derived "
            "from analysis of surface form. J. Appl. Meteorol. 38, 1262-1292. — lambda_p/lambda_f 정의",
            "US EPA, 40 CFR Part 58 Appendix G (AQI); PM2.5 breakpoint 2024 개정 반영",
            "본 프로젝트 논문 paper/논문.md 3.2(진단모델), 3.5(C ∝ 1/U 정체 잠재도)",
        ],
        "columnOrder": [c[0] for c in cols],
        "properties": props,
        "required": [c[0] for c in cols[:2]],
    }


def write_schemas():
    os.makedirs(SCHEMA_DIR, exist_ok=True)
    C.jdump(os.path.join(SCHEMA_DIR, "morphology_cells.schema.json"), _schema(
        "morphology_cells",
        "도시형태 × 진단형 풍속 격자 연구 데이터셋 (기본 100m 셀). 사이트별로 "
        "dataset/out/<site_id>_morphology.csv 1개가 이 스키마를 따른다.",
        morphology_columns(), CELL_CAVEATS))
    C.jdump(os.path.join(SCHEMA_DIR, "buildings.schema.json"), _schema(
        "buildings",
        "건물 단위 형태 지표 연구 데이터셋. 사이트별로 "
        "dataset/out/<site_id>_buildings.csv 1개가 이 스키마를 따른다.",
        buildings_columns(), BLD_CAVEATS))
    print(f"  schema -> {SCHEMA_DIR}/morphology_cells.schema.json, buildings.schema.json")


# ================================================================ CSV 유틸
def fmt(v, name=""):
    """CSV 셀 문자열. 결측(None/NaN/Inf)은 공란. 위경도만 고정 7자리(≈1cm)."""
    if v is None:
        return ""
    if isinstance(v, (float, np.floating)):
        f = float(v)
        if not math.isfinite(f):
            return ""
        return f"{f:.7f}" if name in ("lat", "lon") else f"{f:.6g}"
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    return str(v)


def write_csv(path, cols, rows):
    names = [c[0] for c in cols]
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(names)
        for r in rows:
            w.writerow([fmt(r.get(n), n) for n in names])


def detect_degenerate(cols, rows):
    """분산이 0 인(전 행 동일 문자열) 컬럼을 **생성 시점에 실측으로** 찾아낸다.

    하드코딩하지 않는 이유: 어떤 s_*_h{h}_* 슬라이스가 퇴화하는지는 사이트의 최고
    건물높이에 따라 달라지고(브롱크스 h90 은 전부 상수, 강남은 아님), 대기질 상수화도
    사이트에 들어온 행정단위 수에 좌우된다. 데이터가 바뀌면 목록도 따라 바뀌어야 한다.

    비교는 **CSV 에 실제로 기록되는 포맷 문자열**로 한다(fmt 와 동일). 따라서 전 행
    결측(빈 문자열)인 컬럼도 퇴화로 잡힌다 — 회귀에 넣으면 안 되는 것은 마찬가지다.

    반환: (이름 목록, {이름: 그 상수값}) — 값은 CSV 문자열 그대로.
    """
    names = [c[0] for c in cols]
    deg, vals = [], {}
    if not rows:
        return deg, vals
    for n in names:
        first = fmt(rows[0].get(n), n)
        if all(fmt(r.get(n), n) == first for r in rows):
            deg.append(n)
            vals[n] = first
    return deg, vals


# ================================================================ 사이트 처리
def district_lookup(site, districts):
    """(x,z) 로컬미터 배열 -> district 레코드 index 배열(-1=없음).

    districts.rings 는 **대기 중심** 기준 로컬미터이므로 건물 중심 기준 좌표를 변환한다.
    """
    bc = site["meta"]["building"]["center"]
    ac = site["meta"]["air"]["center"]
    b0 = (bc["lat"], bc["lon"])
    a0 = (ac["lat"], ac["lon"])
    norm = [C.normalize_district(d) for d in districts]
    boxes = []
    for d in norm:
        rings = d.get("rings") or []
        boxes.append(C.rings_bbox(rings) if rings else None)

    def lookup(x, z):
        ax, az = C.local_to_local(x, z, b0, a0)
        out = np.full(np.shape(ax), -1, dtype=int)
        for k, d in enumerate(norm):
            bb = boxes[k]
            if bb is None:
                continue
            cand = (ax >= bb[0]) & (ax <= bb[2]) & (az >= bb[1]) & (az <= bb[3]) & (out < 0)
            if not cand.any():
                continue
            hit = np.zeros(out.shape, dtype=bool)
            hit[cand] = C.points_in_rings(ax[cand], az[cand], d["rings"])
            out[hit] = k
        return out
    return lookup, norm


def build_site(site_id, grid_m=100.0, raster_target=4.0, dry=False, sampler=None):
    t_all = time.time()
    sampler = sampler or SAMPLER
    site = C.load_site(site_id)
    meta, blds, terrain, districts = site["meta"], site["buildings"], site["terrain"], site["districts"]
    label = meta["site"].get("label", site_id)
    tag = " [레거시 web/data 폴백]" if site["legacy"] else ""
    R = float(meta["building"].get("radius_m") or 1300.0)
    if dry:
        R = 400.0
    ncell = int(math.ceil(2 * R / grid_m))
    half = ncell * grid_m / 2.0
    sub = max(1, int(round(grid_m / raster_target)))
    rdx = grid_m / sub
    nx = nz = ncell * sub
    print(f"\n=== {site_id} ({label}){tag} ===")
    print(f"  건물 {len(blds)}동 / 지구 {len(districts)}개 / 도메인 {2*half:.0f}m")
    print(f"  격자 {ncell}x{ncell} (셀 {grid_m:.0f}m) / 라스터 {nx}x{nz} (dx {rdx:.2f}m)")
    print(f"  건물높이 샘플러: {SAMPLER_LABEL[sampler]}   (지형은 항상 bilinear)")

    # ---- 도메인 내 건물 선별 + 라스터화
    sel, cents = [], []
    for i, b in enumerate(blds):
        fp = b.get("footprint") or []
        if len(fp) < 3:
            continue
        cx, cz = C.poly_centroid(fp)
        if abs(cx) <= half and abs(cz) <= half:
            sel.append((i, b))
            cents.append((cx, cz))
    cents = np.asarray(cents, dtype=float) if cents else np.zeros((0, 2))
    print(f"  도메인 내 건물 {len(sel)}동 — 라스터화 …")
    H, occ = C.rasterize_buildings([b for _, b in sel], -half, -half, nx, nz, rdx)
    agg = Agg(ncell, sub)
    cell_area = grid_m * grid_m

    # ---- 형태 지표
    fp_area = agg.sum(occ) * rdx * rdx
    lambda_p = np.clip(fp_area / cell_area, 0.0, 1.0)
    built_vol = agg.sum(H) * rdx * rdx
    with np.errstate(divide="ignore", invalid="ignore"):
        h_aw = np.where(fp_area > 0, built_vol / np.where(fp_area > 0, fp_area, 1), np.nan)

    # 건물 중심 귀속 통계
    n_b = np.zeros((ncell, ncell), dtype=int)
    h_sum = np.zeros((ncell, ncell))
    h_sq = np.zeros((ncell, ncell))
    h_mx = np.zeros((ncell, ncell))
    heights = np.array([float((b.get("height") or 0.0)) for _, b in sel])
    if len(sel):
        ci = np.clip(((cents[:, 0] + half) / grid_m).astype(int), 0, ncell - 1)
        cj = np.clip(((cents[:, 1] + half) / grid_m).astype(int), 0, ncell - 1)
        flat = cj * ncell + ci
        n_b = np.bincount(flat, minlength=ncell * ncell).reshape(ncell, ncell)
        h_sum = np.bincount(flat, weights=heights, minlength=ncell * ncell).reshape(ncell, ncell)
        h_sq = np.bincount(flat, weights=heights ** 2, minlength=ncell * ncell).reshape(ncell, ncell)
        mx = np.zeros(ncell * ncell)
        np.maximum.at(mx, flat, heights)
        h_mx = mx.reshape(ncell, ncell)
    with np.errstate(divide="ignore", invalid="ignore"):
        h_mean = np.where(n_b > 0, h_sum / np.where(n_b > 0, n_b, 1), np.nan)
        h_std = np.sqrt(np.maximum(0.0, np.where(
            n_b > 0, h_sq / np.where(n_b > 0, n_b, 1) - np.nan_to_num(h_mean) ** 2, np.nan)))
    h_max = np.where(n_b > 0, h_mx, np.nan)

    # 전면면적지수 + Macdonald 형태계수
    walls = frontal_area_walls(H, agg, rdx)
    H_ref = np.where(np.isfinite(h_aw) & (h_aw > 0), h_aw, np.nan)   # 특성높이 = 면적가중 평균
    lam_f, z0, zd = {}, {}, {}
    for d in DIRS:
        lf = lambda_f_for(d, walls, cell_area)
        lam_f[d] = lf
        zdh = C.macdonald_zd_over_h(lambda_p)
        z0h = C.macdonald_z0_over_h(lambda_p, lf)
        zd[d] = np.where(np.isfinite(H_ref), zdh * H_ref, np.nan)
        z0[d] = np.where(np.isfinite(H_ref), z0h * H_ref, np.nan)

    # 지형 — ⚠ **연속면이므로 bilinear 가 옳다.** 건물 옥상고 격자(_sample_off)와는
    # 완전히 분리된 경로이며, v3 샘플러 교체의 영향을 받지 않는다(common.sample_terrain).
    xs = -half + (np.arange(nx) + 0.5) * rdx
    zs = -half + (np.arange(nz) + 0.5) * rdx
    XR, ZR = np.meshgrid(xs, zs)
    TR = C.sample_terrain(terrain, XR, ZR)
    t_mean = agg.sum(TR) / (sub * sub)
    t_std = np.sqrt(np.maximum(0.0, agg.sum(TR ** 2) / (sub * sub) - t_mean ** 2))

    # ---- 진단모델 풍속장 (라스터 전체 1회 계산 → 셀 집계)
    Hy = np.ascontiguousarray(H[::-1])       # +y=북 행순서로 뒤집기
    wind = {}
    total = len(SLICES) * len(DIRS)
    k = 0
    t0 = time.time()
    for h in SLICES:
        for d in DIRS:
            k += 1
            Sy = speedup_field_vec(Hy, rdx, wind_dir_deg=float(d), slice_h=float(h), smp=sampler)
            S = Sy[::-1]
            wind[(h, d)] = cell_stats(agg, S)
            el = time.time() - t0
            print(f"  풍속장 {k:2d}/{total}  h={h:>2}m dir={d:>3}°  "
                  f"({el:5.1f}s, 남은 ~{el/k*(total-k):5.1f}s)", flush=True)

    # 환기/정체
    vent = np.nanmean(np.stack([wind[(2, d)][0] for d in DIRS]), axis=0)
    with np.errstate(invalid="ignore"):
        stag = 1.0 / np.maximum(vent, 0.05)

    # ---- 대기질 귀속
    lookup, dnorm = district_lookup(site, districts)
    cxs = -half + (np.arange(ncell) + 0.5) * grid_m
    CX, CZ = np.meshgrid(cxs, cxs)          # CX[cj,ci]=x(동), CZ[cj,ci]=z(남)
    didx = lookup(CX, CZ) if dnorm else np.full((ncell, ncell), -1)
    unproj = C.make_unprojector(meta["building"]["center"]["lat"], meta["building"]["center"]["lon"])
    LON, LAT = unproj(CX, CZ)
    measure = meta["air"].get("measure", "")
    air_at = str(meta["air"].get("measuredAt") or "")
    air_src = str(meta["air"].get("source") or "")

    # ---- 셀 행 구성
    rows = []
    for cj in range(ncell):
        for ci in range(ncell):
            k = didx[cj, ci]
            dd = dnorm[k] if k >= 0 else {}
            r = {
                "site": site_id, "cell_i": ci, "cell_j": cj,
                "x_center": CX[cj, ci], "z_center": CZ[cj, ci],
                "lat": LAT[cj, ci], "lon": LON[cj, ci],
                "n_buildings": int(n_b[cj, ci]), "footprint_area_m2": fp_area[cj, ci],
                "lambda_p": lambda_p[cj, ci], "h_mean": h_mean[cj, ci],
                "h_max": h_max[cj, ci], "h_std": h_std[cj, ci],
                "h_area_weighted_mean": h_aw[cj, ci], "built_volume_m3": built_vol[cj, ci],
                "terrain_elev_mean": t_mean[cj, ci], "terrain_elev_std": t_std[cj, ci],
                "ventilation_index": vent[cj, ci], "stagnation_potential": stag[cj, ci],
                "district_name": dd.get("name", ""), "aqi": dd.get("aqi"),
                "pm25": dd.get("pm25"), "no2": dd.get("no2"), "o3": dd.get("o3"),
                "air_measure": measure,
                "air_observed_at": air_at, "air_source": air_src,
            }
            for d in DIRS:
                t = DIR_TAG[d]
                r[f"lambda_f_{t}"] = lam_f[d][cj, ci]
                r[f"z0_{t}"] = z0[d][cj, ci]
                r[f"zd_{t}"] = zd[d][cj, ci]
            for h in SLICES:
                for d in DIRS:
                    m, s, mn, mxv = wind[(h, d)]
                    t = f"h{h}_d{DIR_TAG[d]}"
                    r[f"s_mean_{t}"] = m[cj, ci]
                    r[f"s_std_{t}"] = s[cj, ci]
                    r[f"s_min_{t}"] = mn[cj, ci]
                    r[f"s_max_{t}"] = mxv[cj, ci]
            rows.append(r)

    # ---- 건물 단위
    brows = build_building_rows(site_id, sel, cents, heights, lookup, dnorm, unproj)

    os.makedirs(OUT_DIR, exist_ok=True)
    suffix = "_dry" if dry else ""
    mcols, bcols = morphology_columns(), buildings_columns()
    p1 = os.path.join(OUT_DIR, f"{site_id}{suffix}_morphology.csv")
    p2 = os.path.join(OUT_DIR, f"{site_id}{suffix}_buildings.csv")
    write_csv(p1, mcols, rows)
    write_csv(p2, bcols, brows)

    # --- 기계가 읽을 수 있는 결함 표시 (전부 생성 시점 실측)
    deg_cells, deg_vals = detect_degenerate(mcols, rows)
    deg_blds, degb_vals = detect_degenerate(bcols, brows)
    hs_counts = {k: 0 for k in HEIGHT_SOURCES}
    for r in brows:
        hs_counts[r["height_source"]] = hs_counts.get(r["height_source"], 0) + 1
    n_imp = sum(r["height_imputed"] for r in brows)
    nb = max(1, len(brows))

    C.jdump(os.path.join(OUT_DIR, f"{site_id}{suffix}_morphology.columns.json"), {
        "site": site_id, "grid_m": grid_m, "raster_dx_m": rdx,
        "domain_m": 2 * half, "cells": ncell * ncell, "buildings": len(sel),
        "slices_m": SLICES, "directions_deg": DIRS,
        "model": {"name": f"diagnostic wind model {SAMPLER_MODE[sampler]}",
                  "params": dict(DM_P),
                  "source": "research/validation/diagnostic_model.py",
                  "height_sampler": sampler,
                  "height_sampler_label": SAMPLER_LABEL[sampler],
                  "terrain_sampler": "bilinear",
                  "sampler_note":
                      "건물 옥상고 격자 H 는 계단형이다. v3 는 차폐질의를 격자순회"
                      "(Amanatides-Woo DDA)로 **해석적으로** 푼다: 광선이 지나는 셀을 "
                      "빠짐없이 방문하므로 첫 차폐셀의 참 옥상고 h 와 그 벽면까지의 "
                      "정확한 거리 d 를 둘 다 얻는다. bilinear(v2)는 건물 경계마다 폭 dx 의 "
                      "인공 램프를 만들어 Δh 와 후류길이 L_w=k_w·Δh 를 붕괴시켰고, 결과가 "
                      "레이마칭 스텝 d_step 에 좌우되는 미수렴 상태였다. 지형(terrain)은 "
                      "연속면이라 bilinear 그대로다 — 두 경로는 분리돼 있다. "
                      "파라미터는 하나도 바뀌지 않았다(위 params 는 v2 와 동일).",
                  "step_params_unused":
                      "params 의 d_step·lat_step 은 v3(exact)에서 **읽히지 않는다** — "
                      "해석적 광선추적에는 스텝이 없다. v2/v3n 재현을 위해 목록에만 남겼다. "
                      "즉 v3 는 v2 대비 자유파라미터가 2개 적다.",
                  "sampler_switch": "python dataset/build_morphology.py --sampler bilinear "
                                    "(v2 레거시) / --sampler nearest (v3n 중간단계) 로 "
                                    "대조 재현할 수 있다."},

        "air_measured_at": air_at,
        "air_source": air_src,
        "air_measure": measure,
        "air_note": "aqi/pm25/no2/o3 는 air_measured_at 시점의 단일 스냅샷이며 "
                    "이 파일의 생성일과 무관하다. 시계열 해석에 쓰지 말 것.",

        "degenerate_columns": deg_cells,
        "degenerate_column_values": deg_vals,
        "degenerate_columns_note":
            f"이 CSV 에서 **전 행 값이 동일한**(분산 0) 컬럼 {len(deg_cells)}개. "
            "하드코딩이 아니라 생성 시점에 전수 검사해 채운 것이다. 회귀·상관 분석의 "
            "설명변수로 쓸 수 없다. s_*_h{h}_* 가 여기 들어오면 도메인에 (h+4) m 를 넘는 "
            "건물이 없어 차폐 대상 자체가 없었다는 뜻이다(예: nyc_bronx 최고 63.94 m "
            "< h90 임계 94 m → h90 슬라이스 32열 전부 1.0/0.0).",

        "inactive_params": {
            "a_rf": "slice_h=2 m 에서 조건 6<here<=slice_h+4 가 공집합이라 항상 0. "
                    "즉 ventilation_index/stagnation_potential(2 m 슬라이스 정의)은 "
                    "진단모델 4개 항 중 옥상 가속항이 꺼진 채 계산된다. 실측 roof 항 "
                    "mean=0.000000, >0 셀 0.00%. 10 m 슬라이스에서는 정상 동작한다. "
                    "**v3 샘플러 교체와 무관하게 동일하다**(부등식 자체의 문제)."
        },
        "biased_params": {
            "h0": f"후류항 정규화 높이 {DM_P['h0']} m. 평균 옥상고가 이보다 훨씬 낮은 "
                  "저층 도시에서는 min(1, Δh/h0) 가 0 에 가까워 감속이 소멸하고, "
                  "결과적으로 저층·고밀 사이트의 ventilation_index 가 과대평가된다. "
                  "이 때문에 corr(lambda_p, ventilation_index) 가 두 사이트 모두 "
                  "양(+)으로 나오며 이는 물리와 부호가 반대다. "
                  "**v3(exact) 로 바꿔도 이 결함은 남는다** — 완화만 되고 부호는 "
                  "그대로다(브롱크스 첫 차폐 Δh 가 v3 에서도 10 m 안팎, Δh/h0≈0.1). "
                  "판별 실측값은 dataset/out/sampler_comparison.json 에 있다. "
                  "즉 부호 역전은 샘플러 버그의 증상이 아니라 별개의 실재 결함이다. "
                  "h0 재보정은 이번 라운드에서 적용하지 않았다."
        },
        "sampler_change_v3": {
            "changed": "건물 옥상고 격자 H 의 차폐질의를 bilinear+스텝마칭 -> "
                       "exact(격자순회 해석해)로 교체",
            "unchanged": ["모델 파라미터 P 전체", "지형 샘플링(common.sample_terrain, bilinear)",
                          "격자·집계·컬럼 구성"],
            "why": "H 는 계단형이라 bilinear 가 건물 경계마다 폭 dx 의 인공 램프를 만든다. "
                   "차폐 판정이 램프 위에서 걸리면 Δh 와 L_w=k_w·Δh 가 붕괴해 결과가 "
                   "d_step 에 좌우되는 미수렴 상태가 된다. 최근접(v3n)은 Δh 만 고치고 "
                   "거리 d 는 여전히 스텝 배수로 양자화되므로, 거리까지 정확한 "
                   "격자순회 해석해(exact)를 채택했다 — 스텝 파라미터가 사라진다.",
            "changed_columns": "U/U0 계열(s_mean/s_std/s_min/s_max) + ventilation_index "
                               "+ stagnation_potential 만. 나머지 컬럼과 buildings.csv 는 "
                               "바이트 단위로 v2 와 동일하다(생성 시점 전수 대조 확인).",
            "free_params_removed": ["d_step", "lat_step"],
            "reproduce_v2": "python dataset/build_morphology.py --sampler bilinear",
            "reproduce_v3n": "python dataset/build_morphology.py --sampler nearest",
            "evidence": "dataset/model_v3.py / dataset/out/summary_v3.md, "
                        "본 저장소 dataset/out/summary_morphology.md 의 v2↔v3 대조표",
        },

        "buildings_file": os.path.basename(p2),
        "height_source_counts": hs_counts,
        "height_source_fractions": {k: round(v / nb, 6) for k, v in hs_counts.items()},
        "height_imputed_count": int(n_imp),
        "height_imputed_fraction": round(n_imp / nb, 6),
        "height_source_note":
            "<site>_buildings.csv 의 height_source 분포(행 수). 'measured' 만이 실측이며 "
            "NYC height_roof 기반 **사진측량**이다(LiDAR 아님). 'osm_levels' 는 층수×3.3 m "
            "환산 추정, 'default_fallback' 은 태그 부재 시 3층×3.3 m = 9.9 m 상수 대체다. "
            "판정은 buildings.json 의 bin/levels/height 로 한 사후 근사다(schema caveats 참조).",
        "degenerate_columns_buildings": deg_blds,
        "degenerate_column_values_buildings": degb_vals,

        "caveats": CELL_CAVEATS,
        "buildings_caveats": BLD_CAVEATS,
        "columns": [{"name": n, "type": t, "unit": u, "description": d, "source": s}
                    for n, t, u, d, s in mcols],
        "buildings_columns": [{"name": n, "type": t, "unit": u, "description": d, "source": s}
                              for n, t, u, d, s in bcols],
    })
    print(f"  -> {p1}  ({len(rows)}행 x {len(mcols)}열)")
    print(f"  -> {p2}  ({len(brows)}행 x {len(bcols)}열)")
    print(f"  height_source: " + ", ".join(
        f"{k}={hs_counts[k]}({hs_counts[k]/nb*100:.2f}%)" for k in HEIGHT_SOURCES))
    print(f"  퇴화(분산 0) 컬럼: 셀 {len(deg_cells)}개, 건물 {len(deg_blds)}개")
    print(f"  총 {time.time()-t_all:.1f}s")
    return {"cells": rows, "buildings": brows, "mcols": mcols, "bcols": bcols,
            "lambda_p": lambda_p, "paths": (p1, p2)}


def build_building_rows(site_id, sel, cents, heights, lookup, dnorm, unproj):
    """건물 단위 형태 지표 행 생성 (이웃 통계는 중심간 거리 50m 기준)."""
    n = len(sel)
    if n == 0:
        return []
    nn = np.zeros(n, dtype=int)
    nh_sum = np.zeros(n)
    nh_max = np.zeros(n)
    step = 512
    for a in range(0, n, step):
        b = min(n, a + step)
        d2 = ((cents[a:b, 0][:, None] - cents[None, :, 0]) ** 2 +
              (cents[a:b, 1][:, None] - cents[None, :, 1]) ** 2)
        m = d2 <= 50.0 ** 2
        m[np.arange(b - a), np.arange(a, b)] = False       # 자기 제외
        nn[a:b] = m.sum(axis=1)
        nh_sum[a:b] = (m * heights[None, :]).sum(axis=1)
        nh_max[a:b] = np.where(m, heights[None, :], -np.inf).max(axis=1)
    didx = lookup(cents[:, 0], cents[:, 1]) if dnorm else np.full(n, -1)
    lon, lat = unproj(cents[:, 0], cents[:, 1])
    hsrc = [height_source_of(b) for _, b in sel]

    rows = []
    for k, (idx, b) in enumerate(sel):
        fp = b["footprint"]
        A = C.poly_area(fp)
        Pm = C.poly_perimeter(fp)
        rows.append({
            "site": site_id, "idx": idx,
            "lat": lat[k], "lon": lon[k],
            "x": cents[k, 0], "z": cents[k, 1],
            "height_m": heights[k],
            "height_source": hsrc[k],
            "height_imputed": 1 if hsrc[k] == "default_fallback" else 0,
            "base_elev_m": b.get("baseElevation"),
            "footprint_area_m2": A, "perimeter_m": Pm,
            "compactness": (4 * math.pi * A / (Pm * Pm)) if Pm > 0 else None,
            "n_neighbors_50m": int(nn[k]),
            "mean_neighbor_height_m": (nh_sum[k] / nn[k]) if nn[k] else None,
            "max_neighbor_height_m": (nh_max[k] if nn[k] else None),
            "district": dnorm[didx[k]]["name"] if didx[k] >= 0 else "",
            "year_built": b.get("yearBuilt"),
        })
    return rows


# ================================================================ 검증
def _inf_columns(rows, cols):
    """Inf 가 섞인 컬럼명 집합 (NaN 은 정상 결측이므로 통과)."""
    names = [c[0] for c in cols]
    return {n for r in rows for n in names
            if isinstance(r.get(n), (float, np.floating)) and math.isinf(float(r[n]))}


def validate(res):
    """Inf 누수, λp 범위, 풍속비 범위, 식별자 결측 점검. 문제 목록을 반환."""
    bad = []
    lp = res["lambda_p"]
    if not np.all(np.isfinite(lp)):
        bad.append("lambda_p 에 NaN/Inf")
    elif lp.min() < -1e-9 or lp.max() > 1 + 1e-9:
        bad.append(f"lambda_p 범위 이탈 [{lp.min():.4f}, {lp.max():.4f}]")

    for kind, rk, ck in (("셀", "cells", "mcols"), ("건물", "buildings", "bcols")):
        infs = _inf_columns(res[rk], res[ck])
        if infs:
            bad.append(f"{kind} 컬럼 Inf: {sorted(infs)}")

    # 식별자(사이트/좌표)는 절대 결측이면 안 된다
    for r in res["cells"]:
        if not r["site"] or any(not np.isfinite(r[k]) for k in ("x_center", "z_center", "lat", "lon")):
            bad.append("셀 식별자(site/좌표) 결측")
            break

    # 모든 풍속 통계가 [S_min, S_max] 안인지
    lo, hi = DM_P["S_min"] - 1e-6, DM_P["S_max"] + 1e-6
    keys = [f"s_{s}_h{h}_d{DIR_TAG[d]}"
            for s in ("mean", "std", "min", "max") for h in SLICES for d in DIRS]
    v = np.array([[r[k] for k in keys] for r in res["cells"]], dtype=float)
    fin = v[np.isfinite(v)]
    sk = np.array([[r[k] for k in keys if "_std_" not in k] for r in res["cells"]], dtype=float)
    sk = sk[np.isfinite(sk)]
    if len(sk) and (sk.min() < lo or sk.max() > hi):
        bad.append(f"풍속비 범위 이탈 [{sk.min():.3f}, {sk.max():.3f}]")
    if len(fin) < v.size * 0.5:
        bad.append(f"풍속 통계 결측 과다 ({v.size - len(fin)}/{v.size})")
    return bad


def main():
    ap = argparse.ArgumentParser(description="도시형태 × 풍속 연구용 격자 데이터셋 생성")
    ap.add_argument("--site", help="사이트 id (생략 시 전체)")
    ap.add_argument("--grid", type=float, default=100.0, help="셀 크기 (m, 기본 100)")
    ap.add_argument("--raster", type=float, default=4.0, help="목표 라스터 간격 (m, 기본 4)")
    ap.add_argument("--dry-run", action="store_true", help="400m 축소 도메인으로 빠른 검증")
    ap.add_argument("--schema-only", action="store_true", help="스키마 JSON 만 재생성")
    ap.add_argument("--sampler", choices=sorted(SAMPLERS), default=SAMPLER,
                    help="건물 높이격자 샘플러 (기본 exact=v3; nearest=v3n; bilinear=v2 대조). "
                         "지형 샘플링은 어느 쪽이든 항상 bilinear 다.")
    a = ap.parse_args()
    set_sampler(a.sampler)

    write_schemas()
    if a.schema_only:
        return 0

    sites = [a.site] if a.site else C.list_sites()
    print(f"대상 사이트: {sites}")
    problems = []
    for sid in sites:
        try:
            res = build_site(sid, a.grid, a.raster, a.dry_run, a.sampler)
        except FileNotFoundError as e:
            print(f"  ! {sid} 건너뜀: {e}")
            continue
        bad = validate(res)
        if bad:
            print("  ! 검증 실패: " + "; ".join(bad))
            problems += [f"{sid}: {b}" for b in bad]
        else:
            print("  검증 OK (Inf 누수 없음, λp∈[0,1], 풍속비∈[S_min,S_max], 식별자 완전)")
        if a.dry_run:
            preview(res)
    if problems:
        print("\n검증 문제:\n  " + "\n  ".join(problems))
        return 1
    return 0


def preview(res):
    """dry-run 시 상위 몇 행을 사람이 읽을 수 있게 출력."""
    keys = ["cell_i", "cell_j", "x_center", "z_center", "lat", "lon", "n_buildings",
            "lambda_p", "h_mean", "h_max", "lambda_f_270", "z0_270", "zd_270",
            "s_mean_h2_d270", "s_std_h2_d270", "ventilation_index",
            "stagnation_potential", "district_name", "aqi", "pm25"]
    rows = [r for r in res["cells"] if r["n_buildings"] > 0][:5]
    print("\n  --- 미리보기 (건물 있는 셀 5개) ---")
    for r in rows:
        print("   " + "  ".join(f"{k}={fmt(r[k])}" for k in keys))
    b = res["buildings"][:3]
    bk = ["idx", "x", "z", "height_m", "footprint_area_m2", "perimeter_m",
          "compactness", "n_neighbors_50m", "mean_neighbor_height_m", "district"]
    print("  --- 건물 3개 ---")
    for r in b:
        print("   " + "  ".join(f"{k}={fmt(r.get(k))}" for k in bk))


if __name__ == "__main__":
    raise SystemExit(main())
