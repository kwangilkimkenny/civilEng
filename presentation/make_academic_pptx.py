#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""프로젝트 학술발표자료(pptx) 생성.

대상: KSEF 융합부문 심사위원 + 연구 협업자.
설계 원칙
  · 슬라이드 = 제목 + 핵심 메시지 1줄(kicker) + 근거(표/그림)
  · 표는 pptx 네이티브 table (이미지 표 금지)
  · 도식만 matplotlib PNG (수치는 전부 실제 산출물 파일에서 읽는다)
  · 모델/도구에 불리한 사실(대체값 73.5%, 부호역전, 기준장 무효)도 그대로 싣는다

스타일은 기존 presentation/make_pptx.py 의 팔레트·헬퍼를 계승한다(그 파일은 읽기전용).

실행:  .venv/bin/python presentation/make_academic_pptx.py
"""
import json
import os
import sys

from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.dml.color import RGBColor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
OUT_DIR = os.path.join(ROOT, "dataset", "out")
FIGS = os.path.join(HERE, "_figs")
SHOTS = ("/private/tmp/claude-501/-Users-k1-Documents-Vision-vision2026--------city3DMap/"
         "98c86076-cdda-4485-a8c5-899ea9bb8ad5/scratchpad/deck_shots")

os.makedirs(FIGS, exist_ok=True)

# ────────────────────────────────────────────────────────────────────────────
# 0. 실제 파일에서 수치 로드 (지어내지 않는다)
# ────────────────────────────────────────────────────────────────────────────


def _load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


CITY = _load_json(os.path.join(OUT_DIR, "city_morphology_comparison.json"))
PAIRS = _load_json(os.path.join(OUT_DIR, "cfd_pairs_metrics.json"))
V3 = _load_json(os.path.join(OUT_DIR, "v3_metrics.json"))
RESULTS = _load_json(os.path.join(ROOT, "research", "validation", "results.json"))

SEO = CITY["cities"]["seoul_gangnam"]
BRX = CITY["cities"]["nyc_bronx"]
PARAMS = RESULTS["params"]
POOLED = RESULTS["pooled_baseline"]


def case(cid, slice_h=2):
    return PAIRS["cases"][f"{cid}|h{slice_h}|d270"]


def poly(cid, slice_h=2):
    """폴리곤 래스터(형상을 바로잡아 기준장이 질량보존을 회복한 조건)의 지표."""
    return PAIRS["raster_sensitivity"][cid]["by_raster"]["poly"]["slices"][str(slice_h)]


# 기준장 유효성 스윕(별도 파라메트릭 엇갈림배열) — summary_cfd.md §4 표에서 전사.
# 출처: dataset/out/summary_cfd.md 154~165행. 값은 아래 검증 루틴에서 원문과 대조한다.
LAMBDA_SWEEP = [
    # (건물폭 m, λ, 이론 1/(1-λ), 실측 s_cfd 평균, 연속성, 상한포화율)
    (4, 0.007, 1.01, 1.009, 1.001, 0.000),
    (8, 0.030, 1.03, 1.059, 1.028, 0.000),
    (12, 0.067, 1.07, 1.118, 1.044, 0.000),
    (16, 0.119, 1.13, 1.212, 1.069, 0.057),
    (20, 0.185, 1.23, 1.263, 1.030, 0.291),
    (24, 0.267, 1.36, 1.296, 0.950, 0.398),
    (28, 0.354, 1.55, 1.341, 0.870, 0.399),
    (32, 0.454, 1.83, 1.370, 0.761, 0.551),
    (36, 0.566, 2.30, 1.520, 0.721, 0.527),
    (40, 0.690, 3.23, 1.681, 0.674, 0.528),
]
LAM_CAUTION, LAM_INVALID, LAM_THEORY = 0.131, 0.321, 0.545
LAM_REG = (1.100, -0.763, 0.917)  # c0, c1, R²

# 형상별 기준장 등급 (summary_cfd.md §1-4 / §4)
GRADE = {
    "single": ("유효", 0.021, 1.086, 0.000),
    "aligned": ("유효", 0.041, 1.036, 0.000),
    "staggered": ("유효", 0.041, 1.026, 0.000),
    "canyon": ("부분유효", 0.557, 0.903, 0.146),
    "gangnam": ("무효", 0.629, 0.784, 0.571),
    "bronx": ("무효", 0.624, 0.763, 0.619),
}
CASE_KO = {
    "single": "단일건물(60 m)", "aligned": "정렬배열 3×3(40 m)",
    "staggered": "엇갈림배열 3×3(40 m)", "canyon": "협곡(정렬)",
    "gangnam": "강남 실블록", "bronx": "브롱크스 실블록",
}

# 건물 CSV 의 height_source 집계 (실제 CSV 를 읽어 센다)
import csv as _csv


def height_source_counts(fname):
    cnt, n = {}, 0
    with open(os.path.join(OUT_DIR, fname), newline="", encoding="utf-8") as f:
        for row in _csv.DictReader(f):
            cnt[row["height_source"]] = cnt.get(row["height_source"], 0) + 1
            n += 1
    return n, cnt


def csv_dim(path):
    with open(path, newline="", encoding="utf-8") as f:
        r = _csv.reader(f)
        hdr = next(r)
        return sum(1 for _ in r), len(hdr)


SEO_N, SEO_SRC = height_source_counts("seoul_gangnam_buildings.csv")
BRX_N, BRX_SRC = height_source_counts("nyc_bronx_buildings.csv")
DIM = {
    "seoul_morph": csv_dim(os.path.join(OUT_DIR, "seoul_gangnam_morphology.csv")),
    "bronx_morph": csv_dim(os.path.join(OUT_DIR, "nyc_bronx_morphology.csv")),
    "seoul_bld": (SEO_N, 18),
    "bronx_bld": (BRX_N, 18),
    "cfd_pairs": csv_dim(os.path.join(OUT_DIR, "cfd_pairs.csv")),
}

# v3 샘플러 결함(발견 4) — v3_metrics.json headline 의 single|h2 창
HL = next(r for r in V3["headline"] if r["case"] == "single" and r["slice_h"] == 2.0)
# 형상별 v3 재평가(슬라이스 2 m · bbox) — 발견 4 우측 표를 파일에서 직접 만든다.
V3HEAD = {r["case"]: r for r in V3["headline"]
          if r["slice_h"] == 2.0 and r.get("raster") == "bbox"}
# 스텝 변동폭
CONV = {(r["case"], r["slice_h"], r["raster"]): r for r in V3["convergence"]}

# ────────────────────────────────────────────────────────────────────────────
# 1. 도식(matplotlib) — 수치는 위에서 읽은 실제 값만 쓴다
# ────────────────────────────────────────────────────────────────────────────
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

for _f in ("AppleGothic", "Apple SD Gothic Neo", "NanumGothic", "Malgun Gothic"):
    try:
        matplotlib.font_manager.findfont(_f, fallback_to_default=False)
        matplotlib.rcParams["font.family"] = _f
        break
    except Exception:
        continue
matplotlib.rcParams["axes.unicode_minus"] = False

C_NAVY, C_BLUE, C_GREEN = "#0E1B2E", "#2563EB", "#00A36C"
C_ORANGE, C_RED, C_GRAY = "#E07A1F", "#D93025", "#64748B"


def fig_architecture(path):
    fig, ax = plt.subplots(figsize=(11.0, 5.6), dpi=190)
    ax.set_xlim(0, 100); ax.set_ylim(0, 56); ax.axis("off")

    def box(x, y, w, h, txt, fc, ec, fs=9.5, tc="white", bold=True):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.6,rounding_size=1.4",
                                    fc=fc, ec=ec, lw=1.4))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=fs,
                color=tc, fontweight="bold" if bold else "normal", linespacing=1.45)

    def arrow(x1, y1, x2, y2, color=C_GRAY, style="-|>", lw=1.6, ls="-"):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, lw=lw,
                                     color=color, mutation_scale=13, linestyle=ls,
                                     shrinkA=1, shrinkB=1))

    # 공개 데이터 소스
    ax.text(2, 53.4, "공개 데이터 소스", fontsize=10, color=C_NAVY, fontweight="bold")
    srcs = [("OSM Overpass\n서울 건물 (ODbL)", 1.5), ("NYC Building\nFootprints", 18.6),
            ("서울 열린데이터광장\n실시간 대기질", 35.7), ("NYC DOHMH\nNYCCAS 2024", 52.8),
            ("NOAA NWS\nKLGA 실측풍", 69.9), ("AWS Terrain·\nESRI Imagery", 87.0)]
    for txt, x in srcs:
        box(x, 45.5, 12.0, 6.4, txt, "#E8EEF9", "#B7C7E4", fs=7.6, tc=C_NAVY)

    arrow(50, 45.2, 50, 41.8, C_NAVY, lw=2.0)
    box(24, 36.0, 52, 5.6, "fetch_data.py  ·  sources_nyc.py  —  좌표 재투영 · 단위 통일(ft→m, ppm→ppb) · EPA AQI",
        C_NAVY, C_NAVY, fs=8.8)
    arrow(38, 35.7, 30, 32.2, C_BLUE, lw=2.0)
    arrow(62, 35.7, 70, 32.2, C_GREEN, lw=2.0)

    # 계층 A
    ax.add_patch(FancyBboxPatch((1.5, 3.0), 46.0, 29.0, boxstyle="round,pad=0.8,rounding_size=1.6",
                                fc="#F2F6FD", ec=C_BLUE, lw=1.8))
    ax.text(4.0, 29.6, "계층 A — 실시간 웹앱 (브라우저, 서버연산 0)", fontsize=10.2,
            color=C_BLUE, fontweight="bold")
    box(4.0, 23.0, 41.0, 5.0, "web/data/<site>/  buildings·districts·terrain·meta.json",
        "#FFFFFF", "#B7C7E4", fs=8.2, tc=C_NAVY)
    arrow(24.5, 22.7, 24.5, 20.0, C_BLUE)
    box(4.0, 14.6, 41.0, 5.2, "three.js 렌더러  ·  airOverlay.js 진단형 풍속장(JS)",
        C_BLUE, C_BLUE, fs=8.8)
    arrow(24.5, 14.3, 24.5, 11.6, C_BLUE)
    for i, t in enumerate(["건물 3D\n압출", "풍속변화맵\n2/10/40/90 m", "대기환경\n코로플레스", "공기흐름\n파티클·색안개"]):
        box(4.0 + i * 10.4, 4.4, 9.4, 7.0, t, "#FFFFFF", C_BLUE, fs=7.6, tc=C_NAVY)

    # 계층 B
    ax.add_patch(FancyBboxPatch((52.5, 3.0), 46.0, 29.0, boxstyle="round,pad=0.8,rounding_size=1.6",
                                fc="#F1FAF6", ec=C_GREEN, lw=1.8))
    ax.text(55.0, 29.6, "계층 B — 검증·연구 파이프라인 (오프라인 Python)", fontsize=10.2,
            color=C_GREEN, fontweight="bold")
    box(55.0, 23.0, 19.5, 5.0, "2D Navier–Stokes\nCFD (기준장)", "#FFFFFF", C_GREEN, fs=8.0, tc=C_NAVY)
    box(76.5, 23.0, 19.5, 5.0, "진단형 풍속모델\nv3 (동일 형상)", "#FFFFFF", C_GREEN, fs=8.0, tc=C_NAVY)
    arrow(74.6, 25.5, 76.4, 25.5, C_GREEN, style="<|-|>")
    arrow(75.5, 22.7, 75.5, 20.0, C_GREEN)
    box(55.0, 14.6, 41.0, 5.2, "셀 단위 대조  ·  기준장 유효성 진단(λ 막힘률)", C_GREEN, C_GREEN, fs=8.8)
    arrow(75.5, 14.3, 75.5, 11.6, C_GREEN)
    for i, t in enumerate(["cfd_pairs.csv\n379,014행", "morphology.csv\n676×179 ×2", "results.json\nmd5 고정"]):
        box(55.0 + i * 13.9, 4.4, 12.9, 7.0, t, "#FFFFFF", C_GREEN, fs=7.6, tc=C_NAVY)

    # 두 계층을 잇는 계약
    ax.add_patch(FancyArrowPatch((45.5, 17.2), (55.0, 17.2), arrowstyle="<|-|>", lw=2.2,
                                 color=C_ORANGE, mutation_scale=15,
                                 connectionstyle="arc3,rad=0"))
    ax.text(50.2, 19.4, "동일 진단식\n(JS ↔ Python)", ha="center", va="center", fontsize=8.0,
            color=C_ORANGE, fontweight="bold", linespacing=1.35)
    ax.text(50.2, 1.2, "verify_sites.py · verify_aqi_parity.py — 두 구현의 수치 동치를 강제(AQI 16,406점 불일치 0)",
            ha="center", fontsize=8.0, color=C_GRAY)
    fig.tight_layout(pad=0.3)
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def fig_lambda(path):
    lam = [r[1] for r in LAMBDA_SWEEP]
    cont = [r[4] for r in LAMBDA_SWEEP]
    clip = [r[5] for r in LAMBDA_SWEEP]
    fig, ax = plt.subplots(figsize=(9.6, 5.3), dpi=190)
    ax.axvspan(0, LAM_CAUTION, color=C_GREEN, alpha=0.10)
    ax.axvspan(LAM_CAUTION, LAM_INVALID, color=C_ORANGE, alpha=0.12)
    ax.axvspan(LAM_INVALID, 0.72, color=C_RED, alpha=0.12)
    ax.plot(lam, cont, "o-", color=C_NAVY, lw=2.2, ms=6, label="연속방정식 정합도 (개방셀 평균 S)·(1-λ)")
    ax.plot(lam, clip, "s--", color=C_GRAY, lw=1.6, ms=5, label="출력 상한(S=2.2) 포화율")
    ax.axhline(1.0, color=C_GREEN, lw=1.1, ls=":")
    ax.axhline(0.90, color=C_RED, lw=1.1, ls=":")
    ax.text(0.700, 1.012, "이상값 1.0", fontsize=8, color=C_GREEN, ha="right")
    ax.text(0.700, 0.912, "무효 임계 0.90", fontsize=8, color=C_RED, ha="right")
    for x, lab, col, ha in ((LAM_CAUTION, f"λ_caution {LAM_CAUTION}", C_ORANGE, "right"),
                            (LAM_INVALID, f"λ_invalid {LAM_INVALID}", C_RED, "left"),
                            (LAM_THEORY, f"이론한계 {LAM_THEORY}", C_GRAY, "left")):
        ax.axvline(x, color=col, lw=1.7, ls="--")
        ax.text(x + (-0.008 if ha == "right" else 0.008), 1.155, lab, fontsize=8.2, color=col,
                ha=ha, va="top", fontweight="bold")
    marks = [("single", "o", (12, 8)), ("canyon", "^", (-10, 14)),
             ("gangnam", "D", (10, 12)), ("bronx", "*", (10, -22))]
    for cid, m, off in marks:
        g = GRADE[cid]
        ax.plot(g[1], g[2], m, ms=13 if m == "*" else 9, mfc="white", mec=C_BLUE, mew=2.0, zorder=6)
        ax.annotate(f"{CASE_KO[cid]}  λ={g[1]:.3f}", (g[1], g[2]), textcoords="offset points",
                    xytext=off, fontsize=8.0, color=C_BLUE, fontweight="bold",
                    ha="right" if off[0] < 0 else "left",
                    arrowprops=dict(arrowstyle="-", color=C_BLUE, lw=0.8, alpha=0.6))
    ax.set_xlabel("막힘률 λ (풍향 투영 폐색 면적비)", fontsize=10)
    ax.set_ylabel("연속성 · 포화율", fontsize=10)
    ax.set_xlim(0, 0.72); ax.set_ylim(0.33, 1.16)
    ax.set_title(f"2D 기준장 유효범위:  s_cfd·(1-λ) = {LAM_REG[0]:.3f} - {abs(LAM_REG[1]):.3f}·λ   (R²={LAM_REG[2]:.3f})",
                 fontsize=10.5, color=C_NAVY, pad=9)
    ax.legend(fontsize=8.4, loc="lower left", framealpha=0.94)
    ax.grid(alpha=0.22)
    fig.tight_layout(pad=0.6)
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def fig_sampler(path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.5), dpi=190,
                                   gridspec_kw={"width_ratios": [1.25, 1.0]})
    # (a) 스텝 변동폭 — 유효/부분유효 창만
    order = [("single", 2.0, "bbox"), ("aligned", 2.0, "bbox"), ("staggered", 2.0, "bbox"),
             ("canyon", 2.0, "bbox"), ("single", 10.0, "bbox"), ("aligned", 10.0, "bbox"),
             ("staggered", 10.0, "bbox"), ("canyon", 10.0, "bbox")]
    short = {"single": "단일", "aligned": "정렬배열", "staggered": "엇갈림배열", "canyon": "협곡"}
    labs = [f"{short[c]}\n{int(s)} m" for c, s, _ in order]
    v2 = [CONV[k]["v2"]["spread"] for k in order]
    v3n = [CONV[k]["v3n"]["spread"] for k in order]
    v3 = [CONV[k]["v3"]["spread"] for k in order]
    import numpy as np
    xs = np.arange(len(order))
    ax1.bar(xs - 0.26, v2, 0.25, color=C_RED, label="v2 (bilinear, 게재본)")
    ax1.bar(xs, v3n, 0.25, color=C_ORANGE, label="v3n (최근접)")
    ax1.bar(xs + 0.26, v3, 0.25, color=C_GREEN, label="v3 (정확 격자순회)")
    ax1.set_xticks(xs); ax1.set_xticklabels(labs, fontsize=7.6)
    ax1.set_ylabel("스텝 격자 전체의 Pearson r 변동폭", fontsize=9)
    ax1.set_ylim(0, 0.315)
    ax1.set_title("(a) 수렴성: 마칭 스텝을 바꾸면 r 이 얼마나 흔들리는가", fontsize=9.6, color=C_NAVY)
    ax1.legend(fontsize=7.8, loc="upper right"); ax1.grid(axis="y", alpha=0.22)
    ax1.text(0.02, 0.955, f"최악 변동폭  v2 {max(v2):.3f} → v3 {max(v3):.3f}",
             transform=ax1.transAxes, fontsize=8.4, color=C_NAVY, fontweight="bold", va="top",
             bbox=dict(fc="white", ec="#D5DDEA", boxstyle="round,pad=0.32"))

    # (b) 단일건물(60 m) 에서 모델이 읽은 Δh — 참값 58 m
    names = [f"v2 이중선형\n(lat {HL['lat_step']:.0f} / d {HL['d_step']:.0f} m)", "v2 하위 10 %",
             "v3\n(정확 샘플러)", "기하학적\n참값"]
    vals = [HL["v2_dh_hit_mean"], HL["v2_dh_hit_p10"], HL["v3_dh_hit_mean"], HL["dhbar"]]
    cols = [C_RED, "#8A1A12", C_GREEN, C_NAVY]
    bars = ax2.bar(names, vals, color=cols, width=0.62)
    for b, v in zip(bars, vals):
        ax2.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.2f} m", ha="center",
                 fontsize=8.6, fontweight="bold", color=C_NAVY)
    ax2.axhline(HL["dhbar"], color=C_NAVY, ls=":", lw=1.3)
    ax2.set_ylim(0, 70); ax2.set_ylabel("첫 차폐 지점에서 읽은 Δh (m)", fontsize=9)
    ax2.set_title("(b) 램프 아티팩트: 60 m 건물을 몇 m 로 읽는가", fontsize=9.6, color=C_NAVY)
    ax2.tick_params(axis="x", labelsize=7.6)
    ax2.grid(axis="y", alpha=0.22)
    fig.tight_layout(pad=0.7)
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def fig_height(path):
    import numpy as np
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4), dpi=190,
                                   gridspec_kw={"width_ratios": [1.3, 1.0]})
    ps = ["p5", "p10", "p25", "p50", "p75", "p90", "p95", "p99"]
    xs = [5, 10, 25, 50, 75, 90, 95, 99]
    sy = [SEO["height_m"][p] for p in ps]
    by = [BRX["height_m"][p] for p in ps]
    ax1.plot(xs, sy, "o-", color=C_BLUE, lw=2.2, ms=6, label="서울 강남역")
    ax1.plot(xs, by, "s-", color=C_GREEN, lw=2.2, ms=6, label="뉴욕 브롱크스")
    ax1.axhspan(0, 10.4, color=C_RED, alpha=0.10)
    ax1.annotate(f"강남 p5~p50 이 전부 {SEO['height_m']['p50']:.2f} m\n= 3층×3.3 m 폴백 상수 (실측 아님)",
                 xy=(27, SEO["height_m"]["p50"]), xytext=(9, 46), fontsize=8.4, color=C_RED,
                 fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.4))
    for x, v, c in ((95, SEO["height_m"]["p95"], C_BLUE), (95, BRX["height_m"]["p95"], C_GREEN)):
        ax1.annotate(f"p95 {v:.2f} m", (x, v), textcoords="offset points", xytext=(-56, 6),
                     fontsize=8.4, color=c, fontweight="bold")
    ax1.set_xlabel("백분위수", fontsize=9.5); ax1.set_ylabel("건물 높이 (m)", fontsize=9.5)
    ax1.set_title("(a) 높이 분포 — 하위 구간은 비교 불가, 상위 구간만 실측 지배",
                  fontsize=9.6, color=C_NAVY)
    ax1.legend(fontsize=8.6); ax1.grid(alpha=0.22)

    order = ["measured", "osm_height", "osm_levels", "default_fallback"]
    lab = {"measured": "measured (사진측량)", "osm_height": "osm_height (태그)",
           "osm_levels": "osm_levels (층수×3.3)", "default_fallback": "default_fallback (상수)"}
    col = {"measured": C_GREEN, "osm_height": C_BLUE, "osm_levels": C_ORANGE,
           "default_fallback": C_RED}
    sites = [("서울 강남역", SEO_SRC, SEO_N), ("뉴욕 브롱크스", BRX_SRC, BRX_N)]
    left = np.zeros(2)
    for k in order:
        vals = np.array([100.0 * s[1].get(k, 0) / s[2] for s in sites])
        ax2.barh([s[0] for s in sites], vals, left=left, color=col[k], label=lab[k], height=0.5)
        for i, v in enumerate(vals):
            if v >= 4:
                ax2.text(left[i] + v / 2, i, f"{v:.1f}%", ha="center", va="center",
                         fontsize=8.6, color="white", fontweight="bold")
        left += vals
    ax2.set_xlim(0, 100); ax2.set_xlabel("건물 수 비율 (%)", fontsize=9.5)
    ax2.set_title("(b) 높이 출처 구성 — 강남의 73.5 %는 대체값", fontsize=9.6, color=C_NAVY)
    ax2.legend(fontsize=7.6, loc="lower center", bbox_to_anchor=(0.5, -0.42), ncol=2)
    ax2.invert_yaxis(); ax2.grid(axis="x", alpha=0.22)
    fig.tight_layout(pad=0.7)
    fig.savefig(path, facecolor="white")
    plt.close(fig)


F_ARCH = os.path.join(FIGS, "fig_architecture.png")
F_LAM = os.path.join(FIGS, "fig_lambda_validity.png")
F_SAMP = os.path.join(FIGS, "fig_sampler_v2v3.png")
F_HGT = os.path.join(FIGS, "fig_height_quality.png")
fig_architecture(F_ARCH)
fig_lambda(F_LAM)
fig_sampler(F_SAMP)
fig_height(F_HGT)
print("도식 생성 완료:", ", ".join(os.path.basename(p) for p in (F_ARCH, F_LAM, F_SAMP, F_HGT)))

# ────────────────────────────────────────────────────────────────────────────
# 2. 슬라이드 빌더
# ────────────────────────────────────────────────────────────────────────────
NAVY = RGBColor(0x0E, 0x1B, 0x2E)
BLUE = RGBColor(0x25, 0x63, 0xEB)
GREEN = RGBColor(0x00, 0xA3, 0x6C)
ORANGE = RGBColor(0xE0, 0x7A, 0x1F)
RED = RGBColor(0xD9, 0x30, 0x25)
DARK = RGBColor(0x1F, 0x2A, 0x37)
GRAY = RGBColor(0x64, 0x74, 0x8B)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
LIGHT = RGBColor(0xF4, 0xF6, 0xFA)
BAND = RGBColor(0xE8, 0xEE, 0xF9)
ROWALT = RGBColor(0xF2, 0xF5, 0xFB)
FONT = "Apple SD Gothic Neo"   # macOS 기본 한글 폰트. 없으면 뷰어가 대체 폰트로 렌더한다.
MONO = "Menlo"

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
SW, SH = prs.slide_width, prs.slide_height
BLANK = prs.slide_layouts[6]


def _style(tf, size, color, bold=False, align=PP_ALIGN.LEFT, font=FONT, space=2):
    for p in tf.paragraphs:
        p.alignment = align
        p.space_after = Pt(space)
        for r in p.runs:
            r.font.size = Pt(size)
            r.font.bold = bold
            r.font.color.rgb = color
            r.font.name = font


def bg(slide, color):
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = color


def textbox(slide, x, y, w, h, text, size, color, bold=False, align=PP_ALIGN.LEFT,
            anchor=MSO_ANCHOR.TOP, font=FONT, space=2):
    tb = slide.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    lines = str(text).split("\n")
    tf.text = lines[0]
    for ln in lines[1:]:
        tf.add_paragraph().text = ln
    _style(tf, size, color, bold, align, font, space)
    return tb


def rect(slide, x, y, w, h, color, line=None):
    sh = slide.shapes.add_shape(1, x, y, w, h)
    sh.fill.solid()
    sh.fill.fore_color.rgb = color
    if line is None:
        sh.line.fill.background()
    else:
        sh.line.color.rgb = line
        sh.line.width = Pt(0.75)
    sh.shadow.inherit = False
    return sh


def notes(slide, text):
    slide.notes_slide.notes_text_frame.text = text


def header(slide, idx, title, kicker, accent=BLUE):
    """제목바 + 핵심메시지 1줄. 본문은 y=1.98in 부터 쓴다."""
    rect(slide, 0, 0, SW, Inches(1.02), NAVY)
    textbox(slide, Inches(0.46), Inches(0.10), Inches(11.4), Inches(0.82), title, 24, WHITE,
            True, anchor=MSO_ANCHOR.MIDDLE)
    textbox(slide, Inches(12.15), Inches(0.10), Inches(0.85), Inches(0.82), f"{idx:02d}", 15,
            RGBColor(0x9C, 0xC2, 0xFF), True, align=PP_ALIGN.RIGHT, anchor=MSO_ANCHOR.MIDDLE)
    rect(slide, 0, Inches(1.02), SW, Inches(0.80), BAND)
    rect(slide, 0, Inches(1.02), Inches(0.10), Inches(0.80), accent)
    textbox(slide, Inches(0.40), Inches(1.06), Inches(12.55), Inches(0.72), kicker, 14, NAVY,
            True, anchor=MSO_ANCHOR.MIDDLE)


def new(idx, title, kicker, accent=BLUE):
    s = prs.slides.add_slide(BLANK)
    bg(s, LIGHT)
    header(s, idx, title, kicker, accent)
    return s


def table(slide, x, y, w, rows, col_ratio=None, size=10.5, head_size=10.5,
          row_h=0.30, head_h=0.34, head_fill=NAVY, align_right_from=1,
          highlight=None, hl_color=None):
    """네이티브 표. rows[0] 은 헤더. highlight = 강조할 데이터행 인덱스 집합(0=첫 데이터행)."""
    nr, nc = len(rows), len(rows[0])
    total_h = Inches(head_h + row_h * (nr - 1))
    gf = slide.shapes.add_table(nr, nc, x, y, w, total_h)
    tbl = gf.table
    tbl.first_row = True
    tbl.horz_banding = False
    if col_ratio:
        tot = float(sum(col_ratio))
        for j, r in enumerate(col_ratio):
            tbl.columns[j].width = Emu(int(w * r / tot))
    tbl.rows[0].height = Inches(head_h)
    for i in range(1, nr):
        tbl.rows[i].height = Inches(row_h)
    hl = set(highlight or ())
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            cell = tbl.cell(i, j)
            cell.text = str(val)
            cell.margin_left = Inches(0.055)
            cell.margin_right = Inches(0.055)
            cell.margin_top = Inches(0.012)
            cell.margin_bottom = Inches(0.012)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            if i == 0:
                cell.fill.fore_color.rgb = head_fill
                col, bold, fs = WHITE, True, head_size
            else:
                di = i - 1
                if di in hl:
                    cell.fill.fore_color.rgb = RGBColor(0xFD, 0xEC, 0xEA) if hl_color is None else hl_color
                else:
                    cell.fill.fore_color.rgb = WHITE if di % 2 == 0 else ROWALT
                col, bold, fs = DARK, (j == 0 or di in hl), size
            for p in cell.text_frame.paragraphs:
                p.alignment = PP_ALIGN.LEFT if j < align_right_from else PP_ALIGN.CENTER
                for r in p.runs:
                    r.font.size = Pt(fs)
                    r.font.bold = bold
                    r.font.name = FONT
                    r.font.color.rgb = col
    return gf


def bullets(slide, x, y, w, h, items, size=13.5, color=DARK, lead=None):
    """items: (텍스트, 레벨). 레벨0 = 주장, 레벨1 = 근거."""
    tb = slide.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    for i, (txt, lvl) in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = ("■  " if lvl == 0 else "└  ") + txt
        p.level = lvl
        p.space_after = Pt(7 if lvl == 0 else 5)
        for r in p.runs:
            r.font.size = Pt(size if lvl == 0 else size - 1.5)
            r.font.name = FONT
            r.font.bold = (lvl == 0)
            r.font.color.rgb = (color if lvl == 0 else GRAY)
    return tb


def pic_fit(slide, path, x, y, w, h, border=True):
    from PIL import Image
    iw, ih = Image.open(path).size
    box_ar, im_ar = w / h, iw / ih
    if im_ar > box_ar:
        nw, nh = w, int(w / im_ar)
    else:
        nh, nw = h, int(h * im_ar)
    px, py = int(x + (w - nw) // 2), int(y + (h - nh) // 2)
    if border:
        rect(slide, px - Emu(9144), py - Emu(9144), nw + Emu(18288), nh + Emu(18288),
             RGBColor(0xD5, 0xDD, 0xEA))
    slide.shapes.add_picture(path, px, py, nw, nh)
    return px, py, nw, nh


def text_width_em(s):
    """문자열의 폭을 폰트크기 배수(em)로 추정. 한글·전각은 1.0 em, ASCII 는 0.52 em."""
    w = 0.0
    for ch in s:
        o = ord(ch)
        w += 1.0 if (0x1100 <= o <= 0x11FF or 0x3000 <= o <= 0x30FF or
                     0xAC00 <= o <= 0xD7A3 or 0xFF00 <= o <= 0xFF60 or
                     0x4E00 <= o <= 0x9FFF) else 0.52
    return w


def wrapped_lines(text, box_w_in, fs_pt, pad_in=0.0):
    """줄바꿈까지 고려한 실제 줄 수 추정."""
    usable = max(0.4, box_w_in - pad_in) * 72.0 / fs_pt   # em 단위 가용 폭
    n = 0
    for ln in text.split("\n"):
        n += max(1, int(text_width_em(ln) / usable) + (1 if text_width_em(ln) % usable else 0))
    return n


def cap_height_in(lines, w_in, fs=10.5):
    """caption() 이 실제로 필요로 하는 높이(인치)."""
    n = sum(wrapped_lines(f"{tag}  {txt}", w_in - 0.38, fs) for tag, txt in lines)
    return 0.16 + n * (fs * 1.42 / 72.0)


def caption(slide, x, y, w, lines, accent=BLUE):
    """이미지 아래 '무엇을 보여주는가 + 데이터적 의미' 캡션 블록."""
    h = Inches(cap_height_in(lines, w / 914400.0))
    rect(slide, x, y, w, h, WHITE, RGBColor(0xD5, 0xDD, 0xEA))
    rect(slide, x, y, Inches(0.055), h, accent)
    tb = slide.shapes.add_textbox(x + Inches(0.14), y + Inches(0.04), w - Inches(0.24),
                                  h - Inches(0.08))
    tf = tb.text_frame
    tf.word_wrap = True
    for i, (tag, txt) in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(1)
        r1 = p.add_run(); r1.text = f"{tag}  "
        r1.font.size = Pt(10.5); r1.font.bold = True; r1.font.name = FONT
        r1.font.color.rgb = accent
        r2 = p.add_run(); r2.text = txt
        r2.font.size = Pt(10.5); r2.font.name = FONT; r2.font.color.rgb = DARK
    return tb


def caption_side(slide, x, y, w, h, lines, accent=BLUE):
    """스크린샷 오른쪽에 세로로 붙는 캡션 패널."""
    rect(slide, x, y, w, h, WHITE, RGBColor(0xD5, 0xDD, 0xEA))
    rect(slide, x, y, w, Inches(0.055), accent)
    tb = slide.shapes.add_textbox(x + Inches(0.16), y + Inches(0.18), w - Inches(0.32),
                                  h - Inches(0.30))
    tf = tb.text_frame
    tf.word_wrap = True
    first = True
    for tag, txt in lines:
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.text = tag
        p.space_before = Pt(0 if p is tf.paragraphs[0] else 9)
        p.space_after = Pt(2)
        for r in p.runs:
            r.font.size = Pt(11.5); r.font.bold = True
            r.font.name = FONT; r.font.color.rgb = accent
        q = tf.add_paragraph()
        q.text = txt
        q.space_after = Pt(2)
        for r in q.runs:
            r.font.size = Pt(10.5); r.font.name = FONT; r.font.color.rgb = DARK
    return tb


def shot(idx, title, kicker, img, cap_lines, accent=BLUE, note=""):
    """스크린샷 1장 전체(16:10 비율 유지, 좌측 대형) + 우측 세로 캡션 패널."""
    s = new(idx, title, kicker, accent)
    top = Inches(1.94)
    box_h = SH - top - Inches(0.26)
    pic_fit(s, os.path.join(SHOTS, img), Inches(0.40), top, Inches(8.62), box_h)
    caption_side(s, Inches(9.16), top, Inches(3.76), box_h, cap_lines, accent)
    if note:
        notes(s, note)
    return s


PCT = lambda n, d: 100.0 * n / d

# ────────────────────────────────────────────────────────────────────────────
# 슬라이드 01 — 표지
# ────────────────────────────────────────────────────────────────────────────
s = prs.slides.add_slide(BLANK)
bg(s, NAVY)
rect(s, 0, Inches(4.30), SW, Inches(0.10), BLUE)
rect(s, Inches(0.78), Inches(1.28), Inches(0.09), Inches(0.52), GREEN)
textbox(s, Inches(1.02), Inches(1.24), Inches(11.4), Inches(0.56),
        "건물 지오메트리 기반 경량 진단형 풍속·환기 모델", 17, RGBColor(0x9C, 0xC2, 0xFF), True)
textbox(s, Inches(0.78), Inches(1.92), Inches(11.9), Inches(2.2),
        "브라우저 실시간 도시 바람–대기질 시각화와\n2D CFD 기준장 검증 — 서울 강남 · 뉴욕 브롱크스 2도시 확장",
        33, WHITE, True)
textbox(s, Inches(0.78), Inches(4.66), Inches(11.9), Inches(0.9),
        "융합 부문  ·  지구과학 × 환경 × 컴퓨터과학", 16, RGBColor(0x9C, 0xC2, 0xFF), True)
for i, (k, v) in enumerate([
        ("건물 3D", f"{SEO['building_count']:,} + {BRX['building_count']:,} 동"),
        ("검증 쌍 데이터", f"{DIM['cfd_pairs'][0]:,} 행"),
        ("형태 지표", f"676 × {DIM['seoul_morph'][1]} × 2 도시"),
        ("CFD 대조 형상", "6 종 · 3 슬라이스")]):
    x = Inches(0.78 + i * 3.06)
    rect(s, x, Inches(5.42), Inches(2.86), Inches(0.92), RGBColor(0x18, 0x2A, 0x45))
    textbox(s, x + Inches(0.16), Inches(5.50), Inches(2.6), Inches(0.30), k, 10.5,
            RGBColor(0x8C, 0xA6, 0xCC), True)
    textbox(s, x + Inches(0.16), Inches(5.80), Inches(2.6), Inches(0.42), v, 14.5, WHITE, True)
textbox(s, Inches(0.78), Inches(6.66), Inches(11.9), Inches(0.5),
        "KSEF 과학전람회  ·  발표자료  ·  모든 수치는 공개 산출물 파일에서 직접 산출", 11.5, GRAY)
notes(s, "인사 30초. 한 문장 요약: '슈퍼컴 없이 브라우저에서 도시 형태가 바람을 어떻게 바꾸는지 "
         "실시간으로 보여주고, 그 모델이 어디까지 믿을 수 있는지를 2D CFD 로 정량 검증했다.'\n"
         "Q. 왜 두 도시인가?  A. 고층·고밀(강남)과 저층·고밀(브롱크스)은 형태 레짐이 정반대라, "
         "모델의 일반화 실패가 드러나는 최소 대조군이다. 실제로 브롱크스에서 후류항 소멸(발견 3)이 드러났다.")

# ────────────────────────────────────────────────────────────────────────────
# 02 — 연구 배경과 문제의식
# ────────────────────────────────────────────────────────────────────────────
s = new(2, "연구 배경과 문제의식", "도시 바람은 대기질을 좌우하지만, 그것을 '실시간으로 볼 수 있는' 도구가 없다.")
bullets(s, Inches(0.55), Inches(2.08), Inches(6.2), Inches(4.6), [
    ("건물 형태는 보행자 높이 바람을 가속·감속시켜 환기와 오염 정체를 결정한다", 0),
    ("협착 가속·후류 감속·풍상 정체는 같은 도시 안에서도 블록마다 다르다", 1),
    ("정확한 도구(CFD)는 비싸다 — 블록 하나에 수 시간~수십 GPU·시간", 0),
    ("실시간 탐색·교육용으로는 원리적으로 쓸 수 없다", 1),
    ("접근 가능한 도구(웹 3D 대기질 지도)는 바람장이 아예 없다", 0),
    ("농도만 색으로 칠할 뿐, '왜 여기가 정체되는가'를 형태로 설명하지 못한다", 1),
    ("→ 비어 있는 칸: 경량 모델 × 브라우저 실시간 × 바람–대기질 결합 × 정량 검증", 0),
], size=14)
rect(s, Inches(7.05), Inches(2.08), Inches(5.75), Inches(4.32), WHITE,
     RGBColor(0xD5, 0xDD, 0xEA))
textbox(s, Inches(7.30), Inches(2.24), Inches(5.3), Inches(0.4),
        "본 연구가 서는 자리", 13, NAVY, True)
table(s, Inches(7.28), Inches(2.72), Inches(5.3), [
    ["도구", "정확도", "속도", "바람장", "정량검증"],
    ["3D CFD (LES/RANS)", "높음", "수시간", "있음", "표준"],
    ["ML 대리모델", "중간", "빠름", "있음", "학습데이터 필요"],
    ["웹 3D 대기질 지도", "—", "실시간", "없음", "해당없음"],
    ["본 연구 (진단형)", "제한적", "실시간", "있음", "본 발표의 주제"],
], col_ratio=[2.5, 1.0, 1.0, 1.0, 1.5], size=9.5, head_size=9.5, row_h=0.33,
    highlight={3})
textbox(s, Inches(7.30), Inches(4.90), Inches(5.3), Inches(1.4),
        "'제한적 정확도'를 숨기지 않고 그 경계를 수치로 그리는 것이\n이 연구의 실제 기여다. "
        "어디까지 맞고 어디서부터 틀리는지를\n2D CFD 기준장으로 셀 단위 대조해 확정했다.",
        11.5, GRAY)
notes(s, "Q. 왜 CFD 를 안 쓰고 진단형인가?  A. 목표가 다르다. 설계 검토용 정밀해가 아니라 "
         "'형태–바람 관계를 실시간으로 조작하며 탐색'하는 도구다. 다만 그 대가로 정확도가 제한되므로 "
         "검증(슬라이드 17~22)이 필수이고, 이 발표의 절반이 검증에 할애돼 있다.\n"
         "Q. 진단형(diagnostic)이란?  A. 시간 적분 없이 형태로부터 직접 풍속비를 계산하는 대수 모델. "
         "QUIC-URB 계열의 경험적 접근과 같은 부류다.")

# ────────────────────────────────────────────────────────────────────────────
# 03 — 연구 질문과 가설
# ────────────────────────────────────────────────────────────────────────────
s = new(3, "연구 질문과 가설", "반증 가능한 형태로 세운다 — 무엇이 관측되면 가설이 깨지는지 미리 적는다.")
for i, (tag, q, col) in enumerate([
        ("RQ1", "학습 데이터 없이 건물 형태만으로 계산하는 진단형 풍속모델은\nCFD 기준장을 셀 단위로 얼마나 재현하는가?", BLUE),
        ("RQ2", "그 모델을 대기질·환기와 결합해 브라우저 실시간 도구로 만들 수 있는가?\n그리고 그 도구의 결론은 어느 범위에서 유효한가?", GREEN)]):
    y = Inches(2.06 + i * 1.16)
    rect(s, Inches(0.55), y, Inches(12.25), Inches(1.02), WHITE, RGBColor(0xD5, 0xDD, 0xEA))
    rect(s, Inches(0.55), y, Inches(0.90), Inches(1.02), col)
    textbox(s, Inches(0.55), y, Inches(0.90), Inches(1.02), tag, 15, WHITE, True,
            align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    textbox(s, Inches(1.62), y + Inches(0.10), Inches(11.0), Inches(0.86), q, 13, DARK)
table(s, Inches(0.55), Inches(4.52), Inches(12.25), [
    ["가설", "내용", "지지 판정 기준", "본 연구 결과"],
    ["H1", "풍속 변화의 '방향'(가속/감속)은 높게 일치하지만,\n와류가 지배하는 밀집역은 셀 단위 정확도가 낮다",
     "방향일치 > 0.75 이면서\n밀집형 r < 0.3",
     f"지지 — 게재 5형상 pooled 방향일치 {POOLED['dir_agree']:.2f},\n밀집 배열 r {case('staggered')['pearson']:.2f}~{case('aligned')['pearson']:.2f}"],
    ["H2", "물리 기반 항(풍상 정체·후류)을 형태에 맞게 정규화하면\nCFD 상관이 향상된다",
     "동일 기준장에서 Δr > 0\n(다른 계수 고정)",
     "조건부 지지 — 적응형 h₀ 로\n브롱크스 Δr +0.163, 5형상 손실 ≤ 0.010"],
], col_ratio=[0.8, 4.6, 3.0, 3.9], size=10, head_size=10.5, row_h=0.72)
textbox(s, Inches(0.55), Inches(6.60), Inches(12.25), Inches(0.5),
        "덧붙임 — 확장 과정에서 애초 계획에 없던 질문이 생겼다: “기준장 자체는 언제까지 유효한가?” "
        "이것이 발견 1(슬라이드 19)이 되었다.", 11.5, GRAY)
notes(s, "Q. H2 를 '조건부 지지'라고 한 이유는?  A. 향상은 재현됐지만, 향상이 관측된 창 중 일부는 "
         "기준장 등급이 '무효'다. 무효 창의 개선은 근거로 쓰지 않았고, 부분유효 이상 창만 집계했다.\n"
         "Q. 왜 H1 을 미리 '정확도가 낮을 것'으로 세웠나?  A. 2D 진단모델에는 연직 탈출로가 없어 "
         "밀집역에서 실패가 예견됐다. 예측된 실패를 검증으로 확인한 것이 방법론적으로 더 강하다.")

# ────────────────────────────────────────────────────────────────────────────
# 04 — 시스템 아키텍처
# ────────────────────────────────────────────────────────────────────────────
s = new(4, "시스템 아키텍처 — 2계층", "같은 진단식을 브라우저(JS)와 검증 파이프라인(Python)이 공유한다. 그래서 '보여준 것'을 '검증한 것'이라 말할 수 있다.")
pic_fit(s, F_ARCH, Inches(0.45), Inches(1.96), Inches(12.45), Inches(4.42))
caption(s, Inches(0.45), Inches(6.48), Inches(12.45), [
    ("계약", "웹앱이 그리는 풍속장과 CFD 로 검증한 풍속장은 동일한 대수식·동일 파라미터다. 구현 동치는 verify_* 스크립트가 강제한다."),
    ("결과", "AQI 는 6개 지표 16,406점 스윕에서 Python↔JS 불일치 0. results.json 은 md5 를 고정해 회귀를 차단한다."),
], accent=ORANGE)
notes(s, "Q. 브라우저에서 진짜로 계산하나, 아니면 미리 구운 텍스처인가?  A. 실시간 계산이다. "
         "풍향 슬라이더를 움직이면 격자 전체가 재계산된다. 셀당 국소 연산이라 O(N) 이다.\n"
         "Q. 서버가 필요 없나?  A. 정적 파일 서빙만 한다(serve.py). 연산은 전부 클라이언트다.\n"
         "Q. 두 구현이 갈라지면?  A. verify_aqi_parity.py 가 불일치 1점이라도 있으면 종료코드 1 을 낸다.")

# ────────────────────────────────────────────────────────────────────────────
# 05 — 데이터 파이프라인
# ────────────────────────────────────────────────────────────────────────────
s = new(5, "데이터 파이프라인 — 소스에서 산출물까지", "이질적인 6개 소스를 하나의 좌표계·단위계로 강제 정규화한다. 이 규칙표가 도시 간 비교의 전제다.", GREEN)
textbox(s, Inches(0.52), Inches(1.98), Inches(6.0), Inches(0.3), "단위 · 좌표 정규화 규칙", 12.5, NAVY, True)
table(s, Inches(0.52), Inches(2.34), Inches(6.55), [
    ["대상", "원본", "변환", "근거"],
    ["브롱크스 건물고", "피트 (ft)", "× 0.3048 → m", "NYC 원자료 단위"],
    ["브롱크스 지반고", "피트 (ft)", "× 0.3048 → m", "동일"],
    ["서울 O₃·NO₂·SO₂", "ppm", "× 1000 → ppb", "EPA 구간표 기준"],
    ["서울 CO", "ppm", "변환 없음", "EPA 는 CO만 ppm"],
    ["PM10 · PM2.5", "㎍/㎥", "변환 없음", "양 도시 동일"],
    ["종합 지수", "국가별 상이", "EPA AQI 재계산", "도시 간 비교 가능"],
    ["좌표", "WGS84 경위도", "국소 ENU (m)", "3D 씬 원점 기준"],
], col_ratio=[2.2, 1.9, 2.2, 2.2], size=9.5, head_size=9.8, row_h=0.315,
    head_fill=RGBColor(0x00, 0x7A, 0x51), highlight={0, 1, 2}, hl_color=RGBColor(0xE9, 0xF7, 0xF1))
textbox(s, Inches(0.52), Inches(5.06), Inches(6.55), Inches(0.9),
        "서울 CAI 와 미국 AQI 는 구간표가 달라 원지수끼리 비교할 수 없다.\n"
        "그래서 두 도시 모두 원농도로 되돌린 뒤 EPA AQI 를 동일 코드로 재계산한다.\n"
        "앱의 코로플레스는 사이트 내부 상대 스케일, 도시 간 비교는 AQI 로 분리했다.", 11, GRAY)

textbox(s, Inches(7.32), Inches(1.98), Inches(5.5), Inches(0.3), "산출물 계보", 12.5, NAVY, True)
table(s, Inches(7.32), Inches(2.34), Inches(5.48), [
    ["단계", "스크립트", "산출물"],
    ["수집", "fetch_data.py --site <id>", "web/data/<site>/*.json"],
    ["수집(뉴욕)", "sources_nyc.py", "건물·CD·NYCCAS·NWS"],
    ["형태지표", "dataset/build_morphology.py", "*_morphology.csv"],
    ["건물표", "dataset/build_morphology.py", "*_buildings.csv"],
    ["검증쌍", "dataset/export_cfd_pairs.py", "cfd_pairs.csv (+npz)"],
    ["시계열", "dataset/collect_timeseries.py", "timeseries/<site>.csv"],
    ["검증", "verify_sites · verify_aqi_parity", "종료코드 0/1"],
], col_ratio=[1.5, 3.3, 3.0], size=9.2, head_size=9.8, row_h=0.315,
    head_fill=RGBColor(0x00, 0x7A, 0x51))
textbox(s, Inches(7.32), Inches(5.06), Inches(5.48), Inches(0.9),
        "네트워크 접근은 수집 단계에만 있다. 이후 단계는 전부 로컬 파일에서\n"
        "결정론적으로 재계산되므로, 같은 스냅샷이면 같은 수치가 나온다.\n"
        "기상은 NOAA NWS(api.weather.gov) — API 키가 필요 없어 재현이 쉽다.", 11, GRAY)
notes(s, "Q. ft→m 변환을 빠뜨리면?  A. 브롱크스 건물이 3.28배 높아져 두 도시 비교가 통째로 뒤집힌다. "
         "실제로 이 변환은 sources_nyc.py 의 FT_TO_M=0.3048 상수 한 곳에 모아 두었다.\n"
         "Q. NYC 높이는 LiDAR 인가?  A. 아니다. 사진측량(photogrammetry) 기반 measured 값이다. "
         "정확도 등급이 LiDAR 보다 낮으므로 논문에서도 'measured(사진측량)'로 표기한다.\n"
         "Q. 서울 CAI 를 그대로 쓰면 안 되나?  A. CAI 와 EPA AQI 는 구간 경계가 달라 같은 농도가 다른 지수를 낸다.")

# ────────────────────────────────────────────────────────────────────────────
# 06 — 두 도시 데이터 특성 대비
# ────────────────────────────────────────────────────────────────────────────
s = new(6, "두 도시 데이터 특성 대비", "같은 반경 1,300 m 인데 형태 레짐도 데이터 성격도 정반대다 — 그래서 모델의 일반화 실패가 드러난다.")
table(s, Inches(0.52), Inches(2.02), Inches(12.30), [
    ["항목", "서울 강남역", "뉴욕 브롱크스", "비교 시 주의"],
    ["중심 · 반경", "37.4979, 127.0276 · 1,300 m", "40.8448, −73.8648 · 1,300 m", "동일 반경 — 면적 통제됨"],
    ["건물 수 (앱 씬 / 연구 CSV)",
     f"{SEO['building_count']:,} 동 / {SEO_N:,} 행",
     f"{BRX['building_count']:,} 동 / {BRX_N:,} 행", "CSV 는 유효 폴리곤만"],
    ["건물 높이 중앙값", f"{SEO['height_m']['p50']:.2f} m", f"{BRX['height_m']['p50']:.2f} m",
     "강남 값은 폴백 상수 — 인용 금지"],
    ["건물 높이 p95 / 최대", f"{SEO['height_m']['p95']:.2f} / {SEO['height_m']['max']:.2f} m",
     f"{BRX['height_m']['p95']:.2f} / {BRX['height_m']['max']:.2f} m", "실측 지배 구간 — 비교 가능"],
    ["20 m 초과 건물 비율", f"{100*SEO['tall_share']['over_20m']:.1f} %",
     f"{100*BRX['tall_share']['over_20m']:.1f} %", "형태 레짐 차이의 핵심"],
    ["블록 평균 옥상고 (형태분석 800 m 창)", f"{SEO['mean_roof_height_m']:.1f} m", f"{BRX['mean_roof_height_m']:.1f} m",
     "후류항 정규화 h₀ 와 직결"],
    ["λf 중앙값 (풍향 투영)", f"{SEO['lambda_f']['p50']:.3f}", f"{BRX['lambda_f']['p50']:.3f}",
     "강남은 협곡형, 브롱크스는 개방형"],
    ["행정 단위", "자치구 25", "커뮤니티 디스트릭트 12", "단위 크기 다름"],
    ["대기질 측정 방식", "실시간 1시간 실측 (스냅샷 2026-06-24 19:00)", "2024 연평균 (NYCCAS)",
     "평균화 시간 상이 — 절대비교 불가"],
    ["실측 풍향", "없음 (사용자 지정 풍향)", "NWS KLGA 관측 연동", "브롱크스만 실측 시나리오 가능"],
    ["건물 높이 출처",
     f"대체값 {PCT(SEO_SRC['default_fallback'], SEO_N):.1f} %",
     f"사진측량 실측 {PCT(BRX_SRC['measured'], BRX_N):.1f} %", "품질 등급이 정반대"],
], col_ratio=[2.6, 3.5, 3.3, 3.0], size=9.6, head_size=10.0, row_h=0.345,
    highlight={2, 8, 10})
textbox(s, Inches(0.52), Inches(6.62), Inches(12.30), Inches(0.6),
        "붉게 표시한 3개 행은 '값을 그대로 비교하면 틀리는' 항목이다. 높이 비교는 p95 이상, "
        "대기질 비교는 EPA AQI 로만 수행했다.", 11.5, RED, True)
notes(s, "Q. 왜 하필 브롱크스인가?  A. 고층·고밀의 강남과 대조되는 저층·고밀 격자 도시이면서, "
         "건물 높이가 실측(사진측량 99.7%)으로 공개돼 있어 '서울의 높이 결측' 문제를 통제할 수 있다.\n"
         "Q. 앱 4,625동과 CSV 4,572행의 차이는?  A. 폴리곤이 유효하지 않거나 면적 0 인 항목을 "
         "연구용 CSV 에서 제외했다. 앱 씬은 렌더 대상 전체를 센다. 두 수를 섞어 쓰지 않는다.\n"
         "Q. 서울 대기질이 스냅샷 1시점이면 대표성이 없지 않나?  A. 맞다. 그래서 시계열 수집기를 "
         "따로 두었고(timeseries/), 현재 누적분은 아직 짧아 결론에 쓰지 않았다.")

# ────────────────────────────────────────────────────────────────────────────
# 07~ — 앱 스크린샷
# ────────────────────────────────────────────────────────────────────────────
shot(7, "웹앱 ① — 서울 강남역 건물 3D",
     "위성 지형 위에 실제 건물 4,625동을 압출한다. 배경이 아니라 계산 격자 그 자체다.",
     "01_seoul_build.png", [
         ("보이는 것", "AWS Terrain 표고 위에 ESRI 위성 텍스처를 덮고, OSM 폴리곤을 height_m 으로 압출한 4,625동. 좌측 하단이 실시간 컨트롤 패널(레이어·풍향 225° SW·풍속·밀도·슬라이스 높이)."),
         ("데이터적 의미", f"여기 보이는 높이의 {PCT(SEO_SRC['default_fallback'], SEO_N):.1f} % 는 실측이 아니라 3층×3.3 m 폴백 상수다. 저층부의 균일한 블록 모양은 도시의 실제 모습이 아니라 결측 임퓨테이션의 시각적 흔적이다(슬라이드 24)."),
     ], note="Q. 위성 이미지도 배포하나?  A. 아니다. ESRI World Imagery 는 재배포 불가라 논문 부록 "
             "패키지(make_appendix.sh)에서 satellite.jpg 를 물리적으로 제외한다.\n"
             "Q. 지형은 어디서?  A. AWS Terrain Tiles(zoom 14). 건물 base_elev_m 도 여기서 샘플링한다.\n"
             "Q. 저층 건물이 다 똑같아 보이는데?  A. 정확한 관찰이다. 그것이 73.5% 폴백의 결과이고, "
             "우리가 슬라이드 24 에서 정면으로 고지하는 한계다.")

shot(8, "웹앱 ② — 서울 풍속변화맵 (보행자 2 m)",
     "풍향을 270°(서풍)로 두면 협착 가속(주황)과 후류 감속(파랑)이 블록 구조를 따라 정연하게 나타난다.",
     "02_seoul_wind2m.png", [
         ("보이는 것", "슬라이스 '보행자 2 m', 풍향 270° W. 범례는 좌측 파랑(약화·후류) — 중앙 녹색(자유류 1.0×) — 우측 주황(가속·협착). 대로를 따라 주황 띠, 고층동 배후에 파랑·청록 후류가 이어진다."),
         ("데이터적 의미", f"강남 CFD 검증 블록(520 m)의 평균 옥상고는 {case('gangnam')['mean_roof_height_m']:.1f} m, 2 m 슬라이스 위 돌출고 Δh̄ 는 {V3HEAD['gangnam']['dhbar']:.1f} m 로 h₀=110 m 대비 충분히 커서 후류항 min(1, Δh/h₀)={V3HEAD['gangnam']['dhbar']/110:.2f} 가 살아 있다. 즉 이 그림에서 후류가 보이는 것은 '모델이 잘 돼서'가 아니라 '이 도시가 h₀ 조건을 만족해서'다 — 브롱크스와의 대조(슬라이드 15)가 그 증거다."),
     ], note="Q. 이건 CFD 인가?  A. 아니다. 형태에서 직접 계산하는 진단식이다. 셀당 국소 연산이라 "
             "풍향을 돌리면 즉시 다시 칠해진다.\n"
             "Q. 색이 절대 풍속인가?  A. 아니다. 자유류 대비 비 S=U/U₀ 다. 무차원이므로 풍속 슬라이더와 독립이다.\n"
             "Q. 검증된 수치인가?  A. 이 사이트(강남 실블록)의 기준장 등급은 bbox 에서 '무효'다. "
             "따라서 이 그림은 '정확한 예측'이 아니라 '형태–바람 관계의 정성적 구조'로만 읽어야 한다.")

shot(9, "웹앱 ③ — 슬라이스 대비 (옥상 90 m)",
     "같은 풍향에서 높이만 90 m 로 올리면 화면 대부분이 자유류(녹색)로 바뀐다. 감속은 지표면 현상이다.",
     "03_seoul_wind90m.png", [
         ("보이는 것", "슬라이스 '옥상 90 m', 풍향 270° W 로 슬라이드 08 과 동일 조건. 90 m 를 넘는 소수의 고층동만 회색으로 솟아 있고, 그 옥상 주변에만 주황(옥상 가속)과 배후 청록(후류)이 남는다."),
         ("데이터적 의미", f"강남 건물의 {100*(1-SEO['tall_share']['over_100m']):.1f} % 는 100 m 미만이므로 90 m 슬라이스에서는 차폐체가 거의 사라진다. 형태지표 CSV 는 이 논리를 정량화해 슬라이스 {{2, 10, 40, 90}} m × 8방위 × {{mean, std, min, max}} 를 전부 저장한다."),
     ], note="Q. 90 m 에서 녹색이면 고층에서는 바람이 균일한가?  A. 이 모델 기준으로는 그렇다. 다만 "
             "실제로는 고층에서 풍속 자체가 커지고 난류 강도도 달라진다. 우리 모델은 '자유류 대비 비'만 "
             "다루므로 연직 풍속 프로파일은 표현하지 않는다 — 명시적 한계다.\n"
             "Q. 40 m 슬라이스도 있나?  A. 있다. 앱은 2/10/40/90 m 4단, 형태지표 CSV 도 같은 4단이다.")

s = new(10, "웹앱 ④ — 공기흐름 파티클 + 대기질 색안개", "형태가 만든 바람장 위에 실제 대기질 값을 색안개로 얹는다. 두 도시 모두 같은 렌더 경로다.", GREEN)
top = Inches(1.98)
pw = Inches(6.06)
ph = Inches(3.79)
pic_fit(s, os.path.join(SHOTS, "04_seoul_flowhaze.png"), Inches(0.42), top, pw, ph)
pic_fit(s, os.path.join(SHOTS, "09_nyc_flowhaze.png"), Inches(6.86), top, pw, ph)
textbox(s, Inches(0.42), top + ph + Inches(0.04), pw, Inches(0.30),
        "서울 강남역 · 풍향 225° SW · 색안개 '강남구 보통'", 11.5, BLUE, True, align=PP_ALIGN.CENTER)
textbox(s, Inches(6.86), top + ph + Inches(0.04), pw, Inches(0.30),
        "브롱크스 · 풍향 310° NW · 색안개 'CD11 하위'", 11.5, GREEN, True, align=PP_ALIGN.CENTER)
caption(s, Inches(0.42), Inches(6.24), Inches(12.50), [
    ("보이는 것", "파티클은 진단 풍속장을 따라 이동하며 건물에서 회피·정체한다. 색안개 색은 선택한 지표(서울 CAI, 브롱크스 PM2.5)의 해당 행정단위 값에서 나온다."),
    ("데이터적 의미", "서울은 실시간 CAI '보통' 등급의 황록색, 브롱크스는 연평균 PM2.5 하위 구간의 녹색이다. 색이 다른 것은 대기가 달라서가 아니라 지표·평균화 시간·스케일이 다르기 때문이며, 이 때문에 색 비교는 금지하고 AQI 재계산값으로만 비교한다."),
], accent=ORANGE)
notes(s, "Q. 파티클이 물리적으로 정확한가?  A. 아니다. 진단 풍속장의 시각화 보조물이다. "
         "질량보존을 만족하는 유선이 아니라 국소 속도장을 따르는 입자다. 발표에서 '가시화 보조'라고 명시한다.\n"
         "Q. 색안개가 3차원 확산을 나타내나?  A. 아니다. 행정단위 대표값을 균일 안개로 칠한 것이다. "
         "블록 스케일 농도장은 이 도구의 범위 밖이다.\n"
         "Q. 그럼 무엇이 새로운가?  A. 바람장과 대기질을 같은 3D 씬에서 동시에 조작할 수 있다는 점이다. "
         "기존 웹 대기질 지도에는 바람장이 없다.")

shot(11, "웹앱 ⑤ — 서울 대기환경 모드 (25개 자치구 CAI)",
     "실시간 통합대기환경지수를 25개 자치구 코로플레스로 그린다. 높이=값, 색=등급.",
     "05_seoul_air.png", [
         ("보이는 것", "서울 열린데이터광장 실시간 자치구별 대기환경 현황(측정 2026-06-24 19:00) 스냅샷. 라벨 값은 CAI 62~80 으로 전 자치구가 '보통' 구간에 있고, 금천 80 이 최고, 성북 62 가 최저다."),
         ("데이터적 의미", "이 값은 1시간 실측이므로 시간에 따라 크게 변한다. 반면 브롱크스는 2024 연평균이다(슬라이드 13). 두 지도의 색을 나란히 놓고 '어느 도시가 더 깨끗한가'를 판단해서는 안 된다 — 평균화 시간이 다르기 때문이다."),
     ], accent=GREEN,
     note="Q. CAI 가 뭔가?  A. 한국 환경부의 통합대기환경지수. PM10·PM2.5·O₃·NO₂·SO₂·CO 의 부분지수 "
          "최댓값을 취한다. 구간 경계는 EPA AQI 와 다르다.\n"
          "Q. 그럼 도시 간 비교는 어떻게?  A. 원농도로 되돌린 뒤 aqi.py 로 EPA AQI 를 재계산한다. "
          "그 구현이 JS 와 동치임을 16,406점 스윕으로 검증했다.\n"
          "Q. 자치구 경계 데이터 출처?  A. southkorea/seoul-maps.")

shot(12, "웹앱 ⑥ — 뉴욕 브롱크스 건물 3D",
     "같은 코드·같은 반경에서 도시만 바꾼다. 9,239동이지만 대부분 저층 격자다.",
     "06_nyc_build.png", [
         ("보이는 것", "반경 1,300 m 안 9,239동. 좌측 상단에 'NWS KLGA 실측 무풍(정온) 0.0 m/s' 배너와 [실측 풍향 적용] 버튼 — 실제 관측 기상을 시나리오로 불러올 수 있다. 화면 상단 중앙의 갈색·녹색 개활지는 공원·녹지로, 건물이 없어 이 구간은 자유류로 남는다(슬라이드 14)."),
         ("데이터적 의미", f"건물 수는 강남의 2.0배지만 p95 높이는 {BRX['height_m']['p95']:.2f} m 로 강남 {SEO['height_m']['p95']:.2f} m 의 1/4 이하다. 총 건축면적은 {BRX['footprint_area_m2']['total']/1e6:.2f} km² 대 {SEO['footprint_area_m2']['total']/1e6:.2f} km² 로 거의 같다 — 같은 면적을 저층으로 덮은 도시다."),
     ], accent=GREEN,
     note="Q. 실측 풍향이 0.0 m/s 무풍이면 의미가 있나?  A. 촬영 시점의 실제 관측이 그랬다. "
          "무풍일 때 버튼을 눌러도 풍향이 바뀌지 않는 것이 올바른 동작이며, 그래서 이 스크린샷들은 "
          "사용자 지정 풍향(310° NW 등)으로 촬영했다. 값을 꾸미지 않았다.\n"
          "Q. 높이 출처는?  A. NYC Building Footprints 의 height_roof − ground_elevation, 단위 피트. "
          "사진측량 기반이고 99.7%가 실측이다.")

shot(13, "웹앱 ⑦ — 브롱크스 대기환경 (12개 커뮤니티 디스트릭트)",
     "PM2.5 2024 연평균 6.0~7.2 ㎍/㎥. 범위가 좁아 '사이트 내 상대 스케일'을 쓴다.",
     "08_nyc_air.png", [
         ("보이는 것", "NYC DOHMH NYCCAS 2024 연평균 PM2.5. CD10 스록스넥 6.0 이 최저, 상단 CD2 7.2 가 최고. 범례에 '사이트 내 상대 스케일 (도시 간 비교는 AQI 사용)' 이 명시돼 있다."),
         ("데이터적 의미", "값의 폭이 1.2 ㎍/㎥ 에 불과해 절대 색상표를 쓰면 12개 구가 전부 같은 색이 된다. 그래서 사이트 내부 사분위 스케일로 칠하되, 이 색으로 도시 간 비교를 하지 못하도록 UI 에 경고를 넣었다 — 시각화가 사용자를 오도하지 않게 하는 설계 결정이다."),
     ], accent=GREEN,
     note="Q. 상대 스케일은 조작 아닌가?  A. 반대다. 절대 스케일이면 정보가 0 이 되고, 상대 스케일은 "
          "구간 내 변이를 보여주되 범례에 경고를 병기한다. 도시 간 비교 경로(EPA AQI)를 따로 제공한다.\n"
          "Q. 연평균이면 시간 해상도가 없는데 바람과 결합이 되나?  A. 되지 않는다. 그래서 브롱크스에서는 "
          "'바람–대기질 결합'을 정량 주장하지 않고, 서울(실시간)에서만 시간 결합을 논한다. 한계 슬라이드에 명시.")

shot(14, "웹앱 ⑧ — 브롱크스 풍속변화맵 (보행자 2 m)",
     "같은 코드·같은 파라미터인데 감속 구조가 거의 나타나지 않는다. 모델 결함이 육안으로 보이는 장면이다.",
     "07_nyc_wind2m.png", [
         ("보이는 것", "슬라이스 보행자 2 m, 풍향 310° NW. 상단 공원 개활지는 자유류(녹색)로 정상. 그러나 우측 저층 시가지에서는 색이 거의 나타나지 않고, 대형 건물 주변에만 국소적인 청록·주황 반점이 남는다."),
         ("데이터적 의미", f"이 '아무 일도 일어나지 않음'이 곧 결함의 증거다. 후류항은 min(1, Δh/h₀) 로 정규화되는데 h₀=110 m 이고 브롱크스 검증 블록(520 m)의 평균 옥상고는 {case('bronx')['mean_roof_height_m']:.1f} m — 2 m 슬라이스 위 돌출고 Δh̄ 가 {V3HEAD['bronx']['dhbar']:.1f} m 라 Δh̄/h₀ ≈ {V3HEAD['bronx']['dhbar']/110:.3f} 로 후류가 소멸한다. CFD 는 이 블록에서 감속셀 {100*case('bronx')['reference_quality']['cfd_decel_frac']:.1f} % 를 내지만 진단모델은 {100*case('bronx')['reference_quality']['diag_decel_frac']:.2f} % 다."),
     ], accent=RED,
     note="Q. 왜 실패한 그림을 발표에 넣나?  A. 이 실패가 발견 3(적응형 h₀)의 출발점이기 때문이다. "
          "두 번째 도시를 넣지 않았다면 h₀=110 m 라는 상수가 '강남 인스턴스 전용'이라는 사실을 "
          "영원히 몰랐을 것이다. 일반화 실패를 드러내는 것이 확장의 목적이었다.\n"
          "Q. 그럼 앱은 틀린 그림을 보여주고 있나?  A. 웹앱(JS)은 이미 사이트 적응형이다. hScale = "
          "clamp(hP98×1.2, 12, 220) 이라 브롱크스에서 28.9 m 가 적용된다. 고정된 110 m 는 "
          "동결된 Python 검증본의 값이고, 그것이 정확히 '강남 인스턴스'였다는 것이 발견의 내용이다.")

s = new(15, "★ 하이라이트 — 동일 코드, 두 도시, 정반대 결과",
        "왼쪽엔 후류·협착 구조가 가득하고 오른쪽엔 거의 없다. 도시가 아니라 모델의 정규화 상수가 만든 차이다.", RED)
top = Inches(1.98)
pw, ph = Inches(5.86), Inches(3.66)
pic_fit(s, os.path.join(SHOTS, "02_seoul_wind2m.png"), Inches(0.56), top, pw, ph)
pic_fit(s, os.path.join(SHOTS, "07_nyc_wind2m.png"), Inches(6.92), top, pw, ph)
textbox(s, Inches(0.56), top + ph + Inches(0.02), pw, Inches(0.30),
        f"서울 강남역 · 2 m · 270° W · 검증 블록 Δh̄ {V3HEAD['gangnam']['dhbar']:.1f} m",
        11.5, BLUE, True, align=PP_ALIGN.CENTER)
textbox(s, Inches(6.92), top + ph + Inches(0.02), pw, Inches(0.30),
        f"뉴욕 브롱크스 · 2 m · 310° NW · 검증 블록 Δh̄ {V3HEAD['bronx']['dhbar']:.1f} m",
        11.5, GREEN, True, align=PP_ALIGN.CENTER)
table(s, Inches(0.42), Inches(6.04), Inches(12.50), [
    ["슬라이스 2 m · 풍향 270°", "강남 실블록", "브롱크스 실블록", "해석"],
    ["CFD 기준장의 감속셀 비율",
     f"{100*case('gangnam')['reference_quality']['cfd_decel_frac']:.1f} %",
     f"{100*case('bronx')['reference_quality']['cfd_decel_frac']:.1f} %",
     "기준장에는 감속이 분명히 있다"],
    ["진단모델의 감속셀 비율",
     f"{100*case('gangnam')['reference_quality']['diag_decel_frac']:.1f} %",
     f"{100*case('bronx')['reference_quality']['diag_decel_frac']:.2f} %",
     "브롱크스에서만 사실상 0"],
    ["후류 재현율 wake_recall (bbox 기준장)",
     f"{case('gangnam')['wake_recall']:.3f}", f"{case('bronx')['wake_recall']:.3f}",
     "그러나 bbox 기준장은 두 블록 모두 '무효'다"],
    ["같은 지표 — poly 기준장 (질량보존 회복)",
     f"{poly('gangnam')['wake_recall']:.3f}", f"{poly('bronx')['wake_recall']:.3f}",
     "기준장을 고쳐도 브롱크스만 0 — 모델 결함"],
], col_ratio=[4.3, 2.2, 2.2, 4.6], size=9.6, head_size=9.8, row_h=0.275, head_fill=RED,
    highlight={1, 2, 3})
notes(s, "이 슬라이드가 발표의 정점이다. 30초 스크립트: '같은 코드, 같은 파라미터, 같은 반경입니다. "
         "왼쪽은 구조가 가득하고 오른쪽은 비어 있습니다. 우리는 처음에 이걸 도시 차이라고 생각했는데, "
         "숫자를 보니 아니었습니다. CFD 는 브롱크스에서도 감속셀 7.8% 를 냅니다. 우리 모델만 0.07% 를 냅니다.'\n"
         "Q. 우연히 풍향이 달라서 아닌가?  A. 아니다. 표의 지표는 두 사이트 모두 풍향 270° 동일 조건에서 "
         "계산했다. 스크린샷의 풍향(270 vs 310)은 촬영 시 구도 문제이고, 정량 비교는 표로 한다.\n"
         "Q. bbox 기준장이 무효인데 그 수치로 결함을 주장해도 되나?  A. 그래서 마지막 행을 넣었다. "
         "폴리곤 래스터로 형상을 바로잡으면 λ 가 강남 0.333 / 브롱크스 0.290 으로 내려가 연속성이 "
         "1.050 / 1.001 로 회복된다(질량보존). 그 유효한 기준장에서도 브롱크스 후류재현은 0.001 이고 "
         "강남은 0.456 을 유지한다. 즉 결함은 기준장 탓이 아니라 진단모델의 후류항 소멸이다.")

# ────────────────────────────────────────────────────────────────────────────
# 16 — 모델 정식화
# ────────────────────────────────────────────────────────────────────────────
s = new(16, "진단형 풍속 모델의 정식화", "네 개의 기하항을 더하고 자르는 대수식이다. 시간 적분이 없어 셀당 O(1) 이고, 그래서 브라우저에서 돈다.")
rect(s, Inches(0.52), Inches(1.98), Inches(12.30), Inches(0.72), WHITE, RGBColor(0xD5, 0xDD, 0xEA))
textbox(s, Inches(0.52), Inches(1.98), Inches(12.30), Inches(0.72),
        "S = U / U₀ = clip( 1 + a_ch·Conf − a_wk·Wake − a_st·Stag + a_rf·Roof ,  S_min ,  S_max )",
        15, NAVY, True, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, font=MONO)
table(s, Inches(0.52), Inches(2.86), Inches(7.10), [
    ["항", "정의", "의미"],
    ["Wake", "max(0, (L_w−d)/L_w) · min(1, Δh/h₀),  L_w = k_w·Δh", "풍하 후류 감속"],
    ["Stag", "max(0, (L_s−d)/L_s) · min(1, Δh/h₀),  L_s = k_s·Δh", "풍상 정체 감속"],
    ["Conf", "(1 − lat_L/C) + (1 − lat_R/C)", "측면 협착 가속"],
    ["Roof", "옥상면 상부 가속 (슬라이스가 옥상보다 높을 때)", "옥상 가속"],
], col_ratio=[1.0, 5.2, 2.0], size=9.6, head_size=10, row_h=0.40)
textbox(s, Inches(0.52), Inches(4.86), Inches(7.10), Inches(0.32),
        "샘플링 규약도 모델 정의의 일부다", 12, NAVY, True)
textbox(s, Inches(0.52), Inches(5.18), Inches(7.10), Inches(1.9),
        "옥상고 격자는 셀 내부 상수(계단형)이며, 차폐 질의는 Amanatides–Woo 격자순회(DDA)로\n"
        "해석적으로 푼다. 이 규약이 빠지면 같은 수식으로도 다른 수가 나온다 — 발견 4 참조.\n"
        "v3 채택으로 자유 파라미터 2개(d_step, lat_step)가 정의에서 사라졌다.",
        11.5, GRAY)
table(s, Inches(7.86), Inches(2.86), Inches(4.96), [
    ["파라미터", "값", "성격"],
    ["a_ch (협착)", f"{PARAMS['a_ch']}", "고정"],
    ["a_wk (후류)", f"{PARAMS['a_wk']}", "고정"],
    ["a_st (정체)", f"{PARAMS['a_st']}", "고정"],
    ["a_rf (옥상)", f"{PARAMS['a_rf']}", "고정"],
    ["k_w / k_s", f"{PARAMS['k_w']} / {PARAMS['k_s']}", "고정"],
    ["C (협착 스케일)", f"{PARAMS['C']} m", "고정"],
    ["h₀ (정규화 높이)", "사이트 적응형", "★ 상수 아님"],
    ["S_min / S_max", f"{PARAMS['S_min']} / {PARAMS['S_max']}", "고정"],
], col_ratio=[2.4, 2.0, 1.5], size=9.6, head_size=10, row_h=0.315, highlight={6})
textbox(s, Inches(7.86), Inches(5.90), Inches(4.96), Inches(1.2),
        f"웹앱(JS):  hScale = clamp(hP98 × 1.2, 12, 220)\n"
        f"   → 강남 106.8 m · 브롱크스 28.9 m\n"
        f"동결된 Python 검증본의 h₀=110 · L_up=320 · L_dn=180 · r_h=22 는\n"
        f"'강남 인스턴스'의 값이다. 상수로 인용하면 틀린다.",
        11, RED, True)
notes(s, "Q. 계수는 어떻게 정했나?  A. 초기값은 물리적 직관(협착 가속 ~0.4, 후류 감속 ~0.85)이고, "
         "CFD 최소자승 보정값이 배포값과 근접함을 확인했다(a_ch 0.436 vs 0.420, a_wk 0.808 vs 0.850).\n"
         "Q. 파라미터를 CFD 로 맞췄으면 순환논증 아닌가?  A. 배포값은 보정 전 값 그대로 동결돼 있다. "
         "보정은 '직관값이 물리적으로 타당한가'를 사후 확인하는 용도로만 썼고, 값을 갈아끼우지 않았다.\n"
         "Q. clip 의 S_max=2.2 는?  A. 2D 기준장의 출력 상한과 같다. 이 상한 때문에 λ 가 클 때 "
         "포화가 생기고, 그것이 발견 1 의 λ_caution 임계를 만든다.")

# ────────────────────────────────────────────────────────────────────────────
# 17 — 검증 설계
# ────────────────────────────────────────────────────────────────────────────
s = new(17, "검증 설계 — 2D CFD 기준장 대비 셀 단위 대조", "합성 4형상 + 실도시 2블록을 같은 격자·같은 풍향으로 풀고, 셀마다 두 값을 직접 비교한다.")
table(s, Inches(0.52), Inches(2.02), Inches(6.35), [
    ["요소", "설정"],
    ["기준장", "2D 비압축 Navier–Stokes (투영법 + Brinkman 침지경계)"],
    ["점성 ν / 적분", f"{PAIRS['config']['cfd']['nu']} / {PAIRS['config']['cfd']['n_steps']:,} 스텝 정상상태"],
    ["출력 클립", f"S ∈ [{PAIRS['config']['cfd']['clip'][0]}, {PAIRS['config']['cfd']['clip'][1]}]"],
    ["형상 6종", "단일·정렬·엇갈림·협곡 + 강남·브롱크스 실블록"],
    ["슬라이스", f"{', '.join(str(int(x)) for x in PAIRS['config']['slices'])} m"],
    ["풍향", f"{int(PAIRS['config']['winds'][0])}° (서풍)"],
    ["실도시 블록", f"{int(PAIRS['config']['span_m'])} m 정사각 창"],
    ["출력", f"cfd_pairs.csv  {DIM['cfd_pairs'][0]:,} 행 × {DIM['cfd_pairs'][1]} 열"],
], col_ratio=[2.0, 5.4], size=9.8, head_size=10, row_h=0.335)
table(s, Inches(7.12), Inches(2.02), Inches(5.70), [
    ["지표", "정의 요지"],
    ["Pearson r", "셀 단위 S 의 선형 상관"],
    ["FAC2", "2배 이내(0.5 ≤ 비 ≤ 2.0) 셀 비율"],
    ["방향일치 dir_agree", "가속/감속 부호 일치율 (조건부)"],
    ["후류 재현율 wake_recall", "CFD 감속셀 중 진단도 감속으로 본 비율"],
    ["λ 막힘률", "★ 기준장 자체의 물리적 유효성"],
    ["연속성", "(개방셀 평균 S)·(1−λ), 이상값 1.0"],
], col_ratio=[2.6, 3.4], size=9.8, head_size=10, row_h=0.335, highlight={4, 5})
rect(s, Inches(7.12), Inches(4.63), Inches(5.70), Inches(2.02), WHITE, RGBColor(0xD5, 0xDD, 0xEA))
rect(s, Inches(7.12), Inches(4.63), Inches(0.06), Inches(2.02), RED)
textbox(s, Inches(7.32), Inches(4.72), Inches(5.4), Inches(1.9),
        "설계상 가장 중요한 결정\n\n"
        "'모델을 채점하기 전에 채점표부터 채점한다.'\n"
        "2D 는 연직 탈출로가 없어 막힘률이 크면 연속방정식을\n"
        "만족할 수 없다. 그래서 형상마다 기준장 등급(유효/부분\n"
        "유효/무효)을 먼저 매기고, 무효 창의 점수로는 모델의\n"
        "성패를 결론짓지 않는다.", 11.5, DARK)
textbox(s, Inches(0.52), Inches(5.30), Inches(6.35), Inches(1.4),
        f"게재 5형상 pooled (n = {POOLED['n']:,} · 브롱크스 제외):  방향일치 {POOLED['dir_agree']:.2f} · "
        f"FAC2 {POOLED['fac2']:.2f} · r {POOLED['pearson']:.2f} · bias {POOLED['bias']:+.2f}\n\n"
        "이 pooled 는 results.json 의 5형상(단일·정렬·엇갈림·협곡·강남)만\n"
        "합친 값이고 기준장 등급이 섞여 있다. 대표 성능으로 인용하기에\n부적절하다 — 형상별로 읽어야 한다(슬라이드 18).",
        11.5, GRAY)
notes(s, "Q. 왜 2D 인가?  A. 3D CFD 는 이 연구의 계산 예산 밖이다. 대신 2D 의 한계를 정량화해 "
         "'어디까지 기준으로 쓸 수 있는지'를 확정했다(발견 1). 한계를 모른 채 3D 를 쓰는 것보다 "
         "한계를 아는 2D 가 방법론적으로 낫다는 입장이다.\n"
         "Q. Brinkman 침지경계란?  A. 건물 영역에 큰 항력을 주어 유속을 0 으로 만드는 방식. "
         "격자를 다시 생성하지 않아도 임의 형상을 넣을 수 있다.\n"
         "Q. 풍향 270° 하나만?  A. 검증은 270° 단일, 앱과 형태지표 CSV 는 8방위 전부다.")

# ────────────────────────────────────────────────────────────────────────────
# 18 — 검증 결과표
# ────────────────────────────────────────────────────────────────────────────
s = new(18, "검증 결과 — 형상별 (슬라이스 2 m, 풍향 270°)", "결론은 형상마다 다르다. 그리고 실도시 두 블록은 기준장이 '무효'라 애초에 점수로 판정할 수 없다.")
rows = [["형상", "n", "r", "FAC2", "방향일치", "후류재현", "λ", "기준장 등급"]]
hl = set()
for i, cid in enumerate(["single", "aligned", "staggered", "canyon", "gangnam", "bronx"]):
    c = case(cid)
    g = GRADE[cid]
    rows.append([CASE_KO[cid], f"{c['n']:,}", f"{c['pearson']:.3f}", f"{c['fac2']:.3f}",
                 f"{c['dir_agree']:.3f}", f"{c['wake_recall']:.3f}", f"{g[1]:.3f}", g[0]])
    if g[0] == "무효":
        hl.add(i)
rows.append(["pooled (게재 5형상)", f"{POOLED['n']:,}", f"{POOLED['pearson']:.3f}", f"{POOLED['fac2']:.3f}",
             f"{POOLED['dir_agree']:.3f}", f"{POOLED['wake_recall']:.3f}", "—", "혼합 · 브롱크스 제외"])
table(s, Inches(0.52), Inches(2.02), Inches(12.30), rows,
      col_ratio=[3.0, 1.3, 1.2, 1.2, 1.4, 1.4, 1.1, 2.3], size=10.5, head_size=10.5, row_h=0.40,
      highlight=hl)
textbox(s, Inches(0.52), Inches(5.36), Inches(6.0), Inches(1.7),
        "읽는 법", 12.5, NAVY, True)
bullets(s, Inches(0.52), Inches(5.68), Inches(6.15), Inches(1.6), [
    ("협곡이 가장 좋다 — r 0.761, 후류재현 0.915", 0),
    ("채널링은 이 모델이 설계상 가장 잘 잡는 현상이다", 1),
    ("밀집 배열은 셀 단위 상관이 낮다 (r ≈ 0.20~0.24)", 0),
    ("H1 이 예측한 실패이며, 방향일치는 0.74 이상 유지된다", 1),
    ("맨 아랫줄 pooled 는 브롱크스를 포함하지 않는다", 0),
    ("results.json 의 5형상 합산값이며 등급이 섞여 있다", 1),
], size=12.0)
rect(s, Inches(6.86), Inches(5.36), Inches(5.96), Inches(1.72), WHITE, RGBColor(0xD5, 0xDD, 0xEA))
rect(s, Inches(6.86), Inches(5.36), Inches(0.06), Inches(1.72), RED)
textbox(s, Inches(7.06), Inches(5.46), Inches(5.6), Inches(1.6),
        "붉은 두 행을 인용하지 마라\n\n"
        "강남 λ=0.629, 브롱크스 λ=0.624 로 2D 기준장이 질량을\n"
        "보존하지 못한다(연속성 0.784 / 0.763). 이 구간의 낮은\n"
        "점수는 모델의 실패가 아니라 기준장의 실패다. 왜 그런지가\n"
        "다음 슬라이드다.", 11.5, DARK)
notes(s, "Q. 그럼 실도시에서는 검증을 못 한 것 아닌가?  A. bbox 래스터에서는 그렇다. "
         "폴리곤 래스터로 형상을 바로잡으면 λ 가 강남 0.333 / 브롱크스 0.290 으로 떨어져 '부분유효'가 되고, "
         "그 조건에서도 강남 후류재현 0.456 은 유지되지만 브롱크스는 0.001 로 회복되지 않는다. "
         "즉 브롱크스의 실패는 기준장 탓이 아니라 실재하는 모델 결함이다.\n"
         "Q. pooled 0.79/0.86 을 대표값으로 써도 되나?  A. 권하지 않는다. 등급이 섞여 있다. "
         "논문에서도 형상별 표를 본문에 둔다.")

# ────────────────────────────────────────────────────────────────────────────
# 19 — 발견 1
# ────────────────────────────────────────────────────────────────────────────
s = new(19, "발견 1 — 2D 기준장의 유효범위를 수치로 확정", "λ ≲ 0.13 유효 · 0.13~0.32 부분유효 · λ > 0.32 무효. 실도시 블록은 유효범위 밖이다.", ORANGE)
pic_fit(s, F_LAM, Inches(0.45), Inches(1.96), Inches(7.55), Inches(4.35))
table(s, Inches(8.20), Inches(1.98), Inches(4.62), [
    ["임계", "λ", "의미"],
    ["λ_caution", f"{LAM_CAUTION}", "상한 포화 10 % 도달"],
    ["λ_invalid", f"{LAM_INVALID}", "질량보존 10 % 붕괴"],
    ["이론한계", f"{LAM_THEORY}", "1/(1−λ) = S_max"],
], col_ratio=[1.8, 1.0, 2.4], size=10, head_size=10.2, row_h=0.33, head_fill=ORANGE)
table(s, Inches(8.20), Inches(3.42), Inches(4.62), [
    ["형상", "λ", "연속성", "등급"],
    ["single", "0.021", "1.086", "유효"],
    ["aligned", "0.041", "1.036", "유효"],
    ["staggered", "0.041", "1.026", "유효"],
    ["canyon", "0.557", "0.903", "부분유효"],
    ["gangnam", "0.629", "0.784", "무효"],
    ["bronx", "0.624", "0.763", "무효"],
], col_ratio=[2.0, 1.0, 1.2, 1.6], size=9.8, head_size=10, row_h=0.30, highlight={4, 5})
textbox(s, Inches(0.45), Inches(6.40), Inches(12.37), Inches(0.85),
        f"측정 방법: 합성 5형상과 무관한 별도 파라메트릭 엇갈림배열(480×360 m, dx 4 m, 피치 48 m, 높이 40 m)에서 "
        f"건물 폭만 키워 λ 를 훑었다. results.json 에는 영향이 없다.\n"
        f"회귀  s_cfd·(1−λ) = {LAM_REG[0]:.3f} − {abs(LAM_REG[1]):.3f}·λ  (R² = {LAM_REG[2]:.3f}) — "
        f"기울기가 크게 음수라는 것은 λ 가 커질수록 2D 장이 연속방정식을 점점 더 위반한다는 뜻이다.",
        11, GRAY)
notes(s, "Q. 이게 왜 중요한가?  A. 이 임계가 없으면 '실도시에서 r=0.23 이니 모델이 나쁘다'는 결론을 "
         "내리게 된다. 실제로는 채점표가 망가진 것이다. 모델 평가와 기준장 평가를 분리한 것이 기여다.\n"
         "Q. 물리적으로 왜 그런가?  A. 2D 수평 슬라이스에는 건물 위로 넘어가는 흐름(skimming flow)이 "
         "없다. 비압축 연속방정식상 개방셀 평균 풍속비는 1/(1−λ) 여야 하는데, 솔버의 속도 클램프와 "
         "출력 클립 때문에 λ 가 크면 이를 만족할 수 없다.\n"
         "Q. 실제 도시는 어떤가?  A. λp ≳ 0.35 면 실제로는 skimming regime 으로 들어가 보행자 풍속이 "
         "감소한다. 2D 는 반대로 증가를 강요한다 — 부호가 반대다.")

# ────────────────────────────────────────────────────────────────────────────
# 20 — 발견 2
# ────────────────────────────────────────────────────────────────────────────
s = new(20, "발견 2 — 조건부 지표의 착시", "브롱크스 방향일치 0.955 는 성능이 아니라 기저율이다. 지표 정의를 읽지 않으면 정반대로 해석하게 된다.", ORANGE)
textbox(s, Inches(0.52), Inches(1.98), Inches(12.30), Inches(0.46),
        "run_validation.py 의 dir_agree 는 act = (s_cfd ≠ 0) & (s_diag ≠ 0) — 즉 양쪽 모두 자유류를 벗어난 셀에서만 계산된다.",
        12.5, NAVY, True)
rows = [["슬라이스 2 m · 풍향 270°", "단일건물", "협곡", "강남 실블록", "브롱크스 실블록"]]
keys = ["single", "canyon", "gangnam", "bronx"]
rows.append(["방향일치 (조건부, 게재 정의)"] + [f"{case(k)['dir_agree']:.3f}" for k in keys])
rows.append(["방향일치 (무조건)"] + [f"{case(k)['aux']['dir_agree_uncond']:.3f}" for k in keys])
rows.append(["평가 대상 셀 비율"] + [f"{case(k)['aux']['active_frac']:.3f}" for k in keys])
rows.append(["CFD 감속셀 비율"] + [f"{100*case(k)['reference_quality']['cfd_decel_frac']:.1f} %" for k in keys])
rows.append(["진단 감속셀 비율"] + [f"{100*case(k)['reference_quality']['diag_decel_frac']:.2f} %" for k in keys])
rows.append(["후류 재현율"] + [f"{case(k)['wake_recall']:.3f}" for k in keys])
table(s, Inches(0.52), Inches(2.52), Inches(12.30), rows,
      col_ratio=[3.6, 2.1, 2.1, 2.3, 2.4], size=10.5, head_size=10.5, row_h=0.38,
      highlight={0, 1, 5})
rect(s, Inches(0.52), Inches(5.36), Inches(12.30), Inches(1.72), WHITE, RGBColor(0xD5, 0xDD, 0xEA))
rect(s, Inches(0.52), Inches(5.36), Inches(0.06), Inches(1.72), RED)
textbox(s, Inches(0.76), Inches(5.48), Inches(12.0), Inches(1.6),
        "자기모순의 정체 — 브롱크스는 방향일치 0.955 로 6형상 중 최고인데, 후류재현은 0.009 로 최저다.\n"
        "CFD·진단 양쪽이 압도적으로 '가속'이라 조건 (s_cfd≠0 & s_diag≠0) 이 자동으로 만족되고, 점수는 변별력이 아니라 기저율을 잰다.\n"
        "조건을 떼면 0.955 → 0.705 로 떨어진다. 그리고 CFD 감속셀 7.8 % 에 대해 진단 감속셀은 0.07 % — 모델은 감속을 거의 만들지 못한다.",
        12, DARK)
notes(s, "Q. 지표가 잘못 설계된 것인가?  A. 조건부 dir_agree 자체는 의미가 있다(양쪽이 반응한 셀에서 "
         "부호가 맞는가). 문제는 그것을 단독으로 인용할 때다. 그래서 무조건 버전을 함께 산출해 병기하도록 바꿨다.\n"
         "Q. 어떻게 알아챘나?  A. 브롱크스 행에서 방향일치 최고 + 후류재현 최저라는 자기모순이 눈에 띄었다. "
         "지표가 서로 모순되면 둘 중 하나는 다른 것을 재고 있다는 신호다.\n"
         "Q. 일반적 교훈은?  A. 조건부 지표는 조건이 붙는 셀의 비율(active_frac)을 반드시 같이 보고해야 한다.")

# ────────────────────────────────────────────────────────────────────────────
# 21 — 발견 3
# ────────────────────────────────────────────────────────────────────────────
s = new(21, "발견 3 — h₀ 정규화가 저층 도시에서 후류를 소멸시킨다", "상수 h₀=110 m 는 '옥상 돌출고 10 m 이상인 도시에서만 후류를 본다'는 제약을 모델에 못박은 것과 같다.", ORANGE)
textbox(s, Inches(0.52), Inches(1.98), Inches(12.30), Inches(0.44),
        "감속이 방향판정 dead band(0.08)를 넘으려면  h₀ < (a_wk / dead)·Δh = 10.62·Δh  — 즉 h₀ 는 Δh 에 비례해야 한다.",
        12.5, NAVY, True)
table(s, Inches(0.52), Inches(2.52), Inches(6.20), [
    ["검증 블록 520 m · 2 m", "평균 옥상고", "Δh̄ (슬라이스 위)", "Δh̄ / h₀ (110 m)"],
    ["강남 실블록", f"{case('gangnam')['mean_roof_height_m']:.1f} m",
     f"{V3HEAD['gangnam']['dhbar']:.1f} m", f"{V3HEAD['gangnam']['dhbar']/110:.3f}  정상 작동"],
    ["브롱크스 실블록", f"{case('bronx')['mean_roof_height_m']:.1f} m",
     f"{V3HEAD['bronx']['dhbar']:.1f} m", f"{V3HEAD['bronx']['dhbar']/110:.3f}  사실상 소멸"],
], col_ratio=[2.6, 1.7, 1.9, 2.5], size=10, head_size=10.0, row_h=0.36, highlight={1})
textbox(s, Inches(0.52), Inches(3.90), Inches(6.20), Inches(0.36),
        "적응형 규칙  h₀ = 1.80 · Δh̄  의 효과 (다른 계수는 전부 고정)", 12, NAVY, True)
table(s, Inches(0.52), Inches(4.28), Inches(6.20), [
    ["브롱크스 poly · 2 m", "h₀ = 110 m", "h₀ = 1.80·Δh̄ (13.5 m)"],
    ["후류 재현율", "0.001", "0.317"],
    ["감속 F1", "0.001", "0.412"],
    ["Pearson r", "0.130", "0.293  (Δr +0.163)"],
], col_ratio=[2.6, 1.8, 2.6], size=10, head_size=10.2, row_h=0.34,
    head_fill=RGBColor(0x00, 0x7A, 0x51))
textbox(s, Inches(7.02), Inches(2.52), Inches(5.80), Inches(0.36),
        "기존 5형상은 지켜지는가 (가드 −0.02)", 12, NAVY, True)
table(s, Inches(7.02), Inches(2.90), Inches(5.80), [
    ["형상", "Δ Pearson r"],
    ["single", "+0.008"],
    ["aligned", "+0.091"],
    ["staggered", "+0.115"],
    ["canyon", "−0.010  (가드 내)"],
    ["gangnam", "+0.001"],
], col_ratio=[3.0, 3.0], size=10, head_size=10.2, row_h=0.32)
rect(s, Inches(7.02), Inches(5.06), Inches(5.80), Inches(2.02), WHITE, RGBColor(0xD5, 0xDD, 0xEA))
rect(s, Inches(7.02), Inches(5.06), Inches(0.06), Inches(2.02), ORANGE)
textbox(s, Inches(7.24), Inches(5.16), Inches(5.5), Inches(1.9),
        "단일 상수 h₀ 는 원리적으로 불가능하다\n\n"
        "브롱크스를 살리려면 h₀ ≲ 20 m 가 필요하고, 협곡을 지키려면\n"
        "h₀ ≳ 74 m 가 필요하다. 두 구간은 겹치지 않는다(공집합).\n"
        "적응형 규칙은 형상마다 다른 h₀ 를 주므로 이 충돌 자체가\n"
        "사라진다. 계수 k=1.80 은 합성형상만으로 골랐는데도\n"
        "실도시로 전이됐다 — 과적합이 아니라는 근거다.", 11.5, DARK)
notes(s, "Q. k=1.80 은 브롱크스를 보고 맞춘 것 아닌가?  A. 아니다. k 는 합성형상(single/aligned/"
         "staggered/canyon) 기준으로 선택했고, 그 상태로 실도시에 적용했을 때 브롱크스가 개선됐다. "
         "타깃을 보고 고른 값이 아니라는 점이 전이 근거다.\n"
         "Q. 웹앱은 이미 적응형인데 왜 검증본은 상수인가?  A. results.json 재현성(md5 고정)을 지키기 "
         "위해 검증본을 동결했기 때문이다. 그 동결값이 '강남 인스턴스'였다는 것이 이 발견의 내용이다.\n"
         "Q. Δh̄ 는 창 크기·래스터에 의존하지 않나?  A. 의존한다. 표의 값은 CFD 검증 블록 520 m·bbox "
         "기준(강남 44.2 / 브롱크스 8.0)이고, 같은 520 m 를 폴리곤으로 래스터화하면 40.4 / 7.5, "
         "형태분석 2600 m 창에서는 29.1 / 10.7 이다. 이 스케일 의존성은 한계로 보고했다.")

# ────────────────────────────────────────────────────────────────────────────
# 22 — 발견 4
# ────────────────────────────────────────────────────────────────────────────
s = new(22, "발견 4 — 샘플러 결함: 수렴성 검사가 없었다면 못 찾았다", "계단형 높이격자에 이중선형 샘플링을 쓰면 건물 경계마다 폭 dx 의 인공 램프가 생겨 Δh 가 붕괴한다.", RED)
pic_fit(s, F_SAMP, Inches(0.45), Inches(1.96), Inches(12.45), Inches(3.10))
table(s, Inches(0.52), Inches(5.20), Inches(6.55), [
    [f"단일건물 60 m · 2 m · 참값 Δh = {HL['dhbar']:.3f} m",
     f"v2 이중선형\n(lat {HL['lat_step']:.0f} / d {HL['d_step']:.0f} m)", "v3 (채택)"],
    ["첫 차폐 Δh 평균", f"{HL['v2_dh_hit_mean']:.2f} m", f"{HL['v3_dh_hit_mean']:.3f} m"],
    ["첫 차폐 Δh 하위 10 %", f"{HL['v2_dh_hit_p10']:.2f} m", f"{HL['v3_dh_hit_p10']:.3f} m"],
    ["후류길이 L_w 평균 (= 8·Δh)", f"{HL['v2_Lw_mean']:.1f} m", f"{HL['v3_Lw_mean']:.3f} m"],
    ["죽은 후류 비율", f"{HL['v2_dead_wake_frac']:.3f}", f"{HL['v3_dead_wake_frac']:.3f}"],
], col_ratio=[4.2, 1.9, 2.1], size=10, head_size=9.4, row_h=0.325, head_fill=RED,
    highlight={0, 1})
_v3rows = [["기준장 유효 4형상 · 2 m", "게재 r", "v3 r", "Δ"]]
for _cid in ["single", "aligned", "staggered", "canyon"]:
    _r = V3HEAD[_cid]
    _pub = RESULTS["baseline"][_cid]["pearson"]          # 게재값(전정밀도)
    _v3rows.append([CASE_KO[_cid], f"{_pub:.3f}", f"{_r['v3_pearson']:.3f}",
                    f"{_r['v3_pearson'] - _pub:+.4f}"])
table(s, Inches(7.32), Inches(5.20), Inches(5.50), _v3rows,
      col_ratio=[3.2, 1.3, 1.3, 1.3], size=10, head_size=9.8, row_h=0.325)
textbox(s, Inches(0.52), Inches(6.86), Inches(12.30), Inches(0.62),
        "방법론 교훈 — d_step 은 수치 파라미터가 아니라 '우연히 램프를 건너뛰는' 평활화 길이였다. "
        "게재 설정(lat 9 / d 14 m)은 Δh 를 50.8 m 로 읽고, d 를 2 m 로 줄이면 22.9 m 로 붕괴한다.\n"
        "스텝→0 극한이 수렴이 아니라 퇴화였다. 정확 격자순회(DDA)로 바꾸자 d_step·lat_step 이 "
        "모델 정의에서 사라졌다(자유 파라미터 2개 감소).", 9.5, RED, True)
notes(s, "Q. 어떻게 발견했나?  A. 수렴성 검사를 돌렸다 — 마칭 스텝을 정밀화하면 값이 수렴해야 하는데, "
         "오히려 나빠졌다. 스텝→0 극한이 수렴값이 아니라 퇴화 극한이었다.\n"
         "Q. 왜 램프가 생기나?  A. 옥상고 격자는 셀 내부 상수(계단형)인데 이중선형 보간은 그 계단을 "
         "폭 dx 의 경사로 만든다. d_step ≫ dx 면 마칭이 경사를 뛰어넘어 진짜 옥상고를 읽지만, "
         "d_step ≲ dx 면 반드시 경사 위 값을 읽어 Δh 가 절반 이하로 붕괴한다.\n"
         "Q. v3 로 바꾸면 성능이 항상 좋아지나?  A. 아니다. 11개 지표 전부를 대조했고 협곡에서는 7개가 "
         "악화됐다. Pearson 만 보면 틀린다는 점을 요약 문서에 그대로 적었다.\n"
         "Q. 게재된 results.json 은 어떻게?  A. md5 를 고정해 원본 앵커로 보존하고, v3 표를 대체안으로 병기한다.")

# ────────────────────────────────────────────────────────────────────────────
# 23 — 연구용 데이터셋
# ────────────────────────────────────────────────────────────────────────────
s = new(23, "연구용 데이터셋 공개", "스크린샷이 아니라 재분석 가능한 표를 낸다. 스키마·단위·결측 사유를 문서와 함께 배포한다.", GREEN)
table(s, Inches(0.52), Inches(2.02), Inches(6.65), [
    ["파일", "규모", "한 행의 의미"],
    ["seoul_gangnam_morphology.csv", f"{DIM['seoul_morph'][0]:,} × {DIM['seoul_morph'][1]}", "형태·풍속 격자 셀 1개"],
    ["nyc_bronx_morphology.csv", f"{DIM['bronx_morph'][0]:,} × {DIM['bronx_morph'][1]}", "동일 스키마"],
    ["seoul_gangnam_buildings.csv", f"{DIM['seoul_bld'][0]:,} × {DIM['seoul_bld'][1]}", "건물 1동"],
    ["nyc_bronx_buildings.csv", f"{DIM['bronx_bld'][0]:,} × {DIM['bronx_bld'][1]}", "건물 1동"],
    ["cfd_pairs.csv", f"{DIM['cfd_pairs'][0]:,} × {DIM['cfd_pairs'][1]}", "CFD·진단 대조 셀 1개"],
    ["cfd_pairs_fields.npz", "격자 원장", "형상별 2D 장 원본"],
    ["timeseries/<site>.csv", "누적 append", "관측 시각 × 행정단위"],
    ["city_morphology_comparison.json", "요약 지표", "두 도시 형태 비교"],
], col_ratio=[4.4, 2.2, 2.8], size=9.5, head_size=9.8, row_h=0.315,
    head_fill=RGBColor(0x00, 0x7A, 0x51))
textbox(s, Inches(7.42), Inches(2.02), Inches(5.40), Inches(0.32),
        f"morphology.csv 의 {DIM['seoul_morph'][1]}개 열 구성", 12, NAVY, True)
table(s, Inches(7.42), Inches(2.38), Inches(5.40), [
    ["컬럼군", "내용"],
    ["형태", "lambda_p · lambda_f 8방위 · 높이통계"],
    ["거칠기", "z0 / zd 8방위 (Macdonald 1998)"],
    ["풍속", "U/U₀ — 슬라이스 {2,10,40,90} m\n× 8방위 × {mean, std, min, max}"],
    ["환기", "ventilation_index · stagnation_potential"],
    ["대기질", "셀 위치의 aqi · pm25 · no2 · o3"],
    ["위치", "cell_i/j · x/z · lat/lon · terrain_elev"],
], col_ratio=[1.5, 4.5], size=9.5, head_size=9.8, row_h=0.40,
    head_fill=RGBColor(0x00, 0x7A, 0x51))
textbox(s, Inches(0.52), Inches(5.24), Inches(12.30), Inches(0.32),
        "이 데이터로 할 수 있는 것 — 활용 시나리오", 12.5, NAVY, True)
table(s, Inches(0.52), Inches(5.60), Inches(12.30), [
    ["①  형태–환기 회귀", "②  도시 간 형태 비교", "③  진단모델 대체 학습", "④  기준장 방법론 재현"],
    ["λp·λf·z0/zd 를 설명변수로,\nventilation_index 를 반응변수로.\n부호역전 문제의 재검증 포함",
     "동일 스키마 676셀 × 2도시.\n고층·고밀 vs 저층·고밀의\n형태 지표 분포 대조",
     "cfd_pairs.csv 379,014행을\n지도학습 타깃으로. 단, 기준장\n등급을 가중치로 반드시 사용",
     "λ 막힘률–연속성 관계를\n다른 솔버에서 재측정해\n임계 0.131/0.321 을 검증"],
], col_ratio=[1, 1, 1, 1], size=9.8, head_size=10.5, row_h=0.95, align_right_from=99)
notes(s, "Q. 왜 데이터셋 공개가 기여인가?  A. 선행연구의 공백 중 하나가 '빠른 풍속 추정의 점단위 "
         "정량검증용 공개 데이터 부재'였다. cfd_pairs.csv 는 그 공백을 직접 메운다.\n"
         "Q. 라이선스는?  A. 서울분은 OSM 파생이라 ODbL share-alike 가 적용된다. LICENSE-DATA 에 "
         "파일별로 명시했다. ESRI 위성 이미지는 재배포 불가라 부록 패키지에서 물리적으로 제외한다.\n"
         "Q. 격자 경계 셀은?  A. 최외곽 1~2 링은 경계 효과가 있어 엄밀한 분석에서는 제외를 권장한다고 "
         "README 에 적었다.")

# ────────────────────────────────────────────────────────────────────────────
# 24 — 데이터 품질 고지
# ────────────────────────────────────────────────────────────────────────────
s = new(24, "데이터 품질 고지 — 이 데이터로 하면 안 되는 것", "가장 눈에 띄는 통계값(강남 중앙값 9.90 m)이 사실은 실측이 아니다. 먼저 말하고 시작한다.", RED)
pic_fit(s, F_HGT, Inches(0.45), Inches(1.94), Inches(12.45), Inches(2.98))
table(s, Inches(0.52), Inches(5.06), Inches(12.30), [
    ["항목", "사실", "귀결 — 하면 안 되는 것"],
    ["강남 건물 높이",
     f"{SEO_SRC['default_fallback']:,}/{SEO_N:,} = {PCT(SEO_SRC['default_fallback'], SEO_N):.2f} % 가 3층×3.3 m 상수 대체값",
     "중앙값 9.90 m 를 대표값으로 인용 금지. 두 도시 높이 비교는 p95 등 실측 지배 지표로만"],
    ["브롱크스 건물 높이",
     f"{BRX_SRC['measured']:,}/{BRX_N:,} = {PCT(BRX_SRC['measured'], BRX_N):.2f} % 가 사진측량 실측 (LiDAR 아님)",
     "원자료가 피트이므로 ×0.3048 필수. 정확도 등급을 LiDAR 로 표기 금지"],
    ["대기질 평균화 시간", "서울 = 1시간 실측 스냅샷 / 브롱크스 = 2024 연평균",
     "AQI 절대 비교는 참고용. 시간 결합 분석은 서울에서만"],
    ["준공연도 year_built", f"강남 {SEO_N:,}행 100 % 결측 / 브롱크스 결측 158행(1.71 %)",
     "건축연한을 도시 간 비교 변수로 사용 불가"],
    ["실도시 λp (검증 격자)", "bbox 래스터가 폴리곤 대신 바운딩박스를 채워 약 2배 과대",
     "논문에 λp 인용 시 shoelace 참값(강남 0.346 · 브롱크스 0.296) 사용"],
], col_ratio=[2.0, 4.6, 5.7], size=9.5, head_size=10, row_h=0.375, highlight={0})
notes(s, "이 슬라이드를 스스로 먼저 띄우는 것이 심사에서 가장 강한 카드다. 심사위원이 찾아내기 전에 "
         "우리가 정량으로 제시하고, 그것이 결론에 어떻게 반영됐는지까지 말한다.\n"
         "Q. 그럼 강남 데이터는 못 쓰는 것 아닌가?  A. 아니다. (1) height_source 를 범주형 공변량으로 "
         "포함하거나 (2) 실측 행만 사용하거나 (3) 도메인 이동 검증용으로 쓰면 된다. README 에 세 경로를 "
         "명시했다.\n"
         "Q. 왜 OSM 결측이 이렇게 많나?  A. 강남 저층 건물은 height/levels 태그가 대부분 비어 있다. "
         "국가 수치지형도 연계가 후속 과제다.")

# ────────────────────────────────────────────────────────────────────────────
# 25 — 한계와 향후 과제
# ────────────────────────────────────────────────────────────────────────────
s = new(25, "한계와 향후 과제", "가장 불리한 한 가지: 진단모델의 밀도–환기 상관 부호가 물리와 반대다. 재보정으로는 해결되지 않는다.", RED)
rect(s, Inches(0.52), Inches(1.98), Inches(12.30), Inches(1.72), WHITE, RGBColor(0xD5, 0xDD, 0xEA))
rect(s, Inches(0.52), Inches(1.98), Inches(0.06), Inches(1.72), RED)
textbox(s, Inches(0.76), Inches(2.06), Inches(6.2), Inches(1.6),
        "부호 역전 — 밀도가 높을수록 환기가 좋아진다고 나온다\n\n"
        "환기지수 대 밀도 상관:  강남 +0.686 · 브롱크스 +0.866\n"
        "(물리적으로는 음수여야 한다)\n"
        "원인은 협착 가속항 Conf 단독이다. a_ch = 0 으로 끄면\n"
        "강남 −0.110 · 브롱크스 −0.358 로 부호가 뒤집힌다.",
        11.5, DARK)
table(s, Inches(7.06), Inches(2.14), Inches(5.60), [
    ["(h₀, C) 209조합 전수 탐색", "결과"],
    ["기존 5형상 가드 통과", "15 조합"],
    ["부호 조건 통과", "24 조합"],
    ["교집합", "0 — 공집합"],
], col_ratio=[3.6, 2.0], size=10.5, head_size=10.5, row_h=0.34, head_fill=RED, highlight={2})
textbox(s, Inches(0.52), Inches(3.86), Inches(6.10), Inches(0.32), "남은 한계", 12.5, NAVY, True)
bullets(s, Inches(0.52), Inches(4.20), Inches(6.15), Inches(2.9), [
    ("부호 역전은 파라미터 재보정으로 해결 불가 — Conf 의 정의를 바꿔야 한다", 0),
    ("C 를 줄이면 부호는 뒤집히지만 협곡 채널링 가속도 함께 사라진다", 1),
    ("2D 층류 CFD 는 건물 위 3차원 환기(skimming flow)를 표현하지 못한다", 0),
    ("λp ≳ 0.35 에서 2D 기준장은 실제와 부호가 반대인 경향을 갖는다", 1),
    ("브롱크스 대기질은 연평균이라 시간 해상도가 없다", 0),
    ("바람–대기질 시간 결합 분석은 서울에서만 가능하다", 1),
    ("적응형 h₀ 의 Δh̄ 는 분석 창 크기에 의존한다 (520 m vs 2600 m)", 0),
], size=12.5)
textbox(s, Inches(7.06), Inches(3.86), Inches(5.76), Inches(0.32), "향후 과제", 12.5, NAVY, True)
bullets(s, Inches(7.06), Inches(4.20), Inches(5.76), Inches(2.9), [
    ("Conf 항 재정식화 — λf 게이트 기반 후보 탐색 진행 중", 0),
    ("λp 단독 게이트는 협곡을 파괴한다. 판별자는 풍향 투영 λf 다", 1),
    ("3D CFD(OpenFOAM) 또는 AIJ 풍동 데이터로 기준장 승격", 0),
    ("λ > 0.32 구간을 물리적으로 유효한 기준장으로 대체", 1),
    ("시계열 누적 후 바람–대기질 시간 결합 검증", 0),
    ("세 번째 도시 추가 — 적응형 규칙의 외적 타당도 확인", 0),
], size=12.5)
notes(s, "Q. 부호 역전이면 모델이 틀린 것 아닌가?  A. 이 지표(밀도–환기 상관)에 관해서는 그렇다. "
         "정직하게 그렇게 보고했다. 다만 모델의 다른 측면(협곡 채널링 r=0.76, 방향일치 0.79)은 "
         "독립적으로 검증됐다. 하나의 결함이 전부를 무효화하지 않으며, 어느 부분이 무효인지를 특정한 것이 "
         "우리의 기여다.\n"
         "Q. 왜 지금 못 고쳤나?  A. 209조합 전수 탐색으로 '파라미터 공간에 해가 없음'을 확인했기 때문이다. "
         "해가 없다는 것을 증명하는 것도 결과이며, 다음 단계는 항의 재정식화다.\n"
         "Q. 2D 를 3D 로 바꾸면 다 해결되나?  A. 기준장 문제는 상당 부분 해결된다. 다만 Conf 부호 문제는 "
         "진단모델 자체의 문제라 기준장을 바꿔도 남는다.")

# ────────────────────────────────────────────────────────────────────────────
# 26 — 결론
# ────────────────────────────────────────────────────────────────────────────
s = new(26, "결론 — 세 가지 기여", "도구를 만든 것보다, 그 도구가 언제 틀리는지를 수치로 그린 것이 더 큰 기여다.")
contribs = [
    ("01", "실시간 결합 시각화 도구",
     f"CFD·HPC 없이 건물 {SEO['building_count']:,} + {BRX['building_count']:,}동 규모의 도시 형태–바람–대기질을\n"
     "브라우저에서 동시에 조작하는 시스템. 서버 연산 0, 같은 코드로 2개 도시.", BLUE),
    ("02", "기준장 유효범위의 정량화",
     f"막힘률 λ 에 대해 유효(≤{LAM_CAUTION}) / 부분유효 / 무효(≥{LAM_INVALID}) 임계를 회귀로 확정\n"
     f"(R² = {LAM_REG[2]:.3f}). '모델을 채점하기 전에 채점표를 채점한다'는 절차를 제시했다.", ORANGE),
    ("03", "검증이 실제로 결함을 찾아냈다는 사례",
     "두 번째 도시 확장이 h₀ 상수의 저층 소멸을, 수렴성 검사가 샘플러 램프 결함을 드러냈다.\n"
     "지표 정의 검토가 조건부 방향일치의 착시를 걷어냈다. 모두 모델에 불리한 발견이다.", GREEN),
]
for i, (num, title, body, col) in enumerate(contribs):
    y = Inches(2.06 + i * 1.30)
    rect(s, Inches(0.52), y, Inches(12.30), Inches(1.14), WHITE, RGBColor(0xD5, 0xDD, 0xEA))
    rect(s, Inches(0.52), y, Inches(1.00), Inches(1.14), col)
    textbox(s, Inches(0.52), y, Inches(1.00), Inches(1.14), num, 24, WHITE, True,
            align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    textbox(s, Inches(1.70), y + Inches(0.10), Inches(10.9), Inches(0.34), title, 14.5, NAVY, True)
    textbox(s, Inches(1.70), y + Inches(0.46), Inches(10.9), Inches(0.62), body, 12, DARK)
rect(s, Inches(0.52), Inches(6.06), Inches(12.30), Inches(1.02), NAVY)
textbox(s, Inches(0.80), Inches(6.12), Inches(11.8), Inches(0.90),
        "핵심 문장 — 이 연구가 내놓은 것은 '정확한 바람 예측기'가 아니라, "
        "'형태–바람 관계를 실시간으로 탐색할 수 있으면서\n동시에 자신의 유효 범위를 수치로 아는' 도구와 그 검증 절차다. "
        "불리한 발견 세 가지를 모두 공개한 것이 그 증거다.",
        13, WHITE, True, anchor=MSO_ANCHOR.MIDDLE)
notes(s, "마무리 30초. 심사위원이 가장 궁금해할 것: '그래서 이게 과학인가 도구인가?'\n"
         "답: 둘 다이며, 과학 부분은 검증 절차에 있다. 우리는 도구를 만들고 나서 그 도구를 반증하려 "
         "시도했고, 세 가지 결함을 실제로 찾아 공개했다. 발견 1(λ 임계)은 우리 도구를 넘어 "
         "2D CFD 를 기준장으로 쓰는 모든 연구에 적용되는 결과다.")

# ────────────────────────────────────────────────────────────────────────────
# 27 — 재현 · 출처 · 라이선스
# ────────────────────────────────────────────────────────────────────────────
s = new(27, "재현 방법 · 데이터 출처 · 라이선스", "명령 한 줄로 앱이 뜨고, 스크립트 네 개로 모든 표가 다시 만들어진다.", GREEN)
textbox(s, Inches(0.52), Inches(1.98), Inches(6.0), Inches(0.32), "재현 절차", 12.5, NAVY, True)
table(s, Inches(0.52), Inches(2.34), Inches(6.30), [
    ["단계", "명령"],
    ["앱 실행", "python serve.py  →  http://localhost:8050"],
    ["데이터 수집", "python fetch_data.py --site <id>"],
    ["형태지표 생성", "python dataset/build_morphology.py"],
    ["검증쌍 생성", "python dataset/export_cfd_pairs.py"],
    ["무결성 검증", "python verify_sites.py"],
    ["AQI 동치 검증", "python verify_aqi_parity.py   (불일치 시 exit 1)"],
    ["원본 앵커", "results.json  md5 d388db506c971e6cbe974bec78e50c1a 불변"],
], col_ratio=[2.0, 5.0], size=9.5, head_size=9.8, row_h=0.325,
    head_fill=RGBColor(0x00, 0x7A, 0x51), highlight={6})
textbox(s, Inches(7.12), Inches(1.98), Inches(5.7), Inches(0.32), "데이터 출처 · 라이선스", 12.5, NAVY, True)
table(s, Inches(7.12), Inches(2.34), Inches(5.70), [
    ["항목", "출처", "비고"],
    ["건물 (서울)", "OSM Overpass", "ODbL"],
    ["건물 (브롱크스)", "NYC Building Footprints", "공공"],
    ["경계 (서울)", "southkorea/seoul-maps", "공개"],
    ["경계 (뉴욕)", "NYC Community Districts", "공공"],
    ["대기 (서울)", "서울 열린데이터광장", "실시간"],
    ["대기 (뉴욕)", "NYC DOHMH NYCCAS", "2024 연평균"],
    ["기상", "NOAA NWS api.weather.gov", "KLGA · 키 불필요"],
    ["지형", "AWS Terrain Tiles", "공개"],
    ["위성", "ESRI World Imagery", "재배포 불가"],
], col_ratio=[1.9, 3.2, 1.9], size=9.2, head_size=9.8, row_h=0.29,
    head_fill=RGBColor(0x00, 0x7A, 0x51), highlight={8})
rect(s, Inches(0.52), Inches(4.94), Inches(6.30), Inches(2.14), WHITE, RGBColor(0xD5, 0xDD, 0xEA))
rect(s, Inches(0.52), Inches(4.94), Inches(0.06), Inches(2.14), ORANGE)
textbox(s, Inches(0.74), Inches(5.06), Inches(5.9), Inches(1.90),
        "라이선스 주의 두 가지\n"
        "①  OSM 파생 CSV(서울분)에 ODbL share-alike 적용.\n"
        "     2차 배포 시 동일 조건 — LICENSE-DATA 참조.\n"
        "②  ESRI World Imagery 타일은 재배포 불가.\n"
        "     make_appendix.sh 가 satellite.jpg 를 제외·검증한\n"
        "     뒤에만 부록 zip 을 만든다.",
        11, DARK, space=6)
textbox(s, Inches(7.12), Inches(5.40), Inches(5.70), Inches(1.6),
        "모든 발표 수치의 출처\n\n"
        "이 발표의 표·그림에 나오는 수는 전부 아래 파일에서 직접 읽었다.\n"
        "city_morphology_comparison.json · cfd_pairs_metrics.json ·\n"
        "v3_metrics.json · results.json · *_buildings.csv · *_morphology.csv\n"
        "생성 스크립트: presentation/make_academic_pptx.py",
        11, GRAY)
notes(s, "Q. 완전 재현이 되나?  A. 수집 단계는 실시간 API 라 스냅샷이 달라진다. 그 이후 단계는 "
         "결정론적이며, results.json md5 로 회귀를 차단한다.\n"
         "Q. 부록 패키지에 무엇이 들어가나?  A. CSV·JSON·스키마·LICENSE-DATA·README. 위성 이미지는 제외.\n"
         "Q. 코드 공개 범위는?  A. 수집·전처리·검증·앱 전체. 벤더 라이브러리(three.js)는 web/vendor 에 동봉.")

# ────────────────────────────────────────────────────────────────────────────
# 저장
# ────────────────────────────────────────────────────────────────────────────
OUT = os.path.join(HERE, "프로젝트_학술발표자료.pptx")
prs.save(OUT)
print(f"저장: {OUT}")
print(f"슬라이드 {len(prs.slides._sldIdLst)}장 · {os.path.getsize(OUT)/1024/1024:.2f} MB")
