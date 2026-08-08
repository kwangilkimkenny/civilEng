"""논문·발표용 도식(png) 일괄 생성: 시스템 구조도, 진단모델 모식도, 검증요약,
v1→v2 개선, 풍환경 등급(NEN 8100 단순화), 환기지수–도시밀도 결합."""
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mp
import matplotlib.font_manager as fm

HERE = os.path.dirname(__file__)
FIG = os.path.join(HERE, "..", "figures")
VAL = os.path.join(HERE, "validation")
os.makedirs(FIG, exist_ok=True)
sys.path.insert(0, VAL)

for cand in ["/System/Library/Fonts/AppleSDGothicNeo.ttc",
             "/System/Library/Fonts/Supplemental/AppleGothic.ttf"]:
    if os.path.exists(cand):
        fm.fontManager.addfont(cand)
        matplotlib.rcParams["font.family"] = fm.FontProperties(fname=cand).get_name()
        break
matplotlib.rcParams["axes.unicode_minus"] = False
BLUE, GREEN, ORANGE, RED, GRAY = "#2563eb", "#00a36c", "#f59e0b", "#ef4444", "#64748b"

R = json.load(open(os.path.join(VAL, "results.json")))


# ---------------------------------------------------------------- 1. 시스템 구조도
def fig_architecture():
    fig, ax = plt.subplots(figsize=(11, 6.2)); ax.axis("off")
    ax.set_xlim(0, 100); ax.set_ylim(0, 100)

    def box(x, y, w, h, text, c, fs=10, tc="white"):
        ax.add_patch(mp.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.6,rounding_size=2",
                     fc=c, ec="none"))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", color=tc,
                fontsize=fs, weight="bold", linespacing=1.4)

    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", color=GRAY, lw=1.8))

    ax.text(50, 96, "그림 1. 시스템 구조 — 실시간 웹 시각화(상단)와 CFD 검증(하단)의 2계층",
            ha="center", fontsize=12, weight="bold")
    # 데이터 계층
    box(3, 78, 20, 11, "OSM 건물\nfootprint·높이", BLUE, 9)
    box(26, 78, 20, 11, "지형 DEM\n(AWS Terrarium)", BLUE, 9)
    box(49, 78, 22, 11, "위성영상\n(ESRI World Imagery)", BLUE, 9)
    box(74, 78, 23, 11, "실시간 대기질\n(서울 25개 자치구)", BLUE, 9)
    ax.text(50, 91.5, "공개 데이터", ha="center", color=GRAY, fontsize=10, weight="bold")
    # 처리
    box(15, 58, 32, 12, "전처리(Python)\n좌표투영·래스터화·타일스티칭", GREEN, 9)
    box(53, 58, 33, 12, "진단형 풍속 모델 v2\n후류·정체·협착·옥상가속", GREEN, 9)
    for x in (13, 36, 60, 85): arrow(x, 78, 30 if x < 40 else 69, 70)
    # 실시간 웹앱
    box(8, 35, 84, 13, "three.js / WebGL 실시간 렌더링  ·  건물 압출 + 위성지형 + 시간대 그림자\n"
        "대기질 색안개 · 공기흐름 파티클 · 풍속변화 히트맵(보행자/중층/옥상)", ORANGE, 9.5)
    arrow(31, 58, 45, 48); arrow(69, 58, 60, 48)
    # 검증 계층
    box(8, 12, 38, 14, "2D Navier–Stokes CFD (검증엔진)\n투영법+침지경계 · 기준 유동장", "#7c3aed", 9.5)
    box(54, 12, 38, 14, "정량 검증\nPearson r·RMSE·FAC2·방향일치·풍환경등급", "#7c3aed", 9.5)
    arrow(46, 19, 54, 19)
    arrow(55, 58, 27, 26); ax.text(34, 40, "동일 형상·격자", color=GRAY, fontsize=8, rotation=64)
    arrow(73, 35, 73, 26)
    fig.savefig(os.path.join(FIG, "fig1_architecture.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- 2. 진단모델 모식도
def fig_model_schematic():
    fig, ax = plt.subplots(figsize=(10, 5.2))
    ax.set_xlim(0, 100); ax.set_ylim(0, 60); ax.axis("off")
    ax.text(50, 57, "그림 2. 진단형 풍속 모델의 4개 지오메트리 항", ha="center", fontsize=12, weight="bold")
    # 바람 방향
    ax.annotate("", xy=(20, 30), xytext=(4, 30), arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=3))
    ax.text(11, 33.5, "바람 U₀", color=BLUE, fontsize=11, weight="bold", ha="center")
    # 건물
    b = mp.Rectangle((44, 20), 12, 20, fc=GRAY, ec="k"); ax.add_patch(b)
    ax.text(50, 30, "건물", color="white", ha="center", va="center", weight="bold")
    # 정체(앞)
    ax.add_patch(mp.Ellipse((38, 30), 14, 22, fc=BLUE, alpha=0.25, ec="none"))
    ax.text(33, 30, "① 풍상 정체\n(감속)", ha="center", fontsize=9, color=BLUE, weight="bold")
    # 후류(뒤)
    ax.add_patch(mp.FancyBboxPatch((57, 23), 30, 14, boxstyle="round,pad=0.2", fc=BLUE, alpha=0.18, ec="none"))
    ax.text(73, 30, "② 후류 (감속)\nL≈8·Δh", ha="center", fontsize=9, color=BLUE, weight="bold")
    # 협착/모서리 가속(위아래)
    ax.add_patch(mp.FancyBboxPatch((44, 41), 12, 5, boxstyle="round,pad=0.1", fc=RED, alpha=0.4, ec="none"))
    ax.add_patch(mp.FancyBboxPatch((44, 14), 12, 5, boxstyle="round,pad=0.1", fc=RED, alpha=0.4, ec="none"))
    ax.text(50, 49, "③ 측면 협착·모서리 (가속)", ha="center", fontsize=9, color=RED, weight="bold")
    # 식
    ax.text(50, 6, r"$S = U/U_0 = \mathrm{clip}\,[\,1 + a_{ch}\,\mathrm{Conf} - a_{wk}\,\mathrm{Wake}"
            r" - a_{st}\,\mathrm{Stag} + a_{rf}\,\mathrm{Roof}\,]$",
            ha="center", fontsize=12)
    fig.savefig(os.path.join(FIG, "fig2_model_schematic.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- 3. 검증 요약
def fig_validation_summary():
    cases = ["single", "aligned", "staggered", "canyon"]
    labels = [R["baseline"][c]["label"] for c in cases]
    r = [R["baseline"][c]["pearson"] for c in cases]
    da = [R["baseline"][c]["dir_agree"] for c in cases]
    fac2 = [R["baseline"][c]["fac2"] for c in cases]
    wr = [R["baseline"][c]["wake_recall"] for c in cases]
    x = np.arange(len(cases)); w = 0.2
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - 1.5 * w, r, w, label="Pearson r", color=BLUE)
    ax.bar(x - 0.5 * w, da, w, label="방향 일치율", color=GREEN)
    ax.bar(x + 0.5 * w, fac2, w, label="FAC2", color=ORANGE)
    ax.bar(x + 1.5 * w, wr, w, label="후류 재현율", color=RED)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0, 1.05); ax.set_ylabel("지표값")
    ax.axhline(0.5, color=GRAY, ls=":", lw=1)
    ax.set_title("그림 3. 형상별 진단모델–CFD 검증 지표 (보행자 2m 슬라이스)", fontsize=12, weight="bold")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.08), frameon=False)
    for i in x:
        ax.text(i - 1.5 * w, r[i] + .02, f"{r[i]:.2f}", ha="center", fontsize=7)
    fig.savefig(os.path.join(FIG, "fig3_validation_summary.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- 4. v1 vs v2
def fig_v1v2():
    cases = ["single", "aligned", "staggered", "canyon"]
    labels = [R["v1"][c]["label"] for c in cases]
    v1 = [R["v1"][c]["pearson"] for c in cases]
    v2 = [R["baseline"][c]["pearson"] for c in cases]
    x = np.arange(len(cases)); w = 0.35
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    ax.bar(x - w / 2, v1, w, label="v1 (후류+협착)", color=GRAY)
    ax.bar(x + w / 2, v2, w, label="v2 (+풍상 정체)", color=BLUE)
    for i in x:
        ax.annotate("", xy=(i + w / 2, v2[i]), xytext=(i - w / 2, v1[i]),
                    arrowprops=dict(arrowstyle="-|>", color=GREEN, lw=1.3))
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Pearson r"); ax.set_ylim(0, 0.85)
    ax.set_title("그림 4. 풍상 정체 항 추가에 따른 상관 개선 (v1→v2)", fontsize=12, weight="bold")
    ax.legend(frameon=False)
    fig.savefig(os.path.join(FIG, "fig4_v1v2.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- 5. 풍환경 등급(NEN 8100 단순화)
def fig_comfort():
    z = np.load(os.path.join(VAL, "fields_canyon.npz"))
    Sc, Sd = z["S_cfd"], z["S_dia"]
    U_ref = 4.0  # m/s 기준 보행자높이 평균풍속
    # 단순화 NEN 8100: 국소 평균풍속 U=S·U_ref → 등급
    edges = [0.6, 1.0, 1.25]  # S 기준 → 정온/쾌적/주의/강풍
    names = ["정온", "쾌적", "주의", "강풍"]
    cols = ["#3b82f6", "#22c55e", "#f59e0b", "#ef4444"]
    from matplotlib.colors import ListedColormap, BoundaryNorm
    cmap = ListedColormap(cols); norm = BoundaryNorm([-.5, .5, 1.5, 2.5, 3.5], cmap.N)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for a, S, t in zip(ax, [Sc, Sd], ["(a) CFD 기준", "(b) 진단모델"]):
        cls = np.digitize(S, edges).astype(float); cls[np.isnan(S)] = np.nan
        im = a.imshow(np.ma.masked_invalid(cls), origin="lower", cmap=cmap, norm=norm)
        a.set_title(t); a.set_xticks([]); a.set_yticks([])
    cb = fig.colorbar(im, ax=ax, ticks=[0, 1, 2, 3], fraction=0.025)
    cb.ax.set_yticklabels(names)
    fig.suptitle("그림 5. 보행자 풍환경 등급 분류 비교 (협곡, NEN 8100 단순화)", fontsize=12, weight="bold")
    fig.savefig(os.path.join(FIG, "fig5_comfort.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- 6. 환기–밀도 결합(통제 스윕)
def _density_array(gap, w=40, n=4, dx=4.0, margin=90):
    """건물폭 w 고정, 간격 gap 만 바꿔 건폐율 λp 변화."""
    pitch = w + gap
    span = n * pitch - gap
    L = span + 2 * margin
    nx = int(round(L / dx))
    H = np.zeros((nx, nx))
    s0 = int(margin / dx); bw = int(w / dx); pp = int(pitch / dx)
    for r in range(n):
        for c in range(n):
            y0 = s0 + r * pp; x0 = s0 + c * pp
            H[y0:y0 + bw, x0:x0 + bw] = 40
    lam = (w * w) / (pitch * pitch)
    return H, dx, lam


def fig_coupling():
    """OSPM형 원리(국소 농도 ∝ 1/환기풍속)로 풍속장→오염 정체 잠재도 결합."""
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    panels = [("canyon", "(a) 협곡"), ("gangnam", "(b) 강남 실제블록")]
    for a, (key, t) in zip(ax, panels):
        z = np.load(os.path.join(VAL, f"fields_{key}.npz"))
        S = z["S_dia"]
        C_rel = np.clip(1.0 / np.clip(S, 0.2, None), 0, 3.0)   # 오염 정체 잠재도 ∝ 1/U
        im = a.imshow(np.ma.masked_invalid(C_rel), origin="lower", cmap="YlOrRd", vmin=0.5, vmax=2.2)
        a.set_title(t); a.set_xticks([]); a.set_yticks([])
    cb = fig.colorbar(im, ax=ax, fraction=0.025)
    cb.set_label("상대 오염 정체 잠재도  C/C₀ ∝ U₀/U")
    fig.suptitle("그림 6. 풍속장–대기질 결합: 저풍속(정체) 구역이 오염 축적 잠재역 (OSPM형 C∝1/U)",
                 fontsize=12, weight="bold")
    fig.savefig(os.path.join(FIG, "fig6_coupling.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    return [("canyon",), ("gangnam",)]


if __name__ == "__main__":
    fig_architecture(); print("fig1 구조도")
    fig_model_schematic(); print("fig2 모델 모식도")
    fig_validation_summary(); print("fig3 검증요약")
    fig_v1v2(); print("fig4 v1v2")
    fig_comfort(); print("fig5 풍환경등급")
    fig_coupling(); print("fig6 결합(오염 정체 잠재도)")
    print("\n완료: figures/fig1~fig6 + validation_*.png")
