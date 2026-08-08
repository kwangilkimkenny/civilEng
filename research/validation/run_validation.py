"""
검증 실행: 각 기하구조에서 2D CFD(기준) vs 진단모델 풍속비를 점단위 비교.
지표(Pearson r, Spearman, RMSE, MAE, bias, FAC2, Hit±0.3) 산출 + 비교그림(png) 저장.

옵션: --calibrate 로 진단모델 파라미터를 CFD에 맞춰 보정(후류·협착 계수 최소제곱).
"""
import argparse
import json
import os
import sys

import numpy as np
from scipy.stats import pearsonr, spearmanr

sys.path.insert(0, os.path.dirname(__file__))
import geometries as G
import cfd2d
import diagnostic_model as DM

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

# 한글 폰트
for cand in ["/System/Library/Fonts/AppleSDGothicNeo.ttc",
             "/System/Library/Fonts/Supplemental/AppleGothic.ttf"]:
    if os.path.exists(cand):
        fm.fontManager.addfont(cand)
        matplotlib.rcParams["font.family"] = fm.FontProperties(fname=cand).get_name()
        break
matplotlib.rcParams["axes.unicode_minus"] = False

FIG_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "figures")
OUT_DIR = os.path.dirname(__file__)
os.makedirs(FIG_DIR, exist_ok=True)

CASES = ["single", "aligned", "staggered", "canyon", "gangnam"]
P_MIN, P_MAX = DM.P["S_min"], DM.P["S_max"]
P_V1 = {**DM.P, "a_st": 0.0}     # v1: 후류+협착만(정체 없음)
P_V2 = dict(DM.P)                # v2: + 풍상 정체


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
    # 부호(가속/감속 방향) 일치: 둘 다 자유류에서 벗어난 셀에서의 방향 일치율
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
    """풍환경 실무용 범주 일치도. 4등급(정온<0.7, 보통, 미풍, 강풍>1.5) + 강풍/정온 식별 F1."""
    m = ~np.isnan(cfd) & ~np.isnan(dia)
    a, b = cfd[m], dia[m]
    edges = [0.7, 1.1, 1.5]
    ca, cb = np.digitize(a, edges), np.digitize(b, edges)
    po = np.mean(ca == cb)                       # 일치율
    K = len(edges) + 1
    pe = sum((np.mean(ca == k)) * (np.mean(cb == k)) for k in range(K))
    kappa = (po - pe) / (1 - pe) if pe < 1 else 0.0

    def f1(pos_a, pos_b):
        tp = np.sum(pos_a & pos_b); fp = np.sum(~pos_a & pos_b); fn = np.sum(pos_a & ~pos_b)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        return float(2 * prec * rec / (prec + rec)) if prec + rec else 0.0
    windy = f1(a > 1.3, b > 1.3)                 # 강풍(불쾌) 구역 식별
    calm = f1(a < 0.7, b < 0.7)                  # 정온(정체) 구역 식별
    return dict(accuracy=float(po), kappa=float(kappa), windy_f1=windy, calm_f1=calm)


def _field_from_components(s, p):
    """성분격자 + 파라미터로 진단 풍속비 재구성."""
    S = (1 + p["a_ch"] * s["Conf"] - p["a_wk"] * s["Shel"]
         - p.get("a_st", 0.0) * s["Stag"] + p["a_rf"] * s["Roof"])
    S = np.clip(S, P_MIN, P_MAX)
    S[np.isnan(s["Conf"])] = np.nan
    return S


def _cal_field(s, calib):
    """보정계수로 진단 풍속비 재구성."""
    S = (1 + calib["a_ch"] * s["Conf"] - calib["a_wk"] * s["Shel"]
         - calib["a_st"] * s["Stag"] + calib["a_rf"] * s["Roof"])
    S = np.clip(S, DM.P["S_min"], DM.P["S_max"])
    S[np.isnan(s["Conf"])] = np.nan
    return S


def zone_average(field, block):
    """field 를 block×block 셀 구역평균(NaN 무시)으로 거칠게(site-averaged)."""
    ny, nx = field.shape
    by, bx = ny // block, nx // block
    out = np.full((by, bx), np.nan)
    for j in range(by):
        for i in range(bx):
            sub = field[j * block:(j + 1) * block, i * block:(i + 1) * block]
            v = sub[~np.isnan(sub)]
            if v.size >= block:        # 구역의 절반 이상 개방일 때만
                out[j, i] = v.mean()
    return out


def zone_metrics(cfd, dia, block):
    return metrics(zone_average(cfd, block), zone_average(dia, block))


def calibrate(samples):
    """계수를 CFD에 최소제곱 적합. S ≈ 1 + a_ch·Conf − a_wk·Shelter − a_st·Stag + a_rf·Roof"""
    Conf = np.concatenate([s["conf"] for s in samples])
    Shel = np.concatenate([s["shelter"] for s in samples])
    Stag = np.concatenate([s["stag"] for s in samples])
    Roof = np.concatenate([s["roof"] for s in samples])
    Y = np.concatenate([s["cfd"] for s in samples]) - 1.0
    X = np.stack([Conf, -Shel, -Stag, Roof], axis=1)
    coef, *_ = np.linalg.lstsq(X, Y, rcond=None)
    return dict(a_ch=float(coef[0]), a_wk=float(coef[1]), a_st=float(coef[2]), a_rf=float(coef[3]))


def diag_components(H, dx, wind_dir_deg=270.0, slice_h=2.0, p=DM.P):
    """진단모델의 Conf/Shelter/Roof 성분을 격자로 반환(보정용)."""
    ny, nx = H.shape
    at = DM._make_sampler(H, dx)
    r = np.deg2rad(wind_dir_deg)
    wx, wy = -np.sin(r), -np.cos(r); ux, uy = -wx, -wy; px, py = -wy, wx
    blk = slice_h + 4.0
    Conf = np.full((ny, nx), np.nan); Shel = np.full((ny, nx), np.nan)
    Roof = np.full((ny, nx), np.nan); Stag = np.full((ny, nx), np.nan)
    for j in range(ny):
        y = (j + 0.5) * dx
        for i in range(nx):
            x = (i + 0.5) * dx
            if H[j, i] > slice_h:
                continue
            here = at(x, y)
            shelter = 0.0; d = p["d_step"]
            while d <= p["L_up"]:
                h = at(x + ux * d, y + uy * d)
                if h > blk:
                    dh = h - slice_h; Lw = p["k_w"] * dh
                    shelter = max(0.0, (Lw - d) / Lw) * min(1.0, dh / p["h0"]); break
                d += p["d_step"]
            stag = 0.0; d = p["d_step"]
            while d <= p["L_dn"]:
                h = at(x + wx * d, y + wy * d)
                if h > blk:
                    dh = h - slice_h; Ls = p["k_s"] * dh
                    stag = max(0.0, (Ls - d) / Ls) * min(1.0, dh / p["h0"]); break
                d += p["d_step"]
            C = p["C"]; latL = latR = C; d = p["lat_step"]
            while d <= C:
                if at(x + px * d, y + py * d) > blk: latL = d; break
                d += p["lat_step"]
            d = p["lat_step"]
            while d <= C:
                if at(x - px * d, y - py * d) > blk: latR = d; break
                d += p["lat_step"]
            conf = (1 - latL / C) + (1 - latR / C)
            roof = 0.0
            if here > 6 and here <= slice_h + 4 and (slice_h - here) < p["r_h"]:
                roof = (1 - (slice_h - here) / p["r_h"])
            Conf[j, i] = conf; Shel[j, i] = shelter; Roof[j, i] = roof; Stag[j, i] = stag
    return Conf, Shel, Roof, Stag


def figure(name, label, H, S_cfd, S_dia, fpath):
    fig, ax = plt.subplots(1, 4, figsize=(16, 3.6))
    vmin, vmax = 0.0, 1.8
    cmap = "jet"
    ext = [0, H.shape[1], 0, H.shape[0]]
    for a in ax: a.set_xticks([]); a.set_yticks([])
    im0 = ax[0].imshow(np.ma.masked_invalid(S_cfd), origin="lower", cmap=cmap, vmin=vmin, vmax=vmax)
    ax[0].set_title(f"(a) 2D CFD 기준  {label}")
    ax[1].imshow(np.ma.masked_invalid(S_dia), origin="lower", cmap=cmap, vmin=vmin, vmax=vmax)
    ax[1].set_title("(b) 진단모델")
    err = np.abs(S_cfd - S_dia)
    im2 = ax[2].imshow(np.ma.masked_invalid(err), origin="lower", cmap="magma", vmin=0, vmax=0.8)
    ax[2].set_title("(c) |오차|")
    m = ~np.isnan(S_cfd) & ~np.isnan(S_dia)
    ax[3].plot([0, 2], [0, 2], "k--", lw=0.8)
    ax[3].scatter(S_cfd[m], S_dia[m], s=2, alpha=0.25, c="#2563eb")
    ax[3].set_xlim(0, 2); ax[3].set_ylim(0, 2)
    ax[3].set_xlabel("CFD U/U₀"); ax[3].set_ylabel("진단 U/U₀")
    ax[3].set_title("(d) 산점도"); ax[3].set_aspect("equal")
    fig.colorbar(im0, ax=ax[:2], fraction=0.025, label="U/U₀")
    fig.colorbar(im2, ax=ax[2], fraction=0.046, label="|ΔU/U₀|")
    fig.savefig(fpath, dpi=130, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--cases", nargs="*", default=CASES)
    args = ap.parse_args()

    store = {}
    print("=== CFD + 진단모델 실행 ===")
    for key in args.cases:
        H, dx, label = G.gangnam_block(dx=6.0) if key == "gangnam" else G.ALL[key]()
        res = cfd2d.solve_cfd(H, dx, U0=1.0, nu=0.12, n_steps=8000)
        # 2D 협착 과가속(슬리버) 아티팩트 억제: 물리적 상한으로 클립(진단모델과 동일 범위)
        S_cfd = np.clip(res["speedup"], 0.0, 2.2)
        S_dia = DM.speedup_field(H, dx, wind_dir_deg=270.0, slice_h=2.0)
        Conf, Shel, Roof, Stag = diag_components(H, dx)
        store[key] = dict(H=H, dx=dx, label=label, S_cfd=S_cfd, S_dia=S_dia,
                          Conf=Conf, Shel=Shel, Roof=Roof, Stag=Stag, steps=res["steps"])
        block = max(3, round(15 / dx))
        store[key]["block"] = block
        S_v1 = _field_from_components(store[key], P_V1)
        store[key]["S_v1"] = S_v1
        r1 = metrics(S_cfd, S_v1)["pearson"]
        m = metrics(S_cfd, S_dia)
        cm = cat_metrics(S_cfd, S_dia)
        print(f"  [{key:9s}] {label:16s} | v1 r={r1:.3f} → v2 r={m['pearson']:.3f} "
              f"RMSE={m['rmse']:.3f} FAC2={m['fac2']:.2f} | κ={cm['kappa']:.3f} "
              f"강풍F1={cm['windy_f1']:.2f} 정온F1={cm['calm_f1']:.2f}")

    # 보정(옵션)
    calib = None
    if args.calibrate:
        samples = []
        for key in args.cases:
            s = store[key]
            mm = ~np.isnan(s["S_cfd"]) & ~np.isnan(s["Conf"])
            samples.append(dict(conf=s["Conf"][mm], shelter=s["Shel"][mm], stag=s["Stag"][mm],
                                roof=s["Roof"][mm], cfd=s["S_cfd"][mm]))
        calib = calibrate(samples)
        print("\n=== 보정 계수 ===", {k: round(v, 3) for k, v in calib.items()})

    # 결과 집계 + 그림
    out = {"baseline": {}, "params": DM.P}
    if calib: out["calibrated_params"] = calib
    print("\n=== 지표 & 그림 저장 ===")
    out["zone"] = {}; out["categorical"] = {}; out["v1"] = {}
    for key in args.cases:
        s = store[key]
        out["v1"][key] = dict(label=s["label"], **metrics(s["S_cfd"], s["S_v1"]))
        out["baseline"][key] = dict(label=s["label"], **metrics(s["S_cfd"], s["S_dia"]))
        out["zone"][key] = dict(label=s["label"], block_m=s["block"] * int(s["dx"]),
                                **zone_metrics(s["S_cfd"], s["S_dia"], s["block"]))
        out["categorical"][key] = dict(label=s["label"], **cat_metrics(s["S_cfd"], s["S_dia"]))
        figure(key, s["label"], s["H"], s["S_cfd"], s["S_dia"],
               os.path.join(FIG_DIR, f"validation_{key}.png"))
        np.savez(os.path.join(OUT_DIR, f"fields_{key}.npz"),
                 H=s["H"], S_cfd=s["S_cfd"], S_dia=s["S_dia"], dx=s["dx"])
    # 보정모델 지표
    if calib:
        out["calibrated"] = {}
        cp = dict(DM.P); cp.update(calib)
        for key in args.cases:
            s = store[key]
            S_cal = _cal_field(s, calib)
            out["calibrated"][key] = dict(label=s["label"], **metrics(s["S_cfd"], S_cal))

    # 전체(pooled) 지표
    allc = np.concatenate([store[k]["S_cfd"][~np.isnan(store[k]["S_cfd"]) & ~np.isnan(store[k]["S_dia"])] for k in args.cases])
    alld = np.concatenate([store[k]["S_dia"][~np.isnan(store[k]["S_cfd"]) & ~np.isnan(store[k]["S_dia"])] for k in args.cases])
    out["pooled_baseline"] = metrics(allc, alld)
    out["pooled_categorical"] = cat_metrics(allc, alld)
    allv1 = np.concatenate([store[k]["S_v1"][~np.isnan(store[k]["S_cfd"]) & ~np.isnan(store[k]["S_v1"])] for k in args.cases])
    out["pooled_v1"] = metrics(allc, allv1)
    # pooled 구역평균
    zc = np.concatenate([zone_average(store[k]["S_cfd"], store[k]["block"]).ravel() for k in args.cases])
    zd = np.concatenate([zone_average(store[k]["S_dia"], store[k]["block"]).ravel() for k in args.cases])
    out["pooled_zone"] = metrics(zc, zd)
    if calib:
        cal_fields = []
        for key in args.cases:
            s = store[key]
            cal_fields.append((s["S_cfd"], _cal_field(s, calib)))
        ca = np.concatenate([c[~np.isnan(c) & ~np.isnan(d)] for c, d in cal_fields])
        cd = np.concatenate([d[~np.isnan(c) & ~np.isnan(d)] for c, d in cal_fields])
        out["pooled_calibrated"] = metrics(ca, cd)

    json.dump(out, open(os.path.join(OUT_DIR, "results.json"), "w"), ensure_ascii=False, indent=2)
    print(f"\npooled v1(후류만) r={out['pooled_v1']['pearson']:.3f}  →  v2(+정체) r={out['pooled_baseline']['pearson']:.3f}")
    print("pooled 셀단위 :", {k: round(v, 3) for k, v in out["pooled_baseline"].items()})
    print("pooled 구역평균:", {k: round(v, 3) for k, v in out["pooled_zone"].items()})
    print("pooled 범주    :", {k: round(v, 3) for k, v in out["pooled_categorical"].items()})
    if calib:
        print("pooled calibrated:", {k: round(v, 3) for k, v in out["pooled_calibrated"].items()})
    print(f"\n저장: figures/validation_*.png, research/validation/results.json")


if __name__ == "__main__":
    main()
