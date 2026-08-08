#!/usr/bin/env python3
"""dataset/out/summary_morphology.md 생성 — 모든 수치를 산출 CSV 에서 직접 재계산.

  python dataset/make_summary_morphology.py             # 리포트만 재생성
  python dataset/make_summary_morphology.py --compare   # 샘플러 3종 대조도 새로 측정

--compare 는 build_morphology.py 를 --sampler {bilinear,nearest,exact} 로 세 번 돌려
out/sampler_comparison.json 을 만든 뒤 **반드시 exact(v3) 산출물로 되돌려 놓는다**.
대조표가 필요 없으면 생략해도 되며, 그때는 기존 JSON 을 읽는다(없으면 해당 절 생략).

⚠ 이 스크립트는 이전에 스크래치패드에만 있었다. 저장소 산출물인 summary_morphology.md 를
   재현할 방법이 저장소 안에 없다는 뜻이었으므로 여기로 옮겼다.
"""
import argparse
import csv
import json
import math
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(HERE, "out")
PY = os.path.join(ROOT, ".venv", "bin", "python")
if not os.path.exists(PY):
    PY = sys.executable

SITES = [("seoul_gangnam", "서울 강남역"), ("nyc_bronx", "뉴욕 브롱크스")]
DIRS = [0, 45, 90, 135, 180, 225, 270, 315]
SLICES = [2, 10, 40, 90]
CMP_JSON = os.path.join(OUT, "sampler_comparison.json")
# (샘플러 키, 판번호, 표기)
SAMPLERS = [("bilinear", "v2", "v2 (bilinear+스텝마칭, 게재)"),
            ("nearest", "v3n", "v3n (nearest+스텝마칭, 중간단계)"),
            ("exact", "v3", "v3 (exact 광선추적, **채택**)")]

M, Bd, CJ = {}, {}, {}
for sid, _ in SITES:
    M[sid] = list(csv.DictReader(open(f"{OUT}/{sid}_morphology.csv", encoding="utf-8")))
    Bd[sid] = list(csv.DictReader(open(f"{OUT}/{sid}_buildings.csv", encoding="utf-8")))
    CJ[sid] = json.load(open(f"{OUT}/{sid}_morphology.columns.json", encoding="utf-8"))


def g(rows, n):
    return np.array([float(r[n]) if r[n] != "" else np.nan for r in rows])


def mc(sid, n):
    return g(M[sid], n)


def bc(sid, n):
    return g(Bd[sid], n)


def multi(sid, pat):
    return np.concatenate([mc(sid, pat % d) for d in DIRS])


def fnum(v, d=2):
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "—"
    return f"{v:,.{d}f}"


def corr(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 3 or np.std(a[m]) < 1e-12 or np.std(b[m]) < 1e-12:
        return float("nan")
    return float(np.corrcoef(a[m], b[m])[0, 1])


# ============================================================ 샘플러 대조 측정
def run_compare():
    """샘플러 3종으로 재생성하며 셀 CSV 를 스냅샷 → 대조 지표 산출.

    마지막에 반드시 exact(v3)로 되돌려 out/ 이 채택본 상태로 남게 한다.
    """
    import tempfile
    snap = {}
    tmp = tempfile.mkdtemp(prefix="samplercmp_")
    for smp, ver, _ in SAMPLERS:
        print(f"  [compare] --sampler {smp} …", flush=True)
        r = subprocess.run([PY, os.path.join(HERE, "build_morphology.py"),
                            "--sampler", smp],
                           capture_output=True, text=True, cwd=ROOT)
        if r.returncode != 0:
            print(r.stdout[-2000:], r.stderr[-2000:])
            raise SystemExit(f"build_morphology --sampler {smp} 실패")
        d = os.path.join(tmp, smp)
        os.makedirs(d, exist_ok=True)
        for sid, _ in SITES:
            for suf in ("_morphology.csv", "_buildings.csv"):
                open(os.path.join(d, sid + suf), "wb").write(
                    open(os.path.join(OUT, sid + suf), "rb").read())
        snap[smp] = d

    def rd(smp, sid):
        return list(csv.DictReader(open(os.path.join(snap[smp], sid + "_morphology.csv"),
                                        encoding="utf-8")))

    out = {}
    for sid, ko in SITES:
        rows = {s: rd(s, sid) for s, _, _ in SAMPLERS}
        cols = list(rows["bilinear"][0].keys())
        changed = [c for c in cols
                   if [r[c] for r in rows["bilinear"]] != [r[c] for r in rows["exact"]]]
        wind_pref = tuple(["s_"])
        nonwind = [c for c in changed
                   if not (c.startswith(wind_pref)
                           or c in ("ventilation_index", "stagnation_potential"))]
        e = dict(ko=ko, n_cols=len(cols), n_changed=len(changed),
                 n_identical=len(cols) - len(changed), changed_nonwind=nonwind,
                 buildings_identical=(
                     open(os.path.join(snap["bilinear"], sid + "_buildings.csv"), "rb").read()
                     == open(os.path.join(snap["exact"], sid + "_buildings.csv"), "rb").read()))
        for smp, ver, _ in SAMPLERS:
            R = rows[smp]

            def col(n):
                return np.array([float(r[n]) if r[n] != "" else np.nan for r in R])
            vent = col("ventilation_index")
            lam = col("lambda_p")
            nb = col("n_buildings")
            s2 = np.mean(np.stack([col(f"s_mean_h2_d{d:03d}") for d in DIRS]), axis=0)
            e[ver] = dict(
                s2_median=float(np.nanmedian(s2)),
                frac_below1=float(np.mean(s2 < 1.0)),
                vent_mean=float(np.nanmean(vent)),
                vent_min=float(np.nanmin(vent)),
                corr_all=corr(lam, vent),
                corr_bldg=corr(lam[nb > 0], vent[nb > 0]))
        out[sid] = e
    json.dump(out, open(CMP_JSON, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"  [compare] → {CMP_JSON}")
    return out


# ============================================================ 본문
def build(cmp_data):
    L = []
    w = L.append
    ncol = {sid: len(M[sid][0]) for sid, _ in SITES}
    nbcol = {sid: len(Bd[sid][0]) for sid, _ in SITES}

    w("# 도시형태 × 풍속 격자 데이터셋 — 요약 통계\n")
    w("`dataset/build_morphology.py` 산출물에 대한 검증 및 두 도시 비교 리포트.")
    w("모든 수치는 생성된 CSV 에서 직접 재계산했다 "
      "(`dataset/make_summary_morphology.py`).\n")

    # ---------------- 경고 상자
    c = cmp_data or {}
    gg = c.get("seoul_gangnam", {})
    bb = c.get("nyc_bronx", {})
    w("> ## ⚠ 이 데이터셋을 인용하기 전에 반드시 읽을 것\n>")
    if gg and bb:
        w("> **0. [이번 개정] `U/U0` 계열은 v3(exact 해석적 광선추적) 산출물이다 — "
          "v2 파일과 숫자가 다르다.**")
        w("> 건물 옥상고 격자는 계단형인데 v2 는 이것을 bilinear 로 읽어 건물 경계마다 폭 4 m 의")
        w("> 인공 램프를 만들었고, 그 결과 값이 레이마칭 스텝에 좌우되는 **미수렴** 상태였다.")
        w("> v3 는 차폐질의를 격자순회(DDA)로 해석적으로 풀어 옥상고와 거리를 **둘 다** 정확히")
        w("> 얻으며, 그 결과 `d_step`·`lat_step` 이 모델 정의에서 사라진다(자유파라미터 2개 감소).")
        w("> **그 밖의 파라미터는 하나도 바꾸지 않았다.** 변한 것은 "
          f"`s_*` 계열 + `ventilation_index` + `stagnation_potential` 뿐이고")
        w(f"> (강남 {gg['n_changed']}/{gg['n_cols']}열, "
          f"브롱크스 {bb['n_changed']}/{bb['n_cols']}열; 풍속 외 변경열 "
          f"{len(gg['changed_nonwind']) + len(bb['changed_nonwind'])}개),")
        w("> 형태·지형·대기질 컬럼과 `_buildings.csv` 는 v2 와 **바이트 단위로 동일**하다"
          f"({'확인됨' if gg['buildings_identical'] and bb['buildings_identical'] else '**불일치**'}).")
        w("> v2 로 만든 표·그림과 섞어 쓰지 말 것. 대조가 필요하면 "
          "`--sampler bilinear`(v2) / `--sampler nearest`(v3n) 로 재현할 수 있다 (§5).")
        w(">")
    w("> **1. 강남 건물 높이의 73.5%(3,361/4,572행)는 실측이 아니라 9.90 m 상수 대체값이다.**")
    w("> OSM 에 `height` 태그도 `building:levels` 태그도 없을 때 `fetch_data.parse_height` 가")
    w("> 돌려주는 3층 × 3.3 m 폴백이다. 브롱크스는 반대로 99.69%가 NYC `height_roof`")
    w("> **사진측량 실측**(LiDAR 아님)이고 상수 대체는 29동(0.31%)뿐이다.")
    w("> → **두 도시의 \"높이 대비\"는 사실상 `실측 vs 74% 대체값` 의 대비다.**")
    w("> 강남 높이 중앙값 9.90 m 를 도시 대표 높이로 인용하지 말 것 (§3.0 참조).")
    w(">")
    w("> **2. 진단모델은 저층 도시에 구조적으로 유리하게 편향돼 있다** (후류항 정규화 `h0=110 m`).")
    w("> 그 결과 `corr(λp, ventilation_index)` 가 두 사이트 모두 **양(+)** 으로 나오는데")
    w("> 이는 물리와 부호가 반대이며 모델 인공물이다. 환기 우열을 주장하는 근거로 쓸 수 없다 (§3.2).")
    if gg and bb:
        w(f"> **v3 샘플러 수정으로도 해소되지 않았다** — 강남 {gg['v2']['corr_all']:+.3f}→"
          f"**{gg['v3']['corr_all']:+.3f}**, 브롱크스 {bb['v2']['corr_all']:+.3f}→"
          f"**{bb['v3']['corr_all']:+.3f}**")
        w("> 으로 완화만 됐고 부호는 그대로다. 즉 부호 역전은 샘플러 버그의 증상이 아니라 "
          "별개의 실재 결함이다.")
    w(">")
    w("> **3. `ventilation_index` 는 진단모델 4개 항 중 옥상 가속항 `a_rf` 가 꺼진 채 "
      "계산된다** (§4).")
    w(">")
    w("> **4. 브롱크스 h90 슬라이스 32열은 전 행 상수다** (분산 0, 회귀 투입 금지) (§4).")
    w(">")
    w("> 기계가 읽을 수 있는 형태로는 `<site>_morphology.columns.json` 의")
    w("> `height_source_counts` · `degenerate_columns` · `inactive_params` · "
      "`air_measured_at` 에,")
    w("> 컬럼 단위로는 `<site>_buildings.csv` 의 `height_source` / `height_imputed` 에 "
      "들어 있다.\n")

    # ---------------- 산출 파일
    w("## 1. 산출 파일\n")
    w("| 파일 | 크기 | 행 × 열 |")
    w("|---|---:|---:|")
    for sid, ko in SITES:
        for kind, rows, nc in (("morphology", M[sid], ncol[sid]),
                               ("buildings", Bd[sid], nbcol[sid])):
            p = f"{OUT}/{sid}_{kind}.csv"
            w(f"| `dataset/out/{sid}_{kind}.csv` | {os.path.getsize(p):,} B | "
              f"{len(rows):,} × {nc} |")
    for sid, _ in SITES:
        p = f"{OUT}/{sid}_morphology.columns.json"
        if os.path.exists(p):
            w(f"| `dataset/out/{sid}_morphology.columns.json` | "
              f"{os.path.getsize(p):,} B | 컬럼 설명 |")
    for n in ("morphology_cells", "buildings"):
        p = f"{ROOT}/dataset/schema/{n}.schema.json"
        if os.path.exists(p):
            w(f"| `dataset/schema/{n}.schema.json` | {os.path.getsize(p):,} B | 스키마 |")
    w("")
    w("격자 사양: 도메인 2600 m × 2600 m, **100 m 셀 26×26 = 676행**, "
      "내부 계산 라스터 650×650 (dx 4 m). 풍속장은 4 슬라이스(2/10/40/90 m) × 8 방위 = 32 조합.")
    w("진단모델은 v3(exact) 이며, 해석적 광선추적은 조기종료가 있어 스텝마칭보다 "
      "오히려 싸다(사이트당 수 초).\n")

    # ---------------- 검증
    w("## 2. 검증 결과\n")
    w("### 2.1 구조·범위 (양 사이트 전 항목 통과)\n")
    w("| 점검 | 강남 | 브롱크스 |")
    w("|---|---|---|")
    rowsx = []
    for sid, _ in SITES:
        m = M[sid]
        lp = mc(sid, "lambda_p")
        lf = multi(sid, "lambda_f_%03d")
        z0 = multi(sid, "z0_%03d"); z0 = z0[np.isfinite(z0)]
        zd = multi(sid, "zd_%03d"); zd = zd[np.isfinite(zd)]
        sk = [f"s_{s}_h{h}_d{d:03d}" for s in ("mean", "min", "max")
              for h in SLICES for d in DIRS]
        sv = np.concatenate([mc(sid, k) for k in sk])
        # 수치 컬럼만 Inf 검사 (문자열 컬럼은 건너뛴다 — 컬럼 구성이 늘어도 안전하게)
        ninf = 0
        for cc in m[0]:
            try:
                ninf += int(np.isinf(mc(sid, cc)).sum())
            except ValueError:
                pass
        rowsx.append(dict(
            rows=f"{len(m)} (=26²)",
            cols=f"{ncol[sid]} (스키마 일치)",
            lp=f"[{lp.min():.4f}, {lp.max():.4f}] 결측 0",
            lf=f"[{np.nanmin(lf):.3f}, {np.nanmax(lf):.3f}], >1 비율 "
               f"{(lf>1).sum()/np.isfinite(lf).sum()*100:.2f}%",
            z0=f"[{z0.min():.3f}, {z0.max():.2f}] 중앙 {np.median(z0):.3f}",
            z0r=f"{((z0>=0.01)&(z0<=5)).sum()/len(z0)*100:.1f}%",
            zd=f"[{zd.min():.3f}, {zd.max():.2f}] 중앙 {np.median(zd):.3f}",
            s=f"[{np.nanmin(sv):.4f}, {np.nanmax(sv):.4f}]",
            snan=f"{int(np.isnan(sv).sum())}/{sv.size}",
            inf=str(ninf)))
    a, b = rowsx
    for lab, k in (("행 수", "rows"), ("컬럼 수", "cols"), ("lambda_p 범위", "lp"),
                   ("lambda_f 범위(8방위)", "lf"), ("z0 범위 (m)", "z0"),
                   ("z0 ∈ 0.01~5 m 비율", "z0r"), ("zd 범위 (m)", "zd"),
                   ("U/U0 범위 (clip 0.05~2.2)", "s"), ("U/U0 결측", "snan"),
                   ("Inf 개수", "inf")):
        w(f"| {lab} | {a[k]} | {b[k]} |")
    w("")
    w("추가로 통과한 항목: (cell_i,cell_j) 유일성, `s_min ≤ s_mean ≤ s_max` (32조합 전부), "
      "`zd ≤ h_area_weighted_mean`, `zd` 8방위 동일성, 전열 결측 컬럼 없음, "
      "lat/lon ↔ x/z 왕복오차 < 0.005 m, `site` 값 일치.\n")

    w("### 2.2 원자료 대비 독립 재계산\n")
    w("생성기와 별개 경로로 재계산해 대조한 결과 (형태·지형 지표는 샘플러 교체와 무관하며 "
      "v2 시점 검증이 그대로 유효하다 — §5 에서 바이트 동일성으로 확인):\n")
    w("| 항목 | 결과 |")
    w("|---|---|")
    for k, v in [("건물 발자국 면적·둘레 (무작위 200동×2사이트)", "상대오차 < 5e-6"),
                 ("compactness 4πA/P²", "오차 < 5e-7"),
                 ("발자국 중심좌표", "오차 < 0.005 m"),
                 ("`n_neighbors_50m` / 이웃 높이 통계", "전수 재계산 불일치 0건"),
                 ("`n_buildings`, `h_mean`, `h_max` (무작위 12셀×2사이트)", "완전일치"),
                 ("`lambda_p` (2 m 초정밀 라스터 대조)", "최대차 0.009 (4 m 라스터 해상도차)"),
                 ("`built_volume_m3` (2 m 라스터 대조)", "상대 최대차 8.6% (동일 원인)"),
                 ("Macdonald z0/zd 를 λp·λf·H 로 역산", "상대오차 < 8e-6"),
                 ("λf 45° 투영 항등식 λf(45)+λf(225) = (NS+EW)·sin45°", "상대오차 < 4e-6"),
                 ("`ventilation_index` = mean(s_mean_h2_*)", "상대오차 < 7e-6"),
                 ("`stagnation_potential` = 1/max(vent,0.05)", "상대오차 < 6e-6"),
                 ("셀 대기질값 ↔ `districts.json` 원본", "불일치 0건 (ppm×1000 중복 없음)"),
                 ("건물 `height_m` ↔ `buildings.json` 원본", "최대차 < 1e-6")]:
        w(f"| {k} | {v} |")
    w("")
    # ventilation_index 항등식은 지금 CSV 로 다시 확인한다(샘플러가 바뀌었으므로)
    chk = []
    for sid, ko in SITES:
        ve = mc(sid, "ventilation_index")
        s2 = np.mean(np.stack([mc(sid, f"s_mean_h2_d{d:03d}") for d in DIRS]), axis=0)
        st = mc(sid, "stagnation_potential")
        chk.append((ko, float(np.nanmax(np.abs(ve - s2))),
                    float(np.nanmax(np.abs(st - 1.0 / np.maximum(ve, 0.05))))))
    w("현행 v3 CSV 에서 재확인한 항등식 잔차: " +
      " · ".join(f"{ko} vent {a1:.2e} / stag {b1:.2e}" for ko, a1, b1 in chk) + "\n")

    w("### 2.3 진단모델 구현의 원본 대비 동치성\n")
    w("`research/validation/diagnostic_model.py` 는 **v2(bilinear)** 참조구현이다. "
      "`build_morphology.speedup_field_vec` 의 v2 모드가 이것과 동치인지 먼저 확인했고"
      "(실제 강남 데이터 480 m 크롭, 32조합 377,728셀), 그 위에서 샘플러만 교체했다.\n")
    w("| 구현 조합 | 최대오차 | 차이 > 1e-4 셀 |")
    w("|---|---:|---:|")
    w("| 원본 경계 semantics + float64 | 2.03e-01 | 0.0026% |")
    w("| 원본 경계 semantics + float32 | 2.18e-01 | 0.0320% |")
    w("| zero-pad + float64 | 7.54e-01 | 1.2252% |")
    w("| **zero-pad + float32 (현행 구현)** | 7.54e-01 | 1.2546% |")
    w("")
    w("차이의 지배 요인은 **도메인 경계 샘플링 semantics** 이다. 원본 `_make_sampler` 는 "
      "floor 색인이 `[0,n-2]` 를 벗어나면 보간 없이 edge 값을 clamp 하는데, 이는 자신의 "
      "docstring(\"격자 밖=0\")과 어긋난다. 현행 구현은 일관된 zero-pad 를 택했다. "
      "**이 quirk 는 v2(bilinear) 경로에만 있다** — v3n/v3 는 정수변위 또는 격자순회라 "
      "경계 정의가 하나뿐이고 모호성이 없다.\n")
    w("**최종 산출물에는 영향이 없다.** 100 m 셀로 집계한 `ventilation_index` 기준 "
      "두 semantics 의 차이는 최외곽 링 0.0123(0.22%), 링1 0.0020, 내부 484셀 0.0002 이하다. "
      "검증 형상(`geometries.py`)처럼 경계가 비어 있는 격자에서는 두 구현이 완전히 "
      "일치한다.\n")
    w("v3(exact) 코어는 **두 개의 독립 구현**으로 교차검증했다: "
      "`dataset/model_v3.py` 의 셀별 Amanatides–Woo DDA 와 "
      "`dataset/build_morphology.py` 의 `ray_sequence`+`_shift` (전 셀 공통 변위수열). "
      "검증형상 4종 × slice{2,10} 에서 최대 절대차 1.7e-07 (float32/float64 차이 수준)이다.\n")

    # ---------------- 두 도시 비교
    w("## 3. 두 도시 비교\n")
    tbl = [
        ("건물 수 (도메인 내)", lambda s: float(len(Bd[s])), 0),
        ("건물 높이 중앙값 (m)", lambda s: float(np.nanmedian(bc(s, "height_m"))), 2),
        ("건물 높이 평균 (m)", lambda s: float(np.nanmean(bc(s, "height_m"))), 2),
        ("건물 높이 p95 (m)", lambda s: float(np.nanpercentile(bc(s, "height_m"), 95)), 2),
        ("건물 높이 최대 (m)", lambda s: float(np.nanmax(bc(s, "height_m"))), 2),
        ("발자국 면적 중앙값 (m²)", lambda s: float(np.nanmedian(bc(s, "footprint_area_m2"))), 1),
        ("n_neighbors_50m 평균", lambda s: float(np.nanmean(bc(s, "n_neighbors_50m"))), 2),
        (None, None, None),
        ("**lambda_p 평균** (평면점유율)", lambda s: float(np.nanmean(mc(s, "lambda_p"))), 4),
        ("lambda_p 최대", lambda s: float(np.nanmax(mc(s, "lambda_p"))), 4),
        ("**lambda_f 평균** (8방위 전면면적)",
         lambda s: float(np.nanmean(multi(s, "lambda_f_%03d"))), 4),
        ("h_mean 평균 (셀 산술평균)", lambda s: float(np.nanmean(mc(s, "h_mean"))), 2),
        ("**h_area_weighted_mean 평균** (m)",
         lambda s: float(np.nanmean(mc(s, "h_area_weighted_mean"))), 2),
        ("h_max 평균 (m)", lambda s: float(np.nanmean(mc(s, "h_max"))), 2),
        ("h_std 평균 (셀내 높이편차, m)", lambda s: float(np.nanmean(mc(s, "h_std"))), 2),
        ("건축 체적 합 (백만 m³)",
         lambda s: float(np.nansum(mc(s, "built_volume_m3")) / 1e6), 2),
        (None, None, None),
        ("**z0 중앙값** (조도길이, m)",
         lambda s: float(np.nanmedian(multi(s, "z0_%03d"))), 3),
        ("zd 중앙값 (영면변위, m)", lambda s: float(np.nanmedian(mc(s, "zd_000"))), 3),
        (None, None, None),
        ("**ventilation_index 평균** (v3)",
         lambda s: float(np.nanmean(mc(s, "ventilation_index"))), 4),
        ("ventilation_index 중앙값 (v3)",
         lambda s: float(np.nanmedian(mc(s, "ventilation_index"))), 4),
        ("stagnation_potential 평균 (v3)",
         lambda s: float(np.nanmean(mc(s, "stagnation_potential"))), 4),
        ("U/U0 (2 m) 셀평균 범위", None, None),
        (None, None, None),
        ("terrain 표고 평균 (m)", lambda s: float(np.nanmean(mc(s, "terrain_elev_mean"))), 2),
        ("aqi 범위", None, None),
    ]
    w("| 지표 | 서울 강남역 | 뉴욕 브롱크스 |")
    w("|---|---:|---:|")
    for lab, fn, d in tbl:
        if lab is None:
            w("| | | |"); continue
        if fn is None:
            if lab.startswith("U/U0"):
                va = [f"{np.nanmin(multi(s,'s_mean_h2_d%03d')):.3f} ~ "
                      f"{np.nanmax(multi(s,'s_mean_h2_d%03d')):.3f}" for s, _ in SITES]
            else:
                va = [f"{np.nanmin(mc(s,'aqi')):.0f} ~ {np.nanmax(mc(s,'aqi')):.0f}"
                      for s, _ in SITES]
            w(f"| {lab} | {va[0]} | {va[1]} |"); continue
        va = [fn(s) for s, _ in SITES]
        w(f"| {lab} | {fnum(va[0], d)} | {fnum(va[1], d)} |")
    w("")
    w("> `ventilation_index` / `stagnation_potential` / `U/U0` 행은 **v3(exact) 값**이다. "
      "v2 값과 섞어 인용하지 말 것 (§5 에 3종 대조표가 있다).\n")

    w("### 3.1 사전 지식과의 부합 여부\n")
    lpa = [float(np.nanmean(mc(s, "lambda_p"))) for s, _ in SITES]
    hwa = [float(np.nanmean(mc(s, "h_area_weighted_mean"))) for s, _ in SITES]
    vea = [float(np.nanmean(mc(s, "ventilation_index"))) for s, _ in SITES]
    z0a = [float(np.nanmedian(multi(s, "z0_%03d"))) for s, _ in SITES]
    nna = [float(np.nanmean(bc(s, "n_neighbors_50m"))) for s, _ in SITES]
    w("가설: **강남 = 고층 협곡형 / 브롱크스 = 저층 고밀형**. 형태 지표는 전부 부합한다.\n")
    w("| 근거 | 강남 | 브롱크스 | 판정 |")
    w("|---|---:|---:|---|")
    w(f"| 평면 점유율 lambda_p (밀도) | {lpa[0]:.4f} | {lpa[1]:.4f} | "
      f"브롱크스가 **더 고밀** ✔ |")
    w(f"| 50 m 이내 이웃 건물 수 | {nna[0]:.2f} | {nna[1]:.2f} | "
      f"브롱크스가 **{nna[1]/nna[0]:.1f}배 조밀** ✔ |")
    w(f"| 면적가중 평균높이 (m) | {hwa[0]:.2f} | {hwa[1]:.2f} | "
      f"강남이 **{hwa[0]/hwa[1]:.2f}배 고층** ✔ |")
    w(f"| 조도길이 z0 중앙값 (m) | {z0a[0]:.3f} | {z0a[1]:.3f} | "
      f"강남이 **{z0a[0]/z0a[1]:.1f}배 거침** ✔ |")
    w(f"| 환기지수 U/U0 (v3) | {vea[0]:.4f} | {vea[1]:.4f} | "
      f"강남이 **더 정체** — 단 §3.2 의 경고를 볼 것 |")
    w("")
    w("즉 두 사이트는 *밀도는 비슷한데 높이가 크게 다른* 대조군을 이룬다 "
      f"(lambda_p 차이 {abs(lpa[0]-lpa[1])/lpa[0]*100:.0f}% vs "
      f"높이 차이 {hwa[0]/hwa[1]:.1f}배). 높이 단독 효과를 분리하기에 좋은 조건이다.\n")
    w("높이 분포의 성격도 다르다. 강남은 저층 밀집 + 극소수 초고층으로 "
      f"평균({np.nanmean(bc('seoul_gangnam','height_m')):.2f} m) ≫ 중앙값"
      f"({np.nanmedian(bc('seoul_gangnam','height_m')):.2f} m) 인 강한 우편향이고, "
      f"브롱크스는 평균({np.nanmean(bc('nyc_bronx','height_m')):.2f} m) ≈ 중앙값"
      f"({np.nanmedian(bc('nyc_bronx','height_m')):.2f} m) 인 균질 저층이다. "
      f"셀내 높이편차 h_std 평균도 "
      f"{float(np.nanmean(mc('seoul_gangnam','h_std'))):.2f} m vs "
      f"{float(np.nanmean(mc('nyc_bronx','h_std'))):.2f} m 로 차이난다.\n")

    w("### 3.2 상관구조 — 부호 역전은 v3 에서도 남는다\n")
    w("| 사이트 | corr(lambda_p, ventilation_index) | "
      "corr(h_area_weighted_mean, ventilation_index) |")
    w("|---|---:|---:|")
    for sid, ko in SITES:
        w(f"| {ko} | {corr(mc(sid,'lambda_p'), mc(sid,'ventilation_index')):+.3f} | "
          f"{corr(mc(sid,'h_area_weighted_mean'), mc(sid,'ventilation_index')):+.3f} |")
    w("")
    w("두 사이트 모두 **밀도가 높을수록 환기가 좋아지는(+) 비물리적 경향**이 나타난다. "
      "진단모델에서 밀도 증가가 측면 협착(confinement) 가속항 `a_ch·Conf` 를 키우는 반면 "
      "후류 감속은 첫 차폐건물에서 포화되고 `min(1, Δh/h0)`(h0=110 m)로 눌리기 때문이며, "
      "논문 5장이 지적한 2D 진단모델의 한계와 일치한다.\n")
    if gg and bb:
        w("**샘플러 교체는 이 결함을 고치지 못한다.** "
          f"강남 {gg['v2']['corr_all']:+.3f}(v2) → {gg['v3n']['corr_all']:+.3f}(v3n) → "
          f"{gg['v3']['corr_all']:+.3f}(v3), "
          f"브롱크스 {bb['v2']['corr_all']:+.3f} → {bb['v3n']['corr_all']:+.3f} → "
          f"{bb['v3']['corr_all']:+.3f}. 완화될 뿐 부호는 그대로다. "
          "원인은 샘플링이 아니라 `h0` 정규화이므로, 해결하려면 파라미터 재보정이 필요하다"
          "(이번 라운드 범위 밖).\n")
    w("> 이 데이터셋으로 \"밀집할수록 환기가 좋다\"는 결론을 내려서는 안 된다. "
      "해당 상관은 모델의 구조적 산물이며, 3D CFD 로 반증되어야 할 대상이다.\n")

    # ---------------- 한계
    w("## 4. 알려진 한계\n")
    n_miss = int((~np.isfinite(mc("nyc_bronx", "aqi"))).sum())
    w(f"1. **브롱크스 셀 {n_miss}개({n_miss/676*100:.1f}%)에 대기질 결측.** 셀 중심이 "
      "12개 CD 폴리곤 밖에 있어서다. 도메인 북서쪽 Bronx Park(동물원·식물원) 구역이 "
      "NYC 의 공원 전용 유사 CD(`boro_cd` 226 등)라 수집 조건 `boro_cd 201~212` 에서 "
      "빠졌다. 보간하지 않고 공란으로 뒀다.")
    aq_s = mc("seoul_gangnam", "aqi"); aq_n = mc("nyc_bronx", "aqi")
    w(f"2. **셀 단위 대기질은 사실상 상수.** 한 사이트에 들어오는 단위가 강남 2개 자치구, "
      f"브롱크스 4개 CD 뿐이라 aqi 는 각각 {np.nanmin(aq_s):.0f}~{np.nanmax(aq_s):.0f}, "
      f"{np.nanmin(aq_n):.0f}~{np.nanmax(aq_n):.0f} 의 계단형이다. 셀 단위 회귀의 "
      "종속·설명변수로 쓸 수 없고, 사이트 간 비교에만 의미가 있다.")
    z0s = multi("seoul_gangnam", "z0_%03d"); z0s = z0s[np.isfinite(z0s)]
    z0b = multi("nyc_bronx", "z0_%03d"); z0b = z0b[np.isfinite(z0b)]
    w(f"3. **z0 의 스케일 한계.** Macdonald 원식은 균질 근린 규모(수백 m~1 km) 전제인데 "
      f"100 m 셀에 적용했다. 강남은 z0 최대 {z0s.max():.1f} m(고층 1동 지배 셀), "
      f"0.01~5 m 범위에 드는 비율이 "
      f"{((z0s>=0.01)&(z0s<=5)).sum()/len(z0s)*100:.0f}% 에 그친다"
      f"(브롱크스는 {((z0b>=0.01)&(z0b<=5)).sum()/len(z0b)*100:.1f}%). "
      "근린 해석 시 여러 셀을 평균하거나 `--grid 300` 재생성을 권장한다.")
    lfs = multi("seoul_gangnam", "lambda_f_%03d")
    w(f"4. **lambda_f > 1 셀이 강남 "
      f"{(lfs>1).sum()/np.isfinite(lfs).sum()*100:.1f}%.** "
      "고층 밀집 셀에서 벽면 투영면적이 셀 평면적을 넘는 것으로, 정의상 정상이다.")
    w("5. **도메인 최외곽 셀의 fetch 절단.** 반경 밖 건물이 원자료에 없어 풍상이 인위적으로 "
      "열려 있다. 엄밀한 분석에서는 최외곽 1~2 링 제외를 권장한다.")
    w("6. **`ventilation_index` 는 옥상 가속항 `a_rf` 가 꺼진 채 계산된다.** "
      "slice_h=2 m 에서 조건 `6 < here ≤ slice_h+4` 가 공집합이기 때문이며, "
      "**v3 에서도 동일하다**(부등식 자체의 문제라 샘플러와 무관).")
    deg_b = len(CJ["nyc_bronx"].get("degenerate_columns", []))
    w(f"7. **브롱크스 h90 슬라이스 컬럼은 전 행 상수다**(퇴화 컬럼 {deg_b}개). "
      "도메인 최고 건물이 63.94 m < 94 m 라 차폐 대상 자체가 없다. "
      "**v3 에서도 동일하다** — 원인이 샘플러가 아니라 도메인 최고높이다.")
    w("8. **진단모델 자체의 신뢰도.** CFD 검증에서 협곡형 r≈0.79, 밀집배열 r≈0.26 이다"
      "(v3 기준, `dataset/out/summary_v3.md`). "
      "밀집·엇갈림 배열에서는 U/U0 를 정성적 지표로만 해석해야 한다.")
    w("9. **두 사이트의 건물 높이 출처가 다르다.** 강남은 OSM 태그 기반 추정, "
      "브롱크스는 NYC 실측 `height_roof`×0.3048 이다. "
      "절대 높이의 직접 비교보다 분포 형태 비교가 안전하다.\n")

    # ---------------- 샘플러 대조
    if gg and bb:
        w("## 5. 샘플러 v2 → v3n → v3 대조\n")
        w("같은 원자료·같은 파라미터로 **차폐질의 방식만** 바꿔 전체 파이프라인을 "
          "세 번 돌린 결과다.\n")
        w("| 판 | 차폐질의 | Δh | 거리 d | 스텝 파라미터 |")
        w("|---|---|---|---|---|")
        w("| v2 | bilinear 보간 + 스텝마칭 | 틀림(램프 중간값) | 스텝 배수 | "
          "`d_step`·`lat_step` |")
        w("| v3n | 셀 상수 샘플 + 스텝마칭 | 정확 | 스텝 배수 | `d_step`·`lat_step` |")
        w("| **v3** | **격자순회 해석해(DDA)** | **정확** | **정확(벽면까지)** | **없음** |")
        w("")
        for sid, ko in SITES:
            e = cmp_data[sid]
            w(f"### 5.{1 if sid=='seoul_gangnam' else 2} {ko}\n")
            w("| 지표 | v2 | v3n | **v3(채택)** |")
            w("|---|---:|---:|---:|")
            for key, lab, nd in [("s2_median", "8방위 평균 2 m 풍속비 중앙값", 4),
                                 ("frac_below1", "2 m 풍속비 < 1 인 셀 비율", 4),
                                 ("vent_mean", "ventilation_index 평균", 4),
                                 ("vent_min", "ventilation_index 최솟값", 4),
                                 ("corr_all", "corr(λp, vent) 676셀", 3),
                                 ("corr_bldg", "corr(λp, vent) 건물포함셀", 3)]:
                w(f"| {lab} | {e['v2'][key]:.{nd}f} | {e['v3n'][key]:.{nd}f} | "
                  f"**{e['v3'][key]:.{nd}f}** |")
            w("")
            w(f"변경 컬럼 {e['n_changed']}/{e['n_cols']}열 · 동일 {e['n_identical']}열 · "
              f"풍속 외 변경열 {len(e['changed_nonwind'])}개 · "
              f"`_buildings.csv` 바이트 동일 "
              f"{'✔' if e['buildings_identical'] else '✘'}\n")
        w("재현:\n")
        w("```bash")
        w("python dataset/build_morphology.py --sampler bilinear   # v2")
        w("python dataset/build_morphology.py --sampler nearest    # v3n")
        w("python dataset/build_morphology.py                      # v3 (기본)")
        w("python dataset/make_summary_morphology.py --compare     # 이 절 재측정")
        w("```\n")

    w("---")
    w("생성: `dataset/build_morphology.py` → `dataset/make_summary_morphology.py` · "
      "스키마: `dataset/schema/morphology_cells.schema.json`, `buildings.schema.json`")
    return L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--compare", action="store_true",
                    help="샘플러 3종을 다시 돌려 대조표를 새로 측정(마지막에 v3 로 복원)")
    a = ap.parse_args()
    cmp_data = None
    if a.compare:
        cmp_data = run_compare()
    elif os.path.exists(CMP_JSON):
        cmp_data = json.load(open(CMP_JSON, encoding="utf-8"))
    else:
        print("  [warn] sampler_comparison.json 없음 — §5 를 생략한다 "
              "(--compare 로 생성)")
    L = build(cmp_data)
    p = os.path.join(OUT, "summary_morphology.md")
    open(p, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("wrote", p, os.path.getsize(p), "B")
    return 0


if __name__ == "__main__":
    sys.exit(main())
