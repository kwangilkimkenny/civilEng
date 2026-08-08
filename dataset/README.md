# city3DMap 연구 데이터셋 카드 (Dataset Card)

**데이터셋명** city3DMap: 도시 형태–환기–대기질 연계 데이터셋 (서울 강남 / 뉴욕 브롱크스)
**버전** v0.3 (2026-08-09) — ⚠ **v0.2 대비 풍속 컬럼 값이 전면 재산출됐다. §8.10 을 먼저 읽을 것**
**제작** KSEF 융합부문 고교생 연구 · 김시헌
**연계 논문** `paper/논문.md` — 경량 진단형 도시 풍속모델 + 2D CFD 검증
**저장소 경로** `dataset/`
**데이터 라이선스** 저장소 최상위 [`LICENSE-DATA`](../LICENSE-DATA) — **서울 산출물은 ODbL 1.0 전용** (§7)

---

> ## 🚨 인용·재사용 전에 반드시 읽을 것
>
> **0. [v0.3 신규] `<site>_morphology.csv` 의 풍속 컬럼(U/U₀) 값이 v0.2 와 전부 다르다.**
> 진단모델의 차폐질의가 `bilinear` + 스텝마칭 → **`exact`(격자순회 해석해)** 로 정정됐다.
> 그 결과 마칭 스텝 파라미터 `d_step`·`lat_step` 이 **모델에서 사라졌다**(자유파라미터 2개 감소).
> 값이 바뀐 컬럼은 **강남 130/179 · 브롱크스 98/179** —
> `s_mean`/`s_std`/`s_min`/`s_max` × 4슬라이스 × 8방위 = **128열** 전부와
> `ventilation_index` · `stagnation_potential` 이다.
> **형태 지표(λ_p·λ_f·z₀·z_d·높이 통계)·지형·대기질은 최대차 0.0 으로 불변**이고,
> `<site>_buildings.csv` 는 **md5 완전 동일**하다.
> v0.2 값을 재현하려면 `--sampler bilinear`, 중간 단계(최근접)는 `--sampler nearest`. → **§8.10**
>
> **1. 강남 건물 높이의 73.51%(3,361/4,572행)는 실측이 아니라 9.90 m 상수 대체값이다.**
> 브롱크스는 반대로 99.69%가 NYC `height_roof` 기반 **사진측량 실측**(LiDAR 아님)이다.
> → 두 도시의 "높이 대비"는 사실상 **`실측` vs `74% 대체값`** 의 대비다.
> **강남 높이 중앙값 9.90 m 를 도시 대표 높이로 인용하지 말 것.** → **§8.1**
>
> **2. 진단모델은 저층 도시에 구조적으로 유리하게 편향돼 있다**(후류항 정규화 `h0 = 110 m`).
> 그 결과 `corr(λp, ventilation_index)` 가 두 사이트 모두 **양(+)** 으로 나오는데
> (v0.3 **+0.599 / +0.777** · v0.2 +0.686 / +0.866)
> 이는 **물리와 부호가 반대**인 모델 인공물이다.
> **v0.3 의 샘플러 정정으로도 해소되지 않았다** — 이 결함은 실재한다(§8.10).
> `ventilation_index` 로 도시 간 환기 우열을 주장할 수 없고,
> **ML 정답 레이블로 써서도 안 된다.** → **§8.2**
>
> **3. `ventilation_index` 는 진단모델 4개 항 중 옥상 가속항 `a_rf` 가 꺼진 채 계산된다.** → §8.3
> **4. 브롱크스 `h90` 슬라이스 32열은 전 행 상수다**(분산 0, 회귀 투입 금지). → §8.4
> **5. 대기질은 단일 시점 스냅샷이다**(서울 2026-06-24 19:00, 뉴욕 2024 연평균). → §8.5
>
> 위 전부는 `<site>_morphology.columns.json` 의 `height_source_counts` ·
> `biased_params` · `inactive_params` · `degenerate_columns` · `air_measured_at` · `caveats` 에
> **기계가 읽을 수 있는 형태로** 들어 있다. 결함 요약표는 **§8.9**.

---

## 1. 데이터셋 개요

이 데이터셋은 **동일한 파이프라인으로 처리된 두 개의 실제 도시 블록**(서울 강남역 일대,
뉴욕 브롱크스 일대)에 대해 다음 네 층위를 함께 제공한다.

| 층위 | 내용 | 생성 스크립트 |
|---|---|---|
| ① 도시 형태 | 건물 footprint·높이·지형고도, 100 m 격자 λ_p / λ_f / z0 / 풍속비 | `fetch_data.py`, **`dataset/build_morphology.py`** |
| ② 물리 해 | 2D CFD 풍속비 장(場) ↔ 경량 진단모델 풍속비 장의 **셀 단위 쌍** | `dataset/export_cfd_pairs.py` |
| ③ 대기질·기상 | 자치구/커뮤니티 디스트릭트 단위 오염물질 농도 + 관측 기상 **시계열** | `dataset/collect_timeseries.py` |
| ④ 비교 지표 | 두 도시의 형태계수 대비표 | `dataset/export_cfd_pairs.py` |

기존 연구에서 대기질은 **스냅샷 1회분**뿐이었다. `collect_timeseries.py` 를 매시 반복
실행해 ③을 시계열로 누적해야 계절성 분석과 기상–대기질 상관 분석이 가능해진다.
**이 데이터셋의 시간축은 "수집을 시작한 시점부터" 자란다.**

### 1.1 후속 연구 활용 시나리오

1. **도시 형태계수 → 환기성능 회귀**
   `city_morphology_comparison.json` 의 λ_p(평면점유율), λ_f(전면적밀도), 높이 분포 통계를
   설명변수로, `cfd_pairs.csv` 의 셀 평균 풍속비 `s_cfd` 를 반응변수로 회귀한다.
   가설 H1(고밀·저층 격자형 블록일수록 지표 풍속비가 낮다)의 실도시 검증에 쓴다.

2. **ML 대리모델(surrogate model) 학습**
   `cfd_pairs.csv` 는 셀 1행 = (국소 형태 특징 → CFD 정답) 구조의 지도학습 테이블이다.
   입력 `h_local_m, h_upwind_max_m, dist_to_upwind_bldg_m, lambda_p_local, lambda_f_local,
   slice_h_m, wind_dir_deg`, 정답 `s_cfd` 로 회귀모델을 학습하면 CFD 없이 풍속장을 추정하는
   대리모델이 된다. 베이스라인은 `s_diag`(현 진단모델)이며, **대리모델이 `s_diag` 의
   RMSE 를 얼마나 줄이는가**가 곧 기여도다. `cfd_pairs_fields.npz` 로 CNN 학습도 가능하다.
   > ⚠️ **정답은 `s_cfd` 다.** `_morphology.csv` 의 `s_*` / `ventilation_index` 는
   > 진단모델 출력이라 §8.2 의 `h0` 편향이 각인돼 있다 — **레이블로 쓰지 말 것.**

3. **도시 간 형태–환기 비교 (강남 vs 브롱크스)**
   강남(고층·고밀 혼합)과 브롱크스(중저층·개방)의 λ_p / λ_f / 높이 분산이 크게 달라
   **같은 진단모델이 서로 다른 도시형태에서 얼마나 일반화되는가**를 검증하는 자연 실험이 된다.
   두 사이트가 동일 좌표계·동일 격자 해상도로 처리되어 있어 직접 비교가 가능하다.
   > ⚠️ **높이 비교는 §8.1 의 제약을 받는다.** 강남 높이의 73.51% 가 상수 대체값이라
   > 중앙값·p25·분포 비교는 무효다. p95·최대·면적가중 평균만 쓸 것.
   > 또한 `ventilation_index` 우열 비교는 §8.2 의 모델 편향 때문에 성립하지 않는다.

4. **기상–대기질 시계열 상관 분석**
   `out/timeseries/nyc_bronx.csv` 는 NWS/KLGA 의 풍향·풍속·기온·습도·기압을 시계열로 쌓는다.
   풍속과 PM2.5 AQI 의 시차상관(lagged correlation), 풍향별 오염물질 농도 분포(폴라 플롯),
   야간 정체(저풍속 + 고습도) 구간의 농도 상승 여부를 검정할 수 있다.
   서울은 25개 자치구 오염물질 시계열이 쌓이므로 **자치구 간 공간 상관**과
   **자치구별 λ_p 대비 농도**의 관계를 볼 수 있다.

5. **환기–노출 결합 지표 제안**
   ②의 셀 단위 풍속비 장과 ③의 구 단위 농도를 결합해
   "환기가 나쁜 셀에 실제로 높은 농도가 대응하는가"를 검정하고,
   `풍속비 × 농도` 형태의 국소 노출지수(local exposure index)를 정의한다.

---

## 2. 디렉터리 구조

```
dataset/
├─ build_morphology.py              ★ 100 m 격자 도시형태 + 건물 테이블 생성기
├─ collect_timeseries.py            대기질·기상 시계열 수집기(반복 실행용)
├─ export_cfd_pairs.py              진단모델–CFD 쌍 데이터셋 생성기
├─ model_v3.py                      ★[v0.3] 차폐질의 v2/v3n/v3 스위치 코어 + 수렴성 스윕 드라이버
├─ make_summary_morphology.py       [v0.3] summary_morphology.md 생성기 (--compare 로 샘플러 3종 대조)
├─ common.py                        공용 유틸(투영·래스터화) + 루트 `aqi.py` 재수출
├─ schema/
│  ├─ morphology_cells.schema.json  ★ 격자 CSV 정본 스키마 (179열)
│  ├─ buildings.schema.json         ★ 건물 CSV 정본 스키마 (18열)
│  └─ cfd_pairs.schema.json         진단모델–CFD 쌍 정본 스키마
└─ out/
   ├─ seoul_gangnam_morphology.csv          ★ 676행 × 179열  (100 m 셀)
   ├─ nyc_bronx_morphology.csv              ★ 676행 × 179열
   ├─ seoul_gangnam_buildings.csv           ★ 4,572행 × 18열 (건물 1동 = 1행)
   ├─ nyc_bronx_buildings.csv               ★ 9,239행 × 18열
   ├─ seoul_gangnam_morphology.columns.json ★ 컬럼 설명 + **기계가독 결함 표시**
   ├─ nyc_bronx_morphology.columns.json     ★ 〃
   ├─ summary_morphology.md                 ★ 격자 데이터셋 검증·비교 리포트
   ├─ timeseries/
   │  ├─ seoul_gangnam.csv          서울 누적 시계열
   │  ├─ nyc_bronx.csv              뉴욕 누적 시계열
   │  └─ raw/<site>_<태그>_<UTC>.json   원본 API 응답 보존(재현성·감사)
   ├─ cfd_pairs.csv                 셀 단위 (진단모델, CFD) 쌍 — 379,014행
   ├─ cfd_pairs_fields.npz          형상×슬라이스별 원본 라스터
   ├─ cfd_pairs_metrics.json        형상별 검증 지표
   ├─ city_morphology_comparison.json  강남 vs 브롱크스 형태 대비표
   ├─ summary_cfd.md                CFD 검증 리포트
   ├─ v3_convergence.csv            [v0.3] 이산화 수렴성 스윕 원시행 (1,344행)
   ├─ v3_metrics.json               [v0.3] v2 재현검증 · 수렴요약 · 정식표 · 권장스텝
   ├─ summary_v3.md                 ★[v0.3] 샘플러 결함·수렴성 리포트 (§8.10 의 근거)
   ├─ sampler_comparison.json       [v0.3] v0.2/중간단계/v0.3 파이프라인 전수 대조 (§8.10)
   ├─ v3_reeval.csv                 [v0.3] h0/C/Conf 판정의 v3 재산출 (1,190행 × 103열)
   ├─ v3_reeval.json                [v0.3] 재판정 요약
   └─ summary_v3_reeval.md          [v0.3] h0·C·Conf 결론 재판정 리포트
```

★ = **이 데이터셋의 최대 산출물**. 4개 CSV(격자 2 + 건물 2) + 2개 columns.json +
요약 리포트가 여기 해당하며, 생성기는 `build_morphology.py` 하나다.
셀 CSV 는 `dataset/out/<site>_morphology.csv`, 건물 CSV 는 `dataset/out/<site>_buildings.csv`
형식으로 **사이트별 분리 파일**이다(`site` 컬럼은 있으나 전 행 상수다 — §8 참조).

> ⚠️ **`<site>_morphology.columns.json` 을 먼저 읽어라.** 사람이 읽는 컬럼 설명 외에
> `height_source_counts` · `degenerate_columns` · `inactive_params` · `biased_params` ·
> `air_measured_at` · `caveats` 가 들어 있어, §8 의 한계를 **코드로 검사**할 수 있다.
> 하드코딩이 아니라 생성 시점에 CSV 전수 검사로 채운 값이다.

원천 입력은 `web/data/{seoul_gangnam,nyc_bronx}/{meta,buildings,terrain,districts,satellite}.json`
이며, 생성 스크립트는 저장소 루트의 `fetch_data.py` 다.

---

## 3. 파일별 스키마

**정본 스키마 파일 위치 (실제 존재하는 파일만 적었다)**

| 산출물 | 정본 스키마 | 상태 |
|---|---|---|
| `out/<site>_morphology.csv` | `dataset/schema/morphology_cells.schema.json` | ✅ 존재 (확정) |
| `out/<site>_buildings.csv` | `dataset/schema/buildings.schema.json` | ✅ 존재 (확정) |
| `out/cfd_pairs.csv` | `dataset/schema/cfd_pairs.schema.json` | ✅ 존재 (확정) |
| `out/timeseries/<site>.csv` | 스키마 파일 없음 — **본 문서 §3.3 이 정본** | 확정 |
| `out/city_morphology_comparison.json` | 스키마 파일 없음 — **본 문서 §3.6 이 정본** | 잠정 |
| `out/cfd_pairs_fields.npz` / `cfd_pairs_metrics.json` | 스키마 파일 없음 — **본 문서 §3.7 이 정본** | 잠정 |

> 이전 판의 §3.4 가 가리키던 `dataset/schema/morphology.schema.json` 은 **존재하지 않는
> 경로였다.** 격자 CSV 의 정본은 `morphology_cells.schema.json` 이고,
> `city_morphology_comparison.json`(집계 JSON)에 대응하는 스키마 파일은 없다. 위 표로 정정한다.

### 3.1 `out/<site_id>_morphology.csv` — 100 m 격자 도시형태 (확정)

한 행 = **하나의 100 m 셀**. `676행(26×26) × 179열`, 두 사이트 동일 구조.
CSV, UTF-8, 헤더 1행. 결측은 **빈 문자열**.
정본 스키마 **`dataset/schema/morphology_cells.schema.json`** (헤더 순서가 스키마
`columnOrder` 와 일치함을 생성 시 검증한다).

도메인 2,600 m × 2,600 m, 내부 계산 라스터 650×650(dx 4 m),
풍속장은 **4 슬라이스(2/10/40/90 m) × 8 방위(000~315°, 45° 간격) = 32 조합**.

| 컬럼군 | 개수 | 내용 |
|---|---:|---|
| `site`, `cell_i`, `cell_j`, `x_center`, `z_center`, `lat`, `lon` | 7 | 식별·좌표 (셀 index 는 서→동 / 북→남 증가) |
| `n_buildings`, `footprint_area_m2`, `lambda_p` | 3 | 건물 수, 발자국 면적, 평면점유율 |
| `h_mean`, `h_max`, `h_std`, `h_area_weighted_mean`, `built_volume_m3` | 5 | 높이 통계·체적 ⚠ **강남은 73.5%가 대체값 기반** (§8.1) |
| `lambda_f_{000…315}` | 8 | 방위별 전면적밀도 |
| `z0_{000…315}`, `zd_{000…315}` | 16 | Macdonald(1998) 조도길이·변위높이 |
| `terrain_elev_mean`, `terrain_elev_std` | 2 | 지형 표고 |
| `s_mean_h{h}_d{ddd}` / `s_std_` / `s_min_` / `s_max_` | **128** | 진단모델 풍속비 U/U₀ 셀 통계 (4통계 × 4슬라이스 × 8방위) ⚠ **브롱크스 h90 32열 전부 상수** (§8.4) |
| `ventilation_index`, `stagnation_potential` | 2 | 환기 종합지표(2 m 슬라이스 8방위 기반) ⚠ **h0 편향·a_rf 무효** (§8.2, §8.3) |
| `district_name`, `aqi`, `pm25`, `no2`, `o3`, `air_measure`, `air_observed_at`, `air_source` | 8 | 셀이 속한 행정단위의 대기질 스냅샷 |
| **합계** | **179** | |

**신설 컬럼(v0.2)** — `air_observed_at`, `air_source` 를 끝에 추가했다.
`air_observed_at` 은 대기질 **관측 시각**이며 CSV 생성일과 무관하다
(서울 `202606241900` = 2026-06-24 19:00, 뉴욕 `2024` = NYCCAS 연평균).
timeseries CSV 와 조인할 때의 시간 키다. 기존 177열의 값·순서는 그대로다.

> **⚠ 값 변경(v0.3) — 컬럼 구성은 그대로지만 위 표의 `s_*` 128열과
> `ventilation_index`·`stagnation_potential` 의 값이 전부 바뀌었다.**
> 차폐질의가 `bilinear`+스텝마칭 → `exact`(격자순회 해석해)로 정정됐기 때문이다(§8.10).
> **파라미터(`h0`·`C`·`a_*`)는 하나도 바뀌지 않았다.**
> 컬럼 개수·순서·이름·dtype 은 v0.2 와 동일하므로 **스키마 호환성은 유지**된다.
> 판(version)은 `<site>_morphology.columns.json` 의 `model.height_sampler`
> (`"exact"` = v0.3 / `"nearest"` = 중간단계 / `"bilinear"` = v0.2)와
> `sampler_change_v3` 에 기계가독으로 기록된다.
> **지형 컬럼(`terrain_elev_*`)은 연속면이므로 여전히 bilinear** 로 샘플링하며 값도 불변이다.

### 3.2 `out/<site_id>_buildings.csv` — 건물 단위 테이블 (확정)

한 행 = **건물 1동**. 강남 `4,572행 × 18열`, 브롱크스 `9,239행 × 18열`.
정본 스키마 **`dataset/schema/buildings.schema.json`**.

| # | 컬럼 | 타입 | 단위 | 설명 |
|---|---|---|---|---|
| 1 | `site` | string | — | 사이트 식별자 (파일 내 상수) |
| 2 | `idx` | int | index | `buildings.json` 내 0-기반 순번 |
| 3–4 | `lat`, `lon` | float | deg | 발자국 면적가중 중심 (WGS84) |
| 5–6 | `x`, `z` | float | m | 로컬 좌표 (동 +x, 남 +z) |
| 7 | `height_m` | float | m | 옥상까지 높이. **반드시 `height_source` 와 함께 읽을 것** |
| 8 | **`height_source`** | string | — | `measured` \| `osm_height` \| `osm_levels` \| `default_fallback` — ↓ |
| 9 | **`height_imputed`** | int | 0/1 | `height_source=='default_fallback'` 이면 1 (= 9.90 m 상수 대체) |
| 10 | `base_elev_m` | float | m | 기저 지형 표고(도메인 최저점=0 정규화). 출처는 AWS Terrain Tiles DEM |
| 11 | `footprint_area_m2` | float | m² | 발자국 면적 |
| 12 | `perimeter_m` | float | m | 발자국 둘레 |
| 13 | `compactness` | float | — | 형상 압축도 |
| 14–16 | `n_neighbors_50m`, `mean_neighbor_height_m`, `max_neighbor_height_m` | — | — | 반경 50 m **중심점 간** 거리 기준 이웃 통계 |
| 17 | `district` | string | — | 소속 행정단위 |
| 18 | `year_built` | int | 년 | ⚠ **강남 100% 결측** (§8.6) |

**`height_source` 값 정의**

| 값 | 의미 | 실측인가 |
|---|---|---|
| `measured` | NYC Building Footprints 의 `height_roof`(ft)×0.3048 — **사진측량(photogrammetry) 실측** | ✅ |
| `osm_height` | OSM `height` 태그 | 신고값(검증되지 않음) |
| `osm_levels` | OSM `building:levels` × 3.3 m 환산 | ❌ **추정값** |
| `default_fallback` | 태그가 전혀 없어 3층 × 3.3 m = **9.90 m 상수로 대체** | ❌ **대체값** |

**사이트별 분포 (생성 시 CSV 전수 집계, `columns.json` 의 `height_source_counts`)**

| 사이트 | `measured` | `osm_height` | `osm_levels` | `default_fallback` |
|---|---:|---:|---:|---:|
| `seoul_gangnam` (4,572) | 0 | 984 (21.52%) | 227 (4.97%) | **3,361 (73.51%)** |
| `nyc_bronx` (9,239) | **9,210 (99.69%)** | 0 | 0 | 29 (0.31%) |

> `height_imputed == 0` 을 "실측"과 동일시하지 말 것. 엄밀히 실측인 것은
> `height_source == 'measured'` 뿐이며, 이는 **브롱크스에만 존재한다**.
> 판정은 `buildings.json` 의 `bin`/`levels`/`height` 로 한 **사후 추정**이라 근사다
> (OSM 이 `height=9.9` 를 명시한 건물은 `default_fallback` 으로 오분류된다.
> 오분류 상한은 작다 — 강남에서 `height==9.9` 인 3,399동 중 3,392동(99.8%)이 `levels` 공란).

### 3.3 `out/timeseries/<site_id>.csv` — 대기질·기상 시계열 (확정)

한 행 = **하나의 관측 단위(자치구 / 커뮤니티 디스트릭트 / 기상관측소)의 한 시점**.
CSV, UTF-8, 헤더 1행. 결측은 **빈 문자열**.

| # | 컬럼 | 타입 | 단위 | 설명 |
|---|---|---|---|---|
| 1 | `ts_utc` | string | ISO8601 `YYYY-MM-DDTHH:MM:SSZ` | **관측 시각**(수집 시각이 아님). UTC. 연평균 행은 해당 연도 1월 1일 00:00Z 로 고정 |
| 2 | `ts_local` | string | ISO8601 (오프셋 포함) | 사이트 현지시각. 서울 `Asia/Seoul`, 뉴욕 `America/New_York`. 연평균 행은 오프셋 없는 연 표식 |
| 3 | `site` | string | — | `seoul_gangnam` \| `nyc_bronx` |
| 4 | `unit_id` | string | — | 관측 단위 ID. 서울=측정소 행정코드(예 `111123`), 뉴욕=`CD:201`·`STATION:KLGA`·`AIRNOW:<area>`·`OPENAQ:<id>` |
| 5 | `unit_name` | string | — | 단위 이름(`종로구`, `Mott Haven and Melrose (CD1)`, `LaGuardia Airport (KLGA)`) |
| 6 | `measure` | string | — | `realtime`(시간 해상도 있음) \| `annual_mean`(연/계절 평균) |
| 7 | `source` | string | — | `seoul_openapi` \| `seoul_openapi_sample` \| `local_snapshot` \| `nws` \| `airnow` \| `openaq_v3` \| `nyccas` |
| 8 | `pm25` | float | µg/m³ | 초미세먼지 |
| 9 | `pm10` | float | µg/m³ | 미세먼지 |
| 10 | `o3` | float | **ppb** | 오존 (서울 원본 ppm × 1000) |
| 11 | `no2` | float | **ppb** | 이산화질소 (서울 원본 ppm × 1000) |
| 12 | `so2` | float | **ppb** | 아황산가스 (서울 원본 ppm × 1000) |
| 13 | `co` | float | **ppm** | 일산화탄소 (서울 원본 ppm 그대로) |
| 14 | `aqi` | int | 0–500 | 미국 EPA AQI. 물질별 부분지수의 **최댓값**. §5 참조 |
| 15 | `grade_order` | int | 0–3 | 0=좋음(0–50) 1=보통(51–100) 2=나쁨(101–150) 3=매우나쁨(151+) |
| 16 | `wind_dir_deg` | float | ° (기상학적 풍향, 0=북, 시계방향) | 바람이 **불어오는** 방향 |
| 17 | `wind_speed_ms` | float | m/s | NWS 원본 km/h ÷ 3.6 |
| 18 | `temp_c` | float | °C | 기온 |
| 19 | `humidity_pct` | float | % | 상대습도 |
| 20 | `pressure_hpa` | float | hPa | 기압 (NWS 원본 Pa ÷ 100) |

**행 유형** — 한 CSV 안에 세 유형이 섞인다. 분석 시 `measure` / `source` 로 필터링할 것.
- 대기질 행: 8–15 채움, 16–20 비움(단, 실시간 대기질 행에는 동시각 기상을 함께 채운다)
- 기상 행: `unit_id="STATION:KLGA"`, 16–20 채움, 8–15 비움
- 연평균 행: `measure="annual_mean"`, 시간 해상도 없음

**중복 방지 키** `(ts_utc, site, unit_id)`. 같은 키가 이미 있으면 append 하지 않는다.
따라서 스크립트를 하루에 여러 번 돌려도 관측이 갱신되지 않았다면 행이 늘지 않는다(정상 동작).

### 3.4 `out/timeseries/raw/*.json` — 원본 응답 (확정)

파일명 `<site>_<태그>_<수집시각UTC>.json`. 태그: `air`(서울), `nws`, `airnow`, `openaq`, `nyccas`.
가공 전 원본을 그대로 보존하므로, 파싱 규칙이 바뀌어도 CSV 를 재생성할 수 있다.

### 3.5 `out/cfd_pairs.csv` — 진단모델–CFD 쌍 (확정)

> 정본 스키마는 **`dataset/schema/cfd_pairs.schema.json`** 이며 실제로 존재한다.
> 아래 표는 그 요약이다. 379,014행이며 `case_id` 별 행 수는
> `aligned`/`staggered` 각 96,000, `canyon` 84,000, `single` 57,600,
> `gangnam`/`bronx` 각 22,707 이다.
> ⚠ `gangnam` 22,707행은 OSM 파생이므로 **이 파일 전체가 ODbL 1.0** 이다(§7).

| 컬럼 | 타입 | 단위 | 설명 |
|---|---|---|---|
| `case_id` | string | — | `single` / `aligned` / `staggered` / `canyon` / `gangnam` / `bronx` |
| `case_label` | string | — | 사람이 읽는 형상 이름 |
| `site` | string | — | `synthetic` 또는 사이트 ID |
| `slice_h_m` | float | m | 수평 슬라이스 높이 |
| `wind_dir_deg` | float | ° | 유입 풍향(사방위만 지원, 270°=서풍) |
| `cell_x_m`, `cell_y_m` | float | m | 격자 셀 중심 좌표 |
| `dx_m` | float | m | 격자 간격 |
| `s_cfd` | float | — | 2D CFD 풍속비 U/U₀ (**정답**) |
| `s_diag` | float | — | 경량 진단모델 풍속비 (**베이스라인**) |
| `h_local_m` | float | m | 셀 위치의 건물 높이(0이면 공지) |
| `h_upwind_max_m` | float | m | 풍상측 최대 건물 높이 |
| `dist_to_upwind_bldg_m` | float | m | 풍상측 최근접 건물까지 거리 |
| `lambda_p_local` | float | — (0–1) | 국소 평면점유율 |
| `lambda_f_local` | float | — | 국소 전면적밀도 |
| `is_inside_building` | int | 0/1 | 건물 내부 셀이면 1(해석 제외 권장) |

### 3.6 `out/city_morphology_comparison.json` — 도시 형태 대비표 (잠정)

> **대응하는 스키마 파일은 없다.** (이전 판이 적었던
> `dataset/schema/morphology.schema.json` 은 존재한 적이 없는 경로다.)
> 100 m 격자 CSV 의 정본 스키마인 `morphology_cells.schema.json` 과 **다른 산출물**이니
> 혼동하지 말 것. 이 JSON 의 정본 기술은 아래 문단이다.
> ⚠ `cities.seoul_gangnam` 아래 높이 통계는 전부 73.5% 대체값의 영향을 받는다(§8.1).

최상위 키 `generated_at`, `config`, `cities`. `cities.<site_id>` 아래에
`building_count`, `height_m{mean,std,area_weighted_mean,max,p5..p99}`,
`footprint_area_m2{mean,median,total}`, `tall_share{over_20m,over_50m,over_100m}`,
`lambda_p{mean,p10..p90}`, `lambda_f{...}`, `plan_area_density`, `mean_roof_height_m`,
`diagnostic.per_wind[]` 를 담는다. 길이 단위는 모두 **m**, 면적은 **m²**, λ 는 무차원.

### 3.7 `out/cfd_pairs_fields.npz` / `cfd_pairs_metrics.json` (잠정)

`.npz` 는 형상×슬라이스별 라스터 `H`(높이장, m), `S_cfd`, `S_diag`(풍속비, 무차원).
건물 내부는 `NaN`. `metrics.json` 은 형상별 RMSE·상관계수 등 검증 지표.
**대응 스키마 파일은 없다** — 본 절이 정본이다.

### 3.8 원천 사이트 파일 `web/data/<site_id>/*.json`

`buildings.json` = `[{footprint:[[x,z],…], height, minHeight, name, type, levels, baseElevation}]`
(길이 단위 **m**), `districts.json` = 구역 경계 `rings` + 대기질 필드,
`meta.json` = 사이트/건물/대기/기상 메타. 상세 스키마는 각 생성 스크립트의 계약을 따른다.

---

## 4. 좌표계 정의

모든 공간 데이터는 **three.js y-up 로컬 미터 좌표계**를 쓴다.

- 원점: 각 사이트의 중심 좌표 (`meta.json` 의 `building.center` 또는 `air.center`)
- **+x = 동쪽**, **−z = 북쪽** (즉 +z = 남쪽), **+y = 연직 상방(고도, m)**
- 투영식 (`fetch_data.make_projector` / `dataset/common.make_projector` 와 동일해야 함)
  ```
  x = (lon − lon0) × 111320 × cos(lat0)
  z = −(lat − lat0) × 110540
  ```
  중심 부근 수 km 범위에서만 유효한 국소 평면 근사다(정식 도법 아님).
- 기준 중심: 강남 건물 씬 `(37.4979, 127.0276)`, 서울 대기 씬 `(37.5665, 126.9780)`,
  브롱크스 `(40.8447819, −73.8648268)`. **사이트가 다르면 좌표를 직접 비교하지 말 것**
  (`common.local_to_local` 로 변환).
- `baseElevation` 은 해당 사이트 terrain 최저고도를 0 으로 정규화한 **상대 고도(m)**다.
- 풍향 `wind_dir_deg` 는 기상학적 관례(바람이 불어오는 방향, 북=0°, 시계방향).
  270°(서풍)가 이 좌표계의 **+x 방향 유동**에 해당한다.

---

## 5. 단위 표 및 AQI 정규화

| 물리량 | 단위 | 비고 |
|---|---|---|
| 길이·높이·거리 | **m** | NYC 원천은 **피트** → 반드시 × 0.3048 |
| 면적 | m² | |
| 풍속 | **m/s** | NWS 원본 km/h ÷ 3.6 |
| 풍향 | ° (0=북, 시계방향) | 불어오는 방향 |
| 기온 | °C | |
| 상대습도 | % | |
| 기압 | hPa | NWS 원본 Pa ÷ 100 |
| PM10 / PM2.5 | µg/m³ | |
| O₃ / NO₂ / SO₂ | **ppb** | 서울 원본 ppm → × 1000 |
| CO | **ppm** | 서울 원본 ppm 그대로 |
| 풍속비 S | 무차원 | U/U₀, 자유류 = 1.0 |
| λ_p, λ_f | 무차원 | 평면점유율 / 전면적밀도 |

### AQI 정규화 규칙 (두 도시 공통 색스케일의 근거)

서울의 CAI 와 뉴욕의 NYCCAS 농도는 **직접 비교할 수 없다**. 따라서 두 사이트 모두
동일한 **미국 EPA Air Quality Index** 로 정규화한 `aqi` 를 함께 저장한다.

- **구현은 저장소 루트 `aqi.py` 한 곳뿐이다**(단일 진실원천).
  `common.py`, `collect_timeseries.py`, `fetch_data.py`, `sources_nyc.py` 가 모두 이것을 import 하고,
  `web/util.js` 의 복제본은 `verify_aqi_parity.py` 가 전구간 스윕으로 동치를 강제한다.
  (이전에는 구현이 4벌이었고 절단 규칙·최상위 구간·반올림이 서로 달라
   같은 자치구가 웹 43 / 데이터셋 42.6 처럼 갈라졌다.)
- 구간표는 **EPA 현행판**이다. 최상위 등급은 폐지된 301–400 / 401–500 분할이 아니라
  **301–500 단일 구간**이고, **PM2.5 는 2024-05-06 시행 개정판**(0–9.0 µg/m³ 이 '좋음')이다.
- 산식: 지표별 **절단(truncation)** → 구간 내 선형보간
  `AQI = (I_hi−I_lo)/(C_hi−C_lo) × (C−C_lo) + I_lo` → **half-up 반올림**(JS `Math.round` 와 동일).
  절단 자릿수: PM2.5·CO 소수 1자리, PM10·O₃·NO₂·SO₂ 정수.
- O₃ 은 8시간 표 상한(200 ppb)을 넘으면 EPA 규정대로 **1시간 표**로 전환한다.
- 표 상한을 넘는 값은 **500 으로 클램프**한다.
- 종합 AQI = 계산 가능한 물질별 부분지수의 **최댓값**(EPA 정의).
- 등급 `grade_order`: 0=좋음(0–50) 1=보통(51–100) 2=나쁨(101–150) 3=매우나쁨(151+).
- 서울은 원본 CAI 등급 문자열(`좋음/보통/나쁨/매우나쁨`)도 `districts.json` 의 `grade` 에 유지한다.
  **`grade`(CAI) 와 `gradeOrder`(EPA) 는 서로 다른 지수**이므로, EPA 등급 한글 문자열은
  `aqiGrade` 에 따로 넣었다(25개 자치구 중 10개가 CAI '보통' / EPA '좋음').
- **재현성**: CSV·JSON 에 기록되는 농도 정밀도(소수 4자리)로 AQI 를 계산한다.
  원시 full precision 으로 계산하면 저장값으로 재계산했을 때 값이 달라진다.
  산정식을 고친 뒤에는 `collect_timeseries.py --recompute-aqi` 로 과거 행을 갱신할 것.

> ⚠️ **주의(정직한 한계) — 평균화 시간이 두 사이트에서 다르다**
> EPA 의 PM2.5·PM10 구간은 원래 **24시간 평균**, O₃ 은 **8시간 평균**, NO₂·SO₂ 는 **1시간 평균** 기준이다.
>
> | | 서울 강남 | 뉴욕 브롱크스 |
> |---|---|---|
> | 원자료 | 자치구 **1시간 실측** | NYCCAS **연평균/계절평균** |
> | 편향 | 1h > 8h → **상향** | 연평균 ≪ 24h 피크 → **하향** |
> | 결과 AQI | 41–87 (중앙값 53), 결정지표 대부분 **O₃** | 33–40 (중앙값 36), 결정지표 전부 **PM2.5** |
>
> 두 편향이 **반대 방향**이므로 서울 53 vs 뉴욕 36 격차의 상당 부분은 대기질 차이가 아니라
> **산정방식 인공물**이다. 여기서 산출된 `aqi` 는 EPA 공식 발표 AQI 와 일치하지 않는
> **비교용 근사 지표**다. 논문에 쓸 때는 반드시 "시간값/연평균 기반 EPA AQI 근사"로 명시하고,
> 도시 간 절대 비교는 결론의 근거로 삼지 말 것. 엄밀한 비교에는 두 도시 모두
> 동일 평균화 시간의 관측이 필요하다(`collect_timeseries.py` 반복 실행으로 축적 중).

---

## 6. 결측치 처리 규칙

| 상황 | 처리 |
|---|---|
| CSV 의 결측 | **빈 문자열**(`""`). `NaN`·`-999` 같은 센티널을 쓰지 않는다 |
| API 가 `""`, `"-"`, `"N/A"`, 비수치 문자열 반환 | `None` → 빈 문자열 |
| 특정 물질만 결측 | 그 물질만 비우고, 나머지로 `aqi` 를 계산한다(부분 계산 허용) |
| 모든 물질이 결측 | `aqi`, `grade_order` 도 빈 문자열 |
| 농도가 EPA 구간표 범위 밖 | 해당 물질 부분지수를 `None` 처리하고 제외 |
| AirNow 경로 | AirNow 는 **AQI 만** 제공하고 농도를 주지 않는다 → `pm25`…`co` 는 모두 빈칸, `aqi` 만 채움 |
| NYCCAS 경로 | `pm10`, `so2`, `co` 는 원천에 없음 → 항상 빈칸 |
| 서울 경로 | `wind_*`, `temp_c`, `humidity_pct`, `pressure_hpa` 는 대응 실시간 기상 소스를 두지 않아 **항상 빈칸** |
| 네트워크 실패 | 해당 소스만 건너뛰고 나머지를 기록. 스크립트는 **항상 exit 0** |
| `.npz` 라스터 | 건물 내부 셀은 `NaN` |

`.npz`/`json` 산출물은 결측을 `NaN`/`null` 로 표기하므로 CSV 규칙과 다르다.

---

## 7. 데이터 출처 및 라이선스 (재배포 가능 여부)

> 📄 **정본은 저장소 최상위의 [`LICENSE-DATA`](../LICENSE-DATA) 다.**
> 이 절과 충돌하면 `LICENSE-DATA` 를 따른다. 아래는 그 요약이다.
> **각 항목은 2026-08-08 기준으로 원문 조건을 확인했다**(URL 은 `LICENSE-DATA` §6).
> 재배포 시점에 조건이 바뀌었는지 반드시 다시 확인할 것.

### 7.0 산출물별 배포 라이선스 — 결론부터

| 산출물 | OSM 콘텐츠 | **배포 라이선스** |
|---|---|---|
| `out/seoul_gangnam_buildings.csv` | ✅ | **ODbL 1.0 으로만** |
| `out/seoul_gangnam_morphology.csv` (+`.columns.json`) | ✅ | **ODbL 1.0 으로만** |
| `out/cfd_pairs.csv`, `cfd_pairs_fields.npz`, `city_morphology_comparison.json` | ✅ 일부(gangnam 22,707행) | **ODbL 1.0 으로만** (파일 전체) |
| `web/data/seoul_gangnam/buildings.json`, `web/data/buildings.json`(레거시) | ✅ | **ODbL 1.0 으로만** |
| `out/nyc_bronx_buildings.csv`, `out/nyc_bronx_morphology.csv` (+`.columns.json`) | ❌ | **CC BY 4.0** 권고 |
| `out/timeseries/*.csv` | ❌ | **CC BY 4.0** 권고 |
| `web/data/*/{districts,terrain}.json` | ❌ | **CC BY 4.0** 권고 |
| **`web/data/satellite.jpg`, `web/data/*/satellite.jpg` (3개)** | — | **❌ 재배포 불가** |

> **이전 판의 두 가지 오류를 정정한다.**
> ① ODbL 적용 대상을 `buildings.json` 으로만 한정했으나, 실제 재배포 대상은
>   **`seoul_gangnam_buildings.csv` / `seoul_gangnam_morphology.csv`** 도 포함한다.
>   이들은 OSM 콘텐츠를 새 DB 구조로 재구성한 **Derivative Database** 이므로
>   ODbL 의 share-alike 가 그대로 걸린다. **CC BY 4.0 은 ODbL 호환 라이선스가 아니므로
>   서울 산출물에 CC BY 4.0 을 붙이면 위반이다.**
> ② "CC BY 4.0 권고"는 **브롱크스 전용 산출물과 timeseries 에만** 적용된다.
>   `cfd_pairs.csv` 처럼 두 사이트가 한 파일에 섞이면 파일 전체가 ODbL 이 된다
>   (ODbL 은 파생 DB 단위로 작동해 행 단위 분할이 성립하지 않는다).

**ODbL 이 부과하는 3대 의무** — ⓐ 출처표시 + 라이선스 사본 동봉,
ⓑ **share-alike**(파생 DB 는 ODbL·후속판·호환 라이선스로만 공개),
ⓒ **keep-open**(수령자에게 완전한 파생 DB 또는 변경 내역 전부를 제공).
본 저장소는 `dataset/out/seoul_gangnam_*.csv` 전체와 변환 코드
(`fetch_data.py`, `dataset/build_morphology.py`)를 함께 배포해 ⓒ를 만족한다.

**논문 본문·그림은 Produced Work** 이므로 share-alike 대상이 아니다(출처표시만 하면 된다).
**CSV/JSON 파일 자체를 배포할 때만** ODbL 이 걸린다.

### 7.0.1 원천별 조건

| 출처 | 사용 데이터 | 라이선스 | **재배포 가능?** | 필수 표기 |
|---|---|---|---|---|
| **OpenStreetMap** (Overpass API) | 서울 건물 footprint·높이·용도 | **ODbL 1.0** (Open Database License) | ✅ 가능. 단 **share-alike**: 이 DB에서 파생된 DB를 배포하면 동일 ODbL 로 공개해야 한다 | `© OpenStreetMap contributors` (ODbL 링크 포함) |
| **NYC Open Data** (`data.cityofnewyork.us`) | Building Footprints (`5zhs-2jue`), Community Districts (`5crt-au7u`), NYCCAS 대기질 (`c3uy-2p5r`) | NYC.gov Terms of Use / NYC Open Data Policy — **별도 라이선스·이용료 없이 공개**, 사실상 퍼블릭 도메인에 준함 | ✅ 가능 | 재게시 시 **출처·버전·수정 내역을 명시**할 것을 시가 요구. "AS IS" 무보증 |
| **서울 열린데이터광장** (`data.seoul.go.kr`, OA-1200 실시간 자치구별 대기환경 현황) | 서울 25개 자치구 대기질 | **공공누리 제1유형 (출처표시)** — 상업적 이용 및 변형·2차저작물 작성 **모두 허용**. 온라인 이용 시 **출처 웹사이트 하이퍼링크 제공 의무**, 공공기관 후원·특수관계 오인 표시 금지 | ✅ 가능 | `출처: 서울열린데이터광장` + https://data.seoul.go.kr 링크 |
| **southkorea/seoul-maps** (GitHub) | 서울 25개 자치구 경계 폴리곤 (`districts.json`) | **Apache License 2.0** — 라이선스 사본·고지 유지, 변경 파일 표시. ⚠ 최상위 README 가 "OSM 과 동일 계열"이라 적었던 것은 **오기**이며 ODbL 이 아니다 | ✅ 가능 | `southkorea/seoul-maps, Apache License 2.0` |
| **NOAA / NWS** (`api.weather.gov`) | KLGA 실황 기상 | **퍼블릭 도메인** — *"may be used without charge for any lawful purpose"*. 단 ⓐ 소유권 주장 ⓑ NWS 승인 암시 ⓒ 변형본을 공식 자료로 제시 금지. 17 U.S.C. §403 에 따라 저작권 비대상임을 고지. 인증키 불필요, User-Agent 헤더 필수 | ✅ 제약 사실상 없음 | `Data: NOAA/National Weather Service` |
| **AWS Terrain Tiles** (`elevation-tiles-prod`, Terrarium) | 지형 DEM → `terrain.json`, 건물 `base_elev_m` | Registry of Open Data on AWS. 원천은 USGS **3DEP/SRTM/GMTED2010 = 퍼블릭 도메인**이나 Tilezen 문서상 **재배포·재판매·발표·출판 시 attribution 필수** | ✅ 가능(출처표시 조건) | `United States 3DEP (formerly NED) and global GMTED2010 and SRTM terrain data courtesy of the U.S. Geological Survey.` |
| **Esri World Imagery** (`server.arcgisonline.com/.../World_Imagery`) | 위성 텍스처 `satellite.jpg` ×3 | Esri Web Site and Service Terms of Use — 서비스는 *"solely for your own internal purposes, or for your own noncommercial external purposes"* 다운로드·열람·복사·인쇄만 허용되고 *"may not be reproduced or transmitted for commercial purposes"*. 오프라인 내보내기는 별도 **World Imagery (for Export)** 레이어의 용도이며 그 타일도 ArcGIS 생태계 내 사용을 전제한다 | ❌ **재배포 불가** | `Source: Esri, Maxar, Earthstar Geographics, and the GIS User Community` |
| **AirNow** (선택 경로) | 실시간 AQI | US EPA. API 키 필요, 이용약관상 **AirNow 출처 표기 및 데이터 변조 금지** | ⚠️ 조건부 — 약관 확인 후 | `Source: AirNow.gov (US EPA)` |
| **OpenAQ v3** (선택 경로) | 실시간 관측 | 데이터는 **CC BY 4.0** 계열이나 **원 출처별 라이선스를 따른다**. API 키(`X-API-Key`) **필수** | ⚠️ 조건부 — 관측소별 라이선스 확인 | `Data from OpenAQ` + 원 관측기관 |

### 7.1 공개 시 반드시 지킬 것 (학생 연구 배포 체크리스트)

1. **부록 패키지는 반드시 저장소 최상위의 `./make_appendix.sh` 로 만든다.**

   ```bash
   ./make_appendix.sh                 # → dist/city3DMap_appendix_<날짜>.zip
   ./make_appendix.sh --self-test     # 동작 확인만 하고 임시 zip 삭제
   ```

   이 스크립트는 ⓐ `satellite.jpg` 를 **물리적으로 제외**하고,
   ⓑ `LICENSE-DATA` 와 자동 생성한 `ATTRIBUTION.txt` 를 동봉하며,
   ⓒ **생성된 zip 을 다시 열어 금지 파일이 없음을 검증**한다.
   하나라도 들어 있으면 zip 을 삭제하고 **종료코드 1** 로 실패한다.

   > ⚠ **이전 판은 "`.gitignore` 에 넣으라"고 지시했으나 이 저장소는 git 저장소가 아니다.**
   > `.gitignore` 로는 아무것도 막을 수 없고, 실제로 `satellite.jpg` 3개가
   > (`web/data/`, `web/data/seoul_gangnam/`, `web/data/nyc_bronx/`) 그대로 남아 있어
   > 폴더째 압축하면 함께 배포된다. **통제 지점은 패키징 스크립트뿐이다.**
   > 논문 그림에 스크린샷으로 넣는 것은 Produced Work 이므로 출처 명기 시 별개로 허용된다.

2. **서울 산출물에는 `LICENSE-DATA` 와 ODbL 고지를 반드시 동봉한다.**
   대상은 `buildings.json` 만이 아니라 **`seoul_gangnam_buildings.csv`,
   `seoul_gangnam_morphology.csv`, `cfd_pairs.csv`, `city_morphology_comparison.json`** 을
   모두 포함한다(§7.0). 이 파일들에 CC BY 4.0 을 붙이지 말 것.
3. NYC 데이터는 **수집 일자·리소스 ID(`5zhs-2jue` 등)·수정 내역을 함께 기록**한다
   (시가 재게시자에게 *"the source, version, and modifications"* 명시를 요구할 수 있다).
   `ATTRIBUTION.txt` 에 이미 들어 있다.
4. 서울 데이터에는 `출처: 서울열린데이터광장` 과 **원 사이트 하이퍼링크**를 함께 넣는다
   (공공누리 제1유형의 온라인 이용 조건).
5. `out/timeseries/*.csv`, `out/nyc_bronx_*.csv` 등 **OSM 콘텐츠가 없는 가공물**은
   **CC BY 4.0** 으로 배포할 것을 권장한다. 단 위 원천별 조건이 상위에 적용된다.
6. **품질 고지를 제거하지 말 것.** 강남 높이 73.51% 대체값(§8.1)과
   진단모델 h0 편향(§8.2)은 라이선스와 별개로 재배포 시 함께 전달해야 한다.

---

## 8. 알려진 한계 · 주의 (반드시 읽을 것)

> 아래 §8.1 ~ §8.5 는 **입력 데이터의 대규모 임퓨테이션과 모델의 구조적 편향**에 관한 것이다.
> 계산 오류가 아니라 **데이터·모델의 성질**이며, 모르고 쓰면 결론이 뒤집힌다.
> 전부 **기계가 읽을 수 있는 형태**로도 노출돼 있다 —
> `<site>_morphology.columns.json` 의 `height_source_counts` · `degenerate_columns` ·
> `inactive_params` · `biased_params` · `air_measured_at` · `caveats`,
> `<site>_buildings.csv` 의 `height_source` · `height_imputed`.

---

### 🚨 8.1 [CRITICAL] 강남 건물 높이의 73.5% 는 실측이 아니라 상수 대체값이다

> **`seoul_gangnam_buildings.csv` 4,572행 중 3,361행(73.51%)의 `height_m` 은
> 관측값이 아니라 9.90 m 라는 하나의 상수다.**
>
> OSM 에 `height` 태그도 `building:levels` 태그도 없을 때
> `fetch_data.py` 의 `DEFAULT_LEVELS(3) × METERS_PER_LEVEL(3.3) = 9.9 m` 가 채워진다.
> 원천 `web/data/seoul_gangnam/buildings.json` 에서도 `height==9.9` 인 3,399동 중
> **3,392동(99.8%)이 `building:levels` 공란**임을 확인했다.
>
> `height_m` 이 정확히 9.90 m 인 행은 **3,368행(73.67%)** 이고,
> 그중 7행은 `levels='3'` 이 명시돼 있어 `osm_levels` 로 분류된다.
> 따라서 순수 폴백은 **3,361행(73.51%)** 이다. 두 수치를 구분해 인용하라.

**그 결과 강남 높이 분포는 통계적으로 퇴화해 있다.**

| 지표 | seoul_gangnam | nyc_bronx |
|---|---:|---:|
| 건물 수 | 4,572 | 9,239 |
| **고유 높이값 개수** | **169** | **1,370** |
| p5 = p25 = p50 | **전부 9.90 m** | 8.53 m (p50) |
| 평균 | 19.63 m | 8.67 m |
| p95 / 최대 | 69.00 / 204.00 m | 14.80 / 63.94 m |
| 면적가중 평균 | 31.11 m | 12.72 m |
| **실측(`measured`) 비율** | **0.00%** | **99.69%** |
| 상수 대체(`default_fallback`) | **73.51%** | 0.31% |

**두 도시 높이의 출처가 근본적으로 다르다.**

- **브롱크스** = NYC Building Footprints 의 `height_roof` → **사진측량(photogrammetry) 실측**.
  ⚠ **LiDAR 가 아니다.** 같은 NYC 데이터셋에서 LiDAR 유래인 것은 `ground_elevation`
  (본 CSV 의 `base_elev_m` 계열)이다. 논문에 "브롱크스 높이 = LiDAR 실측"이라 쓰면 오류다.
  단, `sources_nyc.py` 도 `height_roof ≤ 0.5 m` 인 29동(0.31%)에 **같은 9.9 m 폴백**을 쓴다.
- **강남** = OSM 태그. 그나마 태그가 있는 것도 `osm_height` 984동(21.52%, 신고값) +
  `osm_levels` 227동(4.97%, 층수×3.3 m **환산 추정**)뿐이다.
  **강남에는 실측 높이가 단 한 동도 없다.**

#### 두 도시 높이를 비교할 때의 올바른 / 잘못된 사용법

| | ❌ 하지 말 것 | ✅ 대신 이렇게 |
|---|---|---|
| 중앙값 | "강남 9.90 m vs 브롱크스 8.53 m → 두 도시 높이가 비슷하다" — **무의미하다.** 강남 중앙값은 대체 상수 그 자체다 | 강남 중앙값은 **인용하지 않는다.** 굳이 쓰려면 `height_imputed==0` 필터 후 (n=1,211, 중앙값 **43.00 m**) 임을 명시하되, 이는 "태그가 달린 건물"이라는 **선택편향 표본**임을 함께 밝힌다 |
| p25·최빈값·분산 | 강남 p5/p25/p50 비교, 높이 히스토그램 대조 | 사용 금지. 169개 고유값의 계단형 분포다 |
| 대표 높이 | "강남은 저층 도시다" | **정반대로 오해하게 만드는 서술이다.** 강남의 실제 저층 비율은 알 수 없다 |
| 상위 분포 | — | **p95(69.00 vs 14.80 m), 최대(204.00 vs 63.94 m), 면적가중 평균(31.11 vs 12.72 m)** 은 태그가 달린 상위 26%가 지배하므로 상대적으로 견고하다. "강남이 브롱크스보다 고층 건물을 훨씬 많이 갖는다"는 **이 지표들로만** 주장하라 |
| 파생 지표 | λ_f, z0, `s_*`, `ventilation_index` 를 강남 절대값으로 해석 | 이들은 **전부 높이의 함수**라 대체값이 그대로 전파된다. 도시 간 절대 비교 대신 **사이트 내부 상대 패턴**으로 해석하고, 민감도 분석(`height_imputed` 로 층화)을 함께 보고하라 |
| 회귀·ML | `height_m` 을 그대로 타깃/피처로 사용 | `height_source` 를 **범주형 공변량으로 반드시 포함**하거나, 강남을 학습에서 제외하고 **도메인 이동(domain shift) 검증용**으로만 쓴다 |

**한 줄 요약** — 이 데이터셋의 "두 도시 높이 대비"는 사실상
**`실측(99.7%)` vs `상수 대체(73.5%)`** 의 대비다.
논문에서 높이를 비교할 때는 이 문장을 각주로 반드시 달아야 한다.

---

### ⚠️ 8.2 [MAJOR] 진단모델이 저층 도시에 구조적으로 유리하게 편향돼 있다 (`h0 = 110 m`)

후류 감속항의 강도가 `min(1, Δh/h0)`, **`h0 = 110 m`** 로 정규화돼 있다.
옥상고가 10 m 안팎인 도시에서는 `Δh/h0 ≈ 0.09` 라 **감속이 사실상 소멸한다.**

**아래 표의 값은 v0.3(exact) 기준이고, 괄호는 v0.2(bilinear) 다.**
전체 3판(v0.2 / 중간단계 nearest / v0.3) 대조는 `out/sampler_comparison.json` 과
`out/summary_morphology.md` §5 에 있다.

| 실측 (8방위 평균, 2 m 슬라이스) | seoul_gangnam | nyc_bronx |
|---|---:|---:|
| `s_mean_h2` 중앙값 | 1.0508 (1.0893) | **1.2906** (1.2437) |
| **사이트 평균 `ventilation_index`** | 1.0829 (1.1149) | **1.2801** (1.2185) |
| ⇒ `Δh/h0` (감속항 포화도) | ≈ 0.3 | **≈ 0.1** |
| `lambda_p` 중앙값 (건물 포함 셀) | 0.2080 | **0.2672** |
| `h_mean` 중앙값 | 23.10 m | **8.34 m** |

즉 모델은 **더 고밀하고 더 저층인 브롱크스가 환기가 더 좋다**고 출력한다.
**v0.3 에서 이 격차는 오히려 벌어졌다**(1.2185 > 1.1149 → 1.2801 > 1.0829).

#### 🔴 λ_p – `ventilation_index` 상관의 부호가 물리와 반대다

| | 676셀 전수 | `n_buildings > 0` 셀만 |
|---|---:|---:|
| seoul_gangnam | **+0.599** (v0.2 +0.686) | +0.591 (+0.666) |
| nyc_bronx | **+0.777** (v0.2 +0.866) | +0.690 (+0.817) |

**"평면점유율이 높을수록 환기가 좋다"는 관계는 실재가 아니라 모델 인공물이다.**
`h0` 이 사이트의 특성높이에 맞지 않는 것이 원인이다.

> **v0.3 에서 이 결함의 원인이 확정됐다.** 부호 역전이 샘플링 인공물일 가능성이 있었으므로
> 직접 검사했다 — **아니었다.** 차폐질의를 해석적으로 정확히 풀어도 부호는 그대로 양이고
> 완화폭은 강남 −0.088 · 브롱크스 −0.089 에 그친다(중간 단계 nearest 에서도 결론 동일).
> 브롱크스의 첫 차폐 `Δh` 가 10 m 안팎이라 `Δh/h0 ≈ 0.1` 이기 때문이다.
> **책임은 샘플링이 아니라 `h0` 정규화에 있다.** 슬라이스별로 보면 부호 문제는 보행자
> 높이에서 가장 심하고 위로 갈수록 사라진다(강남 2 m **+0.598** / 10 m +0.384 / 40 m +0.084 /
> 90 m −0.094; 브롱크스 2 m **+0.777** / 10 m +0.641 / 40 m +0.127 / 90 m 정의 안 됨).

> **⚠ `h0` 재보정은 아직 처방이 없다 — 목적함수부터 다시 세워야 한다.**
> 직전 라운드가 제안한 `h0 = 1.80·Δh̄` 는 **기각됐다.** Pearson r 기준으로는 정규화를 아예
> 끄는 쪽(`h0 → 0`, 자유파라미터 0개)이 16창 중 13창에서 더 낫고, 기준장 유효창 6개에서는
> 전부 최적이다. 그런데 `h0 → 0` 은 전역 과감속을 일으켜 RMSE·FAC2·bias·방향일치·감속
> precision 등 **9지표 중 7개에서 최악**이 된다.
> 근본 원인은 **`h0` 이 진폭 파라미터인데 Pearson r 이 아핀 변환에 불변이라 진폭 오류를
> 벌하지 않는다**는 것이다. 즉 "r 을 최대화하는 h0" 이라는 선택 기준 자체가 잘못됐다.
> 현재는 `h0 = 110 m` 를 **미해결 상태로 유지**하며, 재보정은 RMSE·FAC2·bias 를 포함한
> 복합 목적함수로 수행해야 한다. 근거는 논문 확장 초안 4.8.5 (가), 표 4-18b·4-18c.

> **이 데이터셋을 ML 학습에 쓰는 사람에게 (필독)**
> - `ventilation_index` / `stagnation_potential` / `s_*` 를 **정답 레이블로 쓰지 말 것.**
>   이들은 CFD 가 아니라 **진단모델의 출력**이며, 위 편향이 그대로 각인된다.
>   여기서 학습한 모델은 "밀도가 높을수록 환기가 좋다"는 **틀린 물리를 학습한다.**
> - 정답이 필요하면 `out/cfd_pairs.csv` 의 **`s_cfd`** 를 써라. `s_diag` 는 베이스라인이다.
> - 두 사이트를 합쳐 학습하면 **h0 편향이 사이트 라벨과 교락(confounded)** 된다
>   (브롱크스=저층=편향 큼). 사이트별 층화 검증이 필수다.
> - 형태 변수(λ_p, λ_f, h_*, z0/zd)는 진단모델을 거치지 않으므로 이 편향에서 자유롭다.
>   다만 강남 높이 계열은 §8.1 의 영향을 받는다.

---

### ⚠️ 8.3 [MINOR] `ventilation_index` 는 진단모델 4개 항 중 1개가 꺼진 채 계산된다

옥상 가속항 `a_rf` 의 적용 조건은 `build_morphology.py:154` 의
`(here > 6) & (here <= slice_h + 4)` 인데, `slice_h = 2` 이면 `6 < here <= 6` 이라
**공집합**이다.

- 실측: 2 m 슬라이스 roof 항 **mean = 0.000000, `>0` 셀 0.00%** (두 사이트 각 422,500 라스터셀).
  **v0.3 재측정에서도 동일**하다(`mean = 0.00000000`, `>0` 셀 0.0000%) — 조건이 공집합인 것은
  샘플러가 아니라 부등식 자체의 문제이기 때문이다.
- 10 m 슬라이스에서는 정상 작동한다(`>0` 셀 v0.3 기준 강남 11.7%, 브롱크스 13.0%;
  v0.2 는 10.5% / 12.1%).
- `ventilation_index` / `stagnation_potential` 은 **2 m 슬라이스로만 정의**되므로
  **항상 3개 항으로만 계산된다.**

기계가독 표시는 `columns.json` 의 `inactive_params.a_rf`.
`s_*_h10_*` / `s_*_h40_*` 계열에는 이 문제가 없다.

---

### ⚠️ 8.4 [MAJOR] 브롱크스 `h90` 슬라이스 32열은 전 행 상수다 (퇴화)

차단 판정 임계가 `slice_h + 4 m` 이므로, 도메인에 그보다 높은 건물이 없으면
감속·가속이 **전혀 발생하지 않는다.**

- 브롱크스 최고 건물 **63.94 m < 94 m** → `s_mean/s_std/s_min/s_max × h90 × 8방위`
  = **32열이 676행 모두 1.0 / 0.0** (분산 0).
- `h40` 도 브롱크스는 `s_mean` 이 정확히 1.0 인 **셀·방위 조합의 64.2%(v0.2 65.6%)** 다
  (강남은 17.9%, v0.2 17.0%).

> **v0.3 에서 퇴화 목록은 바뀌지 않았다** — 집합이 v0.2 와 완전히 동일하다
> (강남 셀 5개 · 브롱크스 셀 36개, 추가·삭제 0). 원인이 샘플러가 아니라
> **도메인 최고 건물높이**이기 때문이며, 어떤 샘플러를 써도 차폐 대상 자체가 없다.
> `s_mean` 이 정확히 1.0 인 셀·방위 조합 비율(5,408 중, v0.2 → **v0.3**):
> 강남 h2 0.2% → **0.2%** · h10 0.9% → **0.8%** · h40 17.0% → **17.9%** · h90 65.9% → **64.8%**,
> 브롱크스 h2 7.9% → **7.7%** · h10 12.8% → **13.0%** · h40 65.6% → **64.2%** ·
> h90 100.0% → **100.0%**(전열 상수).

**분산 0 인 컬럼을 회귀·PCA·상관에 넣으면 안 된다.**
사이트별 실제 상수 컬럼 목록은 `columns.json` 의 `degenerate_columns` 에
생성 시점 **전수 분산검사**로 자동 기록된다(하드코딩 아님).

| | 셀 CSV 상수 컬럼 | 건물 CSV 상수 컬럼 |
|---|---|---|
| seoul_gangnam | **5개** — `site`, `no2`, `air_measure`, `air_observed_at`, `air_source` | 2개 — `site`, `year_built` |
| nyc_bronx | **36개** — 위 4개 + **`s_*_h90_*` 32개** | 1개 — `site` |

권장 전처리:

```python
import json
meta = json.load(open("dataset/out/nyc_bronx_morphology.columns.json"))
drop = set(meta["degenerate_columns"])        # 36개
X = df.drop(columns=[c for c in drop if c in df.columns])
```

---

### ⚠️ 8.5 [MAJOR] 대기질은 단일 시점 스냅샷이며, 생성일과 무관하다

`aqi` / `pm25` / `no2` / `o3` 는 CSV 생성일(2026-08-08)의 값이 **아니다.**

| 사이트 | `air_observed_at` | `air_measure` | 의미 |
|---|---|---|---|
| seoul_gangnam | `202606241900` | `realtime` | **2026-06-24 19:00 단일 실시간 관측** — CSV 생성 시점 기준 6주 이상 묵은 값 |
| nyc_bronx | `2024` | `annual_mean` | NYCCAS **2024 연평균** |

- 이전 판(177열)에는 **관측시각 컬럼이 없어** 이 사실을 알 방법이 없었다.
  v0.2 에서 **`air_observed_at`, `air_source`** 를 추가해 드러냈다(§3.1).
- 이 컬럼이 `out/timeseries/<site>.csv` 와 조인할 **시간 키**다.
- **시계열 해석에 쓰지 말 것.** 시간축이 필요하면 `collect_timeseries.py` 로 누적한
  timeseries CSV 를 써라.
- 서울(1시간 실측)과 뉴욕(연평균)은 평균화 시간이 달라 AQI 편향 방향이 반대다(§5 경고 참조).

---

### ⚠️ 8.6 [MINOR] 사이트별로 사실상 못 쓰는 컬럼이 있다

| 컬럼 | seoul_gangnam | nyc_bronx |
|---|---|---|
| `no2` (셀 CSV) | **676행 전부 `8` ppb** — 강남구·서초구의 실시간 NO₂ 가 우연히 같은 값이었다. **변수로 사용 불가** | 13.95 ~ 15.35 ppb, 4개 CD 계단형 |
| `year_built` (건물 CSV) | **4,572행 100% 결측** — OSM 수집 시 준공연도 태그를 가져오지 않았다. **건축연한을 도시 간 비교 변수로 쓸 수 없다** | 결측 158/9,239 = 1.71%, 범위 1800~2026 |
| `site` | 파일이 사이트별로 분리돼 있어 전 행 상수 | 동일 |

대기질 컬럼 전반: 한 사이트에 들어오는 행정단위가 매우 적어
(**강남 2개 자치구, 브롱크스 4개 CD**) `aqi`/`pm25`/`no2`/`o3` 는 사실상 계단형 상수다.
**셀 단위 회귀의 설명변수로 쓸 수 없다.**
브롱크스는 676셀 중 **131셀(19.4%)** 이 대기질 결측인데, 도메인 북서쪽 Bronx Park
(동물원·식물원)가 공원 전용 유사 CD(`boro_cd 226` 등)라 수집 대상 `201~212` 에서
빠지기 때문이다(해당 셀 λ_p 평균 0.037, 65셀은 건물 0동 — 실제 공원이 맞다).

---

### ⚠️ 8.7 격자·모델의 일반 한계

1. **z0/zd 는 Macdonald(1998) 를 100 m 셀에 적용한 값**이다. 원식은 균질한 근린 규모
   (수백 m~1 km) 배열을 전제하므로, 고층 1동이 지배하는 셀에서 z0 가 수십 m 로
   과대 산출될 수 있다. 근린 해석 시 여러 셀을 평균하라.
2. **도메인 최외곽 셀은 풍상 fetch 가 인위적으로 열려 있다**(반경 밖 건물이 원자료에 없음).
   엄밀한 분석에서는 최외곽 1~2 링 제외를 권장한다.
3. **λ_f 는 1 을 초과할 수 있다**(라스터 벽면법). 고층 밀집 셀에서 정상이다.
4. **셀 전체가 건물이면 `s_*` 는 결측**이다(건물 외부 라스터가 없음).
5. **CFD 는 2D** 다. 3차원 와류·연직 혼합을 재현하지 못하므로 `s_cfd` 는 "정답"이 아니라
   **동일 조건에서의 참조해**다. CFD 검증 결과(v0.3, 괄호는 v0.2/게재값):
   협곡형 **r=0.787**(0.761), 단일건물 **0.373**(0.332), 정렬배열 **0.295**(0.242),
   엇갈림배열 **0.266**(0.200). 기준장이 유효한 검증형상 4종은 v0.3 에서 전부 개선됐지만
   **밀집·엇갈림 배열의 절대 신뢰도는 여전히 낮다**(r < 0.3).
   ⚠ 실도시 크롭의 r 은 기준장 막힘률 λ 가 커서(강남 bbox 0.629) **기준장 무효 구간**이므로
   모델 평가 근거로 쓰지 말 것. 근거: `dataset/out/summary_v3.md`.
6. **투영은 국소 평면 근사**다(반경 1.3 km 에서는 무시 가능).
7. **대기질 관측 단위가 형태 격자보다 훨씬 크다.** 자치구·CD 단위 농도를 100 m 셀
   풍속비와 직접 결합하면 **생태학적 오류(ecological fallacy)** 위험이 있다.
   §1.1 시나리오 5는 이 점을 명시하고 해석해야 한다.

---

### ⚠️ 8.8 시계열 수집기의 한계

1. **뉴욕 대기질은 기본 경로에서 연평균이다.** `AIRNOW_API_KEY` 또는 `OPENAQ_API_KEY` 가
   없으면 NYCCAS(`measure="annual_mean"`)로 기록되며, **시간 해상도가 전혀 없다.**
   이 행들은 연 1회만 추가되므로, 뉴욕의 기상–대기질 시차상관 분석은
   실시간 키를 확보한 뒤에야 가능하다. 그전까지 뉴욕 CSV 에서 시간축을 갖는 것은 기상 행뿐이다.
2. **서울은 키가 없으면 5개 자치구만 실시간으로 쌓인다.** `sample` 키는 1회 5건 제한이 있다.
   25개 전 자치구를 시계열로 얻으려면 `SEOUL_API_KEY` 발급이 필요하다.
   완전 오프라인일 때는 로컬 스냅샷(`source="local_snapshot"`, 고정 시각)이 **1회만** 기록된다.
3. **AQI 는 시간값에 24시간/8시간 기준 구간표를 적용한 근사**다(§5 경고 참조).
4. **서울에는 대응 실시간 기상 소스를 두지 않았다.** 기상–대기질 상관 분석은 현재
   뉴욕에서만 가능하다. (기상청 API 를 추가하면 해소 가능하나 본 버전 범위 밖)
5. **AirNow 경로는 농도를 제공하지 않는다** — AQI 만 기록되어 물질별 분석이 불가능하다.
6. 무인증 공개 API 는 **throttle 될 수 있다.** 수집기는 재시도·백오프를 하지만 특정 시각의
   결측이 발생할 수 있으므로, 시계열에 **불규칙한 구멍이 생기는 것을 전제로 분석**할 것.

---

### 8.9 결함 요약표 (심사 대비 한 장)

| # | 결함 | 심각도 | 핵심 수치 | 기계가독 표시 |
|---|---|---|---|---|
| 8.1 | 강남 높이 상수 임퓨테이션 | **CRITICAL** | 3,361/4,572 = **73.51%** (`==9.90 m` 는 73.67%) | `height_source`, `height_imputed`, `height_source_counts` |
| 8.2 | 진단모델 `h0=110 m` 저층 편향 | MAJOR | corr(λp, vent) **+0.599 / +0.777** (v0.2 +0.686 / +0.866 — 부호 반대) | `biased_params.h0` |
| **8.10** | **샘플러 결함(해소됨) — v0.2 풍속 컬럼은 미수렴값** | **MAJOR** | 값 변경 컬럼 **130 / 98 (of 179)**, Pearson r 이산화 변동폭 0.254 → **0.039** | `model.height_sampler`, `sampler_change_v3` |
| 8.4 | 브롱크스 h90 32열 퇴화 | MAJOR | 63.94 m < 94 m, 676행 전부 1.0/0.0 | `degenerate_columns` |
| 8.5 | 대기질 관측시각 부재(해소됨) | MAJOR | 서울 `202606241900`, 뉴욕 `2024` | `air_observed_at`, `air_measured_at` |
| 8.3 | `a_rf` 2 m 슬라이스 무효 | MINOR | mean=0.000000, `>0` 셀 0.00% | `inactive_params.a_rf` |
| 8.6 | 사이트별 결측·상수 컬럼 | MINOR | 강남 `no2` 전부 8, `year_built` 100% 결측 | `degenerate_columns(_buildings)` |
| 7.1 | Esri 위성 타일 재배포 위험 | MAJOR | `satellite.jpg` **3개** 존재 | `make_appendix.sh` 가 제외·검증 |
| 7.0 | ODbL share-alike 미적용(해소됨) | MAJOR | 서울 CSV 2종 + 혼합 파일 3종 | `LICENSE-DATA` |
| §2 | 최대 산출물 README 누락(해소됨) | MAJOR | 4 CSV + 2 columns.json + 요약 | §2 디렉터리 트리 |

---

### 🆕 8.10 [MAJOR·해소됨] 진단모델 높이격자 샘플러 정정 — **v0.2 의 풍속 컬럼을 그대로 쓰지 말 것**

> **v0.2 이하로 배포된 `<site>_morphology.csv` 의 U/U₀ 계열 값은
> 이산화 스텝에 좌우되는 미수렴값이었다. v0.3 에서 정정했다.**

#### 무엇이 잘못돼 있었나

건물 옥상고 격자 `H` 는 건물 발자국을 라스터에 채운 **계단형(piecewise-constant)** 장이다.
건물 벽은 수직 계단이지 경사면이 아니다. 그런데 진단모델의 레이마칭이 이 `H` 를
**이중선형(bilinear)으로 보간**해 읽고 있었고, 그러면 모든 건물 경계에
**폭 dx(= 4 m)의 인공 램프**가 생긴다.

차폐 판정 `h > slice_h + 4` 가 램프 위에서 걸리면 읽힌 `h` 가 진짜 옥상고가 아니라
**램프 중간값**이 되고, `Δh` → `L_w = k_w·Δh` → `Shelter` 가 연쇄적으로 붕괴한다.
결정적으로 이 결함은 **마칭 간격에 따라 숨는다** — `d_step`(14 m) ≫ `dx` 면 램프를 건너뛰지만
`d_step ≲ dx` 면 반드시 걸린다. 즉 **결과가 이산화 설정에 좌우되는 미수렴 상태**였다.

#### 어떻게 고쳤나 — 최근접이 아니라 **해석적 광선추적**

가장 단순한 수선은 최근접(계단형) 점샘플이다. 그러면 `Δh` 는 정확해진다. 그러나 차폐 판정에는
값 `h` 뿐 아니라 **거리 `d`** 도 들어가고(`Shelter = max(0,(L_w−d)/L_w)`), 최근접은 `d` 를
여전히 마칭 스텝의 배수로 양자화한다. 그래서 스텝 축 변동폭이 0 이 되지 않고, 표본점이 셀
경계에 정확히 착지하는 조합에서는 `floor()` 타이브레이크가 부동소수점 오차에 좌우된다.

v0.3 은 **격자순회(Amanatides–Woo DDA)** 로 광선이 지나는 셀을 빠짐없이 방문한다.
첫 차폐셀의 **참 옥상고**와 그 **벽면까지의 정확한 거리**를 함께 얻으므로,
`d_step`·`lat_step` 이 **모델 정의에서 사라진다**. 스텝 축 변동폭은 "작다"가 아니라
**구조적으로 정확히 0** 이다. 대조용으로 중간 단계도 남겨 두었다:

| `--sampler` | 판 | `Δh` | 거리 `d` | 스텝 파라미터 |
|---|---|---|---|---|
| `bilinear` | v0.2 | 틀림(램프 중간값) | 스텝 배수 | `d_step`·`lat_step` |
| `nearest` | 중간단계 | 정확 | 스텝 배수 | `d_step`·`lat_step` |
| **`exact`(기본)** | **v0.3** | **정확** | **정확(벽면까지)** | **없음** |

검증형상 전반의 수렴성 증거는 `dataset/out/summary_v3.md` 에 있다
(Pearson r 스텝 변동폭 최악 v0.2 **0.254** → 최근접 **0.039** → **exact 0**, 16 창 전부).
⚠ **수렴하는 것은 스텝 축뿐이다.** 라스터 해상도 `dx` 축은 v0.3 에서도 수렴하지 않으며,
오히려 지배적 이산화 오차원이 됐다(`summary_v3.md` §4).

#### 무엇이 바뀌었나 (컬럼 전수)

| 사이트 | 값이 바뀐 컬럼 | 내역 | 불변 |
|---|---:|---|---|
| 강남 | **130 / 179** | `s_mean`/`s_std`/`s_min`/`s_max` × 4슬라이스 × 8방위 = 128 + `ventilation_index` + `stagnation_potential` | 나머지 49열 **바이트 동일** |
| 브롱크스 | **98 / 179** | 위와 같되 h90 32열은 퇴화 상수라 불변 → 96 + 2 | 나머지 81열 **바이트 동일** |
| 양 사이트 `_buildings.csv` | **0 / 18** | 풍속장을 쓰지 않음 | **md5 완전 동일** |

형태 지표(`lambda_p`/`h_*`/`lambda_f`/`z0`/`zd`)·지형(`terrain_elev_*`)·대기질 컬럼은
최대차 **0.0** 으로 확인했다. **`terrain_elev_*` 는 지형이 연속면이므로 여전히 bilinear**
샘플링을 쓴다 — 이번 변경은 **건물 높이격자에만** 적용된다.

**`ventilation_index` 분포 변화** (v0.2 → **v0.3**):

| 통계 | 강남 | 브롱크스 |
|---|---|---|
| 평균 | 1.1149 → **1.0829** (−0.0321) | 1.2185 → **1.2801** (+0.0616) |
| 중앙값 | 1.0893 → **1.0508** | 1.2437 → **1.2906** |
| 표준편차 | 0.1955 → **0.2791** (+42.8%) | 0.1424 → **0.1927** |
| 최솟값 | 0.6289 → **0.3080** | 0.9816 → **0.9454** |

**분산이 크게 늘어난다.** 램프가 후류를 일률적으로 깎아 장을 평탄화하고 있었기 때문이다.
슬라이스별 셀별 최대 \|Δ\| 는 **2 m 에서 가장 크다**(강남 h2 0.387 / h10 0.349 / h40 0.292 /
h90 0.197, 브롱크스 h2 0.239 / h10 0.135 / h40 0.073 / h90 0.000) — 차단 임계 `slice_h + 4` 가
낮을수록 차폐 대상 건물이 많아 램프에 걸릴 기회도 많다. 브롱크스 h90 이 정확히 0 인 것은
그 슬라이스가 퇴화(도메인 최고 63.94 m < 94 m)라 애초에 차폐가 없기 때문이다(§8.7).

#### 정정이 옳다는 증거 (계약 테스트)

1. **두 독립 구현의 교차검증.** exact 코어는 서로 다른 두 방식으로 구현됐다 —
   `dataset/model_v3.py` 의 셀별 DDA 와 `dataset/build_morphology.py` 의 `ray_sequence`
   (균일격자에서는 모든 셀의 광선이 서로의 평행이동이므로 **변위수열 하나**로 환원된다).
   검증형상 4종 × 슬라이스 2조건 × 풍향 10방향에서 최대 편차 **5.7e-13**.
2. **웹앱과의 동치.** `web/airOverlay.js` 의 `rayFirst` 까지 포함한 3자 대조에서
   합성도시 5종 × 격자 3종 × 풍향 4종 × 슬라이스 2종 = **120 조합 127,888 셀**,
   최대 \|ΔS\| = **1.4e-15**, 거리 \|Δd\| = **2.6e-13 m**, 마스크 불일치 **0 건**.
3. **경계 semantics 문제가 원천 소멸.** v0.2 의 bilinear 경로에는 격자 밖 처리 규약이
   원본 구현과 어긋나는 곳이 있었는데, exact 는 격자순회라 정의가 하나뿐이고 애매함이 없다.
4. **스텝 무관성 직접 확인.** `d_step` 14 → 2 m, `lat_step` 9 → 1.5 m 로 바꿔도
   출력 최대차 **정확히 0.0** (축정렬·대각 풍향 모두).
5. **대각 대칭성.** 45° 배수 풍향의 모서리 타이브레이크를 고정 규약으로 통일해,
   정렬배열의 대각 4방위 평균 풍속비 편차가 **3.4e-4 → 0** 이 됐다.

#### 사용자가 해야 할 일

- **v0.2 산출물과 v0.3 산출물을 섞어 쓰지 말 것.** 판은
  `<site>_morphology.columns.json` 의 `model.height_sampler` 로 판별한다
  (`"exact"` = v0.3, `"nearest"` = 중간단계, `"bilinear"` = v0.2).
- **이미 v0.2 로 학습·회귀한 결과가 있다면 재실행이 필요하다** — `s_*`,
  `ventilation_index`, `stagnation_potential` 을 쓴 모든 분석이 대상이다.
  형태 변수(λ_p·λ_f·z₀·z_d·`h_*`)만 쓴 분석은 영향이 없다.
- **v0.2 재현이 필요하면** `python dataset/build_morphology.py --site <id> --sampler bilinear`.
- ⚠ **`out/cfd_pairs.csv` 계열은 아직 v0.2(bilinear) 상태다.** 게재값 재현 앵커로 보존했다.
  단 **CFD 정답 `s_cfd` 는 샘플러와 무관하므로 어느 판에서도 동일**하고,
  바뀌는 것은 베이스라인 `s_diag` 뿐이다. v0.3 베이스라인 값은
  `dataset/out/v3_convergence.csv` 와 `summary_v3.md` §7 에 있다.

#### 이 정정으로도 해소되지 **않은** 것

- **§8.2 의 부호 역전은 그대로다**(+0.686/+0.866 → +0.599/+0.777). 원인은 `h0` 정규화다.
- **§8.3 `a_rf` 무효**는 부등식 자체의 문제라 그대로다.
- **§8.4 h90 퇴화**는 도메인 최고 건물높이 문제라 그대로다(퇴화 컬럼 집합 완전 동일).
- **§8.1 강남 높이 임퓨테이션**은 입력 데이터 문제라 무관하다.
- `h0`·`C`·`a_*` **파라미터 재보정은 이번 판에서 적용하지 않았다.** 이전 판정이 전부
  결함 있는 bilinear 위에서 내려진 것이라 재판정 대상이었기 때문이다.
  재판정 결과는 `dataset/out/summary_v3_reeval.md` 에 있고, **적용은 다음 판(v0.4)의 몫**이다.

---

## 9. 재현 명령어

```bash
cd /Users/k1/Documents/Vision/vision2026/김시헌_논문/city3DMap
PY=.venv/bin/python          # Python 은 반드시 이 인터프리터를 쓴다

# 0) (선택) API 키 — 없어도 전부 동작한다
export SEOUL_API_KEY=...     # 서울 열린데이터광장 → 25개 자치구 실시간
export AIRNOW_API_KEY=...    # AirNow      → 뉴욕 실시간 AQI
export OPENAQ_API_KEY=...    # OpenAQ v3   → 뉴욕 실시간 농도 (X-API-Key 필수)

# 1) 원천 데이터(건물·지형·위성·구역경계) 생성
$PY fetch_data.py

# 1.5) ★ 100 m 격자 도시형태 + 건물 테이블 (이 데이터셋의 최대 산출물)
#      → out/<site>_morphology.csv (676×179), out/<site>_buildings.csv,
#        out/<site>_morphology.columns.json, out/summary_morphology.md
#      생성 시간 사이트당 약 5~7초. 재실행하면 바이트 단위로 동일한 결과가 나온다(idempotent).
$PY dataset/build_morphology.py                        # 두 사이트 전부
$PY dataset/build_morphology.py --site seoul_gangnam   # 한 사이트만
$PY dataset/build_morphology.py --dry-run              # 400m 축소 도메인으로 빠른 검증
$PY dataset/build_morphology.py --schema-only          # schema/*.json 만 재생성
$PY dataset/build_morphology.py --sampler bilinear     # ★ v0.2 재현(레거시 대조 전용, §8.10)
#      옵션: --grid 100 (셀 크기 m) / --raster 4 (내부 라스터 간격 m)
#           / --sampler exact|nearest|bilinear (차폐질의 방식. 기본 exact = v0.3)
#      ⚠ 기본값이 v0.3 부터 nearest 다. 옵션 없이 실행하면 v0.3 산출물이 나온다.

# 1.6) ★ [v0.3] 이산화 수렴성 검사 + 진단모델 v3 정식 지표표
#      → out/v3_convergence.csv, out/v3_metrics.json, out/summary_v3.md
$PY dataset/model_v3.py                  # 전체 스윕
$PY dataset/model_v3.py --verify-only    # v2 모드가 게재값(results.json)을 재현하는지만 확인

# 2) 대기질·기상 시계열 1회 수집  ★ 반복 실행으로 시계열이 자란다
$PY dataset/collect_timeseries.py                    # 두 사이트 전부
$PY dataset/collect_timeseries.py --site nyc_bronx   # 특정 사이트만
$PY dataset/collect_timeseries.py --list             # 축적 현황 요약

# 3) 진단모델–CFD 쌍 + 도시형태 대비표 생성
$PY dataset/export_cfd_pairs.py --quick --cases single          # 빠른 확인
$PY dataset/export_cfd_pairs.py --cases single aligned staggered canyon gangnam bronx \
                                --slices 2 10 30                # 전체

# 4) 논문 검증 재현
$PY research/validation/run_validation.py

# 5) 웹 뷰어 확인
$PY serve.py    # → http://localhost:8000

# 6) ★ 논문 부록 zip 생성 (Esri satellite.jpg 물리적 제외 + 라이선스 동봉 + 검증)
./make_appendix.sh                 # → dist/city3DMap_appendix_<날짜>.zip
./make_appendix.sh --self-test     # 동작만 확인하고 임시 zip 삭제
```

### 9.1 매시 정각 자동 수집 (crontab, Linux/macOS 공통)

```cron
# crontab -e
# 매시 정각에 두 사이트 수집. 로그는 append.
0 * * * * cd /Users/k1/Documents/Vision/vision2026/김시헌_논문/city3DMap && \
  /Users/k1/Documents/Vision/vision2026/김시헌_논문/city3DMap/.venv/bin/python \
  dataset/collect_timeseries.py >> dataset/out/timeseries/collect.log 2>&1
```

크론은 로그인 셸 환경을 상속하지 않으므로 **API 키는 crontab 상단에 직접 선언**해야 한다.

```cron
SEOUL_API_KEY=xxxxxxxx
AIRNOW_API_KEY=xxxxxxxx
```

### 9.2 매시 정각 자동 수집 (launchd, macOS 권장)

`~/Library/LaunchAgents/com.city3dmap.collect.plist` 로 저장한 뒤
`launchctl load -w ~/Library/LaunchAgents/com.city3dmap.collect.plist` 실행.

```xml
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN"
  "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key>
  <string>com.city3dmap.collect</string>

  <key>ProgramArguments</key>
  <array>
    <string>/Users/k1/Documents/Vision/vision2026/김시헌_논문/city3DMap/.venv/bin/python</string>
    <string>/Users/k1/Documents/Vision/vision2026/김시헌_논문/city3DMap/dataset/collect_timeseries.py</string>
  </array>

  <key>WorkingDirectory</key>
  <string>/Users/k1/Documents/Vision/vision2026/김시헌_논문/city3DMap</string>

  <!-- 매시 정각(분=0) 실행 -->
  <key>StartCalendarInterval</key>
  <dict><key>Minute</key><integer>0</integer></dict>

  <!-- 슬립 등으로 놓친 실행을 깨어난 뒤 한 번 보충 -->
  <key>RunAtLoad</key>
  <false/>

  <key>EnvironmentVariables</key>
  <dict>
    <key>SEOUL_API_KEY</key><string></string>
    <key>AIRNOW_API_KEY</key><string></string>
    <key>OPENAQ_API_KEY</key><string></string>
  </dict>

  <key>StandardOutPath</key>
  <string>/Users/k1/Documents/Vision/vision2026/김시헌_논문/city3DMap/dataset/out/timeseries/collect.log</string>
  <key>StandardErrorPath</key>
  <string>/Users/k1/Documents/Vision/vision2026/김시헌_논문/city3DMap/dataset/out/timeseries/collect.err.log</string>
</dict>
</plist>
```

`launchctl list | grep city3dmap` 로 등록 확인,
`launchctl unload ~/Library/LaunchAgents/com.city3dmap.collect.plist` 로 해제한다.

---

## 10. 인용 방법

이 데이터셋을 사용했다면 아래를 인용해 주기 바란다(BibTeX 초안).

```bibtex
@misc{kim2026city3dmap,
  author       = {Kim, Siheon},
  title        = {city3DMap: A Coupled Urban Morphology--Ventilation--Air Quality Dataset
                  for Gangnam (Seoul) and The Bronx (New York City)},
  year         = {2026},
  version      = {0.3},
  howpublished = {KSEF (Korea Science and Engineering Fair) 융합부문 연구 산출물},
  note         = {대기질·기상 시계열은 \texttt{dataset/collect\_timeseries.py} 로 누적 수집됨.
                  수집 기간을 함께 명시할 것.
                  풍속 컬럼(U/U0)은 v0.3 에서 값이 재산출되었으므로
                  \emph{반드시 버전을 명시할 것}(README 8.10).}
}

@misc{kim2026city3dmap:paper,
  author = {Kim, Siheon},
  title  = {경량 진단형 도시 풍속모델과 2D CFD 검증: 서울 강남과 뉴욕 브롱크스 사례},
  year   = {2026},
  note   = {paper/논문.md}
}
```

원천 데이터도 함께 인용해야 한다.

```bibtex
@misc{osm,
  author = {{OpenStreetMap contributors}}, title = {OpenStreetMap}, year = {2026},
  howpublished = {\url{https://www.openstreetmap.org}}, note = {ODbL 1.0}
}
@misc{nycopendata,
  author = {{City of New York}},
  title  = {Building Footprints (5zhs-2jue); Community Districts (5crt-au7u);
            Air Quality (c3uy-2p5r)},
  year = {2026}, howpublished = {\url{https://data.cityofnewyork.us}},
  note = {Accessed 2026-08-07}
}
@misc{seoulopendata,
  author = {{Seoul Metropolitan Government}},
  title  = {서울시 실시간 자치구별 대기환경 현황 (OA-1200)},
  year = {2026}, howpublished = {\url{https://data.seoul.go.kr/dataList/OA-1200/S/1/datasetView.do}},
  note = {공공누리 제1유형}
}
@misc{nws,
  author = {{NOAA National Weather Service}}, title = {api.weather.gov station observations (KLGA)},
  year = {2026}, howpublished = {\url{https://api.weather.gov}}, note = {Public domain}
}
@misc{terraintiles,
  author = {{Tilezen/AWS Open Data}}, title = {Terrain Tiles}, year = {2026},
  howpublished = {\url{https://registry.opendata.aws/terrain-tiles/}},
  note = {3DEP/SRTM/GMTED2010 data courtesy of the U.S. Geological Survey}
}
```

---

## 11. 변경 이력

| 버전 | 날짜 | 내용 |
|---|---|---|
| v0.1 | 2026-08-07 | 최초 작성. 두 사이트(강남·브롱크스) 시계열 수집기 신설, EPA AQI 정규화 도입 |
| **v0.3** | **2026-08-09** | **🚨 데이터 값 변경 릴리스 — 진단모델 차폐질의 정정(`bilinear`+스텝마칭 → **`exact` 격자순회 해석해**).** ① `<site>_morphology.csv` 의 **풍속 컬럼 128열 + `ventilation_index` + `stagnation_potential` 값이 전면 재산출**됐다(변경 컬럼 강남 130/179 · 브롱크스 98/179). 형태·지형·대기질 컬럼은 최대차 0.0 불변, `_buildings.csv` 는 **md5 완전 동일**. **컬럼 개수·순서·이름은 v0.2 와 동일**하므로 스키마 호환 ② **§8.10 신설** — 결함의 물리(계단형 격자 + 이중선형 = 인공 램프 → `Δh` 붕괴 → 후류 소멸), **최근접으로는 절반만 고쳐진다는 근거**(거리 `d` 가 여전히 스텝 배수로 양자화됨), 해석적 광선추적 채택으로 **`d_step`·`lat_step` 자유파라미터 2개 소멸**, 컬럼 전수 변경표, 교차검증(독립 2구현 5.7e-13 · 웹앱 3자 대조 120조합 1.4e-15 · 스텝 무관성 정확히 0) ③ §8.2·§8.3·§8.4·§8.7 의 실측 수치를 v0.3 값으로 갱신 — **부호 역전(corr(λp, vent) > 0)은 v0.3 에서도 남는다**(+0.599 / +0.777). 샘플러가 아니라 `h0` 정규화가 원인임이 확정. 덧붙여 **`h0 = 1.80·Δh̄` 처방은 기각**됐다(선택 기준이던 Pearson r 이 진폭에 둔감) ④ `build_morphology.py --sampler` 옵션 신설(기본 `exact`, `nearest`/`bilinear` 로 대조) ⑤ `model_v3.py` · `make_summary_morphology.py` 와 `out/v3_*` · `out/sampler_comparison.json` 등재 ⑥ ⚠ `out/cfd_pairs.csv` 계열은 **게재값 재현 앵커로 v0.2 상태 보존**(`s_cfd` 는 판과 무관하게 동일). ⑦ 파라미터(`h0`·`C`·`a_*`)는 **하나도 바꾸지 않았다** |
| **v0.2** | **2026-08-08** | **적대적 검증에서 나온 결함 9건 공개.** ① §2 에 누락돼 있던 최대 산출물(4 CSV + 2 columns.json + `summary_morphology.md`)과 `build_morphology.py` 추가 ② §3.1/§3.2 신설(격자·건물 스키마), 존재하지 않던 `schema/morphology.schema.json` 경로 정정 ③ **§8 전면 개편** — 강남 높이 73.51% 임퓨테이션(CRITICAL), 진단모델 `h0=110 m` 저층 편향과 λp–환기 상관 부호 역전, `a_rf` 무효, 브롱크스 h90 32열 퇴화, 대기질 관측시각, 사이트별 결측 컬럼을 **수치와 함께** 공개 ④ §7 을 최상위 `LICENSE-DATA` 와 정합화(ODbL share-alike 대상을 서울 CSV 2종 + 혼합 파일 3종으로 확대) ⑤ Esri 위성 타일 통제를 `.gitignore`(무효 — 이 저장소는 git 이 아니다) → **`make_appendix.sh`** 로 대체. 데이터 측: `_morphology.csv` 177→179열(`air_observed_at`, `air_source`), `_buildings.csv` 16→18열(`height_source`, `height_imputed`) |
