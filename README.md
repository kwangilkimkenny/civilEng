# 도시 3D 지도 · 대기환경 시각화 (three.js) — 멀티사이트

실제 지리·환경 데이터를 three.js 로 렌더링한 인터랙티브 3D 웹앱.
**서울 강남역**과 **뉴욕 브롱크스** 두 사이트를 상단에서 전환하고,
각 사이트마다 두 가지 모드(건물 3D / 대기환경)를 토글한다.

| 🏙 건물 3D | 🌫 대기환경 |
|-----------|------------|
| ![building](preview-building.png) | ![air](preview-air.png) |

- **건물 3D** — 사이트 중심 반경 1.3 km 건물을 위성 텍스처 지형 위에 압출.
  건물 클릭 정보, 시간대별 태양/그림자, 레이어 토글, 풍속 변화 맵.
- **대기환경** — 행정단위 경계를 대기질로 색·높이 매핑한 3D 코로플레스.
  서울은 25개 자치구 **실시간**, 브롱크스는 12개 커뮤니티 디스트릭트 **연평균**.

## 사이트

| | 서울 강남역 | 뉴욕 브롱크스 |
|---|---|---|
| `site_id` | `seoul_gangnam` | `nyc_bronx` |
| 중심 좌표 | 37.4979, 127.0276 | 40.8447819, −73.8648268 |
| 반경 | 1,300 m | 1,300 m |
| 건물 수 | 4,625 동 | 9,239 동 |
| 건물 높이 중앙값 / 최대 | ⚠️ **9.90 m = 임퓨테이션 상수** / 204.00 m | 8.53 m / 63.94 m |
| 건물 높이 p95 / 면적가중 평균 | **69.00 m / 31.74 m** | **14.80 m / 12.72 m** |
| **높이 실측 비율**<sup>※</sup> | **0.0%** (실측 0동) | **99.69%** (9,210/9,239동) |
| **9.90 m 상수 대체 비율**<sup>※</sup> | **73.51%** (3,361/4,572동) | 0.31% (29동) |
| 건물 출처 | OSM Overpass — `height` 태그 21.5% + `levels`×3.3 m 4.97% + **태그 없음 73.5%** | NYC Building Footprints `height_roof`(ft→m) — **사진측량 실측**(LiDAR 아님) |
| 대기 단위 | 25개 자치구 | 12개 커뮤니티 디스트릭트 |
| 대기 측정 | 실시간(CAI 포함) | 연평균(NYCCAS 2024) |
| 실측 풍향 | 없음 (`wind: null`) | NWS **KLGA** 실황 연동 |
| 도시 형태 | 고층 협곡형 (z0 중앙 3.99 m) | 저층 고밀형 (z0 중앙 0.93 m) |

두 사이트는 **평면 점유율 λp 는 거의 같고(0.595 vs 0.581) 높이만 크게 다른**(면적가중
평균높이 31.74 m vs 12.72 m) 대조군을 이룬다 — 높이 단독 효과를 분리하는 자연실험 조건이다.

> <sup>※</sup> 비율은 `dataset/out/<site>_buildings.csv`(도메인 필터 후 강남 4,572행 /
> 브롱크스 9,239행) 기준이고, 높이 통계는 `city_morphology_comparison.json`(강남 4,625동
> 전수) 기준이다. 모집단이 달라 소수점 이하가 미세하게 다를 수 있다.
>
> ### 🚨 강남 "높이 중앙값 9.90 m" 는 실측값이 아니다 — 인용 금지
>
> **강남 건물 4,572동 중 3,361동(73.51%)의 높이가 관측값이 아니라 9.90 m 라는 하나의 상수다.**
> OSM 에 `height` 태그도 `building:levels` 태그도 없을 때 `fetch_data.py` 가
> `3층 × 3.3 m = 9.9 m` 를 채우기 때문이다. 그 결과 강남 높이 분포는
> **p5 = p25 = p50 = 9.90 m, 고유 높이값 169개뿐**인 계단형이다
> (브롱크스는 고유값 1,370개).
>
> **강남에는 실측 높이가 단 한 동도 없다.** 태그가 있는 것조차 `height` 신고값 21.5%,
> `levels`×3.3 m 환산 4.97% 다. 반면 브롱크스는 99.69%가 NYC `height_roof` 기반
> **사진측량(photogrammetry) 실측**이다 — ⚠ **LiDAR 가 아니다**(LiDAR 유래는
> `ground_elevation`, 즉 건물 기저 표고 쪽이다).
>
> | | ❌ 하지 말 것 | ✅ 대신 이렇게 |
> |---|---|---|
> | 중앙값 | "강남 9.90 m vs 브롱크스 8.53 m → 높이가 비슷하다" | 강남 중앙값은 인용하지 않는다 |
> | 대표 높이 | "강남은 저층 도시다" | 실제 저층 비율은 **알 수 없다** |
> | 도시 간 높이 비교 | p25·최빈값·히스토그램 대조 | **p95(69.00 vs 14.80 m)·최대(204.00 vs 63.94 m)·면적가중 평균(31.74 vs 12.72 m)** — 태그가 달린 상위 26%가 지배해 상대적으로 견고하다 |
>
> 건물별 출처는 `dataset/out/<site>_buildings.csv` 의 **`height_source` / `height_imputed`**
> 컬럼에, 사이트별 집계는 `<site>_morphology.columns.json` 의 `height_source_counts` 에 있다.
> 상세는 👉 [`dataset/README.md` §8.1](dataset/README.md)

## 기능

**네비게이션 (신규)**
- **사이트 전환** — 상단 좌측 사이트 버튼(🇰🇷 / 🇺🇸) 클릭, 또는 키보드 `[` `]`.
  전환 시 이전 씬의 지오메트리·머티리얼·텍스처를 `dispose()` 로 해제해 GPU 메모리를 회수한다.
- **지점 이동** — 상단 `📍 지점 이동…` 드롭다운, 또는 숫자키 `1`~`9`.
  카메라가 해당 랜드마크로 부드럽게 이동한다(건물 3D 모드로 자동 전환).
  반경 1.3 km **밖** 랜드마크는 `outside` 로 표시되며 "3D 데이터 없음" 안내가 뜬다.
- **URL 해시 공유** — 현재 상태가 주소창에 실시간 반영된다.

  ```
  http://localhost:8050/#site=nyc_bronx&mode=build&x=120&z=-340&dir=310
  ```

  | 키 | 의미 |
  |----|------|
  | `site` | `seoul_gangnam` / `nyc_bronx` |
  | `mode` | `build` / `air` |
  | `x`, `z` | 카메라 타깃(사이트 중심 기준 로컬 미터, 동쪽 +x · 북쪽 −z) |
  | `dir` | 풍향(도) |

  이 URL 을 그대로 복사해 보내면 같은 사이트·모드·시점·풍향으로 열린다.
- **실측 풍향 적용** — 브롱크스에서 `meta.wind`(NWS KLGA)의 풍향·풍속을 버튼 한 번으로
  풍속 시뮬레이션에 반영한다. 서울은 대응 소스가 없어 버튼이 나타나지 않는다.

**건물 3D 모드**
- 위성 텍스처(ESRI World Imagery)를 DEM 지형 메쉬에 드레이핑 — 켜기/끄기
- 건물 클릭 → 높이/층수/바닥·옥상 고도 표시 (하이라이트)
- 시간대 슬라이더(05~20시) → 태양 위치·색·그림자 실시간 변화
- 그림자 / 건물 레이어 토글
- **대기질 색안개 오버레이** — 사이트 오염도(지표 선택)로 색·밀도가 결정되는 스모그 레이어
- **공기흐름 시뮬레이션** — 풍향·풍속·밀도를 조절하는 파티클 바람장.
  건물 옥상고도 격자를 기반으로 고층 주변에서 상승·우회하며 오염도 색으로 입자를 채색
- **풍속 변화 맵** — 건물 지오메트리가 일으키는 가속/감속을 색 그라데이션으로 표시.
  후류(감속·파랑) · 협곡 가속(빨강) · 개방부 자유류(녹색)
  - **높이 슬라이스** — 보행자 2 m / 중층 40 m / 옥상 90 m
  - **[v3] 차폐질의 정정 — 자유파라미터 2개가 사라졌다.** 건물 높이격자는 셀 내부 상수인
    **계단형**인데 이를 이중선형으로 읽고 있었다 — 건물 경계마다 인공 램프가 생겨 차폐 건물의
    높이가 과소평가되고 후류가 사라지는 결함이었다. 최근접 샘플링은 이 중 절반(높이)만 고치고
    거리는 여전히 마칭 스텝의 배수로 양자화하므로, **격자순회 해석해(Amanatides–Woo DDA)**
    로 바꿨다. 첫 차폐 건물의 참 옥상고와 벽면까지의 정확한 거리를 함께 얻으므로
    **마칭 간격 파라미터(`d_step`·`lat_step`)가 모델에서 사라진다.**
    기준장이 유효한 검증형상 3종의 CFD 대조 Pearson r 이 전부 올랐고
    (단일건물 0.332 → **0.370**, 정렬배열 0.242 → **0.294**, 엇갈림배열 0.200 → **0.258**;
    협곡 0.761 → **0.790**), 앱 격자(≈20 m)에서는 순회 셀 수가 기존 표본 수보다 적어
    **비용도 줄었다**. 근거: `dataset/out/summary_v3.md`.
    ⚠ 단, **개선은 지표에 따라 다르다** — 감속을 더 많이 예측하므로 후류 재현율은 오르지만
    감속 정밀도·FAC2 는 창에 따라 내려간다(논문 초안 표 4-16b).
    파티클 바람장과 지형은 연속면이라 **이중선형 그대로**다.

**대기환경 모드**
- 지표 전환 — 서울: CAI · PM10 · PM2.5 · O₃ · NO₂ · AQI / 브롱크스: PM2.5 · NO₂ · O₃ · AQI
- 단위별 기둥 높이·색 = 오염도, 단위명·수치 라벨, 연속 색 범례
- 단위 클릭 → 물질별 농도 상세
- **EPA AQI 공통 정규화** — 서울(CAI)과 뉴욕(NYCCAS)을 같은 색스케일로 비교할 수 있도록
  모든 사이트에 `aqi` 필드를 채운다.
  단, 브롱크스는 연평균이라 AQI 대역이 33~40 으로 좁아 사실상 단색으로 보인다.
  사이트 내부 비교에는 상대 스케일 또는 지표 직접 선택을 쓸 것.

## 구성

```
fetch_data.py       멀티사이트 데이터 수집 → web/data/<site>/*.json (+ satellite.jpg)
sites_config.py     사이트 정의(중심·반경·랜드마크·수집 소스) — 수집기와 프론트가 공유
sources_nyc.py      NYC Open Data / NWS 어댑터(건물·CD경계·NYCCAS·기상)
aqi.py              EPA AQI 정규화(농도 → AQI 0~500, 등급) — **저장소 유일 구현**
verify_sites.py     수집 결과 무결성 검증(읽기 전용, 종료코드 0/1)
verify_aqi_parity.py  aqi.py ↔ web/util.js 의 AQI 전구간 수치 동치 검증(0/1)
serve.py            web/ 정적 서버 (기본 포트 8050)
LICENSE-DATA        ★ 데이터 산출물 라이선스 정본 (사이트별 적용범위 · ODbL/CC BY 판정)
make_appendix.sh    ★ 논문 부록 zip 생성 — Esri satellite.jpg 제외 + 라이선스 동봉 + 검증

web/
  index.html        UI (사이트바 · 모드토글 · 지점이동 · 컨트롤 · 상세카드 · 범례)
  main.js           오케스트레이터 (사이트 전환 · dispose · URL해시 · 모드 · 포인터 · 키보드)
  buildingView.js   건물 씬 (위성지형 · 압출건물 · 클릭 · 시간대그림자 · 색안개 · 공기흐름)
  airView.js        대기 씬 (코로플레스 · 지표전환 · 클릭)
  airOverlay.js     건물높이 필드 · 공기흐름 파티클 · 스모그 색안개 · 풍속변화장
                    (v3: 풍속모델은 격자순회 해석해(rayFirst). 파티클은 이중선형 유지.
                     `windTuning.sampler:'nearest'|'bilinear'` 로 구버전 대조 가능)
  util.js           색 그라데이션 · 지표 정의 · AQI 정규화 · 라벨 스프라이트
  data/
    sites.json                사이트 인덱스(중심·반경·랜드마크·풍향소스)
    seoul_gangnam/            meta · buildings · terrain · districts · satellite(.json/.jpg)
    nyc_bronx/                동일 구조
    *.json                    **레거시** — 기존 검증코드 호환용(지우지 말 것)

dataset/            연구용 데이터셋 파이프라인 → dataset/README.md 참조
research/           선행연구·진단모델·2D CFD 검증
paper/              논문 본문 및 확장 초안
```

> **`web/data/` 루트의 `*.json` 은 기존 검증코드 호환용 레거시다 — 삭제 금지.**
> `research/validation/geometries.py` 의 `gangnam_block()` 이 기본 경로로
> `web/data/buildings.json` 을 읽고, `dataset/common.py` 도 사이트 폴더가 없을 때
> 이 경로를 강남 폴백으로 쓴다. 앱은 평소 `web/data/<site>/` 만 로드한다.
>
> 프론트 폴백은 **`seoul_gangnam` 에만** 허용한다(`main.js: loadSiteData`).
> 다른 사이트가 루트로 떨어지면 "뉴욕 브롱크스" 라벨 아래 서울 지오메트리와
> ppm 미변환 대기질이 조용히 표시되기 때문이다. 지금은 사이트 폴더 로드가 실패하면
> `meta.site.id` 대조까지 거쳐 **에러를 그대로 노출**한다.

### `web/data/<site>/` 파일 스키마 (요약)

| 파일 | 내용 |
|------|------|
| `meta.json` | `site` / `building`(center·bbox·satBounds·buildingCount) / `air`(unitCount·measure·source) / `wind` |
| `buildings.json` | `[{footprint:[[x,z]…], height, minHeight, baseElevation, …}]` — 로컬 미터, **모든 높이 m** |
| `terrain.json` | 192×192 고도격자 (최저점 0으로 정규화) |
| `districts.json` | 경계 `rings` + `aqi`/`grade`/`pm25`/`no2`/`o3`/… + `measure` + `extra` |
| `satellite.jpg` / `satellite.json` | 위성 텍스처 및 지리 범위 |

**단위 규칙** — 모든 길이는 미터(NYC 원자료 피트는 ×0.3048), O₃·NO₂·SO₂ 는 **ppb**
(서울 원자료 ppm 은 ×1000), CO 는 ppm, PM 은 ㎍/㎥.

> ⚠ **`grade` 와 `gradeOrder` 는 서로 다른 지수다(서울).**
> `grade` = 한국 CAI 등급 문자열, `gradeOrder`/`gradeEn`/`aqiGrade` = EPA AQI 등급.
> 두 지수의 등급 경계가 달라 25개 자치구 중 10개가 CAI '보통' / AQI '좋음' 이다.
> 뉴욕은 CAI 가 없어 `grade == aqiGrade` 다. 원본 CAI 등급/순서는 `extra.caiGrade`,
> `extra.caiGradeOrder` 에도 남겨 둔다.

### ⚠ AQI 도시 간 비교의 한계 (반드시 읽을 것)

두 사이트를 같은 색스케일에 올리기 위해 EPA AQI 로 정규화하지만,
**원자료의 평균화 시간(averaging time)이 서로 다르다.**

| | 서울 강남 | 뉴욕 브롱크스 |
|---|---|---|
| 원자료 | 자치구 **1시간 실측** (2026-06-24 19:00) | NYCCAS **2024 연평균/여름평균** |
| 대입한 EPA 구간표 | 24h(PM) · 8h(O₃) · 1h(NO₂/SO₂) | 24h(PM2.5) · 1h(NO₂) · 8h(O₃) |
| 편향 방향 | 1h > 8h 이므로 **상향** | 연평균 ≪ 24h 피크이므로 **하향** |
| 실측 AQI | 41 ~ 87 (중앙값 53), 대부분 **O₃** 가 결정지표 | 33 ~ 40 (중앙값 36), 전부 **PM2.5** 가 결정지표 |

즉 **서울 53 vs 뉴욕 36 의 격차 중 상당 부분은 대기질 차이가 아니라 산정방식 인공물**이다.
데이터로는 보정할 수 없으므로 UI 범례·상세카드에 이 문구를 항상 병기하고,
지표별 색스케일은 사이트 내 상대 도메인(`scale:'relative'`)을 기본으로 쓴다.
엄밀한 도시 간 비교를 하려면 동일 평균화 시간의 관측(예: 두 도시 모두 1시간 실측)을
수집해야 한다 — `dataset/collect_timeseries.py` 를 반복 실행해 시간축을 쌓는 것이 그 준비다.

## 실행

데이터는 `web/data/` 에 이미 생성돼 있다:

```bash
python serve.py        # → http://localhost:8050
python serve.py 9000   # 포트 지정
```

> `file://` 직접 열기는 fetch 가 CORS 로 막히므로 반드시 로컬 서버로 연다.
> 단계별 안내는 [`실행_매뉴얼.md`](실행_매뉴얼.md) 참조.

### 조작

| 동작 | 방법 |
|------|------|
| 회전 / 줌 / 이동 | 좌드래그 / 휠 / 우드래그 |
| 모드 전환 | 상단 **🏙 건물 3D / 🌫 대기환경** |
| 사이트 전환 | 상단 사이트 버튼 · `[` `]` |
| 지점 이동 | `📍 지점 이동…` 드롭다운 · 숫자키 `1`~`9` |
| 상세 정보 | 건물 / 자치구·CD 클릭 |

## 데이터 다시 받기

```bash
.venv/bin/python fetch_data.py                       # 두 사이트 전부
.venv/bin/python fetch_data.py --site nyc_bronx      # 한 사이트만
.venv/bin/python fetch_data.py --site seoul_gangnam --skip-satellite --skip-buildings
.venv/bin/python fetch_data.py --index-only          # sites.json 만 재생성
.venv/bin/python fetch_data.py --districts-only      # 대기환경(+바람)만 재수집
.venv/bin/python verify_sites.py                     # 수집 결과 검증(0=통과)
.venv/bin/python verify_aqi_parity.py                # AQI 구현 동치 검증(0=통과, node 필요)
```

| 옵션 | 의미 |
|------|------|
| `--site` | `seoul_gangnam` / `nyc_bronx` 중 하나만 수집 |
| `--skip-satellite` | 위성 타일 재수집 생략(기존 `satellite.jpg` 재사용) |
| `--skip-buildings` | 건물 재수집 생략(기존 `buildings.json` 재사용) |
| `--index-only` | `sites.json` 만 생성하고 종료 |
| `--districts-only` | 대기환경·바람만 재수집(지형/위성/건물 유지) — AQI 산정식 수정 후 재생성용 |

**AQI 구현은 `aqi.py` 한 곳뿐이다.** `fetch_data.py`·`sources_nyc.py`·
`dataset/common.py`·`dataset/collect_timeseries.py` 가 모두 이것을 import 한다.
`web/util.js` 는 ES 모듈이라 import 할 수 없어 표를 복제해 두었고,
`verify_aqi_parity.py` 가 6개 지표 16,406점을 스윕해 두 구현의 동치를 강제한다
(불일치 1점이라도 있으면 종료코드 1).

사이트 중심·반경·랜드마크·타일 줌은 `sites_config.py` 의 `SITES` 에서 정의한다.
새 사이트를 추가하려면 여기에 항목을 추가하고 `buildings_source` / `air_source` 어댑터를 지정한다.

## 연구용 데이터셋 (신규)

추가 연구를 위해 **도시 형태 격자 · 진단모델–CFD 쌍 · 대기질/기상 시계열**을
동일 파이프라인으로 생성한다. 상세 스키마·라이선스·재현 명령은
👉 **[`dataset/README.md`](dataset/README.md)** (데이터셋 카드)

> ### 🚨 이 데이터셋을 쓰기 전에 (요약 — 전문은 `dataset/README.md` §8)
> 0. **[v0.3] `<site>_morphology.csv` 의 풍속 컬럼(U/U₀) 값이 v0.2 와 전부 다르다.**
>    진단모델 차폐질의를 `bilinear`+스텝마칭 → **`exact`(격자순회 해석해)** 로 정정했다.
>    변경 컬럼 강남 **130/179** · 브롱크스 **98/179**(`s_*` 128열 + `ventilation_index` +
>    `stagnation_potential`). 형태·지형·대기질 컬럼과 `_buildings.csv` 는 **불변**.
>    v0.2 재현은 `--sampler bilinear`, 중간단계는 `--sampler nearest`. → §8.10
> 1. **강남 건물 높이의 73.51%(3,361/4,572행)는 9.90 m 상수 대체값**이다. → §8.1
> 2. **진단모델은 저층 도시에 유리하게 편향돼 있다**(후류항 정규화 `h0 = 110 m`).
>    그 결과 `corr(λp, ventilation_index)` 가 강남 **+0.599**, 브롱크스 **+0.777** 로
>    **물리와 부호가 반대**다(v0.2 는 +0.686 / +0.866). 사이트 평균 `ventilation_index` 도
>    더 고밀·저층인 브롱크스(1.2801)가 강남(1.0829)보다 높게 나온다 — 모델 인공물이다.
>    **v0.3 의 샘플러 정정으로도 해소되지 않았다**(격차는 오히려 벌어졌다).
>    **`ventilation_index`/`s_*` 를 ML 정답 레이블로 쓰지 말 것**(정답은 `cfd_pairs.csv` 의
>    `s_cfd` — 이 값은 판과 무관하게 동일하다). → §8.2
> 3. **`ventilation_index` 는 진단모델 4개 항 중 옥상 가속항 `a_rf` 가 꺼진 채 계산**된다
>    (2 m 슬라이스에서 적용 조건이 공집합, `>0` 셀 0.00%). → §8.3
> 4. **브롱크스 `h90` 슬라이스 32열은 676행 전부 상수**(분산 0)다 — 최고 건물 63.94 m 가
>    차단 임계 94 m 에 못 미친다. 회귀에 넣지 말 것. → §8.4
> 5. **대기질은 단일 스냅샷**이다(서울 2026-06-24 19:00, 뉴욕 2024 연평균).
>    `air_observed_at` 컬럼으로 드러냈다. → §8.5

```bash
PY=.venv/bin/python

# ① 도시형태 100 m 격자 (676행 × 179열 × 2사이트) + 건물 테이블 (18열)
#    ⚠ v0.3 부터 차폐질의 기본값이 exact 다. --sampler bilinear 로 v0.2 재현.
$PY dataset/build_morphology.py --site seoul_gangnam
$PY dataset/build_morphology.py --site nyc_bronx

# ①-b [v0.3] 이산화 수렴성 검사 + 진단모델 v3 정식 지표표
$PY dataset/model_v3.py                 # → out/v3_convergence.csv, v3_metrics.json, summary_v3.md
$PY dataset/model_v3.py --verify-only   # v2 모드가 게재값(results.json)을 재현하는지만 확인

# ② 진단모델–CFD 셀단위 쌍 + 도시형태 대비표 (약 3분)
$PY dataset/export_cfd_pairs.py --cases single aligned staggered canyon gangnam bronx \
                                --slices 2 10 30
$PY dataset/export_cfd_pairs.py --quick --cases single    # 빠른 확인용(논문값 재현 불가)

# ③ 대기질·기상 시계열 1회 수집 (반복 실행으로 시간축이 자란다)
$PY dataset/collect_timeseries.py
$PY dataset/collect_timeseries.py --list
$PY dataset/collect_timeseries.py --recompute-aqi    # AQI 산정식 수정 후 과거 행 재계산
```

| 산출물 (`dataset/out/`) | 내용 |
|---|---|
| `<site>_morphology.csv` | 100 m 셀 **676행 × 179열** — λp, λf(8방위), z0/zd(Macdonald), 풍속비 128열, 환기지수, 셀 대기질(+`air_observed_at`) |
| `<site>_buildings.csv` | 건물 1동 = 1행 **× 18열** — 높이(+**`height_source`·`height_imputed`**)·면적·둘레·compactness·50 m 이웃통계 |
| `<site>_morphology.columns.json` | 컬럼 설명 + **기계가독 결함 표시**(`height_source_counts`·`degenerate_columns`·`inactive_params`·`biased_params`·`air_measured_at`·`caveats`) |
| (`dataset/schema/*.schema.json`) | 정본 스키마 — `morphology_cells`(179열) / `buildings`(18열) / `cfd_pairs` |
| `cfd_pairs.csv` | 379,014행 — 셀 단위 (진단모델 `s_diag`, 2D CFD `s_cfd`) 쌍 |
| `cfd_pairs_fields.npz` / `cfd_pairs_metrics.json` | 원본 라스터 / 형상별 검증지표 |
| `city_morphology_comparison.json` | 강남 vs 브롱크스 형태계수 대비표 |
| `summary_morphology.md` / `summary_cfd.md` | 검증·비교 리포트 |
| `v3_convergence.csv` / `v3_metrics.json` / `summary_v3.md` | **[v0.3]** 이산화 수렴성 스윕 + v2 재현검증 + **논문 표 1 대체안** + 권장 스텝 |
| `v3_reeval.csv` / `v3_reeval.json` / `summary_v3_reeval.md` | **[v0.3]** `h0`·`C`·`Conf` 보정 판정의 v3 재산출 |
| `timeseries/<site>.csv` | 대기질·기상 누적 시계열 (+ `raw/` 원본 응답) |

## 연구 산출물 (KSEF 융합부문)

```
research/
  00_KSEF_평가기준_분석.md     평가기준 7요소 + 고득점 조건
  01_문헌조사_종합.md          선행연구 종합(deep-research 25출처·24검증)
  02_연구공백_및_주제도출.md    연구공백 + 후보주제 비교 → 확정
  validation/                  진단모델·2D CFD·검증 코드 (게재 앵커 — 읽기 전용 취급)
    diagnostic_model.py        진단형 풍속모델 v2(후류·정체·협착·옥상)
    cfd2d.py                   2D Navier–Stokes 검증엔진(투영법+침지경계)
    geometries.py / run_validation.py / results.json
dataset/model_v3.py                    v2/v3n/v3 차폐질의 스위치 코어 + 수렴성 스윕
dataset/make_summary_morphology.py     summary_morphology.md 생성기 (--compare: 샘플러 3종 대조)
paper/논문.md                          국문 본문 + 영문초록 + 참고문헌
paper/논문_브롱크스확장_초안.md          다중도시 확장 절 초안(3.7~3.9 · 4.5~4.8 · 5장 보강)
presentation/KSEF_발표자료.pptx        14슬라이드 발표자료
figures/fig1~6 + validation_*          도식·검증 패널(png)
```

**연구 요지:** 학습데이터(CFD) 없이 건물 지오메트리만으로 풍속비를 계산하는 경량 진단형 모델을
브라우저 실시간 구현하고, 자체 2D CFD로 정량 검증(방향 일치 79%·협곡 r=0.76), 검증으로 결함(풍상
정체)을 발견·개선(v1→v2)하여 바람–대기질을 결합한 도시환경 융합 시각화·교육 도구를 제시.
**확장:** 뉴욕 브롱크스를 두 번째 사이트로 추가해 *같은 밀도·다른 높이* 조건에서 모델을 재검증했다
(브롱크스 실블록 r=0.228, 후류재현 0.009 — 저층도시에서 후류항이 소멸하는 구조적 한계를 규명).
**v2→v3(2026-08-09):** 이산화 **수렴성 검사**를 새로 도입해 두 번째 결함을 발견·개선했다 —
계단형 높이격자를 이중선형으로 읽어 건물 경계마다 인공 램프가 생기고, 차폐 건물 높이가
최대 −69 % 과소평가되어 후류가 소멸하고 있었다. 차폐질의를 **격자순회 해석해**로 바꾸자
**마칭 간격 파라미터 2개(`d_step`·`lat_step`)가 모델에서 사라져** 스텝 축 이산화 변동폭이
0.254 → **구조적으로 정확히 0** 이 됐고, 기준장이 유효한 검증형상의 r 이 개선됐다
(단일 0.332→**0.370**, 정렬 0.242→**0.294**, 엇갈림 0.200→**0.258**, 협곡 0.761→**0.790**).
**파라미터는 하나도 바꾸지 않았고**, 게재 산출물 `research/validation/results.json` 은
재현 앵커로 **원본 그대로 보존**했다(v3 는 `dataset/out/v3_*` 로 별도 산출).
⚠ 정직하게 덧붙이면 **① 수렴은 스텝 축에 한정**되고 라스터 해상도 dx 축은 여전히 열려 있으며,
**② 개선은 지표 선택에 의존**한다(후류 재현율↑ ↔ 감속 정밀도↓).
상세: `dataset/out/summary_v3.md`, 논문 초안 4.8 절.

재현: `python research/validation/run_validation.py --calibrate`, `python research/make_figures.py`,
`python presentation/make_pptx.py`.

## 데이터 출처 및 라이선스

> 📄 **정본은 저장소 최상위의 [`LICENSE-DATA`](LICENSE-DATA) 다.** 아래는 요약이다.

### 건물 높이 출처가 두 도시에서 근본적으로 다르다 (반드시 인지할 것)

| | 서울 강남 | 뉴욕 브롱크스 |
|---|---|---|
| 원천 | OpenStreetMap (Overpass) | NYC Building Footprints (`5zhs-2jue`) |
| 방식 | **태그 기반 추정** | `height_roof` = **사진측량(photogrammetry) 실측** ⚠ LiDAR 아님 |
| 실측 | **0동 (0.0%)** | 9,210동 (99.69%) |
| `height` 태그 | 984동 (21.52%) — 신고값 | — |
| `levels`×3.3 m 환산 | 227동 (4.97%) — 추정 | — |
| **9.90 m 상수 대체** | **3,361동 (73.51%)** | 29동 (0.31%) |

**두 도시 높이 비교는 사실상 `실측` vs `74% 대체값` 의 비교다.**
중앙값·p25·분포 대조는 무효이며, p95·최대·면적가중 평균만 근거로 쓸 수 있다.
건물별 출처는 `dataset/out/<site>_buildings.csv` 의 `height_source`/`height_imputed` 참조.
상세 👉 [`dataset/README.md` §8.1](dataset/README.md)

### 원천별 라이선스

| 출처 | 사용 데이터 | 라이선스 · 표기 |
|---|---|---|
| **OpenStreetMap** (Overpass) | 서울 건물 footprint·`height`·`building:levels` | **ODbL 1.0** — `© OpenStreetMap contributors` + **share-alike**(아래 참조) |
| **southkorea/seoul-maps** | 서울 25개 자치구 경계 | **Apache License 2.0** (⚠ 이전 판이 "OSM 과 동일 계열"이라 적은 것은 오기 — ODbL 이 아니다) |
| **서울 열린데이터광장** | 실시간 자치구별 대기환경 현황 (OA-1200) | 공공누리 **제1유형** — 상업적 이용·변형 모두 허용. `출처: 서울열린데이터광장` + **원사이트 하이퍼링크 필수** |
| **NYC Open Data** | Building Footprints `5zhs-2jue`, Community Districts `5crt-au7u`, 대기질 `c3uy-2p5r` | 별도 라이선스 없음(사실상 퍼블릭 도메인). 재게시 시 **출처·버전·수정내역** 명시 요구 가능, "AS IS" 무보증 |
| **NOAA / NWS** `api.weather.gov` | KLGA 실황 기상(풍향·풍속·기온) | 퍼블릭 도메인. `Data: NOAA/National Weather Service`. 소유권 주장·승인 암시 금지 |
| **AWS Terrain Tiles** (Terrarium) | 지형 DEM → `terrain.json`, `base_elev_m` | 원천 USGS 3DEP/SRTM/GMTED2010 — **재배포·발표·출판 시 attribution 필수** |
| **Esri World Imagery** | 위성 텍스처 `satellite.jpg` ×3 | 비상업적 표시 용도만 허용. **타일 오프라인 재배포 불가** → 공개 패키지에서 **물리적으로 제외** |

### ⚠️ 재배포 시 반드시 지킬 것

1. **서울 산출물은 ODbL 1.0 으로만 배포할 수 있다.** 대상은 `buildings.json` 만이 아니라
   **`seoul_gangnam_buildings.csv`, `seoul_gangnam_morphology.csv`,
   `cfd_pairs.csv`, `city_morphology_comparison.json`** 을 포함한다 —
   OSM 콘텐츠를 새 DB 구조로 재구성한 **Derivative Database** 이기 때문이다.
   **CC BY 4.0 은 ODbL 호환이 아니므로 이 파일들에 붙이면 위반이다.**
   CC BY 4.0 권고는 `nyc_bronx_*` 와 `timeseries/*` 에 한정된다.
2. **부록 zip 은 반드시 `./make_appendix.sh` 로 만든다.**

   ```bash
   ./make_appendix.sh                 # → dist/city3DMap_appendix_<날짜>.zip
   ./make_appendix.sh --self-test     # 동작 확인만 (임시 zip 삭제)
   ```

   `satellite.jpg` 를 제외하고, `LICENSE-DATA`·`ATTRIBUTION.txt` 를 동봉하며,
   생성된 zip 을 다시 열어 **금지 파일이 없음을 검증**한다(있으면 zip 삭제 후 종료코드 1).

   > ⚠ **이 저장소는 git 이 아니다** — `.gitignore` 로는 아무것도 막을 수 없다.
   > 실제로 `satellite.jpg` 가 `web/data/`, `web/data/seoul_gangnam/`,
   > `web/data/nyc_bronx/` 에 **3개** 남아 있어 폴더째 압축하면 함께 나간다.
   > 통제 지점은 패키징 스크립트뿐이다.
3. NYC 자료는 **수집 일자·리소스 ID·수정 내역**을 함께 기록한다(`ATTRIBUTION.txt` 에 포함).
4. **품질 고지(강남 높이 73.51% 대체값, 진단모델 `h0` 편향)를 제거하고 재배포하지 말 것.**
5. **데이터셋 버전(v0.3)을 반드시 함께 표기한다.** v0.3 에서 풍속 컬럼(U/U₀) 값이
   재산출됐으므로, 버전 없는 인용은 **어느 값인지 특정할 수 없다**
   (`dataset/README.md` §8.10 · §11).
