#!/usr/bin/env bash
# make_appendix.sh — 논문 부록용 공개 패키지(zip) 생성기
#
# 목적 ①  Esri World Imagery 타일(web/data/*/satellite.jpg)을 **물리적으로 제외**한다.
#          이 저장소는 git 이 아니므로 .gitignore 로는 아무것도 막을 수 없다.
#          공개물에서 제외할 유일한 지점이 이 스크립트다. (LICENSE-DATA §4)
# 목적 ②  라이선스·출처표시 파일(LICENSE-DATA, ATTRIBUTION.txt)을 반드시 동봉한다.
# 목적 ③  생성 후 zip 내부를 다시 열어 금지 파일이 없음을 **검증**한다.
#          하나라도 있으면 zip 을 지우고 종료코드 1 로 실패한다.
#
# 사용법
#   ./make_appendix.sh                       → ./dist/city3DMap_appendix_<날짜>.zip
#   ./make_appendix.sh /경로/이름.zip        → 지정 경로에 생성
#   ./make_appendix.sh --self-test           → 임시 zip 으로 동작만 확인하고 삭제
#
# 종료코드  0=성공, 1=검증 실패 또는 오류

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

# ─────────────────────────────────────────────────────────────
# 재배포 금지 패턴 (zip 에 절대 들어가면 안 되는 것)
# ─────────────────────────────────────────────────────────────
FORBIDDEN_GLOBS=(
  "*/satellite.jpg"      # Esri World Imagery — 재배포 불가
  "satellite.jpg"
)

# 부록에 담을 대상. 존재하는 것만 담는다.
INCLUDE_PATHS=(
  "dataset/out"
  "dataset/schema"
  "dataset/README.md"
  "dataset/build_morphology.py"
  "dataset/collect_timeseries.py"
  "dataset/export_cfd_pairs.py"
  "dataset/common.py"
  # out/ 안의 산출물을 만든 생성기도 함께 넣는다 — 생성기가 빠지면 재현이 불가능하다.
  "dataset/model_v3.py"               # summary_v3.md · v3_metrics.json · v3_convergence.csv
  "dataset/make_summary_morphology.py"  # summary_morphology.md · sampler_comparison.json
  "web/data"
  "README.md"
  "LICENSE-DATA"
  "fetch_data.py"
  "sources_nyc.py"
  "sites_config.py"
  "aqi.py"
  "verify_sites.py"
  "verify_aqi_parity.py"
)

# zip 에서 항상 털어낼 잡파일
EXCLUDE_GLOBS=(
  "*.DS_Store"
  "*/__pycache__/*"
  "*.pyc"
  "*/.gitkeep"
)

SELF_TEST=0
OUT=""
case "${1:-}" in
  --self-test) SELF_TEST=1 ;;
  "")          OUT="$ROOT/dist/city3DMap_appendix_$(date +%Y%m%d).zip" ;;
  -h|--help)   sed -n '2,20p' "$0"; exit 0 ;;
  *)           OUT="$1" ;;
esac

if [ "$SELF_TEST" -eq 1 ]; then
  TMPDIR_SELF="$(mktemp -d)"
  OUT="$TMPDIR_SELF/selftest.zip"
  trap 'rm -rf "$TMPDIR_SELF"' EXIT
fi

command -v zip >/dev/null 2>&1 || { echo "오류: zip 명령이 없다." >&2; exit 1; }
mkdir -p "$(dirname "$OUT")"
rm -f "$OUT"

# ─────────────────────────────────────────────────────────────
# 1) ATTRIBUTION.txt 생성 (LICENSE-DATA §5 와 동일 내용)
# ─────────────────────────────────────────────────────────────
STAGE="$(mktemp -d)"
ATTR="$STAGE/ATTRIBUTION.txt"
cat > "$ATTR" <<'ATTREOF'
city3DMap dataset — attribution
전체 조건은 동봉된 LICENSE-DATA 를 반드시 읽을 것.

[Seoul / Gangnam buildings]  ← ODbL 1.0 (share-alike). CC BY 로 재라이선스 불가.
Contains information from OpenStreetMap, which is made available here under the
Open Database License (ODbL) 1.0.  https://opendatacommons.org/licenses/odbl/1-0/
(c) OpenStreetMap contributors.
해당 파일: web/data/seoul_gangnam/buildings.json,
          dataset/out/seoul_gangnam_buildings.csv,
          dataset/out/seoul_gangnam_morphology.csv (+ .columns.json),
          dataset/out/cfd_pairs.csv, cfd_pairs_fields.npz,
          dataset/out/city_morphology_comparison.json

[Seoul / air quality]
출처: 서울열린데이터광장 (https://data.seoul.go.kr)
      실시간 자치구별 대기환경 현황(OA-1200), 공공누리 제1유형(출처표시).

[Seoul / district boundaries]
southkorea/seoul-maps (https://github.com/southkorea/seoul-maps), Apache License 2.0.

[New York City]  ← CC BY 4.0 로 배포
Source: NYC Open Data (https://data.cityofnewyork.us).
  Building Footprints (5zhs-2jue), Community Districts (5crt-au7u),
  NYCCAS Air Quality (c3uy-2p5r). Accessed 2026-08-07.
  Modifications: 반경 1.3 km 공간 필터, 피트→미터(x0.3048) 변환, 로컬 평면좌표 투영,
  외곽링만 추출, height_roof <= 0.5 m 인 29동에 9.9 m 대체값 적용.
  Provided "AS IS"; the City makes no warranty as to completeness or accuracy.

[Terrain]
United States 3DEP (formerly NED) and global GMTED2010 and SRTM terrain data
courtesy of the U.S. Geological Survey.

[Weather]
Data: NOAA / National Weather Service (api.weather.gov, station KLGA).
NWS material is not subject to copyright protection (17 U.S.C. 403).

[Satellite imagery]
NOT INCLUDED in this package. Esri World Imagery tiles are not redistributable
(Esri Web Site and Service Terms of Use). Run fetch_data.py to obtain them locally.
Source: Esri, Maxar, Earthstar Geographics, and the GIS User Community.

[품질 고지 — 라이선스와 별개의 필수 고지]
seoul_gangnam_buildings.csv 의 height_m 73.51%(3,361/4,572행)는 실측이 아니라
9.90 m 상수 대체값이다(OSM 태그 부재 시 3층 x 3.3 m 폴백).
nyc_bronx_buildings.csv 는 99.69%(9,210/9,239행)가 NYC height_roof 기반 사진측량 실측이다.
진단모델 파생 지표(ventilation_index 등)는 h0=110 m 정규화로 저층 도시에 편향돼 있다.
상세: dataset/README.md 8절.
ATTREOF

# ─────────────────────────────────────────────────────────────
# 2) zip 생성
# ─────────────────────────────────────────────────────────────
ZIP_ARGS=(-r -q "$OUT")
for p in "${INCLUDE_PATHS[@]}"; do
  [ -e "$p" ] && ZIP_ARGS+=("$p")
done
ZIP_ARGS+=(-x)
for g in "${FORBIDDEN_GLOBS[@]}"; do ZIP_ARGS+=("$g"); done
for g in "${EXCLUDE_GLOBS[@]}"; do ZIP_ARGS+=("$g"); done

zip "${ZIP_ARGS[@]}"
( cd "$STAGE" && zip -q "$OUT" "ATTRIBUTION.txt" )
rm -rf "$STAGE"

# ─────────────────────────────────────────────────────────────
# 3) 검증 — 금지 파일이 실제로 없는지 zip 을 다시 열어 확인
# ─────────────────────────────────────────────────────────────
LISTING="$(unzip -Z1 "$OUT")"
VIOLATION=0
while IFS= read -r name; do
  case "$name" in
    *satellite.jpg) echo "❌ 재배포 금지 파일이 포함됐다: $name" >&2; VIOLATION=1 ;;
  esac
done <<< "$LISTING"

if [ "$VIOLATION" -ne 0 ]; then
  rm -f "$OUT"
  echo "검증 실패 → zip 을 삭제했다." >&2
  exit 1
fi

# 반드시 들어 있어야 할 파일
for must in "LICENSE-DATA" "ATTRIBUTION.txt"; do
  grep -qx "$must" <<< "$LISTING" || {
    rm -f "$OUT"; echo "❌ 필수 파일 누락: $must" >&2; exit 1; }
done

N=$(wc -l <<< "$LISTING" | tr -d ' ')
SZ=$(wc -c < "$OUT" | tr -d ' ')
echo "✅ 검증 통과 — satellite.jpg 0건, LICENSE-DATA·ATTRIBUTION.txt 포함"
echo "   파일 수 : $N"
echo "   크기    : $SZ B"
echo "   경로    : $OUT"

if [ "$SELF_TEST" -eq 1 ]; then
  echo "   (self-test 모드 — 임시 zip 은 삭제된다)"
fi
