"""
EPA AQI(Air Quality Index) 변환 모듈.

두 사이트(서울/뉴욕)는 서로 다른 대기질 지수 체계를 쓴다.
  · 서울 : CAI(통합대기환경지수, 한국 환경부)
  · 뉴욕 : 연평균/계절평균 농도(NYCCAS) — 지수 자체가 없음
같은 색 스케일로 나란히 비교하려면 **공통 척도**가 필요하므로,
양쪽 원시 농도를 미국 EPA AQI(0~500)로 정규화한다.

구간표 출처(2026-08 확인):
  · EPA "Technical Assistance Document for the Reporting of Daily Air Quality
    – the Air Quality Index (AQI)", Table 6
    https://document.airnow.gov/technical-assistance-document-for-the-reporting-of-daily-air-quailty.pdf
  · PM2.5 2024 개정(2024-05-06 시행): AQI 50 = 9.0 ㎍/㎥ (기존 12.0에서 하향),
    AQI 200/300/500 = 125.4 / 225.4 / 325.4 ㎍/㎥
    https://www.epa.gov/system/files/documents/2024-02/pm-naaqs-air-quality-index-fact-sheet.pdf
  · 요약 대조표 https://aqihub.info/indices/us
  · EPA 현행 구간표(2026-08 재확인): 최상위 등급은 301-400 / 401-500 로 나누지 않고
    **301-500 한 구간**으로 통합되어 있다. https://aqs.epa.gov/aqsweb/documents/codetables/aqi_breakpoints.html

**이 파일이 저장소 유일의 AQI 구현이다**(단일 진실원천).
  · dataset/common.py, dataset/collect_timeseries.py 는 이 모듈을 import 한다.
  · web/util.js 는 ES 모듈이라 import 할 수 없어 표를 복제해 두었고,
    verify_aqi_parity.py 가 전 구간 수치 스윕으로 두 구현의 동치를 강제한다.
  · 반올림은 JS `Math.round`(=half-up)와 동일하게 floor(a+0.5) 를 쓴다.
    파이썬 기본 round() 는 은행가반올림이라 o3=72 등에서 1 만큼 어긋난다.

**단위 규약**(계약 4의 districts.json 저장 단위와 동일):
  pm25, pm10 -> ㎍/㎥ | o3, no2, so2 -> ppb | co -> ppm
EPA 원표는 O3/CO를 ppm으로 쓰므로 여기서는 ppb로 환산해 적어 두었다.
"""

import math

# ---------------------------------------------------------------- 구간표
# (C_low, C_high, I_low, I_high)
AQI_BREAKPOINTS = {
    # PM2.5 24시간 평균, ㎍/㎥ — 2024 개정판
    "pm25": [
        (0.0, 9.0, 0, 50),
        (9.1, 35.4, 51, 100),
        (35.5, 55.4, 101, 150),
        (55.5, 125.4, 151, 200),
        (125.5, 225.4, 201, 300),
        (225.5, 325.4, 301, 500),   # 2024 개정: Hazardous 한 구간으로 통합
    ],
    # PM10 24시간 평균, ㎍/㎥
    "pm10": [
        (0, 54, 0, 50),
        (55, 154, 51, 100),
        (155, 254, 101, 150),
        (255, 354, 151, 200),
        (355, 424, 201, 300),
        (425, 604, 301, 500),   # EPA 현행: Hazardous 단일 구간
    ],
    # O3 8시간 평균, ppb (EPA 원표 0.000~0.200 ppm)
    "o3": [
        (0, 54, 0, 50),
        (55, 70, 51, 100),
        (71, 85, 101, 150),
        (86, 105, 151, 200),
        (106, 200, 201, 300),
    ],
    # NO2 1시간 평균, ppb
    "no2": [
        (0, 53, 0, 50),
        (54, 100, 51, 100),
        (101, 360, 101, 150),
        (361, 649, 151, 200),
        (650, 1249, 201, 300),
        (1250, 2049, 301, 500),
    ],
    # SO2 1시간 평균(ppb). AQI 200 초과 구간은 EPA 규정상 24시간 평균으로 전환하지만,
    # 본 프로젝트는 단일 계열만 다루므로 연속 구간으로 이어 붙였다.
    "so2": [
        (0, 35, 0, 50),
        (36, 75, 51, 100),
        (76, 185, 101, 150),
        (186, 304, 151, 200),
        (305, 604, 201, 300),
        (605, 1004, 301, 500),
    ],
    # CO 8시간 평균, ppm
    "co": [
        (0.0, 4.4, 0, 50),
        (4.5, 9.4, 51, 100),
        (9.5, 12.4, 101, 150),
        (12.5, 15.4, 151, 200),
        (15.5, 30.4, 201, 300),
        (30.5, 50.4, 301, 500),
    ],
}

# O3 는 0.125 ppm(125 ppb) 이상에서 1시간 기준표를 병행 적용한다(EPA 규정).
# 8시간 표가 끝나는 200 ppb 초과 값은 이 표로 처리한다.
O3_1H_BREAKPOINTS = [
    (125, 164, 101, 150),
    (165, 204, 151, 200),
    (205, 404, 201, 300),
    (405, 604, 301, 500),
]

# EPA 보고 규칙상의 절단(truncation) 자릿수
_ROUND = {"pm25": 1, "pm10": 0, "o3": 0, "no2": 0, "so2": 0, "co": 1}

# 4등급 축약(EPA 6단계 → 프로젝트 공통 4단계)
GRADES = [
    (50, 0, "좋음", "Good"),
    (100, 1, "보통", "Moderate"),
    (150, 2, "나쁨", "Unhealthy for Sensitive Groups"),
    (500, 3, "매우나쁨", "Unhealthy or Worse"),
]


def _truncate(metric, v):
    """EPA 보고 규칙: 지표별 자릿수로 절단(반올림 아님)."""
    d = _ROUND.get(metric, 1)
    f = 10 ** d
    return int(v * f) / f


def _round_half_up(a):
    """JS Math.round 와 동일한 half-up 반올림.

    파이썬 내장 round() 는 은행가반올림이라 .5 에서 짝수로 내려간다.
    o3=72ppb -> 104.5 를 py round 는 104, JS Math.round 는 105 로 만들어
    같은 데이터에 두 개의 AQI 가 생긴다. floor(a+0.5) 로 통일한다.
    """
    return int(math.floor(a + 0.5))


def _lookup(table, c):
    """절단된 농도 c 를 구간표에 대입. 표 상한 초과면 None(호출부에서 500 클램프)."""
    for lo, hi, ilo, ihi in table:
        if c > hi:
            continue
        if c < lo:                      # 구간 사이(절단 규칙상 정상적으로는 미발생)
            return float(ilo)
        return ilo + (ihi - ilo) * (c - lo) / (hi - lo) if hi > lo else float(ilo)
    return None


def aqi_from(metric, value):
    """농도 -> EPA AQI(0~500 정수). 지표 미지원/결측/음수면 None.

    표 상한을 넘는 값은 web/util.js 와 동일하게 500 으로 클램프한다
    (EPA 는 외삽을 허용하지만 색스케일 안정성을 우선).
    """
    if value is None or metric not in AQI_BREAKPOINTS:
        return None
    try:
        c = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(c) or c < 0:
        return None
    c = _truncate(metric, c)
    table = AQI_BREAKPOINTS[metric]
    if metric == "o3" and c > table[-1][1]:
        table = O3_1H_BREAKPOINTS       # 8시간 표를 벗어나면 1시간 표로
    a = _lookup(table, c)
    return 500 if a is None else _round_half_up(a)


def overall_aqi(values):
    """지표 dict -> (종합 AQI, 결정지표). EPA 규칙: 지표별 AQI의 최댓값."""
    best, key = None, None
    for m in ("pm25", "pm10", "o3", "no2", "so2", "co"):
        a = aqi_from(m, values.get(m))
        if a is not None and (best is None or a > best):
            best, key = a, m
    return best, key


def grade_from_aqi(aqi):
    """AQI -> (order 0..3, 한글라벨, 영문라벨). None 이면 (-1, '', '')."""
    if aqi is None:
        return -1, "", ""
    for hi, order, ko, en in GRADES:
        if aqi <= hi:
            return order, ko, en
    return 3, "매우나쁨", "Unhealthy or Worse"


# ---------------------------------------------------------------- 자체 검증
if __name__ == "__main__":
    # EPA 공식 예시 및 구간 경계값 검증
    cases = [
        ("pm25", 9.0, 50), ("pm25", 9.1, 51), ("pm25", 35.4, 100),
        ("pm25", 35.5, 101), ("pm25", 55.4, 150), ("pm25", 225.5, 301),
        # 2024 개정 확인용: 12.0 ㎍/㎥ 는 구표(AQI 50 = 12.0)에서 51, 신표에서 56
        ("pm25", 12.0, 56),
        ("pm10", 54, 50), ("pm10", 155, 101), ("pm10", 604, 500),
        ("o3", 54, 50), ("o3", 70, 100), ("o3", 85, 150), ("o3", 105, 200),
        ("no2", 53, 50), ("no2", 100, 100), ("no2", 360, 150),
        ("so2", 35, 50), ("so2", 75, 100),
        ("co", 4.4, 50), ("co", 9.4, 100),
        # --- EPA 현행 최상위 단일구간(301-500) 검증 ---
        ("pm10", 425, 301), ("pm10", 505, 390),
        ("no2", 1250, 301), ("no2", 1385, 335), ("no2", 2049, 500),
        ("so2", 605, 301), ("so2", 1004, 500),
        ("co", 30.5, 301), ("co", 50.4, 500),
        # --- 반올림: JS Math.round(half-up) 와 동일해야 한다 ---
        ("o3", 72, 105),        # 101 + 49*(1/14) = 104.5 → 105 (py round 면 104)
        ("co", 1.1, 13),        # 12.5 → 13 (py round 면 12)
        # --- O3 8시간표 상한(200ppb) 초과 → 1시간표 대체 ---
        ("o3", 210, 203), ("o3", 250, 223),
        # --- 표 상한 초과 → 500 클램프(util.js 와 동일) ---
        ("pm25", 325.5, 500), ("pm10", 700, 500), ("o3", 700, 500),
        # --- 절단 규칙: 반올림이 아니라 버림 ---
        ("pm25", 9.09, 50), ("pm10", 54.9, 50),
    ]
    ok = True
    for m, v, want in cases:
        got = aqi_from(m, v)
        flag = "OK " if got == want else "FAIL"
        if got != want:
            ok = False
        print(f"  {flag} aqi_from({m!r}, {v}) = {got} (기대 {want})")
    # 실데이터 감각 확인
    print("\n  서울 종로구(예): pm10=15, pm25=9, o3=53ppb, no2=10ppb, so2=2ppb, co=0.3ppm")
    seoul = {"pm10": 15, "pm25": 9, "o3": 53, "no2": 10, "so2": 2, "co": 0.3}
    print("   ->", overall_aqi(seoul), grade_from_aqi(overall_aqi(seoul)[0]))
    print("  브롱크스 CD2(2024): pm25=7.22, no2=17, o3=30")
    nyc = {"pm25": 7.22, "no2": 17.0, "o3": 30.0}
    print("   ->", overall_aqi(nyc), grade_from_aqi(overall_aqi(nyc)[0]))
    print("\n전체", "통과" if ok else "실패")
