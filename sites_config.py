"""
멀티사이트 정의. 수집기(fetch_data.py)와 프론트(web/data/sites.json)가 공유한다.

내부키(_ 로 시작하지 않지만 SITE_PUBLIC_KEYS 에 없는 키)는 수집 파이프라인 전용이며
sites.json 에는 기록되지 않는다.

좌표계 메모:
  · center       건물 3D 씬의 원점(로컬 미터 0,0)
  · air_center   대기환경 씬의 원점. 서울은 시청(서울 전역을 담기 위함),
                 뉴욕은 사이트 중심과 동일.
landmarks 의 outside 플래그는 fetch_data.py 에서 radius_m 기준으로 자동 계산한다.
"""

# sites.json 에 그대로 기록할 공개 필드(계약 2)
SITE_PUBLIC_KEYS = ("id", "label", "labelEn", "flag", "center", "radius_m",
                    "airLabel", "airUnitName", "airMeasure", "buildingTitle",
                    "landmarks", "windSource")

SITES = [
    {
        "id": "seoul_gangnam",
        "label": "서울 강남역",
        "labelEn": "Gangnam, Seoul",
        "flag": "KR",
        "center": {"lat": 37.4979, "lon": 127.0276},
        "radius_m": 1300,
        "airLabel": "서울 25개 자치구",
        "airUnitName": "자치구",
        "airMeasure": "realtime",
        "buildingTitle": "강남역 3D 지형도",
        "landmarks": [
            {"name": "강남역", "nameEn": "Gangnam Stn.", "lat": 37.4979, "lon": 127.0276},
            {"name": "강남파이낸스센터", "nameEn": "Gangnam Finance Center", "lat": 37.5005, "lon": 127.0269},
            {"name": "삼성타운", "nameEn": "Samsung Town", "lat": 37.4954, "lon": 127.0332},
            {"name": "역삼역", "nameEn": "Yeoksam Stn.", "lat": 37.5006, "lon": 127.0365},
            {"name": "신논현역", "nameEn": "Sinnonhyeon Stn.", "lat": 37.5045, "lon": 127.0250},
            {"name": "교보타워사거리", "nameEn": "Kyobo Tower Jct.", "lat": 37.5041, "lon": 127.0243},
        ],
        "windSource": None,
        # --- 수집 파이프라인 전용 ---
        "buildings_source": "osm_overpass",
        "air_source": "seoul_odp",
        "air_center": {"lat": 37.5665, "lon": 126.9780},
        "terrain_zoom": 14,
        "sat_zoom": 17,
    },
    {
        "id": "nyc_bronx",
        "label": "뉴욕 브롱크스",
        "labelEn": "The Bronx, NYC",
        "flag": "US",
        "center": {"lat": 40.8447819, "lon": -73.8648268},
        "radius_m": 1300,
        "airLabel": "브롱크스 12개 커뮤니티 디스트릭트",
        "airUnitName": "커뮤니티 디스트릭트",
        "airMeasure": "annual_mean",
        "buildingTitle": "브롱크스 3D 지형도",
        # 반경 1300m 밖 랜드마크(양키스타디움 등)는 outside=true 로 자동 표기된다.
        "landmarks": [
            {"name": "밴 네스트", "nameEn": "Van Nest", "lat": 40.8430, "lon": -73.8670},
            {"name": "브롱크스파크이스트역", "nameEn": "Bronx Park East Stn.", "lat": 40.8484, "lon": -73.8686},
            {"name": "브롱크스강", "nameEn": "Bronx River", "lat": 40.8450, "lon": -73.8730},
            {"name": "브롱크스 동물원", "nameEn": "Bronx Zoo", "lat": 40.8506, "lon": -73.8770},
            {"name": "웨스트팜스 스퀘어", "nameEn": "West Farms Square", "lat": 40.8402, "lon": -73.8800},
            {"name": "양키 스타디움", "nameEn": "Yankee Stadium", "lat": 40.8296, "lon": -73.9262},
        ],
        "windSource": "nws:KLGA",
        # --- 수집 파이프라인 전용 ---
        "buildings_source": "nyc_socrata",
        "air_source": "nyc_nyccas",
        "air_center": {"lat": 40.8447819, "lon": -73.8648268},
        "terrain_zoom": 14,
        "sat_zoom": 17,
    },
]

SITE_BY_ID = {s["id"]: s for s in SITES}
SITE_IDS = [s["id"] for s in SITES]


def get_site(site_id):
    """사이트 정의 조회. 없으면 SystemExit."""
    s = SITE_BY_ID.get(site_id)
    if s is None:
        raise SystemExit(f"알 수 없는 사이트 id: {site_id!r} (가능: {', '.join(SITE_IDS)})")
    return s


def public_site(site, landmarks=None):
    """sites.json 에 기록할 공개 필드만 추린 dict."""
    out = {k: site[k] for k in SITE_PUBLIC_KEYS if k in site}
    if landmarks is not None:
        out["landmarks"] = landmarks
    return out


# 서울 자치구 한글->영문 표기(districts.json 의 nameEn)
SEOUL_GU_EN = {
    "종로구": "Jongno-gu", "중구": "Jung-gu", "용산구": "Yongsan-gu",
    "성동구": "Seongdong-gu", "광진구": "Gwangjin-gu", "동대문구": "Dongdaemun-gu",
    "중랑구": "Jungnang-gu", "성북구": "Seongbuk-gu", "강북구": "Gangbuk-gu",
    "도봉구": "Dobong-gu", "노원구": "Nowon-gu", "은평구": "Eunpyeong-gu",
    "서대문구": "Seodaemun-gu", "마포구": "Mapo-gu", "양천구": "Yangcheon-gu",
    "강서구": "Gangseo-gu", "구로구": "Guro-gu", "금천구": "Geumcheon-gu",
    "영등포구": "Yeongdeungpo-gu", "동작구": "Dongjak-gu", "관악구": "Gwanak-gu",
    "서초구": "Seocho-gu", "강남구": "Gangnam-gu", "송파구": "Songpa-gu",
    "강동구": "Gangdong-gu",
}
