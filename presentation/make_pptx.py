"""KSEF 발표자료(pptx) 생성 — 핵심 도식 임베드."""
import os
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.dml.color import RGBColor

HERE = os.path.dirname(__file__)
FIG = os.path.join(HERE, "..", "figures")
ROOT = os.path.join(HERE, "..")

NAVY = RGBColor(0x0E, 0x1B, 0x2E)
BLUE = RGBColor(0x25, 0x63, 0xEB)
GREEN = RGBColor(0x00, 0xA3, 0x6C)
DARK = RGBColor(0x1F, 0x2A, 0x37)
GRAY = RGBColor(0x64, 0x74, 0x8B)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
LIGHT = RGBColor(0xF1, 0xF5, 0xF9)
FONT = "Apple SD Gothic Neo"

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
SW, SH = prs.slide_width, prs.slide_height
BLANK = prs.slide_layouts[6]


def _set(tf, size, color, bold=False, align=PP_ALIGN.LEFT):
    for p in tf.paragraphs:
        p.alignment = align
        for r in p.runs:
            r.font.size = Pt(size); r.font.bold = bold
            r.font.color.rgb = color; r.font.name = FONT


def bg(slide, color):
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = color


def textbox(slide, x, y, w, h, text, size, color, bold=False, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP):
    tb = slide.shapes.add_textbox(x, y, w, h); tf = tb.text_frame
    tf.word_wrap = True; tf.vertical_anchor = anchor
    lines = text.split("\n")
    tf.text = lines[0]
    for ln in lines[1:]:
        p = tf.add_paragraph(); p.text = ln
    _set(tf, size, color, bold, align)
    return tb


def bullets(slide, x, y, w, h, items, size=18, color=DARK):
    tb = slide.shapes.add_textbox(x, y, w, h); tf = tb.text_frame; tf.word_wrap = True
    for i, (txt, lvl) in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = ("•  " if lvl == 0 else "–  ") + txt
        p.level = lvl
        for r in p.runs:
            r.font.size = Pt(size - lvl * 2); r.font.name = FONT
            r.font.color.rgb = color if lvl == 0 else GRAY
            r.font.bold = (lvl == 0)
        p.space_after = Pt(6)
    return tb


def header(slide, title, idx):
    bar = slide.shapes.add_shape(1, 0, 0, SW, Inches(1.15))
    bar.fill.solid(); bar.fill.fore_color.rgb = NAVY; bar.line.fill.background()
    textbox(slide, Inches(0.5), Inches(0.18), Inches(11.5), Inches(0.8), title, 26, WHITE, True,
            anchor=MSO_ANCHOR.MIDDLE)
    textbox(slide, Inches(12.2), Inches(0.18), Inches(0.9), Inches(0.8), f"{idx:02d}", 16, BLUE, True,
            anchor=MSO_ANCHOR.MIDDLE)


def pic_fit(slide, path, x, y, w, h):
    """이미지를 (w,h) 박스에 비율유지로 맞춰 중앙배치."""
    from PIL import Image
    iw, ih = Image.open(path).size
    box_ar, im_ar = w / h, iw / ih
    if im_ar > box_ar:
        nw = w; nh = int(w / im_ar)
    else:
        nh = h; nw = int(h * im_ar)
    slide.shapes.add_picture(path, x + (w - nw) // 2, y + (h - nh) // 2, nw, nh)


def content(idx, title, items, img=None, img_side="right"):
    s = prs.slides.add_slide(BLANK); bg(s, LIGHT); header(s, title, idx)
    if img:
        if img_side == "right":
            bullets(s, Inches(0.5), Inches(1.5), Inches(5.6), Inches(5.6), items, 17)
            pic_fit(s, img, Inches(6.4), Inches(1.4), Inches(6.5), Inches(5.6))
        else:
            pic_fit(s, img, Inches(0.4), Inches(1.4), Inches(6.6), Inches(5.6))
            bullets(s, Inches(7.3), Inches(1.5), Inches(5.6), Inches(5.6), items, 17)
    else:
        bullets(s, Inches(0.8), Inches(1.6), Inches(11.7), Inches(5.4), items, 19)
    return s


# 1. 표지
s = prs.slides.add_slide(BLANK); bg(s, NAVY)
strip = s.shapes.add_shape(1, 0, Inches(4.6), SW, Inches(0.12))
strip.fill.solid(); strip.fill.fore_color.rgb = BLUE; strip.line.fill.background()
textbox(s, Inches(0.8), Inches(1.7), Inches(11.7), Inches(2.4),
        "건물 지오메트리 기반 경량 진단형 풍속·환기 모델의\n브라우저 실시간 구현과 CFD·풍환경기준 검증",
        34, WHITE, True)
textbox(s, Inches(0.8), Inches(3.7), Inches(11.7), Inches(0.8),
        "도시 바람–대기질 결합 시각화와 교육적 활용", 20, RGBColor(0x9C, 0xC2, 0xFF))
textbox(s, Inches(0.8), Inches(5.0), Inches(11.7), Inches(1.2),
        "융합 부문 (지구과학 × 환경 × 컴퓨터과학)\nKSEF 과학전람회", 18, LIGHT)

# 2. 배경/문제
content(2, "연구 배경과 문제", [
    ("건물 형태는 보행자 바람을 가속·감속 → 환기·대기오염 정체에 큰 영향", 0),
    ("그러나 평가 도구의 한계:", 0),
    ("CFD: 정확하나 단일 블록에 수십 GPU·시간 → 실시간·교육 부적합", 1),
    ("웹 3D 대기질 도구: 대부분 '바람장'을 포함하지 않음", 1),
    ("오염확산 디지털트윈: HPC(4×H100 GPU)에 의존", 1),
    ("→ 누구나 브라우저에서 도시형태–바람–대기질을 실시간 탐색할 도구 부재", 0),
])

# 3. 연구질문·가설
content(3, "연구 질문과 가설", [
    ("RQ1. 학습데이터 없이 건물 형태만으로 푸는 진단형 풍속모델이 CFD를 얼마나 재현하는가?", 0),
    ("RQ2. 이를 대기질·환기와 결합한 실시간 웹 도구로 만들 수 있는가? 교육 가치는?", 0),
    ("H1. 풍속 변화의 '방향'은 높게 일치하나, 와류 지배 밀집역은 셀단위 정확도 낮을 것", 0),
    ("H2. 물리 기반 항(풍상 정체) 추가 시 CFD 상관이 향상될 것", 0),
])

# 4. 선행연구·공백
content(4, "선행연구와 연구공백", [
    ("웹 3D + 대기질 디지털트윈 → 바람장 결여 [2]", 0),
    ("빠른 풍속 추정: 진단형(QUIC-URB)[8], 형태계수[15], ML 대리모델[3,9]", 0),
    ("ML은 CFD 학습데이터 필수·현실형태 R²↓0.65·점단위 검증 공백 [3,11]", 1),
    ("표준 검증셋 AIJ(풍속·농도)[16], CFD–풍동 r=0.72~0.82 [18]", 0),
    ("인터랙티브 3D는 학습전이↑·인지부하↓ (η²=0.68) [13]", 0),
    ("[공백] 경량모델 × 브라우저 실시간 × 바람–대기질 결합 × 정량검증 = 미수행", 0),
])

# 5. 시스템 구조
content(5, "시스템 구조 — 2계층", [
    ("공개 데이터: OSM·지형DEM·위성·실시간 대기질(25개 구)", 0),
    ("상단: three.js 실시간 웹 시각화", 0),
    ("하단: 자체 2D CFD 검증 엔진", 0),
    ("동일 형상·격자로 진단모델을 정량 검증", 1),
], img=os.path.join(FIG, "fig1_architecture.png"), img_side="right")

# 6. 진단모델
content(6, "진단형 풍속 모델 (4개 지오메트리 항)", [
    ("S = U/U₀ = clip[1 + a_ch·Conf − a_wk·Wake − a_st·Stag + a_rf·Roof]", 0),
    ("Wake: 후류 감속 / Stag: 풍상 정체(v2 신설)", 0),
    ("Conf: 측면 협착·모서리 가속 / Roof: 옥상 가속", 0),
    ("보행자·중층·옥상 3개 높이 슬라이스", 0),
    ("격자당 국소연산 O(N) → 브라우저 실시간 >30fps", 0),
], img=os.path.join(FIG, "fig2_model_schematic.png"), img_side="right")

# 7. 검증 방법
content(7, "검증 방법 — 자체 2D CFD", [
    ("2D 비압축성 Navier–Stokes (투영법 + Brinkman 침지경계)", 0),
    ("압력 Poisson 연산자 1회 LU분해 재사용 → 빠른 정상상태 적분", 0),
    ("5개 형상: 단일건물·정렬배열·엇갈림배열·협곡·강남 실제블록", 0),
    ("지표: Pearson r·FAC2·방향 일치율·후류 재현율·풍환경 등급", 0),
    ("ML 연구의 '점단위 정량검증 공백'을 메우는 방법론", 0),
])

# 8. 검증 결과
content(8, "검증 결과 — 방향 79% 일치, 협곡 r=0.76", [
    ("풍속 변화의 '방향'(가속/감속) 평균 79% 일치, FAC2 0.86", 0),
    ("단일건물·협곡에서 우수 (협곡 r=0.76, 후류재현 0.92)", 0),
    ("밀집 배열은 셀단위 상관 낮음 (r≈0.2) → H1 지지", 0),
    ("→ 적용 한계(validity envelope)를 정량 규명", 0),
], img=os.path.join(FIG, "fig3_validation_summary.png"), img_side="right")

# 9. 모델 개선
content(9, "검증→개선: 풍상 정체 항 추가 (v1→v2)", [
    ("검증 그림에서 CFD의 '풍상 정체역'이 초기모델에 없음을 발견", 0),
    ("정체 항 추가 → 상관 향상 (단일 0.28→0.33, 협곡 0.73→0.76)", 0),
    ("CFD 보정계수(0.44, 0.81) ≈ 배포 파라미터(0.42, 0.85)", 0),
    ("→ 직관 설계 모델의 물리적 타당성 입증 (H2 지지)", 0),
], img=os.path.join(FIG, "fig4_v1v2.png"), img_side="right")

# 10. 풍환경 등급
content(10, "풍환경 등급 분류 (NEN 8100 단순화)", [
    ("풍속비를 정온·쾌적·주의·강풍 4등급으로 분류", 0),
    ("협곡에서 CFD와 진단모델의 등급지도가 유사", 0),
    ("보행자 안전·쾌적성 평가에 직접 활용", 0),
], img=os.path.join(FIG, "fig5_comfort.png"), img_side="right")

# 11. 바람–대기질 결합
content(11, "바람–대기질 결합 (C ∝ 1/U)", [
    ("OSPM형 원리: 국소 농도 ∝ 1/환기풍속", 0),
    ("저풍속(정체) 구역 = 오염 축적 잠재역으로 가시화", 0),
    ("강남 실제블록에 적용 — 도심 정체역 식별", 0),
], img=os.path.join(FIG, "fig6_coupling.png"), img_side="right")

# 12. 실시간 데모
content(12, "실시간 웹 도구 — 풍속변화 히트맵", [
    ("건물 4,625동·지형·위성과 함께 노트북 브라우저 실시간 구동", 0),
    ("풍향 변경 시 풍속 히트맵 즉시 재계산", 0),
    ("대기질 색안개·공기흐름 파티클과 결합", 0),
    ("교육·도시계획 스크리닝 도구로 활용", 0),
], img=os.path.join(ROOT, "preview-windspeed.png"), img_side="right")

# 13. 한계·향후
content(13, "한계와 향후 과제 (정직한 평가)", [
    ("검증 기준이 2D 층류 CFD → 3D 환기(skimming flow) 미표현", 0),
    ("실제 2D는 '밀도↑→환기↑' 비물리 경향 → 3D CFD 필요(한계 명시)", 1),
    ("진단모델은 밀집·이질 배열에서 셀단위 정확도 낮음", 0),
    ("교육효과 실험은 도구 설계 완료, 피험자 측정은 후속", 0),
    ("향후: OpenFOAM·AIJ 풍동 검증, 기상청 실측 연동, 교육효과 측정", 0),
])

# 14. 결론
s = content(14, "결론과 기여", [
    ("CFD·HPC 없이 도시 바람–대기질–3D를 결합한 첫 브라우저 실시간 시스템", 0),
    ("빠른 풍속 추정의 점단위 정량 검증 방법론 제시", 0),
    ("검증→결함발견→개선→재검증의 과학적 방법 수행", 0),
    ("방향 79% 일치·협곡 r=0.76, 보정계수=배포값으로 타당성 입증", 0),
    ("도시환경 융합 이해를 돕는 검증된·접근가능한·교육적 도구", 0),
])

out = os.path.join(HERE, "KSEF_발표자료.pptx")
prs.save(out)
print("저장:", out, "| 슬라이드", len(prs.slides._sldIdLst))
