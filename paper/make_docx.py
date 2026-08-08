"""논문.md → 논문.docx (pandoc 변환 + 그림 삽입 + 한글폰트 보정)."""
import os
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FIG = os.path.join(ROOT, "figures")
MD = os.path.join(HERE, "논문.md")
AUG = os.path.join(HERE, "_논문_with_figs.md")
DOCX = os.path.join(HERE, "논문.docx")

# (소제목에 포함된 문자열, 그 소제목 끝에 넣을 그림 md)
INSERTS = [
    ("### 3.1 2계층 시스템 설계", f"![그림 1. 시스템 구조 — 실시간 웹 시각화와 CFD 검증의 2계층]({FIG}/fig1_architecture.png)"),
    ("### 3.2 진단형 풍속 모델", f"![그림 2. 진단형 풍속 모델의 4개 지오메트리 항]({FIG}/fig2_model_schematic.png)"),
    ("### 4.1 정량 검증", f"![그림 3. 형상별 진단모델–CFD 검증 지표]({FIG}/fig3_validation_summary.png)\n\n"
                          f"![CFD(좌)와 진단모델(우)의 풍속비 비교 — 협곡 사례]({FIG}/validation_canyon.png)"),
    ("### 4.2 모델 개선", f"![그림 4. 풍상 정체 항 추가에 따른 상관 개선(v1→v2)]({FIG}/fig4_v1v2.png)"),
    ("### 4.3 풍환경 등급", f"![그림 5. 보행자 풍환경 등급 분류 비교]({FIG}/fig5_comfort.png)\n\n"
                            f"![그림 6. 풍속장–대기질 결합(오염 정체 잠재도)]({FIG}/fig6_coupling.png)"),
]


def build_augmented():
    lines = open(MD, encoding="utf-8").read().split("\n")
    # 각 소제목 다음의 '다음 ## 또는 ### 헤딩' 직전에 그림 삽입
    out = []
    i = 0
    pending = dict(INSERTS)
    active = None  # 현재 삽입 대기 중인 그림
    for idx, ln in enumerate(lines):
        # 새 헤딩을 만나면, 이전 active 그림을 먼저 토해냄
        is_head = ln.startswith("## ") or ln.startswith("### ")
        if is_head and active:
            out.append(""); out.append(active); out.append("")
            active = None
        out.append(ln)
        for key, img in INSERTS:
            if ln.strip().startswith(key):
                active = img
    if active:
        out.append(""); out.append(active); out.append("")
    open(AUG, "w", encoding="utf-8").write("\n".join(out))


def convert():
    subprocess.run([
        "pandoc", AUG, "-o", DOCX,
        "--from", "markdown", "--to", "docx",
        "--resource-path", ROOT, "--standalone",
    ], check=True, cwd=ROOT)


def postprocess(font="Malgun Gothic"):
    """한글(eastAsia) 폰트 + 표 그리드/테두리/셀너비 보정."""
    from docx import Document
    from docx.oxml.ns import qn
    from docx.oxml import OxmlElement
    doc = Document(DOCX)

    # 1) 폰트
    for st in doc.styles:
        try:
            rpr = st.element.get_or_add_rPr()
        except Exception:
            continue
        rfonts = rpr.find(qn("w:rFonts"))
        if rfonts is None:
            rfonts = rpr.makeelement(qn("w:rFonts"), {}); rpr.insert(0, rfonts)
        for a in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
            rfonts.set(qn(a), font)

    # 2) 표: tblGrid·테두리·셀너비 재구성
    for tbl in doc.tables:
        ncol = len(tbl.rows[0].cells)
        widths = [2800] + [(9200 - 2800) // (ncol - 1)] * (ncol - 1)
        tblel = tbl._tbl
        tblPr = tblel.tblPr
        tblW = tblPr.find(qn("w:tblW"))
        if tblW is None:
            tblW = OxmlElement("w:tblW"); tblPr.append(tblW)
        tblW.set(qn("w:type"), "pct"); tblW.set(qn("w:w"), "5000")     # 100% 폭
        old = tblPr.find(qn("w:tblBorders"))
        if old is not None:
            tblPr.remove(old)
        borders = OxmlElement("w:tblBorders")
        for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
            e = OxmlElement(f"w:{edge}")
            e.set(qn("w:val"), "single"); e.set(qn("w:sz"), "4"); e.set(qn("w:color"), "999999")
            borders.append(e)
        tblPr.append(borders)
        grid = tblel.find(qn("w:tblGrid"))
        if grid is None:
            grid = OxmlElement("w:tblGrid"); tblPr.addnext(grid)
        for gc in list(grid):
            grid.remove(gc)
        for w in widths:
            gc = OxmlElement("w:gridCol"); gc.set(qn("w:w"), str(w)); grid.append(gc)
        for row in tbl.rows:
            for i, cell in enumerate(row.cells):
                tcPr = cell._tc.get_or_add_tcPr()
                tcW = tcPr.find(qn("w:tcW"))
                if tcW is None:
                    tcW = OxmlElement("w:tcW"); tcPr.append(tcW)
                tcW.set(qn("w:type"), "dxa")
                tcW.set(qn("w:w"), str(widths[i] if i < len(widths) else widths[-1]))

    doc.save(DOCX)


if __name__ == "__main__":
    build_augmented(); print("증강 md 생성")
    convert(); print("pandoc 변환 완료")
    postprocess(); print("폰트+표 보정 완료")
    os.remove(AUG)
    print("저장:", DOCX)
