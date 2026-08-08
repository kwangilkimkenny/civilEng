"""검증용 건물 배치(높이격자 H[ny,nx], m) 생성."""
import json
import os
import numpy as np


def _grid(Lx, Ly, dx):
    nx, ny = int(round(Lx / dx)), int(round(Ly / dx))
    return np.zeros((ny, nx)), dx


def single_building(dx=3.0, Lx=480, Ly=360, h=60, w=60):
    H, _ = _grid(Lx, Ly, dx)
    ny, nx = H.shape
    cx, cy = nx // 2, ny // 2
    half = int(w / dx / 2)
    H[cy - half:cy + half, cx - half:cx + half] = h
    return H, dx, "단일건물(60m)"


def aligned_array(dx=3.0, Lx=600, Ly=480, h=40, w=36, gap=36, n=3):
    """바람(+x)과 정렬된 규칙배열 — AIJ Case B 계열."""
    H, _ = _grid(Lx, Ly, dx)
    ny, nx = H.shape
    bw = int(w / dx); bg = int(gap / dx); pitch = bw + bg
    total = n * pitch - bg
    sx = (nx - total) // 2; sy = (ny - total) // 2
    for r in range(n):
        for c in range(n):
            x0 = sx + c * pitch; y0 = sy + r * pitch
            H[y0:y0 + bw, x0:x0 + bw] = h
    return H, dx, f"정렬배열 {n}x{n}(40m)"


def staggered_array(dx=3.0, Lx=600, Ly=480, h=40, w=36, gap=36, n=3):
    H, _ = _grid(Lx, Ly, dx)
    ny, nx = H.shape
    bw = int(w / dx); bg = int(gap / dx); pitch = bw + bg
    total = n * pitch - bg
    sx = (nx - total) // 2; sy = (ny - total) // 2
    for r in range(n):
        off = (pitch // 2) if r % 2 else 0
        for c in range(n):
            x0 = sx + c * pitch + off; y0 = sy + r * pitch
            if x0 + bw < nx:
                H[y0:y0 + bw, x0:x0 + bw] = h
    return H, dx, f"엇갈림배열 {n}x{n}(40m)"


def street_canyon(dx=3.0, Lx=600, Ly=420, h=50, road=30):
    """바람과 정렬된 협곡(좌우 긴 블록) — 채널링 유발."""
    H, _ = _grid(Lx, Ly, dx)
    ny, nx = H.shape
    bw = int((Ly / 2 - road / 2) / dx)
    x0 = int(nx * 0.2); x1 = int(nx * 0.8)
    H[:bw, x0:x1] = h
    H[ny - bw:, x0:x1] = h
    return H, dx, "협곡(정렬)"


def gangnam_block(dx=4.0, span=520, src=None):
    """실제 강남 건물(buildings.json)에서 중심부 한 블록을 래스터화."""
    if src is None:
        src = os.path.join(os.path.dirname(__file__), "..", "..", "web", "data", "buildings.json")
    blds = json.load(open(src, encoding="utf-8"))
    half = span / 2
    sel = []
    for b in blds:
        fp = b["footprint"]
        cx = sum(p[0] for p in fp) / len(fp); cz = sum(p[1] for p in fp) / len(fp)
        if abs(cx) <= half and abs(cz) <= half:
            sel.append(b)
    nx = ny = int(round(span / dx))
    H = np.zeros((ny, nx))
    for b in sel:
        top = b.get("height", 12)
        xs = [p[0] for p in b["footprint"]]; zs = [p[1] for p in b["footprint"]]
        i0 = int((min(xs) + half) / dx); i1 = int((max(xs) + half) / dx)
        j0 = int((min(zs) + half) / dx); j1 = int((max(zs) + half) / dx)
        i0, i1 = max(0, i0), min(nx, i1 + 1); j0, j1 = max(0, j0), min(ny, j1 + 1)
        H[j0:j1, i0:i1] = np.maximum(H[j0:j1, i0:i1], top)
    return H, dx, f"강남 실제블록({len(sel)}동)"


ALL = {
    "single": single_building,
    "aligned": aligned_array,
    "staggered": staggered_array,
    "canyon": street_canyon,
    "gangnam": gangnam_block,
}
