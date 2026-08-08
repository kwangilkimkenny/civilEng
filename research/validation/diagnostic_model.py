"""
진단형(diagnostic) 풍속 모델 — 웹앱(airOverlay.js)의 speedupAt 로직을 Python 으로 포팅·형식화.

입력: 건물 옥상고도 격자 H[ny,nx] (m), 격자간격 dx (m/cell), 풍향, 슬라이스 높이.
출력: 무차원 풍속비 S = U/U0 격자 (자유류=1.0).

모델 구성 (QUIC-URB 계열 경험식의 경량화):
  S = clip(1 + a_ch·Conf − a_wk·Shelter + a_rf·Roof, S_min, S_max)
   · Shelter (후류 감속): 풍상으로 레이마칭, 슬라이스보다 높은 건물에 가려지면
       Shelter = max(0,(L_w−d)/L_w)·min(1, Δh/h0),  L_w = k_w·Δh   (후류길이 ≈ 8·Δh)
   · Conf  (측면 협착 가속): 풍향 직교 양측면의 건물까지 거리 latL,latR (상한 C)
       Conf = (1−latL/C)+(1−latR/C)            (0~2; 협곡·협착부에서 큼)
   · Roof  (옥상 가속): 슬라이스가 지붕 바로 위 r_h 이내면 가속
"""
import numpy as np

# --- 모델 파라미터 (형식화: 논문에 명시) -----------------------------------
P = dict(
    a_ch=0.42,      # 협착 가속 계수
    a_wk=0.85,      # 후류 감속 계수
    a_st=0.60,      # 풍상 정체(stagnation) 감속 계수  [v2 추가]
    a_rf=0.34,      # 옥상 가속 계수
    k_w=8.0,        # 후류길이/Δh 비
    k_s=2.2,        # 풍상 정체역 길이/Δh 비  [v2 추가]
    h0=110.0,       # 감속 정규화 높이 (m)
    C=75.0,         # 측면 협착 판정거리 (m)
    r_h=22.0,       # 옥상 가속 영향두께 (m)
    L_up=320.0,     # 상류 탐색거리 (m)
    L_dn=180.0,     # 하류(정체) 탐색거리 (m)  [v2 추가]
    d_step=14.0,    # 상류 탐색 간격 (m)
    lat_step=9.0,   # 측면 탐색 간격 (m)
    S_min=0.05, S_max=2.2,
)


def _make_sampler(H, dx):
    ny, nx = H.shape

    def at(x, y):
        """물리좌표 (x,y) m 에서 건물고도 bilinear 샘플 (격자 밖=0)."""
        fx, fy = x / dx, y / dx
        i, j = int(np.floor(fx)), int(np.floor(fy))
        if i < 0 or j < 0 or i >= nx - 1 or j >= ny - 1:
            if 0 <= i < nx and 0 <= j < ny:
                return H[j, i]
            return 0.0
        tx, ty = fx - i, fy - j
        a = H[j, i] * (1 - tx) + H[j, i + 1] * tx
        b = H[j + 1, i] * (1 - tx) + H[j + 1, i + 1] * tx
        return a * (1 - ty) + b * ty
    return at


def speedup_field(H, dx, wind_dir_deg=270.0, slice_h=2.0, p=P):
    """진단모델 풍속비 격자 S[ny,nx]. 건물내부(슬라이스보다 높음)는 NaN.

    wind_dir_deg: 바람이 불어오는 방향(기상 관례, 0=북에서). 격자 +x=동,+y=북 가정.
    """
    ny, nx = H.shape
    at = _make_sampler(H, dx)
    r = np.deg2rad(wind_dir_deg)
    # 불어'가는' 방향 (downwind). 기상풍향: 바람이 오는 쪽 → 가는 방향은 반대.
    wx, wy = -np.sin(r), -np.cos(r)
    ux, uy = -wx, -wy            # 상류(풍상)
    px, py = -wy, wx             # 풍향 직교
    blk = slice_h + 4.0
    S = np.full((ny, nx), np.nan)
    for j in range(ny):
        y = (j + 0.5) * dx
        for i in range(nx):
            x = (i + 0.5) * dx
            if H[j, i] > slice_h:        # 마스크는 셀 정확값(CFD 와 동일 기준)
                continue
            here = at(x, y)              # 옥상가속 판정용 bilinear 샘플
            # 후류(풍하측 감속): 상류로 마칭, 건물에 가려지면 감속
            shelter = 0.0
            d = p['d_step']
            while d <= p['L_up']:
                h = at(x + ux * d, y + uy * d)
                if h > blk:
                    dh = h - slice_h
                    Lw = p['k_w'] * dh
                    shelter = max(0.0, (Lw - d) / Lw) * min(1.0, dh / p['h0'])
                    break
                d += p['d_step']
            # 풍상 정체(stagnation): 하류로 마칭, 건물 앞 정체역이면 감속  [v2]
            stag = 0.0
            d = p['d_step']
            while d <= p['L_dn']:
                h = at(x + wx * d, y + wy * d)
                if h > blk:
                    dh = h - slice_h
                    Ls = p['k_s'] * dh
                    stag = max(0.0, (Ls - d) / Ls) * min(1.0, dh / p['h0'])
                    break
                d += p['d_step']
            # 측면 협착
            C = p['C']
            latL = latR = C
            d = p['lat_step']
            while d <= C:
                if at(x + px * d, y + py * d) > blk:
                    latL = d; break
                d += p['lat_step']
            d = p['lat_step']
            while d <= C:
                if at(x - px * d, y - py * d) > blk:
                    latR = d; break
                d += p['lat_step']
            conf = (1 - latL / C) + (1 - latR / C)
            channel = conf * p['a_ch']
            # 옥상 가속
            roof = 0.0
            if here > 6 and here <= slice_h + 4 and (slice_h - here) < p['r_h']:
                roof = p['a_rf'] * (1 - (slice_h - here) / p['r_h'])
            s = 1 + channel - shelter * p['a_wk'] - stag * p['a_st'] + roof
            S[j, i] = min(p['S_max'], max(p['S_min'], s))
    return S
