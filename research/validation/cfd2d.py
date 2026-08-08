"""
2D 비압축성 Navier–Stokes 솔버 (수평 슬라이스 기준유동장 = 검증 ground truth).

기법: Chorin 투영법(projection method) + Brinkman 침지경계(건물=다공성 패널티) +
      압력 Poisson 연산자 1회 LU분해 재사용(scipy splu). 상류일정류·정상상태 적분.

목적: 건물 배치가 만드는 가속(협착)·감속(후류) 수평패턴을 물리적으로 산출해
      진단모델의 풍속비 패턴과 점단위 비교(상관·RMSE·FAC2)하기 위한 기준값 생성.
한계: 2D 층류(난류모델 없음). 절대 난류량이 아닌 '평균 수평 속도패턴'을 비교 대상으로 함.
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


def _poisson_operator(ny, nx, dx):
    """∇²p 5점 라플라시안. 내부 Neumann(상·하·좌), 우측(유출) Dirichlet p=0."""
    N = ny * nx
    idx = lambda j, i: j * nx + i
    rows, cols, vals = [], [], []
    for j in range(ny):
        for i in range(nx):
            k = idx(j, i)
            if i == nx - 1:                    # 유출 경계: p=0
                rows.append(k); cols.append(k); vals.append(1.0)
                continue
            diag = 0.0
            for dj, di in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nj, ni = j + dj, i + di
                if 0 <= nj < ny and 0 <= ni < nx:
                    rows.append(k); cols.append(idx(nj, ni)); vals.append(1.0)
                    diag -= 1.0
                # 경계 밖이면 Neumann(반사): 이웃=자기 → diag 에 흡수(추가 0)
            rows.append(k); cols.append(k); vals.append(diag)
    A = sp.csr_matrix((vals, (rows, cols)), shape=(N, N))
    return A / (dx * dx)


def solve_cfd(H, dx, U0=1.0, nu=0.06, slice_h=2.0, n_steps=8000,
              cfl=0.2, eps=5e-3, tol=1e-5, umax=3.5, verbose=False):
    ny, nx = H.shape
    solid = (H > slice_h).astype(float)        # 건물 마스크(슬라이스 단면)
    u = np.full((ny, nx), U0); v = np.zeros((ny, nx))
    u *= (1 - solid)
    # 협착 가속을 예상해 보수적 dt (이류·확산 CFL 동시 만족)
    dt = min(cfl * dx / (umax * U0), 0.2 * dx * dx / nu)

    Lp = _poisson_operator(ny, nx, dx)
    lu = spla.splu(Lp.tocsc())

    def apply_vel_bc(u, v):
        u[:, 0] = U0; v[:, 0] = 0.0            # 유입(좌)
        u[:, -1] = u[:, -2]; v[:, -1] = v[:, -2]  # 유출(우) zero-gradient
        u[0, :] = u[1, :]; v[0, :] = 0.0       # 하단 free-slip
        u[-1, :] = u[-2, :]; v[-1, :] = 0.0    # 상단 free-slip
        return u, v

    def ddx(f):
        g = np.zeros_like(f); g[:, 1:-1] = (f[:, 2:] - f[:, :-2]) / (2 * dx)
        g[:, 0] = (f[:, 1] - f[:, 0]) / dx; g[:, -1] = (f[:, -1] - f[:, -2]) / dx
        return g

    def ddy(f):
        g = np.zeros_like(f); g[1:-1, :] = (f[2:, :] - f[:-2, :]) / (2 * dx)
        g[0, :] = (f[1, :] - f[0, :]) / dx; g[-1, :] = (f[-1, :] - f[-2, :]) / dx
        return g

    def lap(f):
        g = np.zeros_like(f)
        g[1:-1, 1:-1] = (f[1:-1, 2:] + f[1:-1, :-2] + f[2:, 1:-1] + f[:-2, 1:-1]
                         - 4 * f[1:-1, 1:-1]) / (dx * dx)
        return g

    def upwind(f, u, v):
        fx_b = np.zeros_like(f); fx_f = np.zeros_like(f)
        fx_b[:, 1:] = (f[:, 1:] - f[:, :-1]) / dx
        fx_f[:, :-1] = (f[:, 1:] - f[:, :-1]) / dx
        fy_b = np.zeros_like(f); fy_f = np.zeros_like(f)
        fy_b[1:, :] = (f[1:, :] - f[:-1, :]) / dx
        fy_f[:-1, :] = (f[1:, :] - f[:-1, :]) / dx
        adv = np.where(u > 0, u * fx_b, u * fx_f) + np.where(v > 0, v * fy_b, v * fy_f)
        return adv

    u, v = apply_vel_bc(u, v)
    for step in range(n_steps):
        u_old = u.copy()
        # 예측자: 이류 + 확산
        us = u + dt * (-upwind(u, u, v) + nu * lap(u))
        vs = v + dt * (-upwind(v, u, v) + nu * lap(v))
        # Brinkman 패널티(건물→정지)
        us = us / (1 + dt * solid / eps)
        vs = vs / (1 + dt * solid / eps)
        us, vs = apply_vel_bc(us, vs)
        # 압력 Poisson: ∇²p = div(u*)/dt
        rhs = (ddx(us) + ddy(vs)) / dt
        rhs_flat = rhs.flatten()
        rhs_flat[(nx - 1)::nx] = 0.0           # 유출 경계 p=0 행
        p = lu.solve(rhs_flat).reshape(ny, nx)
        # 보정
        u = us - dt * ddx(p)
        v = vs - dt * ddy(p)
        u = u / (1 + dt * solid / eps)
        v = v / (1 + dt * solid / eps)
        # 안정화: 속도 클램프 + 발산 가드
        np.clip(u, -umax * U0, umax * U0, out=u)
        np.clip(v, -umax * U0, umax * U0, out=v)
        u, v = apply_vel_bc(u, v)
        if not np.isfinite(u).all():
            raise FloatingPointError(f"CFD 발산 @ step {step}")
        if step % 50 == 0:
            res = np.linalg.norm(u - u_old) / (np.linalg.norm(u) + 1e-12)
            if verbose and step % 500 == 0:
                print(f"  step {step:4d}  residual={res:.2e}")
            if res < tol and step > 200:
                if verbose: print(f"  수렴 @ step {step} (res={res:.2e})")
                break
    speed = np.sqrt(u * u + v * v)
    S = speed / U0
    S[solid > 0.5] = np.nan
    return dict(u=u, v=v, speedup=S, solid=solid, steps=step + 1)
