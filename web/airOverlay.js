import * as THREE from 'three';
import { gradient } from './util.js';

// ============================================================ 사이트 높이 통계
// 사이트마다 도시 스케일이 다르다(강남 최고 204m ↔ 브롱크스 64m).
// 파티클 고도·스모그층 높이·풍속모델 길이스케일을 상수로 박지 않고 여기서 유도한다.
const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));

// 대표 건물높이(hScale)의 유효범위.
//  · 상한 220m : 초고층 1동이 도메인 전체 길이스케일을 지배하는 것을 막는 가드(기존값 유지).
//  · 하한 12m  : "극저층 사이트에서 정규화가 즉시 포화하는 것"만 막는 수치 가드다.
//    근거 — speedupAt 의 차폐 판정고도는 blk = planeY + 4m 이므로, 후류/정체 항이 켜지는
//    순간 이미 Δh > 4m 이 보장된다. 정규화 min(1, Δh/h0) 가 계조(높은 건물일수록 더 막음)를
//    유지하려면 h0 가 이 판정여유 4m 의 여러 배여야 하고, h0 ≤ 4m 면 판정에 걸린 모든 건물이
//    무조건 1 로 포화해 높이 정보가 소멸한다. 안전계수 3배 = 12m(저층 주거 3~4층)를 택했다.
//    이 하한은 성능 튜닝값이 아니다(옛 하한 30m 과 달리 실사이트에서 작동하지 않는다:
//    강남 hP98·1.2 = 106.8, 브롱크스 28.9 모두 통과. hP98 < 10m 인 도메인에서만 걸린다).
const H_SCALE_MIN = 12, H_SCALE_MAX = 220;

function pct(sorted, p) {
  if (!sorted.length) return 0;
  const i = clamp(Math.round((sorted.length - 1) * p), 0, sorted.length - 1);
  return sorted[i];
}
export function heightStats(buildings) {
  const hs = [], tops = [];
  for (const b of (buildings || [])) {
    if (!(b.height > 0)) continue;
    hs.push(b.height);
    tops.push((b.baseElevation || 0) + b.height);
  }
  hs.sort((a, b) => a - b); tops.sort((a, b) => a - b);
  const hP98 = pct(hs, 0.98), topP90 = pct(tops, 0.90);
  return {
    count: hs.length,
    hMed: pct(hs, 0.5), hP90: pct(hs, 0.90), hP98, hMax: hs[hs.length - 1] || 0,
    topMed: pct(tops, 0.5), topP90, topP98: pct(tops, 0.98), topMax: tops[tops.length - 1] || 0,
    // 진단 풍속모델의 대표 건물높이(길이스케일). 강남 106.8m, 브롱크스 28.9m
    // (옛 하한 30m 은 근거가 없었고 브롱크스에서만 걸려 28.9→30.0 으로 올리고 있었다.)
    hScale: clamp(hP98 * 1.2, H_SCALE_MIN, H_SCALE_MAX),
    // 저층 대기(파티클/스모그)가 차지하는 연직 범위
    layerTop: clamp(topP90, 30, 220),
  };
}

// ============================================================ 건물 높이 필드
// 바람장이 건물을 피해 상승/우회하도록, 건물 옥상고도(절대고도)를 격자에 래스터화한다.
// 샘플러가 **두 개**다. 용도가 물리적으로 다르기 때문이다.
//  · at(x,z)     — 블러 격자의 이중선형. 값과 기울기가 연속이라 파티클이 건물을 부드럽게
//                  타고 넘고 우회한다(grad 가 필요한 경로는 이쪽만 쓴다).
//  · atStep(x,z) — 원본(블러 전) 격자의 **최근접**. 진단 풍속모델(speedupAt) 전용.
// 왜 진단모델에 최근접이어야 하는가:
//   건물 높이격자는 계단형이다(건물 벽은 램프가 아니라 수직 계단이다). 여기에 이중선형을
//   쓰면 모든 건물 경계에 폭 dx(≈20m)의 인공 램프가 생긴다. speedupAt 의 차폐 판정
//   h > blk 이 이 램프 위에서 먼저 걸리면, 잡히는 h 가 진짜 옥상고가 아니라 램프 중간값이
//   되어 Δh 가 붕괴하고, 후류길이 L_w = k_w·Δh 가 즉시 죽는다(후류가 사라진다).
//   레이마칭 간격 d_step 이 dx 보다 크면 램프를 우연히 건너뛰지만, 작아지면 반드시 걸리므로
//   결과가 이산화 간격에 끌려다닌다. Python 참조구현 검증(단일 60m 건물):
//     · 이중선형에서 d_step 을 14→2m 로 세밀화하면 차폐셀 비율은 0.076→0.053 으로 거의
//       그대로인데 첫 차폐 Δh 평균만 50.8→22.9m 로 붕괴한다 = 램프에 걸린 것이다.
//     · 최근접으로 바꾸면 d_step 2~14m 전 구간 평균 S 변동폭이 0.253→0.011 로 수렴한다.
//   이 파일의 수정 효과도 같은 방향이다(실측: 강남 첫 차폐 Δh 평균 9.4→32.5m,
//   브롱크스 6.4→13.9m, 차폐셀 비율은 0.891→0.883 / 0.417→0.500 으로 거의 불변).
//   덤으로, 이중선형은 셀 중심에서 2×2 평균이 되어 좌우대칭 형상의 풍속장 대칭성까지
//   깨뜨린다(거울 비대칭 max 0.23). 최근접은 정확히 0 이다.
//   3×3 블러도 같은 이유로 진단모델에서는 배제한다 — 블러는 경계에 폭 2dx 의 램프를
//   만들고, 1셀짜리 작은 건물의 옥상고를 1/9 로 깎아버린다. 블러는 파티클 기울기 안정화용
//   평활화이지 형상 정보가 아니다.
// at/atStep 모두 "지형고도 + 건물높이" 절대값을 돌려준다(건물 없으면 0).
export function buildHeightField(buildings, bounds, N = 128) {
  const { minX, maxX, minZ, maxZ } = bounds;
  const grid = new Float32Array(N * N);
  const sx = (N - 1) / (maxX - minX), sz = (N - 1) / (maxZ - minZ);
  for (const b of buildings) {
    if (!b.footprint || b.footprint.length < 3) continue;
    const top = (b.baseElevation || 0) + b.height;
    let lox = Infinity, hix = -Infinity, loz = Infinity, hiz = -Infinity;
    for (const [x, z] of b.footprint) {
      if (x < lox) lox = x; if (x > hix) hix = x;
      if (z < loz) loz = z; if (z > hiz) hiz = z;
    }
    let i0 = Math.max(0, Math.floor((lox - minX) * sx));
    let i1 = Math.min(N - 1, Math.ceil((hix - minX) * sx));
    let j0 = Math.max(0, Math.floor((loz - minZ) * sz));
    let j1 = Math.min(N - 1, Math.ceil((hiz - minZ) * sz));
    for (let j = j0; j <= j1; j++)
      for (let i = i0; i <= i1; i++) {
        const k = j * N + i;
        if (top > grid[k]) grid[k] = top;
      }
  }
  // 약한 블러(경사 안정화)
  const blurred = new Float32Array(N * N);
  for (let j = 0; j < N; j++)
    for (let i = 0; i < N; i++) {
      let s = 0, c = 0;
      for (let dj = -1; dj <= 1; dj++)
        for (let di = -1; di <= 1; di++) {
          const ii = i + di, jj = j + dj;
          if (ii < 0 || jj < 0 || ii >= N || jj >= N) continue;
          s += grid[jj * N + ii]; c++;
        }
      blurred[j * N + i] = s / c;
    }

  // 연속 샘플러(이중선형, 블러 격자) — 파티클 상승/우회 전용
  const at = (x, z) => {
    const fx = (x - minX) * sx, fz = (z - minZ) * sz;
    const i = Math.max(0, Math.min(N - 2, Math.floor(fx)));
    const j = Math.max(0, Math.min(N - 2, Math.floor(fz)));
    const tx = fx - i, tz = fz - j;
    const a = blurred[j * N + i], b = blurred[j * N + i + 1];
    const c = blurred[(j + 1) * N + i], d = blurred[(j + 1) * N + i + 1];
    return (a * (1 - tx) + b * tx) * (1 - tz) + (c * (1 - tx) + d * tx) * tz;
  };
  // 계단형 샘플러(최근접, 원본 격자) — 진단 풍속모델 전용. 조회 1회라 이중선형보다 싸다.
  const atStep = (x, z) => {
    const i = Math.round((x - minX) * sx), j = Math.round((z - minZ) * sz);
    if (i < 0 || j < 0 || i >= N || j >= N) return 0;
    return grid[j * N + i];
  };
  // ── 해석적 광선추적(exact) — 진단모델의 차폐질의를 **정확히** 푼다.
  //
  // 왜 최근접만으로는 부족한가: 최근접은 Δh 만 고친다. 차폐건물까지의 거리 d 는
  // 여전히 마칭 스텝(14 m)의 배수로 양자화되므로 후류 감속 (L_w−d)/L_w 안의 d 가
  // 스텝에 끌려다니고, 표본점이 셀 경계에 정확히 착지하면 Math.round 의 타이브레이크가
  // 부동소수점 오차에 좌우된다(격자 해상도에 따라 실제로 발생한다).
  //
  // rayFirst 는 Amanatides–Woo 격자순회로 광선이 지나는 셀을 빠짐없이 순서대로
  // 방문한다. 첫 차폐셀의 참 옥상고 h 와 그 셀 입사면(= 건물 벽면)까지의 정확한
  // 거리 d 를 함께 돌려주므로 **스텝 파라미터가 사라진다**(자유파라미터 2개 감소).
  // Python 참조구현(dataset/model_v3.py, dataset/build_morphology.py)과 같은 알고리즘이다.
  //
  // 비용도 유리하다: 셀 하나당 조회 1회에 조기종료가 있고, 격자 셀(≈20 m)이
  // 마칭 스텝(14 m)보다 크므로 순회 횟수가 오히려 적다.
  //
  // 반환: 차폐를 만나면 { d, h }, 못 만나면 null.
  const rayFirst = (x, z, ux, uz, maxDist, blk) => {
    // 색인공간 속도 (색인/미터). 셀 i 는 [i−0.5, i+0.5) 를 덮는다(atStep 과 동일 규약).
    const vx = ux * sx, vz = uz * sz;
    const fx = (x - minX) * sx, fz = (z - minZ) * sz;
    let i = Math.round(fx), j = Math.round(fz);
    if (i < 0 || j < 0 || i >= N || j >= N) return null;
    const si = vx > 0 ? 1 : (vx < 0 ? -1 : 0);
    const sj = vz > 0 ? 1 : (vz < 0 ? -1 : 0);
    const INF = Infinity;
    // 다음 셀경계까지의 **월드 거리**
    let tMaxX = si === 0 ? INF : ((i + si * 0.5) - fx) / vx;
    let tMaxZ = sj === 0 ? INF : ((j + sj * 0.5) - fz) / vz;
    const tDx = si === 0 ? INF : Math.abs(1 / vx);
    const tDz = sj === 0 ? INF : Math.abs(1 / vz);
    const TIE_TOL = 1e-9;
    const cell = (ii, jj) => (ii < 0 || jj < 0 || ii >= N || jj >= N) ? 0 : grid[jj * N + ii];
    for (let guard = 0; guard < 6 * N + 12; guard++) {
      const t = tMaxX <= tMaxZ ? tMaxX : tMaxZ;
      if (!(t <= maxDist)) return null;
      // 모서리 동시교차(45° 배수에서 항상 발생). 부동소수점 비교에 맡기면 x/y 중
      // 어느 쪽을 먼저 밟는지가 잡음(1e-15)에 좌우돼 차폐 판정이 뒤집힌다.
      // 고정 규약: x 이웃 → y 이웃 → 대각. Python 참조구현과 동일하다.
      const tie = Number.isFinite(tMaxX) && Number.isFinite(tMaxZ)
        && Math.abs(tMaxX - tMaxZ) <= TIE_TOL * Math.max(Math.abs(tMaxX), Math.abs(tMaxZ));
      if (tie) {
        const hx = cell(i + si, j);
        if (hx > blk) return { d: t, h: hx };
        const hz = cell(i, j + sj);
        if (hz > blk) return { d: t, h: hz };
        i += si; j += sj; tMaxX += tDx; tMaxZ += tDz;
      } else if (tMaxX <= tMaxZ) {
        i += si; tMaxX += tDx;
      } else {
        j += sj; tMaxZ += tDz;
      }
      if (i < 0 || j < 0 || i >= N || j >= N) return null;   // 격자 밖 = 높이 0
      const h = grid[j * N + i];
      if (h > blk) return { d: t, h };
    }
    return null;
  };
  const grad = (x, z) => {
    const e = 8;
    return [(at(x + e, z) - at(x - e, z)) / (2 * e), (at(x, z + e) - at(x, z - e)) / (2 * e)];
  };
  return { at, atStep, rayFirst, grad, bounds, N };
}

// 도메인 크기에 맞춘 격자 해상도(셀 ≈ 20m). 반경 1300m 두 사이트 모두 128.
export function fieldResolution(bounds) {
  const size = Math.max(bounds.maxX - bounds.minX, bounds.maxZ - bounds.minZ);
  return clamp(Math.round(size / 20 / 8) * 8, 96, 192);
}

// ============================================================ 공기흐름 파티클
// opts: { layerTop, topMax, domain } — 사이트 높이 통계에서 유도된 연직 스케일
export function createWindParticles(bounds, field, count = 9000, opts = {}) {
  const { minX, maxX, minZ, maxZ } = bounds;
  const W = maxX - minX, D = maxZ - minZ;
  const layerTop = clamp(opts.layerTop || 90, 30, 220);       // 파티클 초기 고도 범위
  const topMax = opts.topMax || layerTop * 2.5;
  const ceilY = clamp(Math.max(layerTop * 3.5, topMax * 1.4), 120, 800); // 소멸 상한
  const domain = opts.domain || Math.max(W, D);
  const pos = new Float32Array(count * 3);
  const life = new Float32Array(count);

  let windDirDeg = 225;   // 바람이 불어가는 방향(시계, 0=북)
  let windSpeed = 120;    // units/s
  let wx = 0, wz = 0;
  function recomputeWind() {
    const r = windDirDeg * Math.PI / 180;
    // 0=북(-z), 90=동(+x)
    wx = Math.sin(r) * windSpeed;
    wz = -Math.cos(r) * windSpeed;
  }
  recomputeWind();

  function spawn(i, fresh) {
    // 바람 상류 가장자리에서 생성
    let x, z;
    if (Math.abs(wx) > Math.abs(wz)) {
      x = wx > 0 ? minX + Math.random() * W * 0.15 : maxX - Math.random() * W * 0.15;
      z = minZ + Math.random() * D;
    } else {
      z = wz > 0 ? minZ + Math.random() * D * 0.15 : maxZ - Math.random() * D * 0.15;
      x = minX + Math.random() * W;
    }
    if (fresh && Math.random() < 0.4) { x = minX + Math.random() * W; z = minZ + Math.random() * D; }
    pos[i * 3] = x;
    pos[i * 3 + 1] = 4 + Math.random() * layerTop;   // 사이트 옥상고도 분포 기반
    pos[i * 3 + 2] = z;
    life[i] = 2 + Math.random() * 6;
  }
  for (let i = 0; i < count; i++) spawn(i, true);

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  geo.setDrawRange(0, count);
  const dotTex = dotTexture();
  const mat = new THREE.PointsMaterial({
    size: 16 * (domain / 2600), map: dotTex, transparent: true, opacity: 0.7,
    depthWrite: false, blending: THREE.AdditiveBlending, sizeAttenuation: true,
    color: new THREE.Color(0x88ccff),
  });
  const points = new THREE.Points(geo, mat);
  points.frustumCulled = false;

  let activeCount = count;

  function update(dt, t) {
    dt = Math.min(dt, 0.05);
    for (let i = 0; i < activeCount; i++) {
      const ix = i * 3;
      let x = pos[ix], y = pos[ix + 1], z = pos[ix + 2];
      // 난류(부드러운 소용돌이)
      const tvx = Math.sin(z * 0.012 + t * 0.4) + 0.5 * Math.sin(z * 0.025 - t * 0.6);
      const tvz = Math.cos(x * 0.011 - t * 0.35) + 0.5 * Math.cos(x * 0.02 + t * 0.5);
      let vx = wx + tvx * 22;
      let vz = wz + tvz * 22;
      let vy = 0;
      // 건물 상호작용: 옥상고도 아래면 상승 + 우회
      const top = field.at(x, z);
      if (y < top + 6) {
        vy += (top - y + 6) * 1.6 + 8;
        const [gx, gz] = field.grad(x, z);
        vx += -gx * windSpeed * 1.1;
        vz += -gz * windSpeed * 1.1;
      } else {
        vy += -10; // 완만한 침강(저층 안개 유지)
      }
      x += vx * dt; y += vy * dt; z += vz * dt;
      if (y < 3) y = 3;
      life[i] -= dt;
      if (life[i] <= 0 || x < minX || x > maxX || z < minZ || z > maxZ || y > ceilY) {
        spawn(i, false); continue;
      }
      pos[ix] = x; pos[ix + 1] = y; pos[ix + 2] = z;
    }
    geo.attributes.position.needsUpdate = true;
  }

  return {
    points, update,
    setWindDir(deg) { windDirDeg = deg; recomputeWind(); },
    setWindSpeed(s) { windSpeed = s; recomputeWind(); },
    setDensity(frac) { activeCount = Math.max(200, Math.floor(count * frac)); geo.setDrawRange(0, activeCount); },
    setColor(c) { mat.color.copy(c); },
    setVisible(v) { points.visible = v; },
    getWind() { return { dir: windDirDeg, speed: windSpeed }; },
    // 사이트 전환 시 GPU 리소스 해제
    dispose() {
      points.parent?.remove(points);
      geo.dispose(); dotTex.dispose(); mat.dispose();
    },
  };
}

// ============================================================ 풍속 변화장(지오메트리 영향)
// 건물 지오메트리가 일으키는 풍속 가속/감속을 지형 위 색 그라데이션으로 표현.
//  - 후류(wake): 상류로 레이마칭, 건물에 가려지면 감속(파랑)
//  - 협착(venturi)/협곡: 양 측면이 건물로 좁혀지면 가속(빨강)
//  - 개방공간: 자유류 ≈ 1.0(녹색)
// opts: { hScale, h0Scale, h0Min, chanDist, terrainRelative, sampler }
//  · hScale       : 대표 건물높이(길이스케일). 사이트 통계에서 유도.
//                   **탐색거리 3종(WAKE_MAX/STAG_MAX/ROOF_BAND) 전용**으로 좁혔다.
//  · h0Scale      : 감속 정규화 높이 h0 — min(1, Δh/h0) 의 분모. 미지정이면 hScale.
//                   원래 hScale 하나가 정규화높이와 탐색거리 4역할을 겸했는데, 두 축은
//                   서로 다른 최적값을 갖는다(협곡은 큰 h0, 저층고밀은 작은 h0 를 선호).
//                   재보정이 서로를 오염시키지 않도록 배선을 분리한 것이다.
//  · h0Min        : h0 하한(기본 H_SCALE_MIN=12m). 정규화 제거 실험(h0→0)을 하려면
//                   호출부가 명시적으로 낮춰야 한다 — 기본값이 조용히 무너지지 않게.
//  · chanDist     : 측면 협착 판정거리 C (m, 기본 75). Python 참조구현의 P['C'] 와 동일.
//                   환기지수 부호역전 재보정의 표적이라 주입 가능하게 열어둔다.
//  · terrainRelative : 슬라이스 높이 H 를 "지표면 위 H" 로 해석(기본 true).
//    false 면 구버전처럼 절대고도로 해석한다(기복이 큰 지형에서 후류가 과대평가됨).
//  · sampler      : 차폐질의 방식 'exact'(기본) | 'nearest' | 'bilinear'.
//    'exact'  — 격자순회 해석해(buildHeightField 의 rayFirst). 옥상고 Δh 와 건물까지의
//               거리 d 를 **둘 다** 정확히 얻으므로 마칭 스텝 파라미터가 존재하지 않는다.
//    'nearest'— 계단형 점샘플 + 14 m/9 m 스텝마칭. Δh 는 맞지만 d 가 스텝 배수로
//               양자화된다(중간 단계. 대조용).
//    'bilinear'— 구버전(v2) 재현 전용. 계단형 격자에 이중선형을 쓰면 건물 경계 램프가
//               차폐 Δh 를 붕괴시켜 후류가 죽고, 결과가 마칭 간격에 수렴하지 않는다.
//    ※ field 에 rayFirst 가 없으면(구버전 field·테스트 스텁) 자동으로 강등된다.
//      실제 적용된 값은 getState().sampler 에서 확인할 수 있다.
//    ※ 지형(terrain) 샘플링은 이 스위치와 무관하다. 지표고 g0 는 격자 정점값 heights[k]
//      를 그대로 쓰며(보간 없음), 지형은 연속면이라 애초에 계단형 문제가 없다.
export function createWindSpeedField(terrain, field, opts = {}) {
  const { nx, nz, minX, maxX, minZ, maxZ, heights } = terrain;
  const hScale = clamp(opts.hScale || 110, H_SCALE_MIN, H_SCALE_MAX);
  const terrainRelative = opts.terrainRelative !== false;
  // --- 탐색거리(기하 탐색 반경) — hScale 기반. 각자 자체 하한이 있어 퇴화하지 않는다.
  const WAKE_MAX = clamp(hScale * 2.9, 150, 900);   // 후류 탐색 거리
  const STAG_MAX = clamp(hScale * 1.6, 90, 500);    // 풍상 정체역 탐색 거리
  const ROOF_BAND = clamp(hScale * 0.2, 8, 40);     // 옥상 가속 밴드 두께
  // --- 정규화 높이 h0 — 탐색거리와 분리된 독립 축. 기본값은 hScale 이라 현행과 동일.
  const h0Min = Math.max(0, opts.h0Min != null ? opts.h0Min : H_SCALE_MIN);
  const h0 = clamp(opts.h0Scale != null ? opts.h0Scale : hScale, h0Min, H_SCALE_MAX);
  // --- 측면 협착 판정거리 C. 하한 27m = 측면 레이 간격 9m × 3표본(그 미만은 계조 소멸).
  const CHAN_DIST = clamp(opts.chanDist != null ? opts.chanDist : 75, 27, 600);
  // --- 건물 높이격자 샘플러. 기본 nearest(계단형). 주입한 field 에 atStep 이 없으면
  //     (구버전 field 나 테스트 스텁) at 으로 안전 폴백한다.
  // 요청 샘플러. 기본 'exact'. field 에 rayFirst 가 없으면(구버전 field·테스트 스텁)
  // 조용히 'nearest' 로 강등한다 — getState().sampler 로 실제 적용값을 확인할 수 있다.
  const want = (opts.sampler === 'bilinear' || opts.sampler === 'nearest'
                || opts.sampler === 'exact') ? opts.sampler : 'exact';
  const sampler = (want === 'exact' && !field.rayFirst)
    ? (field.atStep ? 'nearest' : 'bilinear') : want;
  const sampleH = (sampler === 'bilinear' || !field.atStep) ? field.at : field.atStep;
  const useExact = sampler === 'exact';
  const geo = new THREE.BufferGeometry();
  const pos = new Float32Array(nx * nz * 3);
  const col = new Float32Array(nx * nz * 3);
  for (let j = 0; j < nz; j++)
    for (let i = 0; i < nx; i++) {
      const k = j * nx + i;
      const x = minX + (i / (nx - 1)) * (maxX - minX);
      const z = minZ + (j / (nz - 1)) * (maxZ - minZ);
      pos[k * 3] = x; pos[k * 3 + 1] = heights[k] + 2.5; pos[k * 3 + 2] = z;
    }
  const idx = [];
  for (let j = 0; j < nz - 1; j++)
    for (let i = 0; i < nx - 1; i++) {
      const a = j * nx + i, b = a + 1, c = a + nx, d = c + 1;
      idx.push(a, c, b, b, c, d);
    }
  geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  geo.setAttribute('color', new THREE.BufferAttribute(col, 3));
  geo.setIndex(idx);
  const mat = new THREE.MeshBasicMaterial({
    vertexColors: true, transparent: true, opacity: 0.72,
    polygonOffset: true, polygonOffsetFactor: -2, depthWrite: false });
  const mesh = new THREE.Mesh(geo, mat);
  mesh.renderOrder = 1;

  // 지오메트리 기반 풍속비 계산 — 슬라이스 높이 H 에서 (논문의 진단모델 v2)
  //  S = clip[1 + a_ch·Conf − a_wk·Wake − a_st·Stag + a_rf·Roof]
  //  · 슬라이스 평면(planeY = 지표 g0 + H)보다 높은 건물만 차폐 · 지붕 바로 위면 옥상 가속
  function speedupAt(x, z, H, ux, uz, px, pz, g0) {
    const planeY = g0 + H;                            // 슬라이스 절대고도
    const here = sampleH(x, z);                       // 계단형 샘플(셀 정확값)
    // 건물 내부 마스킹 — 옥상이 슬라이스 평면보다 높으면 그 평면은 건물을 자른다.
    // ⚠ 예전에는 `here > planeY + 4` 였는데, 그러면 옥상이 슬라이스보다 0~4 m 높은 셀이
    //   '열린 셀'로 색칠됐다. Python 참조구현(H > slice_h)과 어긋나는 구간이었고,
    //   그 셀들은 검증에서 제외된 채 앱 화면에만 나타났다. 판정을 일치시킨다.
    if (here > planeY) return -1;
    const blk = planeY + 4;                           // 차폐 판정 고도(4 m 여유는 유지)
    // ① 후류(풍하측 감속): 상류로 탐색
    let shelter = 0;
    if (useExact) {
      const hit = field.rayFirst(x, z, ux, uz, WAKE_MAX, blk);
      if (hit) {
        const dh = hit.h - planeY;
        const wakeLen = dh * 8;                        // 후류 길이 ≈ 8·Δh
        shelter = Math.max(0, (wakeLen - hit.d) / wakeLen) * Math.min(1, dh / h0);
      }
    } else {
      for (let d = 14; d <= WAKE_MAX; d += 14) {
        const h = sampleH(x + ux * d, z + uz * d);
        if (h > blk) {
          const dh = h - planeY;
          const wakeLen = dh * 8;
          shelter = Math.max(0, (wakeLen - d) / wakeLen) * Math.min(1, dh / h0);
          break;
        }
      }
    }
    // ② 풍상 정체(감속): 하류로 탐색, 건물 앞 정체역이면 감속  [v2]
    let stag = 0;
    if (useExact) {
      const hit = field.rayFirst(x, z, -ux, -uz, STAG_MAX, blk);   // -upwind = downwind
      if (hit) {
        const dh = hit.h - planeY;
        const stagLen = dh * 2.2;                      // 정체역 길이 ≈ 2.2·Δh
        stag = Math.max(0, (stagLen - hit.d) / stagLen) * Math.min(1, dh / h0);
      }
    } else {
      for (let d = 14; d <= STAG_MAX; d += 14) {
        const h = sampleH(x - ux * d, z - uz * d);
        if (h > blk) {
          const dh = h - planeY;
          const stagLen = dh * 2.2;
          stag = Math.max(0, (stagLen - d) / stagLen) * Math.min(1, dh / h0);
          break;
        }
      }
    }
    // ③ 측면 협착·모서리 가속 (가로폭 스케일 — 기본은 도시 간 고정, opts.chanDist 로 주입 가능)
    const C = CHAN_DIST;
    let latL = C, latR = C;
    if (useExact) {
      const l = field.rayFirst(x, z, px, pz, C, blk);
      const r = field.rayFirst(x, z, -px, -pz, C, blk);
      if (l) latL = l.d;
      if (r) latR = r.d;
    } else {
      for (let d = 9; d <= C; d += 9) if (sampleH(x + px * d, z + pz * d) > blk) { latL = d; break; }
      for (let d = 9; d <= C; d += 9) if (sampleH(x - px * d, z - pz * d) > blk) { latR = d; break; }
    }
    const channel = ((1 - latL / C) + (1 - latR / C)) * 0.42;
    // ④ 옥상 가속
    let overspeed = 0;
    if (here > g0 + 6 && here <= blk && planeY - here < ROOF_BAND)
      overspeed = 0.34 * (1 - (planeY - here) / ROOF_BAND);
    return Math.max(0.05, Math.min(2.2, 1 + channel - shelter * 0.85 - stag * 0.6 + overspeed));
  }

  // 풍속비 → 색 t: 자유류(1.0)=녹색, 감속=파랑, 가속=노랑→빨강
  function speedToT(s) {
    const t = s <= 1 ? (s - 0.2) / 0.8 * 0.3 : 0.3 + Math.min(1, s - 1) * 0.7;
    return Math.max(0, Math.min(1, t));
  }
  let maxSeen = 1, lastDir = 225, lastSlice = 2;
  function update(windDirDeg, sliceH = 2) {
    lastDir = windDirDeg; lastSlice = sliceH;
    const r = windDirDeg * Math.PI / 180;
    const wx = Math.sin(r), wz = -Math.cos(r);       // 불어가는 방향
    const ux = -wx, uz = -wz;                         // 상류
    const px = -wz, pz = wx;                          // 풍향 직교
    const building = new THREE.Color(0x2a2e35);
    maxSeen = 1;
    for (let j = 0; j < nz; j++)
      for (let i = 0; i < nx; i++) {
        const k = j * nx + i;
        const x = minX + (i / (nx - 1)) * (maxX - minX);
        const z = minZ + (j / (nz - 1)) * (maxZ - minZ);
        const g0 = terrainRelative ? heights[k] : 0;
        pos[k * 3 + 1] = heights[k] + sliceH + 2.5;   // 슬라이스 높이로 띄움
        const s = speedupAt(x, z, sliceH, ux, uz, px, pz, g0);
        let c;
        if (s < 0) { c = building; }
        else { c = gradient(speedToT(s)); if (s > maxSeen) maxSeen = s; }
        col[k * 3] = c.r; col[k * 3 + 1] = c.g; col[k * 3 + 2] = c.b;
      }
    geo.attributes.color.needsUpdate = true;
    geo.attributes.position.needsUpdate = true;
    geo.computeBoundingSphere();
  }
  update(225, 2);

  return {
    mesh, update,
    setVisible(v) { mesh.visible = v; },
    getMax: () => maxSeen,
    // 진단용: 실제 적용된 파라미터(정규화높이 h0 와 탐색거리가 분리되어 있음을 확인 가능)
    getState: () => ({
      dir: lastDir, slice: lastSlice, terrainRelative,
      sampler,                 // 실제 적용된 방식 (요청값이 강등됐을 수 있다)
      samplerRequested: want,  // 호출부가 요청한 값
      exact: useExact,         // 스텝 파라미터 없이 해석적으로 푸는 중인가
      hScale, h0, chanDist: CHAN_DIST, wakeMax: WAKE_MAX, stagMax: STAG_MAX, roofBand: ROOF_BAND,
    }),
    dispose() { mesh.parent?.remove(mesh); geo.dispose(); mat.dispose(); },
  };
}

// ============================================================ 색안개(스모그층)
// opts: { layerTop } — 사이트 옥상고도 분포에 맞춰 층 높이를 스케일
export function createHaze(bounds, opts = {}) {
  const { minX, maxX, minZ, maxZ } = bounds;
  const W = (maxX - minX) * 1.3, D = (maxZ - minZ) * 1.3;
  const cx = (minX + maxX) / 2, cz = (minZ + maxZ) / 2;
  const group = new THREE.Group();
  const tex = smogTexture();
  const layers = [];
  // 강남(layerTop≈87)에서 기존 값 [25,70,130,210] 을 그대로 재현하는 비율
  const ref = clamp(opts.layerTop || 87, 35, 220);
  const heights = [0.29, 0.81, 1.5, 2.42].map(r => Math.round(r * ref));
  for (let i = 0; i < heights.length; i++) {
    const m = new THREE.Mesh(
      new THREE.PlaneGeometry(W, D).rotateX(-Math.PI / 2),
      new THREE.MeshBasicMaterial({
        map: tex, transparent: true, opacity: 0, depthWrite: false,
        blending: THREE.NormalBlending, color: 0xffffff, side: THREE.DoubleSide }));
    m.position.set(cx, heights[i], cz);
    m.renderOrder = 2;
    group.add(m);
    layers.push(m);
  }
  let baseColor = new THREE.Color(0x9aa0a6);
  let intensity = 0;

  function refresh() {
    layers.forEach((m, i) => {
      m.material.color.copy(baseColor);
      // 상층일수록 옅게
      m.material.opacity = intensity * (0.45 - i * 0.08);
    });
  }
  return {
    group, layers, heights,
    setColor(c) { baseColor.copy(c); refresh(); },
    setIntensity(v) { intensity = v; refresh(); },
    animate(t) {
      layers.forEach((m, i) => {
        m.position.x = cx + Math.sin(t * 0.05 + i) * 40;
        m.position.z = cz + Math.cos(t * 0.04 + i) * 40;
      });
    },
    setVisible(v) { group.visible = v; },
    dispose() {
      group.parent?.remove(group);
      layers.forEach(m => { m.geometry.dispose(); m.material.dispose(); });
      tex.dispose();
      group.clear();
      layers.length = 0;
    },
  };
}

// ------------------------------------------------------------ 텍스처 helper
function dotTexture() {
  const c = document.createElement('canvas'); c.width = c.height = 64;
  const g = c.getContext('2d');
  const rg = g.createRadialGradient(32, 32, 0, 32, 32, 32);
  rg.addColorStop(0, 'rgba(255,255,255,1)');
  rg.addColorStop(0.4, 'rgba(255,255,255,.6)');
  rg.addColorStop(1, 'rgba(255,255,255,0)');
  g.fillStyle = rg; g.fillRect(0, 0, 64, 64);
  const t = new THREE.CanvasTexture(c); return t;
}

function smogTexture() {
  const N = 256, c = document.createElement('canvas'); c.width = c.height = N;
  const g = c.getContext('2d');
  g.fillStyle = '#fff'; g.fillRect(0, 0, N, N);
  // 부드러운 얼룩 알파(구름 느낌)
  const img = g.getImageData(0, 0, N, N);
  for (let y = 0; y < N; y++)
    for (let x = 0; x < N; x++) {
      const n = 0.5 + 0.5 * Math.sin(x * 0.06) * Math.cos(y * 0.05)
        + 0.3 * Math.sin(x * 0.13 + y * 0.11);
      const edge = Math.min(x, y, N - x, N - y) / (N * 0.5);
      const a = Math.max(0, Math.min(1, n * 0.7 + 0.2)) * Math.min(1, edge * 1.5);
      img.data[(y * N + x) * 4 + 3] = a * 255;
    }
  g.putImageData(img, 0, 0);
  const t = new THREE.CanvasTexture(c); t.wrapS = t.wrapT = THREE.RepeatWrapping;
  return t;
}
