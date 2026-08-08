import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';
import {
  buildHeightField, createWindParticles, createHaze, createWindSpeedField,
  heightStats, fieldResolution,
} from './airOverlay.js';
import {
  gradient, gradeFromT, relGradeFromT, metricValue, relativeDomains, tWithDomain,
  gradeFromAqi,
} from './util.js';

// 건물 3D 씬: 위성 텍스처 지형 + 압출 건물 + 클릭 정보 + 시간대 그림자
//             + 대기질 색안개 오버레이 + 공기흐름 시뮬레이션

// ---- 풍속 변화맵 슬라이스 목록(정적 기본값). UI 는 뷰의 windSlices 를 우선 사용할 것.
//   10m: 축소모형 풍동실험(1:1000)에서 보행자 2m=2mm 는 프로브 계측이 불가하나
//        10m=10mm 는 계측 가능하다. 실측 검증 대비 슬라이스.
export const WIND_SLICES = [
  { h: 2, label: '보행자 2m' },
  { h: 10, label: '계측 10m' },
  { h: 40, label: '중층 40m' },
  { h: 90, label: '옥상 90m' },
];

const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));

// 사이트 건물 높이 분포에 맞춘 슬라이스 목록.
// 2m·10m 는 고정(보행자/계측), 상층 슬라이스는 도시가 낮으면 잘라내고 옥상고도로 대체한다.
// ※ 슬라이스 높이는 **지표면 위 높이**(createWindSpeedField 의 terrainRelative)이므로
//   기준도 절대고도(topMax)가 아니라 지표 위 건물높이(hMax/hP98)여야 한다.
//   topMax 를 쓰면 지형고도가 섞여 브롱크스(최고 64m)에 90m 슬라이스가 남는다.
function siteWindSlices(hs) {
  const roof = hs.hMax || 90;
  // WIND_SLICES 원소를 복사해서 돌려준다(모듈 상수 오염 방지)
  const out = WIND_SLICES.filter((s, i) => i < 2 || s.h <= roof * 1.15).map(s => ({ ...s }));
  if (out.length === WIND_SLICES.length) return out;      // 고층 도시(강남) → 기존 [2,10,40,90]
  // 저층 도시(브롱크스) → 잘린 상층을 실제 옥상고도(p98)로 대체
  const p98 = Math.max(15, Math.round((hs.hP98 || roof) / 5) * 5);
  if (!out.some(s => Math.abs(s.h - p98) < 5)) out.push({ h: p98, label: `옥상 ${p98}m` });
  out.sort((a, b) => a.h - b.h);
  // 옥상고도(p98)보다 높은 슬라이스는 '중층'이 아니라 사실상 자유류 → 라벨 정정
  for (const s of out) if (s.h > p98) s.label = `상공 ${s.h}m`;
  return out;
}

// windTuning(선택): 진단 풍속모델 파라미터 주입구. 미지정이면 현행 기본동작 그대로.
//   { h0Scale, h0Min, chanDist, sampler } — airOverlay.createWindSpeedField 참조.
//   sampler 는 건물 높이격자 샘플러('nearest' 기본 | 'bilinear' 구버전 대조용)이며,
//   지형 샘플링과는 무관하다(지형은 정점값 그대로 사용).
export function createBuildingView(renderer, { meta, terrain, buildings, satTexture, districts, site, windTuning }) {
  const m = meta.building;
  const siteId = (site && site.id) || (meta.site && meta.site.id) || 'seoul_gangnam';
  // 색안개 지표를 airView 와 같은 스케일로 맞춘다(상대 지표 도메인 공유)
  const domains = relativeDomains(districts || [], siteId);
  const safeT = (metric, v) => {
    try { const t = tWithDomain(metric, v, siteId, domains); return isFinite(t) ? t : 0; }
    catch { return 0; }
  };
  const bounds = { minX: terrain.minX, maxX: terrain.maxX, minZ: terrain.minZ, maxZ: terrain.maxZ };
  // 도메인 반경(로컬 미터) — 카메라·안개·그림자 절두체의 기준 길이
  const R = Math.max(bounds.maxX - bounds.minX, bounds.maxZ - bounds.minZ) / 2 || 1300;
  const hs = heightStats(buildings);          // 사이트 높이 통계(하드코딩 상수 제거용)
  const slices = siteWindSlices(hs);

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x0e1014);
  scene.fog = new THREE.Fog(0x0e1014, R * 1.7, R * 4);

  const camera = new THREE.PerspectiveCamera(50, 2, 1, R * 9);
  camera.position.set(R * 0.85, R * 0.65, R * 0.96);

  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.dampingFactor = 0.08;
  controls.maxPolarAngle = Math.PI * 0.495;
  controls.maxDistance = R * 3.5;
  controls.minDistance = Math.max(60, R * 0.09);
  controls.target.set(0, clamp(hs.topP90 * 0.45, 5, 80), 0);

  // ---- 조명
  const hemi = new THREE.HemisphereLight(0xbcc6d6, 0x33373c, 0.75);
  scene.add(hemi);
  const sun = new THREE.DirectionalLight(0xfff4e0, 2.2);
  sun.castShadow = true;
  sun.shadow.mapSize.set(2048, 2048);
  sun.shadow.camera.near = 100;
  sun.shadow.camera.far = R * 3.9;
  const sz = R * 1.31;                       // 그림자 절두체(도메인 전체 + 여유)
  Object.assign(sun.shadow.camera, { left: -sz, right: sz, top: sz, bottom: -sz });
  sun.shadow.bias = -0.0004;
  scene.add(sun, sun.target);
  const ambient = new THREE.AmbientLight(0xffffff, 0.2);
  scene.add(ambient);

  // ---- 지형 (+ 위성 UV)
  const terrainMesh = buildTerrain(terrain, m, satTexture);
  scene.add(terrainMesh);

  // 격자 밖 바닥
  const groundGeo = new THREE.PlaneGeometry(R * 9, R * 9).rotateX(-Math.PI / 2);
  const groundMat = new THREE.MeshStandardMaterial({ color: 0x202428, roughness: 1 });
  const ground = new THREE.Mesh(groundGeo, groundMat);
  ground.position.y = -3; ground.receiveShadow = true;
  scene.add(ground);

  // ---- 건물 (병합 + 클릭용 삼각형 범위 인덱스)
  const { mesh: bldMesh, triPrefix } = buildBuildings(buildings);
  scene.add(bldMesh);

  // 클릭 하이라이트(재사용 1개)
  let highlight = null;
  function setHighlight(idx) {
    if (highlight) { disposeObject(highlight); scene.remove(highlight); highlight = null; }
    if (idx == null) return;
    const b = buildings[idx];
    const g = extrude(b);
    highlight = new THREE.Mesh(g, new THREE.MeshBasicMaterial({
      color: 0x2563eb, transparent: true, opacity: 0.35 }));
    const edges = new THREE.LineSegments(new THREE.EdgesGeometry(g),
      new THREE.LineBasicMaterial({ color: 0x60a5fa }));
    highlight.add(edges);
    scene.add(highlight);
  }

  // ---- 시간대(태양 위치/색)
  function setTime(hour) {
    const tDay = (hour - 6) / 12;                 // 0(6시)~1(18시)
    const elev = Math.sin(Math.max(0, Math.min(1, tDay)) * Math.PI); // 0~1~0
    const azi = (hour - 12) / 12 * Math.PI;        // 정오=정남
    const r = R * 2, h = R * 0.15 + elev * R * 2;
    sun.position.set(Math.sin(azi) * r, h, -Math.cos(azi) * r * 0.4 + R * 0.46);
    sun.target.position.set(0, 0, 0);
    // 색/세기: 일출·일몰 따뜻하게, 야간 어둡게
    const night = hour < 6.5 || hour > 18.5;
    const warm = 1 - elev;                          // 낮을수록 주황
    sun.color.setHSL(0.09 + warm * 0.02, 0.4 + warm * 0.5, 0.6);
    sun.intensity = night ? 0.15 : 0.6 + elev * 2.0;
    hemi.intensity = night ? 0.25 : 0.55 + elev * 0.4;
    const bg = new THREE.Color().setHSL(0.6, 0.25, night ? 0.04 : 0.05 + elev * 0.06);
    scene.background = bg; scene.fog.color = bg;
  }
  setTime(14);

  // ---- 대기질 색안개 + 공기흐름 시뮬레이션
  const field = buildHeightField(buildings, bounds, fieldResolution(bounds));
  const wind = createWindParticles(bounds, field, 9000,
    { layerTop: hs.layerTop, topMax: hs.topMax, domain: R * 2 });
  const haze = createHaze(bounds, { layerTop: hs.layerTop });
  // 지오메트리 풍속 변화장. hScale=탐색거리 축, h0Scale=정규화높이 축(기본은 hScale 과 동일).
  const windMap = createWindSpeedField(terrain, field, { hScale: hs.hScale, ...(windTuning || {}) });
  scene.add(wind.points, haze.group, windMap.mesh);
  wind.setVisible(false); haze.setVisible(false); windMap.setVisible(false);

  // 건물 도메인 중심이 속한 행정단위(자치구/커뮤니티 디스트릭트)의 대기질로 색·밀도 결정
  const refDistrict = pickRefDistrict(districts, meta, site) || {};
  let overlayMetric = pickDefaultMetric(refDistrict);
  let overlayOn = false, flowOn = false, windSlice = slices[0].h;
  function refreshOverlay() {
    const v = metricValue(refDistrict, overlayMetric, siteId);   // extra 지표도 읽는다
    const tt = safeT(overlayMetric, v);
    const col = gradient(tt);
    haze.setColor(col);
    haze.setIntensity(overlayOn ? Math.min(1, 0.4 + tt * 1.1) : 0);
    wind.setColor(col);
  }
  refreshOverlay();
  const clock = new THREE.Clock();

  // ---- 레이캐스트(클릭)
  const raycaster = new THREE.Raycaster();
  function pick(ndc) {
    raycaster.setFromCamera(ndc, camera);
    const hit = raycaster.intersectObject(bldMesh, false)[0];
    if (!hit) { setHighlight(null); return null; }
    // 비인덱스 지오메트리: faceIndex 로 건물 탐색
    let lo = 0, hi = triPrefix.length - 1, idx = 0;
    while (lo <= hi) {
      const mid = (lo + hi) >> 1;
      if (triPrefix[mid] <= hit.faceIndex) { idx = mid; lo = mid + 1; } else hi = mid - 1;
    }
    setHighlight(idx);
    return buildings[idx];
  }

  const siteLabel = (site && site.label) || (meta.site && meta.site.label) || '강남역';
  const unitName = (site && site.airUnitName) || '자치구';

  // 외부(main.js)에서 실측 풍향을 밀어넣는 느슨한 결합 채널
  function applyWind({ dirDeg, speedMs } = {}) {
    if (typeof dirDeg === 'number' && isFinite(dirDeg)) api.setWindDir(((dirDeg % 360) + 360) % 360);
    // 정온(0 m/s)이면 속도를 건드리지 않는다 — main.js useMeasuredWind 와 규칙 동일.
    // (예전엔 0 → clamp→20 이 되어 UI 슬라이더 120 과 실제 값 20 이 어긋났다)
    if (typeof speedMs === 'number' && isFinite(speedMs) && speedMs > 0)
      api.setWindSpeed(clamp(Math.round(speedMs * 40 / 10) * 10, 20, 300));
  }
  const onWindSet = e => applyWind((e && e.detail) || {});

  const api = {
    name: 'build', siteId, scene, camera, controls,
    activate() { controls.enabled = true; clock.getDelta(); },
    resize(a) { camera.aspect = a; camera.updateProjectionMatrix(); },
    update() {
      controls.update();
      const dt = clock.getDelta(), t = clock.elapsedTime;
      if (flowOn) wind.update(dt, t);
      if (overlayOn) haze.animate(t);
    },
    pick,
    clearPick() { setHighlight(null); },
    // 대기질 오버레이 / 공기흐름
    setHaze(on) { overlayOn = on; haze.setVisible(on); refreshOverlay(); },
    setOverlayMetric(m) { overlayMetric = m; refreshOverlay(); },
    setFlow(on) { flowOn = on; wind.setVisible(on); },
    setWindDir(d) { wind.setWindDir(d); if (windMap.mesh.visible) windMap.update(d, windSlice); },
    setWindSpeed(s) { wind.setWindSpeed(s); },
    setFlowDensity(f) { wind.setDensity(f); },
    setWindSpeedMap(on) {
      windMap.setVisible(on);
      if (on) windMap.update(wind.getWind().dir, windSlice);
    },
    setWindSlice(h) { windSlice = h; if (windMap.mesh.visible) windMap.update(wind.getWind().dir, windSlice); },
    getWindSlice() { return windSlice; },
    windSlices: slices,                     // UI 가 읽어가는 사이트별 슬라이스 목록
    setWind: applyWind,                     // {dirDeg, speedMs}
    getWind() { return wind.getWind(); },
    heightStats: hs,
    overlayInfo() {
      const v = metricValue(refDistrict, overlayMetric, siteId);
      const t = safeT(overlayMetric, v);
      // cai 는 데이터의 등급 문자열(CAI 등급)이 곧 그 지표의 등급이다.
      // aqi 는 EPA 기준이므로 CAI 문자열(d.grade)을 쓰면 안 된다 — 서울 25개 중 10개가
      // grade='보통'(CAI) / AQI=0~50(좋음) 으로 서로 다른 지수를 가리킨다.
      const own = overlayMetric === 'cai' ? refDistrict.grade
        : overlayMetric === 'aqi' ? gradeFromAqi(refDistrict.aqi).label
          : null;
      // 상대 도메인 지표는 순위 등급(하위~상위) — 건강 등급 오독 방지
      const g = domains[overlayMetric] ? relGradeFromT(t) : gradeFromT(t);
      return { name: refDistrict.name || unitName,
        grade: own || (v == null ? '—' : g),
        value: v == null ? '—' : v, t, metric: overlayMetric, siteId,
        relative: !!domains[overlayMetric] };
    },
    setTime,
    setSatellite(on) {
      terrainMesh.material.map = on ? satTexture : null;
      terrainMesh.material.color.set(on ? 0xffffff : 0x5d6b4d);
      terrainMesh.material.needsUpdate = true;
    },
    setShadow(on) { sun.castShadow = on; renderer.shadowMap.needsUpdate = true; },
    setBuildings(on) { bldMesh.visible = on; if (!on) setHighlight(null); },
    title: (site && site.buildingTitle) || `${siteLabel} 3D 지형도`,
    stat: `건물 ${(m.buildingCount || buildings.length).toLocaleString()}개 · 반경 ${m.radius_m}m · `
      + `${siteLabel} (${m.center.lat.toFixed(4)}, ${m.center.lon.toFixed(4)})`,
    // ---- 사이트 전환용 자원 해제(계약 7)
    //  주의: 입력으로 받은 satTexture 도 함께 해제한다(뷰가 유일 소비자).
    //        호출자가 텍스처를 캐시해 재사용한다면 dispose({ disposeSatTexture:false }) 로 호출할 것.
    dispose({ disposeSatTexture = true } = {}) {
      removeEventListener('wind:set', onWindSet);
      controls.dispose();
      setHighlight(null);
      wind.dispose(); haze.dispose(); windMap.dispose();
      // 텍스처를 호출자가 재사용한다면 씬 순회 전에 참조를 끊어야 함께 해제되지 않는다
      if (!disposeSatTexture) terrainMesh.material.map = null;
      scene.traverse(disposeOne);
      if (disposeSatTexture && satTexture && satTexture.dispose) satTexture.dispose();
      if (sun.shadow && sun.shadow.map) { sun.shadow.map.dispose(); sun.shadow.map = null; }
      if (sun.dispose) sun.dispose();
      scene.clear();
      scene.background = null; scene.fog = null;
    },
  };
  // 실시간 풍향 브로드캐스트 수신(main.js 와 느슨한 결합)
  addEventListener('wind:set', onWindSet);
  return api;
}

// ---------------------------------------------------------------- 유틸
function pickDefaultMetric(d) {
  for (const k of ['cai', 'aqi', 'pm25', 'pm10']) if (d && d[k] != null) return k;
  return 'cai';
}

// 오버레이 기준 행정단위 선택 (우선순위)
//  ① site.airRefDistrict 명시  ② 사이트 라벨에 담긴 지명(강남역→강남구: 기존 동작 보존)
//  ③ 건물 도메인 중심을 대기 좌표계로 옮겨 그 점을 품는 단위  ④ 최근접 중심점
function pickRefDistrict(districts, meta, site) {
  const list = districts || [];
  if (!list.length) return null;
  if (site && site.airRefDistrict) {
    const byName = list.find(d => d.name === site.airRefDistrict);
    if (byName) return byName;
  }
  // site 미지정(구버전 호출) → 기존 하드코딩(강남구)을 그대로 유지
  if (!site) return list.find(d => d.name === '강남구') || list[0];
  const label = (site.label || '') + ' ' + (site.id || '');
  if (label.trim()) {
    // '강남구' → '강남' 이 사이트명에 있으면 그 단위. (강남역은 행정구역상 서초구 경계여서
    //  중심점 판정만으로는 기존 강남구 기준이 바뀐다)
    const hit = list.find(d => {
      const stem = String(d.name || '').replace(/(구|시|군)$/, '');
      return stem.length >= 2 && label.includes(stem);
    });
    if (hit) return hit;
  }
  const a = meta.air && meta.air.center, b = meta.building && meta.building.center;
  if (a && b) {
    const mLon = 111320 * Math.cos(a.lat * Math.PI / 180);
    const px = (b.lon - a.lon) * mLon, pz = -(b.lat - a.lat) * 110540;
    for (const d of list) if (ringsContain(d.rings, px, pz)) return d;
    let best = null, bd = Infinity;
    for (const d of list) {
      const c = d.centroid;
      if (!c) continue;
      const dd = (c[0] - px) ** 2 + (c[1] - pz) ** 2;
      if (dd < bd) { bd = dd; best = d; }
    }
    if (best) return best;
  }
  return list.find(d => d.name === '강남구') || list[0];
}

function ringsContain(rings, x, z) {
  if (!rings || !rings.length) return false;
  let inside = false;
  for (const ring of rings) {
    for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
      const [xi, zi] = ring[i], [xj, zj] = ring[j];
      if ((zi > z) !== (zj > z) && x < (xj - xi) * (z - zi) / (zj - zi) + xi) inside = !inside;
    }
  }
  return inside;
}

// 오브젝트 1개의 GPU 자원 해제(자식 제외 — scene.traverse 와 함께 쓴다)
function disposeOne(o) {
  if (!o) return;
  if (o.geometry && o.geometry.dispose) o.geometry.dispose();
  const mats = Array.isArray(o.material) ? o.material : (o.material ? [o.material] : []);
  for (const mat of mats) {
    for (const k in mat) {
      const v = mat[k];
      if (v && v.isTexture && v.dispose) v.dispose();
    }
    if (mat.dispose) mat.dispose();
  }
}
// 자식까지 재귀 해제(하이라이트처럼 씬에서 먼저 떼어낸 오브젝트용)
function disposeObject(o) {
  if (!o) return;
  disposeOne(o);
  if (o.children) for (const c of o.children) disposeObject(c);
}

// ---------------------------------------------------------------- 지형 메쉬
function buildTerrain(t, m, satTexture) {
  const { nx, nz, minX, maxX, minZ, maxZ, heights } = t;
  const geo = new THREE.BufferGeometry();
  const pos = new Float32Array(nx * nz * 3);
  const uv = new Float32Array(nx * nz * 2);
  const sb = m.satBounds, bb = m.bbox;
  // 로컬좌표→위경도→위성이미지 UV
  const mLon = 111320 * Math.cos(m.center.lat * Math.PI / 180);
  for (let j = 0; j < nz; j++) {
    for (let i = 0; i < nx; i++) {
      const idx = j * nx + i;
      const x = minX + (i / (nx - 1)) * (maxX - minX);
      const z = minZ + (j / (nz - 1)) * (maxZ - minZ);
      pos[idx * 3] = x; pos[idx * 3 + 1] = heights[idx]; pos[idx * 3 + 2] = z;
      const lon = m.center.lon + x / mLon;
      const lat = m.center.lat - z / 110540;
      uv[idx * 2] = (lon - sb.west) / (sb.east - sb.west);
      uv[idx * 2 + 1] = (lat - sb.south) / (sb.north - sb.south);
    }
  }
  const idxArr = [];
  for (let j = 0; j < nz - 1; j++)
    for (let i = 0; i < nx - 1; i++) {
      const a = j * nx + i, b = a + 1, c = a + nx, d = c + 1;
      idxArr.push(a, c, b, b, c, d);
    }
  geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  geo.setAttribute('uv', new THREE.BufferAttribute(uv, 2));
  geo.setIndex(idxArr);
  geo.computeVertexNormals();
  const mesh = new THREE.Mesh(geo, new THREE.MeshStandardMaterial({
    map: satTexture, roughness: 0.95, metalness: 0 }));
  mesh.receiveShadow = true;
  return mesh;
}

// ---------------------------------------------------------------- 건물 압출
function extrude(b) {
  const fp = b.footprint;
  const shape = new THREE.Shape();
  shape.moveTo(fp[0][0], -fp[0][1]);
  for (let k = 1; k < fp.length; k++) shape.lineTo(fp[k][0], -fp[k][1]);
  shape.closePath();
  const depth = Math.max(b.height - b.minHeight, 2);
  const g = new THREE.ExtrudeGeometry(shape, { depth, bevelEnabled: false, steps: 1 });
  g.rotateX(-Math.PI / 2);
  g.translate(0, b.baseElevation + b.minHeight, 0);
  return g;
}

function buildBuildings(buildings) {
  const geos = [];
  const triPrefix = [];     // triPrefix[i] = i번째 건물 시작 삼각형 인덱스
  let tris = 0;
  const cBase = new THREE.Color(0xc2c6cc), cTop = new THREE.Color(0xf2f4f7);
  for (let i = 0; i < buildings.length; i++) {
    const b = buildings[i];
    if (!b.footprint || b.footprint.length < 3) { triPrefix.push(tris); continue; }
    let g;
    try { g = extrude(b); } catch { triPrefix.push(tris); continue; }
    const cnt = g.attributes.position.count;
    const col = new Float32Array(cnt * 3);
    const top = b.baseElevation + b.height, bot = b.baseElevation + b.minHeight;
    for (let v = 0; v < cnt; v++) {
      const yy = g.attributes.position.getY(v);
      const tt = top > bot ? (yy - bot) / (top - bot) : 1;
      const c = cBase.clone().lerp(cTop, 0.3 + 0.7 * tt);
      col[v * 3] = c.r; col[v * 3 + 1] = c.g; col[v * 3 + 2] = c.b;
    }
    g.setAttribute('color', new THREE.BufferAttribute(col, 3));
    g.deleteAttribute('uv');     // 통일(병합 호환)
    triPrefix.push(tris);
    tris += cnt / 3;
    geos.push(g);
  }
  const merged = mergeGeometries(geos, false);
  merged.computeVertexNormals();
  const mesh = new THREE.Mesh(merged, new THREE.MeshStandardMaterial({
    vertexColors: true, roughness: 0.8, metalness: 0.04 }));
  mesh.castShadow = true; mesh.receiveShadow = true;
  geos.forEach(g => g.dispose());
  return { mesh, triPrefix };
}
