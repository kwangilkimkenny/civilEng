import * as THREE from 'three';
import { createBuildingView } from './buildingView.js';
import { createAirView } from './airView.js';
// util 은 다른 에이전트가 신규 export(metricsFor/aqiFrom/gradeFromAqi …)를 추가 중이다.
// 이름있는 import 는 export 가 아직 없으면 모듈 링크 자체가 실패하므로 네임스페이스로 받는다.
import * as util from './util.js';

const canvas = document.getElementById('app');
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.outputColorSpace = THREE.SRGBColorSpace;

const $ = id => document.getElementById(id);

// ---------------------------------------------------------------- 전역 상태
let sites = [];          // sites.json (사이트 목록)
let site = null;         // 현재 사이트 정의
let cur = null;          // 현재 사이트 데이터 {base,meta,terrain,buildings,districts}
let views = null;        // {build, air}
let active = null;
let mode = 'build';
let metrics = { map: {}, keys: [] };   // 현재 사이트에서 쓸 수 있는 지표
let satTexture = null;
let uiBound = false, switching = false;
const dataCache = new Map();           // siteId -> JSON 묶음(텍스처는 매번 재로드)

// sites.json 이 아직 없을 때의 폴백(기존 단일 사이트 = web/data/*.json 루트)
const LEGACY_SITE = {
  id: 'seoul_gangnam', legacy: true, label: '서울 강남역', labelEn: 'Gangnam, Seoul', flag: 'KR',
  center: { lat: 37.4979, lon: 127.0276 }, radius_m: 1300,
  airLabel: '서울 25개 자치구', airUnitName: '자치구', airMeasure: 'realtime',
  buildingTitle: '강남역 3D 지형도', landmarks: [], windSource: null,
};

// 디버그/검증 훅: 사이트 전환 시 GPU 자원 누수를 renderer.info 로 확인한다.
//   __app.info() → { geometries, textures, programs, calls, triangles }
window.__app = {
  renderer,
  info: () => ({ ...renderer.info.memory, programs: renderer.info.programs.length,
    calls: renderer.info.render.calls, triangles: renderer.info.render.triangles }),
  get site() { return site; }, get views() { return views; }, get mode() { return mode; },
  get sites() { return sites; },
  switchSite: id => switchSite(id), setMode: n => setMode(n), gotoLandmark: i => gotoLandmark(i),
};

boot();

// ---------------------------------------------------------------- 부팅
async function boot() {
  try {
    sites = await loadSites();
    buildSiteBar();
    const h = readHash();
    const first = sites.find(s => s.id === h.site) || sites[0];
    if (h.mode === 'air' || h.mode === 'build') mode = h.mode;
    await switchSite(first.id, h);
    bindUI();
    startLoop();
  } catch (err) {
    showLoading('데이터 로드 실패 — 로컬 서버로 열었는지 확인하세요. ' + err, true);
    console.error(err);
  }
}

async function loadSites() {
  try {
    const r = await fetch('./data/sites.json');
    if (!r.ok) throw new Error('no sites.json');
    const j = await r.json();
    if (Array.isArray(j) && j.length) return j;
  } catch { /* 폴백 */ }
  return [LEGACY_SITE];
}

// ---------------------------------------------------------------- 데이터 로드
const getJSON = async url => {
  const r = await fetch(url);
  if (!r.ok) throw new Error(url + ' ' + r.status);
  return r.json();
};

async function fetchSet(base) {
  const [meta, terrain, buildings, districts] = await Promise.all(
    ['meta', 'terrain', 'buildings', 'districts'].map(n => getJSON(base + n + '.json')));
  return { base, meta, terrain, buildings, districts };
}

async function loadSiteData(s) {
  if (dataCache.has(s.id)) return dataCache.get(s.id);
  // 사이트 폴더 우선. 루트 './data/' 는 **강남 레거시 데이터**이므로
  // seoul_gangnam 에만 폴백을 허용한다. 다른 사이트가 여기로 떨어지면
  // '뉴욕 브롱크스' 라벨 아래 서울 지오메트리 + ppm 미변환 대기질이 조용히 표시된다.
  const bases = s.legacy || s.id === 'seoul_gangnam'
    ? [`./data/${s.id}/`, './data/'] : [`./data/${s.id}/`];
  let d = null, last = null;
  for (const b of bases) {
    try {
      const got = await fetchSet(b);
      // 폴더는 있는데 내용이 다른 사이트인 경우까지 차단(meta.site.id 대조)
      const mid = got.meta && got.meta.site && got.meta.site.id;
      if (mid && mid !== s.id) throw new Error(`메타 사이트 불일치: ${mid} ≠ ${s.id}`);
      d = got; break;
    } catch (e) { last = e; }
  }
  if (!d) throw last || new Error('데이터 없음');
  dataCache.set(s.id, d);
  return d;
}

function loadTexture(url) {
  return new Promise(res => new THREE.TextureLoader().load(url, res, undefined, () => res(null)));
}
function fallbackTexture() {
  const t = new THREE.DataTexture(new Uint8Array([90, 100, 84, 255]), 1, 1);
  t.needsUpdate = true;
  return t;
}

// ---------------------------------------------------------------- 사이트 전환
async function switchSite(id, restore = {}) {
  if (switching) return;
  switching = true;
  const s = sites.find(x => x.id === id) || sites[0];
  const hadViews = !!views;
  showLoading(`${s.label || '데이터'} 불러오는 중…`);
  try {
    const data = await loadSiteData(s);

    disposeViews();                       // 계약 7: GPU 자원 해제
    const tex = await loadTexture(data.base + 'satellite.jpg') || fallbackTexture();
    tex.colorSpace = THREE.SRGBColorSpace;
    tex.anisotropy = renderer.capabilities.getMaxAnisotropy();
    satTexture = tex;

    site = s; cur = data;
    metrics = metricsOf(s.id);
    views = {
      build: createBuildingView(renderer, {
        meta: data.meta, terrain: data.terrain, buildings: data.buildings,
        satTexture: tex, districts: data.districts, site: s }),
      air: createAirView(renderer, { meta: data.meta, districts: data.districts, site: s }),
    };
    active = views.build;

    applySiteUI();
    resize();
    setMode(restore.mode === 'air' || restore.mode === 'build' ? restore.mode : mode);
    applyRestore(restore);
    hideLoading();
  } catch (err) {
    console.error(err);
    // 최초 로드 실패는 boot 로 넘겨 전체 에러 화면을 띄운다
    if (!hadViews) throw err;
    showLoading(`${s.label} 데이터를 불러오지 못했습니다 — ${err}`, true);
    setTimeout(hideLoading, 3000);
  } finally {
    switching = false;
  }
}

function disposeViews() {
  if (!views) return;
  for (const v of Object.values(views)) {
    try {
      if (typeof v.dispose === 'function') v.dispose();
      else fallbackDispose(v);            // dispose() 미구현 대비 안전망
    } catch (e) { console.warn('dispose 실패', e); }
  }
  views = null; active = null;
  renderer.renderLists.dispose();
}

// dispose() 가 아직 없는 뷰를 위한 최소 해제(씬 순회)
function fallbackDispose(v) {
  if (v.controls && v.controls.dispose) v.controls.dispose();
  if (!v.scene) return;
  v.scene.traverse(o => {
    if (o.geometry) o.geometry.dispose();
    const mats = Array.isArray(o.material) ? o.material : (o.material ? [o.material] : []);
    for (const m of mats) {
      for (const k of Object.keys(m)) {
        const val = m[k];
        if (val && val.isTexture) val.dispose();
      }
      m.dispose();
    }
  });
  v.scene.clear();
}

// ---------------------------------------------------------------- 지표 정규화
// util.metricsFor 는 배열/객체 어느 쪽으로 오든 {map, keys} 로 정규화한다.
function metricsOf(siteId) {
  let M = null;
  if (typeof util.metricsFor === 'function') { try { M = util.metricsFor(siteId); } catch { M = null; } }
  if (!M) M = util.METRICS;
  if (Array.isArray(M)) {
    const map = {}, keys = [];
    for (const it of M) {
      const k = it.key || it.id || it.metric;
      if (!k) continue;
      map[k] = it; keys.push(k);
    }
    return { map, keys };
  }
  return { map: M, keys: Object.keys(M) };
}
const mdef = k => metrics.map[k] || (util.METRICS && util.METRICS[k]) || { label: k, unit: '', th: [1, 2, 3] };
const safeT = (k, v) => { try { return util.metricT(k, v); } catch { return 0; } };

// ---------------------------------------------------------------- 사이트별 UI
function applySiteUI() {
  document.title = `${site.label} 3D 지도 · 대기환경 시각화`;
  for (const b of document.querySelectorAll('#sitebar button'))
    b.classList.toggle('active', b.dataset.site === site.id);

  // 지점 이동 드롭다운
  const sel = $('landmarkSel');
  sel.innerHTML = '<option value="">📍 지점 이동…</option>';
  (site.landmarks || []).forEach((lm, i) => {
    const o = document.createElement('option');
    o.value = String(i);
    o.textContent = `${i + 1}. ${lm.name}` + (lm.outside ? ' (반경 밖)' : '');
    if (lm.outside) { o.style.color = '#6b7280'; o.title = '사이트 반경 밖 — 3D 도메인 외부 지점'; }
    sel.appendChild(o);
  });
  $('navbar').classList.toggle('hidden', !(site.landmarks || []).length);

  // 지표 셀렉트 재구성
  fillMetricSelect($('airMetric'), metrics.keys);
  fillMetricSelect($('hazeMetric'), metrics.keys);
  const def = defaultMetric();
  $('airMetric').value = def;
  try { views.air.setMetric(def); } catch { /* 뷰가 자체 기본값 사용 */ }
  const hz = metrics.keys.includes($('hazeMetric').value) ? $('hazeMetric').value : def;
  $('hazeMetric').value = hz;
  try { views.build.setOverlayMetric(hz); } catch { }

  // 풍속맵 높이 슬라이스: 사이트 건물 높이 분포에 맞춘 목록(뷰가 제공)
  fillSliceSelect();
  // 행정단위 명칭(자치구 / 커뮤니티 디스트릭트)
  $('tgLabelsText').textContent = `${site.airUnitName || '자치구'} 라벨`;

  pushControls();
  showHazeGrade();          // 이전 사이트의 기준 자치구 문구가 남지 않도록 갱신
  applyWindInfo();
}

// 사이트를 바꿔도 컨트롤 패널의 현재 상태를 새 뷰에 그대로 반영
function pushControls() {
  const B = views.build, A = views.air, t = (fn) => { try { fn(); } catch { } };
  t(() => B.setTime(parseFloat($('timeSlider').value)));
  t(() => B.setSatellite($('tgSat').checked));
  t(() => B.setShadow($('tgShadow').checked));
  t(() => B.setBuildings($('tgBld').checked));
  t(() => B.setHaze($('tgHaze').checked));
  t(() => B.setFlow($('tgFlow').checked));
  t(() => B.setWindDir(+$('windDir').value));
  t(() => B.setWindSpeed(+$('windSpeed').value));
  t(() => B.setFlowDensity(+$('flowDensity').value));
  t(() => B.setWindSlice(+$('windSlice').value));
  t(() => B.setWindSpeedMap($('tgWindMap').checked));
  t(() => A.setLabels($('tgLabels').checked));
}

function fillMetricSelect(sel, keys) {
  const list = keys.length ? keys : Object.keys(util.METRICS || {});
  sel.innerHTML = '';
  for (const k of list) {
    const d = mdef(k);
    const o = document.createElement('option');
    o.value = k; o.textContent = d.label + (d.unit ? ` (${d.unit})` : '');
    sel.appendChild(o);
  }
}
// 사이트 지표 목록의 첫 항목(서울=cai, 브롱크스=pm25).
// NYC 는 aqi 대역이 33~40 으로 극도로 좁아 기본값으로 쓰면 12개 CD 가 단색이 된다.
function defaultMetric() {
  return metrics.keys[0] || 'cai';
}

// 색안개 기준 행정단위·등급 표시. 사이트를 바꿔도 갱신되도록 모듈 스코프에 둔다
// (bindUI 안의 클로저로 두면 서울에서 켠 "강남구 보통" 문구가 브롱크스에서도 그대로 남는다)
function showHazeGrade() {
  let o = {};
  try { o = views.build.overlayInfo() || {}; } catch { }
  $('hazeGrade').textContent = $('tgHaze').checked ? `${o.name || ''} ${o.grade || ''}`.trim() : '';
}

// #windSlice 옵션을 뷰의 windSlices 로 재구성(정적 2/40/90 은 10m 슬라이스가 빠져 있었다)
function fillSliceSelect() {
  const sel = $('windSlice');
  let list = null;
  try { list = views.build.windSlices; } catch { }
  if (!Array.isArray(list) || !list.length) list = [{ h: 2, label: '보행자 2m' }];
  const prev = sel.value;
  sel.innerHTML = '';
  for (const s of list) {
    const o = document.createElement('option');
    o.value = String(s.h); o.textContent = s.label;
    sel.appendChild(o);
  }
  sel.value = list.some(s => String(s.h) === prev) ? prev : String(list[0].h);
  $('windLegendTitle').textContent = '지오메트리에 의한 풍속 변화 · ' + sel.selectedOptions[0].textContent;
}

// ---- 실측 풍향(브롱크스: NWS KLGA)
function applyWindInfo() {
  const w = cur && cur.meta && cur.meta.wind;
  const box = $('windBox');
  if (!w || w.dirDeg == null) { box.classList.add('hidden'); return; }
  box.classList.remove('hidden');
  const sp = w.speedMs == null ? null : Number(w.speedMs);
  // 정온(calm): NWS 는 무풍일 때 풍향/풍속을 모두 0 으로 보고한다.
  // 이때 0° 를 '북풍' 으로 읽으면 오독이므로 명시적으로 표기한다.
  const calm = sp === 0;
  $('windText').textContent = calm
    ? `실측 무풍(정온) 0.0m/s${w.station ? ` (${w.station})` : ''}`
    : `실측 풍향 ${Math.round(w.dirDeg)}° ${compass(w.dirDeg)}`
      + (sp == null ? '' : ` ${sp.toFixed(1)}m/s`)
      + (w.station ? ` (${w.station})` : '');
  box.classList.toggle('hidden', mode !== 'build');
}

// 실측 m/s → 파티클 속도 슬라이더(20~300) 대략 매핑. 3m/s ≈ 기본값 120.
// buildingView.applyWind 의 변환식과 **반드시 동일해야 한다**(둘 다 적용되기 때문).
const msToSlider = ms => Math.max(20, Math.min(300, Math.round(ms * 40 / 10) * 10));

function useMeasuredWind() {
  const w = cur && cur.meta && cur.meta.wind;
  if (!w || w.dirDeg == null) return;
  const d = Math.round(w.dirDeg);
  $('windDir').value = d;
  $('windDirVal').textContent = `${d}° ${compass(d)}`;
  try { views.build.setWindDir(d); } catch { }
  // 정온(0 m/s)이면 슬라이더를 건드리지 않는다.
  //  0 을 그대로 넣으면 파티클이 최소속도로 굳어 화면이 정지한 것처럼 보이고,
  //  슬라이더 표시(120)와 실제 시뮬레이션 값(20)이 어긋난다.
  if (w.speedMs != null && w.speedMs > 0) {
    const s = msToSlider(w.speedMs);
    $('windSpeed').value = s; $('windSpeedVal').textContent = s;
    try { views.build.setWindSpeed(s); } catch { }
  }
  // buildingView 가 별도 처리를 원할 경우를 위한 보조 신호
  dispatchEvent(new CustomEvent('wind:set', { detail: { dirDeg: d, speedMs: w.speedMs, station: w.station } }));
  syncHash();
}

// ---------------------------------------------------------------- 사이트 바
function buildSiteBar() {
  const bar = $('sitebar');
  bar.innerHTML = '';
  if (sites.length < 2) { bar.classList.add('hidden'); return; }
  bar.classList.remove('hidden');
  for (const s of sites) {
    const b = document.createElement('button');
    b.dataset.site = s.id;
    b.textContent = `${flagEmoji(s.flag)} ${s.label}`;
    b.title = s.labelEn || s.label;
    b.onclick = () => { if (s.id !== (site && site.id)) switchSite(s.id).then(syncHash); };
    bar.appendChild(b);
  }
}
const flagEmoji = cc => (typeof cc === 'string' && cc.length === 2)
  ? String.fromCodePoint(...[...cc.toUpperCase()].map(c => 0x1f1e6 + c.charCodeAt(0) - 65))
  : '🏙';

// ---------------------------------------------------------------- 모드 전환
function setMode(name) {
  if (!views) return;
  if (active) { active.controls.enabled = false; active.clearPick(); }
  tween = null;
  mode = name;
  active = views[name];
  active.activate();
  $('btnBuild').classList.toggle('active', name === 'build');
  $('btnAir').classList.toggle('active', name === 'air');
  $('ctlBuild').classList.toggle('hidden', name !== 'build');
  $('ctlAir').classList.toggle('hidden', name !== 'air');
  $('legend').style.display = name === 'air' ? 'block' : 'none';
  $('windLegend').style.display = (name === 'build' && $('tgWindMap').checked) ? 'block' : 'none';
  $('detail').style.display = 'none';
  applyWindInfo();
  if (name === 'build') {
    $('infoTitle').textContent = views.build.title || site.buildingTitle || `${site.label} 3D 지형도`;
    $('infoStat').textContent = buildStat();
    $('infoHint').textContent = '건물 클릭=정보 · 드래그=회전 · 휠=줌 · 숫자키=지점 이동';
  } else {
    $('infoTitle').textContent = `${site.label} 대기환경 현황`;
    $('infoStat').textContent = airStat();
    $('infoHint').textContent = `${site.airUnitName || '자치구'} 클릭=상세 · 높이·색=오염도`;
    updateLegend(currentAirMetric());
  }
  syncHash();
}
const currentAirMetric = () => {
  try { return views.air.getMetric(); } catch { return $('airMetric').value || defaultMetric(); }
};

// 뷰가 아직 사이트 인식을 못하면(하드코딩 문구) 사이트 데이터로 교체
function buildStat() {
  const s = String(views.build.stat || '');
  if (site.id !== 'seoul_gangnam' && s.includes('강남')) {
    const m = cur.meta.building;
    return `건물 ${(m.buildingCount || 0).toLocaleString()}개 · 반경 ${m.radius_m}m · `
      + `${site.label} (${m.center.lat.toFixed(4)}, ${m.center.lon.toFixed(4)})`;
  }
  return s;
}
// airView.stat 은 이미 "브롱크스 12개 커뮤니티 디스트릭트 · 2024 연평균 대기환경" 형태로
// 단위 개수까지 포함한다 → 여기서 개수를 또 붙이면 중복된다. 측정시각만 덧붙인다.
function airStat() {
  let s = String(views.air.stat || '').trim();
  if (site.id !== 'seoul_gangnam' && s.includes('서울')) s = '';   // 구버전 하드코딩 방어
  if (!s) {
    const meas = (site.airMeasure === 'annual_mean') ? '연평균' : '실시간';
    const n = (cur.meta.air && (cur.meta.air.unitCount ?? cur.meta.air.districtCount))
      || (cur.districts || []).length;
    s = `${site.airLabel || `${site.label} ${n}개 ${site.airUnitName || '자치구'}`} · ${meas} 대기환경`;
  }
  const at = (views.air.measuredAt ?? (cur.meta.air || {}).measuredAt) || '';
  const t = fmtTime(at);
  // 연평균은 measureText 에 이미 연도가 들어가 있어 "측정 2024" 를 또 쓰지 않는다
  return (t && site.airMeasure !== 'annual_mean') ? `${s} · 측정 ${t}` : s;
}

// ---------------------------------------------------------------- 지점 이동
// 계약 3 과 동일한 투영: x=(lon-lon0)*m_per_deg_lon(lat0), z=-(lat-lat0)*110540
function project(lat, lon, center) {
  const mLon = 111320 * Math.cos(center.lat * Math.PI / 180);
  return { x: (lon - center.lon) * mLon, z: -(lat - center.lat) * 110540 };
}

let tween = null;
function flyTo(x, z, { y = 40, dur = 1200 } = {}) {
  if (!active) return;
  const cam = active.camera, tgt = active.controls.target;
  const off = new THREE.Vector3().subVectors(cam.position, tgt);
  let len = off.length();
  if (!isFinite(len) || len < 1) len = 900;
  len = Math.min(1400, Math.max(400, len));
  off.normalize().multiplyScalar(len);
  tween = {
    view: active, t0: performance.now(), dur,
    from: { tx: tgt.x, ty: tgt.y, tz: tgt.z, cx: cam.position.x, cy: cam.position.y, cz: cam.position.z },
    to: { tx: x, ty: y, tz: z, cx: x + off.x, cy: Math.max(80, y + off.y), cz: z + off.z },
  };
  active.controls.enabled = false;
}
function stepTween() {
  if (!tween) return;
  if (tween.view !== active) { tween = null; return; }
  const k = Math.min(1, (performance.now() - tween.t0) / tween.dur);
  const e = k < 0.5 ? 4 * k * k * k : 1 - Math.pow(-2 * k + 2, 3) / 2;   // easeInOutCubic
  const f = tween.from, t = tween.to, L = (a, b) => a + (b - a) * e;
  active.controls.target.set(L(f.tx, t.tx), L(f.ty, t.ty), L(f.tz, t.tz));
  active.camera.position.set(L(f.cx, t.cx), L(f.cy, t.cy), L(f.cz, t.cz));
  if (k >= 1) { tween.view.controls.enabled = true; tween = null; syncHash(); }
}

function gotoLandmark(i) {
  const lm = (site.landmarks || [])[i];
  if (!lm || !views) return;
  if (mode !== 'build') setMode('build');       // 지점 이동은 건물 3D 기준
  const p = project(lm.lat, lm.lon, cur.meta.building.center);
  flyTo(p.x, p.z);
  $('landmarkSel').value = String(i);
  $('infoHint').textContent = lm.outside
    ? `📍 ${lm.name} — 반경 밖 지점(3D 데이터 없음)`
    : `📍 ${lm.name} 으로 이동`;
}

// ---------------------------------------------------------------- URL 해시
function readHash() {
  const h = location.hash.replace(/^#/, '');
  const o = {};
  for (const kv of h.split('&')) {
    if (!kv) continue;
    const i = kv.indexOf('=');
    if (i < 0) continue;
    o[decodeURIComponent(kv.slice(0, i))] = decodeURIComponent(kv.slice(i + 1));
  }
  return {
    site: o.site, mode: o.mode,
    x: o.x == null ? null : parseFloat(o.x),
    z: o.z == null ? null : parseFloat(o.z),
    dir: o.dir == null ? null : parseFloat(o.dir),
  };
}
function applyRestore(h) {
  if (!views) return;
  if (h.dir != null && isFinite(h.dir)) {
    const d = Math.round(h.dir);
    $('windDir').value = d; $('windDirVal').textContent = `${d}° ${compass(d)}`;
    try { views.build.setWindDir(d); } catch { }
  }
  if (h.x != null && h.z != null && isFinite(h.x) && isFinite(h.z)) {
    const tgt = active.controls.target, cam = active.camera;
    const off = new THREE.Vector3().subVectors(cam.position, tgt);
    tgt.set(h.x, tgt.y, h.z);
    cam.position.copy(tgt).add(off);
  }
  syncHash();
}
let lastHash = '';
function syncHash() {
  if (!active || !site) return;
  const t = active.controls.target;
  const h = `#site=${encodeURIComponent(site.id)}&mode=${mode}`
    + `&x=${Math.round(t.x)}&z=${Math.round(t.z)}&dir=${$('windDir').value}`;
  if (h === lastHash) return;
  lastHash = h;
  history.replaceState(null, '', h);
}
addEventListener('hashchange', () => {
  const h = readHash();
  if (h.site && site && h.site !== site.id && sites.some(s => s.id === h.site)) {
    switchSite(h.site, h);
  } else if (h.mode && h.mode !== mode) setMode(h.mode);
});

// ---------------------------------------------------------------- UI 바인딩(1회)
function bindUI() {
  if (uiBound) return;
  uiBound = true;
  for (const el of ['topbar', 'info', 'controls']) $(el).classList.remove('hidden');
  addEventListener('resize', resize);

  $('btnBuild').onclick = () => setMode('build');
  $('btnAir').onclick = () => setMode('air');
  $('landmarkSel').onchange = e => { if (e.target.value !== '') gotoLandmark(+e.target.value); };
  $('btnApplyWind').onclick = useMeasuredWind;

  // ---- 건물 컨트롤
  $('timeSlider').oninput = e => {
    const h = parseFloat(e.target.value);
    views.build.setTime(h);
    const hh = Math.floor(h), mm = Math.round((h - hh) * 60);
    $('timeVal').textContent = `${hh}:${mm.toString().padStart(2, '0')}`;
  };
  $('tgSat').onchange = e => views.build.setSatellite(e.target.checked);
  $('tgShadow').onchange = e => views.build.setShadow(e.target.checked);
  $('tgBld').onchange = e => views.build.setBuildings(e.target.checked);

  // 대기질 색안개
  $('tgHaze').onchange = e => { views.build.setHaze(e.target.checked); showHazeGrade(); };
  $('hazeMetric').onchange = e => { views.build.setOverlayMetric(e.target.value); showHazeGrade(); };
  // 공기흐름
  $('tgFlow').onchange = e => views.build.setFlow(e.target.checked);
  $('windDir').oninput = e => {
    const d = +e.target.value;
    views.build.setWindDir(d);
    $('windDirVal').textContent = `${d}° ${compass(d)}`;
  };
  $('windSpeed').oninput = e => { views.build.setWindSpeed(+e.target.value); $('windSpeedVal').textContent = e.target.value; };
  $('flowDensity').oninput = e => { views.build.setFlowDensity(+e.target.value); $('flowDensityVal').textContent = Math.round(e.target.value * 100) + '%'; };
  $('tgWindMap').onchange = e => {
    views.build.setWindSpeedMap(e.target.checked);
    $('windLegend').style.display = e.target.checked ? 'block' : 'none';
  };
  $('windSlice').onchange = e => {
    views.build.setWindSlice(+e.target.value);
    $('windLegendTitle').textContent = '지오메트리에 의한 풍속 변화 · ' + e.target.selectedOptions[0].textContent;
  };

  // ---- 대기 컨트롤
  $('airMetric').onchange = e => { views.air.setMetric(e.target.value); updateLegend(e.target.value); };
  $('tgLabels').onchange = e => views.air.setLabels(e.target.checked);
  $('detailClose').onclick = () => { $('detail').style.display = 'none'; active.clearPick(); };

  bindPointer();
  bindKeys();
}

function resize() {
  renderer.setSize(innerWidth, innerHeight);
  const a = innerWidth / innerHeight;
  if (views) { views.build.resize(a); views.air.resize(a); }
}

// ---- 키보드: 숫자키=지점 이동, [ ] = 사이트 전환
function bindKeys() {
  addEventListener('keydown', e => {
    const tag = (e.target.tagName || '').toLowerCase();
    if (tag === 'input' || tag === 'select' || tag === 'textarea') return;
    if (e.metaKey || e.ctrlKey || e.altKey) return;
    if (e.key >= '1' && e.key <= '9') { gotoLandmark(+e.key - 1); return; }
    if (e.key === '[' || e.key === ']') {
      if (sites.length < 2 || switching) return;
      const i = sites.findIndex(s => s.id === site.id);
      const n = (i + (e.key === ']' ? 1 : sites.length - 1)) % sites.length;
      switchSite(sites[n].id).then(syncHash);
    }
  });
}

// ---- 포인터 (클릭 vs 드래그 구분, 대기씬 hover)
function bindPointer() {
  const ndc = new THREE.Vector2();
  let downX = 0, downY = 0, moved = false;
  canvas.addEventListener('pointerdown', e => { downX = e.clientX; downY = e.clientY; moved = false; });
  canvas.addEventListener('pointermove', e => {
    if (Math.abs(e.clientX - downX) + Math.abs(e.clientY - downY) > 6) moved = true;
    if (active && active.name === 'air' && e.buttons === 0) { toNDC(e, ndc); active.pick(ndc, true); }
  });
  canvas.addEventListener('pointerup', e => {
    if (moved || !active) return;
    toNDC(e, ndc);
    const r = active.pick(ndc, false);
    if (r) showDetail(r); else $('detail').style.display = 'none';
  });
  function toNDC(e, v) {
    const rect = canvas.getBoundingClientRect();
    v.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
    v.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
  }
}

// ---------------------------------------------------------------- 상세 카드
function showDetail(r) {
  const el = $('detailBody');
  if (active.name === 'build') {
    el.innerHTML = `
      <h2>${esc(r.name || '건물')}</h2>
      <div class="sub">${esc(typeLabel(r.type))}</div>
      ${kv('높이', r.height.toFixed(1) + ' m')}
      ${kv('층수', r.levels || est(r.height) + '층(추정)')}
      ${kv('바닥 고도', r.baseElevation.toFixed(1) + ' m')}
      ${kv('옥상 고도', (r.baseElevation + r.height).toFixed(1) + ' m')}
      ${r.yearBuilt ? kv('준공', r.yearBuilt + '년') : ''}
      ${r.bin ? kv('BIN', esc(r.bin)) : ''}`;
  } else {
    const m = r.metric || currentAirMetric();
    const g = airGrade(r, m);
    const d = mdef(m);
    const meas = r.measureText
      || ((r.measure === 'annual_mean' || site.airMeasure === 'annual_mean') ? '연평균' : '실시간');
    // 행 목록은 airView(=util.detailRows) 가 사이트별로 만들어 준다.
    // 직접 extra 를 순회하면 units/periods 같은 메타 객체까지 [object Object] 로 찍힌다.
    const rows = Array.isArray(r.rows) && r.rows.length
      ? r.rows.map(x => kv(esc(x.k), esc(x.v)))
      : fallbackRows(r);
    const mv = r.metricText || fmtV(util.metricValue ? util.metricValue(r, m, site.id) : r[m]);
    const note = r.metricNote ? `<div class="sub" style="margin:6px 0 0">※ ${esc(r.metricNote)}</div>` : '';
    el.innerHTML = `
      <h2>${esc(r.name)}</h2>
      <div class="sub">${esc(r.nameEn || '')}${r.nameEn ? ' · ' : ''}${esc(meas)}</div>
      <span class="badge" style="background:${g.color}">${esc(g.label)} · ${esc(String(d.label).split(' ')[0])} ${esc(mv)}</span>
      ${rows.join('')}${note}`;
  }
  $('detail').style.display = 'block';
}

// 뱃지 등급/색. 뱃지는 "선택한 지표"의 등급이어야 한다.
//  cai → 원본 등급 문자열 / aqi → EPA 등급 / 그 외 → 뷰가 계산한 색스케일 등급
const gcolor = lb => (util.GRADE_COLOR || {})[lb] || (util.REL_GRADE_COLOR || {})[lb] || '#888';
function airGrade(r, m) {
  if (m === 'cai' && r.grade) return { label: r.grade, color: gcolor(r.grade) };
  if (m === 'aqi' && r.aqi != null && typeof util.gradeFromAqi === 'function') {
    try { const g = util.gradeFromAqi(r.aqi); if (g) return { label: g.label || '—', color: g.color || '#888' }; }
    catch { }
  }
  if (r.metricGrade) return { label: r.metricGrade, color: gcolor(r.metricGrade) };
  if (r.grade) return { label: r.grade, color: gcolor(r.grade) };
  const lb = util.gradeFromT(safeT(m, r[m]));
  return { label: lb, color: gcolor(lb) };
}
// airView 가 rows 를 못 주는 구버전 대비 최소 폴백(수치 필드만, extra 는 건드리지 않는다)
function fallbackRows(r) {
  const out = [];
  const add = (k, v, u, dg) => { if (v != null && isFinite(v)) out.push(kv(k, Number(v).toFixed(dg) + (u ? ' ' + u : ''))); };
  add('EPA AQI', r.aqi, '', 0);
  add('통합지수 CAI', r.cai, '', 0);
  add('미세먼지 PM10', r.pm10, '㎍/㎥', 0);
  add('초미세 PM2.5', r.pm25, '㎍/㎥', 1);
  add('오존 O₃', r.o3, 'ppb', 1);
  add('이산화질소 NO₂', r.no2, 'ppb', 1);
  add('아황산가스 SO₂', r.so2, 'ppb', 0);
  add('일산화탄소 CO', r.co, 'ppm', 1);
  if (r.crst) out.push(kv('지수결정물질', esc(r.crst)));
  return out;
}

// 범례: 상대 스케일 지표는 사이트 분포 기준 눈금을 써야 한다(airView 가 계산)
function updateLegend(metric) {
  let info = null;
  try { if (typeof views.air.legend === 'function') info = views.air.legend(metric); } catch { }
  if (!info) {
    const d = mdef(metric), [g, m, b] = d.th || [1, 2, 3];
    info = { title: d.label + (d.unit ? ` (${d.unit})` : ''), note: '', relative: false,
      ticks: ['0 좋음', String(g), `${m} 보통`, `${b} 나쁨`] };
  }
  $('legendTitle').textContent = info.title;
  $('legend').querySelector('.ticks').innerHTML =
    info.ticks.map(t => `<span>${esc(t)}</span>`).join('');
  const n = $('legendNote');
  n.textContent = info.note || '';
  n.style.display = info.note ? 'block' : 'none';
  // 등급 칩: 상대 스케일이면 건강등급(좋음~매우나쁨) 대신 순위등급(하위~상위).
  // note 유무로 판단하면 안 된다 — 절대 스케일인 aqi 도 '평균화 시간' 주석을 단다.
  const rel = info.relative != null ? !!info.relative : !!info.note;
  const labels = rel ? Object.keys(util.REL_GRADE_COLOR || {}) : Object.keys(util.GRADE_COLOR || {});
  const colors = rel ? (util.REL_GRADE_COLOR || {}) : (util.GRADE_COLOR || {});
  $('legendGrades').innerHTML = labels
    .map(l => `<div><i style="background:${colors[l]}"></i>${esc(l)}</div>`).join('');
}

// ---------------------------------------------------------------- 렌더 루프
function startLoop() {
  let lastSync = 0;
  (function loop() {
    requestAnimationFrame(loop);
    if (!active) return;
    stepTween();
    active.update();
    renderer.render(active.scene, active.camera);
    const now = performance.now();
    if (now - lastSync > 600) { lastSync = now; syncHash(); }
  })();
}

// ---------------------------------------------------------------- 로딩 오버레이
function showLoading(msg, fatal) {
  const el = $('loading');
  el.textContent = msg;
  el.style.background = (views || fatal) ? 'rgba(14,16,20,.88)' : '#0e1014';
  el.classList.remove('hidden');
}
const hideLoading = () => $('loading').classList.add('hidden');

// ---------------------------------------------------------------- helpers
const kv = (k, v) => `<div class="kv"><span>${k}</span><span>${v}</span></div>`;
const esc = s => String(s).replace(/[<>&]/g, c => ({ '<': '&lt;', '>': '&gt;', '&': '&amp;' }[c]));
const est = h => Math.max(1, Math.round(h / 3.3));
const compass = d => ['N', 'NE', 'E', 'SE', 'S', 'SW', 'W', 'NW'][Math.round(d / 45) % 8];
const fmtNum = v => v == null ? '—' : (Number.isInteger(v) ? v : Number(v).toFixed(0));
// 단위가 사이트마다 달라(ppm/ppb) 값 크기로 자릿수 결정
const fmtV = v => v == null ? '—'
  : (Number.isInteger(v) ? v : (Math.abs(v) < 1 ? Number(v).toFixed(3) : Number(v).toFixed(1)));
function typeLabel(t) {
  const map = { yes: '건물', apartments: '아파트', residential: '주거', commercial: '상업',
    office: '업무', retail: '판매', house: '주택', industrial: '산업', public: '공공',
    hospital: '병원', school: '학교', church: '종교', hotel: '호텔' };
  return map[t] || t || '건물';
}
function fmtTime(s) {
  s = String(s || '');
  if (!s) return '';
  if (s.includes('-') || s.includes('T')) return s.replace('T', ' ').slice(0, 16);
  if (s.length < 12) return s;
  return `${s.slice(0, 4)}-${s.slice(4, 6)}-${s.slice(6, 8)} ${s.slice(8, 10)}:${s.slice(10, 12)}`;
}
