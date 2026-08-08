import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';
import {
  gradient, gradeFromT, relGradeFromT, metricsFor, metricDef, metricValue,
  overallAqi, gradeFromAqi, measureLabel, fmtMetric, detailRows, makeLabel,
  relativeDomains, tWithDomain, legendInfo, AQI_COMPARE_NOTE,
} from './util.js';

const SPAN = 2230;        // 씬 목표 폭(units) — 사이트 크기가 달라도 화면을 같게 채운다
                          // (서울 25개 자치구 폭 ≈37.2km → SCALE 0.06, 기존 값과 동일)
const H_MAX = 560;        // 지표 t=1 일 때 기둥 높이(units)

// 대기환경 씬: 행정단위(서울 자치구 / NYC 커뮤니티 디스트릭트)를 대기질 지표로 색·높이 매핑
export function createAirView(renderer, { meta, districts, site }) {
  const siteId = (site && site.id) || (meta.site && meta.site.id) || 'seoul_gangnam';
  const metrics = metricsFor(siteId);
  const measure = (meta.air && meta.air.measure) || (site && site.airMeasure) || 'realtime';
  const measuredAt = (meta.air && meta.air.measuredAt) || '';
  const unitName = (site && site.airUnitName) || '자치구';
  const measureText = measureLabel(measure, measuredAt || (districts[0] && districts[0].time));
  // 상대 스케일 지표는 사이트 실분포로 도메인을 잡아야 대비가 산다(NYC 연평균 대응)
  const domains = relativeDomains(districts, siteId);
  const tOf = (mtr, v) => tWithDomain(mtr, v, siteId, domains);

  // 사이트마다 도메인 크기가 다르므로(서울 ~30km, 브롱크스 ~12km) 좌표 축소율을 자동 산출
  let ext = 1;
  for (const d of districts) for (const ring of d.rings) for (const [x, z] of ring)
    ext = Math.max(ext, Math.abs(x), Math.abs(z));
  const SCALE = SPAN / (ext * 2);

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x0b0d11);
  scene.fog = new THREE.Fog(0x0b0d11, 2600, 5600);

  const camera = new THREE.PerspectiveCamera(50, 2, 1, 20000);
  camera.position.set(150, 1250, 1450);

  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.dampingFactor = 0.08;
  controls.maxPolarAngle = Math.PI * 0.49;
  controls.maxDistance = 5000;
  controls.minDistance = 250;
  controls.target.set(0, 60, 0);

  scene.add(new THREE.HemisphereLight(0xc8d2e0, 0x2a2e35, 1.0));
  const dir = new THREE.DirectionalLight(0xffffff, 1.6);
  dir.position.set(-600, 1200, 700);
  scene.add(dir);
  scene.add(new THREE.AmbientLight(0xffffff, 0.35));

  // 바닥판
  const floorGeo = new THREE.PlaneGeometry(6000, 6000).rotateX(-Math.PI / 2);
  const floorMat = new THREE.MeshStandardMaterial({ color: 0x14171d, roughness: 1 });
  const floor = new THREE.Mesh(floorGeo, floorMat);
  floor.position.y = -2;
  scene.add(floor);

  // 행정단위 메쉬 생성 (높이1 기준 → scale.y 로 조절)
  const group = new THREE.Group();
  const labelGroup = new THREE.Group();
  scene.add(group, labelGroup);
  const items = [];

  for (const d of districts) {
    const geos = [];
    for (const ring of d.rings) {
      if (ring.length < 3) continue;
      const shape = new THREE.Shape();
      shape.moveTo(ring[0][0] * SCALE, -ring[0][1] * SCALE);
      for (let k = 1; k < ring.length; k++) shape.lineTo(ring[k][0] * SCALE, -ring[k][1] * SCALE);
      shape.closePath();
      const g = new THREE.ExtrudeGeometry(shape, { depth: 1, bevelEnabled: false });
      g.rotateX(-Math.PI / 2);
      geos.push(g);
    }
    if (!geos.length) continue;
    const geo = geos.length === 1 ? geos[0] : mergeGeometries(geos, false);
    if (geos.length > 1) for (const g of geos) g.dispose();   // 병합 후 원본 해제
    geo.computeVertexNormals();
    const mat = new THREE.MeshStandardMaterial({ roughness: 0.55, metalness: 0.1 });
    const mesh = new THREE.Mesh(geo, mat);
    mesh.userData.district = d;
    group.add(mesh);

    // 라벨(이름+수치)
    const name = makeLabel(d.name, { size: 52 });
    const value = makeLabel('', { size: 46, color: '#9fe' });
    labelGroup.add(name, value);

    items.push({ d, mesh, mat, name, value });
  }

  let metric = metrics.length ? metrics[0].key : 'cai';
  let highlighted = null;

  function applyMetric(mtr) {
    if (!metricDef(siteId, mtr)) return;                  // 사이트에 없는 지표는 무시
    metric = mtr;
    for (const it of items) {
      const v = metricValue(it.d, mtr, siteId);
      const t = tOf(mtr, v);
      const h = Math.max(8, t * H_MAX);
      it.mesh.scale.y = h;
      it.baseColor = gradient(t);
      it.mat.color.copy(it.baseColor);
      it.mat.emissive.copy(it.baseColor).multiplyScalar(0.12);
      // 라벨 위치
      const [cx, cz] = it.d.centroid;
      const x = cx * SCALE, z = -cz * SCALE;
      const S = 42;
      it.name.scale.set(it.name.userData.aspect * S, S, 1);
      it.name.position.set(x, h + 95, z);
      updateLabel(it.value, fmtMetric(v, mtr, siteId), '#bfe9ff');
      it.value.scale.set(it.value.userData.aspect * S, S, 1);
      it.value.position.set(x, h + 45, z);
    }
  }
  applyMetric(metric);

  function setHover(mesh) {
    if (highlighted && highlighted !== mesh) {
      const it = items.find(i => i.mesh === highlighted);
      if (it) it.mat.emissive.copy(it.baseColor).multiplyScalar(0.12);
    }
    highlighted = mesh;
    if (mesh) {
      const it = items.find(i => i.mesh === mesh);
      if (it) it.mat.emissive.copy(it.baseColor).multiplyScalar(0.55);
    }
  }

  const raycaster = new THREE.Raycaster();
  function pick(ndc, hoverOnly) {
    raycaster.setFromCamera(ndc, camera);
    const hit = raycaster.intersectObjects(group.children, false)[0];
    setHover(hit ? hit.object : null);
    if (!hit) return null;
    const d = hit.object.userData.district;
    const def = metricDef(siteId, metric);
    const v = metricValue(d, metric, siteId);
    const aqi = overallAqi(d);
    const g = gradeFromAqi(aqi);
    return {
      ...d, metric, siteId, measure, measureText,
      // 상세카드용 파생값 (사이트에 존재하는 지표만 rows 에 담긴다)
      metricLabel: def.label,
      metricText: fmtMetric(v, metric, siteId),
      // 서울 CAI 는 원본 등급 문자열 유지, 그 외에는 색스케일 등급
      // 상대 도메인 지표는 순위 등급(하위~상위), 절대 지표만 건강 등급(좋음~매우나쁨)
      metricGrade: metric === 'cai' && d.grade ? d.grade
        : (domains[metric] ? relGradeFromT(tOf(metric, v)) : gradeFromT(tOf(metric, v))),
      metricValue: v,
      // 'relative' 지표의 등급은 사이트 내부 상대 순위일 뿐 절대 건강기준이 아니다.
      // 도시 간 비교는 반드시 aqi 필드로 할 것.
      metricScale: domains[metric] ? 'relative' : (def.scale || 'absolute'),
      // aqi 는 절대 스케일이지만 사이트마다 평균화 시간이 달라 그대로 비교하면 오독이다.
      metricNote: domains[metric] ? '사이트 내 상대 스케일'
        : (metric === 'aqi' ? AQI_COMPARE_NOTE : ''),
      aqi, aqiGrade: g.label, aqiGradeEn: g.labelEn, aqiColor: g.color,
      rows: detailRows(d, siteId),
    };
  }

  // 사이트 전환 시 GPU 메모리 누수 방지 (계약 7)
  function dispose() {
    controls.dispose();
    for (const it of items) {
      it.mesh.geometry.dispose();
      it.mat.dispose();
      for (const spr of [it.name, it.value]) {
        if (spr.material.map) spr.material.map.dispose();
        spr.material.dispose();
      }
    }
    items.length = 0;
    floorGeo.dispose();
    floorMat.dispose();
    scene.clear();
    group.clear();
    labelGroup.clear();
  }

  const label = (site && site.airLabel) || `서울 25개 ${unitName}`;
  const n = (meta.air && (meta.air.unitCount ?? meta.air.districtCount)) ?? items.length;

  return {
    name: 'air', scene, camera, controls,
    activate() { controls.enabled = true; },
    resize(a) { camera.aspect = a; camera.updateProjectionMatrix(); },
    update() { controls.update(); },
    pick,
    clearPick() { setHover(null); },
    setMetric: applyMetric,
    getMetric: () => metric,
    setLabels(on) { labelGroup.visible = on; },
    dispose,
    // 사이트 인지 정보 (UI 구성용)
    siteId, metrics, measure, measureText, unitName, unitCount: n, domains,
    detailRows: d => detailRows(d, siteId),
    // 범례(제목/눈금/주석) — main.js 가 그대로 렌더한다
    legend: mtr => legendInfo(mtr || metric, siteId, domains, measure),
    stat: `${label} · ${measureText} 대기환경`,
    measuredAt,
  };
}

function updateLabel(sprite, text, color) {
  const size = 46, pad = 10, font = `bold ${size}px -apple-system, sans-serif`;
  const c = document.createElement('canvas');
  const ctx = c.getContext('2d');
  ctx.font = font;
  const w = ctx.measureText(text).width;
  c.width = w + pad * 2; c.height = size + pad * 2;
  ctx.font = font;
  ctx.fillStyle = 'rgba(10,12,16,.6)';
  ctx.beginPath(); ctx.roundRect(0, 0, c.width, c.height, 12); ctx.fill();
  ctx.fillStyle = color; ctx.textBaseline = 'middle';
  ctx.fillText(text, pad, c.height / 2);
  if (sprite.material.map) sprite.material.map.dispose();
  const tex = new THREE.CanvasTexture(c); tex.anisotropy = 4;
  sprite.material.map = tex; sprite.material.needsUpdate = true;
  sprite.userData.aspect = c.width / c.height;
}
