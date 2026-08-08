import * as THREE from 'three';

// 5-stop 그라데이션 (좋음→매우나쁨): 파랑→초록→노랑→주황→빨강
const STOPS = [
  [0.0, new THREE.Color(0x2196f3)],
  [0.25, new THREE.Color(0x00c853)],
  [0.5, new THREE.Color(0xffeb3b)],
  [0.75, new THREE.Color(0xff9800)],
  [1.0, new THREE.Color(0xf44336)],
];

export function gradient(t) {
  t = Math.max(0, Math.min(1, t));
  for (let i = 0; i < STOPS.length - 1; i++) {
    const [a, ca] = STOPS[i], [b, cb] = STOPS[i + 1];
    if (t <= b) return ca.clone().lerp(cb, (t - a) / (b - a));
  }
  return STOPS[STOPS.length - 1][1].clone();
}

// ─────────────────────────────────────────────────────────── 사이트별 지표 정의
// 지표 정의 스키마(기존 키 유지): { label, unit, th:[좋음상한, 보통상한, 나쁨상한] }
//   + 선택 키: labelEn, digits(소수자리), from('extra' 면 d.extra 에서 읽음),
//              scale('absolute' = 절대기준 | 'relative' = 사이트 분포 기준 표시용)
// ※ 단위 규칙(계약 4): o3/no2/so2 는 ppb, co 는 ppm, pm10/pm25 는 ㎍/㎥.
//    서울 원본은 ppm 이므로 데이터 생성 단계에서 x1000 되어 들어온다.
const SEOUL_METRICS = {
  cai:  { label: '통합대기환경지수 (CAI)', unit: '', th: [50, 100, 250], digits: 0, scale: 'absolute' },
  pm10: { label: '미세먼지 PM10', unit: '㎍/㎥', th: [30, 80, 150], digits: 0, scale: 'absolute' },
  pm25: { label: '초미세먼지 PM2.5', unit: '㎍/㎥', th: [15, 35, 75], digits: 0, scale: 'absolute' },
  o3:   { label: '오존 O₃', unit: 'ppb', th: [30, 90, 150], digits: 0, scale: 'absolute' },
  no2:  { label: '이산화질소 NO₂', unit: 'ppb', th: [30, 60, 200], digits: 0, scale: 'absolute' },
  aqi:  { label: '통합 AQI (EPA)', unit: '', th: [50, 100, 150], digits: 0, scale: 'absolute' },
};

// 뉴욕 브롱크스: NYCCAS 연평균/계절평균이라 절대농도가 서울 실시간보다 크게 낮다.
// → 지표별 색스케일은 연평균 분포 기준의 상대 도메인(scale:'relative')을 쓰고,
//    도시 간 비교는 절대 스케일인 aqi 지표로만 한다(계약 6 핵심).
const NYC_METRICS = {
  pm25: { label: '초미세먼지 PM2.5', labelEn: 'PM2.5', unit: '㎍/㎥', th: [7, 9, 12], digits: 1, scale: 'relative' },
  no2:  { label: '이산화질소 NO₂', labelEn: 'NO2', unit: 'ppb', th: [15, 22, 30], digits: 1, scale: 'relative' },
  o3:   { label: '오존 O₃ (여름평균)', labelEn: 'O3', unit: 'ppb', th: [28, 32, 38], digits: 1, scale: 'relative' },
  aqi:  { label: '통합 AQI (EPA)', unit: '', th: [50, 100, 150], digits: 0, scale: 'absolute' },
  // 키 이름은 districts.json 의 extra 키와 정확히 일치해야 한다(실데이터 확인 완료).
  traffic_density: { label: '교통밀도', labelEn: 'Traffic density', unit: '백만 마일/mi²',
                     th: [50, 75, 95], digits: 1, from: 'extra', scale: 'relative' },
  // ※ asthma_ed_rate 는 12개 CD 가 전부 동일한 자치구 단위 값이다(지도 색칠 불가).
  //    → METRIC_ORDER 에서 제외해 지표 선택 UI 에 노출하지 않고, 상세카드에만 표시한다.
  asthma_ed_rate:  { label: '천식 응급실 방문 (PM2.5 기인)', labelEn: 'Asthma ED visits', unit: '건/10만명',
                     th: [10, 20, 35], digits: 1, from: 'extra', scale: 'relative' },
};

const SITE_METRICS = { seoul_gangnam: SEOUL_METRICS, nyc_bronx: NYC_METRICS };
const METRIC_ORDER = {
  seoul_gangnam: ['cai', 'pm10', 'pm25', 'o3', 'no2', 'aqi'],
  nyc_bronx: ['pm25', 'no2', 'o3', 'aqi', 'traffic_density'],
};

// 하위호환: 기본값은 서울 (기존 모듈이 METRICS[key] 로 직접 참조 중)
export const METRICS = SEOUL_METRICS;

// 사이트별 지표 목록.
// 반환값은 **배열**(순서 보장, {key,...} 원소)이면서 동시에 key 로도 색인된다.
//   metricsFor('nyc_bronx').map(m => m.key)   → ['pm25','no2','o3','aqi',...]
//   metricsFor('nyc_bronx').pm25.label        → '초미세먼지 PM2.5'
// → 목록 UI(select 생성)와 METRICS 스타일 조회를 한 값으로 모두 처리하기 위함.
export function metricsFor(siteId) {
  const defs = SITE_METRICS[siteId] || SEOUL_METRICS;
  const order = METRIC_ORDER[siteId] || Object.keys(defs);
  const arr = order.filter(k => defs[k]).map(k => ({ key: k, ...defs[k] }));
  for (const m of arr) arr[m.key] = m;
  return arr;
}

// 단일 지표 정의 조회 (없으면 서울 → null)
export function metricDef(siteId, key) {
  const defs = SITE_METRICS[siteId] || SEOUL_METRICS;
  return defs[key] || SEOUL_METRICS[key] || null;
}

// 자치구/CD 레코드에서 지표값 꺼내기 (extra 지표 포함)
export function metricValue(d, key, siteId) {
  if (!d) return null;
  const def = metricDef(siteId, key);
  const v = def && def.from === 'extra' ? (d.extra ? d.extra[key] : null) : d[key];
  return v == null || !isFinite(v) ? null : v;
}

// 값 → 0..1 (등급경계를 0.25/0.5/0.75 에 고정)
// 3번째 인자로 siteId 를 주면 사이트별 도메인을 쓴다(생략 시 기존대로 서울 기준).
export function metricT(metric, v, siteId) {
  if (v == null) return 0;
  const def = siteId ? metricDef(siteId, metric) : METRICS[metric];
  if (!def) return 0;
  const [g, m, b] = def.th;
  if (v <= g) return 0.25 * v / g;
  if (v <= m) return 0.25 + 0.25 * (v - g) / (m - g);
  if (v <= b) return 0.5 + 0.25 * (v - m) / (b - m);
  return Math.min(1, 0.75 + 0.25 * (v - b) / b);
}

// ─────────────────────────────────────────────────────────── 상대 스케일 도메인
// NYC 연평균은 CD 간 편차가 매우 작다(pm25 6.04~7.22, aqi 33~40).
// 고정 임계값(th)만 쓰면 12개 구역이 사실상 단색이 되어 공간 대비가 사라진다.
// → scale:'relative' 지표는 **그 사이트의 실제 분포(min~max)** 로 도메인을 잡는다.
//    절대 건강기준 비교는 scale:'absolute' 인 aqi 로만 한다(계약 6).
export function relativeDomains(districts, siteId) {
  const out = {};
  for (const m of metricsFor(siteId)) {
    if (m.scale !== 'relative') continue;
    let lo = Infinity, hi = -Infinity;
    for (const d of (districts || [])) {
      const v = metricValue(d, m.key, siteId);
      if (v == null) continue;
      if (v < lo) lo = v;
      if (v > hi) hi = v;
    }
    if (!isFinite(lo) || !(hi > lo)) continue;   // 값이 전부 같으면 도메인 없음 → 고정 th 사용
    out[m.key] = [lo, hi];
  }
  return out;
}

// 값 → 0..1. 상대 도메인이 있으면 선형 정규화, 없으면 기존 metricT.
export function tWithDomain(metric, v, siteId, domains) {
  const dm = domains && domains[metric];
  if (!dm) return metricT(metric, v, siteId);
  if (v == null || !isFinite(v)) return 0;
  const [lo, hi] = dm;
  return Math.max(0, Math.min(1, (v - lo) / (hi - lo)));
}

// AQI 절대비교의 한계 문구 (두 사이트의 평균화 시간이 다르다).
//   서울 : 1시간 실측치를 EPA 24h/8h 구간표에 대입  → 상향 편향
//   뉴욕 : NYCCAS 연평균을 EPA 24h 구간표에 대입    → 하향 편향
// 두 편향이 반대 방향이라 도시 간 AQI 격차의 상당 부분이 산정방식 인공물이다.
// 데이터로는 보정할 수 없으므로 UI 에서 반드시 병기한다(연구 정직성).
export const AQI_COMPARE_NOTE =
  '서울=1시간 실측 · 뉴욕=2024 연평균 — 평균화 시간이 달라 절대 비교는 참고용';

// 범례 문구/눈금.
//   relative:true  → 사이트 실분포 기준 눈금(순위 등급 칩)
//   relative:false → 절대 기준 눈금(건강 등급 칩). note 가 있어도 등급 칩은 건강등급이다.
export function legendInfo(metric, siteId, domains, measure) {
  const def = metricDef(siteId, metric) || { label: metric, unit: '', th: [1, 2, 3] };
  const title = def.label + (def.unit ? ` (${def.unit})` : '');
  const dm = domains && domains[metric];
  if (dm) {
    const [lo, hi] = dm, q = k => fmtMetric(lo + (hi - lo) * k, metric, siteId, false);
    return { title, relative: true, note: '사이트 내 상대 스케일 (도시 간 비교는 AQI 사용)',
      ticks: [`${q(0)} 최저`, q(1 / 3), q(2 / 3), `${q(1)} 최고`] };
  }
  const [g, m, b] = def.th;
  const note = metric === 'aqi'
    ? `${measure === 'annual_mean' ? '이 사이트는 연평균 기준. ' : ''}${AQI_COMPARE_NOTE}`
    : '';
  return { title, relative: false, note,
    ticks: ['0 좋음', String(g), `${m} 보통`, `${b} 나쁨`] };
}

const GRADES = ['좋음', '보통', '나쁨', '매우나쁨'];
const GRADES_EN = ['Good', 'Moderate', 'Unhealthy', 'Very Unhealthy'];
export function gradeFromT(t) { return GRADES[Math.min(3, Math.floor(t / 0.25))]; }
export const GRADE_COLOR = { 좋음: '#2196f3', 보통: '#00c853', 나쁨: '#ff9800', 매우나쁨: '#f44336' };

// 상대 스케일 지표의 등급 문자열.
// 상대 도메인(min~max 정규화)에 '좋음/나쁨' 같은 건강 등급을 붙이면
// 예컨대 브롱크스 O₃ 34ppb(연평균) 가 '매우나쁨' 으로 표시되어 명백한 오독을 부른다.
// → 순위 표현으로 바꾸고, 건강 등급은 절대 스케일인 aqi 로만 쓴다.
const REL_GRADES = ['하위', '중하위', '중상위', '상위'];
export function relGradeFromT(t) { return REL_GRADES[Math.min(3, Math.floor(t / 0.25))]; }
export const REL_GRADE_COLOR = { 하위: '#2196f3', 중하위: '#00c853', 중상위: '#ff9800', 상위: '#f44336' };

// ─────────────────────────────────────────────────────────── EPA AQI 정규화
// 출처: U.S. EPA, "Technical Assistance Document for the Reporting of Daily Air
//   Quality – the Air Quality Index (AQI)", Table 6. Breakpoints for the AQI.
//   https://document.airnow.gov/technical-assistance-document-for-the-reporting-of-daily-air-quailty.pdf
//   (PM2.5 구간은 2024년 개정판 기준: 0.0–9.0 ㎍/㎥ → AQI 0–50)
// 단위: pm25/pm10 ㎍/㎥(24h), o3 ppb(8h), no2 ppb(1h), so2 ppb(1h), co ppm(8h).
//   ※ EPA 원표의 O₃ 는 ppm 이나 본 프로젝트 단위계(ppb)에 맞춰 x1000 하여 기재.
// bp 원소: [농도하한, 농도상한, AQI하한, AQI상한], trunc: EPA 절단 소수자리.
export const AQI_BREAKPOINTS = {
  pm25: { unit: '㎍/㎥', trunc: 1, bp: [
    [0.0, 9.0, 0, 50], [9.1, 35.4, 51, 100], [35.5, 55.4, 101, 150],
    [55.5, 125.4, 151, 200], [125.5, 225.4, 201, 300], [225.5, 325.4, 301, 500]] },
  pm10: { unit: '㎍/㎥', trunc: 0, bp: [
    [0, 54, 0, 50], [55, 154, 51, 100], [155, 254, 101, 150],
    [255, 354, 151, 200], [355, 424, 201, 300], [425, 604, 301, 500]] },
  o3:   { unit: 'ppb', trunc: 0, bp: [   // 8시간 오존 (원표 0.000–0.054 ppm 등)
    [0, 54, 0, 50], [55, 70, 51, 100], [71, 85, 101, 150],
    [86, 105, 151, 200], [106, 200, 201, 300]] },
  no2:  { unit: 'ppb', trunc: 0, bp: [
    [0, 53, 0, 50], [54, 100, 51, 100], [101, 360, 101, 150],
    [361, 649, 151, 200], [650, 1249, 201, 300], [1250, 2049, 301, 500]] },
  so2:  { unit: 'ppb', trunc: 0, bp: [
    [0, 35, 0, 50], [36, 75, 51, 100], [76, 185, 101, 150],
    [186, 304, 151, 200], [305, 604, 201, 300], [605, 1004, 301, 500]] },
  co:   { unit: 'ppm', trunc: 1, bp: [
    [0.0, 4.4, 0, 50], [4.5, 9.4, 51, 100], [9.5, 12.4, 101, 150],
    [12.5, 15.4, 151, 200], [15.5, 30.4, 201, 300], [30.5, 50.4, 301, 500]] },
  // O₃ 1시간 표(EPA 원표 0.125–0.604 ppm). 8시간 표는 200 ppb 에서 끝나므로
  // 그 위 구간은 EPA 규정대로 이 표로 넘긴다(aqi.py O3_1H_BREAKPOINTS 와 동일).
  o3_1h: { unit: 'ppb', trunc: 0, bp: [
    [125, 164, 101, 150], [165, 204, 151, 200],
    [205, 404, 201, 300], [405, 604, 301, 500]] },
};

// 농도 → EPA AQI (0..500). 지원하지 않는 지표거나 값이 유효하지 않으면 null.
// 표 상한을 넘는 값은 500 으로 클램프(EPA 는 외삽을 허용하나 색스케일 안정성을 우선).
export function aqiFrom(metricKey, value) {
  if (value == null || !isFinite(value)) return null;
  if (metricKey === 'aqi') return Math.max(0, Math.min(500, Math.round(value)));
  let t = AQI_BREAKPOINTS[metricKey];
  if (!t || value < 0) return null;
  const p = Math.pow(10, t.trunc);
  const c = Math.floor(value * p + 1e-9) / p;            // EPA 절단 규칙
  // O₃ 8시간 표 상한(200 ppb) 초과 → 1시간 표로 대체 (aqi.py 와 동일 분기)
  if (metricKey === 'o3' && c > t.bp[t.bp.length - 1][1]) t = AQI_BREAKPOINTS.o3_1h;
  for (const [lo, hi, ilo, ihi] of t.bp) {
    if (c > hi) continue;
    if (c < lo) return ilo;                              // 구간 사이(절단 후엔 미발생)
    return Math.round((ihi - ilo) / (hi - lo) * (c - lo) + ilo);
  }
  return 500;
}

// 레코드 전체의 대표 AQI: 파이프라인이 채운 d.aqi 우선, 없으면 성분 최대값으로 산출
export function overallAqi(d) {
  if (!d) return null;
  if (d.aqi != null && isFinite(d.aqi)) return Math.max(0, Math.min(500, Math.round(d.aqi)));
  let best = null;
  for (const k of ['pm25', 'pm10', 'o3', 'no2', 'so2', 'co']) {
    const a = aqiFrom(k, d[k]);
    if (a != null && (best == null || a > best)) best = a;
  }
  return best;
}

// AQI → 등급 (0=좋음 0-50, 1=보통 51-100, 2=나쁨 101-150, 3=매우나쁨 151+)
export function gradeFromAqi(aqi) {
  if (aqi == null || !isFinite(aqi)) return { order: null, label: '—', labelEn: 'N/A', color: '#888' };
  const order = aqi <= 50 ? 0 : aqi <= 100 ? 1 : aqi <= 150 ? 2 : 3;
  return { order, label: GRADES[order], labelEn: GRADES_EN[order], color: GRADE_COLOR[GRADES[order]] };
}

// AQI → 0..1 색스케일 t (두 사이트 공통 절대 스케일)
export function aqiT(aqi) { return metricT('aqi', aqi); }

// AQI 결정지표(부지수가 최대인 오염물질). 파이프라인이 넣어 준 값이 있으면 그것을 쓴다.
const DOM_LABEL = { pm25: 'PM2.5', pm10: 'PM10', o3: 'O₃', no2: 'NO₂', so2: 'SO₂', co: 'CO' };
export function aqiDominant(d) {
  if (!d) return null;
  const given = (d.extra && d.extra.aqiDominant) || d.crst;
  if (given && DOM_LABEL[String(given).toLowerCase()]) return String(given).toLowerCase();
  let best = null, key = null;
  for (const k of ['pm25', 'pm10', 'o3', 'no2', 'so2', 'co']) {
    const a = aqiFrom(k, d[k]);
    if (a != null && (best == null || a > best)) { best = a; key = k; }
  }
  return key;
}
export function dominantLabel(k) { return DOM_LABEL[k] || (k || ''); }

// ─────────────────────────────────────────────────────────── 측정방식 표기
// measure: 'realtime' | 'annual_mean'. 연평균을 실시간으로 오독하지 않도록 병기한다.
export function measureLabel(measure, time) {
  if (measure !== 'annual_mean') return '실시간';
  const y = String(time || '').match(/(19|20)\d{2}/);
  return `${y ? y[0] : ''} 연평균`.trim();
}

// 지표값 포맷 (사이트별 소수자리 + 단위)
export function fmtMetric(v, key, siteId, withUnit = true) {
  const def = metricDef(siteId, key);
  if (v == null || !isFinite(v)) return '—';
  const s = v.toFixed(def && def.digits != null ? def.digits : 0);
  return withUnit && def && def.unit ? `${s} ${def.unit}` : s;
}

// 상세카드 행 목록: 사이트에 존재하는 지표만 돌려준다(없는 항목은 아예 제외).
export function detailRows(d, siteId) {
  const rows = [];
  const push = (k, v) => { if (v != null && v !== '') rows.push({ k, v }); };
  if (siteId === 'nyc_bronx') {
    push('초미세 PM2.5', num(d.pm25, 1, '㎍/㎥'));
    push('이산화질소 NO₂', num(d.no2, 1, 'ppb'));
    push('오존 O₃ (여름)', num(d.o3, 1, 'ppb'));
    if (d.extra) {
      push('교통밀도', num(d.extra.traffic_density, 1, '백만 마일/mi²'));
      // 자치구(보로) 단위 값이라 12개 CD 가 모두 동일 — 지도 색칠에는 쓰지 않는다
      push('천식 응급실 (보로값)', num(d.extra.asthma_ed_rate, 1, '건/10만명'));
    }
  } else {
    push('통합지수 CAI', num(d.cai, 0, ''));
    push('미세먼지 PM10', num(d.pm10, 0, '㎍/㎥'));
    push('초미세 PM2.5', num(d.pm25, 0, '㎍/㎥'));
    push('오존 O₃', num(d.o3, 0, 'ppb'));
    push('이산화질소 NO₂', num(d.no2, 0, 'ppb'));
    push('일산화탄소 CO', num(d.co, 1, 'ppm'));
    push('아황산가스 SO₂', num(d.so2, 0, 'ppb'));
    push('지수결정물질', d.crst || null);
  }
  const a = overallAqi(d);
  if (a != null) {
    // 라벨에 '도시 간 비교' 라고만 쓰면 평균화 시간 차이를 숨기게 된다(계약 6 정직성).
    // → 정규화 기준(실시간/연평균)과 결정지표를 함께 표기한다.
    const dom = aqiDominant(d);
    push(`EPA AQI (${measureLabel(d.measure, d.time)} 기준 정규화)`,
      dom ? `${a} · 결정지표 ${dominantLabel(dom)}` : String(a));
    push('AQI 비교 주의', AQI_COMPARE_NOTE);
  }
  return rows;
}
function num(v, digits, unit) {
  if (v == null || !isFinite(v)) return null;
  return unit ? `${v.toFixed(digits)} ${unit}` : v.toFixed(digits);
}

// 캔버스 텍스트 → 스프라이트 (자치구 라벨/수치)
export function makeLabel(text, { size = 64, color = '#fff', bg = 'rgba(10,12,16,.6)' } = {}) {
  const pad = 10, font = `bold ${size}px -apple-system, sans-serif`;
  const c = document.createElement('canvas');
  const ctx = c.getContext('2d');
  ctx.font = font;
  const w = ctx.measureText(text).width;
  c.width = w + pad * 2; c.height = size + pad * 2;
  ctx.font = font;
  ctx.fillStyle = bg;
  roundRect(ctx, 0, 0, c.width, c.height, 12); ctx.fill();
  ctx.fillStyle = color; ctx.textBaseline = 'middle';
  ctx.fillText(text, pad, c.height / 2);
  const tex = new THREE.CanvasTexture(c);
  tex.anisotropy = 4;
  const spr = new THREE.Sprite(new THREE.SpriteMaterial({ map: tex, depthTest: false, transparent: true }));
  spr.scale.set(c.width / c.height, 1, 1);
  spr.userData.aspect = c.width / c.height;
  return spr;
}

function roundRect(ctx, x, y, w, h, r) {
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.arcTo(x + w, y, x + w, y + h, r);
  ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r);
  ctx.arcTo(x, y, x + w, y, r);
  ctx.closePath();
}
