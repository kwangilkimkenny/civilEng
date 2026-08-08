#!/usr/bin/env python
"""AQI 구현 동치 검증 — aqi.py(파이썬) vs web/util.js(프론트).

저장소에는 두 개의 AQI 구현이 남아 있다.
  · aqi.py           : 파이썬 단일 진실원천. dataset/common.py, dataset/collect_timeseries.py,
                       fetch_data.py, sources_nyc.py 가 모두 이것을 import 한다.
  · web/util.js      : ES 모듈이라 파이썬에서 import 할 수 없어 표를 복제해 두었다(계약 6).

두 벌이 존재하는 한 조용히 갈라질 수 있으므로, 전 구간 수치 스윕으로 동치를 강제한다.
web/util.js 는 three 를 import 하므로 임시 디렉터리에 three 스텁을 깔고 node 로 구동한다.

사용법:  .venv/bin/python verify_aqi_parity.py     (불일치가 있으면 exit 1)
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile

import aqi

ROOT = os.path.dirname(os.path.abspath(__file__))
UTIL_JS = os.path.join(ROOT, "web", "util.js")

# 각 지표의 스윕 범위 (하한, 상한, 스텝) — 표 상한 초과 구간까지 일부러 넘어간다
SWEEPS = {
    "pm25": (0.0, 400.0, 0.05),
    "pm10": (0.0, 700.0, 0.5),
    "o3":   (0.0, 700.0, 0.5),
    "no2":  (0.0, 2200.0, 1.0),
    "so2":  (0.0, 1100.0, 0.5),
    "co":   (0.0, 60.0, 0.05),
}

# three 스텁: util.js 는 모듈 최상단에서 THREE.Color 만 실제로 쓴다.
THREE_STUB = """
export class Color {
  constructor(hex) { this.hex = hex; }
  clone() { return new Color(this.hex); }
  lerp() { return this; }
  copy() { return this; }
  multiplyScalar() { return this; }
  set() { return this; }
}
export class CanvasTexture { constructor() {} }
export class SpriteMaterial { constructor() {} }
export class Sprite { constructor() { this.scale = { set() {} }; this.userData = {}; } }
"""

HARNESS = """
import { aqiFrom } from './util.js';
const spec = JSON.parse(process.argv[2]);
const out = {};
for (const [metric, [lo, hi, step]] of Object.entries(spec)) {
  const arr = [];
  const n = Math.round((hi - lo) / step);
  for (let i = 0; i <= n; i++) {
    const v = Math.round((lo + i * step) * 1e6) / 1e6;
    arr.push(aqiFrom(metric, v));
  }
  out[metric] = arr;
}
process.stdout.write(JSON.stringify(out));
"""


def js_values():
    """node 로 util.js 의 aqiFrom 을 스윕 실행한 결과를 돌려준다."""
    tmp = tempfile.mkdtemp(prefix="aqi_parity_")
    try:
        shutil.copy(UTIL_JS, os.path.join(tmp, "util.js"))
        nm = os.path.join(tmp, "node_modules", "three")
        os.makedirs(nm)
        with open(os.path.join(nm, "package.json"), "w") as f:
            json.dump({"name": "three", "type": "module", "main": "index.js"}, f)
        with open(os.path.join(nm, "index.js"), "w") as f:
            f.write(THREE_STUB)
        with open(os.path.join(tmp, "package.json"), "w") as f:
            json.dump({"type": "module"}, f)
        with open(os.path.join(tmp, "harness.mjs"), "w") as f:
            f.write(HARNESS)
        r = subprocess.run(["node", "harness.mjs", json.dumps(SWEEPS)],
                           cwd=tmp, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError("node 실행 실패:\n" + r.stderr[-2000:])
        return json.loads(r.stdout)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def py_values():
    out = {}
    for metric, (lo, hi, step) in SWEEPS.items():
        n = round((hi - lo) / step)
        out[metric] = [aqi.aqi_from(metric, round(lo + i * step, 6)) for i in range(n + 1)]
    return out


def main():
    if shutil.which("node") is None:
        print("node 가 없어 검증을 건너뜁니다(설치 후 재실행).")
        return 0
    js, py = js_values(), py_values()
    bad = 0
    for metric, (lo, hi, step) in SWEEPS.items():
        a, b = py[metric], js[metric]
        diff = [(round(lo + i * step, 6), a[i], b[i]) for i in range(len(a)) if a[i] != b[i]]
        mark = "OK " if not diff else "FAIL"
        print(f"  {mark} {metric:5s} {len(a)}점  불일치 {len(diff)}")
        for v, x, y in diff[:5]:
            print(f"        {metric}={v}: aqi.py={x} util.js={y}")
        bad += len(diff)
    print("\nAQI 구현 동치:", "통과" if bad == 0 else f"실패 (총 {bad}점 불일치)")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
