import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

const $ = id => document.getElementById(id);
const fmt = v => Number.isFinite(v) ? (Math.abs(v) < .001 && v !== 0 ? v.toExponential(2) : v.toPrecision(5)) : '—';
const text = (tag, value, cls) => { const el = document.createElement(tag); el.textContent = value; if (cls) el.className = cls; return el; };
let data, views = [], currentRun, history = [], timer, syncing = false, range = [0, 1];
// Cividis, sampled monotonically in luminance; no rainbow/jet scale.
const palette = ['#00224e', '#123570', '#3b496c', '#575d6d', '#707173', '#898578', '#a49a76', '#c1b16b', '#dfca57', '#fee838'].map(c => new THREE.Color(c));
function color(value) {
  const t = THREE.MathUtils.clamp((value - range[0]) / Math.max(range[1] - range[0], 1e-14), 0, 1) * (palette.length - 1);
  const i = Math.min(Math.floor(t), palette.length - 2);
  return palette[i].clone().lerp(palette[i + 1], t - i);
}
function createView(id) {
  const host = $(id), scene = new THREE.Scene();
  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  host.append(renderer.domElement);
  const camera = new THREE.PerspectiveCamera(32, 1, .01, 500);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = false;
  const view = { host, scene, renderer, camera, controls, pipe: null, record: null };
  controls.addEventListener('change', () => {
    if (syncing) return;
    syncing = true;
    for (const other of views) if (other !== view) {
      other.camera.position.copy(camera.position); other.camera.quaternion.copy(camera.quaternion);
      other.controls.target.copy(controls.target); other.controls.update();
    }
    syncing = false;
  });
  const resize = () => { const w = host.clientWidth, h = host.clientHeight; renderer.setSize(w, h, false); camera.aspect = w / h; camera.updateProjectionMatrix(); };
  new ResizeObserver(resize).observe(host); resize();
  const raycaster = new THREE.Raycaster();
  function inspect(event) {
    if (!view.pipe) return;
    const rect = renderer.domElement.getBoundingClientRect();
    const pointer = new THREE.Vector2((event.clientX - rect.left) / rect.width * 2 - 1, -(event.clientY - rect.top) / rect.height * 2 + 1);
    raycaster.setFromCamera(pointer, camera);
    const hit = raycaster.intersectObject(view.pipe, false)[0];
    if (!hit) { $('tooltip').hidden = true; return; }
    const m = view.record.mesh, ids = [hit.face.a, hit.face.b, hit.face.c];
    const p = ids.map(i => new THREE.Vector3(...m.positions[i]));
    const bary = THREE.Triangle.getBarycoord(view.pipe.worldToLocal(hit.point.clone()), ...p, new THREE.Vector3());
    const weights = [bary.x, bary.y, bary.z];
    const interp = a => a ? ids.reduce((sum, i, k) => sum + a[i] * weights[k], 0) : null;
    const field = m.fields;
    $('tooltip').textContent = `s/D       ${fmt(interp(m.axial_station))}\nD(s)/D    ${fmt(interp(m.diameter) / data.mesh_spec.D)}\np         ${fmt(interp(field?.pressure))} m²/s²\n|u|       ${fmt(interp(field?.velocity))} m/s`;
    $('tooltip').hidden = false;
    $('tooltip').style.left = `${Math.max(5, Math.min(event.clientX + 14, innerWidth - 280))}px`;
    $('tooltip').style.top = `${Math.max(5, Math.min(event.clientY + 14, innerHeight - 145))}px`;
  }
  renderer.domElement.addEventListener('pointermove', inspect);
  renderer.domElement.addEventListener('click', inspect);
  renderer.domElement.addEventListener('pointerleave', () => { $('tooltip').hidden = true; });
  return view;
}
function setMesh(view, record) {
  if (view.pipe) { view.scene.remove(view.pipe); view.pipe.traverse(obj => { obj.geometry?.dispose(); obj.material?.dispose(); }); view.pipe = null; }
  view.record = record;
  if (!record?.mesh) return;
  const m = record.mesh, geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.Float32BufferAttribute(m.positions.flat(), 3));
  geometry.setIndex(m.indices); geometry.computeVertexNormals();
  const field = m.fields?.[$('field').value];
  const colors = m.positions.flatMap((_, i) => { const c = field ? color(field[i]) : new THREE.Color('#6e909e'); return [c.r, c.g, c.b]; });
  geometry.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3));
  // Unlit material preserves quantitative colormap values under orbit.
  const material = new THREE.MeshBasicMaterial({ vertexColors: true, side: THREE.DoubleSide });
  view.pipe = new THREE.Mesh(geometry, material);
  view.scene.add(view.pipe);
  // Thin topology lines give the unlit geometry a readable circular silhouette.
  const wire = new THREE.LineSegments(new THREE.WireframeGeometry(geometry), new THREE.LineBasicMaterial({ color: '#1b3444', transparent: true, opacity: .08 }));
  view.pipe.add(wire);
}
function resetView() {
  const bounds = new THREE.Box3();
  for (const v of views) if (v.pipe) bounds.expandByObject(v.pipe);
  if (bounds.isEmpty()) return;
  const center = bounds.getCenter(new THREE.Vector3());
  const size = bounds.getSize(new THREE.Vector3()).length();
  syncing = true;
  for (const v of views) {
    v.camera.position.copy(center).add(new THREE.Vector3(.6, .2, 1.5).normalize().multiplyScalar(size * 1.9));
    v.controls.target.copy(center); v.controls.update();
  }
  syncing = false;
}
function initialRecord() {
  return $('reference').value === 'sharp' ? (currentRun?.sharp || data.designs.sharp) : (currentRun?.initial || data.designs.baseline);
}
function chooseRange() {
  const field = $('field').value, records = [initialRecord(), ...history, currentRun?.final];
  let lo = Infinity, hi = -Infinity;
  for (const r of records) for (const v of r?.mesh?.fields?.[field] || []) if (Number.isFinite(v)) { lo = Math.min(lo, v); hi = Math.max(hi, v); }
  range = lo === Infinity ? [0, 1] : [lo, hi];
  $('legend-low').textContent = lo === Infinity ? '—' : fmt(lo);
  $('legend-high').textContent = lo === Infinity ? '—' : fmt(hi);
  $('legend-unit').textContent = lo === Infinity ? 'Geometry only · no solved field' : (field === 'velocity' ? '|u| [m/s] · shared scale' : 'p + ½|u|² [m²/s²] · shared scale');
  $('colorbar').style.opacity = lo === Infinity ? '.25' : '1';
}
function drawIteration() {
  const i = Number($('iteration').value), record = history[i] || currentRun?.final || data.designs.baseline;
  setMesh(views[0], initialRecord()); setMesh(views[1], record);
  $('left-label').textContent = initialRecord().label;
  $('right-label').textContent = record.label || 'Awaiting solve';
  $('iteration-value').textContent = history.length ? `${i} / ${history.length - 1}` : 'No history';
}
function stop() { clearInterval(timer); timer = undefined; $('play').textContent = 'Play'; }
function selectModel() {
  stop(); currentRun = data.runs[$('model').value];
  history = currentRun?.history?.slice() || [];
  if (currentRun?.final && history.at(-1)?.x?.some((v, i) => v !== currentRun.final.x[i])) history.push(currentRun.final);
  $('iteration').max = Math.max(history.length - 1, 0);
  $('iteration').value = $('iteration').max;
  $('iteration').disabled = history.length < 2; $('play').disabled = history.length < 2;
  chooseRange(); drawIteration(); resetView();
}
function addMetric(label, record, mode, runStatus) {
  const row = document.createElement('tr');
  const name = text('td', label); name.append(text('small', mode)); row.append(name);
  const m = record?.metrics;
  for (const key of ['objective', 'outlet_uniformity', 'ks_wall_shear', 'mass_error']) row.append(text('td', fmt(m?.[key])));
  const cell = document.createElement('td');
  const passed = m && record.geometry?.valid !== false && m.g1 <= 1e-5 && m.g2 <= 1e-5;
  cell.append(text('span', m ? (passed ? 'PASS' : 'FAIL') : 'PENDING', `badge ${m ? (passed ? 'pass' : '') : 'pending'}`));
  if (runStatus) cell.append(text('small', runStatus));
  row.append(cell); $('metrics-body').append(row);
}
function populateEvidence() {
  $('metrics-body').replaceChildren(); $('gradient-body').replaceChildren();
  let anyGradient = false;
  for (const mode of ['stokes', 'rans']) {
    const r = data.runs[mode], label = mode === 'rans' ? 'Turbulent RANS' : 'Linear Stokes';
    addMetric('Initial rounded', r?.initial, label);
    addMetric('Final design', r?.final, label, r?.status || 'Not run');
    if (r?.sharp) addMetric('Sharp reference', r.sharp, label);
    const note = text('div', `${label}: ${r?.message || r?.error || r?.status || 'Not run'}`); $('run-notes').append(note);
    for (const check of r?.gradient_check?.rows || []) {
      anyGradient = true;
      const tr = document.createElement('tr'); tr.append(text('td', label), text('td', check.epsilon.toExponential(0)));
      for (const v of check.relative_error) tr.append(text('td', fmt(v)));
      $('gradient-body').append(tr);
    }
    if (r?.kkt) {
      const div = document.createElement('div'); div.append(text('strong', `${label} · recovered KKT multipliers`));
      div.append(text('p', `Stationarity ∞ ${fmt(r.kkt.stationarity_inf)} · primal violation ${fmt(r.kkt.primal_violation)} · complementarity ∞ ${fmt(r.kkt.complementarity_inf)}`));
      div.append(text('p', r.kkt.active.length ? r.kkt.active.map(a => `${a.name}: λ=${fmt(a.multiplier)}, slack=${fmt(a.slack)}`).join('; ') : 'No active constraints detected.'));
      $('kkt').append(div);
    }
  }
  if (!anyGradient) { const tr = document.createElement('tr'); const td = text('td', 'No completed adjoint checks'); td.colSpan = 5; tr.append(td); $('gradient-body').append(tr); }
  if (!$('kkt').children.length) $('kkt').textContent = 'No KKT evidence yet.';
  const verification = data.verification || {};
  $('verification-summary').textContent = Object.keys(verification).length ? `Discrete verification at Re = ${verification.Re}: ${verification.passed ? 'PASS' : 'INCOMPLETE / FAIL'}. Turbulent physical validation is still pending. See saved diagnostics below.` : 'The verification ladder has not been run. No validation claim is made.';
  $('verification-summary').classList.toggle('warn', !verification.passed);
  $('diagnostics').textContent = JSON.stringify({ verification, runs: Object.fromEntries(Object.entries(data.runs).map(([k, r]) => [k, { status: r.status, initial: r.initial?.diagnostics, final: r.final?.diagnostics, gradient_check: r.gradient_check, error: r.error }])) }, null, 2);
  drawTaylor();
}
function drawTaylor() {
  const series = Object.entries(data.runs).filter(([, r]) => r.gradient_check?.rows?.length);
  if (!series.length) return;
  const ns = 'http://www.w3.org/2000/svg', svg = document.createElementNS(ns, 'svg');
  svg.setAttribute('viewBox', '0 0 700 310'); svg.setAttribute('role', 'img'); svg.setAttribute('aria-label', 'Log Taylor remainder versus log perturbation size');
  function node(tag, attrs, value) { const n = document.createElementNS(ns, tag); Object.entries(attrs).forEach(([k, v]) => n.setAttribute(k, v)); if (value) n.textContent = value; svg.append(n); return n; }
  const all = series.flatMap(([, r]) => r.gradient_check.rows.map(p => [Math.log10(p.epsilon), Math.log10(Math.max(p.taylor_remainder[0], 1e-30))]));
  const ymin = Math.floor(Math.min(...all.map(p => p[1]))), ymax = Math.ceil(Math.max(...all.map(p => p[1]))) + 1;
  const x = l => 85 + (l + 7) / 2 * 555, y = l => 250 - (l - ymin) / Math.max(ymax - ymin, 1) * 210;
  node('text', { x: 80, y: 24, fill: '#182d38', 'font-size': 15 }, 'Objective Taylor remainder · log₁₀ scale');
  for (let e = -7; e <= -5; e++) { node('line', { x1: x(e), x2: x(e), y1: 40, y2: 250, stroke: '#dce6eb' }); node('text', { x: x(e) - 10, y: 276, 'font-size': 13 }, `${e}`); }
  node('text', { x: 250, y: 302, 'font-size': 13 }, 'log₁₀ perturbation size');
  for (let e = ymin; e <= ymax; e++) { node('text', { x: 30, y: y(e) + 4, 'font-size': 12 }, `${e}`); }
  series.forEach(([mode, r], i) => { const points = r.gradient_check.rows.map(p => `${x(Math.log10(p.epsilon))},${y(Math.log10(Math.max(p.taylor_remainder[0], 1e-30)))}`).join(' '); node('polyline', { points, fill: 'none', stroke: i ? '#9b6c13' : '#00796e', 'stroke-width': 2 }); node('text', { x: 460, y: 24 + 19 * i, fill: i ? '#9b6c13' : '#00796e', 'font-size': 13 }, mode); });
  $('taylor-chart').replaceChildren(svg);
}
async function init() {
  try {
    const response = await fetch('assets/results.json');
    if (!response.ok) throw new Error(`results.json returned HTTP ${response.status}`);
    data = await response.json();
    if (data.schema_version !== 1) throw new Error('Unsupported results schema');
    $('study-status').textContent = `${data.status.replaceAll('_', ' ').toUpperCase()} · Re = ${data.Re.toLocaleString()} · ${data.mesh_spec.inlet + data.mesh_spec.bend + data.mesh_spec.outlet} × ${data.mesh_spec.across} cells · ε = ${data.limits.epsilon_uniformity} · τmax = ${data.limits.tau_max}. ${data.status === 'completed' ? 'Inspect constraint and verification status below.' : 'No verified turbulent optimum is claimed.'}`;
    $('study-status').classList.toggle('warn', data.status !== 'completed');
    $('kkt').replaceChildren(); populateEvidence();
    views = [createView('left-canvas'), createView('right-canvas')];
    if (!data.runs.rans && data.runs.stokes) $('model').value = 'stokes';
    $('model').addEventListener('change', selectModel);
    $('reference').addEventListener('change', () => { chooseRange(); drawIteration(); });
    $('field').addEventListener('change', () => { chooseRange(); drawIteration(); });
    $('iteration').addEventListener('input', () => { stop(); drawIteration(); });
    $('reset').addEventListener('click', resetView);
    $('play').addEventListener('click', () => { if (timer) { stop(); return; } $('play').textContent = 'Pause'; timer = setInterval(() => { $('iteration').value = (Number($('iteration').value) + 1) % history.length; drawIteration(); }, 850); });
    document.addEventListener('visibilitychange', () => { if (document.hidden) stop(); });
    selectModel();
    function frame() { requestAnimationFrame(frame); if (!document.hidden) for (const v of views) { v.controls.update(); v.renderer.render(v.scene, v.camera); } }
    frame();
  } catch (error) {
    $('study-status').textContent = `Unable to load the interactive view: ${error.message}. Serve this directory over HTTP and check access to the pinned Three.js CDN.`;
    $('study-status').classList.add('warn'); console.error(error);
  }
}
init();
