import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

const $ = id => document.getElementById(id);
const fmt = v => Number.isFinite(v) ? (Math.abs(v) < .001 && v !== 0 ? v.toExponential(2) : v.toPrecision(5)) : '—';
const text = (tag, value, cls) => { const el = document.createElement(tag); el.textContent = value; if (cls) el.className = cls; return el; };
let data, views = [], currentRun, history = [], timer, syncing = false, range = [0, 1];
// Cividis, sampled monotonically in luminance; no rainbow/jet scale.
const palette = ['#00224e', '#123570', '#3b496c', '#575d6d', '#707173', '#898578', '#a49a76', '#c1b16b', '#dfca57', '#fee838'].map(c => new THREE.Color(c));
function color(value) {
  // Signed pressure/energy uses two hues with a neutral value at zero.
  // Nonnegative magnitudes retain the sequential Cividis scale.
  if ($('field').value === 'total_pressure' && range[0] < 0) {
    const neutral = new THREE.Color('#f7f7f7');
    return value < 0 ? neutral.lerp(new THREE.Color('#2166ac'), Math.min(value/range[0], 1))
                     : neutral.lerp(new THREE.Color('#b35806'), Math.min(value/Math.max(range[1], 1e-14), 1));
  }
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
    if (field) $('tooltip').textContent += `\np_total   ${fmt(interp(field.total_pressure))} m²/s²`;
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
  if (field === 'total_pressure' && lo < 0) {
    const zero = Math.max(0,Math.min(100,100*(0-lo)/(hi-lo)));
    $('colorbar').style.background=`linear-gradient(90deg,#2166ac 0%,#f7f7f7 ${zero}%,#b35806 100%)`;
    $('legend-unit').textContent += ' · neutral = zero';
  } else $('colorbar').style.background='linear-gradient(90deg,#00224e,#434e6c,#7d7c78,#bcae6c,#fee838)';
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
function addMetric(label, record, mode, runStatus, limits) {
  const row = document.createElement('tr');
  const name = text('td', label); name.append(text('small', mode)); row.append(name);
  const m = record?.metrics;
  row.append(text('td', fmt(m?.objective)));
  for (const [key, limit, g] of [['outlet_uniformity', limits.epsilon_uniformity, 'g1'], ['ks_wall_shear', limits.tau_max, 'g2']]) {
    const td = text('td', `${fmt(m?.[key])} / ${fmt(limit)}`);
    if (m) td.append(text('small', m[g] <= 1e-5 ? 'PASS' : 'FAIL'));
    row.append(td);
  }
  const clearance = record?.geometry?.minimum_clearance, minClearance = .5 * data.mesh_spec.D;
  const geoCell = text('td', `${fmt(clearance)} / ${fmt(minClearance)}`);
  if (Number.isFinite(clearance)) geoCell.append(text('small', clearance >= minClearance - 1e-10 && record.geometry.valid ? 'PASS · corners/intersections checked' : 'FAIL'));
  if (record?.x) geoCell.append(text('small', `x range [${fmt(Math.min(...record.x))}, ${fmt(Math.max(...record.x))}] · bounds ${record.x.every(x=>x>=-.25-1e-10&&x<=.35+1e-10)?'PASS':'FAIL'}`));
  row.append(geoCell, text('td', fmt(m?.mass_error)));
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
    const limits = r?.limits || data.limits.by_mode?.[mode] || data.limits;
    addMetric('Initial rounded', r?.initial, label, null, limits);
    addMetric('Final design', r?.final, label, r?.status || 'Not run', limits);
    if (r?.sharp) addMetric('Sharp reference', r.sharp, label, null, limits);
    const note = text('div', `${label}: ${r?.status || 'Not run'}. ${r?.message || r?.error || ''} Uniformity cap ${fmt(limits.epsilon_uniformity)}.`); $('run-notes').append(note);
    const f0 = r?.initial?.metrics?.objective, f1 = r?.final?.metrics?.objective;
    const change = Number.isFinite(f0) && Number.isFinite(f1) ? 100*(f1/f0-1) : null;
    $('headline-results').append(text('div', `${label}: pressure-loss change ${fmt(change)}% · ${r?.status || 'not run'}.`));
    $('nonlinear-comparison').append(text('div', `${label}: initial loss ${fmt(f0)}, final loss ${fmt(f1)}; outlet uniformity ${fmt(r?.final?.metrics?.outlet_uniformity)} against ${fmt(limits.epsilon_uniformity)}. ${r?.status === 'converged' ? 'SLSQP reports convergence; inspect KKT and verification quality.' : 'No converged optimum is established.'}`));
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
      const uniformityMultiplier = r.kkt.active.find(a=>a.name==='outlet_uniformity')?.multiplier || 0;
      div.append(text('p', uniformityMultiplier>0 ? `A local relaxation of the uniformity cap by 0.001 predicts pressure-loss change ${fmt(-.001*uniformityMultiplier*r.objective_scale)} m²/s², using the recovered multiplier. This is a local sensitivity estimate.` : 'Outlet uniformity is inactive at the recovered active-set tolerance; inspect the listed geometric/design bounds for the governing restrictions.'));
      $('kkt').append(div);
    }
  }
  if (!anyGradient) { const tr = document.createElement('tr'); const td = text('td', 'No completed adjoint checks'); td.colSpan = 5; tr.append(td); $('gradient-body').append(tr); }
  if (!$('kkt').children.length) $('kkt').textContent = 'No KKT evidence yet.';
  const verification = data.verification || {};
  $('verification-summary').textContent = Object.keys(verification).length ? `Discrete verification at Re = ${verification.Re}: ${verification.passed ? 'PASS' : 'INCOMPLETE / FAIL'}. Turbulent physical validation is still pending. See saved diagnostics below.` : 'The verification ladder has not been run. No validation claim is made.';
  $('verification-summary').classList.toggle('warn', !verification.passed);
  for (const item of verification.ladder || []) {
    const tr = document.createElement('tr');
    for (const value of [item.test, fmt(item.computed), fmt(item.exact), fmt(item.relative_error), item.passed ? 'PASS' : 'FAIL']) tr.append(text('td', value));
    $('ladder-body').append(tr);
  }
  if (Number.isFinite(verification.poiseuille_computed)) {
    $('benchmark-notes').append(text('div', `Poiseuille: computed ${fmt(verification.poiseuille_computed)}, exact ${fmt(verification.poiseuille_exact)}, relative error ${fmt(verification.poiseuille_rel_err)}. ${verification.poiseuille_boundary_conditions}`));
    $('benchmark-notes').append(text('div', `Refinement: ${(verification.poiseuille_levels || []).map(l=>`${l.nx}×${l.ny}: error ${fmt(l.relative_error)}`).join('; ')}.`));
  }
  const nonlinear = verification.nonlinear_benchmark;
  if (nonlinear) {
    $('nonlinear-benchmark').append(text('div', `Exact Kovasznay nonlinear benchmark: ${nonlinear.passed?'PASS':'FAIL'}. ${nonlinear.scope}`));
    for (const level of nonlinear.levels || []) $('nonlinear-benchmark').append(text('div', `${level.cells}×${level.cells}: velocity relative L² error ${fmt(level.velocity_relative_L2_error)}; pressure error ${fmt(level.pressure_relative_L2_error)}; observed Newton orders ${level.newton_orders.map(fmt).join(', ')}.`));
  }
  for (const [physics, designs] of Object.entries(data.cross_evaluation || {})) for (const [design, value] of Object.entries(designs)) {
    const tr=document.createElement('tr'); for(const cell of [physics,design,value.error?'PDE did not converge':fmt(value.objective),value.error?'Not evaluated':fmt(value.outlet_uniformity)])tr.append(text('td',cell)); $('cross-body').append(tr);
  }
  for (const [mode, cost] of Object.entries(verification.timings || {})) {
    const tr = document.createElement('tr');
    for (const value of [mode, fmt(cost.t_forward_sec), fmt(cost.t_adjoint_3_responses_sec), fmt(cost.t_fd_20vars_sec), fmt(cost.speedup_ratio)]) tr.append(text('td', value));
    $('timing-body').append(tr);
  }
  $('diagnostics').textContent = JSON.stringify({ verification, runs: Object.fromEntries(Object.entries(data.runs).map(([k, r]) => [k, { status: r.status, initial: r.initial?.diagnostics, final: r.final?.diagnostics, gradient_check: r.gradient_check, error: r.error }])) }, null, 2);
  drawTaylor(); drawOptimization();
}
function drawTaylor() {
  const series = Object.entries(data.runs).filter(([, r]) => r.gradient_check?.rows?.length);
  if (!series.length) return;
  const ns = 'http://www.w3.org/2000/svg', svg = document.createElementNS(ns, 'svg');
  const response = Number($('taylor-response').value);
  svg.setAttribute('viewBox', '0 0 700 340'); svg.setAttribute('role', 'img'); svg.setAttribute('aria-label', 'Log relative gradient error versus log perturbation size');
  function node(tag, attrs, value) { const n = document.createElementNS(ns, tag); Object.entries(attrs).forEach(([k, v]) => n.setAttribute(k, v)); if (value) n.textContent = value; svg.append(n); return n; }
  const all = series.flatMap(([, r]) => r.gradient_check.rows.map(p => [Math.log10(p.epsilon), Math.log10(Math.max(p.relative_error[response], 1e-16))]));
  const anchor = Math.max(...series.map(([,r])=>r.gradient_check.rows[0].relative_error[response]), 1e-16);
  const ymin = Math.floor(Math.min(...all.map(p => p[1]), Math.log10(anchor)-4))-1, ymax = Math.ceil(Math.max(...all.map(p => p[1]))) + 1;
  const x = l => 85 + (l + 7) / 2 * 555, y = l => 250 - (l - ymin) / Math.max(ymax - ymin, 1) * 210;
  node('text', { x: 80, y: 24, fill: '#182d38', 'font-size': 15 }, 'Relative gradient error · log₁₀ scale');
  for (let e = -7; e <= -5; e++) { node('line', { x1: x(e), x2: x(e), y1: 40, y2: 250, stroke: '#dce6eb' }); node('text', { x: x(e) - 10, y: 276, 'font-size': 13 }, `${e}`); }
  node('text', { x: 250, y: 302, 'font-size': 13 }, 'log₁₀ perturbation size');
  for (let e = ymin; e <= ymax; e++) { node('text', { x: 30, y: y(e) + 4, 'font-size': 12 }, `${e}`); }
  node('line', {x1:x(-5), y1:y(Math.log10(anchor)), x2:x(-7), y2:y(Math.log10(anchor)-4), stroke:'#697c89', 'stroke-dasharray':'6 5', 'stroke-width':2});
  node('text',{x:80,y:325,'font-size':13,fill:'#566c78'},'Dashed: O(ε²) reference. Measured errors may reach a numerical floor.');
  series.forEach(([mode, r], i) => { const points = r.gradient_check.rows.map(p => `${x(Math.log10(p.epsilon))},${y(Math.log10(Math.max(p.relative_error[response], 1e-16)))}`).join(' '); node('polyline', { points, fill: 'none', stroke: i ? '#9b6c13' : '#00796e', 'stroke-width': 2 }); node('text', { x: 460, y: 24 + 19 * i, fill: i ? '#9b6c13' : '#00796e', 'font-size': 13 }, mode); });
  $('taylor-chart').replaceChildren(svg);
}
function drawOptimization() {
  const ns='http://www.w3.org/2000/svg', svg=document.createElementNS(ns,'svg'); svg.setAttribute('viewBox','0 0 700 300');
  const add=(tag,attrs,value)=>{const e=document.createElementNS(ns,tag); for(const [k,v] of Object.entries(attrs))e.setAttribute(k,v); if(value)e.textContent=value; svg.append(e);};
  const series=Object.entries(data.runs).map(([mode,r])=>[mode,(r.iteration_log||r.history||[]).filter(h=>h.metrics).map((h,i)=>[h.iteration??i,h.metrics.objective/r.initial.metrics.objective])]).filter(([,p])=>p.length);
  if(!series.length)return;
  const points=series.flatMap(([,p])=>p), xmax=Math.max(...points.map(p=>p[0]),1), lo=Math.min(...points.map(p=>p[1])), hi=Math.max(...points.map(p=>p[1]));
  const x=v=>70+560*v/xmax,y=v=>245-190*(v-lo)/Math.max(hi-lo,.01);
  add('text',{x:70,y:25,'font-size':15},'Measured objective / rounded initial objective');
  add('line',{x1:70,x2:630,y1:245,y2:245,stroke:'#8b9ba5'});
  for(const v of [lo,(lo+hi)/2,hi]) add('text',{x:10,y:y(v)+4,'font-size':12},fmt(v));
  for(const v of [0,Math.round(xmax/2),xmax]) add('text',{x:x(v),y:267,'font-size':12},String(v));
  series.forEach(([mode,p],i)=>{add('polyline',{points:p.map(([a,b])=>`${x(a)},${y(b)}`).join(' '),fill:'none',stroke:i?'#9b6c13':'#00796e','stroke-width':2});add('text',{x:460,y:25+18*i,'font-size':13},mode);});
  add('text',{x:260,y:292,'font-size':13},'SLSQP iteration · converged PDE evaluations'); $('optimization-chart').replaceChildren(svg);
}
async function init() {
  try {
    const response = await fetch('assets/results.json');
    if (!response.ok) throw new Error(`results.json returned HTTP ${response.status}`);
    data = await response.json();
    if (data.schema_version !== 1) throw new Error('Unsupported results schema');
    $('study-status').textContent = `${data.status.replaceAll('_', ' ').toUpperCase()} · Re = ${data.Re.toLocaleString()} · ${data.mesh_spec.inlet + data.mesh_spec.bend + data.mesh_spec.outlet} × ${data.mesh_spec.across} cells · model-specific limits below. ${data.status === 'completed' ? 'Both optimizers report convergence; physical validation is still limited.' : 'No verified turbulent optimum is claimed.'}`;
    $('study-status').classList.toggle('warn', data.status !== 'completed');
    $('kkt').replaceChildren(); populateEvidence();
    views = [createView('left-canvas'), createView('right-canvas')];
    if (!data.runs.rans && data.runs.stokes) $('model').value = 'stokes';
    $('model').addEventListener('change', selectModel);
    $('reference').addEventListener('change', () => { chooseRange(); drawIteration(); });
    $('field').addEventListener('change', () => { chooseRange(); drawIteration(); });
    $('iteration').addEventListener('input', () => { stop(); drawIteration(); });
    $('reset').addEventListener('click', resetView);
    $('taylor-response').addEventListener('change',drawTaylor);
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
