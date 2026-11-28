import { DocAlignerWorker, MODELS, toPixels, warpQuad } from '../src/index.js';

const $ = (id) => document.getElementById(id);
const els = {
  status: $('status'), statusText: $('status-text'), viewport: $('viewport'), view: $('view'),
  video: $('video'), file: $('file'), camera: $('camera'), capture: $('capture'), samples: $('samples'),
  hint: $('hint'), model: $('model'), precision: $('precision'), backend: $('backend'), crop: $('crop'), progress: $('progress'),
  cornerRows: $('corner-rows'), timings: $('timings'), flat: $('flat'), download: $('download'),
};
const SAMPLES = [
  ['Card', '../test/images/card_photo.png'],
  ['Desk', '../test/images/synth_desk_landscape.png'],
  ['Phone', '../test/images/synth_portrait_phone.png'],
  ['Low contrast', '../test/images/synth_light_bg.png'],
  ['Corner cut off', '../test/images/synth_partial.png'],
  ['No document', '../test/images/synth_no_document.png'],
];
const LABELS = ['TL', 'TR', 'BR', 'BL'];

let aligner = null;
let loadToken = 0;
const state = {
  mode: 'idle',      // 'idle' | 'still' | 'camera'
  bitmap: null,      // still image, for drawing
  pixels: null,      // still image RGBA
  result: null,      // last DetectionResult
  corners: null,     // editable corners (still mode)
  guessed: null,     // corners the model did not find
  stream: null,
  busy: false,
  drag: -1,
};

// ---------------------------------------------------------------- model

function setStatus(kind, text) {
  els.status.dataset.state = kind;
  els.statusText.textContent = text;
}

function labelModels() {
  const precision = els.precision.value;
  for (const opt of els.model.options) {
    const spec = MODELS[opt.value];
    const mb = spec.bytes[precision] / 1e6;
    opt.textContent = `${opt.value} · ${spec.type} · ${mb < 10 ? mb.toFixed(1) : Math.round(mb)} MB`;
  }
}

async function loadModel() {
  const token = ++loadToken;
  labelModels();
  const model = els.model.value;
  const precision = els.precision.value;
  const backend = els.backend.value;
  const executionProviders = backend === 'auto' ? undefined : [backend];
  const old = aligner;
  aligner = null;
  old?.dispose().catch(() => {});
  setStatus('loading', `Loading ${model}…`);
  const bar = els.progress.firstElementChild;
  els.progress.hidden = false;
  bar.style.width = '0%';
  try {
    const next = await DocAlignerWorker.create({
      model,
      precision,
      executionProviders,
      onProgress: ({ loaded, total, cached }) => {
        const t = total || MODELS[model].bytes[precision];
        bar.style.width = `${Math.min(100, (100 * loaded) / t).toFixed(1)}%`;
        if (!cached) setStatus('loading', `Downloading ${model}… ${(loaded / 1e6).toFixed(1)} / ${(t / 1e6).toFixed(1)} MB`);
      },
    });
    if (token !== loadToken) { next.dispose(); return; }
    aligner = next;
    const ep = executionProviders?.[0] ?? (navigator.gpu ? 'webgpu' : 'wasm');
    setStatus('ready', `${model} · ${precision} · ${ep}${executionProviders ? '' : ' (auto)'}`);
    if (state.mode === 'still') await detectStill();
  } catch (err) {
    if (token === loadToken) setStatus('error', err.message);
    console.error(err);
  } finally {
    if (token === loadToken) els.progress.hidden = true;
  }
}

// ---------------------------------------------------------------- input

async function openImage(src) {
  stopCamera();
  const blob = typeof src === 'string' ? await (await fetch(src)).blob() : src;
  const bitmap = await createImageBitmap(blob, { colorSpaceConversion: 'none', imageOrientation: 'from-image' });
  await setStill(bitmap);
}

async function setStill(bitmap) {
  state.bitmap?.close();
  state.bitmap = bitmap;
  state.pixels = await toPixels(bitmap);
  state.mode = 'still';
  state.corners = null;
  state.result = null;
  sizeView(bitmap.width, bitmap.height);
  draw();
  await detectStill();
}

async function detectStill() {
  if (!aligner || state.mode !== 'still') return;
  const pixels = state.pixels;
  const res = await aligner.detect(pixels, { centerCrop: els.crop.checked });
  if (pixels !== state.pixels) return; // a newer image replaced this one
  state.result = res;
  const { width: w, height: h } = pixels;
  const fallback = [[0.1 * w, 0.1 * h], [0.9 * w, 0.1 * h], [0.9 * w, 0.9 * h], [0.1 * w, 0.9 * h]];
  state.corners = res.corners.map((c, i) => (c ? [...c] : fallback[i]));
  state.guessed = res.corners.map((c) => !c);
  renderInfo();
  draw();
  flatten();
}

async function startCamera() {
  if (state.mode === 'camera') { stopCamera(); return; }
  try {
    state.stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: 'environment', width: { ideal: 1280 }, height: { ideal: 720 } },
      audio: false,
    });
  } catch (err) {
    setStatus('error', `Camera unavailable: ${err.message}`);
    return;
  }
  els.video.srcObject = state.stream;
  await els.video.play();
  state.mode = 'camera';
  state.result = null;
  state.corners = null;
  els.camera.setAttribute('aria-pressed', 'true');
  els.capture.hidden = false;
  sizeView(els.video.videoWidth, els.video.videoHeight);
  requestAnimationFrame(cameraTick);
}

function stopCamera() {
  if (!state.stream) return;
  for (const t of state.stream.getTracks()) t.stop();
  state.stream = null;
  els.video.srcObject = null;
  els.camera.setAttribute('aria-pressed', 'false');
  els.capture.hidden = true;
  if (state.mode === 'camera') state.mode = 'idle';
}

function cameraTick() {
  if (state.mode !== 'camera') return;
  draw();
  if (!state.busy && aligner && els.video.readyState >= 2) {
    state.busy = true;
    aligner.detect(els.video, { centerCrop: els.crop.checked })
      .then((res) => { if (state.mode === 'camera') { state.result = res; renderInfo(); } })
      .catch((err) => console.warn(err))
      .finally(() => { state.busy = false; });
  }
  requestAnimationFrame(cameraTick);
}

async function capture() {
  const bitmap = await createImageBitmap(els.video);
  stopCamera();
  await setStill(bitmap);
}

// ---------------------------------------------------------------- drawing

function sizeView(w, h) {
  els.view.width = w;
  els.view.height = h;
  els.viewport.dataset.empty = 'false';
}

const cssVar = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

function draw() {
  const ctx = els.view.getContext('2d');
  const { width: w, height: h } = els.view;
  if (state.mode === 'camera') ctx.drawImage(els.video, 0, 0, w, h);
  else if (state.bitmap) ctx.drawImage(state.bitmap, 0, 0, w, h);
  else return;

  const editable = state.mode === 'still' && state.corners;
  const corners = editable ? state.corners : state.result?.corners;
  if (!corners) return;
  const guessed = editable ? state.guessed : corners.map(() => false);
  const k = els.view.width / (els.view.getBoundingClientRect().width || els.view.width);
  const accent = cssVar('--accent') || '#2563eb';
  const warn = cssVar('--warn') || '#b45309';

  ctx.save();
  if (corners.every(Boolean)) {
    ctx.beginPath();
    corners.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
    ctx.closePath();
    ctx.fillStyle = 'rgba(37, 99, 235, 0.16)';
    ctx.fill();
    ctx.lineWidth = 2.5 * k;
    ctx.strokeStyle = accent;
    ctx.setLineDash(guessed.some(Boolean) ? [8 * k, 6 * k] : []);
    ctx.stroke();
  }
  ctx.setLineDash([]);
  ctx.font = `600 ${11 * k}px system-ui, sans-serif`;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  corners.forEach((c, i) => {
    if (!c) return;
    const [x, y] = c;
    ctx.beginPath();
    ctx.arc(x, y, (editable ? 11 : 7) * k, 0, Math.PI * 2);
    ctx.fillStyle = '#fff';
    ctx.fill();
    ctx.lineWidth = 2.5 * k;
    ctx.strokeStyle = guessed[i] ? warn : accent;
    ctx.stroke();
    if (editable) {
      ctx.fillStyle = guessed[i] ? warn : accent;
      ctx.fillText(LABELS[i], x, y + 0.5 * k);
    }
  });
  ctx.restore();
}

function renderInfo() {
  const res = state.result;
  const corners = state.mode === 'still' && state.corners ? state.corners : res?.corners ?? [];
  [...els.cornerRows.rows].forEach((row, i) => {
    const c = corners[i];
    const missing = !res?.corners[i];
    const cells = row.cells;
    cells[1].textContent = c ? c[0].toFixed(1) : '–';
    cells[2].textContent = c ? c[1].toFixed(1) : '–';
    cells[3].textContent = res ? res.scores[i].toFixed(2) : '–';
    for (const td of [cells[1], cells[2]]) td.classList.toggle('missing', !!res && missing);
  });
  if (!res) { els.timings.innerHTML = ''; return; }
  const t = res.timings;
  const found = res.corners.filter(Boolean).length;
  els.timings.innerHTML = [
    ['Found', `${found} of 4 corners${found < 4 && state.mode === 'still' ? ' (drag the orange ones)' : ''}`],
    ['Image', `${res.width} × ${res.height}`],
    ['Decode', `${t.decode.toFixed(1)} ms`],
    ['Preprocess', `${t.preprocess.toFixed(1)} ms`],
    ['Inference', `${t.inference.toFixed(1)} ms`],
    ['Postprocess', `${t.postprocess.toFixed(1)} ms`],
    ['Total', `${t.total.toFixed(1)} ms`],
  ].map(([k, v]) => `<dt${k === 'Total' ? ' class="total"' : ''}>${k}</dt><dd${k === 'Total' ? ' class="total"' : ''}>${v}</dd>`).join('');
  els.hint.hidden = state.mode !== 'still';
}

function flatten() {
  if (state.mode !== 'still' || !state.corners) return;
  try {
    const out = warpQuad(state.pixels, state.corners, { maxSide: 1600 });
    els.flat.width = out.width;
    els.flat.height = out.height;
    els.flat.getContext('2d').putImageData(out, 0, 0);
    els.download.disabled = false;
  } catch (err) {
    console.warn(err);
  }
}

// ---------------------------------------------------------------- corner dragging

function toImage(e) {
  const r = els.view.getBoundingClientRect();
  return [((e.clientX - r.left) * els.view.width) / r.width, ((e.clientY - r.top) * els.view.height) / r.height];
}

function hitCorner(e) {
  if (state.mode !== 'still' || !state.corners) return -1;
  const [x, y] = toImage(e);
  const k = els.view.width / els.view.getBoundingClientRect().width;
  let best = -1, bestD = 28 * k;
  state.corners.forEach(([cx, cy], i) => {
    const d = Math.hypot(cx - x, cy - y);
    if (d < bestD) { bestD = d; best = i; }
  });
  return best;
}

els.view.addEventListener('pointerdown', (e) => {
  state.drag = hitCorner(e);
  if (state.drag >= 0) { els.view.setPointerCapture(e.pointerId); e.preventDefault(); }
});
els.view.addEventListener('pointermove', (e) => {
  if (state.drag < 0) {
    els.view.style.cursor = hitCorner(e) >= 0 ? 'grab' : '';
    return;
  }
  const [x, y] = toImage(e);
  state.corners[state.drag] = [
    Math.max(0, Math.min(els.view.width - 1, x)),
    Math.max(0, Math.min(els.view.height - 1, y)),
  ];
  state.guessed[state.drag] = false;
  els.view.style.cursor = 'grabbing';
  draw();
  renderInfo();
});
const endDrag = () => {
  if (state.drag < 0) return;
  state.drag = -1;
  els.view.style.cursor = '';
  flatten();
};
els.view.addEventListener('pointerup', endDrag);
els.view.addEventListener('pointercancel', endDrag);

// ---------------------------------------------------------------- wiring

for (const [label, url] of SAMPLES) {
  const b = document.createElement('button');
  b.type = 'button';
  b.className = 'btn chip';
  b.textContent = label;
  b.addEventListener('click', () => openImage(url));
  els.samples.append(b);
}
els.file.addEventListener('change', () => { if (els.file.files[0]) openImage(els.file.files[0]); els.file.value = ''; });
els.camera.addEventListener('click', startCamera);
els.capture.addEventListener('click', capture);
els.model.addEventListener('change', loadModel);
els.precision.addEventListener('change', loadModel);
els.backend.addEventListener('change', loadModel);
els.crop.addEventListener('change', () => detectStill());
els.download.addEventListener('click', () => {
  els.flat.toBlob((blob) => {
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = 'document.png';
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  }, 'image/png');
});
els.viewport.addEventListener('dragover', (e) => { e.preventDefault(); els.viewport.classList.add('dragover'); });
els.viewport.addEventListener('dragleave', () => els.viewport.classList.remove('dragover'));
els.viewport.addEventListener('drop', (e) => {
  e.preventDefault();
  els.viewport.classList.remove('dragover');
  const f = [...e.dataTransfer.files].find((x) => x.type.startsWith('image/'));
  if (f) openImage(f);
});
new ResizeObserver(() => { if (state.mode === 'still') draw(); }).observe(els.viewport);
if (!navigator.mediaDevices?.getUserMedia) els.camera.disabled = true;
els.hint.hidden = true;

// Expose for debugging / automated checks.
window.demo = { state, openImage, get aligner() { return aligner; } };

loadModel();
