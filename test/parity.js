import { DocAligner, MODELS, centerCropBox, decodeHeatmaps, rgbaToTensor, toPixels } from '../src/index.js';

const q = new URLSearchParams(location.search);
const models = (q.get('models') ?? Object.keys(MODELS).join(',')).split(',');
const ep = (q.get('ep') ?? 'wasm').split(',');
// Each precision is compared with Python running the same weight file.
const precisions = (q.get('precision') ?? 'fp32,fp16').split(',');
const REF = './reference/';

// Limits per stage. A: preprocessing must be bit-exact. B: same heatmap in,
// so only float rounding (cv2 vs JS float32 resize) may differ. C: ORT-web vs
// ORT CPU kernels. D: end to end, in pixels.
const LIMITS = {
  'A preprocess': 0,
  'B heatmap decode': 0.05,
  'C model output': ep.includes('webgpu') ? 5e-3 : 1e-3,
  'D end-to-end': 0.5,
};

const tbody = document.getElementById('rows');
const statusEl = document.getElementById('status');
const rows = [];
const timings = {};

function record(stage, model, image, variant, diff, note = '') {
  const limit = LIMITS[stage];
  const ok = diff <= limit;
  rows.push({ stage, model, image, variant, diff, limit, ok, note });
  const tr = document.createElement('tr');
  const fmt = Number.isFinite(diff) ? (diff === 0 ? '0' : diff.toExponential(2)) : '∞';
  tr.innerHTML = `<td>${stage}</td><td>${model}</td><td>${image}</td><td>${variant}</td>`
    + `<td class="${ok ? 'ok' : 'bad'}">${fmt}</td><td>${limit}</td><td>${note}</td>`;
  tbody.append(tr);
}

function maxAbs(a, b) {
  if (a.length !== b.length) return Infinity;
  let d = 0;
  for (let i = 0; i < a.length; i++) d = Math.max(d, Math.abs(a[i] - b[i]));
  return d;
}

function polyDiff(p, r) {
  if (p.length !== r.length) return { diff: Infinity, note: `${p.length} vs ${r.length} corners` };
  let d = 0;
  for (let i = 0; i < p.length; i++) d = Math.max(d, Math.abs(p[i][0] - r[i][0]), Math.abs(p[i][1] - r[i][1]));
  return { diff: d, note: `${p.length} corners` };
}

const bin = async (f) => new Float32Array(await (await fetch(REF + f)).arrayBuffer());

async function run() {
  const ref = await (await fetch(REF + 'reference.json')).json();
  const images = Object.keys(ref.images);
  const refPoly = (model, image, crop, precision) => ref.results.find(
    (r) => r.model === model && r.image === image && r.centerCrop === crop
      && (r.precision ?? 'fp32') === precision).polygon;

  // Stage A: the input tensor.
  const blobs = {};
  for (const name of images) {
    statusEl.textContent = `Preprocessing ${name}…`;
    blobs[name] = await (await fetch('./images/' + name)).blob();
    const px = await toPixels(blobs[name]);
    for (const crop of [false, true]) {
      const region = crop ? centerCropBox(px.width, px.height) : null;
      const t = rgbaToTensor(px.data, px.width, px.height, region, 256);
      const py = await bin(ref.intermediates[name][crop ? 'input_crop' : 'input']);
      record('A preprocess', '-', name, crop ? 'centerCrop' : '', maxAbs(t, py));
    }
  }

  for (const model of models) for (const precision of precisions) {
    const key = precision === 'fp32' ? model : `${model}@${precision}`; // intermediates key
    statusEl.textContent = `Loading ${key} (${ep.join(', ')})…`;
    const aligner = await DocAligner.create({ model, precision, executionProviders: ep });
    const spec = MODELS[model];
    timings[key] = [];

    for (const name of images) {
      statusEl.textContent = `${key}: ${name}…`;
      const { width, height } = ref.images[name];
      const inter = ref.intermediates[name];

      // Stage B: decode Python's own heatmap with the JS postprocessing.
      if (spec.type === 'heatmap') {
        const h = inter.heatmaps[key];
        const dec = decodeHeatmaps(await bin(h.file), h.shape, width, height);
        const poly = dec.points.filter(Boolean).map((p) => p.map(Math.fround));
        const { diff, note } = polyDiff(poly, refPoly(model, name, false, precision));
        record('B heatmap decode', key, name, '', diff, note);
      }

      // Stage C: same input tensor through onnxruntime-web vs onnxruntime (Python).
      const input = await bin(inter.input);
      const out = await aligner.session.run({ img: new aligner.ort.Tensor('float32', input, [1, 3, 256, 256]) });
      if (spec.type === 'heatmap') {
        record('C model output', key, name, 'heatmap', maxAbs(out.heatmap.data, await bin(inter.heatmaps[key].file)));
      } else {
        const p = inter.points[key];
        const d = Math.max(maxAbs(out.points.data, p.points), Math.abs(out.has_obj.data[0] - p.has_obj));
        record('C model output', key, name, 'points+has_obj', d);
      }

      // Stage D: the full JS pipeline from the PNG file.
      for (const crop of [false, true]) {
        const res = await aligner.detect(blobs[name], { centerCrop: crop });
        timings[key].push(res.timings);
        const { diff, note } = polyDiff(res.polygon, refPoly(model, name, crop, precision));
        record('D end-to-end', key, name, crop ? 'centerCrop' : '', diff, note);
      }
    }
    await aligner.dispose();
  }

  const failures = rows.filter((r) => !r.ok);
  const summary = {};
  for (const r of rows) {
    const s = (summary[r.stage] ??= { n: 0, fail: 0, maxDiff: 0 });
    s.n++; if (!r.ok) s.fail++;
    s.maxDiff = Math.max(s.maxDiff, r.diff);
  }
  const avg = {};
  for (const [m, ts] of Object.entries(timings)) {
    const mean = (k) => +(ts.reduce((a, t) => a + t[k], 0) / ts.length).toFixed(1);
    avg[m] = { decode: mean('decode'), preprocess: mean('preprocess'), inference: mean('inference'), postprocess: mean('postprocess'), total: mean('total') };
  }
  window.__parity = { done: true, ep, summary, failures, timings: avg, crossOriginIsolated: self.crossOriginIsolated };
  statusEl.textContent = failures.length
    ? `${failures.length} of ${rows.length} checks over the limit`
    : `All ${rows.length} checks within limits (${ep.join(', ')})`;
  statusEl.style.color = failures.length ? 'var(--bad)' : 'var(--ok)';
}

run().catch((err) => {
  console.error(err);
  statusEl.textContent = 'Error: ' + (err?.message ?? err);
  statusEl.style.color = 'var(--bad)';
  window.__parity = { done: true, error: String(err?.stack ?? err) };
});
