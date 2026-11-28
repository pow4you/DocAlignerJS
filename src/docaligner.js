import { CORNER_NAMES, DEFAULT_MODEL, DEFAULT_PRECISION, getModelSpec } from './models.js';
import { centerCropBox, rgbaToTensor } from './preprocess.js';
import { decodeHeatmaps, decodePoints } from './postprocess.js';
import { toPixels } from './image.js';
import { warpQuad } from './warp.js';

/**
 * @import {
 *   CreateOptions, CropBox, DecodedCorners, DetectOptions, DetectionResult, ImageSource,
 *   ModelName, ModelSpec, Point, Precision, ProgressCallback, WarpOptions,
 * } from './index.js'
 */

/**
 * The parts of onnxruntime-web used here. Typed structurally so the package's
 * own types are not needed to check this file.
 * @typedef {object} Ort
 * @property {{ create(model: Uint8Array, options?: object): Promise<OrtSession> }} InferenceSession
 * @property {new (type: 'float32', data: Float32Array, dims: readonly number[]) => OrtTensor} Tensor
 * @property {{ wasm: Record<string, unknown> }} env
 */
/**
 * @typedef {object} OrtSession
 * @property {readonly string[]} inputNames
 * @property {readonly string[]} outputNames
 * @property {(feeds: Record<string, OrtTensor>) => Promise<Record<string, OrtTensor>>} run
 * @property {() => Promise<void>} [release]
 */
/**
 * @typedef {object} OrtTensor
 * @property {Float32Array} data
 * @property {readonly number[]} dims
 * @property {() => void} [dispose]
 */

/** Pinned onnxruntime-web build, used when nothing else provides one. */
export const ORT_VERSION = '1.31.1';
export const ORT_CDN_URL = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VERSION}/dist/ort.webgpu.min.mjs`;

const MODEL_CACHE = 'docaligner-models-v1';
const now = () => (typeof performance !== 'undefined' ? performance.now() : Date.now());

/**
 * @param {{ ort?: unknown, ortUrl?: string | URL }} options
 * @returns {Promise<Ort>}
 */
async function loadOrt({ ort, ortUrl }) {
  if (ort) return /** @type {Ort} */ (ort);
  if (ortUrl) return import(/* @vite-ignore */ /* webpackIgnore: true */ String(ortUrl));
  const globals = /** @type {{ ort?: Ort }} */ (/** @type {unknown} */ (globalThis));
  if (globals.ort?.InferenceSession) return globals.ort;
  try {
    // @ts-ignore: optional peer dependency, so its types may not be installed
    return await import('onnxruntime-web/webgpu');
  } catch (err) {
    throw new Error(
      'DocAligner could not load onnxruntime-web. Install it (npm i onnxruntime-web), '
      + 'map "onnxruntime-web/webgpu" in an import map, or pass { ortUrl } or { ort }. '
      + `(${err instanceof Error ? err.message : err})`,
    );
  }
}

/**
 * Fetch a model, reporting progress and keeping a copy in the Cache API.
 * @param {string | URL} url
 * @param {{ cache?: boolean, onProgress?: ProgressCallback }} [options]
 * @returns {Promise<Uint8Array>}
 */
async function fetchModel(url, { cache = true, onProgress } = {}) {
  const href = String(url);
  /** @type {Cache | null} */
  let store = null;
  if (cache && typeof caches !== 'undefined') {
    try {
      store = await caches.open(MODEL_CACHE);
      const hit = await store.match(href);
      if (hit) {
        const buf = new Uint8Array(await hit.arrayBuffer());
        onProgress?.({ loaded: buf.byteLength, total: buf.byteLength, cached: true });
        return buf;
      }
    } catch {
      store = null; // e.g. opaque origin, storage disabled
    }
  }
  const res = await fetch(href);
  if (!res.ok) throw new Error(`Failed to download model ${href}: HTTP ${res.status}`);
  const total = Number(res.headers.get('content-length')) || 0;
  let buf;
  if (res.body && onProgress) {
    const reader = res.body.getReader();
    /** @type {Uint8Array[]} */
    const chunks = [];
    let loaded = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      loaded += value.byteLength;
      onProgress({ loaded, total, cached: false });
    }
    buf = new Uint8Array(loaded);
    let o = 0;
    for (const c of chunks) { buf.set(c, o); o += c.byteLength; }
  } else {
    buf = new Uint8Array(await res.arrayBuffer());
    onProgress?.({ loaded: buf.byteLength, total: buf.byteLength, cached: false });
  }
  if (store) {
    store.put(href, new Response(buf, { headers: { 'content-type': 'application/octet-stream' } })).catch(() => {});
  }
  return buf;
}

/** @returns {string[]} */
function defaultExecutionProviders() {
  const hasWebGPU = typeof navigator !== 'undefined' && !!navigator.gpu;
  return hasWebGPU ? ['webgpu', 'wasm'] : ['wasm'];
}

/**
 * DocAligner document-corner detection, running fully in the browser with
 * onnxruntime-web (WebGPU or WebAssembly).
 *
 * @example
 *   const aligner = await DocAligner.create({ model: 'lcnet100' });
 *   const { corners, found } = await aligner.detect(fileOrImageOrVideo);
 *   if (found) canvasCtx.putImageData(await aligner.warp(fileOrImageOrVideo, corners), 0, 0);
 */
export class DocAligner {
  /**
   * Load a model and create its onnxruntime-web session.
   * @param {CreateOptions} [options] see CreateOptions in index.d.ts
   * @returns {Promise<DocAligner>}
   */
  static async create(options = {}) {
    const name = options.model ?? DEFAULT_MODEL;
    const spec = getModelSpec(name);
    const precision = options.precision ?? DEFAULT_PRECISION;
    if (!spec.files[precision]) throw new Error(`Unknown precision "${precision}" (use 'fp16' or 'fp32')`);
    const ort = await loadOrt(options);
    if (options.wasm) Object.assign(ort.env.wasm, options.wasm);

    let bytes = options.modelData;
    if (!bytes) {
      const base = options.modelBaseUrl ?? new URL('../models/', import.meta.url);
      const url = options.modelUrl ?? new URL(spec.files[precision], base);
      bytes = await fetchModel(url, { cache: options.cache ?? true, onProgress: options.onProgress });
    }
    if (bytes instanceof ArrayBuffer) bytes = new Uint8Array(bytes);

    const executionProviders = options.executionProviders ?? defaultExecutionProviders();
    const session = await ort.InferenceSession.create(bytes, {
      executionProviders,
      graphOptimizationLevel: 'all',
      ...options.sessionOptions,
    });
    // A model given by URL or bytes may not be one of ours: only trust `precision` if it was passed.
    const custom = options.modelData || options.modelUrl;
    const aligner = new DocAligner(ort, session, name, spec, custom ? (options.precision ?? 'custom') : precision,
      executionProviders, options);
    // One throwaway run so WebGPU compiles its shaders now, not on the first image.
    if (options.warmup ?? true) {
      const S = spec.inputSize;
      const out = await session.run({ [aligner._inputName]: new ort.Tensor('float32', new Float32Array(3 * S * S), [1, 3, S, S]) });
      for (const t of Object.values(out)) t.dispose?.();
    }
    return aligner;
  }

  /**
   * Use DocAligner.create() instead.
   * @param {Ort} ort
   * @param {OrtSession} session
   * @param {ModelName} name
   * @param {ModelSpec} spec
   * @param {Precision | 'custom'} precision
   * @param {string[]} executionProviders
   * @param {CreateOptions} options
   */
  constructor(ort, session, name, spec, precision, executionProviders, options) {
    this.ort = ort;
    this.session = session;
    this.model = name;
    this.spec = spec;
    this.precision = precision;
    this.executionProviders = executionProviders;
    this.postprocessMaxSide = options.postprocessMaxSide ?? Infinity;
    this._inputName = session.inputNames[0];
    this._input = new Float32Array(3 * spec.inputSize * spec.inputSize);
    /** @type {Promise<unknown>} */
    this._queue = Promise.resolve();
  }

  /**
   * Model type: 'heatmap' or 'point'.
   * @returns {ModelSpec['type']}
   */
  get type() {
    return this.spec.type;
  }

  /**
   * Detect the document corners in an image.
   *
   * @param {ImageSource} source Blob/File, URL, ImageData, {data,width,height}, ImageBitmap,
   *   <img>, <canvas>, OffscreenCanvas, <video>, VideoFrame
   * @param {DetectOptions} [opts]
   *   - centerCrop (default false): do_center_crop in the Python package
   *   - heatmapThreshold (default 0.3): heatmap models only
   *   - postprocessMaxSide: decode heatmaps on a grid of at most this many pixels per side.
   *     Default Infinity = same as Python (full image size). Set e.g. 1024 to speed up large
   *     photos; points then differ from Python by well under a pixel per 1000 px.
   * @returns {Promise<DetectionResult>}
   */
  async detect(source, opts = {}) {
    const t0 = now();
    const px = await toPixels(source);
    const decode = now() - t0;
    const result = await this.detectPixels(px.data, px.width, px.height, opts);
    result.timings.decode = decode;
    result.timings.total = now() - t0;
    return result;
  }

  /**
   * Same as detect(), on raw RGBA pixels (e.g. from getImageData).
   * @param {Uint8ClampedArray | Uint8Array} rgba width*height*4 bytes
   * @param {number} width
   * @param {number} height
   * @param {DetectOptions} [opts]
   * @returns {Promise<DetectionResult>}
   */
  detectPixels(rgba, width, height, opts = {}) {
    const run = this._queue.then(() => this._detect(rgba, width, height, opts));
    this._queue = run.catch(() => {});
    return run;
  }

  /**
   * @param {Uint8ClampedArray | Uint8Array} rgba
   * @param {number} width
   * @param {number} height
   * @param {DetectOptions} opts
   * @returns {Promise<DetectionResult>}
   */
  async _detect(rgba, width, height, opts) {
    const { ort, spec } = this;
    const S = spec.inputSize;
    const t0 = now();
    /** @type {CropBox} */
    const crop = opts.centerCrop
      ? centerCropBox(width, height)
      : { x: 0, y: 0, width, height, offsetX: 0, offsetY: 0 };

    const input = rgbaToTensor(rgba, width, height, crop, S, this._input);
    const t1 = now();
    const outputs = await this.session.run({ [this._inputName]: new ort.Tensor('float32', input, [1, 3, S, S]) });
    const t2 = now();

    /** @type {DecodedCorners} */
    let decoded;
    if (spec.type === 'heatmap') {
      const hm = outputs.heatmap ?? outputs[this.session.outputNames[0]];
      decoded = decodeHeatmaps(hm.data, hm.dims, crop.width, crop.height, {
        threshold: opts.heatmapThreshold ?? 0.3,
        maxSide: opts.postprocessMaxSide ?? this.postprocessMaxSide,
      });
    } else {
      decoded = decodePoints(outputs.points.data, outputs.has_obj.data[0], crop.width, crop.height);
    }
    for (const t of Object.values(outputs)) t.dispose?.();

    // Python adds center_crop_align, and the heatmap path casts to float32.
    /** @type {(v: number) => number} */
    const f = spec.type === 'heatmap' ? Math.fround : (v) => v;
    const corners = /** @type {DetectionResult['corners']} */ (
      decoded.points.map((p) => (p ? [f(p[0] + crop.offsetX), f(p[1] + crop.offsetY)] : null)));
    const t3 = now();
    return {
      corners,
      polygon: corners.filter((c) => c !== null),
      found: corners.every(Boolean),
      scores: /** @type {DetectionResult['scores']} */ (decoded.scores),
      width,
      height,
      model: this.model,
      precision: this.precision,
      timings: { decode: 0, preprocess: t1 - t0, inference: t2 - t1, postprocess: t3 - t2, total: t3 - t0 },
    };
  }

  /**
   * Perspective-correct the document. `corners` defaults to a fresh detect().
   * @param {ImageSource} source
   * @param {readonly Point[]} [corners] TL, TR, BR, BL
   * @param {WarpOptions} [opts] output width/height/maxSide, plus detect() options
   * @returns {Promise<ImageData>} the flattened document
   */
  async warp(source, corners, opts = {}) {
    const px = await toPixels(source);
    if (!corners) {
      const r = await this.detectPixels(px.data, px.width, px.height, opts);
      if (!r.found) throw new Error('No document found');
      corners = /** @type {Point[]} */ (r.corners);
    }
    return warpQuad(px, corners, opts);
  }

  /**
   * Free the ONNX session (and its GPU buffers).
   * @returns {Promise<void>}
   */
  async dispose() {
    await this._queue;
    await this.session.release?.();
  }
}

export { CORNER_NAMES };
