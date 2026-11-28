import { ORT_CDN_URL } from './docaligner.js';
import { isBlob, isRGBAImage } from './image.js';

/**
 * @import {
 *   CreateOptions, DetectOptions, DetectionResult, ImageSource, Point, ProgressCallback,
 *   RGBAImage, WarpOptions, WorkerCreateOptions,
 * } from './index.js'
 */

/**
 * An image as it is posted to the worker.
 * @typedef {string | Blob | RGBAImage | ImageBitmap} MessageImage
 */
/**
 * Messages from DocAlignerWorker to the worker.
 * @typedef {{ id: number } & (
 *   | { type: 'init', payload: Omit<CreateOptions, 'ort' | 'onProgress'> }
 *   | { type: 'detect', payload: { image: MessageImage, options?: DetectOptions } }
 *   | { type: 'warp', payload: { image: MessageImage, corners?: readonly Point[], options?: WarpOptions } }
 *   | { type: 'dispose', payload?: undefined }
 * )} WorkerRequest
 */
/**
 * Messages from the worker: a result, an error, or download progress (several per init).
 * @typedef {{ id: number, result?: unknown, error?: string, progress?: Parameters<ProgressCallback>[0] }} WorkerResponse
 */
/**
 * @typedef {object} PendingCall
 * @property {(value: any) => void} resolve
 * @property {(error: Error) => void} reject
 * @property {ProgressCallback} [onProgress]
 */

/**
 * Where the worker should import onnxruntime-web from. Workers do not see the
 * page's import map, so resolve the specifier here, on the page.
 * @returns {string}
 */
function resolveOrtUrl() {
  try {
    return import.meta.resolve('onnxruntime-web/webgpu');
  } catch {
    return ORT_CDN_URL;
  }
}

/** @param {string | URL} u */
const absolute = (u) => new URL(String(u), globalThis.location?.href).href;

/**
 * Convert an image source to something that can be posted to the worker.
 * @param {ImageSource} source
 * @returns {Promise<{ image: MessageImage, transfer: Transferable[] }>}
 */
async function toMessageImage(source) {
  if (typeof source === 'string' || source instanceof URL) return { image: absolute(source), transfer: [] };
  if (isBlob(source)) return { image: source, transfer: [] };
  if (isRGBAImage(source)) {
    return { image: { data: source.data, width: source.width, height: source.height }, transfer: [] };
  }
  // <img>, <canvas>, <video>, VideoFrame, ImageBitmap, OffscreenCanvas: copy
  // into a new ImageBitmap (the caller keeps its own) and transfer that.
  const bitmap = await createImageBitmap(source);
  return { image: bitmap, transfer: [bitmap] };
}

/**
 * DocAligner running in a Web Worker, so inference never blocks the page.
 * Same options and results as DocAligner (except `ort`, which cannot cross
 * threads: use `ortUrl`).
 *
 * @example
 *   const aligner = await DocAlignerWorker.create({ model: 'lcnet100' });
 *   const result = await aligner.detect(videoElement);
 */
export class DocAlignerWorker {
  /**
   * Start the worker and load the model in it.
   * @param {WorkerCreateOptions & { ort?: unknown }} [options] see WorkerCreateOptions in index.d.ts
   * @returns {Promise<DocAlignerWorker>}
   */
  static async create(options = {}) {
    const { workerUrl, onProgress, ort, ...rest } = options;
    if (ort) throw new Error('DocAlignerWorker: pass ortUrl instead of an ort namespace');
    const worker = new Worker(workerUrl ?? new URL('./worker.js', import.meta.url), { type: 'module' });
    const client = new DocAlignerWorker(worker);
    const init = { ...rest, ortUrl: absolute(rest.ortUrl ?? resolveOrtUrl()) };
    if (init.modelUrl) init.modelUrl = absolute(init.modelUrl);
    if (init.modelBaseUrl) init.modelBaseUrl = absolute(init.modelBaseUrl);
    try {
      Object.assign(client, await client._call('init', init, [], onProgress));
    } catch (err) {
      worker.terminate();
      throw err;
    }
    return client;
  }

  /**
   * Use DocAlignerWorker.create() instead.
   * @param {Worker} worker
   */
  constructor(worker) {
    this.worker = worker;
    this._next = 1;
    /** @type {Map<number, PendingCall>} */
    this._pending = new Map();
    worker.onmessage = (e) => {
      const data = /** @type {WorkerResponse} */ (e.data);
      const p = this._pending.get(data.id);
      if (!p) return;
      if (data.progress) { p.onProgress?.(data.progress); return; }
      this._pending.delete(data.id);
      if (data.error) p.reject(new Error(data.error));
      else p.resolve(data.result);
    };
    worker.onerror = (e) => {
      const err = new Error(`DocAligner worker failed: ${e.message || 'could not load worker module'}`);
      for (const p of this._pending.values()) p.reject(err);
      this._pending.clear();
    };
  }

  /**
   * Send one request and wait for its reply.
   * @template {WorkerRequest['type']} T
   * @param {T} type
   * @param {Extract<WorkerRequest, { type: T }>['payload']} [payload]
   * @param {Transferable[]} [transfer]
   * @param {ProgressCallback} [onProgress]
   * @returns {Promise<any>}
   */
  _call(type, payload, transfer = [], onProgress) {
    return new Promise((resolve, reject) => {
      const id = this._next++;
      this._pending.set(id, { resolve, reject, onProgress });
      this.worker.postMessage({ id, type, payload }, transfer);
    });
  }

  /**
   * Detect the document corners; see DocAligner.detect().
   * @param {ImageSource} source
   * @param {DetectOptions} [options]
   * @returns {Promise<DetectionResult>}
   */
  async detect(source, options = {}) {
    const { image, transfer } = await toMessageImage(source);
    return this._call('detect', { image, options }, transfer);
  }

  /**
   * Flatten the document; see DocAligner.warp().
   * @param {ImageSource} source
   * @param {readonly Point[]} [corners] TL, TR, BR, BL; default: detect them
   * @param {WarpOptions} [options]
   * @returns {Promise<ImageData>}
   */
  async warp(source, corners, options = {}) {
    const { image, transfer } = await toMessageImage(source);
    return this._call('warp', { image, corners, options }, transfer);
  }

  /**
   * Free the model and stop the worker.
   * @returns {Promise<void>}
   */
  async dispose() {
    try {
      await this._call('dispose');
    } finally {
      this.worker.terminate();
    }
  }
}
