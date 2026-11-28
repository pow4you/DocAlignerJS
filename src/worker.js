/**
 * Module worker hosting a DocAligner instance. Start it through
 * DocAlignerWorker (worker-client.js) rather than directly.
 */
import { DocAligner } from './docaligner.js';

/** @import { WorkerRequest, WorkerResponse } from './worker-client.js' */

/**
 * The worker global scope. The library is type-checked against the DOM lib,
 * which has no DedicatedWorkerGlobalScope, so describe the two members used.
 * @type {{
 *   onmessage: ((e: MessageEvent<WorkerRequest>) => void) | null,
 *   postMessage(message: WorkerResponse, transfer?: Transferable[]): void,
 * }}
 */
const scope = /** @type {any} */ (self);

/** @type {DocAligner | null} */
let aligner = null;

/** @returns {DocAligner} */
function current() {
  if (!aligner) throw new Error('DocAligner worker is not initialised');
  return aligner;
}

/**
 * Free a bitmap the page transferred to us.
 * @param {unknown} image
 */
function release(image) {
  if (typeof ImageBitmap !== 'undefined' && image instanceof ImageBitmap) image.close();
}

scope.onmessage = async ({ data: msg }) => {
  const { id, type, payload } = msg;
  /**
   * @param {unknown} result
   * @param {Transferable[]} [transfer]
   */
  const reply = (result, transfer = []) => scope.postMessage({ id, result }, transfer);
  try {
    switch (type) {
      case 'init': {
        if (aligner) await aligner.dispose();
        aligner = await DocAligner.create({
          ...payload,
          onProgress: (progress) => scope.postMessage({ id, progress }),
        });
        reply({
          model: aligner.model,
          type: aligner.type,
          precision: aligner.precision,
          executionProviders: aligner.executionProviders,
        });
        break;
      }
      case 'detect': {
        const { image, options } = payload;
        try {
          reply(await current().detect(image, options));
        } finally {
          release(image);
        }
        break;
      }
      case 'warp': {
        const { image, corners, options } = payload;
        try {
          const out = await current().warp(image, corners, options);
          reply(out, [out.data.buffer]);
        } finally {
          release(image);
        }
        break;
      }
      case 'dispose': {
        await aligner?.dispose();
        aligner = null;
        reply(true);
        break;
      }
      default:
        throw new Error(`Unknown message type ${type}`);
    }
  } catch (err) {
    scope.postMessage({ id, error: err instanceof Error ? err.message : String(err) });
  }
};
