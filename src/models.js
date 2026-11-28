/**
 * The DocAligner ONNX models, as configured in the `docaligner-docsaid`
 * Python package (docaligner/heatmap_reg/infer.py, docaligner/point_reg/infer.py).
 *
 * All models take a 1x3x256x256 float32 tensor named `img`: BGR channel
 * order, values in [0, 1], no mean/std normalisation.
 *
 * - heatmap models output `heatmap` [1, 4, 128, 128] (sigmoid), one channel
 *   per corner in the order top-left, top-right, bottom-right, bottom-left.
 * - the point model outputs `points` [1, 8] (normalised x, y per corner, same
 *   order) and `has_obj` [1, 1].
 *
 * Each model comes in two files:
 * - fp32: the original file from the authors (results identical to Python).
 * - fp16: made by tools/convert_fp16.py. Weights are stored as float16 and cast
 *   back to float32 when the model loads, so it computes in float32 on every
 *   backend at the same speed. Half the download; corners move by at most
 *   ~0.25 px for the heatmap models.
 */

/** @import { ModelName, ModelSpec, Precision } from './index.js' */

/** @type {Readonly<Record<ModelName, ModelSpec>>} */
export const MODELS = Object.freeze({
  lcnet100: Object.freeze({
    type: 'heatmap',
    files: Object.freeze({ fp32: 'lcnet100_h_e_bifpn_256_fp32.onnx', fp16: 'lcnet100_h_e_bifpn_256_fp16.onnx' }),
    bytes: Object.freeze({ fp32: 4767987, fp16: 2447425 }),
    googleDriveId: '1IlbLPkCv-TdaBLOPh_4J97P1_KHYYJ7a',
    inputSize: 256,
    params: '1.2M',
  }),
  fastvit_t8: Object.freeze({
    type: 'heatmap',
    files: Object.freeze({ fp32: 'fastvit_t8_h_e_bifpn_256_fp32.onnx', fp16: 'fastvit_t8_h_e_bifpn_256_fp16.onnx' }),
    bytes: Object.freeze({ fp32: 13167814, fp16: 6667901 }),
    googleDriveId: '1W88oOkHjMza6xXbDxrG8k_C-Tf2aYKJ4',
    inputSize: 256,
    params: '3.3M',
  }),
  fastvit_sa24: Object.freeze({
    type: 'heatmap',
    files: Object.freeze({ fp32: 'fastvit_sa24_h_e_bifpn_256_fp32.onnx', fp16: 'fastvit_sa24_h_e_bifpn_256_fp16.onnx' }),
    bytes: Object.freeze({ fp32: 83084930, fp16: 41734325 }),
    googleDriveId: '14vUH77v6yGg7zFctUgcT6BzV5Iisg4Dl',
    inputSize: 256,
    params: '20.8M',
  }),
  lcnet050: Object.freeze({
    type: 'point',
    files: Object.freeze({
      fp32: 'lcnet050_p_multi_decoder_l3_d64_256_fp32.onnx',
      fp16: 'lcnet050_p_multi_decoder_l3_d64_256_fp16.onnx',
    }),
    bytes: Object.freeze({ fp32: 4911217, fp16: 2770701 }),
    googleDriveId: '1J7cRuupeEIudYrH_CCSV9WvFfu9JM_qU',
    inputSize: 256,
    params: '1.1M',
  }),
});

/**
 * Default model for the browser. The Python package defaults to fastvit_sa24
 * (83 MB); lcnet100 (2.4 MB as fp16) has similar accuracy, which suits a page
 * that has to download the model first.
 * @type {ModelName}
 */
export const DEFAULT_MODEL = 'lcnet100';

/**
 * Default weight file: fp16 (half the download, float32 compute).
 * @type {Precision}
 */
export const DEFAULT_PRECISION = 'fp16';

/** Corner names, in the order the models emit them. */
export const CORNER_NAMES = Object.freeze(/** @type {const} */ (['topLeft', 'topRight', 'bottomRight', 'bottomLeft']));

/**
 * The registry entry for a model; throws for an unknown name.
 * @param {ModelName} name
 * @returns {ModelSpec}
 */
export function getModelSpec(name) {
  const spec = MODELS[name];
  if (!spec) {
    throw new Error(`Unknown DocAligner model "${name}". Valid models: ${Object.keys(MODELS).join(', ')}`);
  }
  return spec;
}
