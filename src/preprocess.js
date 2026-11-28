/**
 * Preprocessing, ported from docaligner/heatmap_reg/infer.py `preprocess()`:
 *
 *   img = cb.centercrop(img)            # optional
 *   img = cb.imresize(img, (256, 256))  # cv2.resize, INTER_LINEAR
 *   img = np.transpose(img, (2, 0, 1)).astype('float32')[None] / 255.
 *
 * on a BGR image. The resize reproduces OpenCV's 8-bit INTER_LINEAR
 * arithmetic (11-bit fixed-point coefficients, SIMD vertical pass), so the
 * tensor is bit-identical to the one the Python package feeds the model.
 * Note that cv2 INTER_LINEAR does not low-pass filter when downscaling; the
 * models were trained that way, so we keep it.
 */

/** @import { CropBox, Region } from './index.js' */

/**
 * @typedef {object} LinearCoefficients
 * @property {Int32Array} i0   first source index per destination pixel
 * @property {Int32Array} i1   second source index
 * @property {Float32Array} a0 float32 weight of i0
 * @property {Float32Array} a1 float32 weight of i1
 * @property {Int32Array} ia0  11-bit fixed-point weight of i0
 * @property {Int32Array} ia1  11-bit fixed-point weight of i1
 */

const COEF_BITS = 11;
const COEF_SCALE = 1 << COEF_BITS; // 2048

/**
 * cvRound: round half to even.
 * @param {number} v
 * @returns {number}
 */
function roundHalfEven(v) {
  const r = Math.round(v);
  return (r - v === 0.5 && (r & 1) === 1) ? r - 1 : r;
}

/**
 * OpenCV's INTER_LINEAR source index and coefficients for one axis.
 * Returns { i0, i1, a0, a1 } where a0/a1 are float32 weights and the
 * fixed-point weights are in ia0/ia1.
 * @param {number} srcLen
 * @param {number} dstLen
 * @returns {LinearCoefficients}
 */
export function linearCoefficients(srcLen, dstLen) {
  const scale = srcLen / dstLen;
  const i0 = new Int32Array(dstLen);
  const i1 = new Int32Array(dstLen);
  const a0 = new Float32Array(dstLen);
  const a1 = new Float32Array(dstLen);
  const ia0 = new Int32Array(dstLen);
  const ia1 = new Int32Array(dstLen);
  for (let d = 0; d < dstLen; d++) {
    let f = Math.fround((d + 0.5) * scale - 0.5);
    let s = Math.floor(f);
    f = Math.fround(f - s);
    if (s < 0) { s = 0; f = 0; }
    if (s >= srcLen - 1) { s = srcLen - 1; f = 0; }
    i0[d] = s;
    i1[d] = Math.min(s + 1, srcLen - 1);
    const c0 = Math.fround(1 - f);
    a0[d] = c0;
    a1[d] = f;
    ia0[d] = roundHalfEven(c0 * COEF_SCALE);
    ia1[d] = roundHalfEven(f * COEF_SCALE);
  }
  return { i0, i1, a0, a1, ia0, ia1 };
}

/**
 * The square crop used by `cb.centercrop` (Box.square() then int truncation),
 * plus the offset DocAligner adds back to the detected points.
 * @param {number} width
 * @param {number} height
 * @returns {CropBox}
 */
export function centerCropBox(width, height) {
  const side = Math.min(width, height);
  const x = Math.trunc(width / 2 - side / 2);
  const y = Math.trunc(height / 2 - side / 2);
  // center_crop_align in infer.py uses integer division.
  const offsetX = width > height ? Math.floor((width - height) / 2) : 0;
  const offsetY = height > width ? Math.floor((height - width) / 2) : 0;
  return { x, y, width: side, height: side, offsetX, offsetY };
}

/**
 * Build the model input from RGBA pixels.
 *
 * @param {Uint8ClampedArray|Uint8Array} rgba  width*height*4 bytes
 * @param {number} width
 * @param {number} height
 * @param {Region | null} [region] sub-rectangle to use (center crop)
 * @param {number} [size=256]
 * @param {Float32Array} [out] optional output buffer of 3*size*size
 * @returns {Float32Array} CHW tensor in BGR order, values in [0, 1]
 */
export function rgbaToTensor(rgba, width, height, region, size = 256, out) {
  const rx = region ? region.x : 0;
  const ry = region ? region.y : 0;
  const rw = region ? region.width : width;
  const rh = region ? region.height : height;
  const plane = size * size;
  const tensor = out ?? new Float32Array(3 * plane);
  const cx = linearCoefficients(rw, size);
  const cy = linearCoefficients(rh, size);

  // Horizontal pass for one source row -> Int32 [size * 3] in BGR order.
  /** @type {Map<number, Int32Array>} */
  const rowCache = new Map();
  /** @param {number} sy */
  const hrow = (sy) => {
    let row = rowCache.get(sy);
    if (row) return row;
    row = new Int32Array(size * 3);
    const base = ((ry + sy) * width + rx) * 4;
    for (let dx = 0; dx < size; dx++) {
      const p0 = base + cx.i0[dx] * 4;
      const p1 = base + cx.i1[dx] * 4;
      const w0 = cx.ia0[dx];
      const w1 = cx.ia1[dx];
      const o = dx * 3;
      row[o] = rgba[p0 + 2] * w0 + rgba[p1 + 2] * w1;     // B
      row[o + 1] = rgba[p0 + 1] * w0 + rgba[p1 + 1] * w1; // G
      row[o + 2] = rgba[p0] * w0 + rgba[p1] * w1;         // R
    }
    rowCache.set(sy, row);
    if (rowCache.size > 4) rowCache.delete(/** @type {number} */ (rowCache.keys().next().value));
    return row;
  };

  for (let dy = 0; dy < size; dy++) {
    const r0 = hrow(cy.i0[dy]);
    const r1 = hrow(cy.i1[dy]);
    const b0 = cy.ia0[dy];
    const b1 = cy.ia1[dy];
    const rowOff = dy * size;
    for (let dx = 0; dx < size; dx++) {
      const o = dx * 3;
      for (let c = 0; c < 3; c++) {
        // OpenCV VResizeLinearVec_32s8u: ((S0>>4)*b0 >> 16) + ((S1>>4)*b1 >> 16), then (+2) >> 2.
        let v = ((((r0[o + c] >> 4) * b0) >> 16) + (((r1[o + c] >> 4) * b1) >> 16) + 2) >> 2;
        if (v > 255) v = 255; else if (v < 0) v = 0;
        tensor[c * plane + rowOff + dx] = v / 255;
      }
    }
  }
  return tensor;
}
