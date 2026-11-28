/**
 * Perspective correction ("flatten the document") from four corners.
 * Pure JS, no OpenCV: a homography plus bilinear inverse mapping.
 */

/** @import { Point, RGBAImage } from './index.js' */

/**
 * Solve A x = b (n x n, Gaussian elimination with partial pivoting).
 * @param {number[][]} A
 * @param {number[]} b
 * @returns {number[]}
 */
function solve(A, b) {
  const n = b.length;
  const M = A.map((row, i) => [...row, b[i]]);
  for (let c = 0; c < n; c++) {
    let p = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
    if (Math.abs(M[p][c]) < 1e-12) throw new Error('Degenerate quadrilateral');
    [M[c], M[p]] = [M[p], M[c]];
    for (let r = 0; r < n; r++) {
      if (r === c) continue;
      const f = M[r][c] / M[c][c];
      for (let k = c; k <= n; k++) M[r][k] -= f * M[c][k];
    }
  }
  return M.map((row, i) => row[n] / row[i]);
}

/**
 * 3x3 homography (row-major, 9 numbers) mapping the 4 `src` points onto the
 * 4 `dst` points, like cv2.getPerspectiveTransform.
 * @param {readonly Point[]} src
 * @param {readonly Point[]} dst
 * @returns {number[]}
 */
export function perspectiveTransform(src, dst) {
  /** @type {number[][]} */
  const A = [];
  /** @type {number[]} */
  const b = [];
  for (let i = 0; i < 4; i++) {
    const [x, y] = src[i];
    const [u, v] = dst[i];
    A.push([x, y, 1, 0, 0, 0, -x * u, -y * u]); b.push(u);
    A.push([0, 0, 0, x, y, 1, -x * v, -y * v]); b.push(v);
  }
  return [...solve(A, b), 1];
}

/**
 * @param {Point} a
 * @param {Point} b
 */
const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);

/**
 * Output size for a quad: the longer of each pair of opposite edges.
 * @param {readonly Point[]} corners TL, TR, BR, BL
 * @returns {{ width: number, height: number }}
 */
export function quadSize(corners) {
  const [tl, tr, br, bl] = corners;
  return {
    width: Math.max(1, Math.round(Math.max(dist(tl, tr), dist(bl, br)))),
    height: Math.max(1, Math.round(Math.max(dist(tl, bl), dist(tr, br)))),
  };
}

/**
 * Warp the quadrilateral `corners` (TL, TR, BR, BL) of an RGBA image to an
 * upright rectangle.
 *
 * @param {RGBAImage} image
 * @param {readonly Point[]} corners TL, TR, BR, BL
 * @param {object} [opts]
 * @param {number} [opts.width]   output width  (default: from the quad)
 * @param {number} [opts.height]  output height (default: from the quad)
 * @param {number} [opts.maxSide] cap the longest output side
 * @returns {ImageData} the flattened document. Where ImageData does not exist
 *   (e.g. Node), a plain `{data, width, height}` object with the same fields.
 */
export function warpQuad(image, corners, opts = {}) {
  if (!corners || corners.length !== 4 || corners.some((c) => !c)) {
    throw new Error('warpQuad needs 4 corners (TL, TR, BR, BL)');
  }
  let { width, height } = opts;
  if (!width || !height) {
    const s = quadSize(corners);
    width = width || s.width;
    height = height || s.height;
  }
  if (opts.maxSide && Math.max(width, height) > opts.maxSide) {
    const k = opts.maxSide / Math.max(width, height);
    width = Math.max(1, Math.round(width * k));
    height = Math.max(1, Math.round(height * k));
  }

  // Map output pixel -> source pixel.
  const H = perspectiveTransform(
    [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
    corners,
  );
  const { data: src, width: sw, height: sh } = image;
  const out = new Uint8ClampedArray(width * height * 4);
  const maxX = sw - 1, maxY = sh - 1;
  let o = 0;
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++, o += 4) {
      const w = H[6] * x + H[7] * y + H[8];
      let fx = (H[0] * x + H[1] * y + H[2]) / w;
      let fy = (H[3] * x + H[4] * y + H[5]) / w;
      if (fx < 0) fx = 0; else if (fx > maxX) fx = maxX;
      if (fy < 0) fy = 0; else if (fy > maxY) fy = maxY;
      const x0 = fx | 0, y0 = fy | 0;
      const x1 = x0 < maxX ? x0 + 1 : x0, y1 = y0 < maxY ? y0 + 1 : y0;
      const ax = fx - x0, ay = fy - y0;
      const p00 = (y0 * sw + x0) * 4, p01 = (y0 * sw + x1) * 4;
      const p10 = (y1 * sw + x0) * 4, p11 = (y1 * sw + x1) * 4;
      for (let c = 0; c < 3; c++) {
        const top = src[p00 + c] + (src[p01 + c] - src[p00 + c]) * ax;
        const bot = src[p10 + c] + (src[p11 + c] - src[p10 + c]) * ax;
        out[o + c] = top + (bot - top) * ay + 0.5;
      }
      out[o + 3] = 255;
    }
  }
  return typeof ImageData !== 'undefined'
    ? new ImageData(out, width, height)
    : /** @type {ImageData} */ (/** @type {unknown} */ ({ data: out, width, height }));
}
