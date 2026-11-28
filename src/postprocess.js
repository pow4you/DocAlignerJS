/**
 * Postprocessing, ported from docaligner/heatmap_reg/infer.py `postprocess()`
 * and docaligner/point_reg/infer.py `postprocess()`.
 *
 * Heatmap decoding, per corner channel:
 *   pred = cv2.resize(pred, (W, H), INTER_LINEAR)     # to the (cropped) image size
 *   pred[pred < 0.3] = 0
 *   pred = np.uint8(pred * 255)
 *   mask = cv2.threshold(pred, 0, 255, THRESH_BINARY + THRESH_OTSU)
 *   contours = cv2.findContours(mask, RETR_EXTERNAL, CHAIN_APPROX_SIMPLE)
 *   keep contours with >= 3 vertices, take the one(s) with the largest area
 *   point = centroid from the contour's polygon moments
 *
 * Everything below is a direct port of the OpenCV routines involved
 * (getThreshVal_Otsu_8u, cvFindNextContour/icvFetchContour, contourMoments).
 */

import { linearCoefficients } from './preprocess.js';

/** @import { DecodedCorners, Point } from './index.js' */

/**
 * Polygon moments of a contour.
 * @typedef {{ m00: number, m10: number, m01: number }} Moments
 */

const FLT_EPSILON = 1.1920928955078125e-7;

/**
 * OpenCV getThreshVal_Otsu_8u on a 256-bin histogram.
 * @param {ArrayLike<number>} hist 256 bin counts
 * @param {number} total number of pixels counted
 * @returns {number} the threshold (0..255)
 */
export function otsuThreshold(hist, total) {
  const scale = 1 / total;
  let mu = 0;
  for (let i = 0; i < 256; i++) mu += i * hist[i];
  mu *= scale;
  let mu1 = 0, q1 = 0, maxSigma = 0, maxVal = 0;
  for (let i = 0; i < 256; i++) {
    const pi = hist[i] * scale;
    mu1 *= q1;
    q1 += pi;
    const q2 = 1 - q1;
    if (Math.min(q1, q2) < FLT_EPSILON || Math.max(q1, q2) > 1 - FLT_EPSILON) continue;
    mu1 = (mu1 + i * pi) / q1;
    const mu2 = (mu - q1 * mu1) / q2;
    const sigma = q1 * q2 * (mu1 - mu2) * (mu1 - mu2);
    if (sigma > maxSigma) { maxSigma = sigma; maxVal = i; }
  }
  return maxVal;
}

// Chain-code directions: 0 = right, then counter-clockwise (y points down).
const CODE_DX = [1, 1, 0, -1, -1, -1, 0, 1];
const CODE_DY = [0, -1, -1, -1, 0, 1, 1, 1];
const NBD = 2;
const NBD_RIGHT = NBD | -128; // -126: OpenCV's "right bound" mark

/**
 * cv2.findContours(mask, RETR_EXTERNAL, CHAIN_APPROX_SIMPLE).
 *
 * @param {Int8Array} img padded image of (w+2)*(h+2) with values 0/1 and a
 *   zero 1-pixel border; it is modified in place (border marks), like OpenCV's copy.
 * @param {number} w unpadded width
 * @param {number} h unpadded height
 * @param {{ x0: number, x1: number, y0: number, y1: number }} [box] only scan this window
 *   (unpadded, inclusive); everything outside it must be 0
 * @returns {Int32Array[]} contours as flat [x0, y0, x1, y1, ...] in unpadded coordinates
 */
export function findExternalContours(img, w, h, box) {
  const W = w + 2;
  const H = h + 2;
  const deltas = new Int32Array(16);
  const base = [1, -W + 1, -W, -W - 1, -1, W - 1, W, W + 1];
  for (let k = 0; k < 16; k++) deltas[k] = base[k & 7];
  /** @type {Int32Array[]} */
  const contours = [];
  // Optional scan window (unpadded, inclusive). Everything outside it must be
  // 0; the scan state at the window edge is then the same as at the row start.
  const xStart = box ? box.x0 + 1 : 1;
  const xEnd = box ? box.x1 + 2 : W - 1;
  const yStart = box ? box.y0 + 1 : 1;
  const yEnd = box ? box.y1 + 2 : H - 1;

  for (let y = yStart; y < yEnd; y++) {
    const row = y * W;
    let lnbd = 0;
    let prev = 0;
    let x = xStart;
    for (; x < xEnd; x++) {
      let p = img[row + x];
      while (p === prev) {
        x++;
        if (x >= xEnd) break;
        p = img[row + x];
      }
      if (x >= xEnd) break;
      // Outer border starts where 0 -> 1. Holes (>=1 -> 0) and contours
      // nested inside another border are skipped in RETR_EXTERNAL mode.
      if (prev === 0 && p === 1 && !(img[row + lnbd] > 0)) {
        contours.push(fetchContour(img, deltas, row + x, x - 1, y - 1));
        p = img[row + x];
      }
      prev = p;
      if (prev & -2) lnbd = x;
    }
  }
  return contours;
}

/**
 * icvFetchContour for an outer border, CHAIN_APPROX_SIMPLE.
 * @param {Int8Array} img padded image (see findExternalContours)
 * @param {Int32Array} deltas index offsets of the 8 neighbours, repeated twice
 * @param {number} i0 padded index of the start pixel
 * @param {number} x0 start x, unpadded
 * @param {number} y0 start y, unpadded
 * @returns {Int32Array} flat [x0, y0, x1, y1, ...]
 */
function fetchContour(img, deltas, i0, x0, y0) {
  /** @type {number[]} */
  const pts = [];
  let ptx = x0, pty = y0;
  let s = 4;
  let sEnd = 4;
  let i1;
  do {
    s = (s - 1) & 7;
    i1 = i0 + deltas[s];
  } while (img[i1] === 0 && s !== sEnd);

  if (s === sEnd) {
    // Isolated pixel.
    img[i0] = NBD_RIGHT;
    pts.push(ptx, pty);
    return Int32Array.from(pts);
  }

  let i3 = i0;
  let prevS = s ^ 4;
  for (;;) {
    sEnd = s;
    let i4 = 0;
    while (s < 15) {
      i4 = i3 + deltas[++s];
      if (img[i4] !== 0) break;
    }
    s &= 7;
    if (((s - 1) >>> 0) < sEnd) img[i3] = NBD_RIGHT;
    else if (img[i3] === 1) img[i3] = NBD;
    if (s !== prevS) {
      pts.push(ptx, pty);
      prevS = s;
    }
    ptx += CODE_DX[s];
    pty += CODE_DY[s];
    if (i4 === i0 && i3 === i1) break;
    i3 = i4;
    s = (s + 4) & 7;
  }
  return Int32Array.from(pts);
}

/**
 * OpenCV contourMoments (only m00, m10, m01 are needed).
 * @param {ArrayLike<number>} c flat [x0, y0, x1, y1, ...]
 * @returns {Moments}
 */
export function contourMoments(c) {
  const n = c.length >> 1;
  if (n === 0) return { m00: 0, m10: 0, m01: 0 };
  let xp = c[2 * n - 2], yp = c[2 * n - 1];
  let a00 = 0, a10 = 0, a01 = 0;
  for (let i = 0; i < n; i++) {
    const xi = c[2 * i], yi = c[2 * i + 1];
    const dxy = xp * yi - xi * yp;
    a00 += dxy;
    a10 += dxy * (xp + xi);
    a01 += dxy * (yp + yi);
    xp = xi; yp = yi;
  }
  if (!(Math.abs(a00) > FLT_EPSILON)) return { m00: 0, m10: 0, m01: 0 };
  // Same constants as OpenCV (it multiplies by +-1/6 rather than dividing).
  const db12 = a00 > 0 ? 0.5 : -0.5;
  const db16 = a00 > 0 ? 1 / 6 : -1 / 6;
  return { m00: a00 * db12, m10: a10 * db16, m01: a01 * db16 };
}

/**
 * `_get_point_with_max_area` from infer.py: the centroid of the largest
 * contour. Like the original, ties for the largest area yield no point.
 * @param {ArrayLike<number>[]} contours flat point lists
 * @returns {Point | null}
 */
export function pointFromContours(contours) {
  /** @type {Moments[]} */
  const polys = [];
  for (const c of contours) {
    const n = c.length >> 1;
    if (n >= 3) polys.push(contourMoments(c)); // from_image drops n <= 1, drop_empty drops n < 3
  }
  if (polys.length === 0) return null;
  let maxArea = -Infinity;
  for (const m of polys) if (m.m00 > maxArea) maxArea = m.m00;
  const best = polys.filter((m) => m.m00 === maxArea);
  if (best.length !== 1) return null;
  const m = best[0];
  return [m.m10 / (m.m00 + 1e-5), m.m01 / (m.m00 + 1e-5)];
}

/**
 * Decode a [1, C, hh, hw] heatmap into corner points in a (outW x outH) image.
 *
 * @param {Float32Array} heatmap
 * @param {readonly number[]} dims tensor dims [1, C, hh, hw]
 * @param {number} outW width of the (cropped) image the points refer to
 * @param {number} outH height of the (cropped) image
 * @param {object} [opts]
 * @param {number} [opts.threshold=0.3] heatmap_threshold in infer.py
 * @param {number} [opts.maxSide=Infinity] decode on a grid whose longest side is
 *   at most this many pixels and scale the points back. Infinity matches the
 *   Python package exactly; a smaller value is faster for large photos.
 * @returns {DecodedCorners} one entry per corner (first 4 channels)
 */
export function decodeHeatmaps(heatmap, dims, outW, outH, opts = {}) {
  const threshold = opts.threshold ?? 0.3;
  const maxSide = opts.maxSide ?? Infinity;
  const [, C, hh, hw] = dims;
  const channels = Math.min(C, 4);

  let gw = outW, gh = outH;
  const longest = Math.max(outW, outH);
  if (longest > maxSide) {
    const k = maxSide / longest;
    gw = Math.max(1, Math.round(outW * k));
    gh = Math.max(1, Math.round(outH * k));
  }
  const sx = outW / gw, sy = outH / gh;
  const scaled = gw !== outW || gh !== outH;

  const cx = linearCoefficients(hw, gw);
  const cy = linearCoefficients(hh, gh);
  const u8 = new Uint8Array(gw * gh);
  const padded = new Int8Array((gw + 2) * (gh + 2));
  const rowBuf = new Float32Array(hh * gw);
  const hist = new Int32Array(256);
  const thr = Math.fround(threshold);

  // An upsampled pixel is a convex combination of <= 4 heatmap pixels, so it
  // can only reach the threshold near heatmap pixels that do (the tiny margin
  // covers float32 rounding). Only that window is upsampled and scanned; the
  // rest is 0 after thresholding, exactly as in the full-size computation.
  const lo = thr * (1 - 1e-5);
  const W = gw + 2;
  /** @type {(Point | null)[]} */
  const points = [];
  /** @type {number[]} */
  const scores = [];
  for (let c = 0; c < channels; c++) {
    const src = heatmap.subarray(c * hh * hw, (c + 1) * hh * hw);
    let peak = 0;
    let sx0 = hw, sx1 = -1, sy0 = hh, sy1 = -1;
    for (let y = 0; y < hh; y++) {
      for (let x = 0, i = y * hw; x < hw; x++, i++) {
        const v = src[i];
        if (v > peak) peak = v;
        if (v >= lo) {
          if (x < sx0) sx0 = x;
          if (x > sx1) sx1 = x;
          if (y < sy0) sy0 = y;
          if (y > sy1) sy1 = y;
        }
      }
    }
    scores.push(peak);
    if (sx1 < 0) { points.push(null); continue; } // nothing above threshold

    // Output window: pixels whose bilinear taps touch the source window.
    let x0 = 0; while (x0 < gw && cx.i1[x0] < sx0) x0++;
    let x1 = gw - 1; while (x1 > 0 && cx.i0[x1] > sx1) x1--;
    let y0 = 0; while (y0 < gh && cy.i1[y0] < sy0) y0++;
    let y1 = gh - 1; while (y1 > 0 && cy.i0[y1] > sy1) y1--;
    if (x0 > x1 || y0 > y1) { points.push(null); continue; } // only when downsampling hard

    // Horizontal pass for the source rows the window needs (float32, as cv2 does for CV_32F).
    for (let y = cy.i0[y0]; y <= cy.i1[y1]; y++) {
      const s = y * hw, o = y * gw;
      for (let x = x0; x <= x1; x++) {
        rowBuf[o + x] = Math.fround(Math.fround(src[s + cx.i0[x]] * cx.a0[x]) + Math.fround(src[s + cx.i1[x]] * cx.a1[x]));
      }
    }
    // Vertical pass fused with threshold, uint8 cast and histogram.
    hist.fill(0);
    hist[0] = gw * gh - (x1 - x0 + 1) * (y1 - y0 + 1);
    for (let y = y0; y <= y1; y++) {
      const r0 = cy.i0[y] * gw, r1 = cy.i1[y] * gw;
      const b0 = cy.a0[y], b1 = cy.a1[y];
      const o = y * gw;
      for (let x = x0; x <= x1; x++) {
        let v = Math.fround(Math.fround(rowBuf[r0 + x] * b0) + Math.fround(rowBuf[r1 + x] * b1));
        if (v < thr) v = 0;
        const q = Math.fround(v * 255) | 0; // np.uint8 truncates
        u8[o + x] = q;
        hist[q & 255]++;
      }
    }
    const t = otsuThreshold(hist, gw * gh);
    // Binary mask (src > t) into the zero-padded Int8 image for the contour scan.
    for (let y = y0; y <= y1; y++) {
      const o = y * gw, po = (y + 1) * W + 1;
      for (let x = x0; x <= x1; x++) padded[po + x] = u8[o + x] > t ? 1 : 0;
    }
    const contours = findExternalContours(padded, gw, gh, { x0, x1, y0, y1 });
    // Clear the window (mask and contour marks) for the next channel.
    for (let y = y0; y <= y1; y++) padded.fill(0, (y + 1) * W + 1 + x0, (y + 1) * W + 2 + x1);

    let pt = pointFromContours(contours);
    if (pt && scaled) pt = [(pt[0] + 0.5) * sx - 0.5, (pt[1] + 0.5) * sy - 0.5];
    points.push(pt);
  }
  while (points.length < 4) { points.push(null); scores.push(0); }
  return { points, scores };
}

/**
 * point_reg postprocess: has_obj > 0.5, points normalised to the image size.
 * @param {ArrayLike<number>} points the model's `points` output: x, y per corner in 0..1
 * @param {number} hasObj the model's `has_obj` output
 * @param {number} outW width of the (cropped) image the points refer to
 * @param {number} outH height of the (cropped) image
 * @returns {DecodedCorners}
 */
export function decodePoints(points, hasObj, outW, outH) {
  if (!(hasObj > 0.5)) return { points: [null, null, null, null], scores: [hasObj, hasObj, hasObj, hasObj] };
  /** @type {Point[]} */
  const out = [];
  for (let i = 0; i < 4; i++) out.push([points[2 * i] * outW, points[2 * i + 1] * outH]);
  return { points: out, scores: [hasObj, hasObj, hasObj, hasObj] };
}
