/**
 * Turn any browser image source into raw RGBA pixels.
 *
 * Accepted sources: ImageData or {data, width, height} (RGBA), Blob/File,
 * URL string, ImageBitmap, HTMLImageElement, HTMLCanvasElement,
 * OffscreenCanvas, HTMLVideoElement, VideoFrame. Works on the main thread
 * and in workers (where only the DOM-free types exist).
 */

/** @import { ImageSource, RGBAImage } from './index.js' */

/**
 * Sources that can be drawn onto a canvas as they are.
 * @typedef {ImageBitmap | HTMLImageElement | HTMLCanvasElement | OffscreenCanvas | HTMLVideoElement | VideoFrame} Drawable
 */

/** @type {OffscreenCanvas | HTMLCanvasElement | null} */
let sharedCanvas = null;
/** @type {OffscreenCanvasRenderingContext2D | CanvasRenderingContext2D | null} */
let sharedCtx = null;

/**
 * A reusable 2D context of the given size, cleared.
 * @param {number} width
 * @param {number} height
 * @returns {OffscreenCanvasRenderingContext2D | CanvasRenderingContext2D}
 */
function getContext(width, height) {
  if (!sharedCanvas || !sharedCtx) {
    /** @type {CanvasRenderingContext2DSettings} */
    const settings = { willReadFrequently: true, colorSpace: 'srgb' };
    if (typeof OffscreenCanvas !== 'undefined') {
      const canvas = new OffscreenCanvas(width, height);
      sharedCtx = canvas.getContext('2d', settings);
      sharedCanvas = canvas;
    } else {
      const canvas = document.createElement('canvas');
      sharedCtx = canvas.getContext('2d', settings);
      sharedCanvas = canvas;
    }
    if (!sharedCtx) throw new Error('No 2D canvas context available');
  }
  if (sharedCanvas.width !== width || sharedCanvas.height !== height) {
    sharedCanvas.width = width;
    sharedCanvas.height = height;
  } else {
    sharedCtx.clearRect(0, 0, width, height);
  }
  return sharedCtx;
}

/**
 * True for ImageData and other `{data, width, height}` RGBA objects.
 * @param {unknown} source
 * @returns {source is RGBAImage}
 */
export function isRGBAImage(source) {
  const s = /** @type {Partial<RGBAImage> | null | undefined} */ (source);
  return !!s?.data && typeof s.width === 'number' && typeof s.height === 'number';
}

/**
 * True for Blob and File.
 * @param {unknown} source
 * @returns {source is Blob}
 */
export function isBlob(source) {
  return typeof Blob !== 'undefined' && source instanceof Blob;
}

/**
 * Natural pixel size of a drawable source.
 * @param {Drawable} src
 * @returns {[width: number, height: number]}
 */
export function sourceSize(src) {
  if (typeof VideoFrame !== 'undefined' && src instanceof VideoFrame) {
    return [src.displayWidth, src.displayHeight];
  }
  if (typeof HTMLVideoElement !== 'undefined' && src instanceof HTMLVideoElement) {
    return [src.videoWidth, src.videoHeight];
  }
  if (typeof HTMLImageElement !== 'undefined' && src instanceof HTMLImageElement) {
    return [src.naturalWidth, src.naturalHeight];
  }
  const { width, height } = /** @type {ImageBitmap | HTMLCanvasElement | OffscreenCanvas} */ (src);
  return [width, height];
}

/**
 * Decode a Blob without colour-space conversion, honouring EXIF orientation.
 * @param {Blob} blob
 * @returns {Promise<ImageBitmap>}
 */
export function decodeBlob(blob) {
  return createImageBitmap(blob, {
    colorSpaceConversion: 'none',
    premultiplyAlpha: 'none',
    imageOrientation: 'from-image',
  });
}

/**
 * RGBA pixels of any supported image source. `{data, width, height}` input is
 * returned as is (after a size check), not copied.
 * @param {ImageSource} source
 * @returns {Promise<RGBAImage>}
 */
export async function toPixels(source) {
  if (source == null) throw new TypeError('No image given');

  if (isRGBAImage(source)) {
    if (source.data.length !== source.width * source.height * 4) {
      throw new TypeError(`Expected ${source.width}x${source.height} RGBA data (${source.width * source.height * 4} bytes), got ${source.data.length}`);
    }
    return { data: source.data, width: source.width, height: source.height };
  }

  /** @type {Drawable} */
  let drawable;
  /** @type {ImageBitmap | null} */
  let owned = null;
  if (typeof source === 'string' || source instanceof URL) {
    const res = await fetch(source);
    if (!res.ok) throw new Error(`Failed to fetch image ${source}: HTTP ${res.status}`);
    drawable = owned = await decodeBlob(await res.blob());
  } else if (isBlob(source)) {
    drawable = owned = await decodeBlob(source);
  } else {
    drawable = source;
    if (typeof HTMLImageElement !== 'undefined' && source instanceof HTMLImageElement) {
      if (!source.complete || !source.naturalWidth) await source.decode();
    }
  }

  try {
    const [width, height] = sourceSize(drawable);
    if (!width || !height) throw new Error('Image has no pixels (not loaded yet?)');
    const ctx = getContext(width, height);
    ctx.drawImage(drawable, 0, 0, width, height);
    const { data } = ctx.getImageData(0, 0, width, height);
    return { data, width, height };
  } finally {
    owned?.close();
  }
}
