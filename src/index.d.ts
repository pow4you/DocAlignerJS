export type ModelName = 'lcnet100' | 'fastvit_t8' | 'fastvit_sa24' | 'lcnet050';
/** fp16: fp16 weights, fp32 compute, half the download. fp32: identical to Python. */
export type Precision = 'fp16' | 'fp32';
export type Point = [x: number, y: number];

export interface ModelSpec {
  type: 'heatmap' | 'point';
  files: Readonly<Record<Precision, string>>;
  bytes: Readonly<Record<Precision, number>>;
  googleDriveId: string;
  inputSize: number;
  params: string;
}

export interface RGBAImage {
  data: Uint8ClampedArray | Uint8Array;
  width: number;
  height: number;
}

/** A sub-rectangle of an image, in pixels. */
export interface Region {
  x: number;
  y: number;
  width: number;
  height: number;
}

/** The square centre crop, plus the offset added back to points found in it. */
export interface CropBox extends Region {
  offsetX: number;
  offsetY: number;
}

/** Model download progress. `cached` is true when the model came from the Cache API. */
export type ProgressCallback = (p: { loaded: number; total: number; cached: boolean }) => void;

/** Decoded model output: one entry per corner (TL, TR, BR, BL). */
export interface DecodedCorners {
  points: (Point | null)[];
  scores: number[];
}

export type ImageSource =
  | Blob
  | string
  | URL
  | ImageData
  | RGBAImage
  | ImageBitmap
  | HTMLImageElement
  | HTMLCanvasElement
  | OffscreenCanvas
  | HTMLVideoElement
  | VideoFrame;

export interface CreateOptions {
  /** Default 'lcnet100'. */
  model?: ModelName;
  /** Weight file. Default 'fp16' (half the download, fp32 compute); 'fp32' matches Python exactly. */
  precision?: Precision;
  /** Full URL of the .onnx file (overrides modelBaseUrl). */
  modelUrl?: string | URL;
  /** Folder holding the .onnx files. Default: ../models/ relative to src/. */
  modelBaseUrl?: string | URL;
  /** Model bytes; skips downloading. */
  modelData?: ArrayBuffer | Uint8Array;
  /** Keep downloaded models in the Cache API for offline use. Default true. */
  cache?: boolean;
  onProgress?: ProgressCallback;
  /** Default ['webgpu', 'wasm'] when WebGPU exists, else ['wasm']. */
  executionProviders?: string[];
  /** Extra onnxruntime-web InferenceSession options. */
  sessionOptions?: Record<string, unknown>;
  /** Values copied onto ort.env.wasm (numThreads, wasmPaths, proxy, ...). */
  wasm?: Record<string, unknown>;
  /** An already imported onnxruntime-web namespace (not for DocAlignerWorker). */
  ort?: unknown;
  /** URL to import onnxruntime-web from. */
  ortUrl?: string | URL;
  /** Default Infinity (identical to Python). See DetectOptions. */
  postprocessMaxSide?: number;
  /** Run one dummy inference while loading (compiles WebGPU shaders). Default true. */
  warmup?: boolean;
}

export interface WorkerCreateOptions extends Omit<CreateOptions, 'ort'> {
  /** URL of src/worker.js if your bundler moves it. */
  workerUrl?: string | URL;
}

export interface DetectOptions {
  /** do_center_crop in the Python package. Default false. */
  centerCrop?: boolean;
  /** Heatmap models only. Default 0.3. */
  heatmapThreshold?: number;
  /**
   * Decode heatmaps on a grid of at most this many pixels per side, then scale
   * the points back. Default Infinity (full image size, identical to Python).
   */
  postprocessMaxSide?: number;
}

export interface DetectionResult {
  /** top-left, top-right, bottom-right, bottom-left; null when not found. */
  corners: [Point | null, Point | null, Point | null, Point | null];
  /** The corners that were found, in that order: what Python's DocAligner()(img) returns. */
  polygon: Point[];
  /** All four corners were found. */
  found: boolean;
  /** Heatmap models: peak heatmap value per corner (0..1). Point model: has_obj. */
  scores: [number, number, number, number];
  width: number;
  height: number;
  model: ModelName;
  precision: Precision | 'custom';
  /** Milliseconds. */
  timings: { decode: number; preprocess: number; inference: number; postprocess: number; total: number };
}

export interface WarpOptions extends DetectOptions {
  width?: number;
  height?: number;
  maxSide?: number;
}

export declare class DocAligner {
  static create(options?: CreateOptions): Promise<DocAligner>;
  readonly model: ModelName;
  readonly precision: Precision | 'custom';
  readonly type: 'heatmap' | 'point';
  readonly executionProviders: string[];
  readonly session: unknown;
  readonly ort: unknown;
  detect(source: ImageSource, options?: DetectOptions): Promise<DetectionResult>;
  detectPixels(rgba: Uint8ClampedArray | Uint8Array, width: number, height: number, options?: DetectOptions): Promise<DetectionResult>;
  warp(source: ImageSource, corners?: readonly Point[], options?: WarpOptions): Promise<ImageData>;
  dispose(): Promise<void>;
}

export declare class DocAlignerWorker {
  static create(options?: WorkerCreateOptions): Promise<DocAlignerWorker>;
  readonly model: ModelName;
  readonly precision: Precision | 'custom';
  readonly type: 'heatmap' | 'point';
  readonly executionProviders: string[];
  readonly worker: Worker;
  detect(source: ImageSource, options?: DetectOptions): Promise<DetectionResult>;
  warp(source: ImageSource, corners?: readonly Point[], options?: WarpOptions): Promise<ImageData>;
  dispose(): Promise<void>;
}

export declare const MODELS: Readonly<Record<ModelName, ModelSpec>>;
export declare const DEFAULT_MODEL: ModelName;
export declare const DEFAULT_PRECISION: Precision;
export declare const CORNER_NAMES: readonly ['topLeft', 'topRight', 'bottomRight', 'bottomLeft'];
export declare const ORT_VERSION: string;
export declare const ORT_CDN_URL: string;
export declare function getModelSpec(name: ModelName): ModelSpec;

export declare function warpQuad(image: RGBAImage, corners: readonly Point[], options?: { width?: number; height?: number; maxSide?: number }): ImageData;
export declare function perspectiveTransform(src: readonly Point[], dst: readonly Point[]): number[];
export declare function quadSize(corners: readonly Point[]): { width: number; height: number };
/** RGBA pixels of any supported source. `{data, width, height}` input is returned as is, not copied. */
export declare function toPixels(source: ImageSource): Promise<RGBAImage>;
export declare function rgbaToTensor(
  rgba: Uint8ClampedArray | Uint8Array, width: number, height: number,
  region?: Region | null, size?: number, out?: Float32Array,
): Float32Array;
export declare function centerCropBox(width: number, height: number): CropBox;
export declare function decodeHeatmaps(
  heatmap: Float32Array, dims: readonly number[], outW: number, outH: number,
  options?: { threshold?: number; maxSide?: number },
): DecodedCorners;
export declare function decodePoints(
  points: ArrayLike<number>, hasObj: number, outW: number, outH: number,
): DecodedCorners;
