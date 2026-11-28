# docaligner

[DocAligner](https://github.com/DocsaidLab/DocAligner) document corner detection, running **on device in the browser**. It uses onnxruntime-web on WebGPU or WebAssembly, so images never leave the page.

It is an unofficial port of the `docaligner-docsaid` Python package (v1.1.1). It runs the same ONNX models, and the pre- and post-processing are rewritten in plain JS with no OpenCV. The output matches the Python package to within 0.01 px. See [Parity](#parity-with-the-python-package).

By default it loads half-size **fp16** copies of the models: the default `lcnet100` is a 2.4 MB download. These copies still compute in float32, and with the heatmap models corners move by at most 0.23 px. Pass `precision: 'fp32'` to get the original files, whose output is identical to Python. See [fp16 weights](#fp16-weights).

## Quick start

```powershell
python tools/serve.py
```

Then open:

- http://localhost:8765/demo/ for the demo: open an image, use the camera, drag corners, flatten and download the page.
- http://localhost:8765/test/parity.html for the parity test against the Python package.

`python tools/serve.py --isolate` adds COOP/COEP headers, which multi-threaded WASM needs (see [Deployment](#deployment)).

## API

```js
import { DocAligner } from './src/index.js';

const aligner = await DocAligner.create({ model: 'lcnet100' });   // downloads + caches the model

const result = await aligner.detect(fileOrImgOrCanvasOrVideo);
// result.corners  -> [[x,y] | null] x 4: top-left, top-right, bottom-right, bottom-left
// result.found    -> true when all 4 corners were found
// result.polygon  -> the found corners only: exactly what Python's DocAligner()(img) returns
// result.scores   -> peak heatmap value per corner (0..1), or has_obj for the point model
// result.timings  -> { decode, preprocess, inference, postprocess, total } in ms

if (result.found) {
  const flat = await aligner.warp(fileOrImgOrCanvasOrVideo, result.corners); // ImageData
  canvas.width = flat.width; canvas.height = flat.height;
  canvas.getContext('2d').putImageData(flat, 0, 0);
}
```

For camera or other real-time use, run the model in a Web Worker so the page never stalls. The API is the same:

```js
import { DocAlignerWorker } from './src/index.js';

const aligner = await DocAlignerWorker.create({ model: 'lcnet100', onProgress: console.log });
const { corners } = await aligner.detect(videoElement);
```

`detect()` accepts a `Blob`/`File`, URL, `ImageData`, `{data, width, height}` RGBA, `ImageBitmap`, `<img>`, `<canvas>`, `OffscreenCanvas`, `<video>`, or `VideoFrame`. `detectPixels(rgba, width, height)` takes raw pixels.

### Options

| `DocAligner.create()` | Default | |
|---|---|---|
| `model` | `'lcnet100'` | `lcnet100`, `fastvit_t8`, `fastvit_sa24` (heatmap) or `lcnet050` (point) |
| `precision` | `'fp16'` | `'fp16'`: half the download, same speed, corners within ~0.25 px for the heatmap models. `'fp32'`: identical to Python |
| `modelBaseUrl` / `modelUrl` / `modelData` | `../models/` next to `src/` | where to load the `.onnx` file from, or the bytes |
| `cache` | `true` | keep downloaded models in the Cache API, so later loads work offline |
| `executionProviders` | `['webgpu','wasm']` if WebGPU exists, else `['wasm']` | |
| `wasm` | | copied onto `ort.env.wasm` (`numThreads`, `wasmPaths`, `proxy`) |
| `ort` / `ortUrl` | `import('onnxruntime-web/webgpu')` | provide onnxruntime-web yourself |
| `warmup` | `true` | one dummy run at load. WebGPU compiles its shaders then, not on the first image (~500 ms) |
| `onProgress` | | `({loaded, total, cached})` while the model downloads |

| `detect()` | Default | |
|---|---|---|
| `centerCrop` | `false` | `do_center_crop` in Python: detect on the centred square crop |
| `heatmapThreshold` | `0.3` | `heatmap_threshold` in Python |
| `postprocessMaxSide` | `Infinity` | decode heatmaps on a smaller grid for huge photos. The default is identical to Python, and is already fast because only the area around each heat blob is processed |

The helpers `warpQuad`, `perspectiveTransform`, `rgbaToTensor`, `decodeHeatmaps`, `decodePoints`, `toPixels`, and `MODELS` are exported too.

### TypeScript

The library is plain JavaScript with no build step, and the types are optional:

- **Using the library:** [src/index.d.ts](src/index.d.ts) declares the whole public API, and `package.json` points to it. TypeScript projects get checked types, and editors show completions and docs in plain JS too (model names, options, `result.corners`, …). The shared types, such as `DetectionResult`, `CreateOptions`, `Point` and `ImageSource`, are exported: `import type { DetectionResult } from 'docaligner'`.
- **Working on the library:** the source in `src/` carries JSDoc type annotations that reuse the types in `index.d.ts`. [jsconfig.json](jsconfig.json) turns on `checkJs` with `strict`, so VS Code and WebStorm flag type errors as you edit. To check from the command line, run `npm run typecheck` (needs TypeScript 5.5 or later, for JSDoc `@import`). It passes with no errors on TypeScript 6.0.

## Models

The PyPI wheel holds no models. The Python package downloads them from the authors' Google Drive on first use. [tools/download_models.py](tools/download_models.py) fetches the same files by the same IDs into `models/`, and [tools/convert_fp16.py](tools/convert_fp16.py) makes the fp16 copies from them. Both sets are already in this folder.

| Model | Type | Download fp16 / fp32 | Corner error, synthetic smoke test¹ | WebGPU² | WASM, 1 thread² | WASM, threads² |
|---|---|---|---|---|---|---|
| `lcnet100` (default) | heatmap | **2.4** / 4.8 MB | ≤ 0.47 % of diagonal | 12 ms | 90 ms | 41 ms |
| `fastvit_t8` | heatmap | **6.7** / 13 MB | ≤ 0.37 % | 9 ms | 95 ms | 30 ms |
| `fastvit_sa24` (Python default) | heatmap | **42** / 83 MB | ≤ 0.26 % | 15 ms | 363 ms | 105 ms |
| `lcnet050` | point | **2.8** / 4.9 MB | ≤ 1.9 %, and it guesses out-of-frame corners | 18 ms | 9 ms | 5 ms |

¹ Worst corner over 4 generated document photos with known corners (`test/images`). This is a sanity check, not a benchmark. fp16 and fp32 score the same.
² Inference only, averaged over 14 images, on a desktop with an AMD RDNA3 GPU and 16 threads. Speeds are the same for fp16 and fp32. Pre-processing adds ~2 ms and post-processing ~0.5–2 ms. Phones will be slower.

### fp16 weights

The `*_fp16.onnx` files store every large weight as float16, followed by a `Cast` back to float32. They are not true fp16 models. The network still computes in float32, which matters because onnxruntime-web's WASM backend has almost no fp16 kernels. When onnxruntime loads the model it folds the casts into float32 weights, so the speed is unchanged. Only the download halves. BatchNorm parameters, tensors smaller than 64 values, and anything that would round badly stay in float32.

Measured against the original fp32 files, on the same 7 images with and without centre crop:

| Model | Largest corner shift | Raw output, max difference |
|---|---|---|
| `lcnet100` | 0.11 px | 0.008 |
| `fastvit_t8` | 0.23 px | 0.002 |
| `fastvit_sa24` | 0.10 px | 0.001 |
| `lcnet050` | 0.1–1.25 px. 15 px on the cut-off-corner image, where both versions guess a corner that is ~300 px off | 0.02 |

Every model finds the same corners in every case. The fp16 files also work in the Python package, since capybara reads their metadata fine.

All models take a `1×3×256×256` float32 input named `img`, in **BGR** order with values `/255` and no mean/std. Heatmap models output `heatmap [1,4,128,128]`. The point model outputs `points [1,8]` and `has_obj [1,1]`.

## Differences from the Python package

- **Corner identity is kept.** When a corner is not found, Python returns a shorter list and you can't tell which corner is missing. `result.corners` keeps all four slots and puts `null` in the missing ones. `result.polygon` is the Python-style list.
- **Scores** (peak heatmap value per corner) are new. They help to reject weak detections.
- Python's tie rule is kept: if two blobs share the largest area in a heatmap channel, that corner is reported as missing.

## Parity with the Python package

[test/reference.py](test/reference.py) runs the real `docaligner-docsaid` package on the PNGs in `test/images`: all 4 models, with and without centre crop, using both the fp32 and fp16 files. It writes `test/reference/` with the corner results, the 256×256 input tensors, and the raw model outputs. [test/parity.html](test/parity.html) checks each stage of the JS port against those files, comparing each precision with Python running the same file:

| Stage | What is compared | Result (WASM and WebGPU, fp32 and fp16) |
|---|---|---|
| A preprocess | JS input tensor vs Python input tensor | **bit-identical**. cv2's fixed-point bilinear resize is reproduced exactly |
| B heatmap decode | JS decoding of Python's heatmap vs Python's corners | ≤ 0.026 px |
| C model output | onnxruntime-web vs onnxruntime (Python) on the same tensor | ≤ 2.5e-6 |
| D end-to-end | JS corners from the PNG vs Python corners | ≤ 0.0075 px; the same corners found in all 112 cases |

That is 224 checks per backend. `?precision=fp32` or `?models=lcnet100` narrow the run.

To regenerate the reference: `pip install docaligner-docsaid onnxruntime onnx`, then run `python test/make_test_images.py --card run_test_card.jpg`, `python tools/convert_fp16.py`, and `python test/reference.py`. On Windows the script stubs out capybara's TurboJPEG import, which otherwise fails without the native libturbojpeg.

The tests use PNG on purpose. Browsers and OpenCV decode JPEG with slightly different decoders, so with JPEG input the pixels, and so the corners, differ a little before the port is even involved.

## Deployment

- **onnxruntime-web.** With a bundler, run `npm i onnxruntime-web`, and `import('onnxruntime-web/webgpu')` resolves on its own. Without one, add an import map as `demo/index.html` does (jsDelivr, v1.31.1), or pass `ortUrl`. Workers do not see import maps, so `DocAlignerWorker` resolves the URL on the page and hands it to the worker.
- **Models.** Serve `models/*.onnx` from your own origin or a CDN and point `modelBaseUrl` at it. After the first download they come from the Cache API, which is good for offline and PWA use.
- **Compression.** Turn on brotli or gzip for `.onnx`. Many hosts and CDNs compress only text types and send `.onnx` uncompressed as `application/octet-stream`. With brotli the default `lcnet100` fp16 file drops from 2.45 to 2.08 MB, and `fastvit_t8` from 6.67 to 5.77 MB.
- **Threads.** Multi-threaded WASM needs `crossOriginIsolated`, which means serving the page with `Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: require-corp`. This was tested with ORT loaded from jsDelivr. Without those headers WASM runs single-threaded. WebGPU does not need them.
- `fastvit_sa24` is 42 MB even as fp16, which is heavy for a web page. Start with `lcnet100` or `fastvit_t8`.
- To ship only what the default needs, deploy just `models/*_fp16.onnx`.

### Vercel

[vercel.json](vercel.json) deploys the repository as a static site:

- There is no install or build step, and the repository root is served as it is.
- `/` redirects to the demo at `/demo/`.
- Every response carries the COOP/COEP headers, so WASM runs multi-threaded.

Don't set a Python entrypoint (`[tool.vercel]` in `pyproject.toml`). The Python scripts in `tools/` and `test/` are local dev and test helpers, not a server. A Vercel Function couldn't serve the models anyway, since function responses are capped at 4.5 MB.

## Layout

```
src/            the library (ES modules, no build step)
  index.d.ts      public TypeScript declarations
  docaligner.js   DocAligner class: loading, inference, result
  preprocess.js   center crop + cv2-exact resize -> BGR CHW tensor
  postprocess.js  heatmap decoding: threshold, Otsu, findContours, moments
  warp.js         homography + perspective warp (flatten)
  image.js        any image source -> RGBA
  worker.js, worker-client.js   Web Worker version
models/         the four DocAligner ONNX models, fp32 originals + fp16 copies (Apache-2.0, see models/LICENSE)
demo/           demo page
test/           Python reference + browser parity test
tools/          dev server, model downloader, fp16 converter
```

## License and credits

Apache-2.0. The models and the algorithm come from [DocAligner](https://github.com/DocsaidLab/DocAligner) by Ze Yuan / DocsaidLab (Apache-2.0); see [NOTICE](NOTICE).
