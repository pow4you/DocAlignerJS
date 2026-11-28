"""Ground-truth outputs from the official `docaligner-docsaid` Python package.

Runs every model config of the real package on every PNG in test/images and
writes test/reference/reference.json. If the fp16 copies made by
tools/convert_fp16.py exist, they are run through the same package code too
(results tagged "precision": "fp16"). The JS parity test (test/parity.html)
compares the browser port against it. It also dumps the intermediate tensors
(the 256x256 input tensor and the raw heatmaps) so each stage of the port can
be checked on its own.

Setup (any OS):
    pip install docaligner-docsaid onnxruntime
    python test/reference.py --models models

capybara (DocAligner's dependency) imports TurboJPEG at module load and fails
when the native libturbojpeg is missing (the default on Windows). This script
only decodes PNGs with OpenCV, so it stubs that import.
"""
import argparse
import glob
import json
import os
import shutil
import sys
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def stub_turbojpeg():
    try:
        import turbojpeg  # noqa: F401
        turbojpeg.TurboJPEG()
        return
    except Exception:
        pass
    mod = types.ModuleType('turbojpeg')

    class TurboJPEG:  # never called: we decode with cv2
        def __init__(self, *a, **k):
            pass

    mod.TurboJPEG = TurboJPEG
    sys.modules['turbojpeg'] = mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', default=os.path.join(HERE, '..', 'models'),
                    help='folder holding the .onnx files')
    ap.add_argument('--images', default=os.path.join(HERE, 'images'))
    ap.add_argument('--out', default=os.path.join(HERE, 'reference'))
    args = ap.parse_args()

    stub_turbojpeg()
    import cv2
    import docaligner
    from docaligner import DocAligner, ModelType
    from docaligner.heatmap_reg import infer as hinfer
    from docaligner.point_reg import infer as pinfer

    # Put the local model files where the package looks for them, so it does
    # not download them again from Google Drive.
    for mod in (hinfer, pinfer):
        ckpt = os.path.join(os.path.dirname(mod.__file__), 'ckpt')
        for cfg in mod.Inference.configs.values():
            dst = os.path.join(ckpt, cfg['model_path'])
            src = os.path.join(args.models, cfg['model_path'])
            if not os.path.exists(dst) and os.path.exists(src):
                shutil.copyfile(src, dst)

    os.makedirs(args.out, exist_ok=True)
    images = sorted(glob.glob(os.path.join(args.images, '*.png')))
    models = [('heatmap', k) for k in hinfer.Inference.configs] + \
             [('point', k) for k in pinfer.Inference.configs]

    ref = {'docaligner_version': docaligner.__version__,
           'images': {}, 'results': [], 'intermediates': {}}

    for path in images:
        name = os.path.basename(path)
        img = cv2.imread(path, cv2.IMREAD_COLOR)  # BGR, like cb.imread
        ref['images'][name] = {'width': img.shape[1], 'height': img.shape[0]}
        inter = ref['intermediates'][name] = {'heatmaps': {}, 'points': {}}
        stem = os.path.splitext(name)[0]
        for crop in (False, True):
            t = hinfer.preprocess(img, (256, 256), do_center_crop=crop)
            f = f'{stem}.input{"_crop" if crop else ""}.bin'
            t['input']['img'].astype('<f4').tofile(os.path.join(args.out, f))
            inter['input_crop' if crop else 'input'] = f

    import capybara as cb
    for mtype, cfg in models:
        model = DocAligner(model_type=ModelType.obj_to_enum(mtype),
                           model_cfg=cfg)
        fp32_file = model.detector.cfg['model_path']
        fp16_path = os.path.join(args.models,
                                 fp32_file.replace('_fp32.onnx', '_fp16.onnx'))
        variants = [('fp32', model.detector.model)]
        if os.path.exists(fp16_path):  # made by tools/convert_fp16.py
            variants.append(('fp16', cb.ONNXEngine(fp16_path, 0, cb.Backend.cpu)))
        for precision, engine in variants:
            # Same package code path; only the ONNX file differs.
            model.detector.model = engine
            key = cfg if precision == 'fp32' else f'{cfg}@fp16'
            for path in images:
                name = os.path.basename(path)
                stem = os.path.splitext(name)[0]
                img = cv2.imread(path, cv2.IMREAD_COLOR)
                for crop in (False, True):
                    poly = np.asarray(model(img, do_center_crop=crop),
                                      dtype=np.float64)
                    ref['results'].append({
                        'image': name, 'model': cfg, 'type': mtype,
                        'precision': precision, 'centerCrop': crop,
                        'polygon': poly.reshape(-1, 2).tolist(),
                    })
                # Raw network outputs (no crop) for stage-by-stage checks.
                x = hinfer.preprocess(img, (256, 256))['input']
                out = engine(**x)
                inter = ref['intermediates'][name]
                if mtype == 'heatmap':
                    hm = np.asarray(out['heatmap'], dtype='<f4')
                    f = f'{stem}.{key.replace("@", ".")}.heatmap.bin'
                    hm.tofile(os.path.join(args.out, f))
                    inter['heatmaps'][key] = {'file': f, 'shape': list(hm.shape)}
                else:
                    inter['points'][key] = {
                        'points': np.asarray(out['points']).ravel().tolist(),
                        'has_obj': float(np.asarray(out['has_obj']).ravel()[0]),
                    }
            print('done', mtype, cfg, precision)

    with open(os.path.join(args.out, 'reference.json'), 'w') as f:
        json.dump(ref, f, indent=1)
    print('wrote', os.path.join(args.out, 'reference.json'))


if __name__ == '__main__':
    main()
