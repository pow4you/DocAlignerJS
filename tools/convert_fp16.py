"""Make half-size copies of the models: fp16 weights, fp32 compute.

Every large float32 weight is stored as float16 and followed by a
Cast(to=float32) node, so the graph still computes in float32 and runs on
every onnxruntime-web backend (the WASM backend has almost no fp16 kernels).
onnxruntime folds the casts into float32 weights when it loads the model, so
inference speed is unchanged; only the download is halved.

Kept in float32: tensors with fewer than 64 values (negligible size), weights
feeding BatchNormalization, values outside the float16 range, and any tensor
whose float16 copy would have a relative error above 1e-3.

    pip install onnx numpy
    python tools/convert_fp16.py            # models/*_fp32.onnx -> models/*_fp16.onnx
"""
import argparse
import glob
import json
import os

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FP16_MAX = 65504.0


def convert(src, dst, min_elems=64, max_rel_err=1e-3):
    model = onnx.load(src)
    graph = model.graph
    keep = set()
    for node in graph.node:
        if node.op_type == 'BatchNormalization':
            keep.update(node.input[1:])
    graph_inputs = {i.name for i in graph.input}

    casts = []
    kept = converted = 0
    for init in graph.initializer:
        if init.data_type != TensorProto.FLOAT:
            continue
        w = numpy_helper.to_array(init)
        reason = None
        if w.size < min_elems:
            reason = 'small'
        elif init.name in keep:
            reason = 'batchnorm'
        elif init.name in graph_inputs:
            reason = 'graph input'
        elif np.abs(w).max() > FP16_MAX:
            reason = 'range'
        else:
            h = w.astype(np.float16)
            err = np.linalg.norm(h.astype(np.float32) - w) / max(np.linalg.norm(w), 1e-30)
            if err > max_rel_err:
                reason = f'error {err:.1e}'
        if reason:
            kept += 1
            continue
        name = init.name
        init.CopyFrom(numpy_helper.from_array(h, name + '__fp16'))
        casts.append(helper.make_node('Cast', [name + '__fp16'], [name], to=TensorProto.FLOAT,
                                      name=name + '__cast'))
        converted += 1

    # Casts read only initializers, so they can go first (keeps topological order).
    nodes = casts + list(graph.node)
    del graph.node[:]
    graph.node.extend(nodes)

    # capybara (DocAligner's Python runtime) json-decodes every metadata value.
    meta = {p.key: p for p in model.metadata_props}
    note = json.dumps('fp16 weights + Cast to fp32 (tools/convert_fp16.py); compute is fp32')
    if 'weights' in meta:
        meta['weights'].value = note
    else:
        model.metadata_props.add(key='weights', value=note)

    onnx.checker.check_model(model)
    onnx.save(model, dst)
    return converted, kept


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', default=os.path.join(ROOT, 'models'))
    args = ap.parse_args()
    for src in sorted(glob.glob(os.path.join(args.models, '*_fp32.onnx'))):
        dst = src[:-len('_fp32.onnx')] + '_fp16.onnx'
        converted, kept = convert(src, dst)
        a, b = os.path.getsize(src), os.path.getsize(dst)
        print(f'{os.path.basename(dst)}: {a / 1e6:.1f} MB -> {b / 1e6:.1f} MB '
              f'({converted} tensors to fp16, {kept} kept fp32)')


if __name__ == '__main__':
    main()
