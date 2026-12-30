"""Export a trained run to ONNX for the browser and check that it still gives the same picture.

Weights are stored as float16 and widened to float32 when the browser loads them: half the download, and it runs on
GPUs without 16-bit shader support.  python export.py RUN [--out public/models/eyelids.onnx]
"""
import argparse, json
from pathlib import Path
import numpy as np, onnx, onnxruntime as ort, torch
from onnx import TensorProto, helper, numpy_helper
from drawing import drawing
from model import EyelidNet

ROOT = Path(__file__).resolve().parent.parent


def halve(model):
    g, casts, small = model.graph, [], []
    for t in g.initializer:
        if t.data_type == TensorProto.FLOAT and numpy_helper.to_array(t).size > 64:
            small.append(numpy_helper.from_array(numpy_helper.to_array(t).astype(np.float16), t.name + '_f16'))
            casts.append(helper.make_node('Cast', [t.name + '_f16'], [t.name], to=TensorProto.FLOAT))
        else:
            small.append(t)
    nodes = list(g.node)
    del g.initializer[:]; g.initializer.extend(small)
    del g.node[:]; g.node.extend(casts + nodes)
    return model


def main():
    a = argparse.ArgumentParser(); a.add_argument('run'); a.add_argument('--out', type=Path, default=ROOT / 'public/models/eyelids.onnx')
    a.add_argument('--last', action='store_true', help='the last step instead of the one with the smallest perceptual distance')
    a.add_argument('--untrained', type=int, help='export a fresh network of this size, for testing the plumbing')
    a = a.parse_args()
    if a.untrained:
        from train import WIDTHS
        net = EyelidNet(a.untrained, WIDTHS[a.untrained])
    else:
        d = torch.load(ROOT / 'data/eyelid-net/runs' / a.run / ('last.pt' if a.last else 'model.pt'), map_location='cpu', weights_only=True)
        net = EyelidNet(**d['config']); net.load_state_dict(d['ema'])
    net.eval(); n = net.config['size']; x = torch.rand(2, 3, n, n)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(net, (x,), str(a.out), input_names=['open'], output_names=['closed'], opset_version=17, dynamo=False)
    m = halve(onnx.load(str(a.out))); onnx.checker.check_model(m); onnx.save(m, str(a.out))
    session = ort.InferenceSession(str(a.out), providers=['CPUExecutionProvider'])
    y = session.run(None, {'open': x.numpy()})[0]
    d = drawing(n); z = session.run(None, {'open': d})[0]; moved = np.abs(z - d).reshape(2, -1)
    at = np.concatenate([np.argsort(-moved[e])[::97][:40] + e * moved.shape[1] for e in (0, 1)])  # where the network changes most
    a.out.with_suffix('.json').write_text(json.dumps({'at': at.tolist(), 'is': [round(float(v), 4) for v in z.reshape(-1)[at]]}))
    with torch.no_grad(): err = np.abs(y - net(x).numpy()).max()
    print(f'{a.out}: {a.out.stat().st_size / 1e6:.1f} MB, {n}px, largest difference from PyTorch {err:.4f}')
    assert err < 0.02


if __name__ == '__main__':
    main()
