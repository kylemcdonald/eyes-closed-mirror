"""Export a trained run for LiteRT.js, the runtime that already runs the landmarks and the segmenter (public/gpu.js).

uv run --python 3.12 --with litert-torch --with opencv-python-headless python train/export_tflite.py RUN --out public/models/eyelids.tflite
Pictures go in and out as N x size x size x 3 (channels last), weights are stored as float16.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, torch
import torch.nn.functional as F
sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import EyelidNet
from drawing import drawing

ROOT = Path(__file__).resolve().parent.parent


class Last(torch.nn.Module):
    """The same network with channels last at both ends, and pixel_shuffle spelled out for the converter."""
    def __init__(self, net): super().__init__(); self.net = net

    def forward(self, x): return self.net(x.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)


def main():
    a = argparse.ArgumentParser(); a.add_argument('run'); a.add_argument('--out', type=Path, required=True); a.add_argument('--batch', type=int, default=2)
    a = a.parse_args(); import litert_torch
    d = torch.load(ROOT / 'data/eyelid-net/runs' / a.run / 'model.pt', map_location='cpu', weights_only=True)
    net = EyelidNet(**d['config']); net.load_state_dict(d['ema']); m = Last(net).eval(); n = net.config['size']
    x = torch.rand(a.batch, n, n, 3); a.out.parent.mkdir(parents=True, exist_ok=True)
    from litert_torch.generative.quantize import quant_recipes
    e = litert_torch.convert(m, (x,), quant_config=quant_recipes.full_fp16_recipe()); e.export(str(a.out))
    from ai_edge_litert.interpreter import Interpreter
    i = Interpreter(model_path=str(a.out)); i.allocate_tensors(); i.set_tensor(i.get_input_details()[0]['index'], x.numpy()); i.invoke()
    with torch.no_grad(): err = np.abs(i.get_tensor(i.get_output_details()[0]['index']) - m(x).numpy()).max()
    # answers for the browser's check of its GPU, as in export.py
    t = drawing(n).transpose(0, 2, 3, 1); i.set_tensor(i.get_input_details()[0]['index'], t); i.invoke(); z = i.get_tensor(i.get_output_details()[0]['index'])
    moved = np.abs(z - t).reshape(2, -1); at = np.concatenate([np.argsort(-moved[e])[::97][:40] + e * moved.shape[1] for e in (0, 1)])
    a.out.with_suffix('.tflite.json').write_text(json.dumps({'at': at.tolist(), 'is': [round(float(v), 4) for v in z.reshape(-1)[at]]}))
    ops = sorted({o['op_name'] for o in i._get_ops_details()})
    print(f'{a.out}: {a.out.stat().st_size / 1e6:.1f} MB, largest difference {err:.4f}, ops {ops}')


if __name__ == '__main__':
    main()
