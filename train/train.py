"""Train the eyelid network on data/eyelid-net/patches.npz.

python train.py --name s128 --size 128 --steps 30000
People, not patches, are split into training and validation, so the validation faces are entirely new to the network.
"""
import argparse, copy, json, time
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
from model import EyelidNet, Critic

ROOT = Path(__file__).resolve().parent.parent / 'data/eyelid-net'
ZOOM = 1.5  # how much larger than a patch the saved crops are (prepare.py)
WIDTHS = {64: (32, 64, 128, 192), 128: (24, 48, 96, 160, 224)}


def rnd(n, lo, hi, dev): return torch.rand(n, 1, 1, 1, device=dev) * (hi - lo) + lo


def crop(a, b, size, jitter):
    """Cut the same patch from both, slightly shifted, zoomed, turned and stretched (as if the landmarks were a bit off)."""
    n, dev = len(a), a.device
    j = lambda s: (torch.randn(n, device=dev) * s).clamp(-2.5 * s, 2.5 * s) if jitter else torch.zeros(n, device=dev)
    ang, z = j(0.05), torch.exp(j(0.07)) / ZOOM; ar = torch.exp(j(0.03))
    m = torch.stack([torch.stack([z * ar * ang.cos(), -z * ang.sin(), j(0.03)], 1), torch.stack([z * ang.sin(), z / ar * ang.cos(), j(0.03)], 1)], 1)
    g = F.affine_grid(m, (n, 3, size * 2, size * 2), align_corners=False)
    f = lambda v: F.avg_pool2d(F.grid_sample(v, g, mode='bilinear', padding_mode='border', align_corners=False), 2)
    return f(a), f(b)


def disguise(a):
    """Change the open eye in the input only: how wide it is, and the color and brightness of what shows in the opening.
    The answer stays the same, so the network has to take the eyelid's color from the skin around it. Without this,
    lids on staring eyes came out bluish, tinted by the white of the eye."""
    n, _, s, _ = a.shape; dev = a.device
    r = (torch.arange(s, device=dev) + 0.5) / s * 2 - 1
    y, x = torch.meshgrid(r, r, indexing='ij')
    bump = lambda w, h, soft: ((1 - ((x / w) ** 2 + (y / h) ** 2).sqrt()) / soft).clamp(0, 1)
    # stretch or squeeze the middle vertically by up to about a third
    k = rnd(n, -0.35, 0.3, dev)[:, 0] * (torch.rand(n, 1, 1, device=dev) < 0.6)
    g = torch.stack([x.expand(n, s, s), y * (1 + k * bump(0.85, 0.6, 0.6))], -1)
    a = F.grid_sample(a, g, mode='bilinear', padding_mode='border', align_corners=False)
    # recolor bright, unsaturated pixels (the white of the eye) more than the rest of the opening
    grey = 1 - (a.amax(1, keepdim=True) - a.amin(1, keepdim=True)) / (a.amax(1, keepdim=True) + 0.05)
    m = bump(0.7, 0.32, 0.35)[None, None] * (0.35 + 0.65 * grey) * (torch.rand(n, 1, 1, 1, device=dev) < 0.7)
    tint = torch.exp(torch.randn(n, 3, 1, 1, device=dev) * 0.12 + torch.randn(n, 1, 1, 1, device=dev) * 0.18)
    return (a * (1 + m * (tint - 1))).clamp(0, 1)


def camera(a, b):
    """Make both look like they came through the same poor camera: exposure, color cast, softness, side light, noise.
    The noise on the target is much weaker: the network should not learn to paint noise."""
    n, _, s, _ = a.shape; dev = a.device
    gain = torch.exp(torch.randn(n, 3, 1, 1, device=dev) * 0.08) * torch.exp(torch.randn(n, 1, 1, 1, device=dev) * 0.22 - 0.05)
    gamma = torch.exp(torch.randn(n, 1, 1, 1, device=dev) * 0.2)
    ramp = torch.linspace(-1, 1, s, device=dev)
    light = 1 + torch.randn(n, 1, 1, 1, device=dev) * 0.15 * ramp[None, None, None] + torch.randn(n, 1, 1, 1, device=dev) * 0.1 * ramp[None, None, :, None]
    grey = rnd(n, -0.3, 0.35, dev).clamp(min=0)
    def tone(v):
        v = (v.clamp(1e-4, 1) ** gamma * gain * light)
        v = v / (1 + (v - 0.9).clamp(min=0))  # soft highlight clipping
        return (v + (v.mean(1, keepdim=True) - v) * grey).clamp(0, 1)
    a, b = tone(a), tone(b)
    # softness: scale down and up again, with a different factor for each half of the batch
    for part in torch.arange(n, device=dev).chunk(4):
        if torch.rand(()) < 0.6:
            k = max(16, int(s * float(torch.empty(()).uniform_(0.35, 0.95))))
            soft = lambda v: F.interpolate(F.interpolate(v, size=(k, k), mode='area'), size=(s, s), mode='bicubic', align_corners=False).clamp(0, 1)
            a[part], b[part] = soft(a[part]), soft(b[part])
    noise = torch.randn_like(a) * rnd(n, -0.01, 0.035, dev).clamp(min=0)
    return (a + noise).clamp(0, 1), b


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--name', required=True); p.add_argument('--size', type=int, default=128); p.add_argument('--steps', type=int, default=30000)
    p.add_argument('--batch', type=int, default=64); p.add_argument('--lr', type=float, default=4e-4); p.add_argument('--gan', type=float, default=0.08)
    p.add_argument('--gan-start', type=float, default=0.25); p.add_argument('--minutes', type=float, default=1e9)
    a = p.parse_args()
    dev = 'cuda'; torch.manual_seed(0); torch.backends.cudnn.benchmark = True
    d = np.load(ROOT / 'patches.npz'); person = d['who'] // 2
    held = person % 12 == 0
    load = lambda k, m: torch.from_numpy(d[k][m]).permute(0, 3, 1, 2)
    A, B, VA, VB = load('open', ~held).to(dev), load('closed', ~held).to(dev), load('open', held).to(dev), load('closed', held).to(dev)
    print(f'{len(A)} training patches, {len(VA)} from {len(set(person[held]))} held-out people', flush=True)
    import lpips
    percep = lpips.LPIPS(net='vgg', verbose=False).to(dev).eval().requires_grad_(False)
    net = EyelidNet(a.size, WIDTHS[a.size]).to(dev).to(memory_format=torch.channels_last); ema = copy.deepcopy(net).eval().requires_grad_(False)
    critic = Critic().to(dev)
    og = torch.optim.AdamW(net.parameters(), a.lr, betas=(0.9, 0.99), weight_decay=1e-3)
    od = torch.optim.Adam(critic.parameters(), 2e-4, betas=(0.5, 0.99))
    sched = torch.optim.lr_scheduler.OneCycleLR(og, a.lr, total_steps=a.steps, pct_start=0.05, final_div_factor=50)
    va, vb = crop(VA.float() / 255, VB.float() / 255, a.size, False)
    W = 0.15 + net.window
    out = ROOT / 'runs' / a.name; out.mkdir(parents=True, exist_ok=True)
    up = lambda v: v if a.size >= 128 else F.interpolate(v, scale_factor=2, mode='bilinear')

    def validate(step, extra=''):
        with torch.no_grad(), torch.autocast(dev, torch.bfloat16):
            y = torch.cat([ema(v) for v in va.split(128)])
        y = y.float().clamp(0, 1); mask = ema.window
        l1 = ((y - vb).abs() * mask).sum() / (mask.sum() * 3 * len(y)); base = ((va - vb).abs() * mask).sum() / (mask.sum() * 3 * len(y))
        with torch.no_grad():
            lp = torch.cat([percep(up(s) * 2 - 1, up(t) * 2 - 1).flatten() for s, t in zip(y.split(64), vb.split(64))]).mean()
        k = min(16, len(y)); idx = torch.linspace(0, len(y) - 1, k).long()
        img = torch.cat([torch.cat(list(v[idx]), 2) for v in (va, y, vb)], 1)
        img = F.interpolate(img[None], scale_factor=1 if a.size >= 128 else 2, mode='nearest')[0]
        from PIL import Image
        Image.fromarray((img * 255).round().byte().permute(1, 2, 0).cpu().numpy()).save(out / 'val.jpg', quality=92)
        torch.save({'config': net.config, 'ema': ema.state_dict(), 'step': step}, out / 'model.pt')
        rec = dict(step=step, l1=round(float(l1), 4), unchanged_l1=round(float(base), 4), lpips=round(float(lp), 4), minutes=round((time.time() - t0) / 60, 1))
        with open(out / 'log.jsonl', 'a') as f: f.write(json.dumps(rec) + '\n')
        print(rec, extra, flush=True)

    t0 = time.time(); gan_from = int(a.steps * a.gan_start)
    for step in range(a.steps + 1):
        if step % 2000 == 0 or step == a.steps or time.time() - t0 > a.minutes * 60:
            validate(step)
            if step == a.steps or time.time() - t0 > a.minutes * 60: break
        i = torch.randint(len(A), (a.batch,), device=dev)
        x, y = crop(A[i].float() / 255, B[i].float() / 255, a.size, True)
        x, y = camera(disguise(x), y)
        with torch.autocast(dev, torch.bfloat16):
            g = net(x.to(memory_format=torch.channels_last))
        g = g.float()
        loss = ((g - y).abs() * W).mean() * 4 + percep(up(g) * 2 - 1, up(y) * 2 - 1).mean() * 0.8
        if step >= gan_from:
            loss = loss - a.gan * critic(x, g).mean()
        og.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); og.step(); sched.step()
        if step >= gan_from - 500:
            od.zero_grad(set_to_none=True)
            dl = F.relu(1 - critic(x, y)).mean() + F.relu(1 + critic(x, g.detach())).mean(); dl.backward(); od.step()
        with torch.no_grad():
            k = min(0.999, (step + 1) / (step + 10))
            for e, q in zip(ema.parameters(), net.parameters()): e.lerp_(q, 1 - k)


if __name__ == '__main__':
    main()
