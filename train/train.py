"""Train the eyelid network on data/eyelid-net/patches.npz.

python train.py --name s192 --steps 16000
runs/NAME/model.pt is the best step on people held out from training (perceptual distance), last.pt the last one.
People, not patches, are split into training and validation, so the validation faces are entirely new to the network.
"""
import argparse, copy, json, time
from pathlib import Path
import cv2, numpy as np, torch, torch.nn.functional as F
from model import EyelidNet, Critic
from eyes import SPAN

ROOT = Path(__file__).resolve().parent.parent / 'data/eyelid-net'
ZOOM = 1.5  # how much larger than a patch the saved crops are (prepare.py)
WIDTHS = {64: (32, 64, 128, 192), 128: (24, 48, 96, 160, 224), 192: (16, 32, 64, 128, 192, 224)}


def rnd(n, lo, hi, dev): return torch.rand(n, 1, 1, 1, device=dev) * (hi - lo) + lo


def crop(a, b, size, jitter, wide=1.0):
    """Cut the same patch from both, slightly shifted, zoomed, turned and stretched (as if the landmarks were a bit off).
    `wide`: up to this much more of the face around the eye."""
    n, dev = len(a), a.device
    j = lambda s: (torch.randn(n, device=dev) * s).clamp(-2.5 * s, 2.5 * s) if jitter else torch.zeros(n, device=dev)
    ang, z = j(0.05), torch.exp(j(0.07)) / ZOOM * (1 + (wide - 1) * torch.rand(n, device=dev)); ar = torch.exp(j(0.03))
    m = torch.stack([torch.stack([z * ar * ang.cos(), -z * ang.sin(), j(0.03)], 1), torch.stack([z * ang.sin(), z / ar * ang.cos(), j(0.03)], 1)], 1)
    g = F.affine_grid(m, (n, 3, size * 2, size * 2), align_corners=False)
    if jitter:  # other faces: the brow lower over the eye or higher above it, and everything a little out of shape
        low = lambda v: ((-0.12 * v - g[..., 1]) / (0.33 * v)).clamp(0, 1)
        t = low(1 / ZOOM); brow = rnd(n, -0.2, 0.2, dev)[:, 0] / ZOOM * (torch.rand(n, 1, 1, device=dev) < 0.6)
        bend = F.interpolate(torch.randn(n, 2, 5, 5, device=dev) * 0.025, size=g.shape[1:3], mode='bicubic', align_corners=True).permute(0, 2, 3, 1)
        g = g + bend - torch.stack([torch.zeros_like(t), brow * t * t * (3 - 2 * t)], -1)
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
    k = torch.where(torch.rand(n, 1, 1, device=dev) < 0.1, rnd(n, 0.3, 0.65, dev)[:, 0], k)  # nearly shut, as halfway through a blink
    g = torch.stack([x.expand(n, s, s), y * (1 + k * bump(0.85, 0.6, 0.6))], -1)
    a = F.grid_sample(a, g, mode='bilinear', padding_mode='border', align_corners=False)
    # recolor bright, unsaturated pixels (the white of the eye) more than the rest of the opening
    grey = 1 - (a.amax(1, keepdim=True) - a.amin(1, keepdim=True)) / (a.amax(1, keepdim=True) + 0.05)
    m = bump(0.7, 0.32, 0.35)[None, None] * (0.35 + 0.65 * grey) * (torch.rand(n, 1, 1, 1, device=dev) < 0.7)
    tint = torch.exp(torch.randn(n, 3, 1, 1, device=dev) * 0.12 + torch.randn(n, 1, 1, 1, device=dev) * 0.18)
    return (a * (1 + m * (tint - 1))).clamp(0, 1)


class Covers:
    """Hands and objects (hands.py) to put in front of the eye, in both pictures alike: the closed lid shows only where
    the open eye did, and whatever is in front of it stays exactly as it is."""
    PER_PATCH = SPAN * 0.09 / 0.24  # a patch measured in cover pictures: the outer eye corners are 9 cm apart, a picture spans 24 cm

    def __init__(self, dev, file='covers.npz'):
        d = np.load(ROOT / file); rgba = d['rgba']; r = np.random.default_rng(0); n = rgba.shape[1]
        # places to put on the eye: anywhere on the thing, but more often along its edge, and rarely down on the arm
        spots = []
        for v in rgba[..., 3]:
            edge = (v > 80) & (v < 200); inside = v > 200; edge[int(n * .8):] = False; inside[int(n * .8):] = False
            pick = lambda m, k: np.argwhere(m)[r.integers(0, m.sum(), k)] if m.any() else np.full((k, 2), n // 2)
            spots.append(np.concatenate([pick(edge, 40), pick(inside, 24)]))
        self.rgba = torch.from_numpy(rgba).permute(0, 3, 1, 2).to(dev)
        self.spots = torch.from_numpy(np.array(spots)).flip(-1).to(dev).float() / n * 2 - 1
        self.hand = torch.from_numpy(d['kind'] == 0).to(dev)
        lit = (rgba[..., 3:] > 200); self.tone = torch.from_numpy((rgba[..., :3] * lit).sum((1, 2)) / lit.sum((1, 2)) / 255).to(dev).float()

    def lay(self, a, b, share=0.5):
        """Returns both pictures and how much of each pixel is covered."""
        n, _, s, _ = a.shape; dev = a.device; k = torch.randint(len(self.rgba), (n,), device=dev)
        on = torch.rand(n, 1, 1, 1, device=dev) < share
        # which spot of the thing goes where in the patch, how it is turned, how close to the camera it is
        spot = self.spots[k, torch.randint(self.spots.shape[1], (n,), device=dev)]
        at = torch.randn(n, 2, device=dev) * torch.tensor([0.55, 0.45], device=dev)
        ang = torch.randn(n, device=dev) * 0.9 + (torch.rand(n, device=dev) < 0.25) * np.pi; z = self.PER_PATCH * torch.exp(torch.randn(n, device=dev) * 0.18 - 0.08)
        flip = torch.where(torch.rand(n, device=dev) < 0.5, 1., -1.)
        m = torch.stack([torch.stack([flip * z * ang.cos(), -flip * z * ang.sin()], 1), torch.stack([z * ang.sin(), z * ang.cos()], 1)], 1)
        m = torch.cat([m, (spot - (m @ at[..., None])[..., 0])[..., None]], 2)
        # a quick hand is smeared along its way
        way = F.normalize(torch.randn(n, 2, device=dev), dim=1) * (torch.rand(n, 1, device=dev) * 0.3 * (torch.rand(n, 1, device=dev) < 0.35))
        full = self.rgba[k].float() / 255; full = torch.cat([full[:, :3] * full[:, 3:], full[:, 3:]], 1); c = 0; steps = 9
        for t in torch.linspace(-0.5, 0.5, steps).tolist():
            mt = torch.cat([m[..., :2], m[..., 2:] + m[..., :2] @ (way * t)[..., None]], 2)
            c = c + F.grid_sample(full, F.affine_grid(mt, (n, 3, s, s), align_corners=False), mode='bilinear', padding_mode='zeros', align_corners=False) / steps
        c = c * on; rgb, alpha = c[:, :3], c[:, 3:]
        # a hand is about as light as the face it belongs to; sometimes it is somebody else's, or lit differently
        edge = torch.cat([a[..., :s // 8, :].flatten(2), a[..., -s // 8:, :].flatten(2)], 2).mean(2)
        own = torch.where(torch.rand(n, 1, device=dev) < 0.75, edge, edge[torch.randperm(n, device=dev)])
        gain = own / self.tone[k] * torch.exp(torch.randn(n, 1, device=dev) * 0.2 + torch.randn(n, 3, device=dev) * 0.05)
        rgb = torch.minimum(rgb * torch.where(self.hand[k][:, None], gain, torch.ones_like(gain))[..., None, None], alpha)
        # its shadow on the face
        r = 2 * (s // 16) + 1; shade = F.avg_pool2d(F.avg_pool2d(alpha, r, 1, r // 2), r, 1, r // 2)
        dx, dy = (int(v) for v in torch.randint(-s // 12, s // 12 + 1, (2,))); shade = 1 - rnd(n, -0.3, 0.6, dev).clamp(min=0) * torch.roll(shade, (dy, dx), (2, 3))
        put = lambda v: v * shade * (1 - alpha) + rgb
        return put(a), put(b), alpha


def hue(v, parts=16):
    """The color without the brightness, blurred. LPIPS hardly sees soft purple or green clouds on a lid; the eye does."""
    k = v.shape[-1] // parts; v = F.avg_pool2d(v, k, k // 2); grey = v.mean(1, keepdim=True)
    return (v - grey) / (grey.clamp(min=0) + 0.08)


def detail(v):
    """How much fine detail there is around each place, in two sizes, on a log scale. Where exactly each lash goes is anyone's
    guess, and the average of all guesses is a blur. This asks only for as much detail as the real thing has."""
    v = (v * v.new_tensor([.3, .59, .11])[None, :, None, None]).sum(1, keepdim=True); out = []; k = v.shape[-1] // 24
    for _ in range(2):
        low = F.avg_pool2d(F.pad(v, (1, 1, 1, 1), mode='replicate'), 3, 1)
        low = F.avg_pool2d(F.pad(low, (1, 1, 1, 1), mode='replicate'), 3, 1)
        out.append(F.interpolate((F.avg_pool2d((v - low) ** 2, 2 * (k // 2) + 1, k // 2, k // 4) + 4e-6).log() / 2, size=(24, 24), mode='bilinear')); v = low
    return torch.cat(out, 1)


def lines(v):
    """How strong the dark lines across the lid are, creases and lashes, in three widths. Not exactly where: a crease a little too
    high counts as right. Nobody can tell from an open eye where it will be, and pixel by pixel, painting none was the safe answer."""
    s = v.shape[-1]; v = v.mean(1, keepdim=True); v = v / (F.avg_pool2d(v, s // 6 * 2 + 1, 1, s // 6, count_include_pad=False) + 0.05); out = []
    for w in (s // 96, s // 48, s // 24):
        soft = F.avg_pool2d(F.pad(v, (2 * w, 2 * w, w // 2, w // 2), mode='replicate'), (2 * (w // 2) + 1, 4 * w + 1), 1); up = F.pad(soft, (0, 0, 2 * w, 2 * w), mode='replicate')
        line = (torch.minimum(up[:, :, :-4 * w], up[:, :, 4 * w:]) - soft).clamp(min=0)
        near = F.max_pool2d(line, (s // 16 * 2 + 1, 1), 1, (s // 16, 0)); out.append(F.avg_pool2d(near, s // 16))
    return torch.cat(out, 1)


def camera(a, b, soft_share=0.85, colored=0.2, sharper=0.3, bright=0., crisp=None):
    """Make both look like they came through the same poor camera: exposure, color cast, softness, side light, noise.
    Both get the very same noise. The network can't invent it, but it can leave the photo's own grain on the lid, which
    otherwise looks smoothed over between grainy skin. `bright`: share with far too much light. `crisp`: which ones stay sharp enough to see each lash."""
    n, _, s, _ = a.shape; dev = a.device
    gain = torch.exp(torch.randn(n, 3, 1, 1, device=dev) * 0.08) * torch.exp(torch.randn(n, 1, 1, 1, device=dev) * 0.3 - 0.05)
    gain = gain * torch.where(torch.rand(n, 1, 1, 1, device=dev) < 0.06, rnd(n, 0.04, 0.4, dev), 1.)  # hardly any light at all
    gamma = torch.exp(torch.randn(n, 1, 1, 1, device=dev) * 0.2)
    ramp = torch.linspace(-1, 1, s, device=dev)
    light = 1 + torch.randn(n, 1, 1, 1, device=dev) * 0.15 * ramp[None, None, None] + torch.randn(n, 1, 1, 1, device=dev) * 0.1 * ramp[None, None, :, None]
    over = torch.rand(n, 1, 1, 1, device=dev) < bright; gain = torch.where(over, gain.clamp(min=0.9) * rnd(n, 1.2, 2.4, dev), gain)  # a face by the window: the skin is white, the lid mostly too
    grey = rnd(n, -0.3, 0.35, dev).clamp(min=0)
    # now and then harsh light from one side, or colored light
    harsh = F.interpolate(torch.randn(n, 1, 3, 3, device=dev) * 0.5, size=(s, s), mode='bicubic', align_corners=True).exp()
    light = light * torch.where(torch.rand(n, 1, 1, 1, device=dev) < 0.25, harsh, 1.)
    # The eye, or one end of it, in the shadow of the brow or the nose. Much weaker in the answer: with the same shadow in both,
    # the network took a dark iris for a shadow and painted a black smudge on the lid.
    at = lambda sd: torch.randn(n, 1, 1, 1, device=dev) * sd
    dark = torch.exp(-((ramp[None, None, None] - at(0.45)) / rnd(n, 0.3, 0.9, dev)) ** 2 - ((ramp[None, None, :, None] - at(0.2)) / rnd(n, 0.25, 0.8, dev)) ** 2)
    dark = dark * rnd(n, 0.2, 0.65, dev) * (torch.rand(n, 1, 1, 1, device=dev) < 0.15)
    gain = gain * torch.where(torch.rand(n, 1, 1, 1, device=dev) < colored, torch.exp(torch.randn(n, 3, 1, 1, device=dev) * 0.6 - 0.3), 1.)
    # a room lit in one color, red more often than others: the other two channels are nearly dark, and noisy
    one = F.one_hot(torch.multinomial(torch.tensor([.55, .15, .3], device=dev).expand(n, 3), 1)[:, 0], 3).float()[..., None, None]
    party = torch.where(one > 0, rnd(n, 0.8, 1.5, dev), torch.exp(-rnd(n, 0.5, 2.8, dev) + torch.randn(n, 3, 1, 1, device=dev) * 0.2))
    gain = gain * torch.where(torch.rand(n, 1, 1, 1, device=dev) < colored / 2, party, 1.)
    def tone(v, shade):
        v = (v.clamp(1e-4, 1) ** gamma * gain * light * (1 - shade))
        v = v / (1 + (v - 0.9).clamp(min=0))  # soft highlight clipping
        return (v + (v.mean(1, keepdim=True) - v) * grey).clamp(0, 1)
    a, b = tone(a, dark), tone(b, dark * 0.35)
    # a hazy lens, a flat screen-lit face, a camera that brightens the dark: less contrast
    flat = torch.where(torch.rand(n, 1, 1, 1, device=dev) < 0.65, rnd(n, 0.35, 1, dev), 1.); lift = rnd(n, -0.08, 0.1, dev)
    near = lambda v: F.interpolate(F.avg_pool2d(v, s // 3), size=(s, s), mode='bicubic', align_corners=False)
    base = near(a); a, b = ((base + (v - base) * flat + lift * (1 - flat)).clamp(0, 1) for v in (a, b))
    # Softness: scale down and up again. Real photos have about a third of the fine detail of the generated ones, some only a
    # tenth, and an eye that is hard to make out must be closed too. The answer is a little sharper than the question.
    order = torch.randperm(n, device=dev); groups = [(p, 0.) for p in order.chunk(8)]
    if crisp is not None: groups = [(p, 0.) for p in order[~crisp[order]].chunk(8)] + [(p, 0.72) for p in order[crisp[order]].chunk(3)]
    for part, least in groups:
        if len(part) and torch.rand(()) < soft_share:
            k = 20 * (s / 20) ** float(torch.empty(()).uniform_(least, 0.97)); fine = k * (s / k) ** sharper
            soft = lambda v, k: F.interpolate(F.interpolate(v, size=(round(k), round(k)), mode='bilinear', antialias=True), size=(s, s), mode='bicubic', align_corners=False).clamp(0, 1)
            a[part], b[part] = soft(a[part], k), soft(b[part], fine)
    noise = torch.randn_like(a); noise = torch.where(torch.rand(n, 1, 1, 1, device=dev) < 0.5, noise, noise.mean(1, keepdim=True) * 1.7)
    coarse = F.avg_pool2d(F.pad(noise, (1, 1, 1, 1), mode='reflect'), 3, 1) * 2.2  # most cameras leave it in blots larger than a pixel
    noise = torch.where(torch.rand(n, 1, 1, 1, device=dev) < 0.6, coarse, noise) * rnd(n, -0.015, 0.04, dev).clamp(min=0)
    return (a + noise).clamp(0, 1), (b + noise).clamp(0, 1)


def cooler(opened, closed, shift):
    """The closed lids of light skin moved by `shift` in Lab, fading out towards the brow and the cheek."""
    s = closed.shape[1]; y, x = np.mgrid[0:s, 0:s]; X, Y = (x - s / 2) / s * 3, (y - s / 2) / s * 3  # the patches have a margin of a quarter on each side
    w = np.clip(1.6 * (1 - (X / 0.8) ** 2 - ((Y + 0.1) / 0.55) ** 2), 0, 1).astype(np.float32)[..., None]; out = closed.copy()
    for i, (o, c) in enumerate(zip(opened, closed)):
        skin = np.median(cv2.cvtColor(o[int(.7 * s):int(.85 * s), int(.3 * s):int(.7 * s)], cv2.COLOR_RGB2GRAY)); k = np.clip((skin - 90) / 50, 0, 1)
        if k > 0: out[i] = (cv2.cvtColor(cv2.cvtColor(c.astype(np.float32) / 255, cv2.COLOR_RGB2LAB) + np.float32(shift) * np.float32(k) * w, cv2.COLOR_LAB2RGB) * 255).clip(0, 255).round()
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--name', required=True); p.add_argument('--size', type=int, default=192); p.add_argument('--steps', type=int, default=16000)
    p.add_argument('--batch', type=int, default=64); p.add_argument('--lr', type=float, default=2e-4); p.add_argument('--gan', type=float, default=0.15)
    p.add_argument('--gan-start', type=float, default=0.25); p.add_argument('--minutes', type=float, default=1e9); p.add_argument('--check', type=int, default=1000)
    p.add_argument('--covers', type=float, default=0.5, help='share of patches with a hand or object in front')
    p.add_argument('--shut', type=float, default=0, help='share of patches where the eye is closed already and stays as it is. With 3% or more the network left narrow eyes with dark lashes alone, taking them for closed')
    p.add_argument('--half', type=float, default=0.3, help='share of patches where the eye is on its way down')
    p.add_argument('--add', action='store_true', help='a network that adds to the photo, as before (model.py)')
    p.add_argument('--data', default='patches384.npz')
    p.add_argument('--l1', type=float, default=2, help='weight of the difference of each pixel, which blurs what cannot be known')
    p.add_argument('--low', type=float, default=3, help='weight of the same difference between blurred pictures, which does not')
    p.add_argument('--detail', type=float, default=0.12, help='weight of having as much fine detail as the real thing')
    p.add_argument('--match', type=float, default=1.0, help='weight of looking like the real thing to the critic, layer by layer')
    p.add_argument('--soft', type=float, default=0.85); p.add_argument('--sharper', type=float, default=0.3); p.add_argument('--colored', type=float, default=0.2)
    p.add_argument('--wide', type=float, default=1.35, help='show up to this much more of the face around the eye')
    p.add_argument('--hue', type=float, default=1.5, help='weight of the loss against patches of wrong color')
    p.add_argument('--lines', type=float, default=0, help='weight of having lines as strong as the real ones, about where they are: creases and lashes')
    p.add_argument('--first', type=float, default=0, help='share of patches from the pairs drawn with the eyes closed first (generate.py --closed-first): pale lashes, creases')
    p.add_argument('--pale', type=float, default=0, help='share of patches from the fifth with the palest closed lashes, whoever they are of')
    p.add_argument('--even', action='store_true', help='people with very dark skin: only the pairs closed from the open photo (generate.py --again), not those drawn closed first, and the others with dark skin twice as often. Drawn closed first, Qwen gives them lines across the lid twice as deep as other people\'s, at every age, and the network did the same to everybody with dark skin')
    p.add_argument('--proof', type=float, metavar='BROW', help='pale lashes only where the open eye proves them: brows less than BROW darker than the skin (0.3; 0: never), in pictures sharp enough to see them. The other pale ones are left out. In doubt lashes are dark, as nearly everybody\'s')
    p.add_argument('--bright', type=float, default=0, help='share of patches with far too much light')
    p.add_argument('--lid', type=float, nargs=3, default=(0, 0, 0), metavar=('L', 'a', 'b'), help='shift of the answer on the lids of light skin: generated lids are lighter and pinker than real ones (real.py)')
    p.add_argument('--resume', help='start from these weights: RUN/last.pt')
    a = p.parse_args()
    dev = 'cuda'; torch.manual_seed(0); torch.backends.cudnn.benchmark = True
    z = np.load(ROOT / a.data); d = {k: z[k] for k in z.files}; person = d['who'] // 2
    if any(a.lid): d['closed'] = cooler(d['open'], d['closed'], a.lid)
    held = np.where(person < 3000, person, (person - 3000) // 3) % 12 == 0  # from 3000 on every third person is fair, every third very dark: hold out some of each
    load = lambda k, m: torch.from_numpy(d[k][m]).permute(0, 3, 1, 2)
    A, B, VA, VB = load('open', ~held).to(dev), load('closed', ~held).to(dev), load('open', held).to(dev), load('closed', held).to(dev)
    # the pictures with the eyes on their way down: what they become is the closed photo, or themselves if closed already
    row = np.full(len(held), -1); row[~held] = np.arange((~held).sum()); of = d['half_of']; sh = d['half_shut'].astype(bool); hh = held[of]
    H = torch.from_numpy(d['half']).permute(0, 3, 1, 2); T = lambda m: torch.from_numpy(np.flatnonzero(m))
    LID, WINK, VLID = H[T(~hh & ~sh)].to(dev), H[T(~hh & sh)].to(dev), H[T(hh & ~sh)].to(dev)
    LID_OF = torch.from_numpy(row[of[~hh & ~sh]]).to(dev); VLID_TO = torch.from_numpy(d['closed'][of[hh & ~sh]]).permute(0, 3, 1, 2).to(dev)
    if not a.shut:  # a closed eye becomes a closed eye like any other, so that there is never a reason to change nothing
        LID, LID_OF, WINK = torch.cat([LID, WINK]), torch.cat([LID_OF, torch.from_numpy(row[of[~hh & sh]]).to(dev)]), WINK[:0]
    NEW, OLD = (torch.from_numpy(np.flatnonzero(m[~held])).to(dev) for m in (person >= 3000, person < 3000)); print(f'{len(NEW)} patches drawn closed first, {len(OLD)} others')
    odds, old_odds = torch.ones(len(NEW), device=dev), torch.ones(len(OLD), device=dev)
    if a.even:
        from traits import grey, SKIN
        first = lambda q: (q >= 3000) & (q < 4200) & (q % 3 == 1)  # as in generate.sleeper, before PALE_FROM and AGAIN
        odds = torch.from_numpy(~first(person[~held][NEW.cpu().numpy()])).float().to(dev)
        dark = np.array([grey(v)[SKIN].mean() for v in d['open'][~held][OLD.cpu().numpy()]]) < 110; old_odds = torch.from_numpy(1. + dark).float().to(dev)
        print(f'{int((odds == 0).sum())} closed-first patches with very dark skin left out, {dark.sum()} others with dark skin twice as often')
    if a.pale or a.proof is not None:
        from traits import lashes
        dark = np.array([lashes(v)[0] for v in d['closed'][~held]]); pale = dark < np.percentile(dark, 20); q = person[~held]
        if a.even: pale &= ~first(q)
        if a.proof is not None:
            from real import fringe; from traits import brow
            mid = lambda v: cv2.resize(v[64:320, 64:320], (192, 192), interpolation=cv2.INTER_AREA)
            dark = np.nan_to_num(np.array([fringe(mid(v))[0] for v in d['closed'][~held]]), nan=99); light = np.array([brow(v) for v in d['open'][~held]]) < a.proof; thin = dark < 40
            pale = thin & light; out = torch.from_numpy(np.flatnonzero(thin & ~light)).to(dev); odds[torch.isin(NEW, out)] = 0; old_odds[torch.isin(OLD, out)] = 0
            CRISP = torch.from_numpy(thin).to(dev); print(f'{int(pale.sum())} pale patches with pale brows, {len(out)} with dark ones left out')
        PALE = torch.from_numpy(np.flatnonzero(pale)).to(dev)
        print(f'lashes: darker than the skin by {np.percentile(dark, [5, 20, 50, 95]).round(2)}, {len(PALE)} pale patches')
    print(f'{len(LID)} on their way down, {len(WINK)} winks', flush=True); del H, d
    print(f'{len(A)} training patches, {len(VA)} from {len(set(person[held]))} held-out people', flush=True)
    import lpips
    percep = lpips.LPIPS(net='vgg', verbose=False).to(dev).eval().requires_grad_(False)
    net = EyelidNet(a.size, WIDTHS[a.size], blend=not a.add).to(dev).to(memory_format=torch.channels_last); 
    if a.resume: net.load_state_dict(torch.load(ROOT / 'runs' / a.resume, map_location=dev, weights_only=True)['ema'])
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    critic = Critic().to(dev); covers = Covers(dev) if a.covers else None
    og = torch.optim.AdamW(net.parameters(), a.lr, betas=(0.9, 0.99), weight_decay=1e-3)
    od = torch.optim.Adam(critic.parameters(), 2e-4, betas=(0.5, 0.99))
    sched = torch.optim.lr_scheduler.OneCycleLR(og, a.lr, total_steps=a.steps, pct_start=0.05, final_div_factor=50)
    va, vb = crop(VA.float() / 255, VB.float() / 255, a.size, False)
    if covers: ca, cb, _ = covers.lay(va, vb, 1); va, vb = torch.cat([va, ca]), torch.cat([vb, cb])  # half without, half with something in front
    la, lb = crop(VLID.float() / 255, VLID_TO.float() / 255, a.size, False)
    best = [9]
    W = 0.15 + net.window; hue_w = F.avg_pool2d(W, a.size // 16, a.size // 32)
    out = ROOT / 'runs' / a.name; out.mkdir(parents=True, exist_ok=True)
    up = lambda v: v if a.size >= 128 else F.interpolate(v, scale_factor=2, mode='bilinear')

    def validate(step, extra=''):
        with torch.no_grad(), torch.autocast(dev, torch.bfloat16):
            y = torch.cat([ema(v) for v in va.split(32)])
        y = y.float().clamp(0, 1); mask = ema.window
        l1 = ((y - vb).abs() * mask).sum() / (mask.sum() * 3 * len(y)); base = ((va - vb).abs() * mask).sum() / (mask.sum() * 3 * len(y))
        with torch.no_grad():
            lp = torch.cat([percep(up(s) * 2 - 1, up(t) * 2 - 1).flatten() for s, t in zip(y.split(16), vb.split(16))]).mean()
            run = lambda v: torch.cat([ema(s) for s in v.split(16)]).float().clamp(0, 1)
            lid = torch.cat([percep(up(run(s)) * 2 - 1, up(t) * 2 - 1).flatten() for s, t in zip(la.split(16), lb.split(16))]).mean() if len(la) else torch.zeros(())
            n = len(VA); inside = F.interpolate(mask, size=(24, 24), mode='area') > 0.9
            sharp = lambda s, t: float((detail(s) - detail(t)).masked_select(inside.expand(len(s), 2, 24, 24)).view(len(s), 2, -1).mean((0, 2)).exp()[0])
            crisp = sharp(y[:n], vb[:n]); again = float(((run(vb[:n]) - vb[:n]).abs() * mask).sum() / (mask.sum() * 3 * n))
        k = min(16, len(y)); idx = torch.linspace(0, len(y) - 1, k).long()
        img = torch.cat([torch.cat(list(v[idx]), 2) for v in (va, y, vb)], 1)
        img = F.interpolate(img[None], scale_factor=1 if a.size >= 128 else 2, mode='nearest')[0]
        from PIL import Image
        Image.fromarray((img * 255).round().byte().permute(1, 2, 0).cpu().numpy()).save(out / 'val.jpg', quality=92)
        save = lambda f: torch.save({'config': net.config, 'ema': ema.state_dict(), 'step': step}, out / f)
        save('last.pt')
        if step and float(lp) < best[0]: best[0] = float(lp); save('model.pt')
        rec = dict(step=step, l1=round(float(l1), 4), unchanged_l1=round(float(base), 4), lpips=round(float(lp), 4), lpips_half=round(float(lid), 4), detail=round(crisp, 3), closed_changes=round(again, 4), minutes=round((time.time() - t0) / 60, 1))
        with open(out / 'log.jsonl', 'a') as f: f.write(json.dumps(rec) + '\n')
        print(rec, extra, flush=True)

    broken = 0; t0 = time.time(); gan_from = int(a.steps * a.gan_start)
    for step in range(a.steps + 1):
        if step % a.check == 0 or step == a.steps or time.time() - t0 > a.minutes * 60:
            validate(step)
            if step == a.steps or time.time() - t0 > a.minutes * 60: break
        i = torch.randint(len(A), (a.batch,), device=dev)
        if a.first and len(NEW): m = torch.rand(a.batch, device=dev) < a.first; i = torch.where(m, NEW[torch.multinomial(odds, a.batch, replacement=True)], OLD[torch.multinomial(old_odds, a.batch, replacement=True)])
        if a.pale: m = torch.rand(a.batch, device=dev) < a.pale; i = torch.where(m, PALE[torch.randint(len(PALE), (a.batch,), device=dev)], i)
        x, y = A[i], B[i]; crisp = CRISP[i] if a.proof is not None else None; u = torch.rand(len(i), 1, 1, 1, device=dev); kind = torch.where(u < a.shut, 0, torch.where(u < a.shut + a.half, 1, 2))
        if len(LID):
            m = kind.flatten() == 1; j = torch.randint(len(LID), (int(m.sum()),), device=dev); x[m] = LID[j]; y[m] = B[LID_OF[j]]
            if a.proof is not None: crisp[m] = CRISP[LID_OF[j]]
        if len(WINK):
            m = (kind.flatten() == 0) & (torch.rand(len(i), device=dev) < 0.4); y[m] = WINK[torch.randint(len(WINK), (int(m.sum()),), device=dev)]
        x, y = crop(x.float() / 255, y.float() / 255, a.size, True, a.wide)
        x = torch.where(kind == 0, y, disguise(x))  # an eye that is already closed stays as it is
        x, y, _ = covers.lay(x, y, a.covers) if covers else (x, y, None)
        x, y = camera(x, y, a.soft, a.colored, a.sharper, a.bright, crisp)
        with torch.autocast(dev, torch.bfloat16):
            g = net(x.to(memory_format=torch.channels_last), *([] if a.add else [True]))
        if not a.add: g, gate = g
        g = g.float()
        small = lambda v: F.avg_pool2d(v, a.size // 32)
        loss = ((g - y).abs() * W).mean() * a.l1 + ((small(g) - small(y)).abs() * small(W)).mean() * a.low + percep(up(g) * 2 - 1, up(y) * 2 - 1).mean() * 0.8
        loss = loss + ((hue(g) - hue(y)).abs() * hue_w).mean() * a.hue
        loss = loss + ((hue(g, 64) - hue(y, 64)).abs() * F.avg_pool2d(W, a.size // 64, a.size // 128)).mean() * a.hue / 3  # and no colored specks
        if not a.add:  # show it where to paint: where the closed eye differs from the open one. Without this the gate shuts for good early on
            r = a.size // 32 * 2 + 1; there = F.avg_pool2d(F.max_pool2d((x - y).abs().amax(1, keepdim=True), r, 1, r // 2), r, 1, r // 2)
            guide = F.binary_cross_entropy_with_logits(gate.float(), ((there - 0.06) / 0.08).clamp(0, 1), reduction='none')
            loss = loss + (guide * net.window).mean() * (0.3 if step < a.steps // 4 else 0.03)
        if a.lines: loss = loss + ((lines(g) - lines(y)).abs() * F.interpolate(W, size=(16, 16), mode='area')).mean() * a.lines
        if step >= gan_from: loss = loss + ((detail(g) - detail(y)).abs() * F.interpolate(W, size=(24, 24), mode='area')).mean() * a.detail
        if step >= gan_from:
            says, sees = critic(x, g, True)
            with torch.no_grad(): _, real = critic(x, y, True)
            loss = loss - a.gan * says.mean() + a.match * sum((p - q).abs().mean() for p, q in zip(sees, real)) / len(real)
        og.zero_grad(set_to_none=True); loss.backward(); size = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        if not torch.isfinite(size):
            broken += 1; print('step', step, 'broken', {k: float(v) for k, v in dict(loss=loss, low=g.min(), high=g.max()).items()}, flush=True)
            if broken > 20: raise SystemExit('the training broke')
            sched.step(); continue
        og.step(); sched.step()
        if step >= gan_from - 500:
            od.zero_grad(set_to_none=True)
            dl = F.relu(1 - critic(x, y)).mean() + F.relu(1 + critic(x, g.detach())).mean(); dl.backward(); od.step()
        with torch.no_grad():
            k = min(0.999, (step + 1) / (step + 10))
            for e, q in zip(ema.parameters(), net.parameters()): e.lerp_(q, 1 - k)


if __name__ == '__main__':
    main()
