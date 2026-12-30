"""The eyelid network: a small U-Net that redraws one eye patch with the eye closed.

No normalization layers and only ops that every WebGPU runtime has (conv, SiLU, sigmoid, depth-to-space, concat). The
change is multiplied by a soft window that reaches zero at the patch border, so the result always joins up with the photo.

With `blend` the network paints the lid and says where to use it. Without, it says what to add to the photo, which has to
cancel the open eye exactly: a pale dot stayed on the lid where the pupil had been.
"""
import torch
from torch import nn
import torch.nn.functional as F


def window(size):
    """1 around the eye, fading smoothly to 0 before the border."""
    a = (torch.arange(size) + 0.5) / size * 2 - 1
    y, x = torch.meshgrid(a, a, indexing='ij')
    r = torch.sqrt((x / 0.97) ** 2 + ((y + 0.04) / 0.86) ** 2)
    t = ((1 - r) / 0.32).clamp(0, 1)
    return (t * t * (3 - 2 * t))[None, None]


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.a, self.b = nn.Conv2d(c, c, 3, padding=1), nn.Conv2d(c, c, 3, padding=1)
        nn.init.zeros_(self.b.weight); nn.init.zeros_(self.b.bias)

    def forward(self, x):
        return x + self.b(F.silu(self.a(F.silu(x))))


class EyelidNet(nn.Module):
    def __init__(self, size=128, widths=(24, 48, 96, 160, 224), depth=2, blend=False):
        super().__init__()
        self.config = dict(size=size, widths=tuple(widths), depth=depth, blend=blend); self.blend = blend
        self.inp = nn.Conv2d(3, widths[0], 3, padding=1)
        self.enc = nn.ModuleList(nn.Sequential(*[Block(c) for _ in range(depth)]) for c in widths)
        self.down = nn.ModuleList(nn.Conv2d(a, b, 2, stride=2) for a, b in zip(widths, widths[1:]))
        self.up = nn.ModuleList(nn.Conv2d(b, a * 4, 1) for a, b in zip(widths, widths[1:]))
        self.join = nn.ModuleList(nn.Conv2d(a * 2, a, 1) for a in widths[:-1])
        self.dec = nn.ModuleList(nn.Sequential(*[Block(c) for _ in range(depth)]) for c in widths[:-1])
        self.out = nn.Conv2d(widths[0], 4 if blend else 3, 3, padding=1)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)
        if blend:
            for c in self.up:  # the four pixels made from one start out alike, or their differences show up as a grid
                c.weight.data = c.weight.data[::4].repeat_interleave(4, 0); c.bias.data = c.bias.data[::4].repeat_interleave(4)
        self.register_buffer('window', window(size), persistent=False)

    def forward(self, x, where=False):
        """x and the result: N x 3 x size x size, RGB in 0..1."""
        h = self.inp(x * 2 - 1); skips = []
        for i, enc in enumerate(self.enc):
            h = enc(h)
            if i < len(self.down):
                skips.append(h); h = self.down[i](h)
        for i in reversed(range(len(self.up))):
            h = F.pixel_shuffle(self.up[i](h), 2)
            h = self.dec[i](self.join[i](torch.cat([h, skips[i]], 1)))
        h = self.out(F.silu(h))
        if self.blend:  # painting starts from the average color, which is nearer to a lid than the open eye is (from grey, it learned to paint nothing)
            y = x + (h[:, :3] + x.mean((2, 3), keepdim=True) - x) * (torch.sigmoid(h[:, 3:]) * self.window)
            return (y, h[:, 3:]) if where else y
        return x + h * self.window


class Critic(nn.Module):
    """Patch discriminator, sees the open eye next to the real or generated closed one."""
    def __init__(self, c=48):
        super().__init__()
        sn = nn.utils.spectral_norm; layers = []; i = 6
        for o, s in ((c, 2), (c * 2, 2), (c * 4, 2), (c * 4, 1)):
            layers += [sn(nn.Conv2d(i, o, 4, s, 1)), nn.LeakyReLU(0.2)]; i = o
        self.net = nn.Sequential(*layers, sn(nn.Conv2d(i, 1, 3, 1, 1)))

    def forward(self, x, y, layers=False):
        h = torch.cat([x, y], 1) * 2 - 1; seen = []
        for layer in self.net:
            h = layer(h)
            if isinstance(layer, nn.LeakyReLU): seen.append(h)
        return (h, seen) if layers else h


if __name__ == '__main__':
    for size, w in ((64, (32, 64, 128, 192)), (128, (24, 48, 96, 160, 224))):
        m = EyelidNet(size, w); n = sum(p.numel() for p in m.parameters())
        x = torch.rand(2, 3, size, size); assert torch.equal(m(x), x)  # starts as "change nothing"
        print(size, w, f'{n / 1e6:.2f}M parameters, {n * 2 / 1e6:.1f} MB as float16')
