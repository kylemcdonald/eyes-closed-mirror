import numpy as np


def drawing(n):
    """Two drawings of an eye, the same as in public/eyelids.js: the browser checks its GPU against the answers saved here."""
    a = (np.arange(n) + 0.5) / n * 2 - 1; v, u = np.meshgrid(a, a, indexing='ij'); x = np.zeros((2, 3, n, n), np.float32)
    for e in range(2):
        r = np.hypot(u / 0.45, v / (0.16 if e else 0.22))
        for c in range(3): x[e, c] = np.where(np.hypot(u, v) < 0.14, 0.1, np.where(r < 1, 0.8, 0.6 + 0.1 * v)) * (1 - 0.15 * c) * (0.7 if e else 1)
    return x
