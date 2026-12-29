"""Contact sheet of pairs, open above closed.  python sheet.py OUT.jpg ID [ID ...]"""
import sys
from pathlib import Path
from PIL import Image
P = Path(__file__).resolve().parent.parent / 'data/eyelid-net/pairs'
ids = [f'{int(i):05d}' for i in sys.argv[2:]]; cols = min(len(ids), 8); N = 320
s = Image.new('RGB', (cols * N, -(-len(ids) // cols) * N * 2))
for k, i in enumerate(ids):
    for r, t in enumerate(('open', 'closed')):
        s.paste(Image.open(P / f'{i}-{t}.jpg').resize((N, N), Image.LANCZOS), (k % cols * N, (k // cols * 2 + r) * N))
s.save(sys.argv[1], quality=88)
