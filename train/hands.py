"""Render things that get in front of an eye: hands in random poses, and plain objects. RGBA, all at one scale.

The hand is the GNM Body model (Apache 2.0) with a synthetic skin texture, see bench/gnm/hand.py. train.py lays these
over both pictures of a pair, so that the network learns to leave whatever covers the eye alone. The photographed hands
in bench/hands are not used here: they are kept for testing (fingers.py).

bench/gnm/python.sh train/hands.py [--count 320] [--sheet]
"""
import argparse, sys
from pathlib import Path
import cv2, moderngl as gl, numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'bench/gnm'))
from hand import Hand  # noqa: E402

N, SPAN = 512, 0.24  # pixels, and the metres they cover. The outer eye corners are about 0.09 m apart
VS = '''#version 330
in vec3 pos, norm, neutral; in float back; uniform float span; out vec3 n, p; out vec2 q; out float b;
void main(){ n=norm; b=back; p=neutral; q=.5+(neutral.xy-vec2(.01,.085))*vec2(4.,-4.);
  gl_Position=vec4(pos.xy*2./span*vec2(1.,-1.),-pos.z*3.,1.); }'''
FS = '''#version 330
in vec3 n, p; in vec2 q; in float b; uniform sampler2D tex; uniform vec3 sun; uniform float ambient, shine; out vec4 o;
float h(vec3 v){ v=fract(v*.1031); v+=dot(v,v.yzx+33.33); return fract((v.x+v.y)*v.z); }
float noise(vec3 v){ vec3 i=floor(v),f=fract(v); f=f*f*(3.-2.*f); float r=0.;
  for(int k=0;k<8;k++){ vec3 c=vec3(k&1,(k>>1)&1,k>>2); vec3 w=mix(1.-f,f,c); r+=w.x*w.y*w.z*h(i+c); } return r; }
void main(){
  vec3 N=normalize(n), back=texture(tex,q).rgb;
  // the texture was photographed from the back of the hand; the other side gets plain, slightly redder, creased skin
  float crease=noise(p*vec3(90.,420.,90.));
  vec3 palm=vec3(.80,.56,.45)*(.9+.14*noise(p*60.)+.08*noise(p*700.))*(1.-.14*smoothstep(.72,.9,crease));
  // b: whether this is the back of the hand, from the mesh at rest
  vec3 base=mix(palm,back,smoothstep(.0,.12,back.r-back.b)*smoothstep(.05,.45,b));
  float d=max(0.,dot(N,sun)), rim=pow(1.-abs(N.z),2.);
  o=vec4(base*(ambient+(1.1-ambient)*d)*(1.-.25*rim)+shine*pow(max(0.,dot(N,normalize(sun+vec3(0,0,1)))),24.),1.); }'''


def pose(hand, curl, spread, thumb):
    """Like Hand.pose, with every finger bent on its own (0 = straight, 1 = into the palm)."""
    r = np.tile(np.eye(3), (21, 1, 1)); t = hand.joints.astype(float).copy()
    rot = lambda x, z: Rotation.from_euler('xyz', [x, 0, z], degrees=True).as_matrix()
    for i in range(1, 21):
        p = hand.parents[i]; f, bone = divmod(i - 1, 4)
        flex = (thumb * [18, 25, 30, 0][bone]) if f == 0 else curl[f - 1] * [72, 88, 55, 0][bone]
        r[i] = r[p] @ rot(-flex, [-20, -13, -4, 6, 17][f] * spread if bone == 0 else 0)
        t[i] = t[p] + r[p] @ (hand.joints[i] - hand.joints[p])
    trans = t - np.einsum('ijk,ik->ij', r, hand.joints)
    return np.einsum('ijk,ik->ij', (hand.weight @ r.reshape(21, 9)).reshape(-1, 3, 3), hand.rest) + hand.weight @ trans


def fingers(rng):
    """How far each finger is bent: a flat hand, pointing, a V sign, a fist, or anything in between."""
    kind = rng.choice(['flat', 'point', 'two', 'fist', 'loose', 'any'], p=[.27, .23, .1, .07, .2, .13])
    small = lambda: rng.uniform(0, .18, 4)
    bent = lambda: rng.uniform(.7, 1, 4)
    if kind == 'flat': c = small()
    elif kind == 'point': c = bent(); c[0] = rng.uniform(0, .2)
    elif kind == 'two': c = bent(); c[:2] = rng.uniform(0, .2, 2)
    elif kind == 'fist': c = bent()
    elif kind == 'loose': c = rng.uniform(.15, .5) + rng.uniform(-.1, .1, 4)
    else: c = rng.uniform(0, 1, 4)
    return c.clip(0, 1)


def thing(rng):
    """A flat object: a pen, a cup, a phone, a sleeve. Straight or round edges, any color, some pattern on it."""
    n = N * 2; mask = np.zeros((n, n), np.uint8); c = n / 2
    w, h = np.exp(rng.uniform(np.log(.04), np.log(.7), 2)) * n
    if rng.random() < .35: cv2.ellipse(mask, (int(c), int(c)), (int(w / 2) + 8, int(h / 2) + 8), 0, 0, 360, 255, -1)
    else:
        r = min(w, h) * rng.uniform(0, .45); x0, x1, y0, y1 = (int(v) for v in (c - w / 2 + r, c + w / 2 - r, c - h / 2 + r, c + h / 2 - r))
        cv2.rectangle(mask, (x0, y0), (x1, y1), 255, -1)
        if r > 1: mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(r) + 1,) * 2))
    y, x = np.mgrid[0:n, 0:n] / n
    a = rng.uniform(0, 2 * np.pi); ramp = np.cos(a) * x + np.sin(a) * y
    one, two = rng.uniform(.03, .95, 3), rng.uniform(.03, .95, 3)
    if rng.random() < .5: two = (one * rng.uniform(.6, 1.3)).clip(0, 1)
    f = rng.choice([0, rng.uniform(4, 60)]); mix = (np.sin(ramp * f * 6.28) > rng.uniform(-.8, .8)).astype(float) if f else ramp - ramp.min()
    img = one + (two - one) * mix[..., None]
    img = img * (1 + (cv2.resize(rng.normal(0, 1, (48, 48)), (n, n), interpolation=cv2.INTER_CUBIC) * rng.uniform(0, .12))[..., None])
    return np.dstack([img.clip(0, 1) * 255, mask]).astype(np.uint8)


def shrink(rgba):
    """Half the size, with soft edges and no dark fringe."""
    v = rgba.astype(np.float32); v[..., :3] *= v[..., 3:] / 255
    v = cv2.resize(v, (N, N), interpolation=cv2.INTER_AREA)
    v[..., :3] = np.where(v[..., 3:] > 1, v[..., :3] * 255 / np.maximum(v[..., 3:], 1), 0)
    return v.round().clip(0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--count', type=int, default=320); ap.add_argument('--things', type=int, default=60); ap.add_argument('--sheet', action='store_true')
    args = ap.parse_args(); rng = np.random.default_rng(7)
    import os; os.chdir(ROOT)
    hand = Hand(); ctx = gl.create_standalone_context(backend='egl')
    tex = cv2.imread('data/gnm/stress/hand.png')[..., ::-1]
    texture = ctx.texture(tex.shape[1::-1], 3, np.ascontiguousarray(tex).tobytes()); texture.build_mipmaps(); texture.use(0)
    fbo = ctx.simple_framebuffer((2 * N, 2 * N), components=4, samples=4); out = ctx.simple_framebuffer((2 * N, 2 * N), components=4)
    prog = ctx.program(vertex_shader=VS, fragment_shader=FS)
    rest = hand.normals(hand.guide.astype('f'))[:, 2]
    ctx.enable(gl.DEPTH_TEST); made = []
    for k in range(args.count):
        v = pose(hand, fingers(rng), rng.uniform(-.3, 1), rng.uniform(0, 1))
        # seen from the back or the palm, tipped towards the camera, sometimes edge on
        turn = rng.choice([0, 180]) + rng.normal(0, 28)
        R = Rotation.from_euler('yx', [turn, rng.normal(0, 22)], degrees=True).as_matrix(); v = (v - [0, .09, 0]) @ R.T
        n = hand.normals(v); f = hand.faces.ravel()
        data = np.c_[v, n, hand.guide, rest][f].astype('f')
        vao = ctx.vertex_array(prog, [(ctx.buffer(data.tobytes()), '3f 3f 3f 1f', 'pos', 'norm', 'neutral', 'back')])
        sun = np.array([rng.normal(0, .8), rng.normal(.4, .7), rng.uniform(.3, 1.2)]); sun /= np.linalg.norm(sun)
        prog['sun'].value = tuple(sun); prog['ambient'].value = rng.uniform(.35, .85); prog['shine'].value = rng.choice([0, rng.uniform(0, .18)])
        prog['span'].value = SPAN
        fbo.use(); fbo.clear(0, 0, 0, 0); vao.render(); ctx.copy_framebuffer(out, fbo); vao.release()
        made.append(shrink(np.frombuffer(out.read(components=4), np.uint8).reshape(2 * N, 2 * N, 4)))
    made += [shrink(thing(rng)) for _ in range(args.things)]
    made = np.array(made); kind = np.array([0] * args.count + [1] * args.things)
    np.savez(ROOT / 'data/eyelid-net/covers.npz', rgba=made, kind=kind, span=SPAN)
    print(made.shape, f'{made.nbytes / 1e6:.0f} MB, covered share {np.mean(made[..., 3] > 127):.2f}')
    if args.sheet:
        pick = list(range(0, 32)) + list(range(args.count, args.count + min(8, args.things)))
        cells = [cv2.resize((made[i][..., :3] * (a := made[i][..., 3:] / 255.) + np.array([60, 90, 110]) * (1 - a)).astype(np.uint8), (200, 200), interpolation=cv2.INTER_AREA) for i in pick]
        cv2.imwrite(str(ROOT / 'data/eyelid-net/covers.jpg'), np.concatenate([np.concatenate(cells[r:r + 8], 1) for r in range(0, len(cells), 8)])[..., ::-1])


if __name__ == '__main__':
    main()
