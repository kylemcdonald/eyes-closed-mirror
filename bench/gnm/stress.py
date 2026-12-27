"""Repeat clean trajectories under changing illumination and true 3D occlusion."""

import argparse
import shutil
import subprocess
import urllib.request

import cv2
import moderngl as gl
import numpy as np
from hand import DIR, Hand, rot
from head import ROOT
from render import CAMERA, SIZE
from scipy.interpolate import PchipInterpolator
from sequence import COUNT, FPS, motion
from surface import Surface, load_rgb

# Scene, backdrop, azimuth, key strength, moving blinds, veiling glare, hands.
SCENES = {
    "01": ("Hard window shadows", "artist_workshop", 0.33, 1.0, 0.85, 0, 0),
    "02": ("Backlight and lost contrast", "reading_room", 0.19, 0.40, 0, 1.0, 0),
    "03": ("Fingers across the eyes", "artist_workshop", 0.63, 0.49, 0, 0, 1),
    "04": ("Two palms and head motion", "modern_evening_street", 0.43, 0.62, 0, 0.12, 2),
    "05": ("Fast reach in direct sun", "reading_room", 0.78, 0.95, 0.5, 0.22, 1),
    "06": ("Glare, shadows and two hands", "artist_workshop", 0.9, 0.77, 0.35, 0.76, 2),
}
HAND_VS = """#version 330
in vec3 pos, norm, neutral;
uniform vec2 center;
uniform float camera, focal;
out vec3 n;
out vec2 q;
void main(){
    n=norm;
    q=.5+(neutral.xy-vec2(.01,.085))*vec2(4.,-4.);
    float z=camera-pos.z;
    gl_Position=vec4((pos.xy-center)*vec2(2.,-2.)*focal,z-.64,z);
}
"""
HAND_FS = """#version 330
in vec3 n;
in vec2 q;
uniform sampler2D tex;
uniform vec3 tint;
layout(location=0) out vec4 col;
layout(location=1) out vec4 info;
layout(location=2) out vec4 normalMap;
void main(){
    vec3 N=normalize(n);
    vec3 base=texture(tex,q).rgb;
    float skin=smoothstep(.0,.12,base.r-base.b)*smoothstep(0.,.52,N.z);
    base=mix(vec3(.785,.555,.425),base,skin);
    col=vec4(base*tint*(.79+.19*N.z+.08*N.y),1.);
    info=vec4(0.,0.,6.,0.);
    normalMap=vec4(.5+.5*N,1.);
}
"""
SHADOW_VS = """#version 330
uniform mat3 light;
in vec3 pos;
void main(){
    vec3 p=light*(pos-vec3(0,.29,.10));
    gl_Position=vec4(p*vec3(3.4,3.4,-2.5),1.);
}
"""
POST_VS = """#version 330
out vec2 uv;
void main(){
    uv=vec2((gl_VertexID<<1)&2,gl_VertexID&2);
    gl_Position=vec4(uv*2.-1.,0.,1.);
}
"""
POST_FS = """#version 330
in vec2 uv;
uniform sampler2D base, normalTex, env, sceneZ;
uniform sampler2DShadow shadow;
uniform float key, blinds, wash, t, camera, focal, azimuth;
uniform vec2 center;
uniform mat3 light;
out vec4 outColor;
float noise(vec2 p){
    vec3 p3=fract(vec3(p.xyx)*.1031);
    p3+=dot(p3,p3.yzx+33.33);
    return fract((p3.x+p3.y)*p3.z);
}
void main(){
    float depth=texture(sceneZ,uv).r;
    vec3 color;
    vec2 xy=(uv-.5)*vec2(1.,-1.)/focal;
    if (depth>=1.) {
        // Small camera pans relative to a distant HDR environment.
        vec3 view=normalize(vec3(xy+center-vec2(0,.29),-.64));
        vec2 q=vec2(azimuth+atan(view.x,-view.z)/6.2831853,.5-asin(view.y)/3.1415926);
        vec3 rgb=textureLod(env,q,1.65).rgb*2.3;
        color=pow(rgb/(rgb+.88),vec3(.48));
    } else {
        float distance=.32/(1.-depth);
        vec3 world=vec3(center+distance*xy,camera-distance);
        vec3 local=light*(world-vec3(0,.29,.10));
        vec3 samplePos=.5+local*vec3(1.7,1.7,-1.25);
        vec3 N=normalize(texture(normalTex,uv).xyz*2.-1.);
        vec3 L=vec3(light[0].z,light[1].z,light[2].z);
        float ndl=clamp(dot(N,L),0.,1.);
        float direct=0.;
        samplePos.z-=.0008+.0018*(1.-ndl);
        for(int y=-1;y<=1;y++)for(int x=-1;x<=1;x++){
            direct+=texture(shadow,samplePos+vec3(vec2(x,y)*.00057,0.))/9.;
        }
        float bar=local.y+.31*local.x+.057*sin(2.45*t)+.015*t;
        direct*=1.-blinds*(1.-smoothstep(.075,.08,abs(fract(bar/.078)-.5)));
        vec3 warm=vec3(1.04,.99,.92);
        vec3 illumination=vec3(.41,.46,.54)+direct*(.99*ndl+.13)*warm;
        color=texture(base,uv).rgb*mix(vec3(1.),illumination,key);
        color+=key*.078*direct*pow(max(0.,dot(normalize(L+vec3(0,0,1)),N)),32.);
    }
    // An optically veiled, low saturation camera with a drifting exposure.
    float veil=wash*(.7-.3*cos(2.1*t));
    float luma=dot(color,vec3(.299,.587,.114));
    color=mix(color,vec3(luma),.78*veil);
    color=mix(color,vec3(.99,.97,.93),.53*veil);
    color*=1.+.14*veil+.09*wash*sin(t*4.5);
    color+=(noise(gl_FragCoord.xy+floor(t*30.))-.5)*(.012+.048*veil);
    outColor=vec4(color,1.);
}
"""


def environment(ctx, name):
    path = ROOT / "model" / f"{name}.hdr"
    if not path.exists():
        url = f"https://dl.polyhaven.org/file/ph-assets/HDRIs/hdr/4k/{name}_4k.hdr"
        urllib.request.urlretrieve(url, path)
    env = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    tex = ctx.texture(env.shape[1::-1], 3, env[:, :, ::-1].astype("f2").tobytes(), dtype="f2")
    tex.build_mipmaps()
    return tex


# Wrist position in millimetres from eye centre, roll, spread, curl.
REACH = np.array(
    [
        [0, -160, -335, -30, 0.3, 0],
        [0.7, -122, -272, -26, 0.3, 0.08],
        [1.28, -88, -149, -27, 0.75, 0.35],
        [1.94, -56, -116, -12, 0.12, 0.58],
        [2.43, -71, -133, -28, 0.87, 0.2],
        [3.18, -65, -86, -34, 0.08, 0.48],
        [3.8, -69, -90, -36, 0.16, 0.45],
        [4.51, -75, -137, -14, 0.87, 0.30],
        [5.15, -66, -250, -12, 0.36, 0.32],
        [5.6, -113, -174, -26, 0.18, 0.21],
        [6.17, -86, -114, -33, 0.46, 0.28],
        [6.74, -60, -129, -19, 0.11, 0.65],
        [7.40, -118, -242, -12, 0.31, 0.2],
        [8, -155, -340, -16, 0.15, 0.02],
    ]
)
COVER = np.array(
    [
        [0, -135, -320, -20, 0.1, 0],
        [0.73, -113, -258, -28, 0.76, 0.15],
        [1.57, -74, -133, -15, 1, 0.05],
        [2.04, -53, -105, -8, 0.31, 0.33],
        [2.65, -55, -75, -12, 0.04, 0.51],
        [3.2, -55, -82, -10, 0.02, 0.48],
        [3.65, -64, -119, -12, 0.8, 0.3],
        [4.05, -76, -177, -15, 0.85, 0.14],
        [4.66, -108, -290, -19, 0.8, 0.2],
        [5.25, -95, -240, -22, 0.72, 0.2],
        [5.87, -68, -137, -13, 0.51, 0.23],
        [6.68, -50, -95, -11, 0.01, 0.56],
        [7.04, -54, -107, -13, 0.3, 0.32],
        [7.55, -95, -228, -24, 0.73, 0.13],
        [8, -126, -314, -22, 0.3, 0.01],
    ]
)


class Scene(Surface):
    def __init__(self, name, closed):
        super().__init__(name, closed, SIZE * 2)
        _, env, angle, key, bars, wash, self.hands = SCENES[name]
        c = self.ctx
        self.model = Hand()
        self.hand_map = self.texture(load_rgb(DIR / "hand.png"))
        self.env = environment(c, env)
        path = COVER if self.hands == 2 else REACH
        self.curve = PchipInterpolator(path[:, 0], path[:, 1:], axis=0)
        self.hp = c.program(vertex_shader=HAND_VS, fragment_shader=HAND_FS)
        self.hp["tex"].value = 2
        self.hp["camera"].value = CAMERA
        self.hp["tint"].value = tuple(np.array(self.spec["skin"]) / [0.82, 0.57, 0.43])
        self.hbuf = c.buffer(reserve=self.model.faces.size * 9 * 4, dynamic=True)
        self.hvao = c.vertex_array(self.hp, [(self.hbuf, "3f 3f 3f", "pos", "norm", "neutral")])
        self.shadow = c.depth_texture((1536, 1536))
        self.shadow.repeat_x = self.shadow.repeat_y = False
        self.sfb = c.framebuffer(depth_attachment=self.shadow)
        self.sp = c.program(vertex_shader=SHADOW_VS, fragment_shader="#version 330\nvoid main(){}")
        self.sface = c.vertex_array(self.sp, [(self.vbo, "3f 12x", "pos")])
        self.shand = c.vertex_array(self.sp, [(self.hbuf, "3f 24x", "pos")])
        size = (self.size, self.size)
        self.norm = c.texture(size, 4)
        self.z = c.depth_texture(size)
        self.z.compare_func = ""
        self.fbo = c.framebuffer([self.color, self.info, self.norm], self.z)
        self.screen = c.texture(size, 4)
        self.post = c.framebuffer([self.screen])
        p = self.ps = c.program(vertex_shader=POST_VS, fragment_shader=POST_FS)
        self.triangle = c.vertex_array(p, [])
        for i, k in enumerate(["base", "normalTex", "env", "sceneZ", "shadow"]):
            p[k].value = i
        p["camera"].value = CAMERA
        p["key"].value = key
        p["blinds"].value = bars
        p["wash"].value = wash
        p["azimuth"].value = angle

    def hand(self, t, side, center):
        # Hands move up from below and follow only a fraction of the head
        # translation. Thumb points inwards, palm faces the subject.
        if self.name == "05":
            t = t + 0.24 * np.sin(3.3 * t)
        x, y, roll, spread, curl = self.curve(np.clip(t - 0.19 * side, 0, 8))
        if self.hands == 2:
            x -= 8
        hand = self.model
        v = hand.pose(spread, curl)
        normals = hand.normals(v)
        r = rot(6 * np.sin(t * 2.4), 10 * np.sin(t * 3.2), roll)
        wrist = np.array([x * 0.001, y * 0.001 + 0.31, 0.245 + 0.016 * np.cos(2.6 * t)])
        offset = center - self.center
        v = v @ r.T + wrist
        n = normals @ r.T
        if side:
            # Stagger hands in depth so crossing fingers pass in front.
            v[:, 2] += 0.055
            v[:, 0] *= -1
            n[:, 0] *= -1
        v[:, :2] += offset * 0.76
        return np.c_[v, n, hand.guide][hand.faces.ravel()].astype("f")

    def frame(self, i, v, center, focal):
        t = i / FPS
        c = self.ctx
        hands = [self.hand(t, s, center) for s in range(self.hands)]
        light = rot(26 + 7 * np.sin(1.6 * t), -53 * np.cos(1.23 * t + 0.4), 0)
        self.vbo.write(np.c_[v, self.h.normals(v)][self.index])
        self.sfb.use()
        self.sfb.clear()
        self.sp["light"].write(light.T.copy())
        self.sface.render()
        for h in hands:
            self.hbuf.write(h)
            self.shand.render()
        self.fbo.use()
        self.fbo.clear(0, 0, 0, 0)
        for p in (self.p, self.hp, self.ps):
            p["center"].value = tuple(center)
            p["focal"].value = focal
        self.atlas.use(0)
        self.front.use(1)
        self.hand_map.use(2)
        self.vao.render()
        for h in hands:
            self.hbuf.write(h)
            self.hvao.render()
        self.post.use()
        self.ps["t"].value = t
        self.ps["light"].write(light.T.copy())
        for j, tex in enumerate((self.color, self.norm, self.env, self.z, self.shadow)):
            tex.use(j)
        c.disable(gl.DEPTH_TEST)
        self.triangle.render(vertices=3)
        c.enable(gl.DEPTH_TEST)
        color = np.frombuffer(self.screen.read(), np.uint8).reshape(self.size, self.size, 4)
        return cv2.resize(color[:, :, :3], (SIZE, SIZE), interpolation=cv2.INTER_AREA)

    def frames(self, select=None):
        for i, (_, v, center, focal) in enumerate(
            motion(self.name, self.h, self.eye, self.center, self.closed)
        ):
            if select is None or i in select:
                yield i, self.frame(i, v, center, focal)


def render_scene(name, closed):
    d = DIR / name
    d.mkdir(exist_ok=True, parents=True)
    stem = f"gnm-stress-{name}.mp4"
    movie = d / ("target.mp4" if closed else stem)
    if movie.exists():
        return
    s = Scene(name, closed)
    tmp = movie.with_suffix(".partial.mp4")
    proc = subprocess.Popen(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{SIZE}x{SIZE}",
            "-r",
            str(FPS),
            "-i",
            "-",
            "-an",
            "-map_metadata",
            "-1",
            "-c:v",
            "libx264rgb",
            "-threads",
            "4",
            "-preset",
            "ultrafast",
            "-crf",
            "0",
            "-y",
            str(tmp),
        ],
        stdin=subprocess.PIPE,
    )
    covered = []
    try:
        for i, rgb in s.frames():
            proc.stdin.write(rgb.tobytes())
            labels = s.labels()
            part = labels[:, :, 2]
            if closed and np.any((part >= 1) & (part <= 3)):
                raise ValueError(f"Open eyeball on closed mesh {i}")
            covered.append(np.packbits(part[1::2, 1::2] == 6, axis=1))
        proc.stdin.close()
        if proc.wait() or len(covered) != COUNT:
            raise RuntimeError("Bad movie")
    finally:
        proc.kill()
        proc.wait()
    path = d / "hand.npy"
    if closed:
        if not np.array_equal(np.load(path), covered):
            raise ValueError("Hand coverage differs between renders")
    else:
        np.save(path, covered)
        # The neutral calibration is separate from the stress clip. Both
        # mirrors receive exactly the original crop and edit.
        cache = ROOT.parent / "replay" / stem
        cache.mkdir(exist_ok=True)
        for f in ["in.jpg", "frame.png", "out.jpg", "reference.json"]:
            shutil.copyfile(s.cache / f, cache / f)
    tmp.replace(movie)
    print(movie, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("names", nargs="*")
    a = p.parse_args()
    cv2.setNumThreads(2)
    for name in a.names or SCENES:
        for closed in (False, True):
            render_scene(name, closed)
