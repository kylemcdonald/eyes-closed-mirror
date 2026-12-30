"""Project frontal MAI captures into the GNM skin UV layout, then skin in 3D."""

import json

import cv2
import numpy as np
from head import ROOT
from render import CAMERA, FOCAL, SIZE, Studio, closed_pose
from scipy.ndimage import distance_transform_edt

PROJECTION = """
uniform float camera, baseFocal;
uniform vec2 origin, eye;
vec2 project(vec3 v){
    return .5+(v.xy-origin)*vec2(1.,-1.)*baseFocal/(camera-v.z);
}
float radius(vec3 v){
    return length((vec2(abs(v.x),v.y)-eye)/vec2(.0165,.009));
}
"""
BAKE_VS = """#version 330
in vec2 uv;
in vec3 openPos, shutPos, normal;
out vec3 bind, shut, n;
void main(){
    bind=openPos;
    shut=shutPos;
    n=normal;
    gl_Position=vec4(uv*2.-1.,0.,1.);
}
"""
BAKE_FS = (
    """#version 330
in vec3 bind, shut, n;
uniform vec3 skin;
uniform sampler2D front, edit;
uniform mat3 align;
uniform bool closed;
out vec4 color;
"""
    + PROJECTION
    + """
void main(){
    // Fade to the cheek colour around the silhouette and on unobserved skin.
    vec3 base=texture(front,project(bind)).rgb;
    float w=smoothstep(.035,.082,bind.z);
    w*=smoothstep(-.35,.25,normalize(n).z);
    w*=1.-smoothstep(.049,.071,abs(bind.x));
    w*=smoothstep(.184,.232,bind.y);
    float r=radius(shut);
    if(closed && r<1.7 && shut.z>.075){
        vec2 q=(align*vec3(project(shut),1.)).xy;
        base=mix(base,texture(edit,q).rgb,1.-smoothstep(1.06,1.7,r));
    }
    color=vec4(mix(skin,base,w),1.);
}
"""
)
MOTION_VS = """#version 330
in vec3 pos, normal, rest, initial;
in vec2 uv;
in float part;
uniform vec2 center;
uniform float camera, focal;
out vec3 n, bind, original;
out vec2 st;
flat out float id;
void main(){
    st=uv; n=normal; bind=rest; original=initial; id=part;
    float z=camera-pos.z;
    gl_Position=vec4((pos.xy-center)*vec2(2.,-2.)*focal,z-0.64,z);
}
"""
MOTION_FS = (
    """#version 330
in vec3 n, bind, original;
in vec2 st;
flat in float id;
uniform sampler2D atlas, front;
layout(location=0) out vec4 image;
layout(location=1) out vec4 info;
layout(location=2) out vec4 normalMap;
"""
    + PROJECTION
    + """
void main(){
    vec3 N=normalize(n);
    vec3 L=normalize(vec3(-.35,.52,.86));
    vec3 H=normalize(L+vec3(0,0,1));
    float f=.71+.26*max(dot(N,L),-.45)+.08*N.z;
    vec3 c=texture(atlas,st).rgb;
    if(id>=1. && id<=3.) {
        // The iris and pupil travel with the rotating eyeball, not the lids.
        c=texture(front,project(original)).rgb;
        if(id==1.) c=mix(vec3(.74,.68,.65),c,.82);
    }
    if(id==4.) c=vec3(.65,.58,.52);
    if(id==5.) c=vec3(.32,.095,.09);
    float spec=.032*pow(max(0.,dot(N,H)),28.);
    float rim=.04*pow(1.-abs(N.z),3.);
    image=vec4(c*f+spec+rim*vec3(.8,.93,1.),1.);
    // This second attachment passes the same depth test as the colour pass.
    float roi=id==0. && bind.z>.075 ? 1.-smoothstep(.95,1.15,radius(bind)) : 0.;
    info=vec4(project(bind),id,roi);
    normalMap=vec4(.5+.5*N,1.);
}
"""
)


def alignment(mapping):
    # Fit one similarity outside the test region. The mirror's eye detections,
    # warped triangles and per-frame estimates are never used to render truth.
    crop = mapping["crop"]
    x = np.array(mapping["input"]) * SIZE
    src = (x - [crop["x"], crop["y"]]) / crop["s"]
    dest = np.array(mapping["edited"])
    anchors = [
        10,
        151,
        67,
        297,
        109,
        338,
        1,
        4,
        5,
        98,
        327,
        116,
        345,
        50,
        280,
        93,
        323,
        61,
        291,
        0,
        17,
        152,
        172,
        397,
        234,
        454,
    ]
    fit, _ = cv2.estimateAffinePartial2D(src[anchors], dest[anchors], method=cv2.LMEDS)
    return np.vstack([fit, [0, 0, 1]]) @ np.array(
        [
            [SIZE / crop["s"], 0, -crop["x"] / crop["s"]],
            [0, SIZE / crop["s"], -crop["y"] / crop["s"]],
            [0, 0, 1],
        ]
    )


def load_rgb(path):
    return cv2.imread(str(path))[:, :, ::-1].copy()


class Surface(Studio):
    def __init__(self, name, closed, size=SIZE, run="before"):
        super().__init__(name, size)
        self.closed = closed
        self.cache = self.dir.parents[1] / "replay" / f"gnm{name}.mp4"
        self.eye = self.h.joints[2, :2] - [0, 0.001]
        self.open = self.h.mesh()
        self.shut = self.h.mesh(closed_pose(name))
        self.rest = self.shut if closed else self.open
        original = load_rgb(next((ROOT / self.spec.get("like", name)).glob("open.*")))
        self.front = self.texture(original)
        # Use the same base colour on both passes, measured below the eyes.
        y, x = (np.array(original.shape[:2]) * [0.545, 0.60]).astype(int)
        skin = np.median(original[y - 16 : y + 16, x - 16 : x + 16], axis=(0, 1)) / 255.0
        if closed:
            mapping = json.loads((self.cache / f"{run}.mapping.json").read_text())
            self.align = alignment(mapping)
            self.edit = self.texture(load_rgb(self.cache / "out.jpg"))
        else:
            self.align, self.edit = np.eye(3), self.front
        self.atlas = self.bake(skin)
        self.h.reshape(**self.spec.get("shape", {}))

        h, c = self.h, self.ctx
        self.p = p = c.program(vertex_shader=MOTION_VS, fragment_shader=MOTION_FS)
        self.uniforms(p)
        p["atlas"].value = 0
        p["front"].value = 1
        self.atlas.use(0)
        self.front.use(1)
        vis = h.parts["visible"]
        part = np.zeros(len(h.faces), "f")
        for i, k in enumerate(("scleras", "irises", "pupils", "teeth_only", "gums_only", "tongue")):
            part[h.parts[k]] = min(5, i + 1)
        attrs = np.c_[
            h.texcoords[h.texfaces[vis].ravel()],
            self.rest[self.index],
            self.open[self.index],
            np.repeat(part[vis], 3),
        ]
        self.vao = c.vertex_array(
            p,
            [
                (self.vbo, "3f 3f", "pos", "normal"),
                (c.buffer(attrs), "2f 3f 3f 1f", "uv", "rest", "initial", "part"),
            ],
        )

    def uniforms(self, p):
        p["camera"].value = CAMERA
        p["baseFocal"].value = FOCAL
        p["origin"].value = tuple(self.center)
        p["eye"].value = tuple(self.eye)

    def texture(self, pixels):
        tex = self.ctx.texture(pixels.shape[1::-1], 3, pixels.tobytes(), alignment=1)
        tex.repeat_x = tex.repeat_y = False
        tex.build_mipmaps()
        return tex

    def bake(self, skin):
        c, h = self.ctx, self.h
        side = 2048
        p = c.program(vertex_shader=BAKE_VS, fragment_shader=BAKE_FS)
        self.uniforms(p)
        p["front"].value = 0
        self.front.use(0)
        p["edit"].value = 1
        self.edit.use(1)
        p["closed"].value = self.closed
        p["align"].write(np.ascontiguousarray(self.align.T, dtype="f"))
        p["skin"].value = tuple(skin)
        ii = h.faces[h.skin].ravel()
        attrs = np.c_[
            h.texcoords[h.texfaces[h.skin].ravel()],
            self.open[ii],
            self.shut[ii],
            h.normals(self.open)[ii],
        ]
        vao = c.vertex_array(
            p, [(c.buffer(attrs), "2f 3f 3f 3f", "uv", "openPos", "shutPos", "normal")]
        )
        fbo = c.simple_framebuffer((side, side), components=4)
        fbo.use()
        fbo.clear()
        vao.render()
        rgba = np.frombuffer(fbo.read(components=4), np.uint8).reshape(side, side, 4)
        # Pad UV islands for trilinear sampling at seams.
        gap = rgba[:, :, 3] == 0
        dist, inds = distance_transform_edt(gap, return_indices=True)
        padded = rgba[:, :, :3].copy()
        edge = gap & (dist < 12)
        padded[edge] = padded[tuple(inds[:, edge])]
        suffix = "closed" if self.closed else "open"
        cv2.imwrite(str(self.dir / f"skin-{suffix}.png"), padded[::-1, :, ::-1])
        return self.texture(padded)
