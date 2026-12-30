"""GNM surface renderer. The camera looks down -Z. Storage and screen y run downwards."""

import json
from pathlib import Path

import cv2
import moderngl as gl
import numpy as np
from head import ROOT, Head

SUBJECTS = json.loads(Path(__file__).with_name("heads.json").read_text())
# The same faces with other noses and eye sockets, for nose.py only.
NOSES = json.loads(Path(__file__).with_name("noses.json").read_text())
HEADS = {**SUBJECTS, **NOSES}
SIZE = 768
CAMERA = 0.755
FOCAL = 2.38


def closed_pose(name):
    # Both eyes use the same PC pair. Verify closure across the motion,
    # since some identities can expose a slit at oblique angles.
    pc1 = HEADS[name].get("eyePC1", -1.0)
    return {0: pc1, 1: -3.2, 5: pc1, 6: -3.2}


VERT = """#version 330
in vec3 pos, normal;
in float part;
uniform vec2 center;
uniform float focal, camera;
out vec3 n, v;
flat out float id;
void main(){
    v = pos;
    n = normal;
    id = part;
    float z = camera-pos.z;
    gl_Position = vec4((pos.xy-center)*vec2(2.,-2.)*focal, z-0.64, z);
}
"""
FRAG = """#version 330
in vec3 n, v;
flat in float id;
uniform vec3 tone, iris;
layout(location=0) out vec4 image;
layout(location=1) out vec4 info;
void main(){
    vec3 N=normalize(n);
    vec3 L=normalize(vec3(-.45,.6,.85));
    vec3 H=normalize(L+vec3(0,0,1));
    float f=.64+.32*max(dot(N,L),-.36)+.08*N.z;
    vec3 c=tone;
    if(id==1.) c=vec3(.9,.86,.82);
    if(id==2.) c=iris;
    if(id==3.) c=vec3(.035,.025,.022);
    if(id==4.) c=vec3(.68,.63,.55);
    if(id==5.) c=vec3(.38,.17,.14);
    image=vec4(c*f+0.06*pow(max(0.,dot(N,H)),22.),1.);
    info=vec4(v.xy,id,1.);
}
"""


def project(vertices, center, focal=FOCAL):
    return 0.5 + (vertices[..., :2] - center) * [focal, -focal] / (CAMERA - vertices[..., 2:3])


class Studio:
    def __init__(self, name, size=SIZE):
        self.name, self.size = name, size
        self.spec = HEADS[name]
        self.dir = ROOT / name
        self.dir.mkdir(parents=True, exist_ok=True)
        h = self.h = Head(self.spec["identity"])
        self.center = np.array([0.0, h.joints[2, 1] - 0.014], dtype="f")
        self.ctx = c = gl.create_standalone_context(backend="egl")
        self.p = p = c.program(vertex_shader=VERT, fragment_shader=FRAG)
        self.color = c.texture((size, size), 4)
        self.info = c.texture((size, size), 4, dtype="f4")
        self.fbo = c.framebuffer([self.color, self.info], c.depth_renderbuffer((size, size)))
        vis = h.parts["visible"]
        part = np.zeros(len(h.faces), "f")
        for i, k in enumerate(("scleras", "irises", "pupils", "teeth_only", "gums_only", "tongue")):
            part[h.parts[k]] = min(5, i + 1)
        self.index = h.faces[vis].ravel()
        self.vbo = c.buffer(reserve=len(self.index) * 6 * 4, dynamic=True)
        self.vao = c.vertex_array(
            p, [(self.vbo, "3f 3f", "pos", "normal"), (c.buffer(np.repeat(part[vis], 3)), "1f", "part")]
        )
        p["tone"].value = tuple(self.spec["skin"])
        p["iris"].value = tuple(self.spec["iris"])
        p["camera"].value = CAMERA
        c.enable(gl.DEPTH_TEST)

    def draw(self, vertices, center=None, focal=FOCAL):
        self.p["center"].value = tuple(self.center if center is None else center)
        self.p["focal"].value = focal
        self.fbo.use()
        self.fbo.clear(0.20, 0.225, 0.25, 0.0)
        self.vbo.write(np.c_[vertices, self.h.normals(vertices)][self.index])
        self.vao.render()

    def pixels(self):
        return np.frombuffer(self.color.read(), np.uint8).reshape(self.size, self.size, 4)

    def labels(self):
        return np.frombuffer(self.info.read(), np.float32).reshape(self.size, self.size, 4)

    def guides(self):
        for label, e in [("guide", {}), ("closed", closed_pose(self.name))]:
            self.draw(self.h.mesh(e))
            img = self.pixels()
            cv2.imwrite(
                str(self.dir / f"{label}.jpg"), img[:, :, 2::-1], [cv2.IMWRITE_JPEG_QUALITY, 98]
            )
            part = self.labels()[..., 2]
            print(self.name, label, "visible eyeball", np.sum((part >= 1) & (part <= 3)))


if __name__ == "__main__":
    for name in SUBJECTS:
        Studio(name, 1024).guides()
