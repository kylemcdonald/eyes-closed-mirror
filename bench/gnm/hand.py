"""Extract an articulated hand and forearm from the GNM Body viewer asset."""

import json
import urllib.request

import cv2
import moderngl as gl
import numpy as np
from head import ROOT, array
from scipy.spatial.transform import Rotation

BODY = ROOT / "model/gnm_body_data.js"
URL = "https://google.github.io/GNM/body/assets/model/gnm_body_data.js"
DIR = ROOT / "stress"


def rot(x=0, y=0, z=0):
    return Rotation.from_euler("xyz", [x, y, z], degrees=True).as_matrix().astype("f")


class Hand:
    def __init__(self):
        if not BODY.exists():
            BODY.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(URL, BODY)
        model = json.loads(BODY.read_text().split("window.GNM_BODY_DATA = ", 1)[1].strip().rstrip(";"))
        v = array(model["templateVertices"]).reshape(-1, 3)
        j = array(model["templateJointPositions"]).reshape(-1, 3)
        wrist = model["jointNames"].index("left_hand")
        y = j[wrist + 12] - j[wrist]
        y /= np.linalg.norm(y)
        z = np.cross(j[wrist + 5] - j[wrist + 17], y)
        z /= np.linalg.norm(z)
        basis = np.stack([np.cross(y, z), y, z])
        self.joints = (j[wrist : wrist + 21] - j[wrist]) @ basis.T
        self.parents = np.array(model["jointParentIndices"][wrist : wrist + 21]) - wrist
        # All helper joints on the forearm move with the wrist here.
        index = array(model["sparseSkinJoints"], "u1").reshape(len(v), -1)
        ctrl = np.asarray(model["rigControlJointIndices"])[index]
        w = array(model["sparseSkinWeights"]).reshape(index.shape)
        f = array(model["visibleTriangles"], "<u2").reshape(-1, 3)
        sel = np.all(v[f, 0] > 0.395, axis=1)
        points, faces = np.unique(f[sel], return_inverse=True)
        self.faces = faces.reshape(-1, 3)
        self.rest = (v[points] - j[wrist]) @ basis.T
        assert self.rest[:, 1].max() > 0.17
        self.weight = np.zeros((len(points), 21), dtype="f")
        np.add.at(
            self.weight,
            (
                np.arange(len(points))[:, None],
                np.where(
                    (ctrl[points] >= wrist) & (ctrl[points] <= wrist + 20), ctrl[points] - wrist, 0
                ),
            ),
            w[points],
        )
        self.guide = self.pose(0.5, 0)

    def pose(self, spread, bend):
        # The finger controls are expressed in this wrist frame. Curl is
        # cumulative down each chain. Spread only at the first knuckle.
        r = np.tile(np.eye(3, dtype="f"), (21, 1, 1))
        t = self.joints.copy()
        for i in range(1, 21):
            p = self.parents[i]
            finger, bone = divmod(i - 1, 4)
            angle = [-20, -13, -4, 6, 17][finger] * spread if bone == 0 else 0
            flex = bend * [9, 12, 7, 0][bone] * (1 + 0.1 * finger)
            r[i] = r[p] @ rot(x=-flex, z=angle)
            t[i] = t[p] + r[p] @ (self.joints[i] - self.joints[p])
        # Linear blend skinning in metres, including the palm.
        trans = t - np.einsum("ijk,ik->ij", r, self.joints)
        return (
            np.einsum("ijk,ik->ij", (self.weight @ r.reshape(21, 9)).reshape(-1, 3, 3), self.rest)
            + self.weight @ trans
        )

    def normals(self, v):
        a, b, c = v[self.faces].transpose(1, 0, 2)
        n = np.cross(b - a, c - a)
        s = np.stack(
            [np.bincount(self.faces.T.ravel(), np.tile(q, 3), minlength=len(v)) for q in n.T], axis=1
        )
        return (s / np.maximum(1e-10, np.linalg.norm(s, axis=1, keepdims=True))).astype("f")

    def draw_guide(self):
        ctx = gl.create_standalone_context(backend="egl")
        fbo = ctx.simple_framebuffer((1024, 1024), components=3)
        prog = ctx.program(
            vertex_shader="""#version 330
        in vec3 point, normal; out vec3 n;
        void main(){gl_Position=vec4((point.xy-vec2(.01,.085))*vec2(8.,-8.),-point.z*6.,1.);
                    n=normal;}""",
            fragment_shader="""#version 330
        in vec3 n; out vec4 col;
        void main(){float d=max(-.35,dot(normalize(n),normalize(vec3(-.3,.4,1.))));
                    col=vec4(vec3(.82,.57,.43)*(.69+.31*d),1.);}""",
        )
        data = np.c_[self.guide, self.normals(self.guide)][self.faces.ravel()]
        vao = ctx.vertex_array(prog, [(ctx.buffer(data), "3f 3f", "point", "normal")])
        ctx.enable(gl.DEPTH_TEST)
        fbo.use()
        fbo.clear(0.19, 0.22, 0.25)
        vao.render()
        pixels = np.frombuffer(fbo.read(), np.uint8).reshape(1024, 1024, 3)
        DIR.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(DIR / "guide.jpg"), pixels[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 98])


if __name__ == "__main__":
    Hand().draw_guide()
