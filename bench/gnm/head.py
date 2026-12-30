"""Evaluate the compact GNM Head rig distributed with Google's interactive viewer.
Run from the repository root. Model data and renders stay outside the checkout.
"""

import base64
import json
import urllib.request
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path("data/gnm")
URL = "https://google.github.io/GNM/head/assets/model/gnm_data.js"
MODEL = ROOT / "model/gnm_data.js"


def load():
    if not MODEL.exists():
        MODEL.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(URL, MODEL)
    # Read the JSON assignment as data. No execution of downloaded code.
    d = json.loads(MODEL.read_text().split("window.GNM_DATA = ", 1)[1].strip().rstrip(";"))
    assert d["jointNames"] == ["neck", "head", "left_eye", "right_eye"]
    assert d["expressionFullIndices"][:10] == [0, 1, 2, 3, 4, 100, 101, 102, 103, 104]
    return d


def array(s, dtype="<f4"):
    return np.frombuffer(base64.b64decode(s), dtype=dtype)


def basis(d):
    assert d["dtype"] == "int16"
    return array(d["data"], "<i2").reshape(d["shape"]) * np.asarray(d["scales"], "f")[:, None, None]


class Head:
    def __init__(self, identity):
        d = load()
        self.faces = array(d["triangles"], "<u2").reshape(-1, 3)
        self.texcoords = array(d["uvCoords"]).reshape(-1, 2)
        self.texfaces = array(d["uvTriangles"], "<u2").reshape(-1, 3)
        self.parts = {k: array(s, "<u2") for k, s in d["partTriangles"].items()}
        self.skin = np.union1d(self.parts["skin_left"], self.parts["skin_right"])
        self.parents = d["jointParentIndices"]
        self.weights = array(d["skinningWeights"]).reshape(4, -1)
        self.expressions = basis(d["expressionBasis"])
        beta = np.zeros(d["numIdentity"], "f")
        beta[: len(identity)] = identity
        self.neutral = array(d["templateVertices"]).reshape(-1, 3) + np.einsum(
            "i,ijk->jk", beta, basis(d["identityBasis"])
        )
        self.joints = np.array(d["templateJointPositions"], "f") + np.einsum(
            "i,ijk->jk", beta, np.array(d["jointIdentityBasis"], "f")
        )

    def mesh(self, expression=None, angles=None):
        # Identity-conditioned bind pose, additive expression, then the four-joint LBS rig.
        v = self.neutral.copy()
        for i, coeff in (expression or {}).items():
            v += self.expressions[i] * coeff
        if angles is None:
            return v
        local = Rotation.from_rotvec(angles, degrees=True).as_matrix().astype("f")
        R, t = np.empty_like(local), np.empty_like(self.joints)
        result = np.zeros_like(v)
        for i, p in enumerate(self.parents):
            if p < 0:
                R[i], t[i] = local[i], self.joints[i]
            else:
                R[i] = R[p] @ local[i]
                t[i] = t[p] + R[p] @ (self.joints[i] - self.joints[p])
            result += self.weights[i, :, None] * ((v - self.joints[i]) @ R[i].T + t[i])
        return result

    def reshape(self, nose=0.0, socket=0.0):
        """Raise the bridge of the nose and set the eyes deeper, in metres (negative: flatter).

        The first five identity components hardly change either. Call this after baking the
        texture, which is a frontal projection: a shift in depth barely moves it.
        """
        eyes, v = self.joints[2:], self.neutral
        y = v[:, 1] - eyes[0, 1]
        fall = np.clip((0.024 - y) / 0.022, 0, 1) * np.clip((y + 0.062) / 0.020, 0, 1)
        ridge = np.exp(-((v[:, 0] / 0.0095) ** 2)) * fall * fall * (3 - 2 * fall)
        front = np.clip((v[:, 2] - 0.06) / 0.03, 0, 1)
        away = np.min([((v[:, 0] - e[0]) / 0.019) ** 2 + ((v[:, 1] - e[1]) / 0.015) ** 2 for e in eyes], axis=0)
        depth = np.exp(-(away**1.5)) * front
        for part in ("scleras", "irises", "pupils"):  # the eyeball moves as a whole
            depth[np.unique(self.faces[self.parts[part]])] = 1
        self.neutral = v + np.c_[np.zeros((len(v), 2)), nose * ridge * front - socket * depth].astype("f")
        self.joints[2:, 2] -= socket

    def normals(self, vertices):
        a, b, c = vertices[self.faces[self.parts["visible"]]].transpose(1, 0, 2)
        area = np.cross(b - a, c - a)
        ix = self.faces[self.parts["visible"]].T.ravel()
        n = np.stack(
            [np.bincount(ix, np.tile(col, 3), minlength=len(vertices)) for col in area.T], axis=1
        )
        return (n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-14)).astype("f")
