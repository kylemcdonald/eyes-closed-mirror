"""Eye patch geometry, shared by the training scripts. public/eyelids.js does exactly the same in the browser.

A patch is a square around one eye, rotated so the line through the outer eye corners is level, with a side of
SPAN x the distance between the outer corners. The subject's left eye is mirrored, so the network only ever sees
one kind of eye: outer corner on the left, nose on the right.
"""
from pathlib import Path
import cv2, numpy as np

SPAN = 0.55
R_OUT, R_IN, L_IN, L_OUT = 33, 133, 362, 263
MODEL = Path(__file__).resolve().parent.parent / 'data/eyelid-net/cache/face_landmarker.task'
# landmarks that stay put when the eyes close (the mirror's CORE and OUTER sets, public/face.js)
STABLE = [33, 133, 130, 110, 24, 23, 22, 26, 112, 243, 226, 31, 228, 229, 230, 231, 232, 233, 244, 189, 221, 222, 223, 224, 225, 113, 46, 53, 52, 65, 55,
          263, 362, 359, 339, 254, 253, 252, 256, 341, 463, 446, 261, 448, 449, 450, 451, 452, 453, 464, 413, 441, 442, 443, 444, 445, 342, 276, 283, 282, 295, 285,
          168, 6, 70, 63, 105, 66, 107, 143, 111, 117, 118, 119, 120, 121, 128, 245, 300, 293, 334, 296, 336, 372, 340, 346, 347, 348, 349, 350, 357, 465, 9, 197, 139, 368]


class Landmarker:
    def __init__(self):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision
        self.mp = mp
        self.net = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(MODEL)), output_face_blendshapes=True, num_faces=2))

    def __call__(self, rgb):
        """(478x3 landmarks in pixels, [right, left] blink scores), or None unless there is exactly one face."""
        r = self.net.detect(self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
        if len(r.face_landmarks) != 1:
            return None
        h, w = rgb.shape[:2]
        lm = np.array([[p.x * w, p.y * h, p.z * w] for p in r.face_landmarks[0]])
        b = {c.category_name: c.score for c in r.face_blendshapes[0]}
        return lm, (b['eyeBlinkRight'], b['eyeBlinkLeft'])


def patch_matrix(lm, side, size, zoom=1.0):
    """2x3 matrix from image pixels to patch pixels. side 0 = the subject's right eye, 1 = left (mirrored)."""
    a, b = lm[R_OUT, :2], lm[L_OUT, :2]
    d = b - a; dist = np.hypot(*d); ux = d / dist; uy = np.array([-ux[1], ux[0]])
    c = (lm[R_OUT, :2] + lm[R_IN, :2]) / 2 if side == 0 else (lm[L_OUT, :2] + lm[L_IN, :2]) / 2
    s = size / (SPAN * zoom * dist)
    rows = np.stack([ux * s * (1 if side == 0 else -1), uy * s])
    return np.concatenate([rows, (size / 2 - rows @ c)[:, None]], 1)


def warp(img, m, size, how=cv2.INTER_LINEAR):
    # average instead of skipping pixels when shrinking
    scale = np.hypot(*m[0, :2])
    if scale < 0.6:
        k = max(0.3, 0.45 / scale)
        img = cv2.GaussianBlur(img, (0, 0), k)
    return cv2.warpAffine(img, m, (size, size), flags=how, borderMode=cv2.BORDER_REPLICATE)
