"""Degradation ladder for the classroom-capture robustness study.
All functions take a PIL RGB image at 112x112 and return a PIL RGB image at 112x112.
"""
import io
import numpy as np
from PIL import Image, ImageFilter

SIZE = 112


def to_rgb(img):
    return img.convert("RGB")


def resize_face(img, px):
    """Simulate a face that occupies only px pixels in the camera frame, then upscale
    back to the model input size. This is what a classroom camera does to a face at
    distance: the pixels are simply not there."""
    small = img.resize((px, px), Image.BICUBIC)
    return small.resize((SIZE, SIZE), Image.BICUBIC)


def gaussian_blur(img, sigma):
    return img.filter(ImageFilter.GaussianBlur(radius=sigma))


def motion_blur(img, length=7):
    a = np.asarray(img, dtype=np.float32)
    acc = np.zeros_like(a)
    for k in range(length):
        acc += np.roll(a, k - length // 2, axis=1)
    return Image.fromarray(np.clip(acc / length, 0, 255).astype(np.uint8))


def jpeg(img, q):
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=q)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def low_light(img, gamma=2.2, noise=8.0, seed=0):
    a = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    a = np.power(a, gamma) * 255.0
    rng = np.random.default_rng(seed)
    a = a + rng.normal(0, noise, a.shape)
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def occlusion(img, frac=0.30, fill=(120, 110, 100)):
    """Opaque band over the lower part of the face (mask, hand, desk edge)."""
    a = np.asarray(img.convert("RGB")).copy()
    h = int(SIZE * frac)
    a[SIZE - h:, :, :] = np.array(fill, dtype=np.uint8)
    return Image.fromarray(a)


def laplacian_var(img):
    a = np.asarray(img.convert("L"), dtype=np.float32)
    k = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float32)
    out = np.zeros((a.shape[0] - 2, a.shape[1] - 2), dtype=np.float32)
    for i in range(3):
        for j in range(3):
            if k[i, j]:
                out += k[i, j] * a[i:a.shape[0] - 2 + i, j:a.shape[1] - 2 + j]
    return float(out.var())


# name -> function. Order matters for the tables.
LADDER = {
    "clean": lambda im: im,
    "res64": lambda im: resize_face(im, 64),
    "res48": lambda im: resize_face(im, 48),
    "res32": lambda im: resize_face(im, 32),
    "res24": lambda im: resize_face(im, 24),
    "blur1.5": lambda im: gaussian_blur(im, 1.5),
    "blur3.0": lambda im: gaussian_blur(im, 3.0),
    "motion7": lambda im: motion_blur(im, 7),
    "jpeg25": lambda im: jpeg(im, 25),
    "jpeg10": lambda im: jpeg(im, 10),
    "lowlight": lambda im: low_light(im, 2.2, 8.0),
    "occl30": lambda im: occlusion(im, 0.30),
    "classroom": lambda im: low_light(jpeg(gaussian_blur(resize_face(im, 48), 1.0), 25), 1.6, 4.0),
}

PART_A = ["clean", "res64", "res48", "res32", "res24"]
PART_B = ["blur1.5", "blur3.0", "motion7", "jpeg25", "jpeg10", "lowlight", "occl30", "classroom"]
ORDER = ["jpeg10", "classroom", "lowlight", "occl30", "motion7", "jpeg25"] + list(LADDER.keys())
