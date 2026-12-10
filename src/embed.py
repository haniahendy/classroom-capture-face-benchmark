"""Embedding backbone: ONNX face recognition models, CPU only."""
import numpy as np
from PIL import Image

SIZE = 112


class Embedder:
    def __init__(self, model_path):
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.log_severity_level = 3
        self.sess = ort.InferenceSession(model_path, so, providers=["CPUExecutionProvider"])
        self.inp = self.sess.get_inputs()[0].name

    @staticmethod
    def prep(img):
        a = np.asarray(img.convert("RGB"), dtype=np.float32)[:, :, ::-1]  # BGR
        a = (a - 127.5) / 127.5
        return a.transpose(2, 0, 1)[None]

    def embed(self, img):
        e = self.sess.run(None, {self.inp: self.prep(img)})[0][0]
        n = np.linalg.norm(e)
        return e / (n + 1e-12)

    def embed_many(self, imgs):
        return np.stack([self.embed(im) for im in imgs])
