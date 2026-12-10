"""FaceNet backbone (InceptionResnetV1, VGGFace2 weights) via facenet-pytorch, CPU only."""
import numpy as np
import torch
from PIL import Image

SIZE = 160


class FaceNet:
    def __init__(self):
        from facenet_pytorch import InceptionResnetV1
        torch.set_num_threads(1)
        self.net = InceptionResnetV1(pretrained="vggface2").eval()

    @staticmethod
    def prep(img):
        a = np.asarray(img.convert("RGB").resize((SIZE, SIZE), Image.BICUBIC), dtype=np.float32)
        a = (a - 127.5) / 128.0
        return torch.from_numpy(a.transpose(2, 0, 1)[None].copy())

    @torch.no_grad()
    def embed(self, img):
        e = self.net(self.prep(img))[0].numpy()
        return e / (np.linalg.norm(e) + 1e-12)

    @torch.no_grad()
    def embed_many(self, imgs):
        x = torch.cat([self.prep(im) for im in imgs], 0)
        e = self.net(x).numpy()
        return e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-12)
