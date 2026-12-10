"""Enrolment-size condition: embed images 1 and 2 per identity, so the gallery can be
the mean of three images instead of one. Cached to disk."""
import os, sys
import numpy as np
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from embed import Embedder
from embed_facenet import FaceNet

DATA = "/downloads/paper/digiface_1k"
OUT = "/downloads/paper/results"

for tag, n_ids, maker in (("_1k", 1000, lambda: Embedder("/downloads/paper/buffalo/w600k_mbf.onnx")),
                          ("_fn", 500, FaceNet)):
    path = os.path.join(OUT, "gallery_extra%s.npy" % tag)
    if os.path.exists(path):
        print("skip", tag)
        continue
    subs = sorted(os.listdir(DATA), key=int)[:n_ids]
    net = maker()
    E = []
    for s in subs:
        E.append([net.embed(Image.open(os.path.join(DATA, s, "%d.png" % j))) for j in (1, 2)])
    np.save(path, np.array(E))
    print("extra gallery", tag, np.array(E).shape, flush=True)
