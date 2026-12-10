"""Quick rank-1 table for whatever conditions exist for a tag."""
import os, sys, glob
import numpy as np

OUT = "/downloads/paper/results"
tag = sys.argv[1] if len(sys.argv) > 1 else "_1k"
G = np.load(os.path.join(OUT, "gallery%s.npy" % tag))
G = G / np.linalg.norm(G, axis=1, keepdims=True)
for p in sorted(glob.glob(os.path.join(OUT, "emb%s_*.npz" % tag))):
    c = os.path.basename(p)[len("emb%s_" % tag):-4]
    P = np.load(p)["probes"]
    P = P / np.linalg.norm(P, axis=-1, keepdims=True)
    S = np.einsum("nkd,md->nkm", P, G)
    r1 = float((S.argmax(-1) == np.arange(S.shape[0])[:, None]).mean())
    k3 = float((S[:, :3, :].mean(1).argmax(-1) == np.arange(S.shape[0])).mean())
    print("%-10s n=%d  rank1=%.3f  k3=%.3f" % (c, S.shape[0], r1, k3))
