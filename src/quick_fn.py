"""Rank-1 for FaceNet block files: merge blocks per condition, then evaluate."""
import glob, os, re, sys
import numpy as np

OUT = "/downloads/paper/results"
tag = sys.argv[1] if len(sys.argv) > 1 else "_fn"
G = np.load(os.path.join(OUT, "gallery%s.npy" % tag))
G = G / np.linalg.norm(G, axis=1, keepdims=True)

blocks = {}
for p in glob.glob(os.path.join(OUT, "emb%s_*.npz" % tag)):
    m = re.match(r"emb%s_(.+)_b(\d+)\.npz$" % re.escape(tag), os.path.basename(p))
    if not m:
        continue
    blocks.setdefault(m.group(1), []).append((int(m.group(2)), p))

for c, lst in sorted(blocks.items()):
    lst.sort()
    P = np.concatenate([np.load(p)["probes"] for _, p in lst], 0)
    nblocks = len(lst)
    P = P / np.linalg.norm(P, axis=-1, keepdims=True)
    S = np.einsum("nkd,md->nkm", P, G)
    r1 = float((S.argmax(-1) == np.arange(S.shape[0])[:, None]).mean())
    k3 = float((S[:, :3, :].mean(1).argmax(-1) == np.arange(S.shape[0])).mean())
    print("%-10s ids=%d blocks=%d  rank1=%.3f  k3=%.3f" % (c, S.shape[0], nblocks, r1, k3))
