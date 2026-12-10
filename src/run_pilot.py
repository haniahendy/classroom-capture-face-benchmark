"""Run the degradation ladder on a DigiFace-1M subset and cache embeddings."""
import argparse, os, json, time
import numpy as np
from PIL import Image
import sys
sys.path.insert(0, os.path.dirname(__file__))
from degrade import LADDER, PART_A, PART_B, laplacian_var
from embed import Embedder

DATA = "/downloads/paper/digiface"
OUT = "/downloads/paper/results"
MODEL = "/downloads/paper/buffalo/w600k_mbf.onnx"


def ids_and_probes(n_ids, n_probes, seed):
    subs = [x for x in sorted(os.listdir(DATA), key=int) if len(os.listdir(os.path.join(DATA, x))) == 72][:n_ids]
    rng = np.random.default_rng(seed)
    probes = {}
    for s in subs:
        avail = np.arange(1, 72)
        probes[s] = sorted(rng.choice(avail, size=n_probes, replace=False).tolist())
    return subs, probes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="A")
    ap.add_argument("--n-ids", type=int, default=144)
    ap.add_argument("--n-probes", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    conds = PART_A if args.part == "A" else PART_B
    subs, probes = ids_and_probes(args.n_ids, args.n_probes, args.seed)
    emb = Embedder(MODEL)
    gal = np.stack([emb.embed(Image.open(os.path.join(DATA, s, "0.png"))) for s in subs])
    np.save(os.path.join(OUT, "gallery.npy"), gal)
    json.dump({"ids": subs, "probes": probes, "seed": args.seed}, open(os.path.join(OUT, "split.json"), "w"))
    for c in conds:
        t0 = time.time()
        P, B, F = [], [], []
        for s in subs:
            row = []
            for i in probes[s]:
                img = Image.open(os.path.join(DATA, s, f"{i}.png"))
                dimg = LADDER[c](img)
                row.append(emb.embed(dimg))
                B.append(laplacian_var(dimg))
            P.append(row)
        np.savez(os.path.join(OUT, f"emb_{c}.npz"), probes=np.array(P), blurvar=np.array(B))
        print(f"{c}: {len(subs)*len(probes[subs[0]])} imgs in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
