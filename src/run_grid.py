"""Run the degradation ladder at scale, with a time budget and resumable output."""
import argparse, os, time
import numpy as np
from PIL import Image
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from degrade import LADDER, ORDER, laplacian_var
from embed import Embedder


def prep_batch(imgs):
    a = np.stack([np.asarray(im.convert("RGB"), dtype=np.float32)[:, :, ::-1] for im in imgs])
    a = (a - 127.5) / 127.5
    return a.transpose(0, 3, 1, 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/downloads/paper/digiface_1k")
    ap.add_argument("--n-ids", type=int, default=1000)
    ap.add_argument("--n-probes", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--budget", type=float, default=95.0)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--model", default="/downloads/paper/buffalo/w600k_mbf.onnx")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    OUT = "/downloads/paper/results"
    rng = np.random.default_rng(args.seed)
    subs = sorted(os.listdir(args.data), key=int)[: args.n_ids]
    probes = {s: sorted(rng.choice(np.arange(1, 72), size=args.n_probes, replace=False).tolist()) for s in subs}
    emb = Embedder(args.model)

    gpath = os.path.join(OUT, "gallery%s.npy" % args.tag)
    if not os.path.exists(gpath):
        gal = np.stack([emb.embed(Image.open(os.path.join(args.data, s, "0.png"))) for s in subs])
        np.save(gpath, gal)
        print("gallery done", gal.shape, flush=True)

    t_start = time.time()
    for c in ORDER:
        out = os.path.join(OUT, "emb%s_%s.npz" % (args.tag, c))
        if os.path.exists(out):
            continue
        if time.time() - t_start > args.budget:
            print("budget reached", flush=True)
            return
        t0 = time.time()
        P, B = [], []
        for s in subs:
            imgs = [LADDER[c](Image.open(os.path.join(args.data, s, "%d.png" % i))) for i in probes[s]]
            B += [laplacian_var(im) for im in imgs]
            rows = []
            for k in range(0, len(imgs), args.bs):
                chunk = prep_batch(imgs[k:k + args.bs])
                e = emb.sess.run(None, {emb.inp: chunk})[0]
                e = e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-12)
                rows.append(e)
            P.append(np.concatenate(rows))
        np.savez(out, probes=np.array(P), blurvar=np.array(B))
        print("%s: %d imgs in %.1fs" % (c, len(subs) * args.n_probes, time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
