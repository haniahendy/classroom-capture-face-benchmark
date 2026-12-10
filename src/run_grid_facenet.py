"""Same ladder, FaceNet (InceptionResnetV1 / VGGFace2) backbone, resumable in blocks."""
import argparse, os, time
import numpy as np
from PIL import Image
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from degrade import LADDER, ORDER, laplacian_var
from embed_facenet import FaceNet

OUT = "/downloads/paper/results"
KEY = ["clean", "res48", "res24", "blur3.0", "jpeg10", "lowlight", "classroom"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/downloads/paper/digiface_1k")
    ap.add_argument("--n-ids", type=int, default=500)
    ap.add_argument("--n-probes", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--budget", type=float, default=90.0)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--block", type=int, default=250)
    ap.add_argument("--only", default="")
    ap.add_argument("--tag", default="_fn")
    args = ap.parse_args()
    conds = args.only.split(",") if args.only else KEY
    rng = np.random.default_rng(args.seed)
    subs = sorted(os.listdir(args.data), key=int)[: args.n_ids]
    probes = {s: sorted(rng.choice(np.arange(1, 72), size=args.n_probes, replace=False).tolist()) for s in subs}
    net = FaceNet()

    gpath = os.path.join(OUT, "gallery%s.npy" % args.tag)
    if not os.path.exists(gpath):
        gal = np.stack([net.embed(Image.open(os.path.join(args.data, s, "0.png"))) for s in subs])
        np.save(gpath, gal)
        print("gallery done", gal.shape, flush=True)

    t_start = time.time()
    for c in conds:
        for b0 in range(0, len(subs), args.block):
            blk = subs[b0:b0 + args.block]
            out = os.path.join(OUT, "emb%s_%s_b%03d.npz" % (args.tag, c, b0))
            if os.path.exists(out):
                continue
            if time.time() - t_start > args.budget:
                print("budget reached", flush=True)
                return
            t0 = time.time()
            P, B = [], []
            for s in blk:
                imgs = [LADDER[c](Image.open(os.path.join(args.data, s, "%d.png" % i))) for i in probes[s]]
                B += [laplacian_var(im) for im in imgs]
                rows = []
                for k in range(0, len(imgs), args.bs):
                    rows.append(net.embed_many(imgs[k:k + args.bs]))
                P.append(np.concatenate(rows))
            np.savez(out, probes=np.array(P), blurvar=np.array(B))
            print("%s b%03d: %d imgs in %.1fs" % (c, b0, len(blk) * args.n_probes, time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
