"""Metrics, gating and multi-frame fusion for the pilot run."""
import os, json, glob
import numpy as np

OUT = "/downloads/paper/results"
ORDER = ["clean", "res64", "res48", "res32", "res24", "blur1.5", "blur3.0",
         "motion7", "jpeg25", "jpeg10", "lowlight", "occl30", "classroom"]


def load(c):
    d = np.load(os.path.join(OUT, f"emb_{c}.npz"))
    return d["probes"], d["blurvar"]


def rank1(S):
    """S: (N, K, N) probe-gallery similarity. Returns accuracy and margin."""
    top1 = S.argmax(-1)
    n = S.shape[0]
    correct = (top1 == np.arange(n)[:, None])
    part = np.partition(S, -2, axis=-1)
    margin = part[..., -1] - part[..., -2]
    return float(correct.mean()), margin


def verification(S, far=1e-2):
    n, k, _ = S.shape
    same = np.take_along_axis(S, np.arange(n)[:, None, None].repeat(k, 1), axis=-1)[..., 0]
    mask = np.ones_like(S, dtype=bool)
    for i in range(n):
        mask[i, :, i] = False
    imp = S[mask]
    thr = np.quantile(imp, 1 - far)
    tar = float((same >= thr).mean())
    # AUC via rank statistic
    lab = np.concatenate([np.ones(same.size), np.zeros(imp.size)])
    sc = np.concatenate([same.ravel(), imp])
    order = sc.argsort()
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, sc.size + 1)
    n1, n0 = same.size, imp.size
    auc = float((ranks[lab == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
    return tar, auc


def fusion_rank1(S, k):
    return rank1(S[:, :k, :].mean(1)[:, None, :])[0]


def coverage_curve(S, score, steps=(0.0, 0.1, 0.25, 0.5)):
    """Reject the probes with the lowest score, report rank-1 among kept."""
    n, k, _ = S.shape
    top1 = S.argmax(-1)
    correct = (top1 == np.arange(n)[:, None])
    sc = score.ravel()
    co = correct.ravel()
    order = np.argsort(-sc)
    out = {}
    for f in steps:
        m = max(1, int(round((1 - f) * sc.size)))
        keep = order[:m]
        out[f] = float(co[keep].mean())
    return out


def main():
    G = np.load(os.path.join(OUT, "gallery.npy"))
    G = G / np.linalg.norm(G, axis=1, keepdims=True)
    rows = []
    cleanP = None
    for c in ORDER:
        if not os.path.exists(os.path.join(OUT, f"emb_{c}.npz")):
            continue
        P, B = load(c)
        P = P / np.linalg.norm(P, axis=-1, keepdims=True)
        S = np.einsum("nkd,md->nkm", P, G)
        r1, marg = rank1(S)
        tar, auc = verification(S)
        if c == "clean":
            cleanP = P
        drift = float((P * cleanP).sum(-1).mean()) if cleanP is not None else float("nan")
        cov_m = coverage_curve(S, marg)
        rows.append(dict(condition=c, rank1=r1, tar_at_far1e2=tar, auc=auc,
                         embed_drift_vs_clean=drift, blurvar=float(B.mean()),
                         rank1_cov100=cov_m[0.0], rank1_cov90=cov_m[0.1],
                         rank1_cov75=cov_m[0.25], rank1_cov50=cov_m[0.5],
                         rank1_k3=fusion_rank1(S, 3), rank1_k6=fusion_rank1(S, 6)))
    json.dump(rows, open(os.path.join(OUT, "pilot_results.json"), "w"), indent=2)
    hdr = ["condition", "rank1", "tar_at_far1e2", "auc", "embed_drift_vs_clean", "blurvar",
           "rank1_cov100", "rank1_cov90", "rank1_cov75", "rank1_cov50", "rank1_k3", "rank1_k6"]
    with open(os.path.join(OUT, "pilot_results.csv"), "w") as f:
        f.write(",".join(hdr) + "\n")
        for r in rows:
            f.write(",".join([r["condition"]] + [f"{r[h]:.4f}" for h in hdr[1:]]) + "\n")
    print(",".join(["cond", "rank1", "tar1e2", "auc", "drift", "blurvar", "cov90", "cov50", "k3", "k6"]))
    for r in rows:
        print(f"{r['condition']},{r['rank1']:.3f},{r['tar_at_far1e2']:.3f},{r['auc']:.3f},"
              f"{r['embed_drift_vs_clean']:.3f},{r['blurvar']:.1f},{r['rank1_cov90']:.3f},"
              f"{r['rank1_cov50']:.3f},{r['rank1_k3']:.3f},{r['rank1_k6']:.3f}")


if __name__ == "__main__":
    main()
