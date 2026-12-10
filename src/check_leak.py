"""Quantify and remove enrolment/probe overlap in the three-enrolment condition.

The three-enrolment gallery is the mean of images 0, 1 and 2 per identity, while the
six probes were drawn from images 1..71. For identities whose probe draw contains
image 1 or image 2, an enrolment image is also a probe image, which inflates the
three-enrolment score. This script reports the inflated number, the leakage-free number
on the disjoint cohort, and the number on the overlapping identities.
"""
import json, os
import numpy as np

OUT = "/downloads/paper/results"
ORDER = ["clean", "res64", "res48", "res32", "res24", "blur1.5", "blur3.0",
         "motion7", "jpeg25", "jpeg10", "lowlight", "occl30", "classroom"]


def probes_for(n_ids, seed=0):
    rng = np.random.default_rng(seed)
    return [sorted(rng.choice(np.arange(1, 72), size=6, replace=False).tolist()) for _ in range(n_ids)]


def rank1(gal, pr, ids):
    G = gal[ids]
    G = G / (np.linalg.norm(G, axis=1, keepdims=True) + 1e-12)
    P = pr[ids].reshape(-1, pr.shape[-1])
    P = P / (np.linalg.norm(P, axis=1, keepdims=True) + 1e-12)
    S = P @ G.T
    pred = S.argmax(1)
    truth = np.repeat(np.arange(len(ids)), pr.shape[1])
    return float((pred == truth).mean())


def run(tag, n_ids, label):
    gal = np.load(os.path.join(OUT, "gallery%s.npy" % tag))
    extra = np.load(os.path.join(OUT, "gallery_extra%s.npy" % tag))
    pr3 = np.concatenate([gal[:, None, :], extra], axis=1).mean(1)
    probes = probes_for(n_ids)
    overlap = np.array([1 in p or 2 in p for p in probes])
    clean_ids = np.where(~overlap)[0]
    out = {"label": label, "n_ids": n_ids, "n_overlap": int(overlap.sum()),
           "n_clean": int(len(clean_ids)), "conditions": {}}
    for c in ORDER:
        path = os.path.join(OUT, "emb%s_%s.npz" % (tag, c))
        if os.path.exists(path):
            pr = np.load(path)["probes"]
        else:
            parts = []
            for b in (0, 250):
                bp = os.path.join(OUT, "emb%s_%s_b%03d.npz" % (tag, c, b))
                if not os.path.exists(bp):
                    break
                parts.append(np.load(bp)["probes"])
            if len(parts) != 2:
                continue
            pr = np.concatenate(parts, axis=0)
        if pr.shape[0] != n_ids:
            continue
        d = {
            "rank1_1enrol_all": rank1(gal, pr, np.arange(n_ids)),
            "rank1_3enrol_all": rank1(pr3, pr, np.arange(n_ids)),
            "rank1_1enrol_clean": rank1(gal, pr, clean_ids),
            "rank1_3enrol_clean": rank1(pr3, pr, clean_ids),
        }
        if overlap.sum():
            d["rank1_1enrol_overlap"] = rank1(gal, pr, np.where(overlap)[0])
            d["rank1_3enrol_overlap"] = rank1(pr3, pr, np.where(overlap)[0])
        out["conditions"][c] = d
    return out


res = {"mfn_1k": run("_1k", 1000, "MobileFaceNet, 1000 identities"),
       "fn_500": run("_fn", 500, "FaceNet, 500 identities")}
with open(os.path.join(OUT, "leak_check.json"), "w") as f:
    json.dump(res, f, indent=2)
for k, v in res.items():
    print(k, "n_overlap", v["n_overlap"], "n_clean", v["n_clean"])
    for c in ("clean", "res24", "blur3.0", "classroom"):
        if c in v["conditions"]:
            d = v["conditions"][c]
            print("  %-10s all: 1enrol %.3f 3enrol %.3f | clean: 1enrol %.3f 3enrol %.3f | overlap: 1enrol %.3f 3enrol %.3f"
                  % (c, d["rank1_1enrol_all"], d["rank1_3enrol_all"], d["rank1_1enrol_clean"],
                     d["rank1_3enrol_clean"], d.get("rank1_1enrol_overlap", float("nan")),
                     d.get("rank1_3enrol_overlap", float("nan"))))
