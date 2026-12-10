"""Final tables for the paper: both backbones, enrolment size 1 vs 3, gating, fusion.

Cohort rule: the six probe images per identity are drawn from image indices 1..71.
Identities whose probe draw includes image 1 or image 2 are dropped, because the
three-enrolment gallery is the mean of images 0, 1 and 2, so those probes would be
adjacent to (and for image 1 and 2, literally inside) the enrolment set. Every number
in the tables is computed on the remaining identities only, and the same cohort is
used for every condition and both enrolment sizes.
"""
import glob, os, json
import numpy as np

OUT = "/downloads/paper/results"
ORDER = ["clean", "res64", "res48", "res32", "res24", "blur1.5", "blur3.0",
         "motion7", "jpeg25", "jpeg10", "lowlight", "occl30", "classroom"]
ENROL_EXTRA = (1, 2)  # images used by the three-enrolment gallery, beyond image 0


def norm(a):
    return a / (np.linalg.norm(a, axis=-1, keepdims=True) + 1e-12)


def probe_draw(n_ids, seed=0):
    rng = np.random.default_rng(seed)
    return [sorted(rng.choice(np.arange(1, 72), size=6, replace=False).tolist()) for _ in range(n_ids)]


def cohort_mask(n_ids):
    draws = probe_draw(n_ids)
    return np.array([not (set(p) & set(ENROL_EXTRA)) for p in draws])


def metrics(P, G, cleanP=None):
    S = np.einsum("nkd,md->nkm", P, G)
    n = S.shape[0]
    r1 = float((S.argmax(-1) == np.arange(n)[:, None]).mean())
    k3 = float((S[:, :3, :].mean(1).argmax(-1) == np.arange(n)).mean())
    k6 = float((S[:, :, :].mean(1).argmax(-1) == np.arange(n)).mean())
    same = np.take_along_axis(S, np.arange(n)[:, None, None].repeat(S.shape[1], 1), axis=-1)[..., 0]
    mask = np.ones_like(S, dtype=bool)
    for i in range(n):
        mask[i, :, i] = False
    imp = S[mask]
    thr = np.quantile(imp, 0.99)
    tar = float((same >= thr).mean())
    part = np.partition(S, -2, axis=-1)
    margin = (part[..., -1] - part[..., -2]).ravel()
    correct = (S.argmax(-1) == np.arange(n)[:, None]).ravel()
    order = np.argsort(-margin)
    cov = {}
    for f in (0.9, 0.75, 0.5):
        keep = order[: max(1, int(round(f * margin.size)))]
        cov[f] = float(correct[keep].mean())
    drift = float((P * cleanP).sum(-1).mean()) if cleanP is not None else float("nan")
    return dict(rank1=r1, k3=k3, k6=k6, tar=tar, cov90=cov[0.9], cov75=cov[0.75], cov50=cov[0.5], drift=drift)


def load_mfn():
    G = norm(np.load(os.path.join(OUT, "gallery_1k.npy")))
    E = norm(np.load(os.path.join(OUT, "gallery_extra_1k.npy")))
    conds = {c: norm(np.load(os.path.join(OUT, "emb_1k_%s.npz" % c))["probes"]) for c in ORDER}
    return G, E, conds


def load_fn(n_ids=500):
    G = norm(np.load(os.path.join(OUT, "gallery_fn.npy")))[:n_ids]
    E = norm(np.load(os.path.join(OUT, "gallery_extra_fn.npy")))[:n_ids]
    conds = {}
    for c in ORDER:
        files = sorted(glob.glob(os.path.join(OUT, "emb_fn_%s_b*.npz" % c)))
        P = np.concatenate([np.load(p)["probes"] for p in files], 0)
        conds[c] = norm(P)[:n_ids]
    return G, E, conds


def spearman(a, b):
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    ra -= ra.mean(); rb -= rb.mean()
    return float((ra @ rb) / (np.linalg.norm(ra) * np.linalg.norm(rb)))


def main():
    rows = []
    keep1k = cohort_mask(1000)
    keep500 = keep1k[:500]           # FaceNet cohort is the first 500 identities
    keep_mfn500 = np.where(keep1k)[0]
    keep_mfn500 = keep_mfn500[keep_mfn500 < 500]

    G1, GE, C1 = load_mfn()
    G1k, GEk = G1[keep1k], GE[keep1k]
    C1k = {c: P[keep1k] for c, P in C1.items()}
    clean1 = C1k["clean"]
    for c in ORDER:
        m = metrics(C1k[c], G1k, clean1)
        m.update(backbone="MobileFaceNet-ArcFace", ids=int(keep1k.sum()), gallery=1, condition=c)
        rows.append(m)
    G3 = norm(G1k + GEk.sum(1))
    for c in ORDER:
        m = metrics(C1k[c], G3, clean1)
        m.update(backbone="MobileFaceNet-ArcFace", ids=int(keep1k.sum()), gallery=3, condition=c)
        rows.append(m)

    F1, FE, CF = load_fn(500)
    F1k, FEk = F1[keep500], FE[keep500]
    CFk = {c: P[keep500] for c, P in CF.items()}
    cleanF = CFk["clean"]
    for c in ORDER:
        m = metrics(CFk[c], F1k, cleanF)
        m.update(backbone="FaceNet-VGGFace2", ids=int(keep500.sum()), gallery=1, condition=c)
        rows.append(m)
    F3 = norm(F1k + FEk.sum(1))
    for c in ORDER:
        m = metrics(CFk[c], F3, cleanF)
        m.update(backbone="FaceNet-VGGFace2", ids=int(keep500.sum()), gallery=3, condition=c)
        rows.append(m)

    # like-for-like backbone comparison at the same identities, gallery 1
    Gm, Cm = G1[keep_mfn500], {c: P[keep_mfn500] for c, P in C1.items()}
    for c in ORDER:
        m = metrics(Cm[c], Gm, Cm["clean"])
        m.update(backbone="MobileFaceNet-ArcFace", ids=int(len(keep_mfn500)), gallery=1, condition=c)
        rows.append(m)

    keys = ["backbone", "ids", "gallery", "condition", "rank1", "k3", "k6", "tar", "cov90", "cov75", "cov50", "drift"]
    with open(os.path.join(OUT, "final_tables.csv"), "w") as f:
        f.write(",".join(keys) + "\n")
        for r in rows:
            f.write(",".join([str(r[k]) if isinstance(r[k], str) else (str(int(r[k])) if k == "ids" else "%.4f" % r[k]) for k in keys]) + "\n")

    mfn500 = [r for r in rows if r["backbone"].startswith("MobileFace") and r["gallery"] == 1 and r["ids"] == len(keep_mfn500)]
    fn500 = [r for r in rows if r["backbone"].startswith("FaceNet") and r["gallery"] == 1]
    rho = spearman([r["rank1"] for r in mfn500], [r["rank1"] for r in fn500])
    print("cohort: mfn", int(keep1k.sum()), "of 1000; fn", int(keep500.sum()), "of 500; matched", len(keep_mfn500))
    print("spearman of condition ordering across backbones (matched cohort):", round(rho, 3))

    json.dump({"spearman_matched": rho, "n_mfn_1k": int(keep1k.sum()), "n_fn_500": int(keep500.sum()),
               "n_matched": len(keep_mfn500), "dropped_mfn": int((~keep1k).sum()),
               "dropped_fn": int((~keep500).sum())},
              open(os.path.join(OUT, "final_stats.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
