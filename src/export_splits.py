"""Export the exact split used in the paper, so the benchmark can be reproduced without
shipping any images.

Identity folders are DigiFace-1M `subjects_0-1999_72_imgs` folders, sorted numerically.
Enrolment uses image index 0 (and indices 1 and 2 for the three-enrolment condition).
Probes are six indices drawn from 1..71 with numpy.random.default_rng(0), in identity
order. Identities whose probe draw contains image 1 or 2 are flagged out of the cohort,
because the three-enrolment gallery uses those images.
"""
import json, os
import numpy as np

OUT = "/downloads/paper/repo/splits"
SEED = 0
N_PROBES = 6
ENROL = [0, 1, 2]
PROBE_POOL = list(range(1, 72))
N1, N5 = 1000, 500


def draw(n_ids):
    rng = np.random.default_rng(SEED)
    out = []
    for i in range(n_ids):
        probes = sorted(int(x) for x in rng.choice(np.arange(1, 72), size=N_PROBES, replace=False))
        out.append({
            "identity_index": i,
            "enrolment_images": ENROL,
            "probe_images": probes,
            "in_cohort": not (set(probes) & {1, 2}),
        })
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    all_ids = draw(N1)
    mfn = {
        "dataset": "DigiFace-1M, subjects_0-1999_72_imgs",
        "identity_folder_order": "numeric ascending, first 1000 folders",
        "seed": SEED,
        "n_probe_images": N_PROBES,
        "probe_pool": [1, 71],
        "enrolment_images": ENROL,
        "n_identities": N1,
        "n_in_cohort": sum(1 for r in all_ids if r["in_cohort"]),
        "identities": all_ids,
    }
    fn = dict(mfn)
    fn["identity_folder_order"] = "numeric ascending, first 500 folders (subset of the MobileFaceNet split)"
    fn["n_identities"] = N5
    fn["identities"] = all_ids[:N5]
    fn["n_in_cohort"] = sum(1 for r in all_ids[:N5] if r["in_cohort"])
    json.dump(mfn, open(os.path.join(OUT, "split_mobilefacenet_1000.json"), "w"), indent=1)
    json.dump(fn, open(os.path.join(OUT, "split_facenet_500.json"), "w"), indent=1)
    print("mfn cohort", mfn["n_in_cohort"], "of", N1, "| fn cohort", fn["n_in_cohort"], "of", N5)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
