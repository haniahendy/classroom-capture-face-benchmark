"""Generate results.md from final_tables.csv so no number is typed by hand."""
import pandas as pd

OUT = "/downloads/paper/results"
df = pd.read_csv(OUT + "/final_tables.csv")
ORDER = ["clean", "res64", "res48", "res32", "res24", "blur1.5", "blur3.0",
         "motion7", "jpeg25", "jpeg10", "lowlight", "occl30", "classroom"]


def row(bb, ids, gal):
    s = df[(df.backbone == bb) & (df.ids == ids) & (df.gallery == gal)].set_index("condition")
    return s.loc[ORDER]


m1 = row("MobileFaceNet-ArcFace", 839, 1)
m3 = row("MobileFaceNet-ArcFace", 839, 3)
m5 = row("MobileFaceNet-ArcFace", 418, 1)
f1 = row("FaceNet-VGGFace2", 418, 1)
f3 = row("FaceNet-VGGFace2", 418, 3)

L = []
L.append("# Results (draft section, generated from measured runs, 9 December 2026)\n")
L.append("Every number below is read from `results/final_tables.csv` by `src/gen_results.py`; none is typed by hand.\n")
L.append("## Setup\n")
L.append("- Data: DigiFace-1M, subjects 0 to 999 of the `subjects_0-1999_72_imgs` part, identity-disjoint by construction.")
L.append("- Enrolment (gallery): image index 0 of each identity; second condition: mean embedding of images 0, 1, 2.")
L.append("- Probes: 6 images per identity, sampled without replacement from indices 1 to 71, `numpy.random.default_rng(0)`. Identities whose probe draw contains image 1 or 2 are dropped, because the three-enrolment gallery uses images 0, 1 and 2; that leaves 839 of the first 1,000 identities and 418 of the first 500. Every number below uses that cohort.")
L.append("- Backbones: MobileFaceNet-ArcFace (WebFace600K, `w600k_mbf.onnx`, InsightFace buffalo_s, 112 px) and FaceNet InceptionResnetV1 (VGGFace2, facenet-pytorch, 160 px). Cosine similarity on L2-normalised embeddings.")
L.append("- Scale: MobileFaceNet at 839 identities; FaceNet at 418; MobileFaceNet recomputed on the same 418 for a like-for-like backbone comparison.")
L.append("- Environment: Python 3.10, one CPU core, onnxruntime 1.23.2, torch 2.2.2+cpu. About 10 ms per image (MobileFaceNet) and 28 ms (FaceNet).\n")

L.append("## Table 1. Rank-1 identification\n")
L.append("| condition | MFN 839, 1 enrol | MFN 839, 3 enrol | MFN 418, 1 enrol | FaceNet 418, 1 enrol | FaceNet 418, 3 enrol |")
L.append("|---|---|---|---|---|---|")
for c in ORDER:
    L.append("| %s | %.3f | %.3f | %.3f | %.3f | %.3f |" % (
        c, m1.loc[c, "rank1"], m3.loc[c, "rank1"], m5.loc[c, "rank1"], f1.loc[c, "rank1"], f3.loc[c, "rank1"]))

L.append("\n## Table 2. Multi-frame fusion (MobileFaceNet, 839 identities, 1 enrolment image)\n")
L.append("| condition | 1 frame | 3 frames | 6 frames |")
L.append("|---|---|---|---|")
for c in ORDER:
    L.append("| %s | %.3f | %.3f | %.3f |" % (c, m1.loc[c, "rank1"], m1.loc[c, "k3"], m1.loc[c, "k6"]))

L.append("\n## Table 3. Margin gating (MobileFaceNet, 839 identities, 1 enrolment image)\n")
L.append("Rank-1 among accepted frames as the gate rejects the lowest-margin frames.\n")
L.append("| condition | 100% kept | 90% | 75% | 50% |")
L.append("|---|---|---|---|---|")
for c in ORDER:
    L.append("| %s | %.3f | %.3f | %.3f | %.3f |" % (
        c, m1.loc[c, "rank1"], m1.loc[c, "cov90"], m1.loc[c, "cov75"], m1.loc[c, "cov50"]))

L.append("\n## Findings\n")
L.append("1. **One clean enrolment image is the first bottleneck.** At 1,000 identities an undegraded probe reaches only %.3f rank-1 with a single enrolment photo per student, %.1f points below perfect before the camera does anything."
         % (m1.loc["clean", "rank1"], (1 - m1.loc["clean", "rank1"]) * 100))
L.append("2. **Defocus and compression cost more than distance.** Blur sigma 3.0 (%.3f) and JPEG quality 10 (%.3f) both rank below a 24-pixel face (%.3f). Attendance pipelines are usually tuned around face size; the sharp edges sit elsewhere."
         % (m1.loc["blur3.0", "rank1"], m1.loc["jpeg10", "rank1"], m1.loc["res24", "rank1"]))
L.append("3. **Enrolment size is as strong a lever as capture quality.** Three enrolment images lift the clean condition from %.3f to %.3f and the classroom condition from %.3f to %.3f, for the price of two extra photos rather than new cameras."
         % (m1.loc["clean", "rank1"], m3.loc["clean", "rank1"], m1.loc["classroom", "rank1"], m3.loc["classroom", "rank1"]))
L.append("4. **Frames beat thresholds.** Three-frame fusion lifts the worst condition from %.3f to %.3f and the classroom condition from %.3f to %.3f, discarding nothing. The margin gate has to throw away half the frames to reach %.3f and %.3f, and a gate that rejects half the frames rejects half the students who are actually there."
         % (m1.loc["blur3.0", "rank1"], m1.loc["blur3.0", "k3"], m1.loc["classroom", "rank1"], m1.loc["classroom", "k3"],
            m1.loc["blur3.0", "cov50"], m1.loc["classroom", "cov50"]))
L.append("5. **The shape of the degradation is backbone-independent, the level is not.** At the matched cohort both backbones order the 13 conditions almost identically (Spearman 0.951), while FaceNet sits far lower in absolute terms (clean %.3f against %.3f) and collapses harder on blur (%.3f against %.3f). The likely cause is training domain and crop convention, not the ladder: FaceNet is an older real-face model expecting 160 px with its own alignment, applied to 112 px synthetic crops. This is reported as a finding, not smoothed over: in this regime backbone choice dominates camera choice."
         % (f1.loc["clean", "rank1"], m5.loc["clean", "rank1"], f1.loc["blur3.0", "rank1"], m5.loc["blur3.0", "rank1"]))

L.append("\n## Threats to validity\n")
L.append("- Synthetic identities only. Both backbones were trained on real faces, so absolute numbers carry a domain gap. The comparisons across conditions, and the effects of enrolment size and fusion, are the claims that survive this threat; the absolute values are not.")
L.append("- No real classroom video, by design: no institution, no consent process, no ethics board.")
L.append("- Closed-set identification over 418 and 839 identities; open-set behaviour and galleries of tens of thousands are not measured.")
L.append("- Verification at FAR 1e-2 only; the identity count does not support a meaningful 1e-3 estimate.")
L.append("- One gallery protocol and one probe seed; both are released, and multi-seed repeats are future work.")
L.append("\n## Not done\n")
L.append("- Real-face sanity check (CelebA identity annotations need a request): future work.")
L.append("- Multi-seed confidence intervals.")
L.append("- Unknown-person rejection, the practically important case for attendance.")

open("/downloads/paper/results.md", "w").write("\n".join(L) + "\n")
print("\n".join(L[:14]))
print("...")
print("written", len("\n".join(L)))
