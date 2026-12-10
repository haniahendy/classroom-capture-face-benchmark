"""Final figure: backbone comparison on the matched cohort and the enrolment-size effect."""
import matplotlib
matplotlib.use("Agg")
import json
import matplotlib.pyplot as plt
import pandas as pd

OUT = "/downloads/paper/results"
df = pd.read_csv(OUT + "/final_tables.csv")
_st = json.load(open(OUT + "/final_stats.json"))
N1, N5 = _st["n_mfn_1k"], _st["n_fn_500"]
ORDER = ["clean", "res64", "res48", "res32", "res24", "blur1.5", "blur3.0",
         "motion7", "jpeg25", "jpeg10", "lowlight", "occl30", "classroom"]


def pick(bb, ids, gal):
    d = df[(df.backbone == bb) & (df.ids == ids) & (df.gallery == gal)]
    return d.set_index("condition").loc[ORDER]


m1 = pick("MobileFaceNet-ArcFace", 418, 1)
f1 = pick("FaceNet-VGGFace2", 418, 1)
m3 = pick("MobileFaceNet-ArcFace", 839, 3)
m1k = pick("MobileFaceNet-ArcFace", 839, 1)

fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.6))
y = range(len(ORDER))
ax[0].plot(m1.rank1.values, list(y), "o-", color="#3b7dd8", label="MobileFaceNet, 1 frame")
ax[0].plot(m1.k3.values, list(y), "s--", color="#3b7dd8", alpha=0.55, label="MobileFaceNet, 3 frames")
ax[0].plot(f1.rank1.values, list(y), "o-", color="#c94f4f", label="FaceNet, 1 frame")
ax[0].plot(f1.k3.values, list(y), "s--", color="#c94f4f", alpha=0.55, label="FaceNet, 3 frames")
ax[0].set_yticks(list(y))
ax[0].set_yticklabels(ORDER, fontsize=9)
ax[0].set_xlabel("rank-1 identification (%d identities)"%N5)
ax[0].set_title("Backbone vs capture condition")
ax[0].legend(fontsize=7.5, loc="lower right")
ax[0].grid(alpha=0.3)
ax[0].invert_yaxis()

ax[1].plot(m1k.rank1.values, list(y), "o-", color="#3b7dd8", label="1 enrolment image")
ax[1].plot(m3.rank1.values, list(y), "s-", color="#2e8b57", label="3 enrolment images")
ax[1].set_yticks(list(y))
ax[1].set_yticklabels(ORDER, fontsize=9)
ax[1].set_xlabel("rank-1 identification (%d identities)"%N1)
ax[1].set_title("Enrolment size buys back accuracy")
ax[1].legend(fontsize=8, loc="lower right")
ax[1].grid(alpha=0.3)
ax[1].invert_yaxis()
plt.tight_layout()
p = OUT + "/final_chart.png"
plt.savefig(p, dpi=135)
print(p)
print("MFN500 clean %.3f res24 %.3f blur3.0 %.3f" % (
    m1.loc["clean", "rank1"], m1.loc["res24", "rank1"], m1.loc["blur3.0", "rank1"]))
