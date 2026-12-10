import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "/downloads/paper/results"
rows = json.load(open(os.path.join(OUT, "pilot_results.json")))
rows = [r for r in rows if r["condition"] != "clean"]
rows.sort(key=lambda r: r["rank1"])
names = [r["condition"] for r in rows]
r1 = [r["rank1"] for r in rows]
k3 = [r["rank1_k3"] for r in rows]

fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
y = range(len(names))
ax[0].barh([i + 0.2 for i in y], r1, height=0.4, label="single frame", color="#c94f4f")
ax[0].barh([i - 0.2 for i in y], k3, height=0.4, label="3-frame fusion", color="#3b7dd8")
ax[0].set_yticks(list(y))
ax[0].set_yticklabels(names, fontsize=9)
ax[0].set_xlim(0.5, 1.0)
ax[0].set_xlabel("rank-1 identification")
ax[0].set_title("Degradation vs recovery (143 identities, pilot)")
ax[0].legend(fontsize=8, loc="lower right")
ax[0].grid(axis="x", alpha=0.3)

for cond, color in (("blur3.0", "#c94f4f"), ("res24", "#3b7dd8"), ("classroom", "#2e8b57")):
    r = next(x for x in rows if x["condition"] == cond)
    cov = [0.5, 0.75, 0.9, 1.0]
    acc = [r["rank1_cov50"], r["rank1_cov75"], r["rank1_cov90"], r["rank1_cov100"]]
    ax[1].plot(cov, acc, marker="o", color=color, label=cond)
ax[1].set_xlabel("coverage (fraction of frames accepted by margin gate)")
ax[1].set_ylabel("rank-1 among accepted")
ax[1].set_title("Margin gating: accuracy vs coverage")
ax[1].grid(alpha=0.3)
ax[1].legend(fontsize=8)
plt.tight_layout()
p = os.path.join(OUT, "pilot_chart.png")
plt.savefig(p, dpi=130)
print(p)
