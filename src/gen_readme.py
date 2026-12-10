"""Generate repo/README.md so every number in it comes from results/final_tables.csv."""
import json, os, shutil
import pandas as pd

ROOT = "/downloads/paper"
REPO = os.path.join(ROOT, "repo")
df = pd.read_csv(os.path.join(ROOT, "results/final_tables.csv"))
st = json.load(open(os.path.join(ROOT, "results/final_stats.json")))
N1, N5, RHO = st["n_mfn_1k"], st["n_fn_500"], st["spearman_matched"]
ORDER = ["clean", "res64", "res48", "res32", "res24", "blur1.5", "blur3.0",
         "motion7", "jpeg25", "jpeg10", "lowlight", "occl30", "classroom"]


def row(bb, ids, gal):
    return df[(df.backbone == bb) & (df.ids == ids) & (df.gallery == gal)].set_index("condition").loc[ORDER]


m1 = row("MobileFaceNet-ArcFace", N1, 1)
m3 = row("MobileFaceNet-ArcFace", N1, 3)
f1 = row("FaceNet-VGGFace2", N5, 1)

L = []
L.append("# Closed-set identification under classroom-style capture: code, splits and tables\n")
L.append("Code, split indices, derived tables and the figure for a benchmark of a frozen face-recognition pipeline under classroom-style capture conditions, measured on synthetic identities from DigiFace-1M.\n")
L.append("**Scope.** This is a controlled benchmark on synthetic identities with a closed-set gallery. It is not a validation of any classroom attendance system, it makes no claim about operational accuracy in a school, and it is not a surveillance tool. The repository ships no face images and no model weights.\n")
L.append("Status: preprint draft, not submitted anywhere. The paper text is not part of this repository yet.\n")

L.append("## What reproduces what\n")
L.append("| file | does |\n|---|---|")
L.append("| `splits/split_mobilefacenet_1000.json` | identity order, enrolment images, probe indices, cohort flag |")
L.append("| `splits/split_facenet_500.json` | the 500-identity subset used for FaceNet |")
L.append("| `src/degrade.py` | the thirteen-condition degradation ladder |")
L.append("| `src/embed.py` | ONNX MobileFaceNet-ArcFace wrapper (CPU) |")
L.append("| `src/embed_facenet.py` | FaceNet InceptionResNetV1 wrapper (facenet-pytorch, CPU) |")
L.append("| `src/run_grid.py` | runs the ladder for MobileFaceNet, resumable |")
L.append("| `src/run_grid_facenet.py` | runs the ladder for FaceNet, in blocks |")
L.append("| `src/gallery_extra.py` | embeds images 1 and 2 for the three-enrolment gallery |")
L.append("| `src/final_tables.py` | computes every table from the saved embeddings, including the cohort filter |")
L.append("| `src/final_plot.py` | draws `figures/final_chart.png` |")
L.append("| `src/gen_results.py` | writes the results section from the CSV |")
L.append("| `results/final_tables.csv` | every measured number, one row per backbone x cohort x enrolment size x condition |")
L.append("| `results/final_stats.json` | cohort sizes and the Spearman correlation across backbones |")
L.append("| `results/leak_check.json` | the measurement that motivated the cohort filter |")
L.append("")

L.append("## Data\n")
L.append("- DigiFace-1M, part `subjects_0-1999_72_imgs` (2,000 identities, 72 images each, 112x112).")
L.append("- Download: https://facesyntheticspubwedata.z6.web.core.windows.net/wacv-2023/subjects_0-1999_72_imgs.zip (2,938,553,163 bytes).")
L.append("- Repository: https://github.com/microsoft/DigiFace1M")
L.append("- Licence: Research Use of Data Agreement v1.0 (R-UDA), non-commercial research only. Read it before use: https://github.com/microsoft/DigiFace1M/blob/main/LICENSE")
L.append("- **No DigiFace-1M images are redistributed here.** The splits file lists folder names and image indices only. Anyone reproducing the numbers downloads the dataset themselves and accepts its licence.")
L.append("")

L.append("## Pretrained weights\n")
L.append("- MobileFaceNet-ArcFace: `w600k_mbf.onnx` from InsightFace `buffalo_s` (https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_s.zip).")
L.append("- FaceNet InceptionResNetV1: VGGFace2 weights through `facenet-pytorch` (https://github.com/timesler/facenet-pytorch).")
L.append("- **No weights are redistributed here.** Both are research-only; check their terms before any use beyond research.")
L.append("")

L.append("## What is not in this repository\n")
L.append("- No face images, synthetic or real.")
L.append("- No embeddings or embedding files. They are derived from the images and are not redistributable under R-UDA.")
L.append("- No model weights.")
L.append("- Only code, split indices, derived aggregate tables and the figure.\n")

L.append("## Cohort rule\n")
L.append("Probes are six image indices per identity drawn from 1..71 with `numpy.random.default_rng(0)`. The three-enrolment gallery is the mean of images 0, 1 and 2, so identities whose probe draw contains image 1 or image 2 would have a probe inside their own enrolment set. Those identities are dropped from every reported number: %d of the first 1,000 identities and %d of the first 500 remain. `src/final_tables.py` regenerates the draw from the seed and applies the filter, so nothing is a hand-edited list. `results/leak_check.json` records the sizes of the effect before the filter.\n" % (N1, N5))

L.append("## Headline numbers\n")
L.append("Closed-set rank-1, one enrolment image, %d identities (MobileFaceNet-ArcFace):\n" % N1)
L.append("| condition | rank-1 |\n|---|---|")
for c in ORDER:
    L.append("| %s | %.3f |" % (c, m1.loc[c, "rank1"]))
L.append("")
L.append("- Three-frame fusion: worst condition %.3f to %.3f, classroom %.3f to %.3f, nothing discarded." % (
    m1.loc["blur3.0", "rank1"], m1.loc["blur3.0", "k3"], m1.loc["classroom", "rank1"], m1.loc["classroom", "k3"]))
L.append("- Three enrolment images instead of one: clean %.3f to %.3f, classroom %.3f to %.3f." % (
    m1.loc["clean", "rank1"], m3.loc["clean", "rank1"], m1.loc["classroom", "rank1"], m3.loc["classroom", "rank1"]))
L.append("- FaceNet on the same %d identities: clean %.3f against %.3f for MobileFaceNet; the two backbones order the conditions almost identically (Spearman %.3f)." % (
    N5, f1.loc["clean", "rank1"], m1.loc["clean", "rank1"], RHO))
L.append("")

L.append("## Reproducing\n")
L.append("1. Download and unzip DigiFace-1M `subjects_0-1999_72_imgs`; keep the `subjects_0-1999_72_imgs` folder layout (identity folders named by number, images `0.png` .. `71.png`).")
L.append("2. Get the two backbones as above and put `w600k_mbf.onnx` next to the code.")
L.append("3. `python src/run_grid.py --data <dataset dir> --n-ids 1000 --tag _1k` (MobileFaceNet, thirteen conditions).")
L.append("4. `python src/run_grid_facenet.py --data <dataset dir> --n-ids 500 --tag _fn` (FaceNet).")
L.append("5. `python src/gallery_extra.py` (enrolment images 1 and 2).")
L.append("6. `python src/final_tables.py`, then `python src/final_plot.py` and `python src/gen_results.py`.")
L.append("")
L.append("The scripts use absolute paths under `/downloads/paper` from the author's working machine; edit the constants at the top of each file to point at your own directories. Environment: Python 3.10, `numpy`, `pillow`, `onnxruntime`, `torch`, `torchvision`, `facenet-pytorch`, `matplotlib`, `pandas`; one CPU core is enough. Seeds are fixed at 0 for the split and for the low-light noise.\n")

L.append("## Licence\n")
L.append("No licence file is included yet: the code licence is the author's decision and will be added before this repository is made public. If you need terms now, ask the author. DigiFace-1M images and the pretrained weights are not covered by any licence granted here; they keep their own terms.\n")

L.append("## Citation\n")
L.append("If you use this benchmark, cite the paper (not yet posted) and DigiFace-1M:\n")
L.append("Bae, de La Gorce, Baltrusaitis, Hewitt, Chen, Valentin, Cipolla, Shen. DigiFace-1M: 1 Million Digital Face Images for Face Recognition. WACV 2023. arXiv:2210.02579\n")

open(os.path.join(REPO, "README.md"), "w").write("\n".join(L) + "\n")
print("README words", len(" ".join(L).split()))

req = """numpy==1.26.4
pillow
onnxruntime
torch==2.2.2
torchvision==0.17.2
facenet-pytorch
matplotlib
pandas
"""
open(os.path.join(REPO, "requirements.txt"), "w").write(req)
print("wrote requirements.txt")
