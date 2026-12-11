# Closed-set identification under classroom-style capture: code, splits and tables

Code, split indices, derived tables and the figure for a benchmark of a frozen face-recognition pipeline under classroom-style capture conditions, measured on synthetic identities from DigiFace-1M.

**Scope.** This is a controlled benchmark on synthetic identities with a closed-set gallery. It is not a validation of any classroom attendance system, it makes no claim about operational accuracy in a school, and it is not a surveillance tool. The repository ships no face images and no model weights.

Status: the manuscript is submitted to Preprints.org and is in screening. The DOI and the preprint link will be added here once it is posted. The paper text is not part of this repository yet.

## What reproduces what

| file | does |
|---|---|
| `splits/split_mobilefacenet_1000.json` | identity order, enrolment images, probe indices, cohort flag |
| `splits/split_facenet_500.json` | the 500-identity subset used for FaceNet |
| `src/degrade.py` | the thirteen-condition degradation ladder |
| `src/embed.py` | ONNX MobileFaceNet-ArcFace wrapper (CPU) |
| `src/embed_facenet.py` | FaceNet InceptionResNetV1 wrapper (facenet-pytorch, CPU) |
| `src/run_grid.py` | runs the ladder for MobileFaceNet, resumable |
| `src/run_grid_facenet.py` | runs the ladder for FaceNet, in blocks |
| `src/gallery_extra.py` | embeds images 1 and 2 for the three-enrolment gallery |
| `src/final_tables.py` | computes every table from the saved embeddings, including the cohort filter |
| `src/final_plot.py` | draws `figures/final_chart.png` |
| `src/gen_results.py` | writes the results section from the CSV |
| `results/final_tables.csv` | every measured number, one row per backbone x cohort x enrolment size x condition |
| `results/final_stats.json` | cohort sizes and the Spearman correlation across backbones |
| `results/leak_check.json` | the measurement that motivated the cohort filter |
| `requirements.txt` | pinned versions of the environment used for every number |

## Data

- DigiFace-1M, part `subjects_0-1999_72_imgs` (2,000 identities, 72 images each, 112x112).
- Download: https://facesyntheticspubwedata.z6.web.core.windows.net/wacv-2023/subjects_0-1999_72_imgs.zip (2,938,553,163 bytes).
- Repository: https://github.com/microsoft/DigiFace1M
- Licence: Research Use of Data Agreement v1.0 (R-UDA), non-commercial research only. Read it before use: https://github.com/microsoft/DigiFace1M/blob/main/LICENSE
- **No DigiFace-1M images are redistributed here.** The splits file lists folder names and image indices only. Anyone reproducing the numbers downloads the dataset themselves and accepts its licence.

## Pretrained weights

- MobileFaceNet-ArcFace: `w600k_mbf.onnx` from InsightFace `buffalo_s` (https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_s.zip).
- FaceNet InceptionResNetV1: VGGFace2 weights through `facenet-pytorch` (https://github.com/timesler/facenet-pytorch).
- **No weights are redistributed here.** Both are research-only; check their terms before any use beyond research.

## What is not in this repository

- No face images, synthetic or real.
- No embeddings or embedding files. They are derived from the images and are not redistributable under R-UDA.
- No model weights.
- Only code, split indices, derived aggregate tables and the figure.

## Cohort rule

Probes are six image indices per identity drawn from 1..71 with `numpy.random.default_rng(0)`. The three-enrolment gallery is the mean of images 0, 1 and 2, so identities whose probe draw contains image 1 or image 2 would have a probe inside their own enrolment set. Those identities are dropped from every reported number: 839 of the first 1,000 identities and 418 of the first 500 remain. `src/final_tables.py` regenerates the draw from the seed and applies the filter, so nothing is a hand-edited list. `results/leak_check.json` records the sizes of the effect before the filter.

## Headline numbers

Closed-set rank-1, one enrolment image, 839 identities (MobileFaceNet-ArcFace):

| condition | rank-1 |
|---|---|
| clean | 0.784 |
| res64 | 0.769 |
| res48 | 0.750 |
| res32 | 0.670 |
| res24 | 0.559 |
| blur1.5 | 0.712 |
| blur3.0 | 0.485 |
| motion7 | 0.690 |
| jpeg25 | 0.713 |
| jpeg10 | 0.522 |
| lowlight | 0.552 |
| occl30 | 0.606 |
| classroom | 0.594 |

- Three-frame fusion: worst condition 0.485 to 0.781, classroom 0.594 to 0.874, nothing discarded.
- Three enrolment images instead of one: clean 0.784 to 0.902, classroom 0.594 to 0.736.
- FaceNet on the same 418 identities: clean 0.499 against 0.784 for MobileFaceNet; the two backbones order the conditions almost identically (Spearman 0.951).

## Reproducing

1. Download and unzip DigiFace-1M `subjects_0-1999_72_imgs`; keep the `subjects_0-1999_72_imgs` folder layout (identity folders named by number, images `0.png` .. `71.png`).
2. Get the two backbones as above. `src/run_grid.py` expects the ONNX model at `/downloads/paper/buffalo/w600k_mbf.onnx` by default; put the file there or pass `--model`.
3. `python src/run_grid.py --data <dataset dir> --n-ids 1000 --tag _1k` (MobileFaceNet, thirteen conditions).
4. `python src/run_grid_facenet.py --data <dataset dir> --n-ids 500 --tag _fn` (FaceNet).
5. `python src/gallery_extra.py` (enrolment images 1 and 2).
6. `python src/final_tables.py`, then `python src/final_plot.py` and `python src/gen_results.py`.

The scripts use absolute paths under `/downloads/paper` from the author's working machine. `--data` and `--model` are flags on the two grid runners; the output paths are constants near the top of each script. Point both at your own directories before running. Environment: Python 3.10, `numpy`, `pillow`, `onnxruntime`, `torch`, `torchvision`, `facenet-pytorch`, `matplotlib`, `pandas`; one CPU core is enough. Seeds are fixed at 0 for the split and for the low-light noise.

## Licence

The code in this repository is released under the MIT License; see `LICENSE`. DigiFace-1M images and the pretrained weights are not covered by that licence; they keep their own terms.

## Citation

If you use this benchmark, cite the preprint (DOI to be added here once it is posted) and DigiFace-1M:

Bae, de La Gorce, Baltrusaitis, Hewitt, Chen, Valentin, Cipolla, Shen. DigiFace-1M: 1 Million Digital Face Images for Face Recognition. WACV 2023. arXiv:2210.02579

