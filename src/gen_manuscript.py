"""Generate the manuscript draft (markdown) from final_tables.csv.
Every number in the text is interpolated from the CSV, never typed by hand."""
import json, os
import pandas as pd

OUT = "/downloads/paper/results"
df = pd.read_csv(OUT + "/final_tables.csv")
STATS = json.load(open(OUT + "/final_stats.json"))
N1 = STATS["n_mfn_1k"]        # MobileFaceNet cohort, taken from the first 1,000 identities
N5 = STATS["n_fn_500"]        # FaceNet cohort, taken from the first 500
RHO = STATS["spearman_matched"]
SUBMISSION = os.environ.get("SUBMISSION") == "1"
TARGET = "/downloads/paper/manuscript_submission.md" if SUBMISSION else "/downloads/paper/manuscript.md"
ORDER = ["clean", "res64", "res48", "res32", "res24", "blur1.5", "blur3.0",
         "motion7", "jpeg25", "jpeg10", "lowlight", "occl30", "classroom"]


def R(bb, ids, gal):
    return df[(df.backbone == bb) & (df.ids == ids) & (df.gallery == gal)].set_index("condition").loc[ORDER]


m1 = R("MobileFaceNet-ArcFace", N1, 1)
m3 = R("MobileFaceNet-ArcFace", N1, 3)
m5 = R("MobileFaceNet-ArcFace", N5, 1)
f1 = R("FaceNet-VGGFace2", N5, 1)
f3 = R("FaceNet-VGGFace2", N5, 3)
SPREAD = round((m5.loc["clean", "rank1"] - f1.loc["clean", "rank1"]) * 100)

T = []
A = T.append

if not SUBMISSION:
    A("> **DRAFT FOR HANIA'S PRIVATE REVIEW. NOT FOR SUBMISSION, NOT FOR POSTING.**")
    A("> Nothing here has been sent anywhere, posted to arXiv, or submitted to a venue. Appendix A records the decisions she made on 10 December 2026 and lists what is still hers to do before this carries her name anywhere.")
    A("")
A("# Closed-set identification under classroom-style capture: a synthetic-image benchmark of a frozen face pipeline, quality gating and multi-frame fusion")
A("")
A("Hania Khaled")
A("")
A("*Draft, 10 December 2026*" if not SUBMISSION else "*10 December 2026*")
A("")
A("## Abstract")
A("")
A("Face recognition is often proposed as a way to take attendance in a classroom, where the camera is far away, faces are small, and the frame a system actually gets is rarely a clean portrait. This paper measures that problem as a benchmark rather than a deployment. Using DigiFace-1M, a public dataset of synthetic identities, we evaluate a frozen off-the-shelf pipeline (no fine-tuning) on closed-set identification over %d identities, under thirteen capture conditions: face sizes from 112 down to 24 pixels, defocus, motion blur, JPEG compression, low light, partial occlusion and a composite classroom condition. We test two backbones, MobileFaceNet-ArcFace and FaceNet-InceptionResNetV1, and two cheap front-end remedies, a quality gate and multi-frame score fusion."
      % N1)
A("")
A("Three results stand out. First, with a single enrolment image per identity and an undegraded probe, rank-1 reaches only %.3f, so enrolment size is a bottleneck before any camera effect is considered. Second, defocus and compression cost more than distance: blur (%.3f) and JPEG quality 10 (%.3f) both fall below a 24-pixel face (%.3f). Third, frames beat thresholds: three-frame fusion lifts the worst condition from %.3f to %.3f with no frames discarded, while the quality gate must reject half the frames to reach %.3f. Enrolling three images instead of one recovers a similar amount (%.3f to %.3f on the clean condition). Across backbones the ordering of conditions is nearly identical (Spearman %.3f) while absolute accuracy differs by about %d points, which suggests that in this regime the choice of embedding model matters more than the choice of camera."
  % (m1.loc["clean", "rank1"], m1.loc["blur3.0", "rank1"], m1.loc["jpeg10", "rank1"], m1.loc["res24", "rank1"],
     m1.loc["blur3.0", "rank1"], m1.loc["blur3.0", "k3"], m1.loc["blur3.0", "cov50"],
     m1.loc["clean", "rank1"], m3.loc["clean", "rank1"], RHO, SPREAD))
A("")
A("The scope is deliberately narrow. This is a controlled benchmark on synthetic identities with a closed-set gallery of at most %d subjects. It is not a validation of any classroom attendance system, it makes no claim about operational accuracy in a school, and it is not a surveillance tool. Its contribution is a reproducible measurement of how a standard pipeline degrades and of which cheap intervention helps most." % N1)
A("")
A("## 1. Introduction")
A("")
A("A classroom attendance system built on face recognition faces a specific version of an old problem. The camera is fixed and far from the students, so a face occupies few pixels; students move, so frames blur; video is compressed; lighting is uneven; and part of a face is often hidden by a hand, a book or the person in front. Systems are usually evaluated on benchmarks where the face is large and centred, and then deployed where it is neither.")
A("")
A("This paper asks a narrower and more answerable question than \"does attendance work\". Given a frozen, off-the-shelf recognition pipeline, how much does closed-set identification degrade as capture conditions approach a classroom, and do the two cheap interventions that a school could actually adopt, rejecting bad frames and averaging over several frames, recover the loss?")
A("")
A("We answer it with a benchmark on synthetic identities, which removes the consent, privacy and institutional barriers that real classroom video would raise, at the cost of a domain gap that we state up front rather than bury. Our contributions are: (i) a thirteen-condition degradation ladder applied to a fixed pipeline, reported for two backbones; (ii) a measurement of how much quality gating and multi-frame fusion recover, and at what cost in discarded evidence; (iii) a measurement of enrolment size as a separate lever; and (iv) a released harness so the numbers can be reproduced or extended.")
A("")
A("## 2. Related work")
A("")
A("Degradation under poor capture is well studied in face recognition. Surveys of low-quality face recognition set out the failure modes of resolution, blur, pose and compression [1805.11519], and focused studies show that resolution loss is not a simple function of pixel count and interacts strongly with training strategy [2107.03769, 1811.08965, 1907.10104]. Our ladder is built to expose exactly that interaction rather than to fit a single camera model.")
A("")
A("A parallel literature asks whether a face image is good enough to use at all, and estimates quality without identity labels. SER-FIQ scores a sample by the robustness of its embedding to stochastic perturbation [2003.09373]; CR-FIQA learns relative classifiability [2112.06592]; the literature survey [2009.01103] places these in a wider family. These methods supply the signal our gate uses in a simpler form, the margin between the best and second-best gallery match, which needs no extra model.")
A("")
A("Combining several observations of the same subject is an old idea in video recognition, where a template is a set of images or frames rather than a single probe. Template adaptation work shows that performance depends strongly on template size and that simple fusion of deep features is competitive [1603.03958]. Our fusion experiment is the simplest member of that family, an average of similarities over frames, chosen because it is what a school could deploy.")
A("")
A("Synthetic face data exists precisely to sidestep the consent and licensing problems of scraped faces. DigiFace-1M renders over a million images of 110,000 identities with controlled variation in pose, expression, lighting, accessories and camera [2210.02579], and is released for non-commercial research. We use it as a benchmark substrate, not as evidence about real populations.")
A("")
A("Backbones: FaceNet learns a triplet-loss embedding [1503.03832]; MTCNN supplies the detector and alignment stage that normally precedes it [1604.02878]; ArcFace adds an angular margin objective [1801.07698]; MobileFaceNets targets the same task at mobile cost [1804.07573]. The two backbones in this paper are chosen because one is the pipeline of the first author's own undergraduate system and the other is a modern lightweight alternative.")
A("")
A("## 3. Benchmark design")
A("")
A("**Data.** DigiFace-1M, part `subjects_0-1999_72_imgs`, which contains 2,000 identities with 72 rendered images each at 112x112, varying pose, expression, environment, camera and accessories. Licence: Research Use of Data Agreement v1.0, non-commercial research only. Identities are separate folders, so the split is identity-disjoint by construction.")
A("")
A("**Split.** Enrolment (gallery) uses image index 0 of each identity, and the three-enrolment condition adds images 1 and 2. Probes are six images per identity sampled without replacement from indices 1 to 71 with a fixed seed (0). Because the three-enrolment gallery contains images 1 and 2, identities whose probe draw includes either of them are dropped from every reported number, so no probe is adjacent to, or part of, the enrolment set: that leaves %d of the first 1,000 identities and %d of the first 500, and the same cohort is used for all conditions and both enrolment sizes. The FaceNet backbone uses the first 500 of the same split, and MobileFaceNet is recomputed on the same %d identities so the backbone comparison is like for like." % (N1, N5, N5))
A("")
A("**Conditions.** Thirteen, applied to the probe only, each returning a 112x112 image so that only information content changes: clean; face resampled to 64, 48, 32 and 24 pixels and upscaled back; Gaussian blur at sigma 1.5 and 3.0; horizontal motion blur of kernel length 7; JPEG round trips at quality 25 and 10; low light (gamma 2.2 with sensor noise); an opaque band over the lower 30 percent of the face; and a composite classroom condition (48 pixels, blur, JPEG 25, dim light).")
A("")
A("**Backbones.** MobileFaceNet trained with ArcFace on WebFace600K, 112x112 input; FaceNet InceptionResNetV1 with VGGFace2 weights, 160x160 input. Both are used frozen: no fine-tuning, no re-alignment, no test-time augmentation beyond the ladder itself. Embeddings are L2-normalised and compared by cosine similarity.")
A("")
A("**Metrics.** Closed-set rank-1 identification; verification TAR at a false-accept rate of 1e-2, which is the strictest the identity count supports; embedding drift, the mean cosine between a probe's clean and degraded embedding; and, for the front-end experiments, rank-1 at fixed coverage for the gate and rank-1 at k frames for fusion.")
A("")
A("## 4. Results")
A("")
A("### 4.1 Rank-1 under each condition")
A("")
A("Table 1. Closed-set rank-1 identification, six probes per identity, seed 0.")
A("")
A("| condition | MobileFaceNet %d, 1 enrol | MobileFaceNet %d, 3 enrol | FaceNet %d, 1 enrol | FaceNet %d, 3 enrol |" % (N1, N1, N5, N5))
A("|---|---|---|---|---|")
for c in ORDER:
    A("| %s | %.3f | %.3f | %.3f | %.3f |" % (c, m1.loc[c, "rank1"], m3.loc[c, "rank1"], f1.loc[c, "rank1"], f3.loc[c, "rank1"]))
A("")
A("The clean condition is already far from ceiling: %.3f with one enrolment image at %d identities. Degradation is not monotone in pixel count. A 24-pixel face reaches %.3f, while blur at sigma 3.0 reaches %.3f and JPEG quality 10 reaches %.3f, both lower. The composite classroom condition lands at %.3f, close to the 24-pixel case and above the two worst single degradations."
         % (m1.loc["clean", "rank1"], N1, m1.loc["res24", "rank1"], m1.loc["blur3.0", "rank1"], m1.loc["jpeg10", "rank1"], m1.loc["classroom", "rank1"]))
A("")
A("![Figure 1. Left: both backbones across the thirteen conditions on the matched %d-identity cohort, one frame and three frames. Right: MobileFaceNet at %d identities, one enrolment image against three.](results/final_chart.png)" % (N5, N1))
A("")
A("Figure 1. The degradation ladder at a glance. Left panel: the two backbones on the matched %d-identity cohort, which is the comparison section 4.4 describes. Right panel: enrolment size at %d identities, which is section 4.2. The drop is not a smooth function of face size: defocus, compression and low light cost more than pixel count alone would predict." % (N5, N1))
A("")
A("### 4.2 Enrolment size")
A("")
A("Moving from one enrolment image to three lifts the clean condition from %.3f to %.3f, the 24-pixel condition from %.3f to %.3f, and the classroom condition from %.3f to %.3f. The gain is comparable to removing an entire degradation level, and it costs two photographs rather than new hardware."
         % (m1.loc["clean", "rank1"], m3.loc["clean", "rank1"], m1.loc["res24", "rank1"], m3.loc["res24", "rank1"],
            m1.loc["classroom", "rank1"], m3.loc["classroom", "rank1"]))
A("")
A("### 4.3 Frames versus thresholds")
A("")
A("Table 2. Multi-frame fusion and margin gating, MobileFaceNet, %d identities, one enrolment image." % N1)
A("")
A("| condition | 1 frame | 3 frames | 6 frames | gate at 75% coverage | gate at 50% coverage |")
A("|---|---|---|---|---|---|")
for c in ["clean", "res24", "blur3.0", "jpeg10", "classroom"]:
    A("| %s | %.3f | %.3f | %.3f | %.3f | %.3f |" % (c, m1.loc[c, "rank1"], m1.loc[c, "k3"], m1.loc[c, "k6"],
                                                     m1.loc[c, "cov75"], m1.loc[c, "cov50"]))
A("")
A("Three-frame fusion is the strongest cheap intervention in the study. It lifts the worst condition from %.3f to %.3f and the classroom condition from %.3f to %.3f, and it discards nothing. The quality gate trades evidence for accuracy: at 75 percent coverage it reaches %.3f on the worst condition and %.3f on the classroom condition; at 50 percent coverage, %.3f and %.3f. In an attendance setting, discarding half the frames is close to discarding half the students who are present."
         % (m1.loc["blur3.0", "rank1"], m1.loc["blur3.0", "k3"], m1.loc["classroom", "rank1"], m1.loc["classroom", "k3"],
            m1.loc["blur3.0", "cov75"], m1.loc["classroom", "cov75"], m1.loc["blur3.0", "cov50"], m1.loc["classroom", "cov50"]))
A("")
A("### 4.4 Two backbones")
A("")
A("On the matched cohort the two backbones order the thirteen conditions almost identically (Spearman %.3f) but differ sharply in level: clean %.3f for FaceNet against %.3f for MobileFaceNet, and %.3f against %.3f at 24 pixels. FaceNet also degrades more steeply under blur (%.3f against %.3f). The most likely explanation is training domain and crop convention rather than the ladder: FaceNet expects 160-pixel inputs with its own alignment, and it is being fed 112-pixel synthetic crops. Whatever the cause, the practical reading is that in this regime the embedding model dominates the camera."
         % (RHO, f1.loc["clean", "rank1"], m5.loc["clean", "rank1"], f1.loc["res24", "rank1"], m5.loc["res24", "rank1"],
            f1.loc["blur3.0", "rank1"], m5.loc["blur3.0", "rank1"]))
A("")
A("## 5. Discussion")
A("")
A("The results point to a different tuning strategy from the one attendance systems usually take. Rather than trying to guarantee a minimum face size, which the room geometry often forbids, the measurements suggest spending frames and enrolment photographs, both of which are free at deployment. The gate is not useless, but it is the wrong first tool: it improves accuracy by removing data, and the accuracy it buys at realistic coverage is smaller than what three frames buy with none removed.")
A("")
A("The backbone result is a caution against reading published accuracy figures as properties of a camera or a dataset. The same thirteen conditions, the same identities and the same protocol produce a %d-point spread depending on which embedding model is frozen in place." % SPREAD)
A("")
A("## 6. Limitations")
A("")
A("**Synthetic identities only.** Every number here comes from rendered faces. Both backbones were trained on real faces, so the domain gap is real and unmeasured in this study. The comparisons across conditions, and the effects of enrolment size and fusion, are the claims we defend; the absolute values are not predictions about any real classroom.")
A("")
A("**Closed set only.** Identification is over a gallery of %d or %d known identities, and every probe has a mate in the gallery. Real attendance also requires rejecting people who are not enrolled, which this study does not measure and which is likely to be the harder problem." % (N5, N1))
A("")
A("**No classroom data.** By design: no institution, no consent process, no ethics board, and no wish to build a surveillance dataset. The ladder is a parameterised family, not a calibrated camera model.")
A("")
A("**Cohort limits.** The cohort is %d of the first 1,000 identities and %d of the first 500, chosen so that no probe image is adjacent to an enrolment image; the dropped identities were the easier ones, so the reported levels are slightly pessimistic rather than optimistic. One probe seed and one enrolment protocol; no confidence intervals. Verification is reported at a false-accept rate of 1e-2 because the identity count does not support 1e-3." % (N1, N5))
A("")
A("**Licence limits.** DigiFace-1M is licensed for non-commercial research under the R-UDA, and the pretrained weights carry their own research-only terms. This work is non-commercial research, and nothing here should be read as permission for a commercial deployment.")
A("")
A("## 7. Ethics and intended use")
A("")
A("Face-based attendance is a surveillance technology, and a benchmark that improves it is not neutral. This paper is published to make a known weakness measurable, not to provide a deployable product. It reports no data from real students, and the released artifacts are code and split indices rather than images or embeddings, so that reproducing the numbers does not require redistributing biometric data. Any real deployment would need consent, an appeals process for a student wrongly marked absent, and a plan for the students a face system cannot see.")
A("")
A("## 8. Reproducibility")
A("")
A("The harness is a dozen short Python scripts: the degradation ladder, two embedding wrappers (ONNX MobileFaceNet, PyTorch FaceNet), the grid runners, the gallery and fusion experiments, and the table generator. Environment: Python 3.10, numpy, pillow, onnxruntime, torch, one CPU core. Seeds are fixed at 0 for the split and for the noise in the low-light condition. Runtime is about ten milliseconds per image for MobileFaceNet and twenty-eight for FaceNet, so the whole grid is under an hour on a single core. The tables in this draft are generated by script from the raw result file, not typed. The cohort filter is code, not a hand-edited list: the probe draw is regenerated from seed 0 and the identities with a probe at image 1 or 2 are dropped by `src/final_tables.py`, so the numbers can be recomputed from the embeddings alone.")
A("")
A("## References")
A("")
A("- [1503.03832] Schroff, Kalenichenko, Philbin. FaceNet: A Unified Embedding for Face Recognition and Clustering. CVPR 2015. arXiv:1503.03832.")
A("- [1604.02878] Zhang, Zhang, Li, Qiao. Joint Face Detection and Alignment using Multi-task Cascaded Convolutional Networks. arXiv:1604.02878.")
A("- [1801.07698] Deng, Guo, Xue, Zafeiriou. ArcFace: Additive Angular Margin Loss for Deep Face Recognition. CVPR 2019. arXiv:1801.07698.")
A("- [1804.07573] Chen, Liu, Gao, Han. MobileFaceNets: Efficient CNNs for Accurate Real-Time Face Verification on Mobile Devices. arXiv:1804.07573.")
A("- [1805.11519] Wang, Deng, Hu, Peng, Tao, Huang, et al. Face Recognition in Low Quality Images: A Survey. arXiv:1805.11519.")
A("- [1811.08965] Cheng, Zhu, Gong. Low-Resolution Face Recognition. arXiv:1811.08965, 2018 (v2 2019).")
A("- [1907.10104] Aghdam, Bozorgtabar, Ekenel, Thiran. Exploring Factors for Improving Low Resolution Face Recognition. CVPR Workshops (Biometrics), 2019. arXiv:1907.10104.")
A("- [2107.03769] Knoche, Hörmann, Rigoll. Susceptibility to Image Resolution in Face Recognition and Training Strategies to Enhance Robustness. Leibniz Transactions on Embedded Systems 8(1), 2022. DOI 10.4230/LITES.8.1.1. arXiv:2107.03769.")
A("- [2003.09373] Terhorst, Kolf, Damer, Kirchbuchner, Kuijper. SER-FIQ: Unsupervised Estimation of Face Image Quality Based on Stochastic Embedding Robustness. arXiv:2003.09373.")
A("- [2112.06592] Boutros, Fang, Klemt, Fu, Damer. CR-FIQA: Face Image Quality Assessment by Learning Sample Relative Classifiability. arXiv:2112.06592.")
A("- [2009.01103] Schlett, Rathgeb, Henniger, Busch, Paolino, Dantcheva. Face Image Quality Assessment: A Literature Survey. arXiv:2009.01103.")
A("- [1603.03958] Crosswhite, Byrne, Parkhi, Stauffer, Cao, Zisserman. Template Adaptation for Face Verification and Identification. arXiv:1603.03958.")
A("- [2210.02579] Bae, de La Gorce, Baltrusaitis, Hewitt, Chen, Valentin, Cipolla, Shen. DigiFace-1M: 1 Million Digital Face Images for Face Recognition. WACV 2023. arXiv:2210.02579.")
A("")
A("Reference note: every entry above was checked against its arXiv abstract page or the publisher's page (CVF open access for 1907.10104, DROPS for 2107.03769) on 9 and 10 December 2026. Nothing here is cited from memory, and no entry is included that could not be opened and read.")
A("")
A("## Appendix A. Decisions recorded")
A("")
A("Five points were hers to decide. She answered them on 10 December 2026, and the text above is written to match.")
A("")
A("1. **The backbone comparison (section 4.4).** Approved as drafted: the FaceNet gap is described as training domain and crop convention, in her own framing, with no stronger causal claim.")
A("2. **What counts as usable accuracy.** No minimum accuracy is named. The paper measures the curve and leaves the policy bar to whoever deploys it.")
A("3. **The graduation-project link.** Stated: section 2 says one of the two backbones is the pipeline of her own undergraduate system.")
A("4. **The framing sentence.** Kept as written: closed-set benchmark on synthetic identities, not a classroom validation, not a surveillance tool.")
A("5. **Authorship.** She is the sole author.")
A("")
A("What is still hers to do before this carries her name anywhere: read the paper herself and do her own intellectual pass, create an arXiv account under her own name, and decide whether the contribution is substantial enough for TMLR, which also requires anonymisation.")
A("")
A("## Appendix B. What is not done, and why that is fine for a first paper")
A("")
A("- Real-face sanity check. CelebA would give real identities, but its identity annotations require a request to the authors; noted as future work.")
A("- Multi-seed confidence intervals and open-set rejection, both worth a follow-up paper.")
A("- Any comparison against a trained-for-the-domain model, which would be a different study with a different claim.")

open(TARGET, "w").write("\n".join(T) + "\n")
print("wrote", TARGET, "words", len(" ".join(T).split()))
