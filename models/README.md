# Model card: twin-detector fold models

Files: t3d-v2-f0.pt to t3d-v2-f4.pt, one per cross-validation fold, PyTorch state
dictionaries (126 MB each, 62.7 M parameters). The weights are stored in half
precision (float16) to halve the package size and are cast back to float32 when
loaded by twin_core.load_model, so inference arithmetic is float32. The largest
rounding change to any weight from this storage format is 0.005.

Network: Feature Pyramid Network decoder on a MiT-B4 (SegFormer family) encoder,
built with segmentation-models-pytorch (smp.create_model("fpn", encoder_name="mit_b4",
classes=3)). Three output classes: background, twin interior, twin boundary
(manuscript Section 2.3).

Training: fold k was trained on the benchmark images not assigned to fold k, under the
specimen-series grouped, leakage-free five-fold protocol of Section 2.4. The images of
fold k were never seen by model k. The training data comprised 56 micrographs
(24 in-house, 32 literature); only the in-house images are redistributed here. The
reference outlines were drawn by one annotator in Roboflow with the manual polygon tool
and Smart Select, which proposes polygons with the Segment Anything Model; every polygon
was inspected and corrected by hand. The reference is not exhaustive (Section 2.1).

Inference: softmax probabilities on the full field at native resolution; images larger
than 1024 px on a side are predicted through overlapping 1024 px tiles blended with a
Hann window. Instance separation by orientation-guided marker-controlled watershed with
the benchmark configuration of Section 2.3 (seed threshold 0.65, boundary weight 0,
minimum area 800 px).

Reported performance (Section 3.2, full 56-image benchmark, held-out single models):
object F1 0.438 +/- 0.134 over five folds, pixel F1 0.762 +/- 0.072, matched-lamella
IoU 0.750 +/- 0.029, AP50 0.455.

Ensemble: twindetect.py averages the softmax maps of all five models by default. This
mode is intended for new micrographs. It was never used for the benchmark scores,
because every benchmark image was in the training set of four of the five models.

Intended use: nanotwinned area fraction and column orientation are reliable; column
(lamella) width requires caution, being underestimated for wide columns; column count,
density and spacing are indicative only (Sections 3.3 and 3.6).

License: CC-BY-4.0, see ../LICENSE-DATA.

Availability: all five weight files must be in this folder. They exceed the file size
limit of a git repository and are attached to the release v1.0.0 of the repository
listed in ../CITATION.cff (https://github.com/branicio/twin-detector/releases/tag/v1.0.0);
the download commands are in ../README.md and the SHA-256 checksums in SHA256SUMS. If a
file is missing, twindetect.py, the scripts and the interface stop with a message
naming it. Place the weights in this folder; no other change is needed.
