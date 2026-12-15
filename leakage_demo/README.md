# Leakage demonstration

Material of the data leakage demonstration of Section 3.5 of the article (Yazdani et al.,
Materials Characterization, 2026, 117547, https://doi.org/10.1016/j.matchar.2026.117547):
the scripts that build the two split protocols and train the bounding-box detector, the
split lists of both protocols, and the results of the ten training runs.

A bounding-box detector (YOLOv12, medium model, Ultralytics implementation, started from
the pretrained yolo12m.pt) was trained on the same 56 micrographs and five folds under two
protocols. Eight geometric views were made of every micrograph, 448 views in total: the
original (v0), a horizontal flip (v1), a vertical flip (v2), rotations by 90, 180 and 270
degrees (v3 to v5) and two scaled crops (v6 and v7). In the leaky protocol the 448 views
were shuffled and divided at random into five folds, such that views of one micrograph
fall in both the training and the validation set. In the parent-level protocol all views
of a micrograph stay in the fold of that micrograph, with the specimen-series grouped folds
of the article (Supplementary Table S3). Both protocols used the same views, the same
detector and the same evaluation.

## Contents

    yolo_leak_build.py     builds the 448 views and the split lists of both protocols (seed 0)
    yolo_leak_train.py     trains and evaluates one protocol and fold (100 epochs, 640 px,
                           batch 16, seed 0) and writes result.json
    yolo_leak_summary.py   collects the ten results into summary.json
    splits/views.json      the eight views of each micrograph, with the micrographs in the
                           order used by the build script
    splits/leaky-f0 to leaky-f4    train.txt and val.txt of the leaky protocol
    splits/clean-f0 to clean-f4    train.txt and val.txt of the parent-level protocol
    results/               result.json of each of the ten runs and summary.json

## Split lists

Each line of a list names one view as `<image identifier>__v<k>`, with the image identifiers
of the article (H01 to H24 for the in-house micrographs, L01 to L32 for the literature
micrographs) and k from 0 to 7 as defined above.

| Protocol | Fold | Training views | Validation views | Micrographs in validation | Of these, also in training |
|---|---|---|---|---|---|
| Leaky | 0 | 358 | 90 | 46 | 46 |
| Leaky | 1 | 358 | 90 | 45 | 45 |
| Leaky | 2 | 358 | 90 | 48 | 48 |
| Leaky | 3 | 359 | 89 | 43 | 43 |
| Leaky | 4 | 359 | 89 | 44 | 44 |
| Parent-level | 0 | 344 | 104 | 13 | 0 |
| Parent-level | 1 | 344 | 104 | 13 | 0 |
| Parent-level | 2 | 368 | 80 | 10 | 0 |
| Parent-level | 3 | 376 | 72 | 9 | 0 |
| Parent-level | 4 | 360 | 88 | 11 | 0 |

The lists in splits/ were regenerated for this release with the list-building code of
yolo_leak_build.py (seed 0) and the original fold file, in which the micrographs
carry their original file names; the file names were then replaced by the image
identifiers. The build script orders the micrographs by original file name, and
splits/views.json keeps that order, which also fixes the random windows of the two scaled
crops of each micrograph.

## Results

AP50 on the validation fold (results/summary.json):

| Protocol | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Mean | Standard deviation |
|---|---|---|---|---|---|---|---|
| Leaky | 0.882 | 0.900 | 0.871 | 0.827 | 0.860 | 0.868 | 0.027 |
| Parent-level | 0.371 | 0.795 | 0.752 | 0.561 | 0.538 | 0.604 | 0.173 |

Leakage alone therefore inflated the score by a factor of 1.44.

## Scope

The scripts read and write below the folder from which they are started. The 32 literature
micrographs cannot be redistributed because of copyright, and their annotations are not
included; Supplementary Tables S1 and S2 of the article identify the source of each. The view images,
their bounding-box labels and the trained detector weights are not included. The 24
in-house micrographs and their annotations are in data/ of the twin-detector package.

The scripts are under the MIT license; the split lists and the results are under
CC-BY-4.0 (LICENSE and LICENSE-DATA of the twin-detector package).
