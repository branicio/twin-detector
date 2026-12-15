#!/usr/bin/env python3
"""
reproduce_inhouse.py - held-out evaluation of the five fold models on the 24 in-house
micrographs shipped with this package.

For every cross-validation fold k, the model trained without the images of fold k
(models/t3d-v2-fk.pt) is applied to the in-house images that belong to fold k
(data/folds_inhouse.json), the lamellae are separated with the benchmark operating
configuration of Section 2.3, and the predictions are scored against the manual
annotations (data/annotations_inhouse.json) with the object-level scores of Section 2.4.
Every image is therefore scored by a model that never saw it during training.

Scope. The benchmark of the manuscript (Table 3) holds 56 micrographs: the 24 in-house
images included here plus 32 literature images that cannot be redistributed. The
fold-level scores printed by this script are computed on the in-house subset only and
are not expected to equal the Table 3 values; they document that the released weights,
code and annotations reproduce the evaluation protocol end to end.

Usage
  python reproduce_inhouse.py --out outputs/inhouse_eval
  python reproduce_inhouse.py --out outputs/f0 --folds 0 --device cpu

Outputs (in --out)
  per_image.csv     one row per image: fold, file, n_gt, n_pred, tp, fp, fn, pixel F1
  per_fold.csv      one row per fold: object precision, recall, F1, pixel F1, AP50, IoU
  summary.json      the same, plus the mean and sample SD over the folds
  <stem>_overlay.jpg  (with --save_overlays) pseudocolor instance overlays
"""
import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import twin_core as tc  # noqa: E402
from twin_eval import evaluate_image, aggregate  # noqa: E402

HERE = Path(__file__).resolve().parent


def load_ground_truth(coco_json):
    """file_name -> list of HxW boolean masks, rasterized with pycocotools exactly as
    in the research code (twinseg_pipeline.load_coco_split)."""
    from pycocotools import mask as maskUtils
    coco = json.load(open(coco_json))
    anns_by_img = {}
    for a in coco["annotations"]:
        anns_by_img.setdefault(a["image_id"], []).append(a)
    gt = {}
    for im in coco["images"]:
        h, w = im["height"], im["width"]
        masks = []
        for a in anns_by_img.get(im["id"], []):
            seg = a["segmentation"]
            if isinstance(seg, list):
                rle = maskUtils.merge(maskUtils.frPyObjects(seg, h, w))
            elif isinstance(seg["counts"], list):
                rle = maskUtils.frPyObjects(seg, h, w)
            else:
                rle = seg
            masks.append(maskUtils.decode(rle).astype(bool))
        gt[im["file_name"]] = masks
    return gt


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="output folder (created)")
    ap.add_argument("--data", default=str(HERE / "data"),
                    help="folder with annotations_inhouse.json, folds_inhouse.json, images/")
    ap.add_argument("--models", default=str(HERE / "models"),
                    help="folder holding t3d-v2-f*.pt")
    ap.add_argument("--folds", default="all",
                    help='"all" (default) or a comma list such as "0" or "0,3"')
    ap.add_argument("--config", default="benchmark", choices=sorted(tc.CONFIGS),
                    help="operating configuration (Section 2.3); default benchmark")
    ap.add_argument("--device", default="auto", help="auto (default), cpu or cuda; mps is not validated")
    ap.add_argument("--save_overlays", action="store_true",
                    help="also write <stem>_overlay.jpg for every image")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    device = tc.pick_device(args.device)
    cfg = tc.CONFIGS[args.config]
    data = Path(args.data)
    folds = json.load(open(data / "folds_inhouse.json"))
    gt = load_ground_truth(data / "annotations_inhouse.json")
    wanted = (sorted(folds) if args.folds == "all"
              else [str(int(f)) for f in args.folds.split(",")])
    print(f"device {device}; configuration {args.config}: {cfg}")

    per_image_rows, per_fold, fold_scores = [], {}, []
    for k in wanted:
        weights = tc.find_weights(args.models, folds=k)
        model = tc.load_model(weights[0], device)
        files = folds[k]
        print(f"\nfold {k}: {Path(weights[0]).name} on {len(files)} held-out image(s)")
        per_img = []
        for name in files:
            img = tc.read_image_rgb(data / "images" / name)
            t0 = time.time()
            probs = tc.predict_probs_tiled(model, img, device, scale=1.0)
            masks, scores = tc.segment(probs, cfg)
            r = evaluate_image(masks, gt[name], scores=scores)
            per_img.append(r)
            dt = time.time() - t0
            print(f"  {name}: GT {r['n_gt']:3d}  predicted {r['n_pred']:3d}  "
                  f"TP {r['tp']:3d}  FP {r['fp']:3d}  FN {r['fn']:3d}  "
                  f"pixel F1 {r['pixel_f1']:.3f}  ({dt:.1f} s)")
            per_image_rows.append(dict(fold=k, file=name, n_gt=r["n_gt"],
                                       n_pred=r["n_pred"], tp=r["tp"], fp=r["fp"],
                                       fn=r["fn"], pixel_f1=round(r["pixel_f1"], 4),
                                       seconds=round(dt, 1)))
            if args.save_overlays:
                labels = np.zeros(img.shape[:2], np.int32)
                for i, m in enumerate(masks, 1):
                    labels[m] = i
                cv2.imwrite(str(Path(args.out) / f"{Path(name).stem}_overlay.jpg"),
                            tc.overlay(img, labels, len(masks)),
                            [cv2.IMWRITE_JPEG_QUALITY, 92])
        agg = aggregate(per_img)
        keep = ["n_images", "tp", "fp", "fn", "object_precision", "object_recall",
                "object_f1", "pixel_f1", "AP50", "mean_matched_iou"]
        per_fold[k] = {c: agg[c] for c in keep}
        per_fold[k]["n_gt"] = sum(r["n_gt"] for r in per_img)
        fold_scores.append(agg["object_f1"])
        print(f"  fold {k}: object F1 {agg['object_f1']:.3f}  precision "
              f"{agg['object_precision']:.3f}  recall {agg['object_recall']:.3f}  "
              f"pixel F1 {agg['pixel_f1']:.3f}  AP50 {agg['AP50']:.3f}  "
              f"matched IoU {agg['mean_matched_iou']:.3f}")
        del model

    summary = {"config": args.config, "cfg": cfg, "device": str(device),
               "per_fold": per_fold}
    if len(fold_scores) > 1:
        summary["object_f1_mean"] = float(np.mean(fold_scores))
        summary["object_f1_sd"] = float(np.std(fold_scores, ddof=1))
        print(f"\nobject F1 over {len(fold_scores)} folds (in-house subset): "
              f"{summary['object_f1_mean']:.3f} +/- {summary['object_f1_sd']:.3f} "
              f"(mean +/- sample SD)")
    json.dump(summary, open(Path(args.out) / "summary.json", "w"), indent=2)
    with open(Path(args.out) / "per_image.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_image_rows[0]))
        w.writeheader(); w.writerows(per_image_rows)
    with open(Path(args.out) / "per_fold.csv", "w", newline="") as f:
        cols = ["fold", "n_images", "n_gt", "tp", "fp", "fn", "object_precision",
                "object_recall", "object_f1", "pixel_f1", "AP50", "mean_matched_iou"]
        w = csv.writer(f); w.writerow(cols)
        for k, v in per_fold.items():
            w.writerow([k] + [round(v[c], 4) if isinstance(v[c], float) else v[c]
                              for c in cols[1:]])
    print(f"wrote results to {args.out}")


if __name__ == "__main__":
    main()
