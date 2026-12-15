#!/usr/bin/env python3
"""
twindetect.py - on-demand nanotwin quantification for electron micrographs.

Runs the pipeline of the manuscript on one image or on every image in a folder:
boundary-aware three-class segmentation (FPN decoder, MiT-B4 encoder) followed by
orientation-guided marker-controlled watershed instance separation, then materials
metrics. No ground truth is needed.

By default the five cross-validation fold models are ensembled (their softmax maps
are averaged), which is the recommended mode for new images. A single fold model can
be selected with --folds.

Usage
  python twindetect.py sample_images --out outputs/demo
  python twindetect.py my_image.tif --out outputs/one --px_per_nm 0.42
  python twindetect.py sample_images --out outputs/f0 --folds 0 --config benchmark

Outputs per image (in --out)
  <stem>_overlay.jpg     pseudocolor instance overlay with white outlines
  <stem>_metrics.json    per-image materials metrics
  <stem>_instances.csv   one row per detected lamella
and, for the whole run, summary.csv and summary.json.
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

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp")


def list_images(target):
    p = Path(target)
    if p.is_file():
        return [p]
    files = sorted(q for q in p.iterdir() if q.suffix.lower() in IMAGE_EXTS)
    if not files:
        raise SystemExit(f"no images with extensions {IMAGE_EXTS} found in {target}")
    return files


def process(path, models, device, cfg, outdir, px_per_nm=0.0, merge=False):
    img = tc.read_image_rgb(path)
    H, W = img.shape[:2]
    t0 = time.time()
    probs = tc.ensemble_probs(models, img, device)
    t_model = time.time() - t0
    masks, scores = tc.segment(probs, cfg)
    if merge and masks:
        masks = tc.merge_masks(masks)
        scores = [float(probs[1][m].mean()) for m in masks]
    t_total = time.time() - t0

    labels = np.zeros((H, W), np.int32)
    for i, m in enumerate(masks, 1):
        labels[m] = i
    stem = Path(path).stem
    cv2.imwrite(str(Path(outdir) / f"{stem}_overlay.jpg"),
                tc.overlay(img, labels, len(masks)), [cv2.IMWRITE_JPEG_QUALITY, 92])

    mm = tc.image_metrics(masks, (H, W))
    mm["orientation_deg"] = (float(np.degrees(mm["orientation"]))
                             if np.isfinite(mm["orientation"]) else None)
    if px_per_nm:
        for k in ("mean_thickness", "median_thickness", "mean_spacing"):
            v = mm.get(k)
            mm[k + "_nm"] = (v / px_per_nm) if (v is not None and np.isfinite(v)) else None
    mm.update(file=str(path), width=W, height=H, n_twins=len(masks),
              mean_confidence=float(np.mean(scores)) if scores else 0.0,
              px_per_nm=px_per_nm, n_models=len(models), config=cfg,
              merge=merge, seconds_model=round(t_model, 2),
              seconds_total=round(t_total, 2))
    with open(Path(outdir) / f"{stem}_metrics.json", "w") as f:
        json.dump(mm, f, indent=2)

    with open(Path(outdir) / f"{stem}_instances.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "area_px", "thickness_px", "length_px",
                    "orientation_deg", "centroid_x", "centroid_y", "confidence"])
        for i, (m, sc) in enumerate(zip(masks, scores), 1):
            r = tc.region_metrics(m)
            if r:
                w.writerow([i, int(r["area"]), round(r["thickness"], 2),
                            round(r["length"], 2), round(np.degrees(r["theta"]), 2),
                            round(r["cx"], 1), round(r["cy"], 1), round(sc, 3)])
    return mm


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image", help="image file or folder of images")
    ap.add_argument("--out", required=True, help="output folder (created)")
    ap.add_argument("--models", default=str(Path(__file__).resolve().parent / "models"),
                    help="folder holding t3d-v2-f*.pt (default: ./models)")
    ap.add_argument("--folds", default="all",
                    help='"all" (ensemble, default) or a comma list such as "0" or "0,3"')
    ap.add_argument("--config", default="benchmark", choices=sorted(tc.CONFIGS),
                    help="operating configuration (Section 2.3); default benchmark")
    ap.add_argument("--merge", action="store_true",
                    help="apply the optional collinear fragment merge")
    ap.add_argument("--px_per_nm", type=float, default=0.0,
                    help="pixels per nanometer; adds _nm fields to the metrics")
    ap.add_argument("--device", default="auto", help="auto (default), cpu or cuda; mps is not validated")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    device = tc.pick_device(args.device)
    weights = tc.find_weights(args.models, args.folds)
    t0 = time.time()
    models = [tc.load_model(w, device) for w in weights]
    print(f"loaded {len(models)} model(s) on {device} in {time.time() - t0:.1f} s: "
          + ", ".join(Path(w).name for w in weights))
    cfg = tc.CONFIGS[args.config]
    print(f"configuration {args.config}: {cfg}; merge={args.merge}")

    summary = []
    for p in list_images(args.image):
        mm = process(p, models, device, cfg, args.out, args.px_per_nm, args.merge)
        summary.append(mm)
        thick = mm["mean_thickness"]
        print(f"{p.name}: {mm['n_twins']} lamellae, area fraction {mm['area_fraction']:.3f}, "
              f"mean thickness {thick:.1f} px, orientation {mm['orientation_deg']}"
              f" deg, {mm['seconds_total']:.1f} s")

    with open(Path(args.out) / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    cols = ["file", "width", "height", "n_twins", "area_fraction", "mean_thickness",
            "median_thickness", "mean_spacing", "orientation_deg", "mean_confidence",
            "seconds_total"]
    if args.px_per_nm:
        cols += ["mean_thickness_nm", "median_thickness_nm", "mean_spacing_nm"]
    with open(Path(args.out) / "summary.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(cols)
        for mm in summary:
            w.writerow([Path(mm["file"]).name if c == "file" else mm.get(c) for c in cols])
    print(f"wrote {len(summary)} result(s) to {args.out}")


if __name__ == "__main__":
    main()
