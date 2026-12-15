"""
twindetect.py — on-demand nanotwin detection for TEM images.

Runs the validated best pipeline (leakage-free 5-fold CV object-F1 0.461,
leave-one-material-out 0.46-0.55): a boundary-aware 3-class FPN/mit_b4
localizer + oriented-watershed instance separation. No ground truth needed.

By default it ENSEMBLES the five cross-validation checkpoints (averages the
softmax probabilities) for robustness on unseen images, then reports each
separated twin lamella plus aggregate materials metrics (twin area fraction,
lamella thickness, spacing, dominant orientation).

Usage:
  python twindetect.py IMAGE_OR_DIR --out OUTDIR [--px_per_nm 0.5]
Outputs per image: <stem>_overlay.png, <stem>_labels.png,
  <stem>_metrics.json, <stem>_instances.csv
"""
import argparse, csv, glob, json, os
from pathlib import Path

import cv2
import numpy as np
import segmentation_models_pytorch as smp
import torch

from eval_oriented_ws import predict_probs_tiled, oriented_smooth, instances_v2
from metrics_materials import image_metrics, region_metrics

# Best-generalizing config (fold-0 winner; robust across the LOMO test).
CFG = dict(oriented=True, seed_thr=0.65, region_thr=0.5,
           boundary_topo=0.0, min_area=300)


def load_models(ckpts, encoder, device):
    models = []
    for c in ckpts:
        m = smp.create_model("fpn", encoder_name=encoder,
                             encoder_weights=None, classes=3).to(device)
        sd = torch.load(c, map_location=device)
        sd = sd.get("model", sd.get("state_dict", sd))
        m.load_state_dict(sd)
        m.eval()
        models.append(m)
    return models


def ensemble_probs(models, img, device):
    acc = None
    for m in models:
        p = predict_probs_tiled(m, img, device, scale=1.0)  # (3,H,W)
        acc = p if acc is None else acc + p
    return acc / len(models)


def colorize(labels, n):
    rng = np.random.default_rng(0)
    lut = np.zeros((n + 1, 3), np.uint8)
    lut[1:] = rng.integers(60, 255, size=(n, 3), dtype=np.uint8)
    return lut[labels]


def process(path, models, device, outdir, px_per_nm):
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)[:, :, ::-1]
    H, W = img.shape[:2]
    probs = ensemble_probs(models, img, device)
    seed_src = oriented_smooth(probs[1]) if CFG["oriented"] else probs[1]
    masks, scores = instances_v2(probs, seed_src, CFG["seed_thr"],
                                 CFG["region_thr"], CFG["boundary_topo"],
                                 min_area=CFG["min_area"])
    # label map + overlay
    labels = np.zeros((H, W), np.int32)
    for i, m in enumerate(masks, 1):
        labels[m] = i
    stem = Path(path).stem
    cv2.imwrite(str(Path(outdir) / f"{stem}_labels.png"),
                (labels.clip(0, 255)).astype(np.uint8))
    gray = cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_RGB2BGR)
    ov = colorize(labels, len(masks))[:, :, ::-1]  # RGB->BGR for cv2
    blend = np.where(labels[..., None] > 0,
                     (0.5 * gray + 0.5 * ov).astype(np.uint8), gray)
    cv2.imwrite(str(Path(outdir) / f"{stem}_overlay.png"), blend)
    # materials metrics
    mm = image_metrics(masks, (H, W))
    scale = px_per_nm if px_per_nm else None
    if scale:
        for k in ("mean_thickness", "median_thickness", "mean_spacing"):
            if mm.get(k) is not None and np.isfinite(mm[k]):
                mm[k + "_nm"] = mm[k] / scale
    mm["file"] = str(path)
    mm["n_twins"] = len(masks)
    mm["mean_confidence"] = float(np.mean(scores)) if scores else 0.0
    mm["px_per_nm"] = px_per_nm
    with open(Path(outdir) / f"{stem}_metrics.json", "w") as f:
        json.dump(mm, f, indent=2)
    # per-instance CSV
    with open(Path(outdir) / f"{stem}_instances.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "area_px", "thickness_px", "length_px",
                    "orientation_rad", "confidence"])
        for i, (m, sc) in enumerate(zip(masks, scores), 1):
            r = region_metrics(m)
            if r:
                w.writerow([i, int(r["area"]), round(r["thickness"], 2),
                            round(r["length"], 2), round(r["theta"], 4),
                            round(sc, 3)])
    return mm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ckpts", nargs="+",
                    default=sorted(glob.glob("runs/t3d-fpn-f*/best.pt")))
    ap.add_argument("--encoder", default="mit_b4")
    ap.add_argument("--px_per_nm", type=float, default=0.0,
                    help="pixels per nm for physical units (0 = px only)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    models = load_models(args.ckpts, args.encoder, device)
    print(f"loaded {len(models)} model(s) on {device}")
    paths = ([args.image] if os.path.isfile(args.image)
             else sorted(glob.glob(os.path.join(args.image, "*.[jp][pn]g"))))
    summary = []
    for p in paths:
        mm = process(p, models, device, args.out, args.px_per_nm)
        summary.append(mm)
        print(f"{Path(p).name}: {mm['n_twins']} twins, "
              f"area_frac={mm['area_fraction']:.3f}, "
              f"mean_thick={mm['mean_thickness']:.1f}px, "
              f"conf={mm['mean_confidence']:.2f}")
    json.dump(summary, open(Path(args.out) / "summary.json", "w"), indent=2)
    print(f"wrote {len(summary)} result(s) to {args.out}")


if __name__ == "__main__":
    main()
