"""
metrics_materials.py — Phase B: materials-metrics module + honest validation.

Reframes the detector output as the quantities real users want:
  per-lamella THICKNESS, SPACING, ORIENTATION, and image-level TWIN AREA
  FRACTION and lamella COUNT. Computes them from the winning Phase-A instance
  predictions (t3d/mit_b4 ckpts + oriented watershed, shared winner config)
  AND from GT instances, then validates predicted-vs-GT per image.

Central Phase-B hypothesis: aggregate statistics (esp. area fraction, thickness
distribution) are accurate even at instance F1 ~ 0.46, because residual errors
are splits/merges of CORRECTLY LOCALIZED twin pixels (pixel F1 ~ 0.81).

Dependency-light: numpy + scipy only (no skimage) so region metrics are
reproducible in any env. Units are PIXELS (no per-image scale-bar calibration
yet); pred and GT share units, so validation is scale-free.
"""
import argparse, json
from pathlib import Path

import numpy as np
import torch
import segmentation_models_pytorch as smp
from scipy import ndimage as ndi

from train_semseg import build_items
from eval_oriented_ws import predict_probs_tiled, oriented_smooth, instances_v2

# ---- winner config (from phaseA-escalations-07Jul26) ----
WIN = dict(seed_thr=0.65, region_thr=0.5, boundary_topo=1.0, min_area=800)


def region_metrics(m):
    """Per-instance metrics from a boolean mask, numpy-only.
    thickness = 8/3*mean(EDT over the ridge, EDT >= half its max), which equals the width
    of a straight-sided column; orientation from 2nd moments;
    length = 4*sqrt(major eigenvalue) (regionprops convention)."""
    ys, xs = np.nonzero(m)
    area = float(xs.size)
    if area < 2:
        return None
    cx, cy = xs.mean(), ys.mean()
    x = xs - cx; y = ys - cy
    mu20 = (x * x).mean(); mu02 = (y * y).mean(); mu11 = (x * y).mean()
    # covariance eigenvalues
    tr = mu20 + mu02; det = mu20 * mu02 - mu11 * mu11
    disc = max(tr * tr / 4 - det, 0.0) ** 0.5
    l1 = tr / 2 + disc; l2 = max(tr / 2 - disc, 0.0)
    major = 4.0 * l1 ** 0.5
    minor = 4.0 * l2 ** 0.5
    theta = 0.5 * np.arctan2(2 * mu11, mu20 - mu02)   # radians, lamella long axis
    elong = float(major / max(minor, 1e-6))
    # thickness via distance transform ridge: the mean EDT over the ridge of a
    # straight-sided column of width w is 3w/8, hence the factor 8/3
    edt = ndi.distance_transform_edt(m)
    vals = edt[m]
    ridge = vals >= 0.5 * vals.max()
    thickness = (8.0 / 3.0) * float(vals[ridge].mean()) if ridge.any() else 2.0 * float(vals.max())
    return dict(area=area, cx=float(cx), cy=float(cy), theta=float(theta),
                length=float(major), minor=float(minor), elong=elong,
                thickness=thickness)


def image_metrics(masks, shape):
    """Aggregate per-image materials metrics from a list of instance masks."""
    recs = [r for r in (region_metrics(m) for m in masks) if r is not None]
    H, W = shape
    if not recs:
        return dict(n=0, area_fraction=0.0, mean_thickness=float("nan"),
                    median_thickness=float("nan"), mean_spacing=float("nan"),
                    orientation=float("nan"), thicknesses=[])
    union = np.zeros(shape, bool)
    for m in masks:
        union |= m
    area_fraction = float(union.sum()) / float(H * W)
    thick = np.array([r["thickness"] for r in recs])
    # dominant orientation: area-weighted circular mean on doubled angle
    w = np.array([r["area"] for r in recs])
    th = np.array([r["theta"] for r in recs])
    C = (w * np.cos(2 * th)).sum(); S = (w * np.sin(2 * th)).sum()
    orient = 0.5 * np.arctan2(S, C)
    # spacing: project centroids on the across-lamella axis, consecutive gaps
    ax = np.array([-np.sin(orient), np.cos(orient)])   # perpendicular to lamellae
    proj = np.sort(np.array([r["cx"] * ax[0] + r["cy"] * ax[1] for r in recs]))
    gaps = np.diff(proj)
    gaps = gaps[gaps > 1.0]
    mean_spacing = float(np.median(gaps)) if gaps.size else float("nan")
    return dict(n=len(recs), area_fraction=area_fraction,
                mean_thickness=float(thick.mean()),
                median_thickness=float(np.median(thick)),
                mean_spacing=mean_spacing, orientation=float(orient),
                thicknesses=[float(t) for t in thick])


def circ_deg_err(a, b):
    d = np.degrees(a - b)
    return float(abs((d + 90) % 180 - 90))   # lamellae are undirected (mod 180)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--ckpt_tmpl", required=True,
                    help="e.g. .../runs/t3d-fpn-f{}/best.pt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--encoder", default="mit_b4")
    ap.add_argument("--arch", default="fpn")
    ap.add_argument("--folds", default="0,1,2,3,4")
    args = ap.parse_args()

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    items = build_items(args.data_root)
    folds_json = json.load(open(Path(args.data_root) / "folds.json"))

    per_image = []
    import cv2
    for fold in [int(f) for f in args.folds.split(",")]:
        model = smp.create_model(args.arch, encoder_name=args.encoder,
                                 encoder_weights=None, classes=3).to(device)
        model.load_state_dict(torch.load(args.ckpt_tmpl.format(fold),
                                         map_location=device))
        model.eval()
        val_files = set(folds_json[str(fold)])
        vit = [it for it in items if it["file_name"] in val_files]
        print(f"fold {fold}: {len(vit)} images, device={device}", flush=True)
        for it in vit:
            img = cv2.imread(it["image_path"], cv2.IMREAD_COLOR)[:, :, ::-1]
            probs = predict_probs_tiled(model, img, device, scale=1.0)
            seed_src = oriented_smooth(probs[1])
            masks, _ = instances_v2(probs, seed_src, WIN["seed_thr"],
                                    WIN["region_thr"], WIN["boundary_topo"],
                                    min_area=WIN["min_area"])
            gt = it["masks"]
            shape = gt[0].shape if gt else probs[0].shape
            pm = image_metrics(masks, shape)
            gm = image_metrics(gt, shape)
            per_image.append(dict(file=it["file_name"], fold=fold,
                                  pred=pm, gt=gm))
            fn = it["file_name"][:42]
            gn, pn = gm["n"], pm["n"]
            gaf, paf = gm["area_fraction"], pm["area_fraction"]
            gth, pth = gm["mean_thickness"], pm["mean_thickness"]
            print(f"  {fn:42s} n {gn:>2d}->{pn:>2d} "
                  f"AF {gaf:.3f}->{paf:.3f} thk {gth:.1f}->{pth:.1f}",
                  flush=True)

    # ---- validation: pred vs GT across images ----
    def arr(side, key):
        return np.array([d[side][key] for d in per_image], float)

    def agree(key, label):
        p = arr("pred", key); g = arr("gt", key)
        ok = np.isfinite(p) & np.isfinite(g)
        p, g = p[ok], g[ok]
        if p.size < 3:
            return dict(metric=label, n=int(p.size))
        mae = float(np.mean(np.abs(p - g)))
        bias = float(np.mean(p - g))
        denom = np.where(np.abs(g) > 1e-9, np.abs(g), np.nan)
        mape = float(np.nanmean(np.abs(p - g) / denom) * 100)
        r = float(np.corrcoef(p, g)[0, 1]) if p.std() > 0 and g.std() > 0 else float("nan")
        return dict(metric=label, n=int(p.size), mae=mae, bias=bias,
                    mape_pct=mape, pearson_r=r,
                    gt_mean=float(g.mean()), pred_mean=float(p.mean()))

    orient_err = []
    for d in per_image:
        if np.isfinite(d["pred"]["orientation"]) and np.isfinite(d["gt"]["orientation"]) \
           and d["pred"]["n"] and d["gt"]["n"]:
            orient_err.append(circ_deg_err(d["pred"]["orientation"],
                                           d["gt"]["orientation"]))
    validation = {
        "area_fraction": agree("area_fraction", "twin area fraction"),
        "mean_thickness": agree("mean_thickness", "mean lamella thickness (px)"),
        "median_thickness": agree("median_thickness", "median lamella thickness (px)"),
        "mean_spacing": agree("mean_spacing", "mean lamella spacing (px)"),
        "count": agree("n", "lamella count"),
        "orientation_deg": dict(metric="dominant orientation (deg)",
                                n=len(orient_err),
                                mae=float(np.mean(orient_err)) if orient_err else None,
                                median=float(np.median(orient_err)) if orient_err else None),
    }
    json.dump(dict(config=WIN, per_image=per_image, validation=validation),
              open(out / "materials_metrics.json", "w"), indent=1)

    print("\n===== PHASE B VALIDATION (pred vs GT, pooled over folds) =====")
    print(f"images: {len(per_image)}")
    for k, v in validation.items():
        print(k, json.dumps(v))
    print("DONE")


if __name__ == "__main__":
    main()
