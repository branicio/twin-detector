"""
eval_oriented_ws.py — Phase A escalation: post-processing upgrades on the
trained 3-class checkpoints (runs/t3-fpn-f*/best.pt). No retraining.

Phase A landed below the 0.45 object-F1 gate (mean best-per-fold 0.407).
Three escalations, all cheap at eval time, swept jointly here:

  1. ORIENTED seeds/topography — anisotropic Gaussian smoothing of
     P(interior) along the local lamella direction (structure tensor),
     reconnecting fragmented thin-lamella seeds without bridging across
     lamellae.
  2. BOUNDARY-WALLED topography — watershed over (w_b * P(boundary) - P(int))
     instead of -P(interior): the learned inter-lamella walls actively stop
     region growth.
  3. TILED 2x INFERENCE — boundaries between adjacent lamellae are only a few
     px wide; predicting on a 2x-upscaled image via overlapping tiles gives
     the encoder more px per wall. Probs are averaged with a Hann window and
     resized back.

Writes sweep.json incrementally (same schema as the other eval runs).
"""
import argparse, json
from pathlib import Path

import cv2
import numpy as np
import segmentation_models_pytorch as smp
import torch
from scipy import ndimage as ndi
from skimage.segmentation import watershed

from train_semseg import build_items
from train_semseg3 import predict_probs
from twinseg_eval import evaluate_image, aggregate


def hann2d(h, w):
    wy = np.hanning(max(h, 2)); wx = np.hanning(max(w, 2))
    return np.clip(np.outer(wy, wx), 0.05, None).astype(np.float32)


def predict_probs_tiled(model, img, device, scale=2.0, tile=1024, overlap=256):
    """Softmax probs at an upscaled resolution via overlapping Hann-blended
    tiles, resized back to the original grid. scale=1.0 -> plain tiling."""
    H, W = img.shape[:2]
    if scale != 1.0:
        img = cv2.resize(img, (int(round(W * scale)), int(round(H * scale))),
                         interpolation=cv2.INTER_CUBIC)
    h, w = img.shape[:2]
    if h <= tile and w <= tile:
        probs = predict_probs(model, img, device)
    else:
        step = tile - overlap

        def grid(n):
            if n <= tile:
                return [0]
            xs = list(range(0, n - tile + 1, step))
            if xs[-1] != n - tile:
                xs.append(n - tile)
            return xs

        probs = np.zeros((3, h, w), np.float32)
        wsum = np.zeros((h, w), np.float32) + 1e-8
        for y in grid(h):
            for x in grid(w):
                patch = img[y:y + tile, x:x + tile]
                p = predict_probs(model, patch, device)
                win = hann2d(patch.shape[0], patch.shape[1])
                probs[:, y:y + patch.shape[0], x:x + patch.shape[1]] += p * win
                wsum[y:y + patch.shape[0], x:x + patch.shape[1]] += win
        probs /= wsum
    if scale != 1.0:
        probs = np.stack([cv2.resize(probs[c], (W, H),
                                     interpolation=cv2.INTER_LINEAR)
                          for c in range(3)])
    return probs


def aniso_kernel(size, sigma_along, sigma_across, angle):
    r = size // 2
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1].astype(np.float32)
    ca, sa = np.cos(angle), np.sin(angle)
    u = ca * xx + sa * yy          # along lamella
    v = -sa * xx + ca * yy         # across lamella
    k = np.exp(-(u ** 2 / (2 * sigma_along ** 2) +
                 v ** 2 / (2 * sigma_across ** 2)))
    return k / k.sum()


def oriented_smooth(p, sigma_along=8.0, sigma_across=1.5, K=12,
                    tensor_sigma=6.0):
    """Anisotropic smoothing of p along the local lamella direction.
    Direction = perpendicular to the structure-tensor gradient orientation."""
    gx = cv2.Sobel(p, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(p, cv2.CV_32F, 0, 1, ksize=3)
    jxx = cv2.GaussianBlur(gx * gx, (0, 0), tensor_sigma)
    jyy = cv2.GaussianBlur(gy * gy, (0, 0), tensor_sigma)
    jxy = cv2.GaussianBlur(gx * gy, (0, 0), tensor_sigma)
    theta = 0.5 * np.arctan2(2 * jxy, jxx - jyy)      # gradient orientation
    lam = (theta + np.pi / 2) % np.pi                 # lamella direction
    size = (int(sigma_along * 6) | 1)
    angles = np.linspace(0, np.pi, K, endpoint=False)
    resp = np.stack([cv2.filter2D(p, cv2.CV_32F,
                                  aniso_kernel(size, sigma_along,
                                               sigma_across, a))
                     for a in angles])
    binidx = np.round(lam / np.pi * K).astype(int) % K
    return np.take_along_axis(resp, binidx[None], 0)[0]


def instances_v2(probs, seed_src, seed_thr, region_thr, boundary_topo,
                 min_seed=60, min_area=300):
    """Marker watershed; seed_src is P(interior) (raw or oriented-smoothed),
    boundary_topo adds w_b * P(boundary) walls to the topography."""
    p_int, p_bnd = probs[1], probs[2]
    region = (p_int + p_bnd) >= region_thr
    seeds = ndi.binary_opening(seed_src >= seed_thr, np.ones((3, 3)))
    lab, n = ndi.label(seeds)
    if n == 0:
        return [], []
    sizes = ndi.sum(seeds, lab, range(1, n + 1))
    for i, s in enumerate(sizes, 1):
        if s < min_seed:
            lab[lab == i] = 0
    if lab.max() == 0:
        return [], []
    topo = boundary_topo * p_bnd - seed_src
    ws = watershed(topo, markers=lab, mask=region)
    masks, scores = [], []
    for i in np.unique(ws):
        if i == 0:
            continue
        m = ws == i
        if m.sum() >= min_area:
            masks.append(m)
            scores.append(float(p_int[m].mean()))
    return masks, scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--arch", default="fpn")
    ap.add_argument("--encoder", default="mit_b2")
    args = ap.parse_args()

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = smp.create_model(args.arch, encoder_name=args.encoder,
                             encoder_weights=None, classes=3).to(device)
    model.load_state_dict(torch.load(args.ckpt, map_location=device))
    model.eval()

    items = build_items(args.data_root)
    val_files = set(json.load(open(Path(args.data_root) /
                                   "folds.json"))[str(args.fold)])
    val_items = [it for it in items if it["file_name"] in val_files]
    print(f"fold {args.fold}: {len(val_items)} val images, device={device}")

    # cache probs (per scale) and oriented-smoothed interiors once per image
    cache = {}
    for scale in (1.0, 2.0):
        entries = []
        for it in val_items:
            img = cv2.imread(it["image_path"], cv2.IMREAD_COLOR)[:, :, ::-1]
            probs = predict_probs_tiled(model, img, device, scale=scale)
            entries.append({"probs": probs,
                            "p_int_s": oriented_smooth(probs[1]),
                            "gt": it["masks"]})
        cache[scale] = entries
        print(f"cached probs at scale {scale}")

    results = []
    for scale in (1.0, 2.0):
        for oriented in (False, True):
            for boundary_topo in (0.0, 1.0):
                for seed_thr in (0.5, 0.65):
                    for min_area in (300, 800):
                        per_img = []
                        for e in cache[scale]:
                            seed_src = (e["p_int_s"] if oriented
                                        else e["probs"][1])
                            masks, scores = instances_v2(
                                e["probs"], seed_src, seed_thr, 0.5,
                                boundary_topo, min_area=min_area)
                            per_img.append(evaluate_image(masks, e["gt"],
                                                          scores=scores))
                        agg = aggregate(per_img)
                        results.append({
                            "scale": scale, "oriented": oriented,
                            "boundary_topo": boundary_topo,
                            "seed_thr": seed_thr, "min_area": min_area,
                            "object_f1": agg["object_f1"],
                            "object_precision": agg["object_precision"],
                            "object_recall": agg["object_recall"],
                            "mean_matched_iou": agg["mean_matched_iou"],
                            "AP50": agg["AP50"],
                            "pixel_f1": agg["pixel_f1"]})
                        json.dump(sorted(results,
                                         key=lambda r: -r["object_f1"]),
                                  open(out / "sweep.json", "w"), indent=1)
                        print(f"scale {scale} orient {int(oriented)} "
                              f"btopo {boundary_topo} seed {seed_thr} "
                              f"area {min_area} -> F1 {agg['object_f1']:.3f} "
                              f"AP50 {agg['AP50']:.3f}")
    print("DONE best object_f1",
          max(r["object_f1"] for r in results) if results else 0.0)


if __name__ == "__main__":
    main()
