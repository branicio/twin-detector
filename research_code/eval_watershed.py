"""
eval_watershed.py — instance-separation ablation on the EXISTING binary
semseg checkpoints: replaces connected-component grouping with
distance-transform marker watershed. Quantifies how much lamella separation
is recoverable WITHOUT retraining — the comparison row that isolates the
contribution of the boundary-aware model (train_semseg3.py).

Reuses runs/sem-fpn-f{fold}/best.pt and the same leakage-free val folds;
writes sweep.json in the shared schema, sorted by object_f1.
"""
import argparse, json
from pathlib import Path

import cv2
import numpy as np
import segmentation_models_pytorch as smp
import torch
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.segmentation import watershed

from train_semseg import build_items
from twinseg_eval import evaluate_image, aggregate


def predict_prob(model, img, device):
    H, W = img.shape[:2]
    ph, pw = (32 - H % 32) % 32, (32 - W % 32) % 32
    x = np.pad(img, ((0, ph), (0, pw), (0, 0)), mode="reflect")
    x = torch.from_numpy(np.ascontiguousarray(x)).permute(2, 0, 1).float().unsqueeze(0) / 255.0
    with torch.no_grad():
        p = torch.sigmoid(model(x.to(device)))[0, 0].cpu().numpy()
    return p[:H, :W]


def ws_instances(prob, thr, min_dist, min_area):
    binary = prob >= thr
    if binary.sum() == 0:
        return [], []
    dist = ndi.distance_transform_edt(binary)
    peaks = peak_local_max(dist, min_distance=min_dist, labels=binary,
                           exclude_border=False)
    if len(peaks) == 0:
        return [], []
    markers = np.zeros(prob.shape, np.int32)
    for i, (r, c) in enumerate(peaks, 1):
        markers[r, c] = i
    ws = watershed(-dist, markers=markers, mask=binary)
    masks, scores = [], []
    for i in range(1, ws.max() + 1):
        m = ws == i
        if m.sum() >= min_area:
            masks.append(m)
            scores.append(float(prob[m].mean()))
    return masks, scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--arch", default="fpn")
    ap.add_argument("--encoder", default="mit_b2")
    args = ap.parse_args()

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    device = "cuda"
    items = build_items(args.data_root)
    val_files = set(json.load(open(Path(args.data_root) / "folds.json"))[str(args.fold)])
    val_items = [it for it in items if it["file_name"] in val_files]
    print(f"fold {args.fold}: {len(val_items)} val images")

    model = smp.create_model(args.arch, encoder_name=args.encoder,
                             encoder_weights=None, classes=1).to(device)
    model.load_state_dict(torch.load(args.ckpt, map_location=device))
    model.eval()

    cache = []
    for it in val_items:
        img = cv2.imread(it["image_path"], cv2.IMREAD_COLOR)[:, :, ::-1]
        cache.append((predict_prob(model, img, device), it["masks"]))

    results = []
    for thr in (0.35, 0.5, 0.65):
        for min_dist in (10, 20, 40):
            for min_area in (300, 800):
                per_img = []
                for prob, gt in cache:
                    masks, scores = ws_instances(prob, thr, min_dist, min_area)
                    per_img.append(evaluate_image(masks, gt, scores=scores))
                agg = aggregate(per_img)
                results.append({"thr": thr, "min_dist": min_dist,
                                "min_area": min_area,
                                "object_f1": agg["object_f1"],
                                "object_precision": agg["object_precision"],
                                "object_recall": agg["object_recall"],
                                "mean_matched_iou": agg["mean_matched_iou"],
                                "AP50": agg["AP50"],
                                "pixel_f1": agg["pixel_f1"]})
                json.dump(sorted(results, key=lambda r: -r["object_f1"]),
                          open(out / "sweep.json", "w"), indent=1)
                print(f"thr {thr} dist {min_dist} area {min_area} "
                      f"-> F1 {agg['object_f1']:.3f} AP50 {agg['AP50']:.3f}")
    print("DONE best object_f1",
          max(r["object_f1"] for r in results) if results else 0.0)


if __name__ == "__main__":
    main()
