"""
phaseE_cpu_timing.py — Phase E: laptop-CPU feasibility timing.

Per-image wall time of the adopted winner pipeline forced onto CPU:
mit_b4 3-class FPN forward (scale 1.0) + oriented smoothing +
boundary-walled marker watershed at the shared config
(seed_thr 0.65, min_area 800, boundary_topo 1.0). torch threads capped
to mimic a laptop. Writes cpu_timing.json (per-image rows).
"""
import argparse, json, time
from pathlib import Path

import cv2
import numpy as np
import segmentation_models_pytorch as smp
import torch

from train_semseg import build_items
from eval_oriented_ws import predict_probs_tiled, oriented_smooth, instances_v2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fold", type=int, default=5)
    ap.add_argument("--encoder", default="mit_b4")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    device = "cpu"
    model = smp.create_model("fpn", encoder_name=args.encoder,
                             encoder_weights=None, classes=3).to(device)
    model.load_state_dict(torch.load(args.ckpt, map_location=device))
    model.eval()

    items = build_items(args.data_root)
    val_files = set(json.load(open(Path(args.data_root) /
                                   "folds.json"))[str(args.fold)])
    val_items = [it for it in items if it["file_name"] in val_files]
    print(f"fold {args.fold}: {len(val_items)} images, device=cpu "
          f"threads={args.threads}")

    rows = []
    for it in val_items:
        img = cv2.imread(it["image_path"], cv2.IMREAD_COLOR)[:, :, ::-1]
        h, w = img.shape[:2]
        t0 = time.perf_counter()
        with torch.no_grad():
            probs = predict_probs_tiled(model, img, device, scale=1.0)
        t1 = time.perf_counter()
        p_int_s = oriented_smooth(probs[1])
        masks, _ = instances_v2(probs, p_int_s, 0.65, 0.5, 1.0, min_area=800)
        t2 = time.perf_counter()
        rows.append({"file": it["file_name"], "h": h, "w": w,
                     "n_inst": len(masks), "t_forward_s": t1 - t0,
                     "t_post_s": t2 - t1, "t_total_s": t2 - t0})
        print(f"{it['file_name'][:44]:44s} {h:4d}x{w:<4d} "
              f"fwd {t1 - t0:6.1f}s post {t2 - t1:5.1f}s n={len(masks)}")

    tot = [r["t_total_s"] for r in rows]
    print(f"DONE per-image total: mean {np.mean(tot):.1f}s "
          f"median {np.median(tot):.1f}s max {np.max(tot):.1f}s")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    json.dump(rows, open(out / "cpu_timing.json", "w"), indent=1)


if __name__ == "__main__":
    main()
