"""
run_detection_eval.py — evaluate prompt-free detection pipelines on the
nanotwin COCO test split, with detection-grade metrics.

Modes:
  amg-base   : stock SAM2.1 automatic mask generation (reproduces the
               zero-shot baseline for the paper table)
  amg-ft     : AMG with the group's fine-tuned decoder checkpoint
  semseg-sam : Stage1b localizer (semantic prob map -> candidates)
               -> fine-tuned SAM2 refinement (full TwinScan pipeline)
  semseg     : localizer components only, no SAM refinement (ablation)

Usage:
  python run_detection_eval.py --mode amg-ft \
      --coco <root>/test/_annotations.coco.json --images <root>/test \
      --sam2_ckpt sam2.1_hiera_large.pt --ft_ckpt sam2_nanotwin_best.pt \
      --out runs/amg_ft_eval [--sweep]
"""
import argparse, itertools, json
from pathlib import Path

import cv2
import numpy as np
import torch

from twinseg_eval import evaluate_image, aggregate
from twinseg_pipeline import (load_coco_split, amg_candidates,
                              semseg_candidates, refine_with_sam2,
                              postprocess)

SAM2_CFG = "configs/sam2.1/sam2.1_hiera_l.yaml"


def build_sam2(sam2_ckpt, ft_ckpt=None, device="cuda"):
    from sam2.build_sam import build_sam2
    model = build_sam2(SAM2_CFG, sam2_ckpt, device=device)
    if ft_ckpt:
        sd = torch.load(ft_ckpt, map_location=device)
        if isinstance(sd, dict) and "model" in sd:
            sd = sd["model"]
        missing, unexpected = model.load_state_dict(sd, strict=False)
        print(f"loaded ft ckpt: {len(missing)} missing, "
              f"{len(unexpected)} unexpected keys")
    return model


def load_semseg(ckpt, arch, encoder, device="cuda"):
    import segmentation_models_pytorch as smp
    m = smp.create_model(arch, encoder_name=encoder, encoder_weights=None,
                         classes=1).to(device)
    m.load_state_dict(torch.load(ckpt, map_location=device))
    m.eval()
    return m


def semseg_prob(model, img, device="cuda"):
    H, W = img.shape[:2]
    ph, pw = (32 - H % 32) % 32, (32 - W % 32) % 32
    x = np.pad(img, ((0, ph), (0, pw), (0, 0)), mode="reflect")
    x = torch.from_numpy(x.copy()).permute(2, 0, 1)[None].float().to(device) / 255
    with torch.no_grad():
        p = torch.sigmoid(model(x))[0, 0].cpu().numpy()
    return p[:H, :W]


def run_once(items, args, params, sam2_model=None, predictor=None,
             semseg_model=None):
    per_img = []
    for it in items:
        img = np.ascontiguousarray(cv2.imread(it["image_path"], cv2.IMREAD_COLOR)[:, :, ::-1])
        if args.mode.startswith("amg"):
            masks, scores = amg_candidates(
                img, sam2_model,
                points_per_side=params["pps"],
                pred_iou_thresh=params["iou_t"],
                stability_score_thresh=params["stab_t"],
                box_nms_thresh=params["nms"],
                min_mask_region_area=params["min_area"])
        else:
            prob = semseg_prob(semseg_model, img)
            cands = semseg_candidates(prob, thr=params["thr"],
                                      min_area=params["min_area"])
            if args.mode == "semseg-sam" and cands:
                masks, scores = refine_with_sam2(img, cands, predictor)
            else:
                masks = [c["mask"] for c in cands]
                scores = [c["score"] for c in cands]
        masks, scores = postprocess(masks, scores,
                                    min_area=params["min_area"])
        per_img.append(evaluate_image(masks, it["masks"], scores=scores))
    agg = aggregate(per_img)
    return agg, per_img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True,
                    choices=["amg-base", "amg-ft", "semseg", "semseg-sam"])
    ap.add_argument("--coco", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--sam2_ckpt")
    ap.add_argument("--ft_ckpt")
    ap.add_argument("--semseg_ckpt")
    ap.add_argument("--arch", default="fpn")
    ap.add_argument("--encoder", default="mit_b2")
    ap.add_argument("--out", required=True)
    ap.add_argument("--sweep", action="store_true")
    args = ap.parse_args()

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    items = load_coco_split(args.coco, args.images)
    print(f"{len(items)} images, {sum(len(i['masks']) for i in items)} GT instances")

    sam2_model = predictor = semseg_model = None
    if args.mode.startswith("amg") or args.mode == "semseg-sam":
        sam2_model = build_sam2(args.sam2_ckpt,
                                args.ft_ckpt if args.mode != "amg-base" else None)
        if args.mode == "semseg-sam":
            from sam2.sam2_image_predictor import SAM2ImagePredictor
            predictor = SAM2ImagePredictor(sam2_model)
    if args.mode.startswith("semseg"):
        semseg_model = load_semseg(args.semseg_ckpt, args.arch, args.encoder)

    if args.sweep:
        if args.mode.startswith("amg"):
            grid = {"pps": [32, 48, 64], "iou_t": [0.55, 0.62, 0.7],
                    "stab_t": [0.8, 0.88], "nms": [0.5, 0.7],
                    "min_area": [400]}
        else:
            grid = {"thr": [0.35, 0.5, 0.65], "min_area": [300, 800]}
        keys = list(grid)
        sweep_path = out / "sweep.json"
        results = []
        done = set()
        if sweep_path.exists():
            results = json.load(open(sweep_path))
            done = {tuple(r[k] for k in keys) for r in results}
            print(f"resume: {len(done)} configs already done", flush=True)
        for vals in itertools.product(*(grid[k] for k in keys)):
            if vals in done:
                continue
            params = dict(zip(keys, vals))
            agg, _ = run_once(items, args, params, sam2_model, predictor,
                              semseg_model)
            row = {**params, **{k: agg[k] for k in
                   ["object_f1", "object_precision", "object_recall",
                    "mean_matched_iou", "AP50", "pixel_f1"]}}
            results.append(row)
            print(row, flush=True)
            json.dump(results, open(sweep_path, "w"), indent=1)
        results.sort(key=lambda r: -r["object_f1"])
        json.dump(results, open(sweep_path, "w"), indent=1)
        print("BEST:", results[0])
    else:
        defaults = ({"pps": 48, "iou_t": 0.62, "stab_t": 0.85, "nms": 0.6,
                     "min_area": 400} if args.mode.startswith("amg")
                    else {"thr": 0.5, "min_area": 400})
        agg, per_img = run_once(items, args, defaults, sam2_model, predictor,
                                semseg_model)
        for r in per_img:
            r.pop("iou_matrix"); r.pop("matches")
        json.dump({"aggregate": agg, "params": defaults},
                  open(out / "metrics.json", "w"), indent=1)
        print(json.dumps(agg, indent=1))


if __name__ == "__main__":
    main()
