"""
baseline_cellpose.py — ZERO-SHOT (pretrained, no fine-tuning) Cellpose baseline
for nanotwin instance detection, scored with the PAPER'S OWN object-F1 harness.

Reuses, unchanged:
  - twinseg_pipeline.load_coco_split  -> GT masks from COCO polygons (pycocotools)
  - twinseg_eval.evaluate_image / aggregate -> object-F1@IoU0.5 (Hungarian match)

Runs on each fold's VALIDATION parents (data/processed/val_fold{0..4}.json), which
were verified to match folds.json folds 0-4 (59 parents, 521 GT instances).

Writes $RUNS/baseline-cellpose/sweep_fold{N}.json, same row schema as the other
runs: {config..., object_f1, object_precision, object_recall, mean_matched_iou,
AP50, pixel_f1}.
"""
import torch; torch.set_num_threads(1)
import argparse, itertools, json, sys, time
from pathlib import Path

import numpy as np
import cv2

CODE = str(Path(__file__).resolve().parent)
sys.path.insert(0, CODE)
from twinseg_pipeline import load_coco_split          # noqa: E402
from twinseg_eval import evaluate_image, aggregate     # noqa: E402

from cellpose import models as cp_models               # noqa: E402


def to_gray(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(path)
    return img


def labels_to_masks(lab, min_area):
    ids = np.unique(lab)
    ids = ids[ids != 0]
    masks, scores = [], []
    for i in ids:
        m = lab == i
        a = int(m.sum())
        if a < min_area:
            continue
        masks.append(m)
        scores.append(float(a))   # area as a confidence proxy (F1 is score-free)
    return masks, scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)   # data/processed
    ap.add_argument("--out", required=True)    # runs/baseline-cellpose
    ap.add_argument("--gpu", action="store_true")
    args = ap.parse_args()

    data = Path(args.data)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    images_dir = data / "images"

    # ---- honest, curated sweep (keeps CPU compute bounded) --------------
    # diameter sweep is the primary knob (task); flow/cellprob at defaults
    # plus one alternative each; model_type over cyto / cyto2 / cyto3.
    DEFAULT_FLOW, DEFAULT_CP = 0.4, 0.0
    configs = []
    for mt in ["cyto3", "cyto2", "cyto"]:
        for dia in [None, 30, 60, 120]:
            configs.append(dict(model_type=mt, diameter=dia,
                                flow_threshold=DEFAULT_FLOW,
                                cellprob_threshold=DEFAULT_CP))
    # flow/cellprob alternatives, only on cyto3 at auto & 60 px diameter
    for dia in [None, 60]:
        configs.append(dict(model_type="cyto3", diameter=dia,
                            flow_threshold=0.8, cellprob_threshold=DEFAULT_CP))
        configs.append(dict(model_type="cyto3", diameter=dia,
                            flow_threshold=DEFAULT_FLOW, cellprob_threshold=-1.0))
    MIN_AREAS = [0, 300]

    # load folds
    folds = {}
    for f in range(5):
        items = load_coco_split(str(data / f"val_fold{f}.json"), str(images_dir))
        folds[f] = items
    ngt = sum(len(it["masks"]) for f in folds for it in folds[f])
    print(f"loaded 5 folds, {sum(len(v) for v in folds.values())} images, {ngt} GT instances",
          flush=True)

    # cache models
    model_cache = {}
    def get_model(mt):
        if mt not in model_cache:
            model_cache[mt] = cp_models.Cellpose(gpu=args.gpu, model_type=mt)
        return model_cache[mt]

    # resume support
    results = {f: [] for f in range(5)}
    for f in range(5):
        p = out / f"sweep_fold{f}.json"
        if p.exists():
            results[f] = json.load(open(p))

    def done_key(r):
        return (r["model_type"], r["diameter"], r["flow_threshold"],
                r["cellprob_threshold"], r["min_area"])

    done = {f: {done_key(r) for r in results[f]} for f in range(5)}

    t0 = time.time()
    for cfg in configs:
        mt = cfg["model_type"]; dia = cfg["diameter"]
        ft = cfg["flow_threshold"]; cp = cfg["cellprob_threshold"]
        # skip if every fold/min_area already done for this cfg
        need = any((mt, dia, ft, cp, ma) not in done[f]
                   for f in range(5) for ma in MIN_AREAS)
        if not need:
            continue
        model = get_model(mt)
        # run cellpose once per image for this cfg; store label maps per fold
        labelmaps = {f: [] for f in range(5)}
        for f in range(5):
            for it in folds[f]:
                gray = to_gray(it["image_path"])
                lab, flows, styles, diams = model.eval(
                    gray, diameter=dia, channels=[0, 0],
                    flow_threshold=ft, cellprob_threshold=cp)
                labelmaps[f].append(lab)
        # score for each min_area (cheap post-filter)
        for ma in MIN_AREAS:
            for f in range(5):
                if (mt, dia, ft, cp, ma) in done[f]:
                    continue
                per_img = []
                for lab, it in zip(labelmaps[f], folds[f]):
                    masks, scores = labels_to_masks(lab, ma)
                    per_img.append(evaluate_image(masks, it["masks"], scores=scores))
                agg = aggregate(per_img)
                row = {"model_type": mt, "diameter": dia,
                       "flow_threshold": ft, "cellprob_threshold": cp,
                       "min_area": ma,
                       "object_f1": agg["object_f1"],
                       "object_precision": agg["object_precision"],
                       "object_recall": agg["object_recall"],
                       "mean_matched_iou": agg["mean_matched_iou"],
                       "AP50": agg["AP50"], "pixel_f1": agg["pixel_f1"],
                       "tp": agg["tp"], "fp": agg["fp"], "fn": agg["fn"]}
                results[f].append(row)
                done[f].add((mt, dia, ft, cp, ma))
            # persist after each cfg/min_area
            for f in range(5):
                json.dump(results[f], open(out / f"sweep_fold{f}.json", "w"), indent=1)
        print(f"[{time.time()-t0:6.0f}s] done cfg {mt} dia={dia} flow={ft} cp={cp}",
              flush=True)

    print("ALL_CELLPOSE_DONE", flush=True)


if __name__ == "__main__":
    main()
