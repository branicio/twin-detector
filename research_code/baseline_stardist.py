"""
baseline_stardist.py — ZERO-SHOT (pretrained, no fine-tuning) StarDist baseline
for nanotwin instance detection, scored with the PAPER'S OWN object-F1 harness.

Reuses unchanged: twinseg_pipeline.load_coco_split (GT) and
twinseg_eval.evaluate_image / aggregate (object-F1@IoU0.5, Hungarian match).

Pretrained models: '2D_versatile_fluo' (grayscale) and optionally '2D_versatile_he'.
Sweeps prob_thresh / nms_thresh (default + alternatives).
"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np
import cv2

CODE = str(Path(__file__).resolve().parent)
sys.path.insert(0, CODE)
from twinseg_pipeline import load_coco_split          # noqa: E402
from twinseg_eval import evaluate_image, aggregate     # noqa: E402


def normalize(x, pmin=1, pmax=99.8, eps=1e-20):
    lo = np.percentile(x, pmin); hi = np.percentile(x, pmax)
    return ((x - lo) / (hi - lo + eps)).astype(np.float32)


def labels_to_masks(lab, min_area):
    ids = np.unique(lab); ids = ids[ids != 0]
    masks, scores = [], []
    for i in ids:
        m = lab == i
        a = int(m.sum())
        if a < min_area:
            continue
        masks.append(m); scores.append(float(a))
    return masks, scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from csbdeep.utils import normalize as csb_normalize
    from stardist.models import StarDist2D

    data = Path(args.data)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    images_dir = data / "images"

    configs = []
    for mname in ["2D_versatile_fluo", "2D_versatile_he"]:
        for prob, nms in [(None, None),          # model defaults
                          (0.3, 0.3), (0.5, 0.3)]:
            configs.append(dict(model_name=mname, prob_thresh=prob, nms_thresh=nms))
    MIN_AREAS = [0, 300]

    folds = {}
    for f in range(5):
        folds[f] = load_coco_split(str(data / f"val_fold{f}.json"), str(images_dir))
    ngt = sum(len(it["masks"]) for f in folds for it in folds[f])
    print(f"loaded 5 folds, {ngt} GT instances", flush=True)

    model_cache = {}
    def get_model(name):
        if name not in model_cache:
            model_cache[name] = StarDist2D.from_pretrained(name)
        return model_cache[name]

    results = {f: [] for f in range(5)}
    for f in range(5):
        p = out / f"sweep_fold{f}.json"
        if p.exists():
            results[f] = json.load(open(p))

    def read_img(path, he):
        if he:
            img = cv2.imread(path, cv2.IMREAD_COLOR)[:, :, ::-1]   # RGB
            return csb_normalize(img.astype(np.float32), 1, 99.8, axis=(0, 1))
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        return csb_normalize(img.astype(np.float32), 1, 99.8)

    t0 = time.time()
    for cfg in configs:
        mname = cfg["model_name"]
        prob = cfg["prob_thresh"]; nms = cfg["nms_thresh"]
        he = mname.endswith("_he")
        model = get_model(mname)
        labelmaps = {f: [] for f in range(5)}
        for f in range(5):
            for it in folds[f]:
                img = read_img(it["image_path"], he)
                lab, _ = model.predict_instances(img, prob_thresh=prob,
                                                 nms_thresh=nms)
                labelmaps[f].append(lab)
        for ma in MIN_AREAS:
            for f in range(5):
                per_img = []
                for lab, it in zip(labelmaps[f], folds[f]):
                    masks, scores = labels_to_masks(lab, ma)
                    per_img.append(evaluate_image(masks, it["masks"], scores=scores))
                agg = aggregate(per_img)
                row = {"model_name": mname, "prob_thresh": prob,
                       "nms_thresh": nms, "min_area": ma,
                       "object_f1": agg["object_f1"],
                       "object_precision": agg["object_precision"],
                       "object_recall": agg["object_recall"],
                       "mean_matched_iou": agg["mean_matched_iou"],
                       "AP50": agg["AP50"], "pixel_f1": agg["pixel_f1"],
                       "tp": agg["tp"], "fp": agg["fp"], "fn": agg["fn"]}
                results[f].append(row)
            for f in range(5):
                json.dump(results[f], open(out / f"sweep_fold{f}.json", "w"), indent=1)
        print(f"[{time.time()-t0:6.0f}s] done {mname} prob={prob} nms={nms}", flush=True)

    print("ALL_STARDIST_DONE", flush=True)


if __name__ == "__main__":
    main()
