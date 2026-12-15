"""
twin_eval.py - object-level evaluation of instance predictions against ground truth.

Copied without numerical change from the research script twinseg_eval.py
(research_code/), so that the scores computed by reproduce_inhouse.py follow exactly
the definitions of Section 2.4 of the manuscript:

  * object-level precision, recall and F1 at IoU 0.5, one-to-one matching by the
    Hungarian algorithm (scipy.optimize.linear_sum_assignment)
  * mean IoU over the matched pairs (mask quality of the true positives)
  * AP50 (average precision at IoU 0.5, predictions ranked by confidence)
  * pixel-level F1 of the union of all masks

Dependencies: numpy, scipy.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment


def mask_iou_matrix(preds, gts):
    """IoU matrix between lists of boolean masks, computed with flat vectors."""
    if len(preds) == 0 or len(gts) == 0:
        return np.zeros((len(preds), len(gts)))
    P = np.stack([p.ravel() for p in preds]).astype(np.float32)
    G = np.stack([g.ravel() for g in gts]).astype(np.float32)
    inter = P @ G.T
    areas_p = P.sum(1, keepdims=True)
    areas_g = G.sum(1, keepdims=True).T
    union = areas_p + areas_g - inter
    return inter / np.maximum(union, 1e-8)


def evaluate_image(pred_masks, gt_masks, scores=None, iou_thr=0.5):
    """Match predictions to GT via Hungarian assignment at iou_thr."""
    iou = mask_iou_matrix(pred_masks, gt_masks)
    n_pred, n_gt = len(pred_masks), len(gt_masks)
    matches = []
    if n_pred and n_gt:
        # maximize total IoU, then filter below threshold
        row, col = linear_sum_assignment(-iou)
        for r, c in zip(row, col):
            if iou[r, c] >= iou_thr:
                matches.append((r, c, iou[r, c]))
    tp = len(matches)
    fp = n_pred - tp
    fn = n_gt - tp
    # pixel level (semantic union)
    if n_pred:
        pred_union = np.any(np.stack(pred_masks), axis=0)
    else:
        pred_union = np.zeros(gt_masks[0].shape if n_gt else (1, 1), bool)
    if n_gt:
        gt_union = np.any(np.stack(gt_masks), axis=0)
    else:
        gt_union = np.zeros_like(pred_union)
    pix_inter = np.logical_and(pred_union, gt_union).sum()
    pix_f1 = 2 * pix_inter / max(pred_union.sum() + gt_union.sum(), 1e-8)
    pix_iou = pix_inter / max(np.logical_or(pred_union, gt_union).sum(), 1e-8)
    return {
        "n_pred": n_pred, "n_gt": n_gt, "tp": tp, "fp": fp, "fn": fn,
        "matched_ious": [m[2] for m in matches],
        "matches": matches,
        "pixel_f1": float(pix_f1), "pixel_iou": float(pix_iou),
        "iou_matrix": iou, "scores": scores,
    }


def average_precision(all_preds_scores, all_iou_rows, n_gt_total, iou_thr):
    """AP for one IoU threshold. all_preds_scores: (score, max_iou_to_unmatched_gt_flag)
    Simplified greedy COCO AP: sort preds by score desc, greedily match to GT."""
    order = np.argsort(-np.asarray([s for s, _ in all_preds_scores]))
    tps, fps = [], []
    matched = set()
    for i in order:
        _, (img_id, ious_row) = all_preds_scores[i]
        best_j, best_iou = -1, iou_thr
        for j, v in enumerate(ious_row):
            if (img_id, j) not in matched and v >= best_iou:
                best_iou, best_j = v, j
        if best_j >= 0:
            matched.add((img_id, best_j))
            tps.append(1); fps.append(0)
        else:
            tps.append(0); fps.append(1)
    if not tps:
        return 0.0
    tp_c = np.cumsum(tps); fp_c = np.cumsum(fps)
    recall = tp_c / max(n_gt_total, 1e-8)
    precision = tp_c / np.maximum(tp_c + fp_c, 1e-8)
    # 101-point interpolation
    ap = 0.0
    for t in np.linspace(0, 1, 101):
        p = precision[recall >= t].max() if np.any(recall >= t) else 0.0
        ap += p / 101
    return float(ap)


def aggregate(per_image, with_ap=True):
    """Aggregate evaluate_image results across a split."""
    tp = sum(r["tp"] for r in per_image)
    fp = sum(r["fp"] for r in per_image)
    fn = sum(r["fn"] for r in per_image)
    prec = tp / max(tp + fp, 1e-8)
    rec = tp / max(tp + fn, 1e-8)
    f1 = 2 * prec * rec / max(prec + rec, 1e-8)
    matched = [i for r in per_image for i in r["matched_ious"]]
    out = {
        "object_precision": prec, "object_recall": rec, "object_f1": f1,
        "tp": tp, "fp": fp, "fn": fn,
        "mean_matched_iou": float(np.mean(matched)) if matched else 0.0,
        "pixel_f1": float(np.mean([r["pixel_f1"] for r in per_image])),
        "pixel_iou": float(np.mean([r["pixel_iou"] for r in per_image])),
        "n_images": len(per_image),
    }
    if with_ap:
        n_gt_total = sum(r["n_gt"] for r in per_image)
        aps = {}
        for thr in [0.5] + list(np.arange(0.5, 1.0, 0.05)):
            preds = []
            for img_id, r in enumerate(per_image):
                scores = r["scores"] if r["scores"] is not None else [1.0] * r["n_pred"]
                for k in range(r["n_pred"]):
                    preds.append((scores[k], (img_id, r["iou_matrix"][k])))
            aps[round(float(thr), 2)] = average_precision(preds, None, n_gt_total, thr)
        out["AP50"] = aps[0.5]
        out["AP"] = float(np.mean([v for k, v in aps.items() if k >= 0.5]))
    return out
