"""
twinseg_pipeline.py — prompt-free nanotwin (twinned-column) instance detection.

Architecture (two-stage, reuses the group's fine-tuned SAM2.1 decoder):

  Stage 1  CANDIDATE GENERATION (choose via --stage1):
    amg     : SAM2 automatic mask generation with the FINE-TUNED decoder —
              dense point grid, predicted-IoU + stability filtering, NMS.
    semseg  : semantic twin-probability map (SegFormer/U-Net trained separately)
              -> anisotropic cleanup -> connected components -> candidate
              boxes + interior points.
  Stage 2  REFINEMENT:
    each candidate re-prompted into fine-tuned SAM2 (point+box) -> final mask.
  Stage 3  POST-PROCESSING:
    containment merge (fragment -> parent), duplicate suppression by mask IoU,
    min-area filter. NO border deletion (real twins touch edges).

Outputs per image: list of instance masks + confidence scores, plus
materials metrics (area fraction, column width via medial axis, orientation).
"""
import json
import os
from pathlib import Path

import cv2
import numpy as np
import torch


# ---------------------------------------------------------------- COCO utils
def load_coco_split(coco_json, images_dir):
    """Return list of {image_path, file_name, height, width, masks:[HxW bool]}"""
    from pycocotools import mask as maskUtils
    with open(coco_json) as f:
        coco = json.load(f)
    imgs = {im["id"]: im for im in coco["images"]}
    anns_by_img = {}
    for a in coco["annotations"]:
        anns_by_img.setdefault(a["image_id"], []).append(a)
    out = []
    for img_id, im in imgs.items():
        h, w = im["height"], im["width"]
        masks = []
        for a in anns_by_img.get(img_id, []):
            seg = a["segmentation"]
            if isinstance(seg, list):
                rles = maskUtils.frPyObjects(seg, h, w)
                rle = maskUtils.merge(rles)
            elif isinstance(seg["counts"], list):
                rle = maskUtils.frPyObjects(seg, h, w)
            else:
                rle = seg
            masks.append(maskUtils.decode(rle).astype(bool))
        out.append({
            "image_path": str(Path(images_dir) / im["file_name"]),
            "file_name": im["file_name"], "height": h, "width": w,
            "masks": masks,
        })
    return out


# ------------------------------------------------------------------- Stage 1a
def amg_candidates(image_rgb, sam2_model, points_per_side=48,
                   pred_iou_thresh=0.62, stability_score_thresh=0.85,
                   box_nms_thresh=0.6, min_mask_region_area=400):
    """Automatic mask generation using the fine-tuned SAM2 model."""
    from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
    amg = SAM2AutomaticMaskGenerator(
        model=sam2_model,
        points_per_side=points_per_side,
        pred_iou_thresh=pred_iou_thresh,
        stability_score_thresh=stability_score_thresh,
        box_nms_thresh=box_nms_thresh,
        min_mask_region_area=min_mask_region_area,
        multimask_output=True,
    )
    anns = amg.generate(image_rgb)
    masks = [a["segmentation"].astype(bool) for a in anns]
    scores = [float(a["predicted_iou"]) for a in anns]
    return masks, scores


# ------------------------------------------------------------------- Stage 1b
def semseg_candidates(prob_map, thr=0.5, min_area=400):
    """Connected-component candidates from a semantic probability map."""
    binary = (prob_map >= thr).astype(np.uint8)
    # anisotropic closing along dominant (near-vertical) growth direction
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 9))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    n, labels, stats, cents = cv2.connectedComponentsWithStats(binary, 8)
    cands = []
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < min_area:
            continue
        comp = labels == i
        x, y, w, h = stats[i, [cv2.CC_STAT_LEFT, cv2.CC_STAT_TOP,
                               cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT]]
        # interior point: max of distance transform (robust vs centroid
        # falling outside a curved column)
        dist = cv2.distanceTransform(comp.astype(np.uint8), cv2.DIST_L2, 3)
        py, px = np.unravel_index(np.argmax(dist), dist.shape)
        score = float(prob_map[comp].mean())
        cands.append({"box": [x, y, x + w, y + h], "point": [int(px), int(py)],
                      "mask": comp, "score": score})
    return cands


# ------------------------------------------------------------------- Stage 2
def refine_with_sam2(image_rgb, candidates, predictor):
    """Re-prompt each candidate into fine-tuned SAM2 (interior point + box)."""
    predictor.set_image(image_rgb)
    refined, scores = [], []
    for c in candidates:
        masks, sc, _ = predictor.predict(
            point_coords=np.array([c["point"]], dtype=np.float32),
            point_labels=np.array([1], dtype=np.int32),
            box=np.array(c["box"], dtype=np.float32),
            multimask_output=False,
        )
        refined.append(masks[0].astype(bool))
        scores.append(float(sc[0]) * c.get("score", 1.0))
    predictor.reset_predictor()
    return refined, scores


# ------------------------------------------------------------------- Stage 3
def postprocess(masks, scores, contain_thr=0.85, dup_iou=0.75, min_area=400):
    """Merge fragments, drop duplicates and specks. Keep border objects."""
    keep = [i for i, m in enumerate(masks) if m.sum() >= min_area]
    masks = [masks[i] for i in keep]
    scores = [scores[i] for i in keep]
    if not masks:
        return masks, scores
    order = np.argsort(-np.asarray(scores))
    final, fscores = [], []
    for i in order:
        m, s = masks[i], scores[i]
        merged = False
        for j, fm in enumerate(final):
            inter = np.logical_and(m, fm).sum()
            if inter / max(m.sum(), 1) >= contain_thr:      # fragment inside
                final[j] = np.logical_or(fm, m); merged = True; break
            iou = inter / max(np.logical_or(m, fm).sum(), 1)
            if iou >= dup_iou:                               # duplicate
                merged = True; break
        if not merged:
            final.append(m); fscores.append(s)
    return final, fscores


# ------------------------------------------------------- materials metrics
def materials_metrics(masks, nm_per_px=None):
    """Twin statistics for the materials-science report."""
    from skimage.morphology import medial_axis
    if not masks:
        return {"n_twins": 0, "area_fraction": 0.0}
    H, W = masks[0].shape
    union = np.any(np.stack(masks), 0)
    widths, orients = [], []
    for m in masks:
        skel, dist = medial_axis(m, return_distance=True)
        w_px = 2 * dist[skel]
        if len(w_px):
            widths.append(float(np.median(w_px)))
        ys, xs = np.nonzero(m)
        if len(xs) > 10:
            cov = np.cov(np.stack([xs, ys]))
            evals, evecs = np.linalg.eigh(cov)
            v = evecs[:, np.argmax(evals)]
            orients.append(float(np.degrees(np.arctan2(v[1], v[0]))))
    unit = nm_per_px if nm_per_px else 1.0
    return {
        "n_twins": len(masks),
        "area_fraction": float(union.mean()),
        "median_width": float(np.median(widths)) * unit if widths else None,
        "width_unit": "nm" if nm_per_px else "px",
        "orientations_deg": orients,
    }
