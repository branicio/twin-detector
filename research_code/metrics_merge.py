"""
metrics_merge.py — Phase B follow-up: eval-time fragment merge to fix
over-segmentation (pred 14.4 vs GT 8.8 lamellae/img), NO retraining.

Insight: the model splits a single lamella along its LENGTH into collinear
fragments. Such fragments share orientation and have ~zero PERPENDICULAR
centroid offset (same across-lamella position), whereas two genuinely distinct
adjacent lamellae are offset perpendicularly by ~spacing (>> thickness). So a
merge rule keyed on (orientation match AND perpendicular offset <= alpha*thickness)
recombines fragments while leaving true neighbours untouched.

Predicts instance masks ONCE per image (GPU), caches nothing large (processes
the whole merge grid while each image's masks are in scope), then validates
predicted-vs-GT materials metrics per setting. Area fraction is invariant under
merge (union unchanged) — this targets count / spacing / thickness bias.
"""
import argparse, json
from pathlib import Path

import numpy as np
import torch
import segmentation_models_pytorch as smp

from train_semseg import build_items
from eval_oriented_ws import predict_probs_tiled, oriented_smooth, instances_v2
from metrics_materials import region_metrics, image_metrics, circ_deg_err, WIN


def merge_masks(masks, angle_tol_deg, perp_alpha):
    """Union-find merge of same-orientation, perpendicularly-aligned fragments."""
    recs = [region_metrics(m) for m in masks]
    valid = [i for i, r in enumerate(recs) if r is not None]
    parent = list(range(len(masks)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        parent[find(a)] = find(b)

    for ii in range(len(valid)):
        for jj in range(ii + 1, len(valid)):
            i, j = valid[ii], valid[jj]
            ri, rj = recs[i], recs[j]
            if circ_deg_err(ri["theta"], rj["theta"]) > angle_tol_deg:
                continue
            th = ri["theta"]                      # reference axis (angles ~equal)
            vx, vy = -np.sin(th), np.cos(th)      # across-lamella (perpendicular)
            dx, dy = ri["cx"] - rj["cx"], ri["cy"] - rj["cy"]
            perp = abs(dx * vx + dy * vy)
            tref = 0.5 * (ri["thickness"] + rj["thickness"])
            if perp <= perp_alpha * tref:
                union(i, j)

    groups = {}
    for i in range(len(masks)):
        groups.setdefault(find(i), []).append(i)
    merged = []
    for members in groups.values():
        mm = np.zeros_like(masks[members[0]])
        for k in members:
            mm |= masks[k]
        merged.append(mm)
    return merged


def validate(per_image):
    def arr(side, key):
        return np.array([d[side][key] for d in per_image], float)

    def agree(key, label):
        p, g = arr("pred", key), arr("gt", key)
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

    oe = []
    for d in per_image:
        if (np.isfinite(d["pred"]["orientation"]) and np.isfinite(d["gt"]["orientation"])
                and d["pred"]["n"] and d["gt"]["n"]):
            oe.append(circ_deg_err(d["pred"]["orientation"], d["gt"]["orientation"]))
    return {
        "area_fraction": agree("area_fraction", "twin area fraction"),
        "mean_thickness": agree("mean_thickness", "mean lamella thickness (px)"),
        "median_thickness": agree("median_thickness", "median lamella thickness (px)"),
        "mean_spacing": agree("mean_spacing", "mean lamella spacing (px)"),
        "count": agree("n", "lamella count"),
        "orientation_deg": dict(metric="dominant orientation (deg)", n=len(oe),
                                mae=float(np.mean(oe)) if oe else None,
                                median=float(np.median(oe)) if oe else None),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--ckpt_tmpl", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--encoder", default="mit_b4")
    ap.add_argument("--arch", default="fpn")
    ap.add_argument("--folds", default="0,1,2,3,4")
    args = ap.parse_args()

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    items = build_items(args.data_root)
    folds_json = json.load(open(Path(args.data_root) / "folds.json"))

    # grid: (angle_tol_deg, perp_alpha); "baseline" = no merge. The alphas 0.375 and 0.75
    # reproduce the published sweep (0.5 and 1.0 with the earlier width, 3/4 of the true width).
    settings = [("baseline", None, None)]
    for at in (15, 25, 35):
        for al in (0.375, 0.75):
            settings.append((f"a{at}_p{al}", at, al))
    per_setting = {name: [] for name, _, _ in settings}

    import cv2
    for fold in [int(f) for f in args.folds.split(",")]:
        model = smp.create_model(args.arch, encoder_name=args.encoder,
                                 encoder_weights=None, classes=3).to(device)
        model.load_state_dict(torch.load(args.ckpt_tmpl.format(fold), map_location=device))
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
            gm = image_metrics(gt, shape)
            for name, at, al in settings:
                mm = masks if at is None else merge_masks(masks, at, al)
                pm = image_metrics(mm, shape)
                per_setting[name].append(dict(file=it["file_name"], fold=fold,
                                              pred=pm, gt=gm))
            base_n = per_setting["baseline"][-1]["pred"]["n"]
            print(f"  {it['file_name'][:38]:38s} gt {gm['n']:>2d} base {base_n:>2d}",
                  flush=True)

    results = {name: validate(pi) for name, pi in per_setting.items()}

    print("\n===== FRAGMENT-MERGE SWEEP (pred vs GT, pooled) =====")
    hdr = f"{'setting':12s} {'cnt_pred':>8s} {'cnt_MAPE':>8s} {'cnt_r':>6s} " \
          f"{'spac_r':>6s} {'spac_MAE':>8s} {'thk_bias':>8s} {'thk_r':>6s} {'AF_r':>6s}"
    print(hdr)
    for name, _, _ in settings:
        v = results[name]
        c, s, t, a = v["count"], v["mean_spacing"], v["mean_thickness"], v["area_fraction"]
        print(f"{name:12s} {c['pred_mean']:8.1f} {c['mape_pct']:8.1f} {c['pearson_r']:6.2f} "
              f"{s['pearson_r']:6.2f} {s['mae']:8.1f} {t['bias']:8.1f} {t['pearson_r']:6.2f} "
              f"{a['pearson_r']:6.2f}")
    print(f"(GT count mean = {results['baseline']['count']['gt_mean']:.1f}, "
          f"GT spacing mean = {results['baseline']['mean_spacing']['gt_mean']:.1f})")

    json.dump({"grid": [dict(name=n, angle_tol=at, perp_alpha=al) for n, at, al in settings],
               "results": results}, open(out / "merge_sweep.json", "w"), indent=1)
    json.dump(per_setting, open(out / "merge_per_image.json", "w"), indent=1)
    print("DONE")


if __name__ == "__main__":
    main()
