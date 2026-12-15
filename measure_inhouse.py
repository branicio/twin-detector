#!/usr/bin/env python3
"""
measure_inhouse.py - physical measurements on the 24 in-house micrographs, automated
versus manual (Section 3.1 and Table 2 of the manuscript, Supplementary Table S4).

For every in-house micrograph the model that never saw it during training (the fold
model of data/folds_inhouse.json, as in reproduce_inhouse.py) segments the nanotwinned
columns, and the same measurement code (twin_core.image_metrics) is applied to the
automated outlines and to the manual outlines (data/annotations_inhouse.json). Lengths
are converted to nanometers with the scale bar of each micrograph
(data/inhouse_metadata.json); H01 to H09 carry no scale bar and stay in pixels (their
pixel size in the acquisition files, 0.227 nm, is listed as px_per_nm_acquisition).

Measured per micrograph
  columns           number of segmented nanotwinned columns
  density_per_um2   columns per square micrometer of field of view
  area_fraction     projected nanotwinned area fraction
  width_*           column width (8/3 of the mean distance to the column edge over the
                    central part of the column, which equals the width of a
                    straight-sided column), mean and median over the columns of the image
  spacing           median center-to-center distance between neighboring columns,
                    measured across the dominant column direction
  orientation_deg   dominant column direction (area-weighted circular mean)

The nanotwins inside each column (the fine striations, a few nanometers apart) are not
resolved by the tool, so twin thickness is not among the outputs.

Usage
  python measure_inhouse.py --out outputs/inhouse_measure
  python measure_inhouse.py --out outputs/inhouse_measure --save_labels

Outputs (in --out)
  per_image.csv     one row per micrograph and source (manual, automated,
                    automated + fragment merge)
  per_column.csv    one row per column: image, source, width, length, orientation
  per_group.csv     specimen groups (Inconel 725 as sputtered, Inconel 725 heat treated,
                    CuNi(Al) films, sputtered Ni-23.8 at.% Cr film), pooled statistics
  summary.json      settings and the per-group table
  labels/<ID>.npz   (with --save_labels) manual and automated label maps
"""
import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import twin_core as tc  # noqa: E402
from reproduce_inhouse import load_ground_truth  # noqa: E402

HERE = Path(__file__).resolve().parent

GROUPS = [
    ("Inconel 725, as sputtered",
     lambda m: m["material"] == "Inconel 725" and m["condition"] == "as sputtered"),
    ("Inconel 725, heat treated",
     lambda m: m["material"] == "Inconel 725" and m["condition"] == "heat treated"),
    ("CuNi(Al) films",
     lambda m: m["material"].startswith("CuNi")),
    ("Sputtered Ni-23.8 at.% Cr film (no scale bar, in pixels)",
     lambda m: m["material"] == "Sputtered Ni-23.8 at.% Cr thin film"),
]


def measure(masks, shape, px_per_nm):
    """Per-image measurements; lengths in nm when px_per_nm is known, else in px."""
    mm = tc.image_metrics(masks, shape)
    recs = [tc.region_metrics(m) for m in masks]
    recs = [r for r in recs if r is not None]
    s = (1.0 / px_per_nm) if px_per_nm else 1.0
    H, W = shape
    field_um2 = (H * W) * (s ** 2) / 1e6 if px_per_nm else None
    out = dict(
        columns=len(recs),
        density_per_um2=(len(recs) / field_um2) if field_um2 else None,
        area_fraction=mm["area_fraction"],
        width_mean=mm["mean_thickness"] * s if recs else None,
        width_median=mm["median_thickness"] * s if recs else None,
        spacing=(mm["mean_spacing"] * s
                 if recs and np.isfinite(mm["mean_spacing"]) else None),
        orientation_deg=(float(np.degrees(mm["orientation"]))
                         if recs and np.isfinite(mm["orientation"]) else None),
        unit="nm" if px_per_nm else "px",
    )
    cols = [dict(width=r["thickness"] * s, length=r["length"] * s,
                 orientation_deg=float(np.degrees(r["theta"])), area=r["area"] * s * s)
            for r in recs]
    return out, cols


def summarize(rows, cols, meta):
    """Pooled statistics per specimen group and source."""
    table = []
    for gname, test in GROUPS:
        ids = [f for f, m in meta.items() if test(m)]
        for src in ("manual", "automated", "automated+merge"):
            rr = [r for r in rows if r["file"] in ids and r["source"] == src]
            cc = [c for c in cols if c["file"] in ids and c["source"] == src]
            if not rr:
                continue
            widths = np.array([c["width"] for c in cc]) if cc else np.array([np.nan])
            af = np.array([r["area_fraction"] for r in rr])
            area_um2 = sum(r["field_um2"] for r in rr if r["field_um2"])
            sp = np.array([r["spacing"] for r in rr if r["spacing"] is not None])
            table.append(dict(
                group=gname, source=src, images=len(rr), unit=rr[0]["unit"],
                columns=int(sum(r["columns"] for r in rr)),
                columns_per_image=float(np.mean([r["columns"] for r in rr])),
                density_per_um2=(sum(r["columns"] for r in rr) / area_um2
                                 if area_um2 else None),
                area_fraction_mean=float(af.mean()),
                area_fraction_sd=float(af.std(ddof=1)) if af.size > 1 else 0.0,
                width_median=float(np.nanmedian(widths)),
                width_q25=float(np.nanpercentile(widths, 25)),
                width_q75=float(np.nanpercentile(widths, 75)),
                width_mean=float(np.nanmean(widths)),
                spacing_median=float(np.median(sp)) if sp.size else None,
            ))
    return table


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="output folder (created)")
    ap.add_argument("--data", default=str(HERE / "data"),
                    help="folder with annotations_inhouse.json, folds_inhouse.json, "
                         "inhouse_metadata.json, images/")
    ap.add_argument("--models", default=str(HERE / "models"),
                    help="folder holding t3d-v2-f*.pt")
    ap.add_argument("--config", default="metrics", choices=sorted(tc.CONFIGS),
                    help="operating configuration (Section 2.3); default metrics, the "
                         "setting of the measurement study (Tables 2 and 4)")
    ap.add_argument("--device", default="auto", help="auto (default), cpu or cuda")
    ap.add_argument("--save_labels", action="store_true",
                    help="also write labels/<ID>.npz with manual and automated label maps")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    device = tc.pick_device(args.device)
    cfg = tc.CONFIGS[args.config]
    data = Path(args.data)
    folds = json.load(open(data / "folds_inhouse.json"))
    meta = json.load(open(data / "inhouse_metadata.json"))["images"]
    gt = load_ground_truth(data / "annotations_inhouse.json")
    if args.save_labels:
        os.makedirs(Path(args.out) / "labels", exist_ok=True)
    print(f"device {device}; configuration {args.config}: {cfg}")

    rows, cols = [], []
    for k in sorted(folds):
        model = tc.load_model(tc.find_weights(args.models, folds=k)[0], device)
        for name in folds[k]:
            m = meta[name]
            img = tc.read_image_rgb(data / "images" / name)
            shape = img.shape[:2]
            t0 = time.time()
            probs = tc.predict_probs_tiled(model, img, device, scale=1.0)
            auto, _ = tc.segment(probs, cfg)
            merged = tc.merge_masks(auto) if auto else []
            dt = time.time() - t0
            ppn = m["px_per_nm"]
            field = (shape[0] * shape[1]) / (ppn ** 2) / 1e6 if ppn else None
            for src, masks in (("manual", gt[name]), ("automated", auto),
                               ("automated+merge", merged)):
                meas, cc = measure(masks, shape, ppn)
                rows.append(dict(file=name, id=m["id"], fold=int(k),
                                 material=m["material"], condition=m["condition"],
                                 imaging_mode=m["imaging_mode"], px_per_nm=ppn,
                                 field_um2=field, source=src, **meas))
                for i, c in enumerate(cc, 1):
                    cols.append(dict(file=name, id=m["id"], source=src, column=i,
                                     unit=meas["unit"], **c))
            r_gt = rows[-3]; r_au = rows[-2]
            u = r_gt["unit"]
            print(f"  {m['id']} fold {k}: columns {r_gt['columns']:2d} manual / "
                  f"{r_au['columns']:2d} automated; width {r_gt['width_mean'] or 0:6.1f} / "
                  f"{r_au['width_mean'] or 0:6.1f} {u}; area fraction "
                  f"{r_gt['area_fraction']:.3f} / {r_au['area_fraction']:.3f}  ({dt:.1f} s)")
            if args.save_labels:
                def lab(ms):
                    L = np.zeros(shape, np.int16)
                    for i, mk in enumerate(ms, 1):
                        L[mk] = i
                    return L
                np.savez_compressed(Path(args.out) / "labels" / f"{m['id']}.npz",
                                    manual=lab(gt[name]), automated=lab(auto),
                                    merged=lab(merged))
        del model

    table = summarize(rows, cols, meta)

    def dump(path, recs):
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(recs[0]))
            w.writeheader()
            for r in recs:
                w.writerow({k: (round(v, 4) if isinstance(v, float) else v)
                            for k, v in r.items()})

    dump(Path(args.out) / "per_image.csv", rows)
    dump(Path(args.out) / "per_column.csv", cols)
    dump(Path(args.out) / "per_group.csv", table)
    json.dump({"config": args.config, "cfg": cfg, "device": str(device),
               "groups": table}, open(Path(args.out) / "summary.json", "w"), indent=2)
    print("\nper group (manual -> automated):")
    for g in sorted({t["group"] for t in table}, key=[x[0] for x in GROUPS].index):
        a = {t["source"]: t for t in table if t["group"] == g}
        man, aut = a["manual"], a["automated"]
        print(f"  {g}: {man['images']} images; columns {man['columns']} -> {aut['columns']}; "
              f"median width {man['width_median']:.1f} -> {aut['width_median']:.1f} "
              f"{man['unit']}; area fraction {man['area_fraction_mean']:.3f} -> "
              f"{aut['area_fraction_mean']:.3f}")
    print(f"wrote results to {args.out}")


if __name__ == "__main__":
    main()
