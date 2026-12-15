"""
prep_dataset.py — build a leakage-free nanotwin dataset for k-fold CV.

Problem found in prior work: Roboflow exports put augmented copies of the
same parent micrograph in train AND val/test, inflating metrics (0.97 mAP
"results" vs 0.45 under honest 5-fold CV). Fix: group every image by its
PARENT micrograph stem (the part of the Roboflow name before `_jpg.rf.` /
`_jpeg.rf.` / `_png.rf.`), deduplicate, and assign folds at parent level.

Input : one or more Roboflow COCO roots (train/valid/test subfolders)
Output: <out>/images/ (unique originals, best-resolution copy per parent)
        <out>/annotations.json (single merged COCO)
        <out>/folds.json (parent-level k-fold assignment)

Usage:
  python prep_dataset.py --roots <root1> <root2> --out <out> --n_folds 5
"""
import argparse, hashlib, json, re, shutil
from collections import defaultdict
from pathlib import Path

import numpy as np

RF_RE = re.compile(r"^(?P<stem>.+?)_(?:jpg|jpeg|png|bmp|tif|tiff)\.rf\.[0-9a-f]+", re.I)


def parent_stem(fname):
    m = RF_RE.match(Path(fname).name)
    stem = m.group("stem") if m else Path(fname).stem
    # collapse Roboflow duplicate markers and spacing variants
    stem = re.sub(r"[-_ ]+", "-", stem).lower()
    return stem


def is_augmented(fname, coco_img=None):
    """Roboflow marks augmented copies via extra suffixes; also detect via
    identical parent stem appearing multiple times (handled by caller)."""
    n = fname.lower()
    return any(k in n for k in ["-rot", "-flip", "-aug", "_aug"])


def load_root(root):
    out = []
    for split in ["train", "valid", "test"]:
        cj = Path(root) / split / "_annotations.coco.json"
        if not cj.exists():
            continue
        coco = json.load(open(cj))
        imgs = {im["id"]: im for im in coco["images"]}
        anns = defaultdict(list)
        for a in coco["annotations"]:
            anns[a["image_id"]].append(a)
        for iid, im in imgs.items():
            p = Path(root) / split / im["file_name"]
            if p.exists():
                out.append({"path": p, "im": im, "anns": anns[iid],
                            "split": split, "root": str(root)})
    return out


def image_hash(path):
    return hashlib.md5(path.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--roots", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_folds", type=int, default=5)
    args = ap.parse_args()

    records = []
    for r in args.roots:
        records += load_root(r)
    print(f"loaded {len(records)} images from {len(args.roots)} roots")

    # 1. drop exact byte duplicates
    seen_hash = {}
    uniq = []
    for rec in records:
        h = image_hash(rec["path"])
        if h in seen_hash:
            continue
        seen_hash[h] = rec
        uniq.append(rec)
    print(f"{len(uniq)} after byte-level dedup")

    # 2. group by parent micrograph
    groups = defaultdict(list)
    for rec in uniq:
        groups[parent_stem(rec["im"]["file_name"])].append(rec)

    # 3. pick one representative per parent: the largest-resolution,
    #    most-annotated, non-augmented copy
    keep = []
    for stem, recs in groups.items():
        recs.sort(key=lambda r: (is_augmented(r["im"]["file_name"]),
                                 -r["im"]["height"] * r["im"]["width"],
                                 -len(r["anns"])))
        keep.append((stem, recs[0]))
    keep.sort()
    print(f"{len(keep)} unique parent micrographs")
    for stem, rec in keep:
        print(f"  {stem[:60]:62s} {rec['im']['width']}x{rec['im']['height']}"
              f" {len(rec['anns']):3d} ann  [{Path(rec['root']).name}/{rec['split']}]")

    # 4. write merged COCO + images
    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    images, annotations = [], []
    next_ann = 1
    for new_id, (stem, rec) in enumerate(keep, start=1):
        ext = rec["path"].suffix
        new_name = f"{stem}{ext}"
        shutil.copy2(rec["path"], out / "images" / new_name)
        im = dict(rec["im"]); im["id"] = new_id; im["file_name"] = new_name
        images.append(im)
        for a in rec["anns"]:
            a = dict(a); a["id"] = next_ann; a["image_id"] = new_id
            a["category_id"] = 1
            annotations.append(a); next_ann += 1
    coco = {"images": images, "annotations": annotations,
            "categories": [{"id": 1, "name": "nanotwin"}]}
    json.dump(coco, open(out / "annotations.json", "w"))

    # 5. parent-level folds (deterministic, seeded)
    rng = np.random.RandomState(42)
    order = rng.permutation(len(keep))
    folds = {str(f): sorted(images[i]["file_name"] for i in order[f::args.n_folds])
             for f in range(args.n_folds)}
    json.dump(folds, open(out / "folds.json", "w"), indent=1)
    n_ann = len(annotations)
    print(f"\nwrote {len(images)} images, {n_ann} instances -> {out}")
    print(f"folds: {[len(v) for v in folds.values()]} images each")


if __name__ == "__main__":
    main()
