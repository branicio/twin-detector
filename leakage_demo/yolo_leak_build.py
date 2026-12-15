#!/usr/bin/env python3
"""Build the YOLO data-leakage benchmark on the 56-parent twin dataset.

Eight views per parent (original, h-flip, v-flip, rot90, rot180, rot270, two
scaled crops) with exactly transformed bounding boxes, then two split arms over
the SAME 448 views:
  leaky : views shuffled and cut into 5 random folds (views of one parent land
          in train and val)
  clean : 5 folds by parent, using the manuscript's specimen-series folds.json
          (all views of a parent stay in one fold)
"""
import json, os, random, sys
import numpy as np
from PIL import Image

ROOT = os.getcwd()
DATA = f"{ROOT}/data/processed"
OUT = f"{ROOT}/data/yolo-leak"
NCROP = 2
SEED = 0

coco = json.load(open(f"{DATA}/annotations.json"))
folds = json.load(open(f"{DATA}/folds.json"))
cv = {k: folds[k] for k in "01234"}
parents = sorted(set(sum(cv.values(), [])))
assert len(parents) == 56, len(parents)
img_by_name = {im["file_name"]: im for im in coco["images"]}
anns = {}
for a in coco["annotations"]:
    anns.setdefault(a["image_id"], []).append(a["bbox"])
n_inst = sum(len(anns[img_by_name[p]["id"]]) for p in parents)
print("parents", len(parents), "instances", n_inst)

os.makedirs(f"{OUT}/images", exist_ok=True); os.makedirs(f"{OUT}/labels", exist_ok=True)

def corners(b):
    x, y, w, h = b
    return [(x, y), (x + w, y), (x, y + h), (x + w, y + h)]

def box_from(pts):
    xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
    return [min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)]

def write(name, arr, boxes):
    H, W = arr.shape[:2]
    Image.fromarray(arr).save(f"{OUT}/images/{name}.jpg", quality=95)
    with open(f"{OUT}/labels/{name}.txt", "w") as f:
        for x, y, w, h in boxes:
            f.write("0 %.6f %.6f %.6f %.6f\n" % ((x + w / 2) / W, (y + h / 2) / H, w / W, h / H))

views = {}   # parent -> list of view names
for pi, p in enumerate(parents):
    im = np.asarray(Image.open(f"{DATA}/images/{p}").convert("RGB"))
    H, W = im.shape[:2]
    boxes = anns[img_by_name[p]["id"]]
    stem = os.path.splitext(p)[0]
    rng = random.Random(SEED * 1000 + pi)
    v = []
    # geometric views with exact box transforms
    geo = {
        "v0": (im, lambda x, y: (x, y)),
        "v1": (im[:, ::-1], lambda x, y: (W - x, y)),
        "v2": (im[::-1, :], lambda x, y: (x, H - y)),
        "v3": (np.rot90(im, 1), lambda x, y: (y, W - x)),
        "v4": (np.rot90(im, 2), lambda x, y: (W - x, H - y)),
        "v5": (np.rot90(im, 3), lambda x, y: (H - y, x)),
    }
    for k, (arr, T) in geo.items():
        nb = [box_from([T(*c) for c in corners(b)]) for b in boxes]
        name = f"{stem}__{k}"; write(name, np.ascontiguousarray(arr), nb); v.append(name)
    # scaled crops: window 60-85 % of the short side, boxes clipped, kept if >= 30 % area survives
    for c in range(NCROP):
        s = int(min(H, W) * rng.uniform(0.60, 0.85))
        x0 = rng.randint(0, W - s); y0 = rng.randint(0, H - s)
        arr = im[y0:y0 + s, x0:x0 + s]
        nb = []
        for x, y, w, h in boxes:
            X0, Y0 = max(x, x0), max(y, y0); X1, Y1 = min(x + w, x0 + s), min(y + h, y0 + s)
            if X1 - X0 > 4 and Y1 - Y0 > 4 and (X1 - X0) * (Y1 - Y0) >= 0.30 * w * h:
                nb.append([X0 - x0, Y0 - y0, X1 - X0, Y1 - Y0])
        name = f"{stem}__v{6 + c}"; write(name, np.ascontiguousarray(arr), nb); v.append(name)
    views[p] = v
all_views = sum(views.values(), [])
print("views", len(all_views))
json.dump(views, open(f"{OUT}/views.json", "w"), indent=1)

def lists(arm, f, train, val):
    d = f"{OUT}/splits/{arm}-f{f}"; os.makedirs(d, exist_ok=True)
    for nm, L in (("train", train), ("val", val)):
        open(f"{d}/{nm}.txt", "w").write("".join(f"{OUT}/images/{n}.jpg\n" for n in L))
    open(f"{d}/data.yaml", "w").write(f"path: {OUT}\ntrain: {d}/train.txt\nval: {d}/val.txt\nnames:\n  0: twin\n")
    return len(train), len(val)

# leaky arm: random 5-fold over views
rng = random.Random(SEED); shuf = all_views[:]; rng.shuffle(shuf)
lk = [shuf[i::5] for i in range(5)]
for f in range(5):
    val = sorted(lk[f]); tr = sorted(set(all_views) - set(val))
    nt, nv = lists("leaky", f, tr, val)
    par_val = {n.split("__")[0] for n in val}; par_tr = {n.split("__")[0] for n in tr}
    print(f"leaky f{f}: train {nt} val {nv}; parents with views on both sides: {len(par_val & par_tr)}/{len(par_val)}")
# clean arm: folds by parent (specimen-series grouping)
for f in range(5):
    vp = cv[str(f)]; val = sorted(sum((views[p] for p in vp), [])); tr = sorted(set(all_views) - set(val))
    nt, nv = lists("clean", f, tr, val)
    print(f"clean f{f}: train {nt} val {nv} ({len(vp)} parents)")
