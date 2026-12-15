"""
train_semseg3.py — boundary-aware 3-class twin localizer (Stage-1b upgrade).

Attacks the measured bottleneck of the binary pipeline: pixel-level twin
localization is strong (pixel F1 ~0.75-0.81) but connected components merge
adjacent lamellae, capping object F1 at ~0.21-0.23 for every method tested.
Here the model learns an explicit inter-lamella BOUNDARY class so instances
separate at inference.

Classes: 0 background, 1 twin interior (eroded instances), 2 boundary
(instance rims + shared walls between adjacent/touching lamellae).
Instance recovery: seeds = connected components of P(interior); marker
watershed over the twin region (interior+boundary) with -P(interior) as
topography.

Same folds, small-data recipe, and CV protocol as train_semseg.py. Ends with
a sweep-style instance evaluation on the val fold -> sweep.json (same schema
as the other eval runs, sorted by object_f1).
"""
import argparse, json
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import segmentation_models_pytorch as smp
import torch
from scipy import ndimage as ndi
from skimage.segmentation import watershed
from torch.utils.data import Dataset, DataLoader

from train_semseg import build_items
from twinseg_eval import evaluate_image, aggregate


def make_target(masks, shape, erode=4, rim=2):
    """3-class target from instance masks (0 bg, 1 interior, 2 boundary)."""
    tgt = np.zeros(shape, np.uint8)
    if not masks:
        return tgt
    union = np.any(np.stack(masks), 0).astype(np.uint8)
    kE = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * erode + 1, 2 * erode + 1))
    kR = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rim + 1, 2 * rim + 1))
    interior = np.zeros(shape, np.uint8)
    dil_sum = np.zeros(shape, np.int16)
    for m in masks:
        m8 = m.astype(np.uint8)
        er = cv2.erode(m8, kE)
        if er.sum() == 0:  # very thin lamella: keep a minimal core
            er = cv2.erode(m8, np.ones((3, 3), np.uint8))
            if er.sum() == 0:
                er = m8
        interior |= er
        dil_sum += cv2.dilate(m8, kR).astype(np.int16)
    touching = (dil_sum >= 2).astype(np.uint8)
    tgt[union > 0] = 2                       # rims default to boundary
    tgt[interior > 0] = 1                    # eroded cores are interior
    tgt[(touching > 0) & (union > 0)] = 2    # shared walls stay boundary
    return tgt


class Twin3Dataset(Dataset):
    """Caches full-image 3-class targets (only 59 images), then crops."""

    def __init__(self, items, crop=512, train=True, samples_per_image=8,
                 contrast_aug=False):
        self.crop, self.train = crop, train
        self.spi = samples_per_image if train else 1
        self.data = []
        for it in items:
            img = cv2.imread(it["image_path"], cv2.IMREAD_COLOR)[:, :, ::-1]
            tgt = make_target(it["masks"], img.shape[:2])
            self.data.append((img, tgt, it))
        self.aug = A.Compose([
            A.RandomCrop(crop, crop),
            A.HorizontalFlip(p=0.5), A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.Affine(scale=(0.8, 1.25), rotate=(-25, 25), p=0.5),
            A.RandomBrightnessContrast(0.25, 0.25, p=0.7),
            A.GaussNoise(p=0.3), A.GaussianBlur(p=0.2),
        ] + ([
            A.CLAHE(clip_limit=(2.0, 6.0), p=0.4),
            A.RandomGamma(gamma_limit=(60, 140), p=0.4),
        ] if contrast_aug else [])) if train else None

    def __len__(self):
        return len(self.data) * self.spi

    def __getitem__(self, idx):
        img, tgt, _ = self.data[idx // self.spi]
        if self.train:
            H, W = img.shape[:2]
            if H < self.crop or W < self.crop:
                ph, pw = max(0, self.crop - H), max(0, self.crop - W)
                img = np.pad(img, ((0, ph), (0, pw), (0, 0)), mode="reflect")
                tgt = np.pad(tgt, ((0, ph), (0, pw)), mode="reflect")
            a = self.aug(image=img, mask=tgt)
            img, tgt = a["image"], a["mask"]
        else:
            H, W = img.shape[:2]
            ph, pw = (32 - H % 32) % 32, (32 - W % 32) % 32
            img = np.pad(img, ((0, ph), (0, pw), (0, 0)), mode="reflect")
            tgt = np.pad(tgt, ((0, ph), (0, pw)), mode="reflect")
        x = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float() / 255.0
        y = torch.from_numpy(np.ascontiguousarray(tgt)).long()
        return x, y


def predict_probs(model, img, device):
    """Full-image softmax probs (3,H,W), padded to /32 then cropped back."""
    H, W = img.shape[:2]
    ph, pw = (32 - H % 32) % 32, (32 - W % 32) % 32
    x = np.pad(img, ((0, ph), (0, pw), (0, 0)), mode="reflect")
    x = torch.from_numpy(np.ascontiguousarray(x)).permute(2, 0, 1).float().unsqueeze(0) / 255.0
    with torch.no_grad():
        p = torch.softmax(model(x.to(device)), dim=1)[0].cpu().numpy()
    return p[:, :H, :W]


def instances_from_probs(probs, seed_thr=0.5, region_thr=0.5,
                         min_seed=60, min_area=300):
    """Marker-watershed instance recovery from 3-class probs."""
    p_int, p_bnd = probs[1], probs[2]
    region = (p_int + p_bnd) >= region_thr
    seeds = p_int >= seed_thr
    seeds = ndi.binary_opening(seeds, np.ones((3, 3)))
    lab, n = ndi.label(seeds)
    if n == 0:
        return [], []
    sizes = ndi.sum(seeds, lab, range(1, n + 1))
    for i, s in enumerate(sizes, 1):
        if s < min_seed:
            lab[lab == i] = 0
    if lab.max() == 0:
        return [], []
    ws = watershed(-p_int, markers=lab, mask=region)
    masks, scores = [], []
    for i in np.unique(ws):
        if i == 0:
            continue
        m = ws == i
        if m.sum() >= min_area:
            masks.append(m)
            scores.append(float(p_int[m].mean()))
    return masks, scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--arch", default="fpn")
    ap.add_argument("--encoder", default="mit_b2")
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--crop", type=int, default=512)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--boundary_weight", type=float, default=3.0)
    ap.add_argument("--contrast_aug", action="store_true")
    args = ap.parse_args()

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    device = "cuda"
    items = build_items(args.data_root)
    val_files = set(json.load(open(Path(args.data_root) / "folds.json"))[str(args.fold)])
    train_items = [it for it in items if it["file_name"] not in val_files]
    val_items = [it for it in items if it["file_name"] in val_files]
    print(f"fold {args.fold}: {len(train_items)} train / {len(val_items)} val images")

    tr = DataLoader(Twin3Dataset(train_items, args.crop, True,
                            contrast_aug=args.contrast_aug),
                    batch_size=args.batch, shuffle=True, num_workers=4,
                    drop_last=True)
    va = DataLoader(Twin3Dataset(val_items, train=False),
                    batch_size=1, num_workers=2)

    model = smp.create_model(args.arch, encoder_name=args.encoder,
                             encoder_weights="imagenet", classes=3).to(device)
    w = torch.tensor([1.0, 1.0, args.boundary_weight]).to(device)
    ce = torch.nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)

    best_miou, bad, hist = 0.0, 0, []
    for ep in range(args.epochs):
        model.train(); tl = 0.0
        for x, y in tr:
            x, y = x.to(device), y.to(device)
            loss = ce(model(x), y)
            opt.zero_grad(); loss.backward(); opt.step()
            tl += loss.item()
        sched.step()
        model.eval()
        inter = np.zeros(3); un = np.zeros(3)
        with torch.no_grad():
            for x, y in va:
                pred = model(x.to(device)).argmax(1).cpu()
                for c in (1, 2):
                    pc, yc = pred == c, y == c
                    inter[c] += (pc & yc).sum().item()
                    un[c] += (pc | yc).sum().item()
        miou = float(np.mean([inter[c] / max(un[c], 1e-8) for c in (1, 2)]))
        hist.append({"epoch": ep, "train_loss": tl / len(tr), "val_miou": miou,
                     "iou_interior": inter[1] / max(un[1], 1e-8),
                     "iou_boundary": inter[2] / max(un[2], 1e-8)})
        print(f"ep {ep:3d} loss {tl/len(tr):.4f} val_miou {miou:.4f} "
              f"(int {hist[-1]['iou_interior']:.3f} bnd {hist[-1]['iou_boundary']:.3f})")
        if miou > best_miou:
            best_miou, bad = miou, 0
            torch.save(model.state_dict(), out / "best.pt")
        else:
            bad += 1
            if bad >= args.patience:
                print("early stop"); break
    json.dump({"best_val_miou": best_miou, "history": hist, "args": vars(args)},
              open(out / "history.json", "w"), indent=1)

    # ------- instance evaluation sweep on the val fold (best checkpoint) ----
    model.load_state_dict(torch.load(out / "best.pt", map_location=device))
    model.eval()
    probs_cache = []
    for it in val_items:
        img = cv2.imread(it["image_path"], cv2.IMREAD_COLOR)[:, :, ::-1]
        probs_cache.append((predict_probs(model, img, device), it["masks"]))

    results = []
    for seed_thr in (0.35, 0.5, 0.65):
        for region_thr in (0.35, 0.5):
            for min_area in (300, 800):
                per_img = []
                for probs, gt in probs_cache:
                    masks, scores = instances_from_probs(
                        probs, seed_thr, region_thr, min_area=min_area)
                    per_img.append(evaluate_image(masks, gt, scores=scores))
                agg = aggregate(per_img)
                results.append({"seed_thr": seed_thr, "region_thr": region_thr,
                                "min_area": min_area,
                                "object_f1": agg["object_f1"],
                                "object_precision": agg["object_precision"],
                                "object_recall": agg["object_recall"],
                                "mean_matched_iou": agg["mean_matched_iou"],
                                "AP50": agg["AP50"],
                                "pixel_f1": agg["pixel_f1"]})
                # incremental write: never lose a finished config
                json.dump(sorted(results, key=lambda r: -r["object_f1"]),
                          open(out / "sweep.json", "w"), indent=1)
                print(f"seed {seed_thr} region {region_thr} area {min_area} "
                      f"-> F1 {agg['object_f1']:.3f} AP50 {agg['AP50']:.3f}")
    print("DONE best object_f1",
          max(r["object_f1"] for r in results) if results else 0.0)


if __name__ == "__main__":
    main()
