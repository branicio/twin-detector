"""
train_semseg.py — train the Stage-1b twin-region localizer.

Binary semantic segmentation (twinned column vs background) with
segmentation-models-pytorch. Small-data recipe: ImageNet-pretrained encoder,
512x512 random crops from full images, heavy geometric+photometric
augmentation, Dice+BCE loss, AdamW, cosine schedule, early stopping.

Supports k-fold cross-validation over IMAGES (--fold i --n_folds k) so the
paper can report mean±std across folds instead of a single 7-image test set.

Usage:
  python train_semseg.py --data_root <coco_root> --out runs/semseg_f0 \
      --fold 0 --n_folds 5 --arch fpn --encoder mit_b2 --epochs 120
"""
import argparse, json, random
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import segmentation_models_pytorch as smp
import torch
from torch.utils.data import Dataset, DataLoader

from twinseg_pipeline import load_coco_split


def build_items(data_root):
    """Combine train+valid+test splits into one image pool for k-fold CV."""
    root = Path(data_root)
    if (root / "annotations.json").exists():
        # flat leakage-free layout: annotations.json + images/
        return load_coco_split(root / "annotations.json", root / "images")
    items = []
    for split in ["train", "valid", "test"]:
        cj = Path(data_root) / split / "_annotations.coco.json"
        if cj.exists():
            items += load_coco_split(cj, Path(data_root) / split)
    # deduplicate by file_name (Roboflow re-exports can repeat)
    seen, out = set(), []
    for it in items:
        if it["file_name"] not in seen:
            seen.add(it["file_name"]); out.append(it)
    return out


class TwinSemsegDataset(Dataset):
    def __init__(self, items, crop=512, train=True, samples_per_image=8):
        self.items, self.crop, self.train = items, crop, train
        self.spi = samples_per_image if train else 1
        self.aug = A.Compose([
            A.RandomCrop(crop, crop),
            A.HorizontalFlip(p=0.5), A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.Affine(scale=(0.8, 1.25), rotate=(-25, 25), p=0.5),
            A.RandomBrightnessContrast(0.25, 0.25, p=0.7),
            A.GaussNoise(p=0.3), A.GaussianBlur(p=0.2),
            A.ElasticTransform(alpha=40, sigma=8, p=0.2),
        ]) if train else None

    def __len__(self):
        return len(self.items) * self.spi

    def __getitem__(self, idx):
        it = self.items[idx // self.spi]
        img = cv2.imread(it["image_path"], cv2.IMREAD_COLOR)[:, :, ::-1]
        mask = (np.any(np.stack(it["masks"]), 0) if it["masks"]
                else np.zeros(img.shape[:2], bool)).astype(np.uint8)
        if self.train:
            # pad if smaller than crop
            H, W = img.shape[:2]
            if H < self.crop or W < self.crop:
                ph, pw = max(0, self.crop - H), max(0, self.crop - W)
                img = np.pad(img, ((0, ph), (0, pw), (0, 0)), mode="reflect")
                mask = np.pad(mask, ((0, ph), (0, pw)), mode="reflect")
            a = self.aug(image=img, mask=mask)
            img, mask = a["image"], a["mask"]
        else:
            # full image, padded to /32
            H, W = img.shape[:2]
            ph, pw = (32 - H % 32) % 32, (32 - W % 32) % 32
            img = np.pad(img, ((0, ph), (0, pw), (0, 0)), mode="reflect")
            mask = np.pad(mask, ((0, ph), (0, pw)), mode="reflect")
        x = torch.from_numpy(img.copy()).permute(2, 0, 1).float() / 255.0
        y = torch.from_numpy(mask.copy()).float().unsqueeze(0)
        return x, y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--n_folds", type=int, default=5)
    ap.add_argument("--arch", default="fpn")
    ap.add_argument("--encoder", default="mit_b2")
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--crop", type=int, default=512)
    ap.add_argument("--patience", type=int, default=20)
    args = ap.parse_args()

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    device = "cuda"
    items = build_items(args.data_root)
    folds_file = Path(args.data_root) / "folds.json"
    if folds_file.exists():
        # parent-level folds from prep_dataset.py (leakage-free)
        val_files = set(json.load(open(folds_file))[str(args.fold)])
        train_items = [it for it in items if it["file_name"] not in val_files]
        val_items = [it for it in items if it["file_name"] in val_files]
    else:
        rng = random.Random(42)
        order = sorted(range(len(items)), key=lambda i: items[i]["file_name"])
        rng.shuffle(order)
        folds = [order[i::args.n_folds] for i in range(args.n_folds)]
        val_idx = set(folds[args.fold])
        train_items = [items[i] for i in order if i not in val_idx]
        val_items = [items[i] for i in val_idx]
    print(f"fold {args.fold}/{args.n_folds}: {len(train_items)} train / "
          f"{len(val_items)} val images")
    json.dump({"val_files": [it["file_name"] for it in val_items]},
              open(out / "fold_split.json", "w"), indent=1)

    tr = DataLoader(TwinSemsegDataset(train_items, args.crop, True),
                    batch_size=args.batch, shuffle=True, num_workers=4,
                    drop_last=True)
    va = DataLoader(TwinSemsegDataset(val_items, train=False),
                    batch_size=1, num_workers=2)

    model = smp.create_model(args.arch, encoder_name=args.encoder,
                             encoder_weights="imagenet", classes=1).to(device)
    dice = smp.losses.DiceLoss(mode="binary")
    bce = torch.nn.BCEWithLogitsLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)

    best_iou, bad = 0.0, 0
    hist = []
    for ep in range(args.epochs):
        model.train(); tl = 0.0
        for x, y in tr:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = 0.5 * dice(logits, y) + 0.5 * bce(logits, y)
            opt.zero_grad(); loss.backward(); opt.step()
            tl += loss.item()
        sched.step()
        model.eval(); inter = un = 0.0
        with torch.no_grad():
            for x, y in va:
                p = (torch.sigmoid(model(x.to(device))) > 0.5).float().cpu()
                inter += (p * y).sum().item()
                un += ((p + y) >= 1).sum().item()
        viou = inter / max(un, 1e-8)
        hist.append({"epoch": ep, "train_loss": tl / len(tr), "val_iou": viou})
        print(f"ep {ep:3d} loss {tl/len(tr):.4f} val_iou {viou:.4f}")
        if viou > best_iou:
            best_iou, bad = viou, 0
            torch.save(model.state_dict(), out / "best.pt")
        else:
            bad += 1
            if bad >= args.patience:
                print("early stop"); break
    json.dump({"best_val_iou": best_iou, "history": hist,
               "args": vars(args)}, open(out / "history.json", "w"), indent=1)
    print("BEST_VAL_IOU", best_iou)


if __name__ == "__main__":
    main()
