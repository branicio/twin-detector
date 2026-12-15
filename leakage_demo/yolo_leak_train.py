#!/usr/bin/env python3
"""Train + evaluate one arm/fold of the YOLO leakage benchmark. Usage: arm fold [model]"""
import json, os, sys, torch
from ultralytics import YOLO
ROOT = os.getcwd()
arm, fold = sys.argv[1], int(sys.argv[2]); wts = sys.argv[3] if len(sys.argv) > 3 else f"{ROOT}/weights/yolo12m.pt"
epochs = int(os.environ.get("EPOCHS", "100"))
split = f"{ROOT}/data/yolo-leak/splits/{arm}-f{fold}"
out = f"{ROOT}/runs/yolo-leak"; name = f"{arm}-f{fold}"
os.chdir(f"{ROOT}/weights")   # folder of the pretrained weights
print("device", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu", "weights", wts, flush=True)
m = YOLO(wts)
m.train(data=f"{split}/data.yaml", epochs=epochs, imgsz=640, batch=16, seed=0, deterministic=True,
        patience=30, project=out, name=name, exist_ok=True, plots=False, verbose=False,
        workers=4, device=0 if torch.cuda.is_available() else "cpu")
best = YOLO(f"{out}/{name}/weights/best.pt")
r = best.val(data=f"{split}/data.yaml", imgsz=640, batch=16, plots=False, project=out, name=f"{name}-val", exist_ok=True,
             device=0 if torch.cuda.is_available() else "cpu")
res = {"arm": arm, "fold": fold, "weights": os.path.basename(wts), "epochs": epochs,
       "map50": float(r.box.map50), "map50_95": float(r.box.map), "precision": float(r.box.mp), "recall": float(r.box.mr)}
json.dump(res, open(f"{out}/{name}/result.json", "w"), indent=1)
print("RESULT", json.dumps(res), flush=True)
