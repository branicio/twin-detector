"""
twin_core.py - self-contained inference core of the nanotwin quantification tool.

Everything the tutorial needs lives in this single file:

  * model construction and weight loading: feature pyramid network (FPN) decoder on a
    MiT-B4 (SegFormer) encoder, three output classes (background, twin interior,
    twin boundary)
  * full-field softmax prediction; images larger than 1024 px on a side are predicted
    through overlapping 1024 px tiles blended with a Hann window
  * orientation-guided anisotropic smoothing of P(interior) via the structure tensor
  * marker-controlled watershed instance separation
  * optional collinear fragment merge (off by default)
  * per-lamella and per-image materials metrics: projected twin area fraction,
    lamella thickness, spacing, dominant orientation

The functions are copied without numerical change from the research scripts in
research_code/ (train_semseg3.py, eval_oriented_ws.py, metrics_materials.py,
metrics_merge.py), so that outputs reproduce those reported in the manuscript.

Dependencies: numpy, scipy, scikit-image, opencv-python-headless, torch,
segmentation-models-pytorch (which brings timm and torchvision).
"""
import glob
import os
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy import ndimage as ndi
from skimage.segmentation import watershed

ENCODER = "mit_b4"
ARCH = "fpn"
N_CLASSES = 3
N_FOLDS = 5

# Operating configurations reported in the manuscript (Section 2.3).
#   benchmark : the standardized configuration used for every object-level score
#               (Tables 3 and 5): seed threshold 0.65 on P(interior), orientation-guided
#               smoothing on, boundary barrier weight w = 0, minimum area 800 px.
#   metrics   : the adjacent setting used for the materials-metrics agreement study
#               (Tables 2 and 4): identical except boundary barrier weight w = 1.
CONFIGS = {
    "benchmark": dict(seed_thr=0.65, region_thr=0.5, boundary_topo=0.0,
                      min_area=800, oriented=True),
    "metrics":   dict(seed_thr=0.65, region_thr=0.5, boundary_topo=1.0,
                      min_area=800, oriented=True),
}

# Collinear fragment merge (optional, Section 2.3): fragments of one lamella that share
# orientation within 35 degrees and sit within three eighths of a lamella thickness of
# the same across-lamella position are joined.
MERGE_DEFAULTS = dict(angle_tol_deg=35.0, perp_alpha=0.375)


# ----------------------------------------------------------------------------- models
def pick_device(requested="auto"):
    """auto: CUDA if available, else CPU. The Apple "mps" backend is accepted for
    completeness only: in our tests (PyTorch 2.2.2, Intel iMac) it returned probability
    maps that differed grossly from the CPU result, so the tool refuses it unless the
    environment variable TWIN_ALLOW_MPS=1 is set."""
    if requested == "mps" and os.environ.get("TWIN_ALLOW_MPS") != "1":
        raise SystemExit("--device mps is not validated (it produced incorrect results in "
                         "our tests); use cpu or cuda, or set TWIN_ALLOW_MPS=1 to override")
    if requested != "auto":
        return torch.device(requested)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_model():
    import segmentation_models_pytorch as smp
    return smp.create_model(ARCH, encoder_name=ENCODER, encoder_weights=None,
                            classes=N_CLASSES)


def load_model(weights_path, device):
    """Load one fold model from a state-dict .pt file.

    The shipped weights are stored in half precision (float16) to halve the package
    size; they are cast back to float32 here, so all arithmetic runs in float32.
    """
    model = build_model().to(device)
    sd = torch.load(str(weights_path), map_location=device)
    if isinstance(sd, dict) and "model" in sd:
        sd = sd["model"]
    elif isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    sd = {k: (v.float() if torch.is_tensor(v) and v.is_floating_point() else v)
          for k, v in sd.items()}
    model.load_state_dict(sd)
    model.eval()
    return model


def find_weights(models_dir, folds="all"):
    """Return the sorted list of fold weight files in models_dir.

    folds="all" requires all N_FOLDS models, so that an incomplete models folder
    stops the tool instead of silently averaging fewer models."""
    paths = sorted(glob.glob(os.path.join(models_dir, "t3d-v2-f*.pt")))
    if not paths:
        raise FileNotFoundError(f"no t3d-v2-f*.pt files found in {models_dir}")
    found = {int(Path(p).stem.split("-f")[-1]): p for p in paths}
    wanted = (range(N_FOLDS) if folds == "all"
              else sorted({int(f) for f in str(folds).split(",")}))
    missing = [f"t3d-v2-f{k}.pt" for k in wanted if k not in found]
    if missing:
        raise FileNotFoundError(
            f"missing from {models_dir}: {', '.join(missing)}. All five files "
            "t3d-v2-f0.pt to t3d-v2-f4.pt are required; they are attached to the "
            "release v1.0.0 at https://github.com/branicio/twin-detector/releases "
            "(README.md and Tutorial, Section 2).")
    return [found[k] for k in wanted]


# ------------------------------------------------------------------------- prediction
def predict_probs(model, img, device):
    """Full-image softmax probabilities (3,H,W); the image is reflect-padded to a
    multiple of 32 px and the prediction cropped back."""
    H, W = img.shape[:2]
    ph, pw = (32 - H % 32) % 32, (32 - W % 32) % 32
    x = np.pad(img, ((0, ph), (0, pw), (0, 0)), mode="reflect")
    x = torch.from_numpy(np.ascontiguousarray(x)).permute(2, 0, 1).float().unsqueeze(0) / 255.0
    with torch.no_grad():
        p = torch.softmax(model(x.to(device)), dim=1)[0].cpu().numpy()
    return p[:, :H, :W]


def hann2d(h, w):
    wy = np.hanning(max(h, 2)); wx = np.hanning(max(w, 2))
    return np.clip(np.outer(wy, wx), 0.05, None).astype(np.float32)


def predict_probs_tiled(model, img, device, scale=1.0, tile=1024, overlap=256):
    """Softmax probabilities on the original grid. Images that fit inside one tile
    are predicted in a single pass (native resolution, no tiling); larger images are
    predicted through overlapping Hann-blended tiles."""
    H, W = img.shape[:2]
    if scale != 1.0:
        img = cv2.resize(img, (int(round(W * scale)), int(round(H * scale))),
                         interpolation=cv2.INTER_CUBIC)
    h, w = img.shape[:2]
    if h <= tile and w <= tile:
        probs = predict_probs(model, img, device)
    else:
        step = tile - overlap

        def grid(n):
            if n <= tile:
                return [0]
            xs = list(range(0, n - tile + 1, step))
            if xs[-1] != n - tile:
                xs.append(n - tile)
            return xs

        probs = np.zeros((3, h, w), np.float32)
        wsum = np.zeros((h, w), np.float32) + 1e-8
        for y in grid(h):
            for x in grid(w):
                patch = img[y:y + tile, x:x + tile]
                p = predict_probs(model, patch, device)
                win = hann2d(patch.shape[0], patch.shape[1])
                probs[:, y:y + patch.shape[0], x:x + patch.shape[1]] += p * win
                wsum[y:y + patch.shape[0], x:x + patch.shape[1]] += win
        probs /= wsum
    if scale != 1.0:
        probs = np.stack([cv2.resize(probs[c], (W, H),
                                     interpolation=cv2.INTER_LINEAR)
                          for c in range(3)])
    return probs


def ensemble_probs(models, img, device):
    """Average of the softmax maps of several fold models."""
    acc = None
    for m in models:
        p = predict_probs_tiled(m, img, device, scale=1.0)
        acc = p if acc is None else acc + p
    return acc / len(models)


# ------------------------------------------------------------- orientation smoothing
def aniso_kernel(size, sigma_along, sigma_across, angle):
    r = size // 2
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1].astype(np.float32)
    ca, sa = np.cos(angle), np.sin(angle)
    u = ca * xx + sa * yy          # along lamella
    v = -sa * xx + ca * yy         # across lamella
    k = np.exp(-(u ** 2 / (2 * sigma_along ** 2) +
                 v ** 2 / (2 * sigma_across ** 2)))
    return k / k.sum()


def oriented_smooth(p, sigma_along=8.0, sigma_across=1.5, K=12,
                    tensor_sigma=6.0):
    """Anisotropic smoothing of p along the local lamella direction. The direction
    is perpendicular to the structure-tensor gradient orientation."""
    gx = cv2.Sobel(p, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(p, cv2.CV_32F, 0, 1, ksize=3)
    jxx = cv2.GaussianBlur(gx * gx, (0, 0), tensor_sigma)
    jyy = cv2.GaussianBlur(gy * gy, (0, 0), tensor_sigma)
    jxy = cv2.GaussianBlur(gx * gy, (0, 0), tensor_sigma)
    theta = 0.5 * np.arctan2(2 * jxy, jxx - jyy)      # gradient orientation
    lam = (theta + np.pi / 2) % np.pi                 # lamella direction
    size = (int(sigma_along * 6) | 1)
    angles = np.linspace(0, np.pi, K, endpoint=False)
    resp = np.stack([cv2.filter2D(p, cv2.CV_32F,
                                  aniso_kernel(size, sigma_along,
                                               sigma_across, a))
                     for a in angles])
    binidx = np.round(lam / np.pi * K).astype(int) % K
    return np.take_along_axis(resp, binidx[None], 0)[0]


# ------------------------------------------------------------------------ watershed
def instances_v2(probs, seed_src, seed_thr, region_thr, boundary_topo,
                 min_seed=60, min_area=300):
    """Marker-controlled watershed. seed_src is P(interior), raw or
    orientation-smoothed; boundary_topo adds w * P(boundary) walls to the relief."""
    p_int, p_bnd = probs[1], probs[2]
    region = (p_int + p_bnd) >= region_thr
    seeds = ndi.binary_opening(seed_src >= seed_thr, np.ones((3, 3)))
    lab, n = ndi.label(seeds)
    if n == 0:
        return [], []
    sizes = ndi.sum(seeds, lab, range(1, n + 1))
    for i, s in enumerate(sizes, 1):
        if s < min_seed:
            lab[lab == i] = 0
    if lab.max() == 0:
        return [], []
    topo = boundary_topo * p_bnd - seed_src
    ws = watershed(topo, markers=lab, mask=region)
    masks, scores = [], []
    for i in np.unique(ws):
        if i == 0:
            continue
        m = ws == i
        if m.sum() >= min_area:
            masks.append(m)
            scores.append(float(p_int[m].mean()))
    return masks, scores


def segment(probs, cfg):
    """Probability maps -> list of boolean instance masks and confidences."""
    seed_src = oriented_smooth(probs[1]) if cfg["oriented"] else probs[1]
    return instances_v2(probs, seed_src, cfg["seed_thr"], cfg["region_thr"],
                        cfg["boundary_topo"], min_area=cfg["min_area"])


# ---------------------------------------------------------------- materials metrics
def region_metrics(m):
    """Per-instance metrics from a boolean mask.
    thickness = 8/3 * mean distance-to-edge over the ridge (pixels at least half as far
    from the edge as the deepest one), which equals the width of a straight-sided
    column; orientation from the second moments; length = 4 * sqrt(major eigenvalue)
    (regionprops convention)."""
    ys, xs = np.nonzero(m)
    area = float(xs.size)
    if area < 2:
        return None
    cx, cy = xs.mean(), ys.mean()
    x = xs - cx; y = ys - cy
    mu20 = (x * x).mean(); mu02 = (y * y).mean(); mu11 = (x * y).mean()
    tr = mu20 + mu02; det = mu20 * mu02 - mu11 * mu11
    disc = max(tr * tr / 4 - det, 0.0) ** 0.5
    l1 = tr / 2 + disc; l2 = max(tr / 2 - disc, 0.0)
    major = 4.0 * l1 ** 0.5
    minor = 4.0 * l2 ** 0.5
    theta = 0.5 * np.arctan2(2 * mu11, mu20 - mu02)   # radians, lamella long axis
    elong = float(major / max(minor, 1e-6))
    edt = ndi.distance_transform_edt(m)
    vals = edt[m]
    ridge = vals >= 0.5 * vals.max()
    # A straight-sided column of width w has distance-to-edge values spread evenly from 0 to
    # w/2; their mean over the ridge (values of at least half the maximum) is 3w/8, so the
    # ridge mean is multiplied by 8/3 to return the width measured across the column.
    thickness = (8.0 / 3.0) * float(vals[ridge].mean()) if ridge.any() else 2.0 * float(vals.max())
    return dict(area=area, cx=float(cx), cy=float(cy), theta=float(theta),
                length=float(major), minor=float(minor), elong=elong,
                thickness=thickness)


def image_metrics(masks, shape):
    """Aggregate per-image materials metrics from a list of instance masks."""
    recs = [r for r in (region_metrics(m) for m in masks) if r is not None]
    H, W = shape
    if not recs:
        return dict(n=0, area_fraction=0.0, mean_thickness=float("nan"),
                    median_thickness=float("nan"), mean_spacing=float("nan"),
                    orientation=float("nan"), thicknesses=[])
    union = np.zeros(shape, bool)
    for m in masks:
        union |= m
    area_fraction = float(union.sum()) / float(H * W)
    thick = np.array([r["thickness"] for r in recs])
    w = np.array([r["area"] for r in recs])
    th = np.array([r["theta"] for r in recs])
    C = (w * np.cos(2 * th)).sum(); S = (w * np.sin(2 * th)).sum()
    orient = 0.5 * np.arctan2(S, C)
    ax = np.array([-np.sin(orient), np.cos(orient)])   # perpendicular to lamellae
    proj = np.sort(np.array([r["cx"] * ax[0] + r["cy"] * ax[1] for r in recs]))
    gaps = np.diff(proj)
    gaps = gaps[gaps > 1.0]
    mean_spacing = float(np.median(gaps)) if gaps.size else float("nan")
    return dict(n=len(recs), area_fraction=area_fraction,
                mean_thickness=float(thick.mean()),
                median_thickness=float(np.median(thick)),
                mean_spacing=mean_spacing, orientation=float(orient),
                thicknesses=[float(t) for t in thick])


def circ_deg_err(a, b):
    d = np.degrees(a - b)
    return float(abs((d + 90) % 180 - 90))   # lamellae are undirected (mod 180)


# ------------------------------------------------------------------ fragment merge
def merge_masks(masks, angle_tol_deg=MERGE_DEFAULTS["angle_tol_deg"],
                perp_alpha=MERGE_DEFAULTS["perp_alpha"]):
    """Union-find merge of same-orientation, perpendicularly aligned fragments."""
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
            th = ri["theta"]
            vx, vy = -np.sin(th), np.cos(th)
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


# ------------------------------------------------------------------------ utilities
def read_image_rgb(path):
    """Read any image as 3-channel RGB uint8 (grayscale micrographs are replicated
    to three channels, which is how the models were trained)."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f"cannot read image {path}")
    return img[:, :, ::-1]


def colorize(labels, n, seed=0):
    rng = np.random.default_rng(seed)
    lut = np.zeros((n + 1, 3), np.uint8)
    lut[1:] = rng.integers(60, 255, size=(n, 3), dtype=np.uint8)
    return lut[labels]


def overlay(img_rgb, labels, n, alpha=0.5, contours=True):
    """Pseudocolor blend of the label map on the micrograph (returns BGR for cv2)."""
    gray = cv2.cvtColor(np.ascontiguousarray(img_rgb.astype(np.uint8)), cv2.COLOR_RGB2BGR)
    ov = colorize(labels, n)[:, :, ::-1]
    blend = np.where(labels[..., None] > 0,
                     ((1 - alpha) * gray + alpha * ov).astype(np.uint8), gray)
    if contours and n:
        edges = np.zeros(labels.shape, np.uint8)
        for i in range(1, n + 1):
            cs, _ = cv2.findContours((labels == i).astype(np.uint8),
                                     cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(edges, cs, -1, 1, 1)
        blend[edges > 0] = (255, 255, 255)
    return blend
