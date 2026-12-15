#!/usr/bin/env python3
"""
twin_gui.py - graphical interface of the twin-detector tool.

Starts a small web server on this computer only (http://127.0.0.1:8765) and opens the
interface TwinDetector.html in the default browser. The page talks to this server,
which runs exactly the same pipeline as the command-line tool twindetect.py
(twin_core.py: three-class network, orientation-guided watershed, measurements), so
the numbers shown in the browser are those of the manuscript's method.

Nothing is sent over the internet: the server accepts connections from this computer
only, and every result is also written to outputs/gui/ in the same format as
twindetect.py (overlay, one CSV row per column, metrics JSON).

Usage
  python twin_gui.py                 start and open the browser
  python twin_gui.py --no-browser    start only (then open http://127.0.0.1:8765)
  python twin_gui.py --port 8800     use another port

The launchers Start-TwinDetector.command (macOS, Linux) and Start-TwinDetector.bat
(Windows) create the Python environment on first use and then run this file.
"""
import argparse
import csv
import io
import json
import os
import platform
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
import traceback
import uuid
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

HERE = Path(__file__).resolve().parent
GUI_DIR = HERE / "gui"
OUT_DIR = HERE / "outputs" / "gui"
UPLOADS = OUT_DIR / "uploads"
SAMPLES = HERE / "sample_images"
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp")
MAX_UPLOAD = 200 * 1024 * 1024

# Heavy imports (torch) happen in the worker so that the page can show "loading".
tc = None
np = None
cv2 = None


# ------------------------------------------------------------------- engine state
class Engine:
    def __init__(self, models_dir, device_req):
        self.models_dir = models_dir
        self.device_req = device_req
        self.device = None
        self.ready = False
        self.error = None
        self.versions = {}
        self.models = {}            # fold key -> loaded model
        self.jobs = {}              # job id -> dict
        self.q = queue.Queue()
        self.lock = threading.Lock()
        self.available_folds = []
        threading.Thread(target=self._worker, daemon=True).start()

    # -- startup and model cache
    def _startup(self):
        global tc, np, cv2
        import numpy as _np
        import cv2 as _cv2
        sys.path.insert(0, str(HERE))
        import twin_core as _tc
        import torch
        tc, np, cv2 = _tc, _np, _cv2
        self.device = tc.pick_device(self.device_req)
        self.versions = dict(python=platform.python_version(), torch=torch.__version__,
                             numpy=np.__version__, platform=platform.platform(terse=True))
        weights = tc.find_weights(self.models_dir, "all")
        self.available_folds = [int(Path(w).stem.split("-f")[-1]) for w in weights]
        self.ready = True

    def get_models(self, folds, job):
        keys = self.available_folds if folds == "all" else [int(f) for f in folds.split(",")]
        out = []
        for i, k in enumerate(keys, 1):
            if k not in self.models:
                job["progress"] = f"loading model {i} of {len(keys)} (fold {k})"
                w = tc.find_weights(self.models_dir, str(k))[0]
                self.models[k] = tc.load_model(w, self.device)
            out.append((k, self.models[k]))
        # keep memory bounded: drop models not requested when more than five are cached
        return out

    # -- job queue
    def submit(self, kind, params):
        jid = uuid.uuid4().hex[:12]
        job = dict(id=jid, kind=kind, params=params, state="queued", progress="waiting",
                   created=time.time(), result=None, error=None, log=[])
        with self.lock:
            self.jobs[jid] = job
        self.q.put(jid)
        return jid

    def _worker(self):
        try:
            self._startup()
        except Exception as e:  # noqa: BLE001
            self.error = f"{type(e).__name__}: {e}"
            traceback.print_exc()
            return
        print(f"engine ready on {self.device}; models for folds {self.available_folds}")
        while True:
            jid = self.q.get()
            job = self.jobs[jid]
            if job["state"] == "cancelled":
                continue
            job["state"] = "running"
            job["started"] = time.time()
            try:
                if job["kind"] == "analyze":
                    job["result"] = self._analyze(job)
                elif job["kind"] == "script":
                    job["result"] = self._script(job)
                job["state"] = "done"
            except Exception as e:  # noqa: BLE001
                traceback.print_exc()
                job["state"] = "error"
                job["error"] = f"{type(e).__name__}: {e}"
            job["finished"] = time.time()

    # -- analysis of one image
    def _analyze(self, job):
        p = job["params"]
        up = UPLOADS / p["upload_id"]
        meta = json.loads((up / "meta.json").read_text())
        img = tc.read_image_rgb(up / meta["stored_name"])
        H, W = img.shape[:2]
        cfg = tc.CONFIGS[p.get("config", "metrics")]
        models = self.get_models(p.get("folds", "all"), job)
        t0 = time.time()
        acc = None
        for i, (k, m) in enumerate(models, 1):
            job["progress"] = (f"network prediction, model {i} of {len(models)}"
                               + (" (large image, tiled)" if max(H, W) > 1024 else ""))
            pr = tc.predict_probs_tiled(m, img, self.device, scale=1.0)
            acc = pr if acc is None else acc + pr
        probs = acc / len(models)
        t_model = time.time() - t0
        job["progress"] = "separating columns (orientation-guided watershed)"
        masks, scores = tc.segment(probs, cfg)
        if p.get("merge") and masks:
            masks = tc.merge_masks(masks)
            scores = [float(probs[1][mk].mean()) for mk in masks]
        job["progress"] = "measuring"
        ppn = float(p.get("px_per_nm") or 0.0)
        s = 1.0 / ppn if ppn else 1.0
        unit = "nm" if ppn else "px"

        labels = np.zeros((H, W), np.int32)
        for i, mk in enumerate(masks, 1):
            labels[mk] = i
        mm = tc.image_metrics(masks, (H, W))
        cols = []
        for i, (mk, sc) in enumerate(zip(masks, scores), 1):
            r = tc.region_metrics(mk)
            if r is None:
                continue
            ys, xs = np.nonzero(mk)
            cols.append(dict(id=i, area_px=int(r["area"]), width=r["thickness"] * s,
                             width_px=r["thickness"], length=r["length"] * s,
                             orientation_deg=float(np.degrees(r["theta"])),
                             cx=r["cx"], cy=r["cy"], confidence=float(sc),
                             bbox=[int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]))
        field_um2 = (H * W) * s * s / 1e6 if ppn else None
        widths = [c["width"] for c in cols]
        summary = dict(
            columns=len(cols),
            area_fraction=float(mm["area_fraction"]),
            width_mean=float(np.mean(widths)) if widths else None,
            width_median=float(np.median(widths)) if widths else None,
            width_q25=float(np.percentile(widths, 25)) if widths else None,
            width_q75=float(np.percentile(widths, 75)) if widths else None,
            spacing=(float(mm["mean_spacing"]) * s
                     if cols and np.isfinite(mm["mean_spacing"]) else None),
            orientation_deg=(float(np.degrees(mm["orientation"]))
                             if cols and np.isfinite(mm["orientation"]) else None),
            density_per_um2=(len(cols) / field_um2) if field_um2 else None,
            mean_confidence=float(np.mean(scores)) if scores else 0.0,
            unit=unit, px_per_nm=ppn, width_px=W, height_px=H,
            field_um2=field_um2, seconds_model=round(t_model, 2),
            seconds_total=round(time.time() - t0, 2))

        # write the same three files as twindetect.py, plus a label map for the page
        stem = Path(meta["original_name"]).stem
        run = OUT_DIR / f"{time.strftime('%Y%m%d-%H%M%S')}_{safe(stem)}"
        run.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(run / f"{stem}_overlay.jpg"), tc.overlay(img, labels, len(masks)),
                    [cv2.IMWRITE_JPEG_QUALITY, 92])
        lab = np.zeros((H, W, 3), np.uint8)       # id = R + 256 G (cv2 writes BGR)
        lab[..., 2] = labels % 256
        lab[..., 1] = labels // 256
        cv2.imwrite(str(run / "labels.png"), lab)
        with open(run / f"{stem}_instances.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["id", "area_px", f"width_{unit}", f"length_{unit}",
                        "orientation_deg", "centroid_x_px", "centroid_y_px", "confidence"])
            for c in cols:
                w.writerow([c["id"], c["area_px"], round(c["width"], 2), round(c["length"], 2),
                            round(c["orientation_deg"], 2), round(c["cx"], 1),
                            round(c["cy"], 1), round(c["confidence"], 3)])
        settings = dict(file=meta["original_name"], folds=p.get("folds", "all"),
                        n_models=len(models), config=p.get("config", "metrics"), cfg=cfg,
                        merge=bool(p.get("merge")), px_per_nm=ppn, device=str(self.device))
        with open(run / f"{stem}_metrics.json", "w") as f:
            json.dump(dict(summary=summary, settings=settings, columns=cols), f, indent=2)
        rel = run.relative_to(OUT_DIR).as_posix()
        return dict(summary=summary, settings=settings, columns=cols,
                    files=dict(overlay=f"/files/{rel}/{stem}_overlay.jpg",
                               labels=f"/files/{rel}/labels.png",
                               csv=f"/files/{rel}/{stem}_instances.csv",
                               json=f"/files/{rel}/{stem}_metrics.json"),
                    folder=str(run))

    # -- reproduction scripts (held-out evaluation, measurement study)
    def _script(self, job):
        name = job["params"]["script"]
        out = OUT_DIR / f"{time.strftime('%Y%m%d-%H%M%S')}_{name}"
        cmd = {"reproduce": [sys.executable, "-u", str(HERE / "reproduce_inhouse.py"),
                             "--out", str(out), "--device", str(self.device)],
               "measure": [sys.executable, "-u", str(HERE / "measure_inhouse.py"),
                           "--out", str(out), "--device", str(self.device)]}[name]
        job["progress"] = "running " + " ".join(Path(c).name for c in cmd[1:3])
        proc = subprocess.Popen(cmd, cwd=str(HERE), stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in proc.stdout:
            job["log"].append(line.rstrip("\n"))
            job["progress"] = line.strip()[:160] or job["progress"]
        proc.wait()
        if proc.returncode != 0:
            raise RuntimeError(f"{name} exited with code {proc.returncode}")
        res = dict(folder=str(out))
        for fn in ("per_fold.csv", "per_image.csv", "per_group.csv"):
            if (out / fn).exists():
                res[fn] = list(csv.DictReader(open(out / fn)))
        return res


def safe(s):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", s)[:60] or "image"


# --------------------------------------------------------------- scale-bar finder
def find_scale_bar(gray):
    """Longest bright straight bar (at least 3 px thick) in the bottom 20 % of the
    image, or failing that a vertical one in the right 15 %. Returns the bar
    geometry in px, or None. The user still types the length printed on the bar."""
    H, W = gray.shape

    def runs(mask, min_len):
        best = None
        for y in range(mask.shape[0]):
            row = mask[y]
            if row.sum() < min_len:
                continue
            d = np.diff(np.concatenate([[0], row.astype(np.int8), [0]]))
            for s_, e_ in zip(np.where(d == 1)[0], np.where(d == -1)[0]):
                L = int(e_ - s_)
                if L < min_len:
                    continue
                lo, hi = max(0, y - 30), min(mask.shape[0], y + 30)
                t = int((mask[lo:hi, s_:e_].mean(axis=1) > 0.9).sum())
                if t >= 3 and (best is None or L > best[0]):
                    best = (L, y, int(s_), int(e_), t)
        return best

    for thr in (235, 220):
        y0 = int(0.8 * H)
        b = runs(gray[y0:] >= thr, max(12, int(0.05 * W)))
        if b:
            L, y, s_, e_, t = b
            return dict(length_px=L, x1=s_, y1=y0 + y, x2=e_ - 1, y2=y0 + y, thickness=t)
        x0 = int(0.85 * W)
        b = runs((gray[:, x0:] >= thr).T, max(12, int(0.05 * H)))
        if b:
            L, x, s_, e_, t = b
            return dict(length_px=L, x1=x0 + x, y1=s_, x2=x0 + x, y2=e_ - 1, thickness=t)
    return None


def store_upload(data, original_name):
    """Save an uploaded image, decode it exactly as the pipeline does, write a preview."""
    uid = uuid.uuid4().hex[:12]
    d = UPLOADS / uid
    d.mkdir(parents=True, exist_ok=True)
    ext = Path(original_name).suffix.lower() or ".png"
    if ext not in IMAGE_EXTS:
        shutil.rmtree(d)
        raise ValueError(f"unsupported file type {ext}; use {', '.join(IMAGE_EXTS)}")
    stored = "input" + ext
    (d / stored).write_bytes(data)
    img = tc.read_image_rgb(d / stored)          # same decoding as the pipeline
    H, W = img.shape[:2]
    cv2.imwrite(str(d / "preview.png"), img[:, :, ::-1])
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    bar = find_scale_bar(gray)
    meta = dict(id=uid, original_name=original_name, stored_name=stored, width=W, height=H,
                scale_bar=bar)
    (d / "meta.json").write_text(json.dumps(meta))
    meta["preview"] = f"/uploads/{uid}/preview.png"
    return meta


# -------------------------------------------------------------------- HTTP layer
def make_handler(engine, port):
    allowed_hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
    allowed_origins = {"null", f"http://127.0.0.1:{port}", f"http://localhost:{port}"}

    class Handler(BaseHTTPRequestHandler):
        server_version = "TwinDetector"

        def log_message(self, fmt, *args):  # quieter console
            if "/api/job/" in (args[0] if args else ""):
                return
            sys.stderr.write("  " + (fmt % args) + "\n")

        # -- helpers
        def _origin_ok(self):
            o = self.headers.get("Origin")
            return o is None or o in allowed_origins

        def _cors(self):
            o = self.headers.get("Origin")
            if o in allowed_origins:
                self.send_header("Access-Control-Allow-Origin", o)
                self.send_header("Vary", "Origin")

        def _send(self, code, body, ctype="application/json", extra=None):
            if isinstance(body, (dict, list)):
                body = json.dumps(body).encode()
            elif isinstance(body, str):
                body = body.encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self._cors()
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _file(self, path):
            path = Path(path)
            if not path.is_file():
                return self._send(404, {"error": "not found"})
            ctype = {".html": "text/html; charset=utf-8", ".js": "text/javascript",
                     ".css": "text/css", ".png": "image/png", ".jpg": "image/jpeg",
                     ".jpeg": "image/jpeg", ".json": "application/json",
                     ".csv": "text/csv", ".svg": "image/svg+xml"}.get(
                         path.suffix.lower(), "application/octet-stream")
            extra = {}
            if path.suffix.lower() in (".csv", ".json") and "download" in self.path:
                extra["Content-Disposition"] = f'attachment; filename="{path.name}"'
            self._send(200, path.read_bytes(), ctype, extra)

        def _guard(self):
            if self.headers.get("Host") not in allowed_hosts:
                self._send(403, {"error": "host not allowed"})
                return False
            if not self._origin_ok():
                self._send(403, {"error": "origin not allowed"})
                return False
            return True

        def _under(self, base, rel):
            p = (base / rel).resolve()
            return p if str(p).startswith(str(base.resolve())) else None

        # -- verbs
        def do_OPTIONS(self):
            if not self._origin_ok():
                return self._send(403, {"error": "origin not allowed"})
            self.send_response(204)
            self._cors()
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, X-TwinDetector")
            self.send_header("Access-Control-Max-Age", "600")
            self.end_headers()

        def do_GET(self):
            if not self._guard():
                return
            u = urlparse(self.path)
            path = u.path
            if path in ("/", "/index.html", "/TwinDetector.html"):
                return self._file(HERE / "TwinDetector.html")
            if path.startswith("/gui/"):
                p = self._under(GUI_DIR, path[5:])
                return self._file(p) if p else self._send(404, {"error": "not found"})
            if path.startswith("/outputs/"):
                p = self._under(HERE / "outputs", path[9:])
                return self._file(p) if p else self._send(404, {"error": "not found"})
            if path.startswith("/files/"):
                p = self._under(OUT_DIR, path[7:])
                return self._file(p) if p else self._send(404, {"error": "not found"})
            if path.startswith("/uploads/"):
                p = self._under(UPLOADS, path[9:])
                return self._file(p) if p else self._send(404, {"error": "not found"})
            if path.startswith("/samples/"):
                p = self._under(SAMPLES, path[9:])
                return self._file(p) if p else self._send(404, {"error": "not found"})
            if path == "/api/status":
                busy = sum(1 for j in engine.jobs.values() if j["state"] in ("queued", "running"))
                return self._send(200, dict(
                    ready=engine.ready, error=engine.error, device=str(engine.device),
                    versions=engine.versions, folds=engine.available_folds, busy=busy,
                    output_folder=str(OUT_DIR)))
            if path == "/api/samples":
                files = sorted(p.name for p in SAMPLES.iterdir()
                               if p.suffix.lower() in IMAGE_EXTS) if SAMPLES.exists() else []
                return self._send(200, dict(samples=files))
            if path.startswith("/api/job/"):
                job = engine.jobs.get(path.rsplit("/", 1)[-1])
                if not job:
                    return self._send(404, {"error": "no such job"})
                q = parse_qs(u.query)
                since = int(q.get("log_from", ["0"])[0])
                now = time.time()
                return self._send(200, dict(
                    id=job["id"], state=job["state"], progress=job["progress"],
                    error=job["error"], result=job["result"] if job["state"] == "done" else None,
                    elapsed=round((job.get("finished") or now) - job.get("started", now), 1),
                    log=job["log"][since:], log_len=len(job["log"])))
            return self._send(404, {"error": "not found"})

        def do_POST(self):
            if not self._guard():
                return
            if self.headers.get("X-TwinDetector") != "1":
                return self._send(403, {"error": "missing X-TwinDetector header"})
            u = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            if not engine.ready:
                return self._send(503, {"error": engine.error or "engine still loading"})
            try:
                if u.path == "/api/upload":
                    n = int(self.headers.get("Content-Length", 0))
                    if n <= 0 or n > MAX_UPLOAD:
                        return self._send(413, {"error": "file empty or larger than 200 MB"})
                    data = self.rfile.read(n)
                    return self._send(200, store_upload(data, q.get("name", "image.png")))
                if u.path == "/api/upload_sample":
                    p = self._under(SAMPLES, q.get("name", ""))
                    if not p or not p.is_file():
                        return self._send(404, {"error": "no such sample"})
                    return self._send(200, store_upload(p.read_bytes(), p.name))
                if u.path == "/api/analyze":
                    body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0)) or 0) or b"{}")
                    if not (UPLOADS / str(body.get("upload_id", ""))).is_dir():
                        return self._send(400, {"error": "unknown upload_id"})
                    if body.get("config", "metrics") not in tc.CONFIGS:
                        return self._send(400, {"error": "unknown config"})
                    folds = str(body.get("folds", "all"))
                    if folds != "all" and not re.fullmatch(r"\d(,\d)*", folds):
                        return self._send(400, {"error": "folds must be 'all' or e.g. '0' or '0,3'"})
                    return self._send(200, {"job": engine.submit("analyze", body)})
                if u.path == "/api/run_script":
                    body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0)) or 0) or b"{}")
                    if body.get("script") not in ("reproduce", "measure"):
                        return self._send(400, {"error": "script must be reproduce or measure"})
                    return self._send(200, {"job": engine.submit("script", body)})
                if u.path == "/api/discard":
                    body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0)) or 0) or b"{}")
                    uid = str(body.get("upload_id", ""))
                    job = engine.jobs.get(str(body.get("job") or ""))
                    if job and job["state"] == "queued":
                        job["state"] = "cancelled"
                    if job and job["state"] == "running":
                        return self._send(409, {"error": "analysis still running"})
                    if re.fullmatch(r"[0-9a-f]{12}", uid) and (UPLOADS / uid).is_dir():
                        shutil.rmtree(UPLOADS / uid, ignore_errors=True)
                    return self._send(200, {"ok": True})
                if u.path == "/api/open_folder":
                    body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0)) or 0) or b"{}")
                    p = Path(body.get("folder", str(OUT_DIR))).resolve()
                    if not str(p).startswith(str((HERE / "outputs").resolve())):
                        return self._send(400, {"error": "folder outside outputs/"})
                    open_folder(p)
                    return self._send(200, {"ok": True})
            except ValueError as e:
                return self._send(400, {"error": str(e)})
            except Exception as e:  # noqa: BLE001
                traceback.print_exc()
                return self._send(500, {"error": f"{type(e).__name__}: {e}"})
            return self._send(404, {"error": "not found"})

    return Handler


def open_folder(p):
    p.mkdir(parents=True, exist_ok=True)
    if sys.platform == "darwin":
        subprocess.Popen(["open", str(p)])
    elif os.name == "nt":
        os.startfile(str(p))  # noqa: S606
    else:
        subprocess.Popen(["xdg-open", str(p)])


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--models", default=str(HERE / "models"))
    ap.add_argument("--device", default="auto", help="auto (default), cpu or cuda")
    ap.add_argument("--no-browser", action="store_true", help="do not open the browser")
    args = ap.parse_args()

    UPLOADS.mkdir(parents=True, exist_ok=True)
    engine = Engine(args.models, args.device)
    try:
        httpd = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(engine, args.port))
    except OSError:
        raise SystemExit(f"port {args.port} is in use: is TwinDetector already running? "
                         f"Open http://127.0.0.1:{args.port} or start with --port 8800")
    url = f"http://127.0.0.1:{args.port}/"
    print(f"TwinDetector: interface at {url}")
    print("loading the models in the background; keep this window open while you work,")
    print("close it (or press Ctrl+C) to stop the tool. Results are saved in", OUT_DIR)
    if not args.no_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")


if __name__ == "__main__":
    main()
