/* TwinDetector interface logic. Plain JavaScript, no external libraries, so the page
   works offline. It talks to twin_gui.py on this computer. */
(() => {
  "use strict";
  const PORT = 8765;
  const BASE = location.protocol === "file:" ? `http://127.0.0.1:${PORT}` : "";
  const PALETTE = ["#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7"];
  const $ = (s, el = document) => el.querySelector(s);
  const $$ = (s, el = document) => [...el.querySelectorAll(s)];
  const esc = (v) => String(v ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const fmt = (v, d = 1) => (v === null || v === undefined || Number.isNaN(v)) ? "–" : Number(v).toFixed(d);

  const state = {
    ready: false, status: null,
    items: [],          // {uid, name, preview, W, H, bar, ppn, scaleSource, job, result, state}
    sel: -1,
    view: { k: 1, x: 0, y: 0 },
    img: null, ids: null, fillCv: null, edgeCv: null, hover: 0, measuring: null,
    sortKey: "id", sortDir: 1,
  };

  // ------------------------------------------------------------------ API
  async function api(path, opts = {}) {
    const o = { ...opts, headers: { ...(opts.headers || {}) } };
    if (o.method === "POST") o.headers["X-TwinDetector"] = "1";
    const r = await fetch(BASE + path, o);
    let body = null;
    try { body = await r.json(); } catch (_) { /* not JSON */ }
    if (!r.ok) throw new Error((body && body.error) || `${r.status} ${r.statusText}`);
    return body;
  }
  const url = (p) => (p && p.startsWith("/") ? BASE + p : p);

  // ------------------------------------------------------------------ tabs
  $$(".tabs button").forEach((b) => b.addEventListener("click", () => {
    $$(".tabs button").forEach((x) => x.setAttribute("aria-selected", String(x === b)));
    $$(".panel").forEach((p) => { p.hidden = p.id !== b.getAttribute("aria-controls"); });
    if (b.id === "t-analyze") requestAnimationFrame(draw);
  }));
  function showTab(id) { $("#" + id).click(); }

  // ------------------------------------------------------------------ engine status
  async function poll() {
    const el = $("#engine");
    try {
      const s = await api("/api/status");
      state.status = s;
      $("#offline").hidden = true;
      if (s.error) {
        el.className = "engine off";
        el.querySelector(".txt").textContent = "Engine error: " + s.error;
      } else if (s.ready) {
        el.className = "engine ready";
        el.querySelector(".txt").textContent =
          `Engine ready on ${s.device === "cuda" ? "the GPU" : "the CPU"} · ${s.folds.length} models`;
        if (!state.ready) { state.ready = true; onReady(); }
      } else {
        el.className = "engine loading";
        el.querySelector(".txt").textContent = "Loading the analysis engine…";
      }
    } catch (e) {
      state.ready = false;
      el.className = "engine off";
      el.querySelector(".txt").textContent = "Engine not running";
      $("#offline").hidden = false;
    }
    updateButtons();
    setTimeout(poll, state.ready ? 8000 : 2500);
  }

  async function onReady() {
    try {
      const s = await api("/api/samples");
      const box = $("#sample-buttons");
      box.innerHTML = "";
      s.samples.forEach((n) => {
        const b = document.createElement("button");
        b.type = "button"; b.textContent = n.replace(/\.[^.]+$/, "");
        b.title = (window.TD_DEMO && TD_DEMO.samples[n] && TD_DEMO.samples[n].what) || n;
        b.addEventListener("click", () => addSample(n));
        box.appendChild(b);
      });
    } catch (_) { /* ignore */ }
    renderSamples();
  }

  function updateButtons() {
    const it = cur();
    const runnable = state.items.filter((x) => x.state !== "running" && x.state !== "queued");
    $("#run").disabled = !state.ready || !it || runnable.length === 0;
    $("#run").textContent = state.items.length > 1 ? `Analyze ${state.items.length} images` : "Analyze image";
    $$(".needs-engine").forEach((b) => { b.disabled = !state.ready || b.dataset.running === "1"; });
    $("#drop").classList.toggle("disabled", !state.ready);
  }

  // ------------------------------------------------------------------ images in
  const drop = $("#drop");
  $("#file").addEventListener("change", (e) => { addFiles([...e.target.files]); e.target.value = ""; });
  ["dragenter", "dragover"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.add("over"); }));
  ["dragleave", "drop"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
  drop.addEventListener("drop", (e) => addFiles([...e.dataTransfer.files]));
  drop.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); $("#file").click(); } });

  function needEngine() {
    if (state.ready) return true;
    alert("The analysis engine is not running. Start it with Start-TwinDetector (see the yellow note at the top).");
    return false;
  }

  async function addFiles(files) {
    if (!needEngine()) return;
    for (const f of files) {
      const it = { name: f.name, state: "uploading" };
      state.items.push(it); renderQueue();
      try {
        const buf = await f.arrayBuffer();
        const m = await api(`/api/upload?name=${encodeURIComponent(f.name)}`, { method: "POST", body: buf });
        Object.assign(it, upl(m));
        it.state = "ready";
        applySharedScale(it);
      } catch (e) { it.state = "error"; it.error = e.message; }
      renderQueue();
      if (state.sel < 0 || state.items.length === 1 || it === state.items[state.items.length - 1]) select(state.items.indexOf(it));
    }
  }
  async function addSample(n) {
    if (!needEngine()) return;
    const it = { name: n, state: "uploading" };
    state.items.push(it); renderQueue();
    try {
      const m = await api(`/api/upload_sample?name=${encodeURIComponent(n)}`, { method: "POST" });
      Object.assign(it, upl(m));
      it.state = "ready";
      const demo = window.TD_DEMO && TD_DEMO.samples[n];
      if (demo && demo.scale_bar_nm && it.bar) it.barNm = demo.scale_bar_nm;   // label known
      applySharedScale(it);
      if (!it.ppn && it.bar && it.barNm) setScale(it, it.bar.length_px, it.barNm, "bar");
    } catch (e) { it.state = "error"; it.error = e.message; }
    renderQueue();
    select(state.items.indexOf(it));
    return it;
  }
  function upl(m) {
    return { uid: m.id, preview: m.preview, W: m.width, H: m.height, bar: m.scale_bar,
             ppn: 0, scaleSource: "none", result: null };
  }

  function renderQueue() {
    const ol = $("#queue");
    ol.innerHTML = "";
    state.items.forEach((it, i) => {
      const li = document.createElement("li");
      li.className = i === state.sel ? "sel" : "";
      li.tabIndex = 0;
      const status = {
        uploading: ["Reading…", ""], ready: ["Not analyzed yet", ""], queued: ["Waiting", ""],
        running: ["Analyzing…", ""], done: [summaryLine(it), "done"], error: [it.error || "Error", "err"],
      }[it.state] || ["", ""];
      li.innerHTML = `<img alt="" src="${it.preview ? esc(url(it.preview)) : ""}"><div><div class="qn"></div><div class="qs ${status[1]}"></div></div><button type="button" class="rm" title="Remove from the list">&times;</button>`;
      li.querySelector(".qn").textContent = it.name;
      li.querySelector(".qs").textContent = status[0];
      const rm = li.querySelector(".rm");
      rm.setAttribute("aria-label", `Remove ${it.name} from the list`);
      rm.disabled = it.state === "running" || it.state === "uploading";
      if (rm.disabled) rm.title = "Wait until the analysis of this image finishes";
      rm.addEventListener("click", (e) => { e.stopPropagation(); removeItem(i); });
      li.addEventListener("click", () => select(i));
      li.addEventListener("keydown", (e) => { if (e.key === "Enter") select(i); });
      ol.appendChild(li);
    });
    $("#clear-list").hidden = state.items.length < 2;
    updateButtons();
  }

  /* Remove an image from the list. Its result files in outputs/gui stay on disk; the
     uploaded copy is discarded. A queued analysis is cancelled on the server. */
  function removeItem(i) {
    const it = state.items[i];
    if (!it || it.state === "running" || it.state === "uploading") return;
    state.items.splice(i, 1);
    if (it.uid) api("/api/discard", { method: "POST", headers: { "Content-Type": "application/json" },
                                      body: JSON.stringify({ upload_id: it.uid, job: it.job || null }) }).catch(() => {});
    if (!state.items.length) {
      state.sel = -1; state.img = null; state.ids = null; state.fillCv = null; state.edgeCv = null; state.hover = 0;
      $("#stage-empty").hidden = false; $("#tip").hidden = true;
      renderQueue(); renderScale(); renderResults(); draw();
      return;
    }
    const next = i < state.sel ? state.sel - 1 : (i === state.sel ? Math.min(i, state.items.length - 1) : state.sel);
    state.sel = -1;
    select(next);
    renderBatch();
  }
  $("#clear-list").addEventListener("click", () => {
    for (let i = state.items.length - 1; i >= 0; i--) removeItem(i);
  });
  function summaryLine(it) {
    const s = it.result && it.result.summary;
    if (!s) return "Done";
    return `${s.columns} columns · area fraction ${fmt(s.area_fraction, 2)}`;
  }
  const cur = () => state.items[state.sel];

  // ------------------------------------------------------------------ scale
  function setScale(it, px, len, source) {
    if (!(px > 0 && len > 0)) { it.ppn = 0; it.scaleSource = "none"; return; }
    it.ppn = px / len; it.scaleSource = source; it.barPx = px; it.barNm = len;
  }
  function applySharedScale(it) {
    if (!$("#scale-all").checked) return;
    const ref = state.items.find((x) => x !== it && x.ppn > 0);
    if (ref) { it.ppn = ref.ppn; it.scaleSource = "shared"; it.barPx = ref.barPx; it.barNm = ref.barNm; }
  }
  function renderScale() {
    const it = cur();
    $("#scale-empty").hidden = !!it && !!it.uid;
    $("#scale-box").hidden = !(it && it.uid);
    if (!it || !it.uid) return;
    const bf = $("#bar-found");
    if (it.bar) {
      bf.hidden = false;
      bf.textContent = `Scale bar found: ${it.bar.length_px} px long (outlined on the image). Type the length printed on it.`;
    } else {
      bf.hidden = false;
      bf.textContent = "No scale bar found automatically. Measure it on the image, or leave the lengths in pixels.";
    }
    const unit = $("#bar-unit").value;
    $("#bar-px").value = it.barPx || (it.bar ? it.bar.length_px : "");
    $("#bar-len").value = it.barNm ? (unit === "um" ? it.barNm / 1000 : it.barNm) : "";
    $("#scale-state").textContent = it.ppn > 0
      ? `${fmt(it.ppn, 3)} px per nm (1 px = ${fmt(1 / it.ppn, 3)} nm)`
      : "No scale: lengths in pixels";
  }
  function scaleFromInputs() {
    const it = cur(); if (!it) return;
    const len = parseFloat($("#bar-len").value) * ($("#bar-unit").value === "um" ? 1000 : 1);
    const px = parseFloat($("#bar-px").value);
    setScale(it, px, len, it.measured ? "measured" : "bar");
    if ($("#scale-all").checked) state.items.forEach((x) => { if (x !== it) { x.ppn = it.ppn; x.barPx = it.barPx; x.barNm = it.barNm; x.scaleSource = "shared"; } });
    renderScale(); draw();
    if (it.result) rescaleResult(it);
  }
  ["#bar-len", "#bar-px"].forEach((s) => $(s).addEventListener("input", scaleFromInputs));
  $("#bar-unit").addEventListener("change", scaleFromInputs);
  $("#clear-scale").addEventListener("click", () => {
    const it = cur(); if (!it) return;
    it.ppn = 0; it.barNm = null; it.scaleSource = "none"; $("#bar-len").value = "";
    renderScale(); draw(); if (it.result) rescaleResult(it);
  });
  $("#scale-all").addEventListener("change", scaleFromInputs);
  $("#measure-bar").addEventListener("click", () => {
    if (!cur() || !state.img) return;
    state.measuring = { pts: [] };
    $("#canvas").classList.add("measuring");
    $("#measure-bar").classList.add("on");
    $("#stage-hint").textContent = "Click the two ends of the scale bar";
  });

  /* Results are computed on the server in the units chosen at run time. If the scale
     changes afterwards, convert widths here from the pixel values (no re-run needed). */
  function rescaleResult(it) {
    const r = it.result, s = r.summary, ppn = it.ppn;
    const k = ppn > 0 ? 1 / ppn : 1;
    const kOld = s.px_per_nm > 0 ? 1 / s.px_per_nm : 1;
    r.columns.forEach((c) => { c.width = c.width_px * k; c.length = (c.length / kOld) * k; });
    const w = r.columns.map((c) => c.width).sort((a, b) => a - b);
    const q = (p) => w.length ? w[Math.min(w.length - 1, Math.max(0, Math.round(p * (w.length - 1))))] : null;
    s.width_mean = w.length ? w.reduce((a, b) => a + b, 0) / w.length : null;
    s.width_median = w.length ? (w.length % 2 ? w[(w.length - 1) / 2] : (w[w.length / 2 - 1] + w[w.length / 2]) / 2) : null;
    s.width_q25 = q(0.25); s.width_q75 = q(0.75);
    if (s.spacing !== null) s.spacing = (s.spacing / kOld) * k;
    s.field_um2 = ppn > 0 ? s.width_px * s.height_px * k * k / 1e6 : null;
    s.density_per_um2 = s.field_um2 ? s.columns / s.field_um2 : null;
    s.unit = ppn > 0 ? "nm" : "px"; s.px_per_nm = ppn;
    s.rescaled = true;
    renderResults();
  }

  // ------------------------------------------------------------------ selection and image
  function select(i) {
    if (i < 0 || i >= state.items.length) return;
    state.sel = i; state.hover = 0;
    renderQueue(); renderScale();
    const it = cur();
    state.img = null; state.ids = null; state.fillCv = null; state.edgeCv = null;
    $("#stage-empty").hidden = !!it.preview;
    if (!it.preview) { draw(); return; }
    const im = new Image();
    im.crossOrigin = "anonymous";
    im.onload = () => { if (cur() === it) { state.img = im; fit(); if (it.result) loadLabels(it); } };
    im.src = url(it.preview);
    renderResults();
  }

  function loadLabels(it) {
    const im = new Image();
    im.crossOrigin = "anonymous";
    im.onload = () => {
      if (cur() !== it) return;
      const W = im.naturalWidth, H = im.naturalHeight;
      const c = document.createElement("canvas"); c.width = W; c.height = H;
      const x = c.getContext("2d", { willReadFrequently: true }); x.drawImage(im, 0, 0);
      let d;
      try { d = x.getImageData(0, 0, W, H).data; } catch (e) { console.warn(e); return; }
      const ids = new Int32Array(W * H);
      for (let p = 0, q = 0; p < ids.length; p++, q += 4) ids[p] = d[q] + 256 * d[q + 1];
      state.ids = ids;
      buildOverlay(W, H);
      draw();
    };
    im.src = url(it.result.files.labels);
  }

  function hexRgb(h) { const n = parseInt(h.slice(1), 16); return [n >> 16, (n >> 8) & 255, n & 255]; }
  const RGB = PALETTE.map(hexRgb);
  function buildOverlay(W, H) {
    const ids = state.ids;
    const fill = document.createElement("canvas"); fill.width = W; fill.height = H;
    const edge = document.createElement("canvas"); edge.width = W; edge.height = H;
    const fd = fill.getContext("2d").createImageData(W, H);
    const ed = edge.getContext("2d").createImageData(W, H);
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        const p = y * W + x, id = ids[p];
        if (!id) continue;
        const c = RGB[(id - 1) % RGB.length], q = p * 4;
        fd.data[q] = c[0]; fd.data[q + 1] = c[1]; fd.data[q + 2] = c[2]; fd.data[q + 3] = 255;
        const b = (x > 0 && ids[p - 1] !== id) || (x < W - 1 && ids[p + 1] !== id) ||
                  (y > 0 && ids[p - W] !== id) || (y < H - 1 && ids[p + W] !== id);
        if (b) { ed.data[q] = 255; ed.data[q + 1] = 255; ed.data[q + 2] = 255; ed.data[q + 3] = 235; }
      }
    }
    fill.getContext("2d").putImageData(fd, 0, 0);
    edge.getContext("2d").putImageData(ed, 0, 0);
    state.fillCv = fill; state.edgeCv = edge;
  }

  // ------------------------------------------------------------------ drawing
  const canvas = $("#canvas");
  const ctx = canvas.getContext("2d");
  function resizeCanvas() {
    const r = canvas.getBoundingClientRect(), dpr = window.devicePixelRatio || 1;
    canvas.width = Math.max(1, Math.round(r.width * dpr));
    canvas.height = Math.max(1, Math.round(r.height * dpr));
  }
  function fit() {
    resizeCanvas();
    if (!state.img) { draw(); return; }
    const dpr = window.devicePixelRatio || 1;
    const k = Math.min(canvas.width / state.img.naturalWidth, canvas.height / state.img.naturalHeight) * 0.96;
    state.view = { k, x: (canvas.width - state.img.naturalWidth * k) / 2, y: (canvas.height - state.img.naturalHeight * k) / 2, dpr };
    draw();
  }
  window.addEventListener("resize", () => { if (!$("#tab-analyze").hidden) fit(); });
  $("#fit").addEventListener("click", fit);
  ["#opacity", "#outlines", "#show-bar"].forEach((s) => $(s).addEventListener("input", draw));

  function draw() {
    resizeCanvas();
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    const it = cur(), im = state.img;
    if (!it || !im) return;
    const v = state.view;
    ctx.setTransform(v.k, 0, 0, v.k, v.x, v.y);
    ctx.imageSmoothingEnabled = v.k < 1;
    ctx.drawImage(im, 0, 0);
    if (state.fillCv) {
      ctx.globalAlpha = $("#opacity").value / 100;
      ctx.drawImage(state.fillCv, 0, 0);
      ctx.globalAlpha = 1;
      if ($("#outlines").checked) ctx.drawImage(state.edgeCv, 0, 0);
    }
    // detected scale bar outline (before calibration is complete or while measuring)
    if (it.bar && !it.result) {
      ctx.strokeStyle = "#E69F00"; ctx.lineWidth = 2 / v.k;
      const b = it.bar, t = Math.max(b.thickness, 3);
      ctx.strokeRect(b.x1 - 4 / v.k, b.y1 - t, b.x2 - b.x1 + 8 / v.k, 2 * t);
    }
    if (state.measuring) drawMeasure(v);
    if (state.hover && it.result) drawCaliper(it, state.hover, v);
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    if ($("#show-bar").checked && it.ppn > 0) drawScaleBar(it, v);
  }

  function niceLength(maxNm) {
    const steps = [1, 2, 5];
    let best = 1;
    for (let e = -1; e < 6; e++) for (const s of steps) { const L = s * 10 ** e; if (L <= maxNm) best = L; }
    return best;
  }
  function burnedText(txt, x, y, size) {
    ctx.font = `600 ${size}px ${getComputedStyle(document.body).getPropertyValue("--sans")}`;
    ctx.lineWidth = Math.max(3, size / 5); ctx.strokeStyle = "rgba(0,0,0,.85)"; ctx.lineJoin = "round";
    ctx.strokeText(txt, x, y); ctx.fillStyle = "#fff"; ctx.fillText(txt, x, y);
  }
  function drawScaleBar(it, v) {
    const dpr = v.dpr || 1;
    const pxPerNmScreen = it.ppn * v.k;
    const L = niceLength((canvas.width * 0.22) / pxPerNmScreen);
    const len = L * pxPerNmScreen;
    const x = canvas.width - len - 24 * dpr, y = canvas.height - 24 * dpr;
    ctx.fillStyle = "rgba(0,0,0,.55)";
    ctx.fillRect(x - 10 * dpr, y - 34 * dpr, len + 20 * dpr, 44 * dpr);
    ctx.fillStyle = "#fff"; ctx.fillRect(x, y - 4 * dpr, len, 5 * dpr);
    const lab = L >= 1000 ? `${L / 1000} µm` : `${L} nm`;
    ctx.textAlign = "center";
    burnedText(lab, x + len / 2, y - 12 * dpr, 15 * dpr);
    ctx.textAlign = "left";
  }
  function drawCaliper(it, id, v) {
    const c = it.result.columns.find((q) => q.id === id);
    if (!c) return;
    // highlight
    if (state.ids) {
      const b = c.bbox, W = state.img.naturalWidth;
      const w = b[2] - b[0] + 1, h = b[3] - b[1] + 1;
      if (!c._hl) {
        const cv = document.createElement("canvas"); cv.width = w; cv.height = h;
        const d = cv.getContext("2d").createImageData(w, h);
        for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
          const p = (b[1] + y) * W + (b[0] + x);
          if (state.ids[p] === id) { const q = (y * w + x) * 4; d.data[q] = 255; d.data[q + 1] = 255; d.data[q + 2] = 255; d.data[q + 3] = 70; }
        }
        cv.getContext("2d").putImageData(d, 0, 0); c._hl = cv;
      }
      ctx.drawImage(c._hl, b[0], b[1]);
    }
    const th = c.orientation_deg * Math.PI / 180;
    const nx = -Math.sin(th), ny = Math.cos(th), half = c.width_px / 2;
    const x1 = c.cx - nx * half, y1 = c.cy - ny * half, x2 = c.cx + nx * half, y2 = c.cy + ny * half;
    const tick = 9 / v.k, tx = Math.cos(th) * tick, ty = Math.sin(th) * tick;
    ctx.lineCap = "round";
    for (const [lw, col] of [[6 / v.k, "rgba(0,0,0,.8)"], [2.5 / v.k, "#fff"]]) {
      ctx.strokeStyle = col; ctx.lineWidth = lw;
      ctx.beginPath();
      ctx.moveTo(x1, y1); ctx.lineTo(x2, y2);
      ctx.moveTo(x1 - tx, y1 - ty); ctx.lineTo(x1 + tx, y1 + ty);
      ctx.moveTo(x2 - tx, y2 - ty); ctx.lineTo(x2 + tx, y2 + ty);
      ctx.stroke();
    }
  }
  function drawMeasure(v) {
    const pts = state.measuring.pts;
    ctx.fillStyle = "#E69F00"; ctx.strokeStyle = "#E69F00"; ctx.lineWidth = 2 / v.k;
    pts.forEach((p) => { ctx.beginPath(); ctx.arc(p[0], p[1], 5 / v.k, 0, 7); ctx.fill(); });
    if (pts.length === 2) { ctx.beginPath(); ctx.moveTo(...pts[0]); ctx.lineTo(...pts[1]); ctx.stroke(); }
  }

  // ------------------------------------------------------------------ pointer: pan, zoom, hover, measure
  let drag = null;
  const toImg = (e) => {
    const r = canvas.getBoundingClientRect(), dpr = window.devicePixelRatio || 1, v = state.view;
    return [((e.clientX - r.left) * dpr - v.x) / v.k, ((e.clientY - r.top) * dpr - v.y) / v.k];
  };
  canvas.addEventListener("wheel", (e) => {
    if (!state.img) return;
    e.preventDefault();
    const r = canvas.getBoundingClientRect(), dpr = window.devicePixelRatio || 1;
    const mx = (e.clientX - r.left) * dpr, my = (e.clientY - r.top) * dpr, v = state.view;
    const f = Math.exp(-e.deltaY * 0.0015);
    const k = Math.min(Math.max(v.k * f, 0.02), 40);
    v.x = mx - (mx - v.x) * (k / v.k); v.y = my - (my - v.y) * (k / v.k); v.k = k;
    draw();
  }, { passive: false });
  canvas.addEventListener("pointerdown", (e) => {
    if (!state.img) return;
    if (state.measuring) {
      const p = toImg(e); state.measuring.pts.push(p); draw();
      if (state.measuring.pts.length === 2) finishMeasure();
      return;
    }
    drag = { x: e.clientX, y: e.clientY, vx: state.view.x, vy: state.view.y, moved: false };
    canvas.setPointerCapture(e.pointerId);
  });
  canvas.addEventListener("pointermove", (e) => {
    if (!state.img) return;
    const dpr = window.devicePixelRatio || 1;
    if (drag) {
      const dx = (e.clientX - drag.x) * dpr, dy = (e.clientY - drag.y) * dpr;
      if (Math.abs(dx) + Math.abs(dy) > 3) drag.moved = true;
      state.view.x = drag.vx + dx; state.view.y = drag.vy + dy; draw(); return;
    }
    hoverAt(e);
  });
  canvas.addEventListener("pointerup", (e) => {
    if (drag && !drag.moved && state.hover) highlightRow(state.hover, true);
    drag = null;
  });
  canvas.addEventListener("pointerleave", () => { if (!drag) { state.hover = 0; $("#tip").hidden = true; draw(); highlightRow(0); } });

  function hoverAt(e) {
    const it = cur();
    if (!it || !it.result || !state.ids) return;
    const [x, y] = toImg(e).map(Math.floor);
    const W = state.img.naturalWidth, H = state.img.naturalHeight;
    const id = (x >= 0 && y >= 0 && x < W && y < H) ? state.ids[y * W + x] : 0;
    const tip = $("#tip");
    if (id !== state.hover) { state.hover = id; draw(); highlightRow(id); }
    if (!id) { tip.hidden = true; return; }
    const c = it.result.columns.find((q) => q.id === id);
    if (!c) return;
    const u = it.result.summary.unit;
    tip.innerHTML = `Column ${id}<br><b>${fmt(c.width, 1)} ${u}</b> wide<br>${fmt(c.length, 0)} ${u} long · ${fmt(c.orientation_deg, 0)}°`;
    const r = canvas.getBoundingClientRect();
    let left = e.clientX - r.left + 16, top = e.clientY - r.top + 12;
    tip.hidden = false;
    if (left + tip.offsetWidth > r.width - 8) left = e.clientX - r.left - tip.offsetWidth - 16;
    if (top + tip.offsetHeight > r.height - 8) top = e.clientY - r.top - tip.offsetHeight - 12;
    tip.style.left = left + "px"; tip.style.top = top + "px";
  }

  function finishMeasure() {
    const it = cur(), [a, b] = state.measuring.pts;
    const px = Math.hypot(b[0] - a[0], b[1] - a[1]);
    state.measuring = null;
    $("#canvas").classList.remove("measuring");
    $("#measure-bar").classList.remove("on");
    $("#stage-hint").textContent = "Scroll to zoom, drag to pan, hover a column to measure it";
    it.measured = true;
    $("#bar-px").value = px.toFixed(1);
    it.barPx = px;
    scaleFromInputs();
    $("#bar-len").focus();
  }
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && state.measuring) {
      state.measuring = null; $("#canvas").classList.remove("measuring"); $("#measure-bar").classList.remove("on");
      $("#stage-hint").textContent = "Scroll to zoom, drag to pan, hover a column to measure it"; draw();
    }
  });

  // ------------------------------------------------------------------ run
  $("#run").addEventListener("click", async () => {
    const folds = $("input[name=folds]:checked").value;
    const config = $("input[name=config]:checked").value;
    const merge = $("#merge").checked;
    const todo = state.items.filter((x) => x.uid && x.state !== "running" && x.state !== "queued");
    for (const it of todo) {
      it.state = "queued"; it.settings = { folds, config, merge };
      try {
        const r = await api("/api/analyze", {
          method: "POST", headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ upload_id: it.uid, folds, config, merge, px_per_nm: it.ppn || 0 }),
        });
        it.job = r.job;
      } catch (e) { it.state = "error"; it.error = e.message; }
    }
    renderQueue();
    track();
  });

  let tracking = false;
  async function track() {
    if (tracking) return;
    tracking = true;
    const prog = $("#progress");
    while (true) {
      const active = state.items.filter((x) => x.job && (x.state === "queued" || x.state === "running"));
      if (!active.length) break;
      prog.hidden = false;
      for (const it of active) {
        try {
          const j = await api(`/api/job/${it.job}`);
          if (j.state === "running" || j.state === "queued") {
            it.state = j.state;
            if (j.state === "running") {
              const n = state.items.filter((x) => x.state === "queued").length;
              prog.querySelector(".ptext").textContent =
                `${it.name}: ${j.progress} · ${fmt(j.elapsed, 0)} s` + (n ? ` · ${n} more waiting` : "");
            }
          } else if (j.state === "done") {
            it.state = "done"; it.result = j.result;
            if (it.ppn !== it.result.summary.px_per_nm) rescaleResult(it);
            if (it === cur()) { loadLabels(it); renderResults(); }
          } else if (j.state === "error") { it.state = "error"; it.error = j.error; }
        } catch (e) { /* engine busy; try again */ }
      }
      renderQueue();
      await new Promise((r) => setTimeout(r, 800));
    }
    prog.hidden = true;
    tracking = false;
    renderBatch();
  }

  // ------------------------------------------------------------------ results
  const TRUST = {
    columns: ["warn", "Indicative", "On the benchmark the tool returns about 1.9× as many columns as were outlined: it splits wide columns, also marks regions that were not outlined, and misses 17% of the outlined columns. Turn on Join fragments and check the overlay."],
    columnsMerged: ["warn", "Indicative", "Fragments were joined, which lowers the excess of columns on the benchmark from 1.9× to 1.4× the manual count (1.1–2.9× on the in-house films). Regions that were not outlined are still marked. Check the overlay."],
    area: ["ok", "Reliable", "Tracks manual outlines closely (r = 0.92) and reads about 14% high on average."],
    width: ["bias", "Use with caution", "Follows manual widths (r = 0.79) but reads 19% low on average (13% at the median of all columns), mostly for wide columns, which are split. Joining fragments reduces the bias to about 12% (r = 0.85)."],
    spacing: ["warn", "Indicative", "Follows the column count, so it reads low when columns are split or when regions that were not outlined are marked."],
    direction: ["ok", "Reliable", "Within 1.7° of manual outlines on average."],
    density: ["warn", "Indicative", "Follows the column count."],
  };
  function reading(label, val, unit, sub, key) {
    const t = TRUST[key];
    return `<div class="reading"><div class="lab">${label}</div>
      <div class="val">${val}${unit ? `<small>${unit}</small>` : ""}</div>
      <div class="sub">${sub || "&nbsp;"}</div>
      <div class="trust"><span class="tag ${t[0]}">${t[1]}</span>${t[2]}</div></div>`;
  }
  function renderResults() {
    const it = cur();
    const box = $("#results");
    if (!it) { box.hidden = true; return; }
    if (!it || !it.result) { box.hidden = true; return; }
    box.hidden = false;
    const r = it.result, s = r.summary, u = s.unit;
    $("#res-title").textContent = `Measurements: ${it.name}`;
    const st = r.settings;
    $("#downloads").innerHTML = `
      <a href="${url(r.files.csv)}?download" download>Columns (CSV)</a>
      <a href="${url(r.files.json)}?download" download>All measurements (JSON)</a>
      <a href="${url(r.files.overlay)}" download>Overlay image</a>
      <button type="button" id="open-folder">Show in folder</button>
      <p class="settings-line">${st.n_models === 1 ? "Single model" : `Ensemble of ${st.n_models} models`} · ${st.config === "metrics" ? "measurement" : "benchmark"} setting${st.merge ? " · fragments joined" : ""} · ${s.px_per_nm > 0 ? `${fmt(s.px_per_nm, 3)} px per nm` : "no scale (pixels)"} · ${fmt(s.seconds_total, 1)} s${s.rescaled ? " · scale changed after the run; the saved files keep the scale used at run time" : ""}</p>`;
    $("#open-folder").addEventListener("click", () => api("/api/open_folder", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ folder: r.folder }) }).catch((e) => alert(e.message)));
    const dir = s.orientation_deg === null ? "–" : fmt(((s.orientation_deg % 180) + 180) % 180, 0);
    $("#ledger").innerHTML =
      reading("Columns detected", s.columns, "", `mean confidence ${fmt(s.mean_confidence, 2)}`, st.merge ? "columnsMerged" : "columns") +
      reading("Nanotwinned area fraction", fmt(s.area_fraction, 3), "", `${fmt(100 * s.area_fraction, 1)}% of the field of view`, "area") +
      reading("Column width, median", fmt(s.width_median, 1), u, `middle half ${fmt(s.width_q25, 1)} to ${fmt(s.width_q75, 1)} ${u}; mean ${fmt(s.width_mean, 1)} ${u}`, "width") +
      reading("Column spacing", fmt(s.spacing, 1), u, "median center-to-center distance across the columns", "spacing") +
      reading("Column direction", dir, "°", "from the image x axis, measured clockwise", "direction") +
      reading("Column density", s.density_per_um2 === null ? "–" : fmt(s.density_per_um2, 1), s.density_per_um2 === null ? "" : "per µm²", s.density_per_um2 === null ? "needs a scale" : `in ${fmt(s.field_um2, 2)} µm² of field`, "density");
    drawHist(r.columns.map((c) => c.width), s.width_median, u);
    renderTable();
    renderBatch();
  }

  function drawHist(w, med, u) {
    const svg = $("#hist");
    if (!w.length) { svg.innerHTML = `<text x="210" y="100" text-anchor="middle">No columns found</text>`; return; }
    const W = 420, H = 200, L = 40, R = 10, T = 10, B = 34;
    const max = Math.max(...w) * 1.05, nb = Math.min(20, Math.max(6, Math.round(Math.sqrt(w.length) * 2)));
    const step = max / nb, bins = new Array(nb).fill(0);
    w.forEach((v) => { bins[Math.min(nb - 1, Math.floor(v / step))]++; });
    const top = Math.max(...bins), bw = (W - L - R) / nb, sy = (H - T - B) / top;
    let s = "";
    bins.forEach((b, i) => { if (b) s += `<rect class="bin" x="${L + i * bw + 1}" y="${H - B - b * sy}" width="${bw - 2}" height="${b * sy}"><title>${fmt(i * step, 0)}–${fmt((i + 1) * step, 0)} ${u}: ${b}</title></rect>`; });
    s += `<line class="axis" x1="${L}" x2="${W - R}" y1="${H - B}" y2="${H - B}"/><line class="axis" x1="${L}" x2="${L}" y1="${T}" y2="${H - B}"/>`;
    for (let i = 0; i <= 4; i++) { const v = (max * i) / 4; s += `<text x="${L + (W - L - R) * i / 4}" y="${H - B + 14}" text-anchor="middle">${fmt(v, 0)}</text>`; }
    s += `<text x="${(L + W - R) / 2}" y="${H - 4}" text-anchor="middle">width (${u})</text>`;
    s += `<text x="${L - 6}" y="${T + 8}" text-anchor="end">${top}</text><text x="${L - 6}" y="${H - B}" text-anchor="end">0</text>`;
    s += `<text transform="translate(12 ${(T + H - B) / 2}) rotate(-90)" text-anchor="middle">columns</text>`;
    if (med !== null) { const x = L + (med / max) * (W - L - R); s += `<line class="med" x1="${x}" x2="${x}" y1="${T}" y2="${H - B}"/><text x="${x + 4}" y="${T + 10}">median</text>`; }
    svg.innerHTML = s;
  }

  function renderTable() {
    const it = cur(); if (!it || !it.result) return;
    const u = it.result.summary.unit;
    const th = $$("#cols thead th");
    th[1].textContent = `Width (${u})`; th[2].textContent = `Length (${u})`; th[3].textContent = "Direction (°)";
    const rows = [...it.result.columns].sort((a, b) => (a[state.sortKey] - b[state.sortKey]) * state.sortDir);
    $("#cols tbody").innerHTML = rows.map((c) =>
      `<tr data-id="${c.id}"><td><span class="sw" style="background:${PALETTE[(c.id - 1) % PALETTE.length]}"></span>${c.id}</td>
       <td>${fmt(c.width, 1)}</td><td>${fmt(c.length, 0)}</td><td>${fmt(((c.orientation_deg % 180) + 180) % 180, 0)}</td><td>${fmt(c.confidence, 2)}</td></tr>`).join("");
    $$("#cols tbody tr").forEach((tr) => {
      tr.addEventListener("mouseenter", () => { state.hover = +tr.dataset.id; draw(); tr.classList.add("hl"); });
      tr.addEventListener("mouseleave", () => { state.hover = 0; draw(); tr.classList.remove("hl"); });
    });
  }
  $$("#cols thead th").forEach((h) => h.addEventListener("click", () => {
    const k = h.dataset.k;
    state.sortDir = state.sortKey === k ? -state.sortDir : 1; state.sortKey = k; renderTable();
  }));
  function highlightRow(id, scroll) {
    $$("#cols tbody tr").forEach((tr) => tr.classList.toggle("hl", +tr.dataset.id === id));
    if (scroll && id) { const tr = $(`#cols tbody tr[data-id="${id}"]`); if (tr) tr.scrollIntoView({ block: "nearest" }); }
  }

  function batchRows() {
    return state.items.filter((x) => x.result).map((x) => {
      const s = x.result.summary;
      return { image: x.name, unit: s.unit, columns: s.columns, area_fraction: s.area_fraction,
               width_median: s.width_median, width_mean: s.width_mean, spacing: s.spacing,
               direction_deg: s.orientation_deg === null ? null : ((s.orientation_deg % 180) + 180) % 180,
               density_per_um2: s.density_per_um2, px_per_nm: s.px_per_nm };
    });
  }
  function renderBatch() {
    const rows = batchRows();
    $("#batch").hidden = rows.length < 2;
    if (rows.length < 2) return;
    const cols = ["image", "columns", "area_fraction", "width_median", "spacing", "direction_deg", "density_per_um2", "unit"];
    const head = { image: "Image", columns: "Columns", area_fraction: "Area fraction", width_median: "Median width", spacing: "Spacing", direction_deg: "Direction (°)", density_per_um2: "Density (µm⁻²)", unit: "Unit" };
    $("#batch-table thead").innerHTML = "<tr>" + cols.map((c) => `<th>${head[c]}</th>`).join("") + "</tr>";
    $("#batch-table tbody").innerHTML = rows.map((r) => "<tr>" + cols.map((c) => {
      const v = r[c];
      return `<td>${typeof v === "number" ? fmt(v, c === "area_fraction" ? 3 : c === "columns" ? 0 : 1) : esc(v ?? "–")}</td>`;
    }).join("") + "</tr>").join("");
  }
  $("#batch-csv").addEventListener("click", () => {
    const rows = batchRows(); if (!rows.length) return;
    const cols = Object.keys(rows[0]);
    const csv = [cols.join(",")].concat(rows.map((r) => cols.map((c) => {
      const v = r[c]; return v === null || v === undefined ? "" : (typeof v === "string" ? `"${v.replace(/"/g, '""')}"` : v);
    }).join(","))).join("\n");
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([csv], { type: "text/csv" }));
    a.download = "twindetector_summary.csv"; a.click();
  });

  // ------------------------------------------------------------------ sample results tab
  function renderSamples() {
    const D = window.TD_DEMO; if (!D) return;
    const grid = $("#sample-grid");
    grid.innerHTML = "";
    Object.entries(D.samples).forEach(([name, s]) => {
      const u = s.px_per_nm ? "nm" : "px", k = s.px_per_nm ? 1 / s.px_per_nm : 1;
      const el = document.createElement("article");
      el.className = "sample";
      el.innerHTML = `<img loading="lazy" alt="Overlay of ${esc(name)}" src="${esc(s.overlay)}">
        <div class="body"><h3>${esc(name.replace(/\.[^.]+$/, ""))}</h3><p class="what"></p>
        <dl>
          <dt>Columns detected</dt><dd>${s.n_twins}</dd>
          <dt>Nanotwinned area fraction</dt><dd>${fmt(s.area_fraction, 3)}</dd>
          <dt>Column width, median</dt><dd>${fmt(s.median_thickness * k, 1)} ${u}</dd>
          <dt>Column width, mean</dt><dd>${fmt(s.mean_thickness * k, 1)} ${u}</dd>
          <dt>Column direction</dt><dd>${fmt(((s.orientation_deg % 180) + 180) % 180, 0)}°</dd>
          <dt>Scale</dt><dd>${s.px_per_nm ? `${s.scale_bar_nm} nm bar, ${fmt(s.px_per_nm, 2)} px/nm` : "no scale bar"}</dd>
        </dl>
        <div class="actions"><a href="${esc(s.overlay)}" target="_blank" rel="noopener">Full-size overlay</a>
        <button class="ghost needs-engine" type="button">Open in the analyzer</button></div></div>`;
      el.querySelector(".what").textContent = s.what;
      el.querySelector("button").addEventListener("click", async () => {
        showTab("t-analyze");
        const it = await addSample(name);
        if (it) $("#run").focus();
      });
      grid.appendChild(el);
    });
    updateButtons();
  }

  // ------------------------------------------------------------------ reproduce tab
  $$(".needs-engine[data-script]").forEach((b) => b.addEventListener("click", async () => {
    const script = b.dataset.script, out = $("#out-" + script);
    b.dataset.running = "1"; updateButtons();
    out.innerHTML = `<p class="ptext">Starting…</p><div class="log"></div>`;
    const log = out.querySelector(".log");
    let from = 0;
    try {
      const { job } = await api("/api/run_script", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ script }) });
      while (true) {
        const j = await api(`/api/job/${job}?log_from=${from}`);
        if (j.log.length) { log.textContent += j.log.join("\n") + "\n"; log.scrollTop = log.scrollHeight; from = j.log_len; }
        out.querySelector(".ptext").textContent = j.state === "queued" ? "Waiting for the engine…" : `Running · ${fmt(j.elapsed, 0)} s`;
        if (j.state === "done") { out.querySelector(".ptext").textContent = `Finished in ${fmt(j.elapsed / 60, 1)} min · results in ${j.result.folder}`; showComparison(script, j.result, out); break; }
        if (j.state === "error") { out.querySelector(".ptext").textContent = "Stopped: " + j.error; break; }
        await new Promise((r) => setTimeout(r, 1500));
      }
    } catch (e) { out.querySelector(".ptext").textContent = "Could not run: " + e.message; }
    b.dataset.running = "0"; updateButtons();
  }));

  function showComparison(script, res, out) {
    const E = window.TD_DEMO && TD_DEMO.expected;
    if (!E) return;
    if (script === "reproduce" && res["per_fold.csv"]) {
      const rows = res["per_fold.csv"];
      let ok = true;
      const html = rows.map((r) => {
        const e = E.reproduce_per_fold[r.fold] || {};
        const same = +r.tp === e.tp && +r.fp === e.fp && +r.fn === e.fn;
        ok = ok && same;
        return `<tr><td>${esc(r.fold)}</td><td>${esc(r.tp)} / ${esc(r.fp)} / ${esc(r.fn)}</td><td>${e.tp} / ${e.fp} / ${e.fn}</td><td>${fmt(+r.object_f1, 3)}</td><td class="${same ? "check-ok" : "check-bad"}">${same ? "match" : "differs"}</td></tr>`;
      }).join("");
      out.insertAdjacentHTML("beforeend", `<h4>${ok ? "Every fold matches the expected counts" : "Some folds differ from the expected counts (expected on a GPU; see the tutorial)"}</h4>
        <div class="table-wrap"><table class="cols"><thead><tr><th>Fold</th><th>TP / FP / FN, this run</th><th>expected</th><th>F1</th><th></th></tr></thead><tbody>${html}</tbody></table></div>`);
    }
    if (script === "measure" && res["per_group.csv"]) {
      const rows = res["per_group.csv"].filter((r) => r.source !== "automated+merge");
      const html = rows.map((r) => {
        const e = (E.measure_per_group || []).find((x) => x.group === r.group && x.source === r.source) || {};
        const same = +r.columns === e.columns && Math.abs(+r.width_median - e.width_median) < 0.05;
        return `<tr><td>${esc(r.group)}</td><td>${esc(r.source)}</td><td>${esc(r.columns)}</td><td>${fmt(+r.width_median, 1)} ${esc(r.unit)}</td><td>${fmt(+r.area_fraction_mean, 3)}</td><td class="${same ? "check-ok" : "check-bad"}">${same ? "match" : "differs"}</td></tr>`;
      }).join("");
      out.insertAdjacentHTML("beforeend", `<h4>Per specimen group</h4><div class="table-wrap"><table class="cols"><thead><tr><th>Group</th><th>Source</th><th>Columns</th><th>Median width</th><th>Area fraction</th><th></th></tr></thead><tbody>${html}</tbody></table></div>`);
    }
  }

  // ------------------------------------------------------------------ guide schematic stripes
  (function stripes() {
    const g = document.getElementById("sch-twins"); if (!g) return;
    let s = "", y = 16;
    while (y < 218) { const x0 = 70 - (y - 10) * 0.03, x1 = 150 + (y - 10) * 0.03; s += `<line x1="${x0}" x2="${x1}" y1="${y}" y2="${y}"/>`; y += 4 + ((y * 7) % 5); }
    y = 14;
    while (y < 218) { s += `<line x1="${168 - (y - 10) * 0.04}" x2="${222 + (y - 10) * 0.04}" y1="${y}" y2="${y}"/>`; y += 5 + ((y * 3) % 6); }
    g.innerHTML = s;
  })();

  // ------------------------------------------------------------------ start
  renderSamples();
  resizeCanvas();
  poll();
})();
