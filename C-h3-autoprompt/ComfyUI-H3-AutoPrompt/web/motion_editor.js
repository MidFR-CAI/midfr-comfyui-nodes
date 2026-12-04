/* H3 AutoPrompt: the Media Loader's Motion tab.
 *
 * Select a subject in a photo (magic wand, lasso or box -- every stroke adds to
 * one selection that stays put until it is cleared; Alt subtracts), then drag
 * it: the first drag records a whole path timed to fill the clip, later drags
 * key the position at the playhead. The selection is kept as a small PNG and
 * the path in fractions of the image, both in the loader state; motion.py
 * renders the real frames from them, at the loader's own duration.
 *
 * The curve here mirrors motion.py (itself ported from h3-motion): centripetal
 * Catmull-Rom through the keys, a monotone cubic through (frame, distance) for
 * the timing, and geometric easing for size. It only drives the preview.
 */

const MASK_SIDE = 512, MAX_BACKING = 2400;
const KEY_COLOR = "#e0a94c", PATH_COLOR = "#7fb2e5", TINT = "#3d9bff";

const CSS = `
.h3m-wrap{display:flex;flex-direction:column;gap:5px;font-size:10px;color:#d7dbe2;}
.h3m-bar{display:flex;gap:5px;align-items:center;flex-wrap:wrap;}
.h3m-btn{background:#2a2f3a;color:#d7dbe2;border:1px solid #3a4150;border-radius:5px;
  padding:3px 8px;font-size:10px;cursor:pointer;}
.h3m-btn.on{background:#1f4f7d;border-color:#3d7fbf;color:#dbeafe;}
.h3m-wrap canvas{display:block;margin:0 auto;border-radius:6px;background:#12151b;cursor:crosshair;touch-action:none;}
.h3m-right{margin-left:auto;}
.h3m-wrap input[type=number]{width:52px;background:#12151b;color:#dde2ea;border:1px solid #2e3440;
  border-radius:4px;padding:2px 4px;font-size:10px;}
.h3m-wrap select{background:#12151b;color:#dde2ea;border:1px solid #2e3440;border-radius:4px;font-size:10px;}
.h3m-note{color:#8890a0;line-height:1.4;}
`;
if (!document.getElementById("h3m-css")) {
  document.head.append(Object.assign(document.createElement("style"), { id: "h3m-css", textContent: CSS }));
}

/* Same rule as structured_loader.frames_for: seconds at 24 fps, up to 17k + 5. */
export function framesFor(seconds) {
  const n = Math.max(5, Math.round((seconds || 10) * 24));
  return n + (5 - n % 17 + 17) % 17;
}

/* A photo in the tab puts the loader in Motion mode; a selection and a path on
 * top of it make there something to render. */
export const motionEnabled = (mo) => !!mo?.image?.file;
export const motionActive = (mo) => !!(mo?.image?.file && mo.mask && (mo.keys || []).length > 1);

/* ---- curve (mirrors motion.py) ----------------------------------------- */

const dist = (a, b) => Math.hypot(b.x - a.x, b.y - a.y);
function catmullRom(p0, p1, p2, p3, u) {
  if (u <= 0) return { ...p1 };
  if (u >= 1) return { ...p2 };
  const knot = (a, b) => Math.max(1e-6, dist(a, b) ** 0.5);
  const t1 = knot(p0, p1), t2 = t1 + knot(p1, p2), t3 = t2 + knot(p2, p3), t = t1 + u * (t2 - t1);
  const lerp = (a, b, ta, tb) => ({ x: ((tb - t) * a.x + (t - ta) * b.x) / (tb - ta),
                                    y: ((tb - t) * a.y + (t - ta) * b.y) / (tb - ta) });
  const a1 = lerp(p0, p1, 0, t1), a2 = lerp(p1, p2, t1, t2), a3 = lerp(p2, p3, t2, t3);
  return lerp(lerp(a1, a2, 0, t2), lerp(a2, a3, t1, t3), t1, t2);
}
function segmentPoint(pts, i, u) {
  const p1 = pts[i], p2 = pts[i + 1];
  const p0 = i > 0 ? pts[i - 1] : { x: 2 * p1.x - p2.x, y: 2 * p1.y - p2.y };
  const p3 = i < pts.length - 2 ? pts[i + 2] : { x: 2 * p2.x - p1.x, y: 2 * p2.y - p1.y };
  return catmullRom(p0, p1, p2, p3, u);
}
function monotone(xs, ys) {
  const n = xs.length;
  if (n === 1) return () => ys[0];
  const sec = xs.slice(1).map((x, i) => (ys[i + 1] - ys[i]) / (x - xs[i]));
  const m = xs.map((_, i) => i === 0 ? sec[0] : i === n - 1 ? sec[n - 2] : (sec[i - 1] + sec[i]) / 2);
  for (let i = 0; i < n - 1; i++) {
    if (Math.abs(sec[i]) < 1e-9) { m[i] = 0; m[i + 1] = 0; continue; }
    if (i > 0 && sec[i - 1] * sec[i] <= 0) m[i] = 0;
    const a = m[i] / sec[i], b = m[i + 1] / sec[i], r = Math.hypot(a, b);
    if (r > 3) { m[i] = a * 3 / r * sec[i]; m[i + 1] = b * 3 / r * sec[i]; }
  }
  return (x) => {
    if (x <= xs[0]) return ys[0];
    if (x >= xs[n - 1]) return ys[n - 1];
    let i = 0;
    while (x >= xs[i + 1]) i++;
    const h = xs[i + 1] - xs[i], t = (x - xs[i]) / h, t2 = t * t, t3 = t2 * t;
    const y = (2 * t3 - 3 * t2 + 1) * ys[i] + (t3 - 2 * t2 + t) * h * m[i]
      + (-2 * t3 + 3 * t2) * ys[i + 1] + (t3 - t2) * h * m[i + 1];
    return Math.min(Math.max(y, Math.min(ys[i], ys[i + 1])), Math.max(ys[i], ys[i + 1]));
  };
}
function linear(xs, ys) {
  return (x) => {
    if (x <= xs[0]) return ys[0];
    if (x >= xs[xs.length - 1]) return ys[ys.length - 1];
    let i = 0;
    while (x >= xs[i + 1]) i++;
    return ys[i] + (ys[i + 1] - ys[i]) * (x - xs[i]) / (xs[i + 1] - xs[i]);
  };
}
const scaleBetween = (a, b, u) => a * b > 0 ? a * (b / a) ** u : a + (b - a) * u;
const scaleSpan = (a, b) => {
  const ax = (p, q) => p * q > 0 ? Math.log(q / p) : q - p;
  return Math.hypot(ax(a.sx, b.sx), ax(a.sy, b.sy));
};

/* keys in pixels of the view. */
function buildCurve(keys, isLinear) {
  const pts = [], keyPt = [];
  for (const k of keys) {
    const last = pts[pts.length - 1];
    if (!last || last.x !== k.x || last.y !== k.y) pts.push({ x: k.x, y: k.y });
    keyPt.push(pts.length - 1);
  }
  const samples = [{ ...pts[0], seg: 0, u: 0, len: 0 }], ptLen = [0];
  for (let i = 0; i < pts.length - 1; i++) {
    const count = 2 ** Math.ceil(Math.log2(Math.min(Math.max(dist(pts[i], pts[i + 1]) / 4, 8), 256)));
    for (let s = 1; s <= count; s++) {
      const u = s / count, p = segmentPoint(pts, i, u), prev = samples[samples.length - 1];
      samples.push({ ...p, seg: i, u, len: prev.len + dist(prev, p) });
    }
    ptLen.push(samples[samples.length - 1].len);
  }
  const length = samples[samples.length - 1].len;
  const xs = keys.map((k) => k.frame), end = xs[xs.length - 1];
  const timing = (isLinear ? linear : monotone)(xs, keyPt.map((i) => ptLen[i]));
  const scales = keys.map((k) => ({ sx: k.sx ?? 1, sy: k.sy ?? 1 }));
  const spans = [0];
  for (let i = 1; i < scales.length; i++) spans.push(spans[i - 1] + scaleSpan(scales[i - 1], scales[i]));
  const progress = (isLinear ? linear : monotone)(xs, spans);
  const clampF = (f) => Math.min(Math.max(f, 0), end);
  function pointAt(target) {
    if (target <= 0 || samples.length === 1) return { ...pts[0] };
    if (target >= length) return { ...pts[pts.length - 1] };
    let lo = 1, hi = samples.length - 1;
    while (lo < hi) { const mid = (lo + hi) >> 1; if (samples[mid].len < target) lo = mid + 1; else hi = mid; }
    const a = samples[lo - 1], b = samples[lo], fr = (target - a.len) / (b.len - a.len);
    const su = a.seg === b.seg ? a.u : 0;
    return segmentPoint(pts, b.seg, su + fr * (b.u - su));
  }
  function scaleAt(f) {
    f = clampF(f);
    let i = 0;
    while (i < xs.length - 2 && f >= xs[i + 1]) i++;
    if (f >= xs[xs.length - 1] || spans[i + 1] === spans[i]) return scales[f >= xs[i + 1] ? i + 1 : i];
    const u = Math.min(Math.max((progress(f) - spans[i]) / (spans[i + 1] - spans[i]), 0), 1);
    const a = scales[i], b = scales[i + 1];
    return { sx: scaleBetween(a.sx, b.sx, u), sy: scaleBetween(a.sy, b.sy, u) };
  }
  return { position: (f) => pointAt(timing(clampF(f))), scaleAt };
}

/* Ramer-Douglas-Peucker on recorded drag samples, keeping their times. */
function simplify(pts, eps) {
  if (pts.length < 3) return pts;
  const a = pts[0], b = pts[pts.length - 1];
  let far = 0, idx = 0;
  for (let i = 1; i < pts.length - 1; i++) {
    const p = pts[i], dx = b.x - a.x, dy = b.y - a.y, len = Math.hypot(dx, dy) || 1;
    const d = Math.abs(dy * p.x - dx * p.y + b.x * a.y - b.y * a.x) / len;
    if (d > far) { far = d; idx = i; }
  }
  if (far <= eps) return [a, b];
  return [...simplify(pts.slice(0, idx + 1), eps).slice(0, -1), ...simplify(pts.slice(idx), eps)];
}

/* ---- the tab ----------------------------------------------------------- */

/* `ui` is the loader's own { el, dropZone, viewURL }, so this file needs nothing
 * from structured_loader.js and the two can't import each other in a circle. */
export function motionSection(state, commit, rerender, ui) {
  const { el, dropZone, viewURL } = ui;
  state.motion = state.motion || {};
  const mo = state.motion;
  mo.keys ||= []; mo.timing ||= "smooth";
  const wrap = el("div", { class: "h3m-wrap" });

  if (!mo.image?.file) {
    wrap.append(el("div", { class: "h3s-cnote" },
      "Pick a photo, select what should move, then drag it along its path. The photo becomes "
      + "the first frame and the dragged cut-out a motion guide for H3. Describe the shot in "
      + "the prompt node as usual: the prompt enhancer works out the rest."),
      el("div", { class: "h3s-outfitlist" },
        dropZone({ label: "Photo", accept: "picture", value: null,
          onSet: (v) => { mo.image = v; mo.mask = null; mo.keys = []; commit(); rerender(); },
          onRemove: () => {}, onEdit: commit })));
    return wrap;
  }

  // The clip length is the loader's duration; keys recorded at another length
  // are stretched to fit, as motion.py does at run time.
  const frames = framesFor(state.duration_seconds);
  if (mo.frames && mo.frames !== frames) {
    const k = (frames - 1) / (mo.frames - 1);
    mo.keys.forEach((key, i) => { if (i) key.frame = Math.min(frames - 1, Math.max(i, Math.round(key.frame * k))); });
  }
  mo.frames = frames;

  const img = new Image();
  const view = el("canvas", { width: 600, height: 200 });
  const ctx = view.getContext("2d");
  const mask = document.createElement("canvas");      // selection: opaque = selected
  const cut = document.createElement("canvas");       // the photo through the selection
  const tint = document.createElement("canvas");      // the selection as an overlay
  let pixels = null;                                  // the photo at mask size, for the wand
  let tool = mo.mask ? "move" : "wand", tolerance = 24, playhead = 0, selected = null, playing = false;
  let drag = null;

  const status = el("span", { class: "h3m-note" });
  const timeline = el("input", { type: "range", min: 0, max: frames - 1, value: 0, style: { flex: "1" },
    oninput: (e) => { playhead = +e.target.value; selectAtPlayhead(); draw(); } });
  const frameLbl = el("span", { style: { minWidth: "120px", textAlign: "right" } });
  const keyBar = el("div", { class: "h3m-bar" });
  const tools = el("div", { class: "h3m-bar" });

  const W = () => view.width, H = () => view.height;
  // Canvas pixels per on-screen pixel: line widths and handles are sized on screen.
  const dp = () => view.width / (view.clientWidth || view.width);

  /* Sizes the canvas to the largest box of the photo's shape that fits the tab
   * without scrolling, backed at screen resolution (never beyond the photo's own
   * pixels by more than is useful) so it isn't a blurry stretch of a small bitmap. */
  function fit() {
    const body = wrap.parentElement;
    if (!body || !img.naturalWidth) return;
    const style = getComputedStyle(body);
    const pad = (a, b) => parseFloat(style[a]) + parseFloat(style[b]);
    const availW = body.clientWidth - pad("paddingLeft", "paddingRight");
    const availH = body.clientHeight - pad("paddingTop", "paddingBottom") - (wrap.offsetHeight - view.offsetHeight);
    const k = Math.min(availW / img.naturalWidth, Math.max(120, availH) / img.naturalHeight);
    const cw = Math.max(1, Math.floor(img.naturalWidth * k)), ch = Math.max(1, Math.floor(img.naturalHeight * k));
    view.style.width = `${cw}px`; view.style.height = `${ch}px`;
    const res = Math.min(2 * (window.devicePixelRatio || 1), MAX_BACKING / Math.max(cw, ch));
    const bw = Math.round(cw * res), bh = Math.round(ch * res);
    if (bw !== view.width || bh !== view.height) { view.width = bw; view.height = bh; }
    draw();
  }
  const toPx = (k) => ({ ...k, x: k.x * W(), y: k.y * H() });
  const curve = () => mo.keys.length ? buildCurve(mo.keys.map(toPx), mo.timing === "linear") : null;
  const mctx = () => mask.getContext("2d", { willReadFrequently: true });

  /* Rebuilds everything derived from the selection, re-anchors the path on its
   * new centre, and stores it. An empty selection clears the path too. */
  function selectionChanged() {
    const data = mctx().getImageData(0, 0, mask.width, mask.height).data;
    let x0 = mask.width, y0 = mask.height, x1 = -1, y1 = -1;
    for (let y = 0, i = 3; y < mask.height; y++) {
      for (let x = 0; x < mask.width; x++, i += 4) {
        if (data[i] > 127) { if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y; }
      }
    }
    if (x1 < 0) { mo.mask = null; mo.keys = []; }
    else {
      const ax = (x0 + x1 + 1) / 2 / mask.width, ay = (y0 + y1 + 1) / 2 / mask.height;
      if (mo.keys.length) {
        const dx = ax - mo.keys[0].x, dy = ay - mo.keys[0].y;
        mo.keys.forEach((k) => { k.x += dx; k.y += dy; });
      } else mo.keys = [{ frame: 0, x: ax, y: ay, sx: 1, sy: 1 }];
      const out = document.createElement("canvas");
      out.width = mask.width; out.height = mask.height;
      const o = out.getContext("2d");
      o.fillStyle = "#000"; o.fillRect(0, 0, out.width, out.height); o.drawImage(mask, 0, 0);
      mo.mask = out.toDataURL("image/png");
    }
    derive(); commit(); renderTools(); selectAtPlayhead(); draw();
  }

  function derive() {
    const through = (c, paint) => {
      c.width = mask.width; c.height = mask.height;
      const g = c.getContext("2d");
      paint(g, c); g.globalCompositeOperation = "destination-in"; g.drawImage(mask, 0, 0);
    };
    // The cut-out is the photo at full size, so the moved preview stays sharp.
    cut.width = img.naturalWidth; cut.height = img.naturalHeight;
    const cg = cut.getContext("2d");
    cg.drawImage(img, 0, 0);
    cg.globalCompositeOperation = "destination-in"; cg.drawImage(mask, 0, 0, cut.width, cut.height);
    through(tint, (g, c) => { g.fillStyle = TINT; g.fillRect(0, 0, c.width, c.height); });
  }

  /* Photoshop's magic wand: the connected region within `tolerance` of the
   * clicked colour (largest channel difference), added to or cut from the mask. */
  function wand(px, py, subtract) {
    const w = mask.width, h = mask.height, src = pixels.data;
    const sx = Math.min(w - 1, Math.max(0, Math.floor(px))), sy = Math.min(h - 1, Math.max(0, Math.floor(py)));
    const s = (sy * w + sx) * 4, r0 = src[s], g0 = src[s + 1], b0 = src[s + 2];
    const m = mctx().getImageData(0, 0, w, h), seen = new Uint8Array(w * h), stack = [sy * w + sx];
    seen[sy * w + sx] = 1;
    while (stack.length) {
      const p = stack.pop(), i = p * 4;
      if (Math.max(Math.abs(src[i] - r0), Math.abs(src[i + 1] - g0), Math.abs(src[i + 2] - b0)) > tolerance) continue;
      m.data[i] = m.data[i + 1] = m.data[i + 2] = 255; m.data[i + 3] = subtract ? 0 : 255;
      const x = p % w, y = (p - x) / w;
      if (x > 0 && !seen[p - 1]) { seen[p - 1] = 1; stack.push(p - 1); }
      if (x < w - 1 && !seen[p + 1]) { seen[p + 1] = 1; stack.push(p + 1); }
      if (y > 0 && !seen[p - w]) { seen[p - w] = 1; stack.push(p - w); }
      if (y < h - 1 && !seen[p + w]) { seen[p + w] = 1; stack.push(p + w); }
    }
    mctx().putImageData(m, 0, 0);
  }

  /* A lasso loop or a box, in mask pixels. */
  function fillShape(points, subtract) {
    const g = mctx();
    g.save();
    g.globalCompositeOperation = subtract ? "destination-out" : "source-over";
    g.fillStyle = "#fff"; g.beginPath();
    points.forEach((p, i) => i ? g.lineTo(p.x, p.y) : g.moveTo(p.x, p.y));
    g.closePath(); g.fill(); g.restore();
  }

  function placement(f) {
    const cv = curve();
    if (!cv) return null;
    const a = toPx(mo.keys[0]), p = cv.position(f), s = cv.scaleAt(f);
    return { ax: a.x, ay: a.y, ox: p.x - a.x, oy: p.y - a.y, sx: s.sx, sy: s.sy };
  }

  function draw() {
    ctx.clearRect(0, 0, W(), H());
    if (!img.naturalWidth) return;
    const u = dp();
    // Enlarged pixel art keeps hard pixels; anything shrunk is smoothed properly.
    ctx.imageSmoothingEnabled = W() < img.naturalWidth * 1.5;
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(img, 0, 0, W(), H());
    if (mo.mask) {
      const pl = placement(playhead);
      if (pl && (pl.ox || pl.oy || pl.sx !== 1 || pl.sy !== 1)) {
        ctx.save(); ctx.globalAlpha = 0.6; ctx.filter = "brightness(0)";
        ctx.drawImage(tint, 0, 0, W(), H()); ctx.restore();
        ctx.save();
        ctx.translate(pl.ax + pl.ox, pl.ay + pl.oy); ctx.scale(pl.sx, pl.sy); ctx.translate(-pl.ax, -pl.ay);
        ctx.drawImage(cut, 0, 0, W(), H());
        ctx.globalAlpha = 0.25; ctx.drawImage(tint, 0, 0, W(), H());
        ctx.restore();
      } else {
        ctx.save(); ctx.globalAlpha = 0.4; ctx.drawImage(tint, 0, 0, W(), H()); ctx.restore();
      }
    }
    const cv = curve();
    if (cv && mo.keys.length > 1) {
      ctx.beginPath();
      for (let f = 0; f < frames; f++) { const p = cv.position(f); f ? ctx.lineTo(p.x, p.y) : ctx.moveTo(p.x, p.y); }
      ctx.strokeStyle = PATH_COLOR; ctx.lineWidth = 2 * u; ctx.stroke();
      mo.keys.forEach((k, i) => {
        const p = toPx(k);
        ctx.save(); ctx.translate(p.x, p.y); ctx.rotate(Math.PI / 4);
        ctx.fillStyle = i === selected ? "#ffffff" : KEY_COLOR; ctx.fillRect(-4 * u, -4 * u, 8 * u, 8 * u); ctx.restore();
      });
    }
    if (drag?.points) {
      ctx.beginPath();
      drag.points.forEach((p, i) => i ? ctx.lineTo(p.x, p.y) : ctx.moveTo(p.x, p.y));
      if (drag.kind !== "record") ctx.closePath();
      ctx.strokeStyle = drag.subtract ? "#ff6b6b" : KEY_COLOR; ctx.lineWidth = 1.5 * u;
      ctx.setLineDash(drag.kind === "record" ? [] : [4 * u, 3 * u]); ctx.stroke(); ctx.setLineDash([]);
    }
    frameLbl.textContent = `frame ${playhead} / ${frames - 1}  (${(playhead / 24).toFixed(2)}s)`;
  }

  function selectAtPlayhead() {
    const i = mo.keys.findIndex((k) => k.frame === playhead);
    selected = i >= 0 ? i : null;
    renderKeyBar();
  }

  function setKey(frame, x, y) {
    const i = mo.keys.findIndex((k) => k.frame === frame);
    if (i === 0) return;                      // frame 0 is the photo
    if (i > 0) { mo.keys[i].x = x; mo.keys[i].y = y; return; }
    const s = curve()?.scaleAt(frame) || { sx: 1, sy: 1 };
    mo.keys.push({ frame, x, y, sx: s.sx, sy: s.sy });
    mo.keys.sort((a, b) => a.frame - b.frame);
  }

  /* A drag of any duration fills the clip from the playhead to the end; pauses
   * and speed changes keep their proportions. */
  function recordPath(samples) {
    // One sample far from both its neighbours, which are close to each other, is a
    // pointer glitch and not a move: left in, it throws the subject across (or
    // out of) the frame for a single key.
    const far = 0.2 * Math.hypot(W(), H()), near = 0.08 * Math.hypot(W(), H());
    samples = samples.filter((p, i) => i === 0 || i === samples.length - 1
      || !(dist(samples[i - 1], p) > far && dist(p, samples[i + 1]) > far
           && dist(samples[i - 1], samples[i + 1]) < near));
    const pts = simplify(samples, 6 * dp());
    const t0 = pts[0].t, span = Math.max(1, pts[pts.length - 1].t - t0);
    const last = frames - 1, room = last - playhead;
    let prev = playhead;
    for (let i = 1; i < pts.length; i++) {
      let f = Math.round(playhead + (pts[i].t - t0) / span * room);
      f = Math.min(Math.max(f, prev + 1), last - (pts.length - 1 - i));
      if (f <= prev) continue;
      setKey(f, pts[i].x / W(), pts[i].y / H());
      prev = f;
    }
  }

  const evPos = (e) => {
    const b = view.getBoundingClientRect();
    return { x: (e.clientX - b.left) * W() / b.width, y: (e.clientY - b.top) * H() / b.height };
  };
  const toMask = (p) => ({ x: p.x * mask.width / W(), y: p.y * mask.height / H() });

  view.addEventListener("pointerdown", (e) => {
    if (!img.naturalWidth) return;
    e.preventDefault(); e.stopPropagation();
    view.setPointerCapture(e.pointerId);
    const p = evPos(e), subtract = e.altKey;
    if (tool === "wand") {
      const m = toMask(p);
      wand(m.x, m.y, subtract); selectionChanged();
    } else if (tool === "lasso" || tool === "box") {
      drag = { kind: tool, subtract, start: p, points: [p] };
    } else if (mo.mask) {
      const pl = placement(playhead), now = { x: pl.ax + pl.ox, y: pl.ay + pl.oy };
      const record = mo.keys.length === 1 && playhead === 0;
      drag = { kind: record ? "record" : "key", grab: { x: p.x - now.x, y: p.y - now.y },
               t0: performance.now(), points: record ? [{ ...now, t: 0 }] : null };
    }
  });
  view.addEventListener("pointermove", (e) => {
    if (!drag) return;
    const p = evPos(e);
    if (drag.kind === "lasso") drag.points.push(p);
    else if (drag.kind === "box") {
      const s = drag.start;
      drag.points = [s, { x: p.x, y: s.y }, p, { x: s.x, y: p.y }];
    } else {
      const a = { x: p.x - drag.grab.x, y: p.y - drag.grab.y };
      if (drag.kind === "record") drag.points.push({ ...a, t: performance.now() - drag.t0 });
      else { setKey(playhead, a.x / W(), a.y / H()); selectAtPlayhead(); }
    }
    draw();
  });
  view.addEventListener("pointerup", () => {
    if (!drag) return;
    const d = drag;
    drag = null;
    if (d.kind === "lasso" || d.kind === "box") {
      if (d.points.length > 2) { fillShape(d.points.map(toMask), d.subtract); selectionChanged(); return; }
    } else {
      if (d.kind === "record" && d.points.length > 2) recordPath(d.points);
      commit(); renderTools(); selectAtPlayhead();
    }
    draw();
  });

  function renderTools() {
    const btn = (t, label, title) => el("button", { class: "h3m-btn" + (tool === t ? " on" : ""), title,
      onclick: () => { tool = t; renderTools(); } }, label);
    tools.replaceChildren(
      btn("wand", "✨ wand", "Click to select the connected area of similar colour. Each click adds "
        + "to the selection; hold Alt to remove."),
      el("input", { type: "number", min: 0, max: 255, value: tolerance,
        title: "Wand tolerance: how different a colour may be and still be selected (0–255).",
        onchange: (e) => { tolerance = Math.max(0, Math.min(255, +e.target.value || 0)); } }),
      btn("lasso", "➰ lasso", "Draw around an area to add it to the selection; hold Alt to remove."),
      btn("box", "▭ box", "Drag a box to add it to the selection; hold Alt to remove."),
      btn("move", "✥ move", "Drag the selection. With no path yet and the playhead at 0, the drag "
        + "records the whole path; otherwise it keys the position at the playhead."),
      el("button", { class: "h3m-btn", title: "Deselect everything. The path is removed with it.",
        onclick: () => { mctx().clearRect(0, 0, mask.width, mask.height); tool = "wand"; selectionChanged(); } },
        "clear selection"),
      el("button", { class: "h3m-btn", title: "Remove the path and keep the selection.",
        onclick: () => { mo.keys = mo.keys.slice(0, 1); playhead = 0; timeline.value = 0;
                         commit(); renderTools(); selectAtPlayhead(); draw(); } }, "clear path"),
      el("select", { title: "Smooth eases in and out of every key; linear keeps a constant speed.",
        onchange: (e) => { mo.timing = e.target.value; commit(); draw(); } },
        ...["smooth", "linear"].map((v) => el("option", { value: v, selected: mo.timing === v }, v))),
      el("button", { class: "h3m-btn h3m-right", title: "Remove this photo, its selection and its path.",
        onclick: () => { mo.image = null; mo.mask = null; mo.keys = []; commit(); rerender(); } },
        "\u2715 remove image"));
    status.textContent = !mo.mask ? "Select the subject: wand, lasso or box. Strokes add up."
      : mo.keys.length < 2 ? "Switch to move and drag the subject to record its path."
      : `Path set: ${mo.keys.length - 1} key(s) over ${(frames / 24).toFixed(1)} s.`;
  }

  function renderKeyBar() {
    const k = selected != null ? mo.keys[selected] : null;
    if (!k || selected === 0) {
      keyBar.replaceChildren(el("span", { class: "h3m-note" },
        mo.keys.length > 1 ? "Scrub to a ◆ key to set its size or flip it." : ""));
      return;
    }
    const num = (field, title) => el("input", { type: "number", step: 0.05, value: Math.abs(k[field] ?? 1), title,
      onchange: (e) => { const v = Math.max(0.05, Math.min(4, +e.target.value || 1));
                         k[field] = Math.sign(k[field] ?? 1) * v; commit(); draw(); } });
    keyBar.replaceChildren(
      el("span", { style: { color: KEY_COLOR, fontWeight: "700" } }, `key @ ${k.frame}`),
      el("span", { class: "h3m-note" }, "width ×"), num("sx", "Horizontal size at this key (0.05–4)."),
      el("span", { class: "h3m-note" }, "height ×"), num("sy", "Vertical size at this key."),
      el("button", { class: "h3m-btn", title: "Mirror left-right: a crude turn.",
        onclick: () => { k.sx = -(k.sx ?? 1); commit(); draw(); } }, "flip ↔"),
      el("button", { class: "h3m-btn", title: "Mirror top-bottom.",
        onclick: () => { k.sy = -(k.sy ?? 1); commit(); draw(); } }, "flip ↕"),
      el("button", { class: "h3m-btn", title: "Delete this key.",
        onclick: () => { mo.keys.splice(selected, 1); selected = null; commit(); renderTools(); renderKeyBar(); draw(); } },
        "✕ key"));
  }

  const playBtn = el("button", { class: "h3m-btn", onclick: () => {
    playing = !playing; playBtn.textContent = playing ? "■" : "▶";
    let last = performance.now();
    const step = (now) => {
      if (!playing || !view.isConnected) return;
      if (now - last >= 1000 / 24) { last = now; playhead = (playhead + 1) % frames; timeline.value = playhead; draw(); }
      requestAnimationFrame(step);
    };
    if (playing) requestAnimationFrame(step); else selectAtPlayhead();
  } }, "▶");

  /* Jumps the playhead to the previous or next key, so a key can be reached (and
   * deleted) even when it has ended up outside the picture. */
  const jump = (dir) => {
    const fs = mo.keys.map((k) => k.frame);
    const to = dir < 0 ? Math.max(...fs.filter((f) => f < playhead), 0)
                       : Math.min(...fs.filter((f) => f > playhead), frames - 1);
    playhead = to; timeline.value = to; selectAtPlayhead(); draw();
  };
  const prevKey = el("button", { class: "h3m-btn", title: "Jump to the previous key.", onclick: () => jump(-1) }, "◀◆");
  const nextKey = el("button", { class: "h3m-btn", title: "Jump to the next key.", onclick: () => jump(1) }, "◆▶");

  wrap.append(tools, view, el("div", { class: "h3m-bar" }, playBtn, prevKey, nextKey, timeline, frameLbl),
    el("div", { class: "h3m-bar" }, keyBar, el("span", { style: { flex: "1" } }), status));
  new ResizeObserver(fit).observe(wrap);

  img.onload = () => {
    const k = MASK_SIDE / Math.max(img.naturalWidth, img.naturalHeight);
    mask.width = Math.max(1, Math.round(img.naturalWidth * k));
    mask.height = Math.max(1, Math.round(img.naturalHeight * k));
    const probe = document.createElement("canvas");
    probe.width = mask.width; probe.height = mask.height;
    const pg = probe.getContext("2d", { willReadFrequently: true });
    pg.drawImage(img, 0, 0, probe.width, probe.height);
    pixels = pg.getImageData(0, 0, probe.width, probe.height);
    const ready = () => { derive(); renderTools(); selectAtPlayhead(); fit(); };
    if (!mo.mask) { ready(); return; }
    const saved = new Image();          // white-on-black PNG back to an alpha mask
    saved.onload = () => {
      const g = mctx();
      g.drawImage(saved, 0, 0, mask.width, mask.height);
      const d = g.getImageData(0, 0, mask.width, mask.height);
      for (let i = 0; i < d.data.length; i += 4) { d.data[i + 3] = d.data[i] > 127 ? 255 : 0; d.data[i] = d.data[i + 1] = d.data[i + 2] = 255; }
      g.putImageData(d, 0, 0);
      ready();
    };
    saved.src = mo.mask;
  };
  img.src = viewURL(mo.image.file);
  renderTools(); renderKeyBar();
  return wrap;
}
