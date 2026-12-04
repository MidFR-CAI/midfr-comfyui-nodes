"""
video_style.py -- learns a look from a style reference clip.

After StyleLoom's study pipeline (slice into shots -> read each shot -> distill a
"style bible"), cut down to what transfers to a single H3 generation: the grade
and palette, the light, the camera language and the cut pacing. Everything here
is measured from pixels, so it works with no model at all.

Only the look is learned. Who and what is in the clip is never described --
StyleLoom's rule too: reference footage is for style, not identity.
"""

from __future__ import annotations

import os
from typing import List, Optional

import numpy as np

try:
    import cv2
except ImportError:  # optional: the Video Style tab needs it, nothing else does
    cv2 = None

try:                       # available inside ComfyUI, absent in bare tests
    import folder_paths
except ImportError:        # pragma: no cover
    folder_paths = None

SAMPLE_FPS = 4.0
MAX_SAMPLES = 480
CUT_CORRELATION = 0.55
MIN_SHOT_S = 0.5
SHEET_FRAMES = 6

_HUES = [(15, "red"), (40, "orange"), (65, "amber"), (90, "yellow"), (150, "green"),
         (190, "teal"), (250, "blue"), (290, "violet"), (335, "magenta"), (360, "red")]


def _color_name(bgr) -> str:
    b, g, r = (float(x) for x in bgr)
    hsv = cv2.cvtColor(np.uint8([[[b, g, r]]]), cv2.COLOR_BGR2HSV)[0, 0]
    hue, sat, val = hsv[0] * 2.0, hsv[1] / 255.0, hsv[2] / 255.0
    if val < 0.16:
        return "near-black"
    if sat < 0.14:
        return "off-white" if val > 0.82 else "grey" if val > 0.35 else "charcoal"
    name = next(n for limit, n in _HUES if hue < limit)
    shade = "deep " if val < 0.4 else "pale " if val > 0.85 and sat < 0.45 else ""
    if sat < 0.35 and not shade:
        shade = "muted "
    return shade + name


def _camera_word(dx: float, dy: float, jitter: float) -> str:
    """Per-shot camera from the mean frame-to-frame shift (fractions of the frame
    per second). Only translation is measured: push-ins and zooms read as static."""
    speed = (dx * dx + dy * dy) ** 0.5
    if jitter > 0.06 and speed < 0.12:
        return "handheld"
    if speed < 0.02:
        return "locked-off"
    pace = "slow" if speed < 0.08 else "steady" if speed < 0.25 else "fast"
    if abs(dx) >= abs(dy):
        return f"{pace} pan to the {'left' if dx > 0 else 'right'}"
    return f"{pace} tilt {'up' if dy > 0 else 'down'}"


def study(path: str) -> dict:
    """Measures the clip. Returns plain data the loader keeps in its state."""
    if cv2 is None:
        raise RuntimeError("Video Style needs OpenCV: pip install opencv-python")
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f"could not open style video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration = total / fps if total else 0.0
    step = max(1, int(round(fps / SAMPLE_FPS)))
    if total and total / step > MAX_SAMPLES:
        step = int(np.ceil(total / MAX_SAMPLES))

    small, times, i = [], [], 0
    while True:
        ok = cap.grab()
        if not ok:
            break
        if i % step == 0:
            ok, frame = cap.retrieve()
            if ok:
                h, w = frame.shape[:2]
                small.append(cv2.resize(frame, (160, max(1, round(160 * h / w))),
                                        interpolation=cv2.INTER_AREA))
                times.append(i / fps)
        i += 1
    if not small:
        cap.release()
        raise RuntimeError(f"no frames could be read from {path}")
    duration = duration or times[-1] + step / fps

    hists = []
    for f in small:
        hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256])
        hists.append(cv2.normalize(hist, hist).flatten())
    starts = [0]
    for k in range(1, len(small)):
        if cv2.compareHist(hists[k - 1], hists[k], cv2.HISTCMP_CORREL) < CUT_CORRELATION \
                and times[k] - times[starts[-1]] >= MIN_SHOT_S:
            starts.append(k)
    bounds = list(zip(starts, starts[1:] + [len(small)]))

    shots = []
    for a, b in bounds:
        shifts = []
        for k in range(a + 1, b):
            g0 = cv2.cvtColor(small[k - 1], cv2.COLOR_BGR2GRAY).astype(np.float32)
            g1 = cv2.cvtColor(small[k], cv2.COLOR_BGR2GRAY).astype(np.float32)
            (sx, sy), _resp = cv2.phaseCorrelate(g0, g1)
            dt = times[k] - times[k - 1] or 1.0 / SAMPLE_FPS
            shifts.append((sx / g0.shape[1] / dt, sy / g0.shape[0] / dt))
        if shifts:
            arr = np.array(shifts)
            dx, dy = arr.mean(axis=0)
            jitter = float(np.abs(arr - arr.mean(axis=0)).mean())
        else:
            dx = dy = jitter = 0.0
        end = times[b] if b < len(times) else duration
        shots.append({"start": round(times[a], 2), "end": round(end, 2),
                      "camera": _camera_word(float(dx), float(dy), jitter)})

    pixels = np.concatenate([f.reshape(-1, 3) for f in small[::max(1, len(small) // 24)]])
    pixels = pixels[:: max(1, len(pixels) // 40000)].astype(np.float32)
    _c, labels, centers = cv2.kmeans(pixels, 5, None,
                                     (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0),
                                     2, cv2.KMEANS_PP_CENTERS)
    order = np.argsort(-np.bincount(labels.flatten(), minlength=5))
    palette = []
    for idx in order:
        name = _color_name(centers[idx])
        if name.split()[-1] not in (p.split()[-1] for p in palette):
            palette.append(name)

    stack = np.stack([cv2.cvtColor(f, cv2.COLOR_BGR2HSV) for f in small[::max(1, len(small) // 24)]])
    sat = float(stack[..., 1].mean() / 255.0)
    val = stack[..., 2].astype(np.float32) / 255.0
    rgb = np.stack(small[::max(1, len(small) // 24)]).astype(np.float32)
    warmth = float((rgb[..., 2] - rgb[..., 0]).mean() / 255.0)

    sheet = _contact_sheet(cap, shots, path)
    cap.release()
    return {
        "duration": round(duration, 2),
        "shots": shots,
        "palette": palette[:4],
        "saturation": round(sat, 3),
        "brightness": round(float(val.mean()), 3),
        "contrast": round(float(val.std()), 3),
        "warmth": round(warmth, 3),
        "sheet": sheet,
    }


def _contact_sheet(cap, shots: List[dict], path: str) -> Optional[str]:
    """One frame from the middle of each shot (up to six), tiled, so a VLM reads
    the whole clip's look in a single image. Saved beside ComfyUI's temp files."""
    picks = shots if len(shots) <= SHEET_FRAMES else \
        [shots[round(k * (len(shots) - 1) / (SHEET_FRAMES - 1))] for k in range(SHEET_FRAMES)]
    tiles = []
    for s in picks:
        cap.set(cv2.CAP_PROP_POS_MSEC, (s["start"] + s["end"]) / 2 * 1000.0)
        ok, frame = cap.read()
        if ok:
            h, w = frame.shape[:2]
            tiles.append(cv2.resize(frame, (384, max(1, round(384 * h / w)))))
    if not tiles:
        return None
    th = max(t.shape[0] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 0, th - t.shape[0], 0, 0, cv2.BORDER_CONSTANT) for t in tiles]
    cols = 3 if len(tiles) > 4 else 2 if len(tiles) > 1 else 1
    rows = [tiles[r:r + cols] for r in range(0, len(tiles), cols)]
    rows[-1] += [np.zeros_like(tiles[0])] * (cols - len(rows[-1]))
    grid = np.vstack([np.hstack(r) for r in rows])
    folder = folder_paths.get_temp_directory() if folder_paths else os.path.dirname(path)
    os.makedirs(folder, exist_ok=True)
    out = os.path.join(folder, f"h3_style_{os.path.splitext(os.path.basename(path))[0]}.jpg")
    cv2.imwrite(out, grid)
    return out


def phrases(st: dict) -> dict:
    """The measurements, in the words a prompt uses."""
    sat, con, val, warm = st["saturation"], st["contrast"], st["brightness"], st["warmth"]
    sat_w = "desaturated" if sat < 0.18 else "muted" if sat < 0.32 else "rich" if sat < 0.55 else "vivid, saturated"
    warm_w = "warm" if warm > 0.06 else "cool" if warm < -0.04 else "neutral"
    con_w = "low" if con < 0.17 else "high" if con > 0.27 else "medium"
    key_w = "low-key" if val < 0.33 else "high-key" if val > 0.62 else "mid-key"
    pal = st.get("palette") or []
    palette = (", ".join(pal[:-1]) + " and " + pal[-1]) if len(pal) > 1 else (pal[0] if pal else "")
    light = ("hard, contrasty light with deep shadows" if con_w == "high"
             else "soft, even light with gentle falloff" if con_w == "low"
             else "motivated light with natural falloff")
    if key_w == "low-key":
        light += ", mostly in shadow"
    elif key_w == "high-key":
        light += ", bright and open"

    shots = st.get("shots") or []
    words = [s["camera"] for s in shots]
    common = max(set(words), key=words.count) if words else "locked-off"
    moving = [w for w in words if w not in ("locked-off", common)]
    camera = (f"a {common} camera" if common in ("locked-off", "handheld") else f"the camera in a {common}")
    if moving:
        camera += f", with an occasional {moving[0]}"
    n, dur = len(shots), st.get("duration") or 0.0
    avg = dur / n if n else dur
    if n <= 1:
        pacing = "one continuous take with no cuts"
    else:
        pace = "fast cutting" if avg < 1.5 else "brisk cutting" if avg < 3.0 \
            else "measured cutting" if avg < 6.0 else "long takes"
        pacing = f"{pace}, about {avg:.1f} s per shot ({n} shots in {dur:.1f} s)"
    return {"grade": f"a {sat_w}, {warm_w} grade with {con_w} contrast, {key_w}",
            "palette": f"a palette of {palette}" if palette else "",
            "light": light, "camera": camera, "pacing": pacing}


def style_sentence(cfg: dict, look: str = "") -> str:
    """The learned style as one clause for the prompt. `look` is a VLM's reading
    of the contact sheet when one ran; the measurements always follow it so the
    grade and pacing hold even when the model's wording drifts."""
    st = cfg.get("study")
    if not st:
        return (cfg.get("notes") or "").strip()
    learn = cfg.get("learn") or {}
    p = phrases(st)
    parts = []
    if look:
        parts.append(look.strip().rstrip("."))
    if learn.get("look", True):
        parts += [x for x in (p["grade"], p["palette"], p["light"]) if x]
    if learn.get("camera", True):
        parts.append(f"shot with {p['camera']}")
    if learn.get("pacing", True):
        parts.append(p["pacing"])
    notes = (cfg.get("notes") or "").strip().rstrip(".")
    if notes:
        parts.append(notes)
    return "; ".join(parts)
