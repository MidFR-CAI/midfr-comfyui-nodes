"""
motion.py -- the Media Loader's Motion tab.

After h3-motion (PxTicks): lift a subject out of a photo, drag it along a keyed
path, and let MiniMax H3 animate the shot with Time-to-Move. The tab
(web/motion_editor.js) stores the selection mask and the path in the loader
state. This module renders what Time-to-Move needs from them, at the size and
length being generated: the cut-out moved over the filled background, and a mask
of where the cut-out is in every frame. ttm.py holds the sampler to that guide
for its opening steps, then lets H3 repaint the whole frame so the pasted look
is gone. The photo itself is Shot 1's first frame.

The path math (centripetal Catmull-Rom through the keys, a monotone cubic
through (frame, distance) for timing, geometric scale easing) and the motion
description are ported from h3-motion's packages/shared, so a path reads the
same as it does in that app.
"""

from __future__ import annotations

import base64
import io
import math
import re
from typing import Callable, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

FPS = 24
EDGE_FREEDOM = 16  # px at a 768 short edge the hold mask is eroded by, so H3 can redraw cut edges

# -- path ---------------------------------------------------------------------

Point = Tuple[float, float]


def _dist(a: Point, b: Point) -> float:
    return math.hypot(b[0] - a[0], b[1] - a[1])


def _catmull_rom(p0, p1, p2, p3, u):
    if u <= 0:
        return p1
    if u >= 1:
        return p2
    knot = lambda a, b: max(1e-6, _dist(a, b) ** 0.5)
    t1 = knot(p0, p1)
    t2 = t1 + knot(p1, p2)
    t3 = t2 + knot(p2, p3)
    t = t1 + u * (t2 - t1)

    def lerp(a, b, ta, tb):
        return (((tb - t) * a[0] + (t - ta) * b[0]) / (tb - ta),
                ((tb - t) * a[1] + (t - ta) * b[1]) / (tb - ta))
    a1, a2, a3 = lerp(p0, p1, 0, t1), lerp(p1, p2, t1, t2), lerp(p2, p3, t2, t3)
    return lerp(lerp(a1, a2, 0, t2), lerp(a2, a3, t1, t3), t1, t2)


def _segment_point(points: List[Point], i: int, u: float) -> Point:
    p1, p2 = points[i], points[i + 1]
    p0 = points[i - 1] if i > 0 else (2 * p1[0] - p2[0], 2 * p1[1] - p2[1])
    p3 = points[i + 2] if i < len(points) - 2 else (2 * p2[0] - p1[0], 2 * p2[1] - p1[1])
    return _catmull_rom(p0, p1, p2, p3, u)


def _monotone_cubic(xs: List[float], ys: List[float]) -> Callable[[float], float]:
    n = len(xs)
    if n == 1:
        return lambda x: ys[0]
    sec = [(ys[i + 1] - ys[i]) / (xs[i + 1] - xs[i]) for i in range(n - 1)]
    m = [sec[0]] + [(sec[i - 1] + sec[i]) / 2 for i in range(1, n - 1)] + [sec[-1]]
    for i in range(n - 1):
        if abs(sec[i]) < 1e-9:
            m[i] = m[i + 1] = 0.0
            continue
        if i > 0 and sec[i - 1] * sec[i] <= 0:
            m[i] = 0.0
        a, b = m[i] / sec[i], m[i + 1] / sec[i]
        r = math.hypot(a, b)
        if r > 3:
            m[i], m[i + 1] = a * 3 / r * sec[i], b * 3 / r * sec[i]

    def f(x):
        if x <= xs[0]:
            return ys[0]
        if x >= xs[-1]:
            return ys[-1]
        i = 0
        while x >= xs[i + 1]:
            i += 1
        h = xs[i + 1] - xs[i]
        t = (x - xs[i]) / h
        t2, t3 = t * t, t * t * t
        y = ((2 * t3 - 3 * t2 + 1) * ys[i] + (t3 - 2 * t2 + t) * h * m[i]
             + (-2 * t3 + 3 * t2) * ys[i + 1] + (t3 - t2) * h * m[i + 1])
        return min(max(y, min(ys[i], ys[i + 1])), max(ys[i], ys[i + 1]))
    return f


def _linear(xs: List[float], ys: List[float]) -> Callable[[float], float]:
    def f(x):
        if x <= xs[0]:
            return ys[0]
        if x >= xs[-1]:
            return ys[-1]
        i = 0
        while x >= xs[i + 1]:
            i += 1
        return ys[i] + (ys[i + 1] - ys[i]) * (x - xs[i]) / (xs[i + 1] - xs[i])
    return f


def _scale_between(a: float, b: float, u: float) -> float:
    return a * (b / a) ** u if a * b > 0 else a + (b - a) * u


def _scale_span(a, b) -> float:
    axis = lambda p, q: math.log(q / p) if p * q > 0 else q - p
    return math.hypot(axis(a[0], b[0]), axis(a[1], b[1]))


class Curve:
    """keys: [{"frame", "x", "y", "sx", "sy"}] in pixels, keys[0] at frame 0."""

    def __init__(self, keys: List[dict], linear: bool = False):
        self.keys = keys
        points, key_point = [], []
        for k in keys:
            p = (float(k["x"]), float(k["y"]))
            if not points or points[-1] != p:
                points.append(p)
            key_point.append(len(points) - 1)
        self.points = points
        self.samples = [(points[0][0], points[0][1], 0, 0.0, 0.0)]  # x, y, segment, u, length
        point_len = [0.0]
        for i in range(len(points) - 1):
            count = 2 ** math.ceil(math.log2(min(max(_dist(points[i], points[i + 1]) / 4, 8), 256)))
            for s in range(1, count + 1):
                u = s / count
                p = _segment_point(points, i, u)
                prev = self.samples[-1]
                self.samples.append((p[0], p[1], i, u, prev[4] + _dist((prev[0], prev[1]), p)))
            point_len.append(self.samples[-1][4])
        self.length = self.samples[-1][4]
        self.key_lengths = [point_len[i] for i in key_point]
        xs = [float(k["frame"]) for k in keys]
        self.end = xs[-1]
        self._timing = (_linear if linear else _monotone_cubic)(xs, self.key_lengths)
        scales = [(float(k.get("sx", 1) or 1), float(k.get("sy", 1) or 1)) for k in keys]
        spans = [0.0]
        for i in range(1, len(scales)):
            spans.append(spans[-1] + _scale_span(scales[i - 1], scales[i]))
        progress = (_linear if linear else _monotone_cubic)(xs, spans)

        def scale_at(frame):
            frame = min(max(frame, 0), self.end)
            i = 0
            while i < len(xs) - 2 and frame >= xs[i + 1]:
                i += 1
            if frame >= xs[-1] or spans[i + 1] == spans[i]:
                return scales[i + 1 if frame >= xs[i + 1] else i]
            u = min(max((progress(frame) - spans[i]) / (spans[i + 1] - spans[i]), 0), 1)
            a, b = scales[i], scales[i + 1]
            return (_scale_between(a[0], b[0], u), _scale_between(a[1], b[1], u))
        self.scale_at = scale_at

    def length_at(self, frame: float) -> float:
        return self._timing(min(max(frame, 0), self.end))

    def point_at_length(self, target: float) -> Point:
        if target <= 0 or len(self.samples) == 1:
            return self.points[0]
        if target >= self.length:
            return self.points[-1]
        lo, hi = 1, len(self.samples) - 1
        while lo < hi:
            mid = (lo + hi) >> 1
            if self.samples[mid][4] < target:
                lo = mid + 1
            else:
                hi = mid
        a, b = self.samples[lo - 1], self.samples[lo]
        frac = (target - a[4]) / (b[4] - a[4])
        start_u = a[3] if a[2] == b[2] else 0.0
        return _segment_point(self.points, b[2], start_u + frac * (b[3] - start_u))

    def position_at(self, frame: float) -> Point:
        return self.point_at_length(self.length_at(frame))


# -- motion description ---------------------------------------------------------

_DIRECTIONS = ["to the right", "toward the upper right", "upward", "toward the upper left",
               "to the left", "toward the lower left", "downward", "toward the lower right"]
PAUSE_FRAMES = 12
MAX_MOVES = 3
GROWTH = 1.2


def _describe_scaling(keys: List[dict]) -> List[Tuple[str, str]]:
    scales = [(float(k.get("sx", 1) or 1), float(k.get("sy", 1) or 1)) for k in keys]
    last = scales[-1]
    parts = []
    for axis, phrase, participle in ((0, "turns around", "turning around"),
                                     (1, "flips upside down", "flipping upside down")):
        if any(s[axis] < 0 for s in scales):
            parts.append((phrase, participle) if last[axis] < 0
                         else (phrase + " and back", participle + " and back"))
    sizes = [math.sqrt(abs(s[0] * s[1])) for s in scales]
    end = sizes[-1]
    if end >= GROWTH:
        parts.append(("grows larger", "growing larger"))
    elif end <= 1 / GROWTH:
        parts.append(("shrinks", "shrinking"))
    elif max(sizes) >= GROWTH:
        parts.append(("grows and shrinks back", "growing and shrinking back"))
    elif min(sizes) <= 1 / GROWTH:
        parts.append(("shrinks and grows back", "shrinking and growing back"))
    return parts


def _describe_path(curve: Curve, width: int, height: int, verb: str, bounds=None):
    keys, lengths = curve.keys, curve.key_lengths
    diagonal = math.hypot(width, height)
    if curve.length < diagonal * 0.01:
        return None
    # A wobble: the path turns back on itself at least twice along its main axis.
    xs, ys = [k["x"] for k in keys], [k["y"] for k in keys]
    span_x, span_y = (max(xs) - min(xs)) / width, (max(ys) - min(ys)) / height
    main = ys if span_y * height >= span_x * width else xs
    steps = [b - a for a, b in zip(main, main[1:]) if abs(b - a) > diagonal * 0.01]
    if sum(1 for a, b in zip(steps, steps[1:]) if a * b < 0) >= 2:
        axis, span = ("up and down", span_y) if main is ys else ("from side to side", span_x)
        return f"{verb} {axis} repeatedly" + (" a short way" if span < 0.15 else "")
    moves = []
    for i in range(1, len(keys)):
        if lengths[i] == lengths[i - 1]:
            continue
        if moves and keys[i - 1]["frame"] - moves[-1]["to"] < PAUSE_FRAMES:
            moves[-1]["to"], moves[-1]["end"] = keys[i]["frame"], lengths[i]
        else:
            moves.append({"from": keys[i - 1]["frame"], "to": keys[i]["frame"],
                          "start": lengths[i - 1], "end": lengths[i]})
    if len(moves) > MAX_MOVES:
        return f"{verb} around the frame, pausing along the way"
    phrases = []
    for index, mv in enumerate(moves):
        a, b = curve.point_at_length(mv["start"]), curve.point_at_length(mv["end"])
        path, chord = mv["end"] - mv["start"], _dist(a, b)
        far, far_d = b, chord
        for x, y, _s, _u, ln in curve.samples:
            if mv["start"] <= ln <= mv["end"]:
                d = _dist((x, y), a)
                if d > far_d:
                    far, far_d = (x, y), d
        returns = chord < far_d * 0.4
        target = far if returns else b
        dx, dy = target[0] - a[0], target[1] - a[1]
        direction = _DIRECTIONS[(round(math.atan2(-dy, dx) / (math.pi / 4)) + 8) % 8]
        reach = math.hypot(dx / width, dy / height)
        extent = "a short way" if reach < 0.15 else "across the frame" if reach >= 0.5 else ""
        shape = ("and back" if returns else "along a winding path" if path > chord * 2
                 else "in a wide arc" if path > chord * 1.3 else "")
        seconds = (mv["to"] - mv["from"]) / FPS
        speed = path / seconds / diagonal
        pace = "slowly" if speed < 0.08 else "quickly" if speed > 0.3 else ""
        third = (mv["to"] - mv["from"]) / 3
        early = curve.length_at(mv["from"] + third) - mv["start"]
        late = mv["end"] - curve.length_at(mv["to"] - third)
        from_rest, into_pause = mv["from"] > 0, index < len(moves) - 1
        profile = (", speeding up" if late > early * 1.8 and not from_rest
                   else ", slowing to a stop" if early > late * 1.8 and not into_pause else "")
        phrases.append(" ".join(w for w in (verb, pace, direction, extent, shape) if w) + profile)
    text = ", pauses, then ".join(phrases)
    if moves[0]["from"] >= PAUSE_FRAMES:
        text = "waits a moment, then " + text
    if bounds is not None:
        x0, y0, x1, y1 = bounds
        ax, ay = keys[0]["x"], keys[0]["y"]
        px, py = curve.position_at(keys[-1]["frame"])
        sx, sy = curve.scale_at(keys[-1]["frame"])
        xs = sorted((px + (x0 - ax) * sx, px + (x1 - ax) * sx))
        ys = sorted((py + (y0 - ay) * sy, py + (y1 - ay) * sy))
        if xs[0] >= width or xs[1] <= 0 or ys[0] >= height or ys[1] <= 0:
            text += " and leaves the frame"
    return text


def describe_motion(curve: Curve, width: int, height: int, verb: str = "moves", bounds=None) -> str:
    path = _describe_path(curve, width, height, verb, bounds)
    scaling = _describe_scaling(curve.keys)
    if not scaling:
        return path or "stays still"
    if path:
        return f"{path} while " + " and ".join(p for _, p in scaling)
    return " and ".join(p for p, _ in scaling)


# -- rendering -----------------------------------------------------------------

def _blur(x: torch.Tensor, radius: int) -> torch.Tensor:
    if radius < 1:
        return x
    sigma = radius / 2.0
    k = torch.arange(-radius, radius + 1, dtype=x.dtype)
    k = torch.exp(-(k * k) / (2 * sigma * sigma))
    k = (k / k.sum()).view(1, 1, 1, -1).repeat(x.shape[1], 1, 1, 1)
    x = F.conv2d(F.pad(x, (radius, radius, 0, 0), mode="replicate"), k, groups=x.shape[1])
    return F.conv2d(F.pad(x, (0, 0, radius, radius), mode="replicate"),
                    k.transpose(2, 3), groups=x.shape[1])


def _dilate(x: torch.Tensor, r: int) -> torch.Tensor:
    """Square max filter of radius r, as two 1-D passes (a 2-D kernel is very slow on CPU)."""
    x = F.max_pool2d(x, (1, 2 * r + 1), stride=1, padding=(0, r))
    return F.max_pool2d(x, (2 * r + 1, 1), stride=1, padding=(r, 0))


def pull_push_fill(img: torch.Tensor, known: torch.Tensor) -> torch.Tensor:
    """Fills the unknown region from its surroundings: average down a pyramid of
    known pixels, then come back up taking the coarse estimate only where the
    finer level has no data. A smooth stand-in for a removed subject when no
    clean background plate is connected; H3 repaints it anyway."""
    levels = []
    c, w = img * known, known
    while min(c.shape[-2:]) > 4:
        levels.append((c, w))
        c, w = F.avg_pool2d(c, 2, ceil_mode=True), F.avg_pool2d(w, 2, ceil_mode=True)
    est = torch.where(w > 1e-4, c / w.clamp(min=1e-4), torch.full_like(c, 0.5))
    for c_l, w_l in reversed(levels):
        up = F.interpolate(est, size=c_l.shape[-2:], mode="bilinear", align_corners=False)
        est = c_l + (1 - w_l) * up
    return est


def render(image: torch.Tensor, subject: torch.Tensor, hold: torch.Tensor, plate: torch.Tensor,
           curve: Curve, frames: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """image/plate [1,3,H,W], subject/hold [1,1,H,W] -> guide uint8 [N,H,W,3], held bool [N,H,W].

    Frame 0, and any frame at rest, is the photo itself. Each moved frame only
    resamples the box the cut-out lands in. The guide is kept as bytes: as floats,
    ten seconds at generation size would be gigabytes of RAM."""
    _, _, h, w = image.shape
    alpha = _blur(subject, max(1, round(min(w, h) * 0.01))).clamp(0, 1)
    layers = torch.cat([image * alpha, alpha, hold], dim=1)
    ys, xs = torch.nonzero(alpha[0, 0] > 0, as_tuple=True)
    bx0, by0, bx1, by1 = float(xs.min()), float(ys.min()), float(xs.max()) + 1, float(ys.max()) + 1
    ax, ay = curve.keys[0]["x"], curve.keys[0]["y"]
    to_bytes = lambda t: t.clamp(0, 1).mul(255).round().to(torch.uint8)
    still, back = to_bytes(image[0].permute(1, 2, 0)), plate[0].permute(1, 2, 0)
    back_bytes = to_bytes(back)
    out = torch.empty((frames, h, w, 3), dtype=torch.uint8)
    held = torch.zeros((frames, h, w), dtype=torch.bool)
    for f in range(frames):
        px, py = curve.position_at(f)
        sx, sy = curve.scale_at(f)
        ox, oy = px - ax, py - ay
        if abs(ox) < 1e-6 and abs(oy) < 1e-6 and sx == 1 and sy == 1:
            out[f], held[f] = still, hold[0, 0] > 0.5
            continue
        out[f] = back_bytes
        cx = sorted((ax + ox + (bx0 - ax) * sx, ax + ox + (bx1 - ax) * sx))
        cy = sorted((ay + oy + (by0 - ay) * sy, ay + oy + (by1 - ay) * sy))
        x0, x1 = max(0, math.floor(cx[0])), min(w, math.ceil(cx[1]) + 1)
        y0, y1 = max(0, math.floor(cy[0])), min(h, math.ceil(cy[1]) + 1)
        if abs(sx) < 1e-3 or abs(sy) < 1e-3 or x0 >= x1 or y0 >= y1:
            continue
        gy, gx = torch.meshgrid(torch.arange(y0, y1, dtype=torch.float32) + 0.5,
                                torch.arange(x0, x1, dtype=torch.float32) + 0.5, indexing="ij")
        grid = torch.stack([(ax + (gx - ax - ox) / sx) / w * 2 - 1,
                            (ay + (gy - ay - oy) / sy) / h * 2 - 1], dim=-1).unsqueeze(0)
        moved = F.grid_sample(layers, grid, mode="bilinear", padding_mode="zeros", align_corners=False)[0]
        a = moved[3:4].permute(1, 2, 0)
        out[f, y0:y1, x0:x1] = to_bytes(back[y0:y1, x0:x1] * (1 - a) + moved[:3].permute(1, 2, 0))
        held[f, y0:y1, x0:x1] = moved[4] > 0.5
    return out, held


def _to_canvas(t: torch.Tensor, w: int, h: int, mode: str = "bilinear") -> torch.Tensor:
    return F.interpolate(t, size=(h, w), mode=mode, align_corners=False if mode == "bilinear" else None)


def enabled(mo: Optional[dict]) -> bool:
    """A photo in the Motion tab: it is Shot 1's first frame, and the shots are its."""
    return bool(((mo or {}).get("image") or {}).get("file"))


def active(mo: Optional[dict]) -> bool:
    """A photo, a selection and at least one key after frame 0: there is a path to render."""
    mo = mo or {}
    return bool(enabled(mo) and mo.get("mask") and len(mo.get("keys") or []) > 1)


def _mask(mo: dict, width: int, height: int) -> torch.Tensor:
    """The tab's selection (a PNG data URL, white = selected) on the canvas."""
    raw = base64.b64decode(mo["mask"].split(",", 1)[-1])
    m = torch.from_numpy(np.asarray(Image.open(io.BytesIO(raw)).convert("L"), dtype=np.float32) / 255.0)
    return (_to_canvas(m[None, None], width, height) > 0.5).float()


def _curve(mo: dict, width: int, height: int, frames: int) -> Curve:
    """Keys are stored in fractions of the image and in frames of the length the
    tab was showing; a later change of duration stretches them to fit."""
    raw = mo["keys"]
    stretch = (frames - 1) / max(1, int(mo.get("frames") or frames) - 1)
    keys = [{"frame": 0, "x": raw[0]["x"] * width, "y": raw[0]["y"] * height, "sx": 1.0, "sy": 1.0}]
    for k in sorted(raw[1:], key=lambda k: k["frame"]):
        f = min(max(round(k["frame"] * stretch), keys[-1]["frame"] + 1), frames - 1)
        if f <= keys[-1]["frame"]:
            continue
        keys.append({"frame": f, "x": k["x"] * width, "y": k["y"] * height,
                     "sx": float(k.get("sx", 1) or 1), "sy": float(k.get("sy", 1) or 1)})
    return Curve(keys, linear=mo.get("timing") == "linear")


def who(named: str) -> str:
    """What the prompt node's "what moves" box names, or a phrase that leaves it to
    what H3 sees in the guide."""
    return " ".join((named or "").split()).rstrip(".") or "the moving subject"


def shot_sentence(subject: str, moves: str) -> str:
    """Said in words as well: the guide fixes where the subject is, the prompt says
    what that movement is."""
    return f"{subject[:1].upper()}{subject[1:]} {moves}."


def after_first_sentence(text: str, sentence: str) -> str:
    """`sentence` placed after the opening sentence of a shot's description, which
    is the one that establishes the first frame."""
    text = (text or "").strip()
    m = _SENTENCE_END_RE.search(text)
    if not m:
        return f"{text} {sentence}".strip()
    return f"{text[:m.start()]} {sentence} {text[m.end():]}"


def add_to_shot(prompt: str, shot: int, sentence: str, at_end: bool = False) -> str:
    """Adds a sentence to [Shot N] of a finished prompt, after its opening sentence
    or at its end, without touching a word the enhancer wrote; appended on its own
    line when there is no such shot. Looked for in the description section, since
    the earlier sections name shots too."""
    sec = _DESCRIPTION_RE.search(prompt)
    m = re.compile(rf"\[Shot\s*{shot}\]\s*").search(prompt, sec.end() if sec else 0)
    if not m:
        return f"{prompt.rstrip()}\n{sentence}"
    end = _SHOT_END_RE.search(prompt, m.end())
    stop = end.start() if end else len(prompt)
    body = prompt[m.end():stop]
    kept = body.rstrip()
    added = f"{kept} {sentence}" if at_end else after_first_sentence(kept, sentence)
    return prompt[:m.end()] + added + body[len(kept):] + prompt[stop:]


def build(mo: dict, image_path: str, frames: int, width: int, height: int):
    """-> first frame [1,H,W,3], then (guide uint8 [frames,H,W,3], held bool
    [frames,H,W], how the subject moves) once there is a selection and a path,
    else None. Rendered at the size and length being generated, because
    Time-to-Move seeds the sampler's own latent with the guide."""
    img = ImageOps.exif_transpose(Image.open(image_path)).convert("RGB")
    photo = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1)[None]
    photo = _to_canvas(photo, width, height)
    first = photo.permute(0, 2, 3, 1).contiguous()
    if not active(mo):
        return first, None
    subj = _mask(mo, width, height)
    hole = _dilate(subj, max(1, round(min(width, height) * 0.02)))
    plate = photo * (1 - hole) + pull_push_fill(photo, 1 - hole) * hole
    # The hold is the selection drawn in a little, so the model is free to redraw
    # the cut edge; less if that would release a small selection entirely.
    erode = round(EDGE_FREEDOM * min(width, height) / 768)
    hold = -_dilate(-subj, erode) if erode else subj
    while erode > 1 and not hold.any():
        erode //= 2
        hold = -_dilate(-subj, erode)
    if not hold.any():
        hold = subj
    curve = _curve(mo, width, height, frames)
    guide, held = render(photo, subj, hold, plate, curve, frames)
    ys, xs = torch.nonzero(subj[0, 0], as_tuple=True)
    bounds = (float(xs.min()), float(ys.min()), float(xs.max()) + 1, float(ys.max()) + 1) if len(xs) else None
    return first, (guide, held, describe_motion(curve, width, height, "moves", bounds))


_DESCRIPTION_RE = re.compile(r"(?:detailed_description|integrated_multimodal_description):")
_SHOT_END_RE = re.compile(r"\n\s*(?:\[Shot\s*\d+\]|overall_soundscape:|non_diegetic_music:)")
_SENTENCE_END_RE = re.compile(r"(?<=[.!?])\s+")
