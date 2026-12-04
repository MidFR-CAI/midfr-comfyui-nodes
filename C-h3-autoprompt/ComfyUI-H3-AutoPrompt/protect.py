"""
protect.py -- [bracketed] text the prompt enhancer must not touch.

Anything the person writes inside [square brackets] is lifted out before the
text goes to a rewriter or VLM, then put back verbatim into that shot's
description afterwards, at the same relative place: brackets at the top of the
text land at the start of the shot, at the bottom at its end, in the middle at
the nearest sentence break in proportion. H3's own [Shot N] markers and a
dialogue line's <d>[Language] tag are left alone.
"""

from __future__ import annotations

import re
from typing import Dict, List, Tuple

Span = Tuple[float, str]  # (relative position 0..1, protected text)

_BRACKET_RE = re.compile(r"(?<!<d>)\[([^\[\]]+)\]")
_SKIP_RE = re.compile(r"\s*Shot\s*\d+\s*", re.I)
_SENTENCE_END_RE = re.compile(r"(?<=[.!?])\s+")
_SHOT_RE = re.compile(r"\[Shot\s*(\d+)\]\s*(?:At\s+\d{2}:\d{2}(?:\.\d+)?,?\s*)?")
_SECTION_RE = re.compile(r"(detailed_description|integrated_multimodal_description):\s*")
_SECTION_END_RE = re.compile(r"\n\s*overall_soundscape:")


def _protected(m: re.Match) -> bool:
    return not _SKIP_RE.fullmatch(m.group(1))


def extract(text: str) -> Tuple[str, List[Span]]:
    """Returns the text with protected spans removed, and where each one sat."""
    pieces, marks, pos = [], [], 0
    for m in _BRACKET_RE.finditer(text or ""):
        if not _protected(m):
            continue
        pieces.append(text[pos:m.start()])
        marks.append((len("".join(pieces).rstrip()), m.group(1).strip()))
        pos = m.end()
    pieces.append((text or "")[pos:])
    clean = re.sub(r"[ \t]{2,}", " ", "".join(pieces)).strip()
    total = len(clean)
    return clean, [(min(1.0, at / total) if total else 0.0, body) for at, body in marks]


def strip(text: str) -> str:
    """Brackets dropped, contents kept in place: for text nothing rewrites."""
    return _BRACKET_RE.sub(lambda m: m.group(1) if _protected(m) else m.group(0), text or "")


def insert(desc: str, spans: List[Span]) -> str:
    """Puts each span back at the sentence break nearest its relative position."""
    if not spans:
        return desc
    desc = (desc or "").strip()
    size = len(desc)
    breaks = [0] + [m.start() for m in _SENTENCE_END_RE.finditer(desc)] + [size]
    # Last span first: each insertion only moves text after it, so the earlier
    # spans' positions in the original text stay valid.
    for frac, body in sorted(spans, key=lambda s: s[0], reverse=True):
        at = min(breaks, key=lambda b: abs(b - frac * size))
        head, tail = desc[:at].rstrip(), desc[at:].lstrip()
        desc = " ".join(x for x in (head, body, tail) if x)
    return desc


def insert_across(contents: List[str], spans: List[Span]) -> List[str]:
    """A whole-video brief's spans spread over every shot, in playback order."""
    n = len(contents)
    if not n or not spans:
        return contents
    per: Dict[int, List[Span]] = {}
    for frac, body in spans:
        shot = min(n - 1, int(frac * n))
        per.setdefault(shot, []).append((frac * n - shot, body))
    return [insert(c, per.get(i, [])) for i, c in enumerate(contents)]


def insert_into_prompt(prompt: str, per_shot: Dict[int, List[Span]], whole: List[Span]) -> str:
    """Splices spans back into a finished prompt's [Shot N] descriptions.
    `per_shot` is keyed by 1-based shot number; `whole` spans the whole video."""
    if not whole and not any(per_shot.values()):
        return prompt
    sec = _SECTION_RE.search(prompt)
    if not sec:
        return insert(prompt, whole + [s for v in per_shot.values() for s in v])
    end_m = _SECTION_END_RE.search(prompt, sec.end())
    end = end_m.start() if end_m else len(prompt)
    body = prompt[sec.end():end]
    tags = list(_SHOT_RE.finditer(body))
    if not tags:
        lead, segs, nums = "", [body], [1]
    else:
        lead = body[:tags[0].start()]
        segs = [body[t.end():(tags[i + 1].start() if i + 1 < len(tags) else len(body))]
                for i, t in enumerate(tags)]
        nums = [int(t.group(1)) for t in tags]
    trail = [s[len(s.rstrip()):] for s in segs]
    filled = insert_across([s.strip() for s in segs], whole)
    leftover = []
    for n, spans in per_shot.items():
        if n in nums:
            i = nums.index(n)
            filled[i] = insert(filled[i], spans)
        else:  # the rewriter merged shots: keep the text rather than lose it
            leftover += [(1.0, b) for _f, b in spans]
    if leftover:
        filled[-1] = insert(filled[-1], leftover)
    out = lead + "".join((t.group(0) if tags else "") + f + tr
                         for t, f, tr in zip(tags or [None], filled, trail))
    return prompt[:sec.end()] + out + prompt[end:]
