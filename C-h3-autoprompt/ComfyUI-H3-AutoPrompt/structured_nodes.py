"""
structured_nodes.py -- the Structured Media Loader node. It validates its panel's
JSON state and passes it on; the Prompt Writer turns that state into the prompt.
"""

from __future__ import annotations

import json
import os

from . import structured_loader as sl
from . import video_style as vs

CATEGORY = "conditioning/video_models/h3_autoprompt"


class H3StructuredMediaLoader:
    """Loads reference media with categories built in: Subject (Complete /
    Visual Reference / Outfit Reference / Vocal Reference), Shot (Complete /
    First Frame / Last Frame / Motion / Music / SFX / Reference Images), and
    Audio (Dialogue / Music, spanning the whole video). Replaces needing a
    separate categorization step after loading -- click "Open loader..." on
    this node to add media directly into the category it belongs to.

    Shared caps across every category combined: 9 images, 3 videos, 3 audio,
    matching MiniMaxH3ReferenceToVideo's own slot limits."""

    CATEGORY = CATEGORY
    # length is the clip in frames at H3's fixed 24 fps (on its 17k + 5 grid), from
    # the loader's seconds setting, or comic mode's estimated speech time.
    RETURN_TYPES = ("H3_STRUCTURED_REFS", "INT", "INT", "INT")
    RETURN_NAMES = ("references", "length", "width", "height")
    FUNCTION = "load"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            # Written by this node's own "Open loader..." panel. Deliberately
            # required, not optional -- an optional basic-type STRING risks the
            # frontend treating it as a connectable slot instead of a real
            # widget, which silently breaks Save (this exact bug hit an
            # earlier node in this pack and cost several debugging rounds).
            # multiline MUST stay False: a multiline STRING widget is backed by a
            # real DOM textarea, and ComfyUI tears that DOM down when you switch
            # away from the workflow tab -- the value doesn't survive the rebuild,
            # which silently wiped the whole loader state on tab switch. A
            # single-line widget keeps its value on the widget object itself and
            # serializes normally. This is what the original pack's own loader
            # uses for exactly the same reason.
            "loader_state": ("STRING", {"multiline": False, "default": "{}"}),
        }}

    @classmethod
    def IS_CHANGED(cls, loader_state="{}", **kwargs):
        # Without this ComfyUI caches the node's output and won't re-run when only
        # the panel's contents changed, since no visible widget appears to differ.
        return loader_state

    def load(self, loader_state: str = "{}"):
        try:
            state = json.loads(loader_state or "{}")
            if not isinstance(state, dict):
                state = {}
        except Exception:
            state = {}
        err = sl.validate_modes(state) or sl.validate_caps(state)
        if err:
            raise ValueError(f"H3 Structured Media Loader: {err}")
        style = state.get("style") or {}
        src = (style.get("video") or {}).get("file")
        study = style.get("study") or {}
        if src and (study.get("file") != src or not os.path.exists(study.get("sheet") or "")):
            style["study"] = dict(vs.study(sl.resolve_media_path(src)), file=src)
        w, h, why = sl.resolve_dimensions(state)
        print(f"[H3 AutoPrompt] resolution: {why}")
        return (state, sl.frames_for(sl.resolve_duration(state)), w, h)


NODE_CLASS_MAPPINGS = {
    "H3StructuredMediaLoader": H3StructuredMediaLoader,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "H3StructuredMediaLoader": "H3 AutoPrompt: Structured Media Loader",
}
