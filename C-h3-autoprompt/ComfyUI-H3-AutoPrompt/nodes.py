"""
nodes.py -- the Reference Splitter node.
"""

PICTURES, VIDEOS, VIDEO_AUDIOS, AUDIOS = 9, 3, 3, 3
CATEGORY = "conditioning/video_models/h3_autoprompt"


class H3ReferenceSplitter:
    """Fans the Prompt Writer's single media bundle out into the individual
    ref_* slots MiniMaxH3ReferenceToVideo expects."""

    CATEGORY = CATEGORY
    RETURN_TYPES = ("IMAGE",) * PICTURES + ("IMAGE",) * VIDEOS \
        + ("AUDIO",) * VIDEO_AUDIOS + ("AUDIO",) * AUDIOS
    RETURN_NAMES = tuple(f"picture_{i}" for i in range(1, PICTURES + 1)) \
        + tuple(f"video_{i}" for i in range(1, VIDEOS + 1)) \
        + tuple(f"video_audio_{i}" for i in range(1, VIDEO_AUDIOS + 1)) \
        + tuple(f"audio_{i}" for i in range(1, AUDIOS + 1))
    FUNCTION = "split"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"media": ("H3_MEDIA_BUNDLE",)}}

    def split(self, media: dict):
        ti = (media or {}).get("tensor_index") or {}
        out = tuple(ti.get(f"Picture {i}") for i in range(1, PICTURES + 1))
        out += tuple(ti.get(f"Video {i}") for i in range(1, VIDEOS + 1))
        # The structured loader numbers every audio asset "Audio N" whether it came
        # from a standalone file or a video's track, so they all land on audio_* and
        # video_audio_* stays empty rather than guessing a split.
        out += (None,) * VIDEO_AUDIOS
        out += tuple(ti.get(f"Audio {i}") for i in range(1, AUDIOS + 1))
        return out


NODE_CLASS_MAPPINGS = {"H3ReferenceSplitter": H3ReferenceSplitter}
NODE_DISPLAY_NAME_MAPPINGS = {"H3ReferenceSplitter": "H3 AutoPrompt: Reference Splitter"}
