"""
replace_prompt.py -- the prompt for a character replacement.

The source clip is the guide: it supplies the scene and the whole performance,
and identity comes only from each Subject's own pictures. Who replaces whom is
the person's own sentence ("Subject 1 replaces the man on the left"), not marks
on a frame. This follows the two dedicated character-swap models for H3
(Viggle-Animate and Henge's body_swap recipe): neither describes the guide
performer's looks, because whatever the prompt says about the original person
leaks into the replacement.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional

_TAG_RE = re.compile(r"(?<![<\w])(subject|subj|picture|pic|image|img|video|vid|audio|aud)\s*(\d+)(?![\w>])", re.I)
_TAG_WORD = {"subj": "Subject", "pic": "Picture", "image": "Picture", "img": "Picture",
             "vid": "Video", "aud": "Audio"}


def mapping_text(text: str) -> str:
    """The person's who-replaces-whom brief, with bare tags bracketed so a
    typed "Subject 1", "subj 1" and "<Subject 1>" all mean the same thing."""
    text = " ".join((text or "").split())
    text = _TAG_RE.sub(lambda m: f"<{_TAG_WORD.get(m.group(1).lower(), m.group(1).capitalize())} "
                                 f"{m.group(2)}>", text)
    if text and text[-1] not in ".!?":
        text += "."
    return text


def default_mapping(slots: List[int], source_tag: str) -> str:
    """Only one replacement is unambiguous without the person saying who."""
    if len(slots) == 1:
        return f"<Subject {slots[0]}> replaces the main performer of <{source_tag}>."
    return ""


def render(subjects: List[dict], source_tag: str, mapping: str,
           style: str = "", audio_tag: Optional[str] = None,
           voices: Optional[Dict[int, str]] = None) -> str:
    """Builds the finished prompt.

    `subjects`: [{"slot", "sources": ["Picture 1", ...], "description"}], the
    replacing characters. `mapping`: the who-replaces-whom sentence(s), already
    passed through mapping_text(). `audio_tag`: the source clip's own track when
    it is kept. `voices`: {slot: "Audio N"} voice-timbre references.
    """
    voices = voices or {}
    defs, ret = [], []
    for s in subjects:
        srcs = " and ".join(f"<{t}>" for t in s["sources"]) or "its reference"
        desc = (s.get("description") or "").strip().rstrip(".")
        defs.append(f"<Subject {s['slot']}> is {desc + ' shown in ' if desc else 'the character in '}"
                    f"{srcs}, whose identity, face, hair, skin, body shape, proportions and "
                    f"clothing define the replacement character.")
        ret.append(f"<Subject {s['slot']}> (appears in [Shot 1]): attribute_transfer - the "
                   f"identity, face, hair, body shape and clothing from {srcs} replace the "
                   f"guide performer it is assigned to; the pose, framing and background of "
                   f"{srcs} are not carried over.")
    defs.append(f"<{source_tag}> is the guide video for the target video edit. It provides "
                f"the scene and the performance: background, environment, lighting, camera, "
                f"framing, body pose, hand and arm movement, head rotation, gaze direction, "
                f"lip movement and facial expression, frame by frame.")
    ret.append(f"<{source_tag}> (edit source): partially_preserved - the camera, framing, cuts, "
               f"timing, lighting, environment and every performer's motion are kept; only the "
               f"assigned identities change.")
    if audio_tag:
        defs.append(f"<{audio_tag}> is the synchronized audio track of <{source_tag}>.")
        ret.append(f"<{audio_tag}>: " + ("partially_copy - the wording, timing and ambience are "
                                         "kept while the replaced speakers are re-voiced."
                                         if voices else
                                         "fully_copy - it is reused unchanged as the target "
                                         "video's audio."))
    for slot, tag in sorted(voices.items()):
        defs.append(f"<{tag}> is the voice-timbre reference for <Subject {slot}>.")
        ret.append(f"<{tag}>: reference - only timbre and delivery are referenced, without "
                   f"copying the signal.")

    tasks = ["video editing", "reference generation"]
    if audio_tag:
        tasks.append("audio reuse")
    if voices:
        tasks.append("audio reference")
    summary = (f"[{' + '.join(tasks)}] The target video is an edited version of <{source_tag}>. "
               f"{mapping} The scene, camera and the complete motion and performance of the "
               f"guide video are kept.")

    names = [f"<Subject {s['slot']}>" for s in subjects]
    who = names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]
    body = []
    if style:
        body.append(f"The target video keeps the {style.strip().rstrip('.').lower()} look of "
                    f"<{source_tag}>.")
    body.append(f"[Shot 1] {mapping} {who} {'takes' if len(names) == 1 else 'each take'} the "
                f"exact place of the guide performer {'it replaces' if len(names) == 1 else 'they replace'} "
                f"and {'moves' if len(names) == 1 else 'move'} with the same timing, body pose, "
                f"gestures, head motion, gaze, speech and facial expressions, following that "
                f"performer through position changes, occlusion and cuts, while keeping "
                f"the complete identity from {'its' if len(names) == 1 else 'their own'} "
                f"reference: facial structure, hair, skin, body shape and clothing stay stable "
                f"in every frame. A back view stays a back view, and only the reference "
                f"features visible from that angle are shown. Anyone in <{source_tag}> who is "
                f"not named here stays exactly as they are. The background, lighting, colors, "
                f"framing and camera of <{source_tag}> are preserved, and no one who is not in "
                f"the guide is added. Prevent identity drift, clothing changes, texture "
                f"crawling and flicker.")

    if voices:
        parts = [f"every line spoken by <Subject {slot}> is re-voiced in the timbre of <{tag}>"
                 for slot, tag in sorted(voices.items())]
        sound = (f"The wording, timing and lip sync of <{source_tag}> are kept; "
                 + "; ".join(parts) + ".")
    elif audio_tag:
        sound = f"<{audio_tag}>, the original audio of <{source_tag}>, plays unchanged."
    else:
        sound = f"Ambience and incidental sound follow the action of <{source_tag}>."
    music = f"Any music in <{source_tag}> is kept." if audio_tag else "N/A"

    return (
        "subject_definitions:\n" + "\n".join(defs)
        + "\nsummary:\n" + summary
        + "\nretention_analysis:\n" + "\n".join(ret)
        + "\ndetailed_description:\n" + "\n".join(body)
        + "\noverall_soundscape:\n" + sound
        + "\nnon_diegetic_music:\n" + music
    )
