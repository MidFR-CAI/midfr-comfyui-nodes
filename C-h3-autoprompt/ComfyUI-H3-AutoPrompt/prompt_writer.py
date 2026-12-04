"""
prompt_writer.py -- H3 AutoPrompt: Prompt Writer.

You write the prompt yourself, citing references by typing their tags (with
autocomplete on the node), and it prepends a plain-sentence legend saying what
every loaded file is for. The result is a brief for the Ref2VA prompt rewriter,
which the node can run itself, or for H3 directly.

catalog() walks the loader state in exactly the order
structured_loader.build_plan_from_structured() allocates tags, without loading
any media, so the panel can show the same <Picture N> / <Subject N> numbering
live. write() checks the two agree before emitting anything.
"""

from __future__ import annotations

import json
import os
import re
from typing import Dict, List, Optional

import comfy.model_management
import folder_paths
import nodes as comfy_nodes
from comfy_extras.nodes_textgen import TextGenerateV2

from . import comic as cmc
from . import media_io
from . import motion as mt
from . import protect
from . import replace_prompt as rp
from . import structured_loader as sl
from . import video_style as vs

CATEGORY = "conditioning/video_models/h3_autoprompt"

_WORD = {"picture": "Picture", "video": "Video", "audio": "Audio"}
LABEL_STYLES = ["tags (<Picture 1>)", "plain words (image 1)"]
# The Ref2VA rewriter was trained on prompts whose tags were replaced by these
# words (see its post_vllm.py), so the plain style matches its training data.
_PLAIN = {"Subject": "subject", "Picture": "image", "Video": "video", "Audio": "audio"}


def _outfit_scope(item: dict, fallback_shot: int) -> str:
    scope = item.get("scope")
    if scope in (None, "", "auto"):
        return "all shots" if fallback_shot <= 1 else f"Shot {fallback_shot}"
    if str(scope).lower() in ("all", "all shots"):
        return "all shots"
    m = re.search(r"\d+", str(scope))
    return f"Shot {m.group(0)}" if m else "all shots"


def catalog(state: dict) -> dict:
    """Every tag the loader state will produce, with what it is for.

    Returns {"mode", "shots", "media": [...], "subjects": [...], "panels": [...]}.
    A media entry is {"tag", "kind", "file", "role"} plus "panel"/"page_size" for
    a comic panel; a subject entry is {"slot", "label", "sources"}.
    """
    media: List[dict] = []
    subjects: List[dict] = []
    notes: List[str] = []           # legend lines that belong to no media file
    count = {"picture": 0, "video": 0, "audio": 0}

    def add(kind: str, item: Optional[dict], role: str, **extra) -> Optional[str]:
        if not item or not item.get("file"):
            return None
        count[kind] += 1
        tag = f"{_WORD[kind]} {count[kind]}"
        media.append({"tag": tag, "kind": kind, "file": item["file"], "role": role, **extra})
        return tag

    def next_slot() -> int:
        return max((s["slot"] for s in subjects), default=0) + 1

    def voice(item, slot, from_video=None):
        role = f"a voice-timbre reference for <Subject {slot}>"
        if from_video:
            role = f"the audio track of <{from_video}>, used as " + role
        add("audio", item, role, voice_of=slot)

    outfits = []
    for i, s in enumerate(state.get("subjects") or [], start=1):
        srcs = []
        complete = s.get("complete")
        if complete and complete.get("kind") == "picture":
            tag = add("picture", complete, f"a character reference for <Subject {i}>")
            if tag:
                srcs.append(tag)
            voice(s.get("vocal_ref"), i)
        elif complete and complete.get("kind") == "video":
            tag = add("video", complete, f"a character reference for <Subject {i}>")
            if tag:
                srcs.append(tag)
                if complete.get("has_audio", True):
                    voice(complete, i, from_video=tag)
            for j, outfit in enumerate(s.get("outfit_refs") or [], start=2):
                o_tag = add("picture", outfit, "")
                if o_tag:
                    outfits.append((media[-1], _outfit_scope(outfit, j), i))
        else:
            for r in s.get("visual_refs") or []:
                tag = add("picture", r, f"a character reference for <Subject {i}>")
                if tag:
                    srcs.append(tag)
            for j, outfit in enumerate(s.get("outfit_refs") or []):
                if add("picture", outfit, ""):
                    outfits.append((media[-1], _outfit_scope(outfit, j + 1), i))
            voice(s.get("vocal_ref"), i)
        if srcs:
            subjects.append({"slot": i, "label": "character", "sources": srcs})

    for entry, scope, wearer in outfits:
        slot = next_slot()
        entry["role"] = (f"an outfit reference (<Subject {slot}>) worn by "
                         f"<Subject {wearer}> in {scope}")
        subjects.append({"slot": slot, "label": f"outfit for Subject {wearer}",
                         "sources": [entry["tag"]]})

    shots = state.get("shots") or []
    rep = state.get("replace") or {}
    replacing = sl.replace_on(state)
    if replacing:
        shots = [{"complete": dict(rep["video"], keep_audio=rep.get("keep_audio", True))}]

    in_motion = mt.enabled(state.get("motion"))
    if in_motion:
        shots = []                  # Motion mode owns Shot 1; the Shot tab is inert
    comic = state.get("comic") or {}
    comic_on = sl.comic_on(state)
    panels = []
    if comic_on:
        comic_slot = {}
        for ci, cs in enumerate(comic.get("subjects") or [], start=1):
            slot = next_slot()
            name = (cs.get("name") or "").strip()
            role = f"a character reference for <Subject {slot}>" + (f" ({name})" if name else "")
            tag = add("picture", cs.get("ref"), role)
            subjects.append({"slot": slot, "label": name or "comic character",
                             "sources": [tag] if tag else []})
            if name and not tag:
                notes.append(f"<Subject {slot}> is {name}.")
            comic_slot[ci] = slot
            voice(cs.get("voice"), slot)
        chunks = sl.comic_chunks(comic)
        idx = max(0, min(int(comic.get("chunk_index") or 0), len(chunks) - 1)) if chunks else 0
        raw_panels = comic.get("panels") or []
        for shot_no, pn in enumerate(chunks[idx] if chunks else [], start=1):
            raw = raw_panels[pn.index - 1]
            # The loader skips a panel whose crop comes out empty.
            if int(raw.get("w", 0)) <= 0 or int(raw.get("h", 0)) <= 0:
                continue
            slot = next_slot()
            # Panels are cut from the page in memory, so they carry the page file
            # plus their rectangle instead of a file of their own.
            count["picture"] += 1
            tag = f"Picture {count['picture']}"
            media.append({"tag": tag, "kind": "picture", "file": comic["page"]["file"],
                          "panel": {k: int(raw.get(k, 0)) for k in ("x", "y", "w", "h")},
                          "page_size": comic.get("pageSize"),
                          "role": f"comic panel {pn.index}, the artwork for Shot {shot_no} "
                                  f"(<Subject {slot}>)"})
            subjects.append({"slot": slot, "label": f"panel {pn.index} (Shot {shot_no})",
                             "sources": [tag]})
            panels.append({"shot": shot_no, "index": pn.index, "raw": raw,
                           "seconds": cmc.panel_duration(pn), "comic_slot": comic_slot})
        shots = []

    for i, sh in enumerate(shots, start=1):
        complete = sh.get("complete")
        if complete and complete.get("file"):
            tag = add("video", complete, "the guide video: it supplies the scene, camera and "
                                         "every performer's motion, and only the identities "
                                         "named below change")
            if tag and complete.get("keep_audio", True):
                add("audio", complete, f"the original audio of <{tag}>, kept unchanged")
            continue
        cont = sh.get("continue_from")
        if cont and cont.get("file") and i == 1:
            tag = add("video", cont, "the clip this video continues from: Shot 1 picks "
                                     "up from its last frame")
            if tag and cont.get("continue_audio"):
                add("audio", cont, f"the audio of <{tag}>, an ambience reference to "
                                   f"carry on without copying it")
        add("picture", sh.get("first_frame"), f"the first frame of Shot {i}", first_frame=i)
        add("picture", sh.get("last_frame"), f"the last frame of Shot {i}", last_frame=i)
        add("video", sh.get("motion"), f"a motion reference for Shot {i}")
        add("audio", sh.get("music"), f"music for Shot {i}")
        add("audio", sh.get("sfx"), f"a sound effect for Shot {i}")
        for r in sh.get("reference_images") or []:
            if add("picture", r, ""):
                slot = next_slot()
                media[-1]["role"] = f"a scene or prop reference (<Subject {slot}>) for Shot {i}"
                subjects.append({"slot": slot, "label": f"scene for Shot {i}",
                                 "sources": [media[-1]["tag"]]})

    add("picture", state.get("storyboard"), "a storyboard for the whole video")
    audio = state.get("audio") or {}
    for r in audio.get("dialogue") or []:
        add("audio", r, "dialogue audio spanning the whole video")
    for r in audio.get("music") or []:
        add("audio", r, "background music for the whole video")
    style = state.get("style") or {}
    if style.get("cite"):
        add("video", style.get("video"), "a style reference: only its camera movement, framing "
                                         "rhythm and pacing are followed, and none of its people, "
                                         "places or story are copied")
    mo = state.get("motion") or {}
    if mt.enabled(mo):
        add("picture", mo["image"], "the first frame of the video: Shot 1 begins from it",
            first_frame=1)
    learned = vs.style_sentence(style) if (style.get("video") or {}).get("file") else ""
    if learned:
        notes.append(f"The target video follows the style learned from a reference clip: {learned}.")

    mode = "replace" if replacing else "comic" if comic_on else "motion" if in_motion else "normal"
    # Motion is one first-frame shot, so the writer shows a single shot box.
    return {"mode": mode, "shots": 1 if in_motion else len(state.get("shots") or []),
            "media": media, "subjects": subjects, "panels": panels, "notes": notes}


def _dialogue_line(who: str, d: dict) -> Optional[str]:
    text = (d.get("text") or "").strip()
    if not text:
        return None
    how = []
    if d.get("voiceover"):
        how.append("off-screen")
    lang = (d.get("language") or "").strip()
    if lang and lang.lower() != "english":
        how.append(f"in {lang}")
    who = who[:1].upper() + who[1:]
    return f'{who} says{" (" + ", ".join(how) + ")" if how else ""}: "{text}"'


def _normal_body(cat: dict, prompts: List[dict], brief: str) -> List[str]:
    n = cat["shots"]
    if not n:
        return [brief.strip()] if brief.strip() else []
    out = []
    for i in range(n):
        p = prompts[i] if i < len(prompts) else {}
        dur = p.get("duration")
        head = f"Shot {i + 1}" + (f" ({float(dur):g}s)" if dur else "") + ":"
        text = (p.get("text") or "").strip()
        out.append(f"{head} {text}".rstrip())
        for d in p.get("dialogue") or []:
            who = (f"<Subject {d['subject']}>" if d.get("subject")
                   else (d.get("label") or "").strip() or "Someone")
            line = _dialogue_line(who, d)
            if line:
                out.append("  " + line)
    return out


def _comic_body(cat: dict, comic: dict) -> List[str]:
    out = []
    for p in cat["panels"]:
        raw, slots = p["raw"], p["comic_slot"]
        try:
            secs = float(raw.get("duration") or 0) or p["seconds"]
        except (TypeError, ValueError):
            secs = p["seconds"]
        desc = (raw.get("description") or "").strip()
        out.append(f"Shot {p['shot']} (comic panel {p['index']}, {secs:.1f}s): {desc}".rstrip())
        placed = []
        for mk in raw.get("marks") or []:
            if mk.get("n") not in slots:
                continue
            fx, fy = float(mk.get("fx") or 0.5), float(mk.get("fy") or 0.5)
            where = "on the left" if fx < 0.38 else "on the right" if fx > 0.62 else "in the centre"
            depth = ", in the foreground" if fy > 0.66 else ", in the background" if fy < 0.34 else ""
            placed.append(f"<Subject {slots[mk['n']]}> {where}{depth}")
        if placed:
            out.append("  In frame: " + "; ".join(placed) + ".")
        for b in raw.get("bubbles") or []:
            text = (b.get("text") or "").strip()
            if not text:
                continue
            if b.get("is_sound"):
                out.append(f"  Sound effect: {text}")
                continue
            spk = b.get("speaker_subject")
            who = f"<Subject {slots.get(int(spk), spk)}>" if spk else "Someone"
            out.append("  " + _dialogue_line(who, {"text": text}))
    if (comic.get("bubble_mode") or "keep").lower() == "remove":
        out.append("Speech balloons and lettering are removed; every line is spoken aloud.")
    else:
        out.append("Each panel keeps its speech balloons: a balloon appears as its line is "
                   "spoken and clears once the line ends, with the lettering unchanged.")
    return out


def _replace_prompt(cat: dict, rep: dict, brief: str) -> str:
    """Replace mode is rigid: the finished H3 prompt, not a brief to rewrite."""
    src = next((m["tag"] for m in cat["media"]
                if m["kind"] == "video" and m["role"].startswith("the guide video")), "Video 1")
    people = [{"slot": s["slot"], "sources": list(s["sources"]), "description": ""}
              for s in cat["subjects"] if s["label"] == "character"]
    for s in cat["subjects"]:
        m = re.match(r"outfit for Subject (\d+)", s["label"])
        wearer = next((p for p in people if m and p["slot"] == int(m.group(1))), None)
        if wearer:
            wearer["sources"] += s["sources"]
    mapping = rp.mapping_text(brief) or rp.default_mapping([p["slot"] for p in people], src)
    if not mapping:
        print("[H3 Prompt Writer] replace mode: say who replaces whom in the brief, "
              "e.g. 'Subject 1 replaces the man on the left'.")
    audio = next((m["tag"] for m in cat["media"] if m["kind"] == "audio"
                  and m["role"].startswith(f"the original audio of <{src}>")), None)
    voices = {m["voice_of"]: m["tag"] for m in cat["media"] if m.get("voice_of")}
    return rp.render(people, src, mapping, audio_tag=audio if rep.get("keep_audio", True) else None,
                     voices=voices)


def keeps(m: dict) -> str:
    """A first- or last-frame picture holds things no description will list in full,
    and what goes unmentioned tends to fade out mid-shot or never arrive; this covers
    all of it at once. "" for any other media."""
    if m.get("first_frame"):
        return (f"Everything visible in <{m['tag']}> stays in the scene for the whole of "
                f"Shot {m['first_frame']}; nothing in it disappears or changes unless the "
                f"description says so.")
    if m.get("last_frame"):
        return (f"Shot {m['last_frame']} ends on <{m['tag']}>: everything visible in it is "
                f"in the scene by the final frame, exactly as it appears there.")
    return ""


def render(state: dict, cat: dict, prompts: List[dict], brief: str) -> str:
    if cat["mode"] == "replace":
        return _replace_prompt(cat, state.get("replace") or {}, brief)
    legend = [f"<{m['tag']}> is {m['role']}. {keeps(m)}".rstrip() for m in cat["media"]] + cat["notes"]
    if cat["mode"] == "comic":
        body = _comic_body(cat, state.get("comic") or {})
    else:
        body = _normal_body(cat, prompts, brief)
    text = "\n".join(legend + ([""] if legend and body else []) + body)
    # <Image N> and <Figure N> are what people naturally type; H3 calls them Picture.
    return re.sub(r"<(?:Image|Figure)\s+(\d+)>", r"<Picture \1>", text, flags=re.I)


def _prompts(raw: str) -> List[dict]:
    try:
        items = json.loads(raw or "[]")
    except json.JSONDecodeError:
        return []
    return [{"text": p} if isinstance(p, str) else (p or {})
            for p in (items if isinstance(items, list) else [])]


PRESET_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rewriter_presets")
DEFAULT_PRESET = "Ref2VA rewriter"
DEFAULT_REWRITER = "MiniMax-H3-Prompt-Rewriter-9B-Ref2VA_w4a8_convrot.safetensors"
REWRITE_MODES = ["auto (skip rigid prompts)", "always", "off"]


def presets() -> List[str]:
    names = sorted(os.path.splitext(f)[0] for f in os.listdir(PRESET_DIR)
                   if f.lower().endswith((".md", ".txt")))
    return sorted(names, key=lambda n: n != DEFAULT_PRESET)


def read_preset(name: str) -> str:
    if name not in presets():          # a combo value is untrusted when it names a file
        raise ValueError(f"H3 Prompt Writer: no rewriter preset named {name!r} in {PRESET_DIR}")
    path = next(os.path.join(PRESET_DIR, f) for f in os.listdir(PRESET_DIR)
                if os.path.splitext(f)[0] == name)
    with open(path, encoding="utf-8") as fh:
        return fh.read()


def _shown(tensor_index: dict, word: str, side: int) -> dict:
    """The references of one kind, in tag order, as the rewriter's numbered inputs:
    <Picture 1>, <Picture 2>... become image1, image2... It only needs to see what
    is in them, so they go in small."""
    tags = sorted((t for t in tensor_index if t.startswith(word)), key=lambda t: int(t.split()[1]))
    name = "image" if word == "Picture" else "video"
    return {f"{name}{i}": sl._resize_image_tensor(tensor_index[t], side) for i, t in enumerate(tags, start=1)}


def run_rewriter(text: str, model: str, system_prompt: str, max_length: int, seed: int,
                 thinking: bool, tensor_index: dict) -> str:
    """The Ref2VA prompt rewriter, run the way the Generate Text node runs it, then
    unloaded so the video model has the memory back.

    It is shown the reference pictures and videos themselves, in the order of
    their tags. Run on text alone it has to make up what each reference looks
    like -- hair, clothes, even the visual style -- and H3 then follows those
    invented words over the pictures."""
    clip = comfy_nodes.CLIPLoader().load_clip(model, "minimax", "default")[0]
    out = TextGenerateV2.execute(
        clip=clip, prompt=text, max_length=max_length, thinking=thinking, system_prompt=system_prompt,
        images=_shown(tensor_index, "Picture", 1024), videos=_shown(tensor_index, "Video", 448),
        sampling_mode={"sampling_mode": "on", "temperature": 0.7, "top_k": 20, "top_p": 0.8,
                       "min_p": 0.0, "repetition_penalty": 1.0, "presence_penalty": 0.0, "seed": seed})
    del clip
    comfy.model_management.unload_all_models()
    comfy.model_management.soft_empty_cache()
    return out.args[0]


_SECTIONS = ("subject_definitions:", "summary:", "retention_analysis:", "detailed_description:",
             "overall_soundscape:", "non_diegetic_music:")


def finished_prompt(prompt: str) -> bool:
    """All six sections, in order: the rewriter got to the end instead of running
    out of tokens part-way (or never leaving its thinking)."""
    at = [prompt.find(h) for h in _SECTIONS]
    return -1 not in at and at == sorted(at)


class H3AutoPromptWriter:
    """You write the prompt, citing references with autocompleted tags; the node
    adds a legend of what each reference is for. Media leaves as one bundle, for
    the Reference Splitter."""

    CATEGORY = CATEGORY
    RETURN_TYPES = ("STRING", "H3_MEDIA_BUNDLE")
    RETURN_NAMES = ("prompt", "media")
    FUNCTION = "write"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "references": ("H3_STRUCTURED_REFS",),
            "labels": (LABEL_STYLES,),
            # Written by web/prompt_writer.js. Single-line because a multiline
            # STRING is DOM-backed and loses its value when ComfyUI rebuilds the
            # DOM on a workflow tab switch.
            "brief": ("STRING", {"multiline": False, "default": ""}),
            "shot_briefs": ("STRING", {"multiline": False, "default": "[]"}),
            "rewrite": (REWRITE_MODES, {"tooltip": "Run the prompt through the rewriter model. "
                                        "auto skips it when the prompt is already rigid "
                                        "(Replace mode builds the finished H3 prompt itself)."}),
            "rewriter_model": (folder_paths.get_filename_list("text_encoders"),
                               {"default": DEFAULT_REWRITER}),
            "rewriter_preset": (presets(), {"tooltip": f"System prompt for the rewriter: a .md or "
                                            f".txt file in {PRESET_DIR}. Edit it or add your own."}),
            "max_length": ("INT", {"default": 4096, "min": 64, "max": 32768}),
            "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff,
                             "control_after_generate": True}),
            "thinking": ("BOOLEAN", {"default": False, "tooltip": "Let the rewriter reason before it "
                         "writes. It can spend the whole token budget doing so; if that happens the "
                         "node runs it again with thinking off."}),
        }, "optional": {
            "system_prompt": ("STRING", {"forceInput": True, "tooltip": "Overrides the preset."}),
        }}

    def write(self, references: dict, labels: str, brief: str, shot_briefs: str,
              rewrite: str = REWRITE_MODES[0], rewriter_model: str = DEFAULT_REWRITER,
              rewriter_preset: str = DEFAULT_PRESET, max_length: int = 4096, seed: int = 0,
              thinking: bool = False, system_prompt: Optional[str] = None):
        cat = catalog(references)
        _plan, tensor_index, contexts = sl.build_plan_from_structured(references, media_io)
        expected = sorted(m["tag"] for m in cat["media"])
        if sorted(tensor_index) != expected:
            raise ValueError(f"H3 Prompt Writer: tag numbering disagrees with the loader "
                             f"(writer {expected}, loader {sorted(tensor_index)}).")
        rigid = cat["mode"] == "replace"
        run = rewrite == REWRITE_MODES[1] if rigid else rewrite != REWRITE_MODES[2]
        shots, per_shot, whole = _prompts(shot_briefs), {}, []
        if run and not rigid:
            # [Bracketed] text skips the rewriter and goes back in afterwards.
            for i, p in enumerate(shots, start=1):
                p["text"], spans = protect.extract(p.get("text") or "")
                if spans:
                    per_shot[i] = spans
            brief, spans = protect.extract(brief)
            whole = spans if not cat["shots"] else []
        else:
            for p in shots:
                p["text"] = protect.strip(p.get("text") or "")
            brief = protect.strip(brief)
        prompt = render(references, cat, shots, brief)
        # Motion mode: the guide and its mask ride in the media bundle to the Motion
        # Guide node; what the movement is goes into Shot 1 in words, after any
        # rewriting so the enhancer can't change it.
        motion = next((c.motion for c in contexts if c.motion), None)
        moved = mt.shot_sentence(mt.who((shots[0] if shots else {}).get("moving")), motion[2]) \
            if motion else ""
        known = {f"Subject {s['slot']}" for s in cat["subjects"]} | set(expected)
        unknown = sorted(set(re.findall(r"<((?:Subject|Picture|Video|Audio) \d+)>", prompt))
                         - known)
        if unknown:
            print(f"[H3 Prompt Writer] these tags match no loaded reference: {', '.join(unknown)}")
        if not rigid and labels == LABEL_STYLES[1]:
            # Plain words suit the rewriter; with rigid prompts the tags must stay.
            prompt = re.sub(r"<(Subject|Picture|Video|Audio)\s+(\d+)>",
                            lambda m: f"{_PLAIN[m.group(1)]} {m.group(2)}", prompt)
        print(f"[H3 Prompt Writer] {cat['mode']} mode, "
              + (f"rewriting with {rewriter_model}" if run else "prompt used as written")
              + (f", {sum(map(len, per_shot.values())) + len(whole)} protected span(s)"
                 if per_shot or whole else ""))
        if run:
            system = system_prompt or read_preset(rewriter_preset)
            # Only the shipped preset promises the six-section form; a preset of your
            # own is held to producing something at all.
            six = system_prompt is None and rewriter_preset == DEFAULT_PRESET
            finished = finished_prompt if six else (lambda text: bool(text.strip()))
            written = run_rewriter(prompt, rewriter_model, system, max_length, seed, thinking, tensor_index)
            if not finished(written) and thinking:
                print(f"[H3 Prompt Writer] the rewriter used all {max_length} tokens without finishing "
                      f"the prompt; running it again with thinking off.")
                written = run_rewriter(prompt, rewriter_model, system, max_length, seed, False, tensor_index)
            if not finished(written):
                raise RuntimeError(
                    f"H3 Prompt Writer: the rewriter did not produce a complete prompt within "
                    f"{max_length} tokens, so nothing was sent to H3. Raise max tokens in the "
                    f"node's settings, shorten the shot text, or set rewrite to off.")
            prompt = protect.insert_into_prompt(written, per_shot, whole)
            if moved:
                prompt = mt.add_to_shot(prompt, 1, moved)
            # Said again here, in fixed words, so the rewriter can't drop it.
            for m in cat["media"]:
                if m.get("first_frame"):
                    prompt = mt.add_to_shot(prompt, m["first_frame"], keeps(m))
                elif m.get("last_frame"):
                    prompt = mt.add_to_shot(prompt, m["last_frame"], keeps(m), at_end=True)
        elif moved:
            prompt = f"{prompt}\n{moved}"
        # In the log because nothing downstream shows it, and it is the first thing
        # to read when a result is off.
        print("[H3 Prompt Writer] prompt sent to H3:\n" + prompt)
        return (prompt, sl.media_bundle(tensor_index, contexts))


NODE_CLASS_MAPPINGS = {"H3AutoPromptWriter": H3AutoPromptWriter}
NODE_DISPLAY_NAME_MAPPINGS = {"H3AutoPromptWriter": "H3 AutoPrompt: Prompt Writer"}
