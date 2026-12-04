"""
media_io.py -- image / video-frame / audio loading for the H3 AutoPrompt pack.

Deliberately mirrors the conventions used by Adudeguyman's
ComfyUI-Fantastic-MiniMaxH3-PromptBuilder (MIT licensed) so that reference
tag numbering ("a video's soundtrack takes the audio slot right before its
own video") behaves identically and prompts written for one pack read
naturally if you ever move to the other. No code was copied verbatim --
this is a from-scratch, minimal implementation covering only what the
auto-prompt pipeline needs (it does not need the drag-and-drop UI, presets,
or the prompt library).

Video/audio decoding uses PyAV, and falls back to invoking ffmpeg as a
subprocess only when the `av` package isn't installed.
"""

from __future__ import annotations

import os
import subprocess
import tempfile
from typing import Optional, Tuple

import numpy as np
import torch
from PIL import Image

try:
    import av  # PyAV, optional
    _HAS_AV = True
except Exception:
    _HAS_AV = False


FPS = 24  # MiniMax H3's only frame rate
MAX_REF_FRAMES = 362  # 15 s: the longest reference video H3 takes
AUDIO_RATE = 32000  # H3's audio VAE rate: a reference decoded lower loses the top of the voice


def _ffmpeg_available() -> bool:
    try:
        subprocess.run(["ffmpeg", "-version"], stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL, check=True)
        return True
    except Exception:
        return False


# --------------------------------------------------------------------------
# Images  (IMAGE tensor convention: float32, shape [1, H, W, 3], range 0..1)
# --------------------------------------------------------------------------

def pil_to_image_tensor(img: Image.Image) -> torch.Tensor:
    img = img.convert("RGB")
    arr = np.asarray(img).astype(np.float32) / 255.0
    return torch.from_numpy(arr)[None, ...]


def load_image(path: str) -> torch.Tensor:
    return pil_to_image_tensor(Image.open(path))


# --------------------------------------------------------------------------
# Video frames
# --------------------------------------------------------------------------

def _fit_short_edge(width: int, height: int, short_edge: int) -> Tuple[int, int]:
    """Size with the short edge at most `short_edge`, never enlarged, even sides."""
    k = min(1.0, short_edge / min(width, height))
    return max(2, round(width * k / 2) * 2), max(2, round(height * k / 2) * 2)


def load_video_24fps(path: str, start: float = 0.0, end: Optional[float] = None,
                     short_edge: int = 768, max_frames: int = MAX_REF_FRAMES) -> torch.Tensor:
    """Every frame H3 would see, resampled onto its fixed 24 fps clock: frame k is
    whatever the source shows at start + k/24 s. Returns IMAGE [N,H,W,3].

    Frames are shrunk to H3's own working size as they are decoded and the clip
    stops at H3's 15 s reference limit, because an IMAGE batch is uncompressed:
    ten seconds of 1080p would otherwise be 6 GB of RAM before H3 even starts."""
    if _HAS_AV:
        container = av.open(path)
        stream = container.streams.video[0]
        step = float(1 / stream.average_rate) if stream.average_rate else 1 / FPS
        size = _fit_short_edge(stream.codec_context.width, stream.codec_context.height, short_edge)
        rgb = lambda fr: fr.to_ndarray(width=size[0], height=size[1], format="rgb24")
        out, shown, shown_rgb, t = [], None, None, start
        tick = lambda: start + len(out) / FPS
        more = lambda: len(out) < max_frames and (end is None or tick() < end)
        for frame in container.decode(stream):
            t = float(frame.pts * stream.time_base) if frame.pts is not None else tick()
            # The previous frame stays on screen until this one starts.
            while shown is not None and tick() < t and more():
                if shown_rgb is None:
                    shown_rgb = rgb(shown)
                out.append(shown_rgb)
            if not more():
                break
            shown, shown_rgb = frame, None
        stop = end if end is not None else t + step
        while shown is not None and tick() < stop and more():
            if shown_rgb is None:
                shown_rgb = rgb(shown)
            out.append(shown_rgb)
        container.close()
    elif _ffmpeg_available():
        with tempfile.TemporaryDirectory() as td:
            span = ["-t", f"{end - start:.3f}"] if end is not None else []
            scale = f"scale='if(lt(iw,ih),min(iw,{short_edge}),-2)':'if(lt(iw,ih),-2,min(ih,{short_edge}))'"
            cmd = (["ffmpeg", "-y", "-ss", f"{start:.3f}", "-i", path] + span
                   + ["-vf", f"fps={FPS},{scale}", "-frames:v", str(max_frames),
                      os.path.join(td, "f_%05d.png")])
            subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
            out = [np.asarray(Image.open(os.path.join(td, f)).convert("RGB"))
                   for f in sorted(os.listdir(td)) if f.endswith(".png")]
    else:
        raise RuntimeError("Neither PyAV nor ffmpeg is available; install one to read video "
                           "references (`pip install av` is usually the quickest route).")
    if not out:
        raise RuntimeError(f"no frames could be read from {path}")
    if len(out) >= max_frames:
        print(f"[H3 AutoPrompt] {os.path.basename(path)}: kept the first {max_frames} frames "
              f"({max_frames / FPS:.0f} s, H3's reference limit); trim the clip to pick another part.")
    frames = torch.empty((len(out),) + out[0].shape, dtype=torch.float32)
    for i, f in enumerate(out):          # one frame at a time: no second full-size copy
        frames[i] = torch.from_numpy(f)
        out[i] = None
    return frames.div_(255.0)


# --------------------------------------------------------------------------
# Audio  (AUDIO convention matches ComfyUI core: {"waveform": [1,C,T] float32
# tensor at `sample_rate`, "sample_rate": int})
# --------------------------------------------------------------------------

def _decode_audio_ffmpeg(path: str, sample_rate: int = AUDIO_RATE) -> Tuple[torch.Tensor, int]:
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        out_path = tmp.name
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-i", path, "-ac", "1", "-ar", str(sample_rate), out_path],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
        )
        import wave
        with wave.open(out_path, "rb") as wf:
            sr = wf.getframerate()
            n = wf.getnframes()
            raw = wf.readframes(n)
        arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        wav = torch.from_numpy(arr)[None, None, :]  # [1,1,T]
        return wav, sr
    finally:
        try:
            os.remove(out_path)
        except OSError:
            pass


def _decode_audio_av(path: str, sample_rate: int = AUDIO_RATE) -> Tuple[torch.Tensor, int]:
    container = av.open(path)
    if not container.streams.audio:
        container.close()
        raise RuntimeError(f"{os.path.basename(path)} has no audio track")
    resampler = av.AudioResampler(format="s16", layout="mono", rate=sample_rate)
    chunks = []
    for frame in container.decode(container.streams.audio[0]):
        chunks += [f.to_ndarray().reshape(-1) for f in resampler.resample(frame)]
    chunks += [f.to_ndarray().reshape(-1) for f in resampler.resample(None)]
    container.close()
    arr = np.concatenate(chunks).astype(np.float32) / 32768.0 if chunks else np.zeros(1, np.float32)
    return torch.from_numpy(arr)[None, None, :], sample_rate


def load_audio(path: str, sample_rate: int = AUDIO_RATE) -> dict:
    wav, sr = (_decode_audio_av if _HAS_AV else _decode_audio_ffmpeg)(path, sample_rate)
    return {"waveform": wav, "sample_rate": sr}


def extract_audio(video_path: str, sample_rate: int = AUDIO_RATE) -> dict:
    """Split the audio track off a video file -- used for a video's paired
    or standalone soundtrack reference."""
    return load_audio(video_path, sample_rate)


