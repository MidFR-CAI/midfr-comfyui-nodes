"""
ttm.py -- Time-to-Move for MiniMax H3, driven by the loader's Motion tab.

Time-to-Move (https://github.com/time-to-move/TTM) makes a video model follow a
crude cut-and-drag animation: the sampler starts from that guide instead of from
nothing, the dragged region is held to it for the first step or two, and then
everything is released so the model repaints the frame into one coherent shot.
h3-motion does this through ComfyUI-vlo's vloTimeToMove; this is an independent,
MiniMax-H3-only implementation of the same technique on ComfyUI's own hooks,
with that node as the reference for how the hold has to be scheduled on H3.

How it rides on ComfyUI:
  * an OUTER_SAMPLE wrapper swaps the video part of the sampled latent for the
    encoded guide and hands the sampler a denoise mask, so ComfyUI's own inpaint
    path (KSamplerX0Inpaint) does the holding, for any sampler;
  * a denoise_mask_function turns that mask on and off by sigma: the whole video
    is held until `start_step` (which leaves it as the guide at that step's
    noise level), then only the dragged region until `end_step`, then nothing;
  * an APPLY_MODEL wrapper keeps H3's per-token mask conditioning on the same
    schedule, because H3 reads a denoise mask as each token's own noise level and
    ComfyUI computes that conditioning once, before the loop.
Audio is never held: it shares the schedule and denoises normally throughout.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

import comfy.patcher_extension
import comfy.sampler_helpers
import comfy.utils
from comfy.patcher_extension import WrappersMP

CATEGORY = "conditioning/video_models/h3_autoprompt"

# H3's video VAE works in 17-frame clips of 5 latent frames each and drops the last
# 3 latent frames of the run, which is where its 17k + 5 -> 5k + 2 lengths come from.
CLIP_FRAMES, CLIP_LATENTS, DROPPED_LATENTS = 17, 5, 3


def latent_frame_sources(latent_frames: int, frames: int) -> list:
    """The last source frame each latent frame covers. Within a clip the first
    latent frame covers 1 source frame and the next four cover 4 each; a mask
    sampled at these frames lines up with what the VAE encoded there."""
    out = []
    for j in range(latent_frames):
        clip, k = divmod(j, CLIP_LATENTS)
        out.append(min(clip * CLIP_FRAMES + min(CLIP_FRAMES, 4 * k + 1) - 1, frames - 1))
    return out


def hold_on_latent_grid(held: torch.Tensor, video_shape) -> torch.Tensor:
    """held [frames,H,W] (True where the guide is held) -> [1,1,T,h,w] on the
    video latent grid. Nearest, so the edge stays hard: a soft ring would blend
    guide into generated content around the subject."""
    t, h, w = video_shape[2], video_shape[-2], video_shape[-1]
    picked = held[latent_frame_sources(t, held.shape[0])].float()
    return F.interpolate(picked[:, None], size=(h, w), mode="nearest").view(1, 1, t, h, w)


class HoldSchedule:
    """Which denoise mask applies at a sigma. `phases` are (lowest sigma it applies
    at, mask), highest first; below the last one nothing is held."""

    def __init__(self, phases):
        self.phases = phases

    def mask_at(self, sigma):
        value = float(sigma.flatten()[0])
        return next((mask for floor, mask in self.phases if value >= floor), None)

    def __call__(self, sigma, denoise_mask, extra_options=None):
        mask = self.mask_at(sigma)
        return torch.ones_like(denoise_mask) if mask is None else mask


class TokenClock:
    """APPLY_MODEL wrapper: gives H3 the per-token mask conditioning of whichever
    phase this evaluation's sigma is in, and none once the hold has ended."""

    def __init__(self, schedule: HoldSchedule, latent_shapes):
        self.schedule, self.latent_shapes = schedule, latent_shapes
        self.conds = {}

    def __call__(self, executor, x, sigma, *args, **kwargs):
        mask = self.schedule.mask_at(sigma)
        conds = {}
        if mask is not None:
            if id(mask) not in self.conds:
                self.conds[id(mask)] = executor.class_obj._denoise_mask_values(mask, self.latent_shapes)
            conds = self.conds[id(mask)]
        for name in ("denoise_mask", "audio_denoise_mask"):
            if name in conds:
                kwargs[name] = conds[name]
            else:
                kwargs.pop(name, None)
        return executor(x, sigma, *args, **kwargs)


class TimeToMove:
    """OUTER_SAMPLE wrapper. `guide` is the encoded guide video latent, `held`
    the per-frame hold mask, steps counted as in the TTM reference: held while
    step < end_step."""

    def __init__(self, guide: torch.Tensor, held: torch.Tensor, start_step: int, end_step: int):
        self.guide, self.held = guide, held
        self.start_step, self.end_step = start_step, end_step

    def __call__(self, executor, noise, latent_image, sampler, sigmas, denoise_mask=None, *args, **kwargs):
        guider = executor.class_obj
        shapes = kwargs.get("latent_shapes") or [noise.shape]
        video_shape = shapes[0]
        if len(shapes) < 2:
            raise ValueError("H3 Motion: Time-to-Move here expects MiniMax H3's combined video and "
                             "audio latent; this sampler is running on something else.")
        if tuple(self.guide.shape) != tuple(video_shape):
            raise ValueError(f"H3 Motion: the guide encodes to {tuple(self.guide.shape)} but the video "
                             f"being sampled is {tuple(video_shape)}. Wire the loader's width, height "
                             f"and length into the video node so both are made at one size.")
        steps = sigmas.shape[-1] - 1
        start, end = min(self.start_step, steps - 1), min(self.end_step, steps)
        device = guider.model_patcher.load_device

        streams = comfy.utils.unpack_latents(latent_image, shapes)
        streams[0] = self.guide.to(device=latent_image.device, dtype=latent_image.dtype)
        latent_image, _ = comfy.utils.pack_latents(streams)

        def packed(video_mask):
            masks = [comfy.sampler_helpers.prepare_mask(video_mask, video_shape, device)]
            masks += [torch.ones(shape, device=device, dtype=torch.float32) for shape in shapes[1:]]
            return comfy.utils.pack_latents(masks)[0].float()

        # Holding during the step at sigmas[k] leaves the region held at sigmas[k + 1],
        # so a hold that ends at step n is last applied at sigmas[n - 1].
        phases = []
        if start > 0:
            everything = torch.zeros((1, 1) + tuple(video_shape[2:]), dtype=torch.float32)
            phases.append((float(sigmas[start - 1]), packed(everything)))
        if end > start:
            free = 1.0 - hold_on_latent_grid(self.held, video_shape)
            phases.append((float(sigmas[end - 1]), packed(free)))
        if not phases:
            return executor(noise, latent_image, sampler, sigmas, None, *args, **kwargs)

        schedule = HoldSchedule(phases)
        guider.model_options["denoise_mask_function"] = schedule
        comfy.patcher_extension.add_wrapper_with_key(
            WrappersMP.APPLY_MODEL, "h3_motion_ttm", TokenClock(schedule, shapes),
            guider.model_options, is_model_options=True)
        return executor(noise, latent_image, sampler, sigmas, phases[0][1], *args, **kwargs)


class H3MotionGuide:
    """Sits on the model inside the video subgraph. With a Motion path in the
    loader it applies Time-to-Move; otherwise the model passes through untouched,
    so the same workflow serves every mode."""

    CATEGORY = CATEGORY
    RETURN_TYPES = ("MODEL",)
    FUNCTION = "apply"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "vae": ("VAE", {"tooltip": "The MiniMax H3 video VAE; it encodes the motion guide."}),
            "media": ("H3_MEDIA_BUNDLE",),
            "start_step": ("INT", {"default": 1, "min": 0, "max": 100,
                                   "tooltip": "The step whose noise level the guide is seeded at. Higher "
                                              "binds the result more tightly to the guide, with less "
                                              "freedom to clean up the pasted look."}),
            "end_step": ("INT", {"default": 2, "min": 0, "max": 100,
                                 "tooltip": "The step at which the dragged region is released and "
                                            "everything denoises freely."}),
        }}

    def apply(self, model, vae, media: dict, start_step: int, end_step: int):
        motion = (media or {}).get("motion")
        if not motion:
            return (model,)
        guide = vae.encode(motion["guide"].float().div(255.0))
        print(f"[H3 AutoPrompt] Time-to-Move on: {motion['guide'].shape[0]} guide frames, video held "
              f"until step {start_step}, the moved region until step {end_step}")
        patched = model.clone()
        patched.add_wrapper_with_key(WrappersMP.OUTER_SAMPLE, "h3_motion_ttm",
                                     TimeToMove(guide, motion["held"], start_step, end_step))
        return (patched,)


NODE_CLASS_MAPPINGS = {"H3MotionGuide": H3MotionGuide}
NODE_DISPLAY_NAME_MAPPINGS = {"H3MotionGuide": "H3 AutoPrompt: Motion Guide (Time-to-Move)"}
