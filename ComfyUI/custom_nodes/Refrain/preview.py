"""Positive-target, per-block previews for Refrain.

Intermediate states are *not* VAE images. Project each through the frozen
output head, estimate the flow endpoint, then apply Comfy's Wan21 latent RGB
projection. No extra DiT pass, reference encoding, sampler step or model edit.
Only an initiating ComfyUI client receives these lossy, in-memory previews.
"""

from __future__ import annotations

import base64
import logging
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from itertools import count
from threading import BoundedSemaphore
from time import monotonic

import torch
import torch.nn.functional as F
from PIL import Image


class RefrainLoopPreview:
    CATEGORY = "Refrain"
    RETURN_TYPES = ("MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "attach"
    DESCRIPTION = (
        "Connect after the Refrain model or its reference node, before KSampler. "
        "Shows a low-resolution estimate from each positive block of the first image. "
        "The preview is not a VAE decode or an attention heatmap."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "fps": (
                    "INT",
                    {
                        "default": 24,
                        "min": 4,
                        "max": 60,
                        "tooltip": "Playback speed in the monitor. Does not slow the sampler.",
                    },
                ),
                "preview_size": (
                    ["128", "192", "256"],
                    {
                        "default": "192",
                        "tooltip": "Maximum edge in latent RGB pixels. Smaller sizes reduce traffic.",
                    },
                ),
                "capture": (
                    ["Every block", "Repeated blocks", "Off"],
                    {
                        "default": "Every block",
                        "tooltip": "Show 28, 40 or 52 calls, just revisits, or disable capture. One pass has no repeats and shows all calls.",
                    },
                ),
            },
            "hidden": {"unique_id": "UNIQUE_ID"},
        }

    @classmethod
    def IS_CHANGED(cls, capture, **kwargs):
        # Replaying a fixed seed should still stream fresh blocks on each queue.
        # In Off mode, let Comfy's normal upstream input hashes determine reuse.
        return "off" if capture == "Off" else float("nan")

    def attach(self, model, fps, preview_size, capture, unique_id=None):
        patched = model.clone()
        options = dict(patched.model_options.get("transformer_options", {}))
        options.pop("refrain_preview", None)
        if capture != "Off" and unique_id is not None:
            options["refrain_preview"] = {
                "node": str(unique_id),
                "fps": min(60, max(4, int(fps))),
                "edge": min(256, max(64, int(preview_size))),
                "repeats_only": capture == "Repeated blocks",
            }
        patched.model_options["transformer_options"] = options
        return (patched,)


_LOG = logging.getLogger(__name__)
_LAST_WARN = -1e6
# A single sender keeps packet order. Backpressure drops previews, never samples.
_SENDER = ThreadPoolExecutor(max_workers=1, thread_name_prefix="refrain-preview")
_SLOTS = BoundedSemaphore(16)
_CALLS = count(1)


def _warn():
    global _LAST_WARN
    if monotonic() - _LAST_WARN > 30:
        _LAST_WARN = monotonic()
        _LOG.warning("Refrain preview unavailable. Sampling continues.", exc_info=True)


def _client():
    from server import PromptServer

    server = PromptServer.instance
    try:
        from comfy_execution.progress import get_progress_state

        state = get_progress_state()
        sid = state.client_id
        prompt = state.prompt_id
    except (ImportError, AttributeError):
        # Older single-prompt servers do not expose a per-prompt registry.
        sid = getattr(server, "client_id", None)
        prompt = getattr(server, "last_prompt_id", None)
    if not sid or sid not in server.sockets:
        return None
    return server, sid, str(prompt or "")


def _copy_cpu(t):
    if not t.is_cuda:
        return t.detach().cpu()
    dst = torch.empty(t.shape, dtype=t.dtype, device="cpu", pin_memory=True)
    dst.copy_(t, non_blocking=True)
    return dst


def _send(server, sid, message, strip, step, done):
    try:
        if done is not None:
            done.synchronize()  # sender thread only, after the async D2H copy
        if not sid or sid not in server.sockets:
            return
        if getattr(server, "messages", None) is not None and server.messages.qsize() > 32:
            return
        if step is not None:
            message["step"] = int(step.item())
        with BytesIO() as f:
            Image.fromarray(strip.numpy()).save(f, format="JPEG", quality=81, optimize=False)
            message["jpeg"] = base64.b64encode(f.getvalue()).decode("ascii")
        server.send_sync("refrain.loop", message, sid=sid)
    except Exception:
        _warn()
    finally:
        _SLOTS.release()


class _Capture:
    def __init__(self, target, cfg, schedule, core, x, ts, cond, mode):
        from comfy.latent_formats import Wan21

        self.server, self.sid, prompt = target
        self.core = core
        self.repeats = getattr(core, "revisits", core.repeats)
        self.repeats_only = cfg["repeats_only"] and bool(self.repeats)
        self.batch_size = 4 if self.repeats_only else 8
        self.x = x[:1].detach().float()
        self.t = ts.detach().reshape(-1)[:1].float().view(1, 1, 1, 1, 1)
        self.cond = (cond[0][:1], cond[1][:1], cond[2])
        self.frames, self.labels = [], []
        self.disabled = False
        self.step = None
        steps = 0
        if isinstance(schedule, torch.Tensor) and schedule.numel() > 1:
            # Exact for the standard Euler schedule. Multi-evaluation samplers
            # may issue multiple calls near the same step.
            levels = schedule.detach().reshape(-1)[:-1].float().to(self.t.device)
            steps = levels.numel()
            self.step = _copy_cpu((levels - self.t.reshape(())).abs().argmin() + 1)
        self.message = {
            "node": cfg["node"],
            "prompt_id": prompt,
            "call": next(_CALLS),
            "mode": mode,
            "steps": steps,
            "fps": cfg["fps"],
            "order": list(getattr(core, "calls", core.order)),
            "repeat": list(self.repeats),
            "repeats_only": self.repeats_only,
        }
        self.matrix = torch.as_tensor(Wan21.latent_rgb_factors, device=x.device, dtype=torch.float32)
        self.bias = torch.as_tensor(Wan21.latent_rgb_factors_bias, device=x.device, dtype=torch.float32)
        h, w = self.x.shape[-2:]
        scale = min(1, cfg["edge"] / max(h, w))
        self.size = max(1, round(h * scale)), max(1, round(w * scale))

    @torch.inference_mode()
    def block(self, i, vec, reads_reference=False):
        if self.disabled or (self.repeats_only and i not in self.repeats):
            return
        try:
            # For Refrain, multiplier = 1 and the model predicts flow velocity.
            velocity = self.core._final(vec[:1], self.cond, self.x.shape)
            estimate = self.x - self.t * velocity.float()
            image = estimate[0, :, 0].movedim(0, -1) @ self.matrix + self.bias
            if image.shape[:2] != self.size:
                image = F.interpolate(image.permute(2, 0, 1)[None], size=self.size, mode="area")[0].permute(
                    1, 2, 0
                )
            self.frames.append(image.add_(1).mul_(127.5).clamp_(0, 255).to(torch.uint8))
            self.labels.append((i, bool(reads_reference)))
            if len(self.frames) >= self.batch_size:
                self._flush()
        except Exception:
            self.disabled = True
            self.frames.clear()
            _warn()

    def _flush(self):
        frames, labels = self.frames, self.labels
        self.frames, self.labels = [], []
        if not frames or not _SLOTS.acquire(blocking=False):
            return
        try:
            # A strip of real frames, not interpolated images. Transfer one
            # pinned buffer per strip and encode outside the sampler thread.
            pixels = _copy_cpu(torch.cat(frames, dim=1))
            done = None
            if self.x.is_cuda:
                done = torch.cuda.Event()
                done.record(torch.cuda.current_stream(self.x.device))
            payload = dict(self.message, blocks=labels, height=self.size[0], width=self.size[1])
            _SENDER.submit(_send, self.server, self.sid, payload, pixels, self.step, done)
        except Exception:
            _SLOTS.release()
            raise

    def finish(self):
        if not self.disabled:
            try:
                self._flush()
            except Exception:
                _warn()


def begin_preview(transformer_options, core, x, ts, cond, mode):
    """Called by the Refrain runtime for the first positive row only."""
    cfg = (transformer_options or {}).get("refrain_preview")
    if not cfg:
        return None
    try:
        target = _client()
        if target:
            return _Capture(target, cfg, transformer_options.get("sample_sigmas"), core, x, ts, cond, mode)
    except Exception:
        _warn()
    return None
