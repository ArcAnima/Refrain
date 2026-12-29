"""Opt-in memory policies for the unmerged native FP8 engine.

No numerical conversion is performed here. A streamed bank lives as long as its
captured graph. Copies, including CUDA graph replays, run on the consumer stream.
"""
import logging
from threading import local

import torch

from .schedule import reads_reference

STANDARD, BALANCED, MINIMUM = "Standard", "Balanced", "Minimum VRAM"
OPTIONS = [STANDARD, BALANCED, MINIMUM]
LOG = logging.getLogger("refrain")


_worker = local()


def stream(device, role):
    # Keep each worker's cuBLAS workspace bounded when the user changes references
    # or the minimum policy releases its captured graphs after an image.
    if not hasattr(_worker, "streams"):
        _worker.streams = {}
    key = device, role
    if key not in _worker.streams:
        _worker.streams[key] = torch.cuda.Stream(device=device)
    return _worker.streams[key]


def offload(patcher):
    """Ask ComfyUI to offload only the corresponding encoder and its clones."""
    import comfy.model_management as mm

    fn = getattr(mm, "unload_model_and_clones", None)
    if patcher is None or fn is None or not getattr(patcher, "loaded_size", lambda: 0)():
        return
    fn(patcher, unload_additional_models=False)


class Layer:
    """Packed (K,V) of all pictures for one logical pass. Never merge people."""
    def __init__(self, sizes, host, device, dtype):
        self.sizes = sizes
        self.weights = []
        self.host = host
        self.pinned = False
        self.used = 0
        shape = (2, 1, sum(sizes), 16, 128)
        if host:
            try:
                self.store = torch.empty(shape, dtype=dtype, device="cpu", pin_memory=True)
                self.pinned = True
            except RuntimeError:
                LOG.warning("Pinned host K/V unavailable. Using synchronous block transfers.")
                self.store = torch.empty(shape, dtype=dtype, device="cpu")
        else:
            self.store = torch.empty(shape, dtype=dtype, device=device)

    def append(self, item):
        (k, v), weight = item
        n = self.sizes[len(self.weights)]
        dst = self.store.narrow(2, self.used, n)
        if k.shape != dst[0].shape or k.shape != v.shape or k.dtype != v.dtype or k.dtype != dst.dtype:
            raise RuntimeError("Unexpected reference K/V format")
        dst[0].copy_(k, non_blocking=self.pinned)
        dst[1].copy_(v, non_blocking=self.pinned)
        self.used += n
        self.weights.append(weight)

    def pairs(self, device):
        data = self.store if not self.host else self.store.to(device, non_blocking=self.pinned)
        return self.split(data)

    def split(self, data):
        k, v = data.unbind()
        return tuple(zip(k.split(self.sizes, dim=1), v.split(self.sizes, dim=1), strict=True))


class Lookahead:
    """Fetch the next block while the current block is running on CUDA.

    The two buffers belong to the consumer stream. Every side-stream copy must
    wait for its previous reader, then rejoin the consumer before use. These
    dependencies are part of CUDA graph capture as well.
    """
    def __init__(self, bank, stream, device):
        self.bank = bank
        self.stream = stream
        self.current = torch.cuda.current_stream(device)
        capacity = max(layer.store.numel() for layer, _ in bank if layer.host)
        self.data = torch.empty((2, capacity), dtype=bank[0][0].store.dtype, device=device)

    def view(self, i, layer):
        return self.data[i % 2, : layer.store.numel()].view_as(layer.store)

    def read(self, i):
        layer, _ = self.bank[i]
        if i and layer.host:
            self.current.wait_stream(self.stream)
            out = layer.split(self.view(i, layer))
        else:
            out = layer.pairs(self.data.device)
        if i + 1 < len(self.bank):
            nxt, _ = self.bank[i + 1]
            if nxt.host:
                self.stream.wait_stream(self.current)
                with torch.cuda.stream(self.stream):
                    self.view(i + 1, nxt).copy_(nxt.store, non_blocking=True)
        return out


def banks(slots, refs, mode, policy, device, dtype):
    if policy == STANDARD:
        return [[] for _ in slots]
    budget = (640 << 20) if policy == BALANCED else 0
    layers = []
    for slot in slots:
        sizes = tuple(
            z.shape[-2] * z.shape[-1] // 4
            for z, role, _ in refs
            if reads_reference(slot, mode, role)
        )
        size = 2 * sum(sizes) * 2048 * dtype.itemsize
        host = size > budget
        if not host:
            budget -= size
        layers.append(Layer(sizes, host, device, dtype))
    LOG.info(
        "Refrain %s K/V, %.1f MiB device, %.1f MiB host",
        policy,
        sum(layer.store.nbytes for layer in layers if not layer.host) / 2**20,
        sum(layer.store.nbytes for layer in layers if layer.host) / 2**20,
    )
    return layers
