"""Sample-local reference K/V and bounded CUDA replay for Refrain."""

import logging
import math
from collections import OrderedDict
from contextvars import ContextVar

import torch
from comfy.patcher_extension import WrappersMP
from torch.nn.attention import SDPBackend, sdpa_kernel

from . import fast, memory, native
from .preview import begin_preview
from .schedule import reads_reference, split_region
from .student import DTYPE, Student

KEY = "refrain.model"
LOG = logging.getLogger("refrain")


class Package:
    # Bounded per-loader state. Never share mutable buffers with another checkpoint.
    def __init__(self, variant, depth, engine, load):
        self.variant, self.depth, self.engine, self.load = variant, depth, engine, load
        self.paths = {}
        self.policy = memory.STANDARD
        self.clip = self.vae = None
        self.identity = None
        self.plans = OrderedDict()
        self.last_ref = None

    @property
    def compact(self):
        return self.policy != memory.STANDARD

    def discard(self, paths=False):
        if self.compact and self.last_ref is not None:
            # Captured async copies refer to immutable pinned storage. Wait only
            # when retiring that bank, never between diffusion steps.
            torch.cuda.current_stream(self.identity[1]).synchronize()
        self.plans.clear()
        self.last_ref = None
        if paths:
            self.paths.clear()

    def path(self, dm, mode, device):
        ident = (
            id(dm),
            device,
            tuple(
                (p.data_ptr(), p.dtype)
                for p in (dm.blocks[0].self_attn.q_proj.weight, dm.final_layer.linear.weight)
            ),
        )
        if ident != self.identity:
            self.discard(paths=True)
            self.identity = ident
        key = "duo" if mode == "duo" else "main"
        if key not in self.paths:
            if self.compact:
                self.paths.clear()
            core = Student(dm, self.load(key), key, self.depth, device, compact=self.compact)
            if (
                self.engine != "Eager"
                and fast.can_accelerate(device)
                and torch.cuda.get_allocator_backend() == "native"
            ):
                core.use_kernels = True
            core.merge = (
                self.engine in ("Speed", native.TURBO)
                and device.type == "cuda"
                and torch.cuda.get_device_properties(device).total_memory > 50 * 1024**3
            )
            if self.engine in (native.NATIVE, native.TURBO):
                native.bind(core, dm, device)
            if self.policy == memory.BALANCED:
                core.transfer = memory.stream(device, "prefetch")
            self.paths[key] = core
        return self.paths[key]


def encode(core, dm, x, refs, blank, mode, policy=memory.STANDARD):
    cross, meta = blank
    ids, weights = meta.get("t5xxl_ids"), meta.get("t5xxl_weights")
    ctx = dm.preprocess_text_embeds(
        cross.to(x.device, x.dtype),
        None if ids is None else ids.unsqueeze(0).to(x.device),
        None if weights is None else weights.unsqueeze(0).unsqueeze(-1).to(x.device, x.dtype),
    ).to(DTYPE)
    data = memory.banks(core.train_slots, refs, mode, policy, x.device, DTYPE)
    for latent, role, weight in refs:
        original = latent.to(x.device, DTYPE)
        vec, cond = core._input(original, original.new_zeros(1), role, (x.shape[-2] // 2, x.shape[-1] // 2))
        routes = ["ref"]
        if role == "style":
            routes.append("branch.style")
        if role in ("duo", "char_duo"):
            routes.append("branch.duo_ref")
        for i, pos in enumerate(core.train_slots):
            vec, pair = core._one_block(pos, vec, cond, ctx, routes, ref_mode=mode)
            if reads_reference(pos, mode, role):
                data[i].append((pair, weight))
    return data


def attend(banks, bias, tokens, device=None):
    if not banks:
        return None
    # Match SnapRef's ln(strength) bias, including its negative-CFG fidelity.
    # At the trained settings no mask is allocated and Flash SDPA stays available.
    masks = {}
    result = []
    for layer in banks:
        packed = isinstance(layer, memory.Layer)
        kv = layer if packed else tuple(pair for pair, _ in layer)
        weights = layer.weights if packed else [w for _, w in layer]
        mask = None
        if weights and (bias or any(w != 1.0 for w in weights)):
            lengths = layer.sizes if packed else [pair[0].shape[1] for pair in kv]
            sizes = tuple(zip(lengths, weights, strict=True))
            if sizes not in masks:
                t = torch.empty(0, device=device, dtype=layer.store.dtype) if packed else kv[0][0]
                vec = [t.new_full((n,), math.log(w) + bias) for n, w in sizes]
                vec.append(t.new_zeros((tokens,)))
                key = torch.cat(vec)
                # Efficient SDPA requires an aligned leading stride on CUDA.
                buf = t.new_zeros(((key.numel() + 7) // 8 * 8,))
                buf[: key.numel()].copy_(key)
                masks[sizes] = buf[None, None, None, : key.numel()]
            mask = masks[sizes]
        result.append((kv, mask))
    return result


def compute(core, mode, x, ts, ctx, bank, preview=None, placement=None):
    routes = ["tgt"] if mode != "none" else []
    if bank and mode == "duo":
        routes.append("branch.duo_tgt")
    vec, cond = core._input(x, ts)
    monitor = None
    if preview:
        options, i = preview
        one = slice(i, i + 1)
        monitor = begin_preview(options, core, x[one], ts[one], (cond[0][one], cond[1][one], cond[2]), mode)
    transfer = None
    if bank and getattr(core, "transfer", None) is not None and any(layer.host for layer, _ in bank):
        if all(not layer.host or layer.pinned for layer, _ in bank):
            transfer = memory.Lookahead(bank, core.transfer, x.device)
    try:
        for i, slot in enumerate(core.train_slots):
            kv, mask = bank[i] if bank else ((), None)
            if isinstance(kv, memory.Layer):
                kv = transfer.read(i) if transfer is not None else kv.pairs(x.device)
            region = None
            if placement and len(kv) >= 2 and mode == "duo":
                right, divider, scope = placement
                if split_region(slot, scope):
                    width = x.shape[-1] // 2
                    if width >= 2:
                        region = (width, max(1, min(width - 1, round(width * divider))), right)
            vec, _ = core._one_block(slot, vec, cond, ctx, routes, kv, mode, mask, region)
            if monitor is not None:
                monitor.block(i, vec[one], bool(kv))
            del kv
        return core._final(vec, cond, x.shape)
    finally:
        if transfer is not None:
            transfer.current.wait_stream(transfer.stream)
        if monitor is not None:
            monitor.finish()


class Replay:
    """One graph per signature. Image, text, timestep and reference inputs are all dynamic."""

    def __init__(self, direct=False):
        # For 3+ pictures, keep the actual prefill buffers alive for capture.
        # Their immutable identity is part of the graph signature.
        self.direct = direct
        self.graph = None
        self.refkey = None
        self.warm = 0

    def __call__(self, core, mode, x, ts, ctx, bank, refkey, placement):
        # A side stream warms library dispatch before capture. Warmup calls
        # are actual denoising steps, never discarded sampler outputs.
        current = torch.cuda.current_stream(x.device)
        if self.warm < 2:
            if self.warm == 0:
                self.stream = (
                    memory.stream(x.device, "replay") if core.compact else torch.cuda.Stream(device=x.device)
                )
            self.stream.wait_stream(current)
            with torch.cuda.stream(self.stream):
                out = compute(core, mode, x, ts, ctx, bank, placement=placement)
            current.wait_stream(self.stream)
            out.record_stream(current)
            self.warm += 1
            return out
        if self.graph is None:
            self.buffers = [torch.empty_like(v, memory_format=torch.contiguous_format) for v in (x, ts, ctx)]
            if self.direct:
                self.fixed = bank
                self.refkey = refkey
            else:
                self.fixed = (
                    None
                    if not bank
                    else [
                        (tuple((torch.empty_like(k), torch.empty_like(v)) for k, v in pairs), None)
                        for pairs, _ in bank
                    ]
                )
        if self.direct and (self.fixed is not bank or self.refkey is not refkey):
            raise RuntimeError("Reference buffers changed before replay")
        for dst, src in zip(self.buffers, (x, ts, ctx), strict=True):
            dst.copy_(src)
        if bank and self.refkey is not refkey:
            for (dst, _), (src, _) in zip(self.fixed, bank, strict=True):
                for (ak, av), (bk, bv) in zip(dst, src, strict=True):
                    ak.copy_(bk)
                    av.copy_(bv)
            self.refkey = refkey
        if self.graph is None:
            # RoPE tables can otherwise be evicted when the caller changes
            # reference dimensions while a graph still reads the old address.
            self.rotation = core.rotations[(tuple(v // 2 for v in x.shape[-2:]),) * 2 + (0,)]
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=self.stream):
                self.result = compute(core, mode, *self.buffers, self.fixed, placement=placement)
            LOG.info(
                "Refrain CUDA replay ready, %s, %d calls, batch %d, references %s",
                mode,
                len(core.train_slots),
                len(x),
                bool(bank),
            )
        self.graph.replay()
        # Later replays write this address. CFG and batch consumers own their outputs.
        return self.result.clone()


class Runtime:
    def __init__(self, package, mode, refs, blank, fidelity):
        self.pkg, self.mode, self.refs, self.blank, self.fidelity = package, mode, refs, blank, fidelity
        self.key = object()
        self.local = ContextVar("refrain_state", default=None)

    def sample(self, executor, *args, **kwargs):
        pk = self.pkg
        if pk.compact:
            # CLIP has already produced both CFG conditionings, including blank.
            memory.offload(pk.clip)
            if pk.policy == memory.MINIMUM:
                memory.offload(pk.vae)
        token = self.local.set({})
        try:
            return executor(*args, **kwargs)
        finally:
            self.local.reset(token)
            if pk.compact:
                if pk.policy == memory.MINIMUM:
                    pk.plans.clear()
                # Return workspace before a full-resolution VAE decode.
                torch.cuda.empty_cache()

    def predict(self, state, core, x, ts, ctx, positive, preview):
        bank = state.get("pos" if positive else "neg")
        placement = state.get("placement") if bank else None
        pk = self.pkg
        # Preview, custom weighting and small-memory devices always have an eager path.
        fast = (
            pk.engine != "Eager"
            and not preview
            and x.is_cuda
            and x.device.type == "cuda"
            and not torch.version.hip
            and torch.cuda.get_allocator_backend() == "native"
            and torch.cuda.get_device_properties(x.device).total_memory >= 32 * 1024**3
            and len(x) <= 4
            and x.shape[-1] * x.shape[-2] <= 32768
            and not state.get("eager")
            and not state.get("monitor")
            and not (
                bank
                and any(
                    mask is not None or (isinstance(kv, memory.Layer) and kv.host and not kv.pinned)
                    for kv, mask in bank
                )
            )
        )
        if fast:
            direct = bool(bank) and (pk.compact or len(self.refs) > 2)
            sig = (
                state["refkey"] if direct else None,
                self.mode,
                placement,
                tuple(x.shape),
                tuple(ctx.shape),
                x.dtype,
                ctx.dtype,
                ts.dtype,
                state["layout"] if bank else None,
            )
            if sig not in pk.plans:
                while len(pk.plans) >= (2 if pk.compact else 4):
                    pk.plans.popitem(last=False)
                pk.plans[sig] = Replay(direct=direct)
            plan = pk.plans[sig]
            pk.plans.move_to_end(sig)
            try:
                return plan(core, self.mode, x, ts, ctx, bank, state.get("refkey"), placement)
            except (RuntimeError, ValueError, torch.cuda.OutOfMemoryError):
                pk.plans.clear()
                state["eager"] = True
                LOG.warning("CUDA replay unavailable, using eager execution for this sample.", exc_info=True)
        return compute(core, self.mode, x, ts, ctx, bank, preview, placement)

    def forward(self, executor, x, timesteps, context, fps=None, padding_mask=None, **kwargs):
        if x.ndim != 5 or x.shape[1:3] != (16, 1) or x.shape[-1] % 2 or x.shape[-2] % 2:
            raise ValueError("Refrain needs a still image with dimensions divisible by 16.")
        dm = executor.class_obj
        options = kwargs.get("transformer_options", {})
        flags = options.get("cond_or_uncond") or [0]
        b = len(x)
        if b % len(flags):
            raise ValueError("Inconsistent CFG rows")
        rows = b // len(flags)
        ts = timesteps.reshape(-1)
        if ts.numel() == 1:
            ts = ts.expand(b)
        ctx = context.to(DTYPE)
        if ctx.shape[0] == 1 and b > 1:
            ctx = ctx.expand(b, -1, -1)
        state = self.local.get()
        if state is None:
            state = {}
        placement = tuple(options.get("refrain_placement", ()))
        signature = (id(dm), x.device, x.dtype, *x.shape[-2:], placement)
        use_dnn = (
            self.pkg.engine in ("Speed", native.NATIVE, native.TURBO)
            and x.is_cuda
            and getattr(SDPBackend, "CUDNN_ATTENTION", None) is not None
            and tuple(int(v) for v in torch.__version__.split(".")[:2]) >= (2, 11)
            and torch.cuda.get_device_capability(x.device)[0] >= 9
            and self.fidelity == 1.0
            and all(w == 1.0 for _, _, w in self.refs)
            and torch.backends.cudnn.is_available()
            and torch.backends.cudnn.version() >= 91000
        )
        platforms = [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]
        if use_dnn:
            platforms.insert(0, SDPBackend.CUDNN_ATTENTION)
        with sdpa_kernel(platforms, **({"set_priority": True} if use_dnn else {})):
            if state.get("signature") != signature:
                state.clear()
                core = self.pkg.path(dm, self.mode, x.device)
                state.update(
                    core=core,
                    signature=signature,
                    placement=placement,
                    monitor=bool(options.get("refrain_preview")),
                )
                cache = self.pkg.last_ref
                hit = cache is not None and cache[0] == (self.key, signature)
                if not hit and (
                    len(self.refs) > 2 or (cache and (self.pkg.compact or len(cache[1]["layout"]) > 2))
                ):
                    # Drop stale graph-owned K/V before allocating a new large bank.
                    self.pkg.discard()
                    cache = None
                if self.refs:
                    if hit:
                        state.update(cache[1])
                    else:
                        with core.writing(self.refs, x.device):
                            bank = encode(core, dm, x, self.refs, self.blank, self.mode, self.pkg.policy)
                        tokens = x.shape[-2] * x.shape[-1] // 4
                        layout = tuple((role, *lat.shape[-2:]) for lat, role, _ in self.refs)
                        neg = (
                            None
                            if self.fidelity == 1.0
                            else attend(bank, math.log(max(1.0 - self.fidelity, 1.0e-6)), tokens, x.device)
                        )
                        ref = dict(pos=attend(bank, 0.0, tokens, x.device), neg=neg, layout=layout, refkey=object())
                        self.pkg.last_ref = ((self.key, signature), ref)
                        state.update(ref)
            core = state["core"]
            monitor = options.get("refrain_preview")
            if not self.refs:
                preview = (options, flags.index(0) * rows) if monitor and 0 in flags else None
                return self.predict(state, core, x, ts, ctx, False, preview)
            out = []
            for i, flag in enumerate(flags):
                section = slice(i * rows, (i + 1) * rows)
                preview = (options, 0) if monitor and flag == 0 and i == flags.index(0) else None
                out.append(
                    self.predict(state, core, x[section], ts[section], ctx[section], flag == 0, preview)
                )
            return torch.cat(out, dim=0) if len(out) > 1 else out[0]


def attach(model, package, mode="none", refs=(), blank=None, fidelity=1.0):
    result = model.clone()
    result.set_attachments(KEY, package)
    result.set_attachments("refrain.active_mode", mode)
    rt = Runtime(package, mode, refs, blank, fidelity)
    for kind, fn in ((WrappersMP.DIFFUSION_MODEL, rt.forward), (WrappersMP.OUTER_SAMPLE, rt.sample)):
        result.remove_wrappers_with_key(kind, KEY)
        result.add_wrapper_with_key(kind, KEY, fn)
    return result
