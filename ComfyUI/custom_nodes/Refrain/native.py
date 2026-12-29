"""Scaled E4M3 activation and weight GEMMs for the 28 retained blocks.

Only large target projections use FP8. Reference prefill and text projections,
norms, the depth and reader paths, attention and residual sums keep their
original precision. No global PyTorch flags or ComfyUI operations are patched.
"""

import logging
from functools import lru_cache

import torch
from torch.nn import functional as F

from .core import _key
from .fast import triton

if triton is not None:
    import triton.language as tl

LOG = logging.getLogger("refrain")
FP8 = torch.float8_e4m3fn
NATIVE = "Native FP8"
TURBO = "Native FP8 + Speed"
ENGINES = ["Auto", "Speed", NATIVE, TURBO, "Eager"]
LINEARS = (
    "mlp.layer1",
    "mlp.layer2",
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.output_proj",
)
TARGETS = frozenset(_key(k + ".weight") for k in LINEARS)


def selected(k):
    return k.startswith("net.blocks.") and _key(k.split(".", 3)[3]) in TARGETS


if triton is not None:

    @triton.jit
    def _dequant(Q, S, Y, K: tl.constexpr, STRIDE_0: tl.constexpr, STRIDE_1: tl.constexpr):
        # One block of 8 rows by one FP8 group. Do the same single FP32
        # multiplication as unpack(), without two full FP32 weight matrices.
        row = tl.program_id(0) * 8 + tl.arange(0, 8)
        group = tl.program_id(1)
        ix = row[:, None] * K + group * 128 + tl.arange(0, 128)[None, :]
        scales = tl.load(S + row * STRIDE_0 + group * STRIDE_1)
        tl.store(Y + ix, tl.load(Q + ix).to(tl.float32) * scales[:, None])

    @triton.jit
    def _activate(X, Q, S, M, K: tl.constexpr, W: tl.constexpr, STRIDE: tl.constexpr, GELU: tl.constexpr):
        row = tl.program_id(0)
        off = tl.program_id(1)
        cols = tl.arange(0, W)
        idx = row * K + off * W + cols
        v = tl.load(X + idx, mask=row < M, other=0.0).to(tl.float32)
        if GELU:
            v = v * (0.5 + 0.5 * tl.erf(v * 0.7071067811865476))
        peak = tl.maximum(1.0e-10, tl.max(tl.abs(v), axis=0))
        scaled = tl.maximum(-448.0, tl.minimum(448.0, v * (448.0 / peak)))
        tl.store(Q + idx, scaled)
        tl.store(S + off * STRIDE + row, peak * (1.0 / 448.0))

    @triton.jit
    def _group_act(X, Q, S, M, K: tl.constexpr, P: tl.constexpr, ACT: tl.constexpr):
        rows = tl.program_id(0) * 16 + tl.arange(0, 16)
        g = tl.program_id(1)
        cols = g * 128 + tl.arange(0, 128)
        idx = rows[:, None] * K + cols[None, :]
        v = tl.load(X + idx, mask=rows[:, None] < M, other=0.0).to(tl.float32)
        if ACT:
            v = v * (0.5 + 0.5 * tl.erf(v * 0.7071067811865476))
        peak = tl.maximum(tl.max(tl.abs(v), axis=1), 1.0e-10)
        scaled = tl.minimum(448.0, tl.maximum(-448.0, v * (448.0 / peak[:, None])))
        tl.store(Q + idx, scaled)
        tl.store(S + g * P + rows, peak * (1.0 / 448.0))


def activate(x, block, gelu=False):
    k = x.shape[-1]
    m = x.numel() // k
    padded = (m + 15) // 16 * 16
    width = 128 if block else k
    q = torch.empty((padded, k), device=x.device, dtype=FP8)
    s = torch.empty((k // width, padded), device=x.device, dtype=torch.float32)
    if block:
        _group_act[(padded // 16, k // 128)](x.contiguous(), q, s, m, k, padded, gelu, num_warps=4)
    else:
        _activate[(padded, k // width)](
            x.contiguous(), q, s, m, k, width, padded, gelu, num_warps=1 if block else (4 if k <= 2048 else 8)
        )
    return q, s.t(), m


def fp8_mm(a, b, block):
    x, s, m = a
    w, z = b
    if block:
        mode = F.ScalingType.BlockWise1x128
        y = F.scaled_mm(x, w.t(), s, mode, z, mode, output_dtype=torch.bfloat16, use_fast_accum=False)
    else:
        y = torch._scaled_mm(
            x, w.t(), scale_a=s, scale_b=z.t(), out_dtype=torch.bfloat16, use_fast_accum=False
        )
    return y[:m]


@lru_cache(maxsize=4)
def _support(device, block):
    if device.type != "cuda" or torch.version.hip or triton is None:
        return "Requires NVIDIA CUDA and Triton."
    if torch.cuda.get_device_capability(device)[0] != 9:
        return "This build validates native FP8 on Hopper (SM90)."
    if block and not hasattr(F, "scaled_mm"):
        return "The 128-element FP8 format needs a block-scaled GEMM backend."
    try:
        x = torch.ones((128, 2048), device=device, dtype=torch.bfloat16)
        a = activate(x, block)
        y = fp8_mm(a, a[:2], block)
        if not torch.isfinite(y).all() or (y.float() - 2048.0).abs().max().item() > 1.0:
            raise ValueError("FP8 GEMM scale mismatch")
    except Exception as exc:
        return "FP8 kernel test failed: " + str(exc)[:250]
    return ""


def resolve(precision, engine, device):
    """Explicit native choices fail clearly. Automatic selection can fall back."""
    explicit = engine in (NATIVE, TURBO)
    want = explicit or (precision == "FP8" and engine in ("Auto", "Speed"))
    if not want:
        return engine
    speed = engine in ("Speed", TURBO)
    err = _support(device, precision == "FP8" and not speed)
    if speed and not err and torch.cuda.get_device_properties(device).total_memory <= 50 * 1024**3:
        err = "Merged FP8 Speed requires more than 50 GiB on this build."
    if err:
        if explicit:
            raise RuntimeError(err + " Select Eager for decoded weights.")
        LOG.warning("Refrain FP8 automatic fallback to BF16: %s", err)
        return "Eager"
    return TURBO if speed else NATIVE


def row_weight(w):
    x = w.float()
    scale = x.abs().amax(1, keepdim=True).clamp_min_(1e-10).div_(448.0)
    q = (x / scale).clamp_(-448.0, 448.0).to(FP8)
    return q, scale


def unpack(w, s):
    return (w.view(w.shape[0], s.shape[1], -1).float() * s.unsqueeze(-1)).reshape(w.shape).to(torch.bfloat16)


def unpack_compact(w, s):
    n, k = w.shape
    if triton is None or not w.is_contiguous() or n % 8 or k != s.shape[1] * 128:
        return unpack(w, s)
    y = torch.empty((n, k), dtype=torch.bfloat16, device=w.device)
    _dequant[(n // 8, k // 128)](w, s, y, k, *s.stride())
    return y


def install(model, source, device):
    # Keep only one copy of the FP8 projections on the model. Scale tensors
    # move with the linear module. All other weights are left as loaded.
    for i, b in enumerate(model.get_model_object("diffusion_model").blocks):
        for name in LINEARS:
            mod = b.get_submodule(name)
            key = (i, name)
            if key in source:
                q, scales = source.pop(key)
                s = scales.view(q.shape[0], -1).t().contiguous().t()
                if s.shape[1] * 128 != q.shape[1]:
                    raise ValueError("FP8 group shape")
            else:
                q, s = row_weight(mod.weight.detach().to(device))
                q, s = q.cpu(), s.cpu()
            if mod.weight.shape != q.shape or q.dtype != FP8:
                raise ValueError("FP8 matrix shape")
            mod.weight = torch.nn.Parameter(q, requires_grad=False)
            mod.register_buffer("refrain_scale", s, persistent=False)
    if source:
        raise ValueError("Unknown packed FP8 keys")
    model.size = 0


def bind(core, dm, device):
    core.native_weights = []
    for i, layer in enumerate(dm.blocks):
        mapping = {}
        for name in LINEARS:
            q = core.blocks[i][_key(name + ".weight")]
            if q.dtype != FP8:
                raise RuntimeError(
                    "A model patch changed FP8 weights. Use an unpatched Refrain model or Eager."
                )
            s = layer.get_submodule(name).refrain_scale.to(device)
            if s.size(1) > 1:
                s = s.t().contiguous().t()
            mapping[name] = (q, s)
        core.native_weights.append(mapping)
    LOG.info(
        "Refrain W8A8 active, %d native matrices, %s, route %s",
        len(LINEARS) * 28,
        "merged rowwise" if core.merge else ("group 128" if s.shape[1] > 1 else "rowwise"),
        core.route,
    )
