"""Optional GH200 kernels. Exact path retains original casts and projection order."""

import torch

from .core import OUTS, _key

try:
    import triton
    import triton.language as tl
except (ImportError, RuntimeError):
    triton = None

if triton is not None:

    @triton.jit
    def _rope_kernel(Q, K, C, S, A, B, N: tl.constexpr):
        row = tl.program_id(0)
        ix = tl.arange(0, 1024)
        addr = row * 2048 + ix // 64 * 128 + ix % 64
        off = (row % N) * 64 + ix % 64
        c = tl.load(C + off)
        s = tl.load(S + off)
        q0 = tl.load(Q + addr).to(tl.float32)
        q1 = tl.load(Q + addr + 64).to(tl.float32)
        k0 = tl.load(K + addr).to(tl.float32)
        k1 = tl.load(K + addr + 64).to(tl.float32)
        tl.store(A + addr, q0 * c - q1 * s)
        tl.store(A + addr + 64, q0 * s + q1 * c)
        tl.store(B + addr, k0 * c - k1 * s)
        tl.store(B + addr + 64, k0 * s + k1 * c)

    @triton.jit
    def _affine_kernel(U, S, H, Y, N: tl.constexpr):
        row = tl.program_id(0)
        ix = tl.arange(0, 2048)
        offs = row * 2048 + ix
        shift = tl.load(H + (row // N) * 6144 + ix)
        scale = tl.load(S + (row // N) * 6144 + ix)
        x = tl.load(U + offs)
        a = (scale.to(tl.float32) + 1.0).to(tl.bfloat16)
        b = (x.to(tl.float32) * a.to(tl.float32)).to(tl.bfloat16)
        tl.store(Y + offs, b.to(tl.float32) + shift.to(tl.float32))


def can_accelerate(device):
    return (
        triton is not None
        and device.type == "cuda"
        and not torch.version.hip
        and torch.cuda.get_device_capability(device)[0] == 9
    )


def pair(q, k, rope):
    a, b = torch.empty_like(q), torch.empty_like(k)
    c, s = rope
    _rope_kernel[(q.shape[0] * q.shape[1],)](
        q, k, c, s, a, b, q.shape[1], num_warps=4, enable_fp_fusion=False
    )
    return a, b


def affine(u, s, h):
    y = torch.empty_like(u)
    _affine_kernel[(u.shape[0] * u.shape[1],)](u, s, h, y, u.shape[1], num_warps=4, enable_fp_fusion=False)
    return y


def packed(core, pos, orig, branches):
    # Do not change the shared model or silently fold adapters in the fidelity path.
    # Construct branch-specific BF16 matrices from FP32 products for the Speed preset.
    from . import native

    rep = pos in core.repeats
    cache = core.packed
    idx = (pos, tuple(branches) if not rep else ())
    if idx in cache:
        return cache[idx]
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Projection must be warmed before replay")
    tensors = core.blocks[orig]
    weights = {}
    if core.native_weights is not None and not hasattr(core, "native_parts"):
        core.native_parts = {}
    for name in (
        "self_attn.q_proj",
        "self_attn.k_proj",
        "self_attn.v_proj",
        "self_attn.output_proj",
        "cross_attn.q_proj",
        "cross_attn.k_proj",
        "cross_attn.v_proj",
        "cross_attn.output_proj",
        "mlp.layer1",
        "mlp.layer2",
    ):
        w = tensors[_key(name + ".weight")]
        fp = core.native_weights is not None and name in core.native_weights[orig]
        if fp:
            # Only cache distinct projection updates. Repeated visits share many tensors
            # with the first visit, and the unconditional path also shares k/v.
            contributions = (
                ()
                if rep
                else tuple(b for b in branches if _key(f"{b}.blocks.{orig}.{name}.down") in core.adapter)
            )
            token = (orig, name, pos if rep and name in OUTS else None, contributions)
            if token in core.native_parts:
                weights[name] = core.native_parts[token]
                continue
            w = native.unpack(*core.native_weights[orig][name])
        if name in OUTS:
            tag = _key(f"{orig}.{name}")
            w = torch.addmm(
                w.float(), core.base_lora[tag + "_up"].float(), core.base_lora[tag + "_down"].float()
            )
            if rep:
                tag = _key(f"{pos}.{name}")
                base = w * core.repeat[tag + "_gate"].float()
                w = torch.addmm(base, core.repeat[tag + "_up"].float(), core.repeat[tag + "_down"].float())
        if not rep:
            for path in branches:
                tag = _key(f"{path}.blocks.{orig}.{name}.")
                if tag + "down" in core.adapter:
                    w = torch.addmm(
                        w.float(), core.adapter[tag + "up"].float(), core.adapter[tag + "down"].float()
                    )
        weights[name] = native.row_weight(w) if fp else w.to(torch.bfloat16)
        if fp:
            core.native_parts[token] = weights[name]
    cache[idx] = weights
    return weights
