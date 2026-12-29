"""Shared transformer math for Refrain."""

import torch

KINDS = ("self_attn", "cross_attn", "mlp")
OUTS = ("self_attn.output_proj", "cross_attn.output_proj", "mlp.layer2")
DTYPE = torch.bfloat16


def _key(s):
    return s.replace(".", "__")


def _rope(hw, target_hw, frame, device, ratios):
    # Cosmos-Predict2 VideoRopePosition3DEmb, split-half rotation.
    h, w = hw
    yoff, xoff = (round((a-b)/2) for a, b in zip(target_hw, hw))
    y, x = torch.meshgrid(torch.arange(h, device=device) + yoff,
                          torch.arange(w, device=device) + xoff, indexing="ij")
    def angles(position, d, ratio):
        exponent = torch.arange(0, d, 2, device=device).float() / d
        factor = 10000.0 * ratio ** (d / (d - 2))
        return torch.outer(position.flatten().float(), 1.0 / (factor ** exponent))
    a = torch.cat([angles(torch.full_like(y, frame), 44, ratios[0]),
                   angles(y, 42, ratios[1]), angles(x, 42, ratios[2])], dim=-1)
    a = a[None, :, None, :]
    return a.cos(), a.sin()


def _rotate(q, rope):
    a, b = q.chunk(2, -1)
    c, s = rope
    return torch.cat([a*c - b*s, a*s + b*c], dim=-1).to(q.dtype)
