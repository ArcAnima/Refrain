"""Refrain reference conditioning and loop scheduling."""

import math
from contextlib import contextmanager

import torch
import torch.nn.functional as F

from . import fast, native
from .core import DTYPE, KINDS, OUTS, _key, _rope, _rotate
from .schedule import CENTRAL, CENTRAL_REPEAT, INSERTED, ORIGINAL, slots
from .placement import split_read


class Student:
    def __init__(self, dm, weights, route, depth, device, compact=False):
        self.route = route
        self.compact = compact
        self.writers = {}
        self.use_kernels = False
        self.merge = False
        self.native_weights = None
        self.packed = {}
        self.gated = route == "main"
        self.mode_ids = {"cs": 0, "char": 1, "style": 2, "duo": 3}
        self.ref_t = 10
        self.order = ORIGINAL if self.gated else CENTRAL
        self.repeats = INSERTED if self.gated else CENTRAL_REPEAT
        self.revisited = frozenset(self.order[i] for i in self.repeats)
        self.rope_ratios = (1.0, 4.0, 4.0)
        self.depth_k = depth
        self.train_slots = slots(not self.gated, depth)
        if len(dm.blocks) != 28:
            raise ValueError("Expected the compact 28-block backbone")

        def params(mod):
            return {
                _key(n): t.detach().to(device=device, dtype=t.dtype if t.dtype == native.FP8 else DTYPE)
                for n, t in mod.named_parameters()
            }

        self.blocks = [params(block) for block in dm.blocks]
        self.shared = {}
        for part in ("x_embedder", "t_embedder", "t_embedding_norm", "final_layer"):
            for key, t in params(getattr(dm, part)).items():
                self.shared[part + "__" + key] = t
        self.adapter, self.repeat, self.depth, self.base_lora = ({} for _ in range(4))
        for name, val in weights.items():
            group, key = name.split(".", 1)
            # These terms are added or projected in float32 by the training code.
            fp32 = group == "depth" or (key.startswith("reader_") and key.endswith(("_role", "_time")))
            if compact and group == "adapter" and not (
                key.startswith("tgt__") or (not self.gated and key.startswith("branch__duo_tgt__"))
            ):
                # These projections are read exclusively while creating the reference bank.
                self.writers[key] = self.adapter[key] = val.to(device="cpu", dtype=DTYPE)
            else:
                getattr(self, group)[key] = val.to(device=device, dtype=torch.float32 if fp32 else DTYPE)
        if (len(self.adapter), len(self.repeat), len(self.depth), len(self.base_lora)) != (
            1121 if self.gated else 1793,
            180 if self.gated else 144,
            2,
            168,
        ):
            raise ValueError("Invalid Refrain route")
        self.frequencies = torch.exp(-math.log(10000.0) * torch.arange(1024, device=device).float() / 1024)
        self.rotations = {}
        self.codes = {
            pos: (
                self.depth["total"][self.order[pos % 40], depth - 1]
                + self.depth["visit"][self.order[pos % 40], 2 if pos >= 40 else int(pos in self.repeats)]
            )
            for pos in self.train_slots
            if self.order[pos % 40] in self.revisited
        }
        self.calls = [self.order[p % 40] for p in self.train_slots]
        self.revisits = [i for i, p in enumerate(self.train_slots) if p % 40 in self.repeats]

    @contextmanager
    def writing(self, refs, device):
        if not self.writers:
            yield
            return
        roles = {role for _, role, _ in refs}
        need = ["mode_embed", "ref__"]
        if "style" in roles:
            need.append("branch__style__")
        if roles.intersection(("duo", "char_duo")):
            need.append("branch__duo_ref__")
        prefixes = tuple(need)
        try:
            for key, value in self.writers.items():
                if key.startswith(prefixes):
                    self.adapter[key] = value.to(device, non_blocking=True)
            yield
        finally:
            self.adapter.update(self.writers)

    def _input(self, x, ts, mode=None, target_hw=None):
        b, c, t, h, w = x.shape
        if (c, t) != (16, 1) or (h % 2 or w % 2):
            raise ValueError(x.shape)
        hw = (h // 2, w // 2)
        x = x.to(DTYPE)
        x = torch.cat([x, x.new_zeros((b, 1, t, h, w))], dim=1)
        x = x.reshape(b, 17, h // 2, 2, w // 2, 2).permute(0, 2, 4, 1, 3, 5).reshape(b, -1, 68)
        y = F.linear(x, self.shared[_key("x_embedder.proj.1.weight")])
        rid = (hw, target_hw or hw, self.ref_t if mode else 0)
        if rid not in self.rotations:
            if len(self.rotations) >= 12:
                # Prefer unused image-reference entries. Active CUDA graphs retain target tables.
                old = next((k for k in self.rotations if k[2] != 0), next(iter(self.rotations)))
                self.rotations.pop(old)
            self.rotations[rid] = _rope(*rid, x.device, self.rope_ratios)
        rope = self.rotations[rid]
        freqs = self.frequencies
        a = ts.float().reshape(b, 1, 1) * freqs
        sample = torch.cat([a.cos(), a.sin()], -1).to(DTYPE)
        z = F.linear(sample, self.shared[_key("t_embedder.1.linear_1.weight")])
        adaln = F.linear(F.silu(z), self.shared[_key("t_embedder.1.linear_2.weight")])
        t = F.rms_norm(sample, (2048,), self.shared[_key("t_embedding_norm.weight")], 1e-6)
        if mode:
            row = self.mode_ids["char" if mode == "char_duo" else mode]
            t = t + self.adapter["mode_embed"][row].to(t.dtype)
        return y, (F.silu(t), adaln, rope)

    def _one_block(self, pos, x, cond, ctx, branches, kv=(), ref_mode="none", mask=None, region=None):
        third = pos >= 40
        if third:
            pos -= 40
        repeated = pos in self.repeats
        original = self.order[pos]
        blk = self.blocks[original]
        mods, bias, rope = cond
        if original in self.revisited:
            code = self.codes[pos + 40 if third else pos]
            mods = (mods.float() + code).to(mods.dtype)
        # Only the first visit applies the reference adapter. All visits share attention.
        loras = () if pos in self.repeats else tuple(f"{b}.blocks.{original}." for b in branches)

        fused = fast.packed(self, pos, original, branches) if self.merge and "ref" not in branches else None

        native_w = self.native_weights[original] if self.native_weights is not None else None
        is_ref = "ref" in branches
        packed_input = None

        def linear(u, name, gelu=False):
            nonlocal packed_input
            if native_w is not None and name in native_w:
                if is_ref:
                    # Reference K/V is encoded once at higher precision.
                    unpack = native.unpack_compact if self.compact else native.unpack
                    val = F.linear(u, unpack(*native_w[name]))
                else:
                    w = native_w[name] if fused is None else fused[name]
                    group = w[1].shape[1] > 1
                    if name not in ("self_attn.k_proj", "self_attn.v_proj"):
                        packed_input = native.activate(u, group, gelu)
                    val = native.fp8_mm(packed_input, w, group).view(*u.shape[:-1], w[0].size(0))
                    if name != "self_attn.q_proj" and name != "self_attn.k_proj":
                        packed_input = None
                if fused is not None:
                    return val
            elif fused is not None:
                return F.linear(u, fused[name])
            else:
                val = F.linear(u, blk[_key(name + ".weight")])
            if name in OUTS:
                tag = _key(f"{original}.{name}")
                reduced = F.linear(u, self.base_lora[tag + "_down"].to(u.dtype))
                val = val + F.linear(reduced, self.base_lora[tag + "_up"].to(u.dtype))
            if repeated and name in OUTS:
                key = _key(f"{pos}.{name}")
                lo = F.linear(u, self.repeat[key + "_down"].to(u.dtype))
                return val * self.repeat[key + "_gate"].to(u.dtype) + F.linear(
                    lo, self.repeat[key + "_up"].to(u.dtype)
                )
            for route in loras:
                down = self.adapter.get(_key(route + name + ".down"))
                if down is not None:
                    up = self.adapter[_key(route + name + ".up")]
                    val = val + F.linear(F.linear(u, down.to(u.dtype)), up.to(u.dtype))
            return val

        def modulate(u, kind):
            pre = "adaln_modulation_" + kind
            d = F.linear(mods, blk[_key(pre + ".1.weight")])
            name = pre + ".2.weight"
            w = self.repeat[_key(f"{pos}.{name}")].to(d.dtype) if repeated else blk[_key(name)]
            shift, scale, gate = (F.linear(d, w) + bias).chunk(3, -1)
            norm = F.layer_norm(u, (2048,), eps=1e-6)
            if self.use_kernels and norm.is_contiguous() and scale.stride(0) == 6144:
                return fast.affine(norm, scale, shift), gate
            return norm * (1 + scale) + shift, gate

        def project(u, kind, axis):
            q = linear(u, kind + "." + axis + "_proj").unflatten(-1, (16, 128))
            if axis != "v":
                q = F.rms_norm(q, (128,), blk[_key(kind + "." + axis + "_norm.weight")], 1e-6)

            return q

        recorded = None
        for kind in KINDS[:2]:
            u, gate = modulate(x, kind)
            source = u if kind == "self_attn" else ctx
            q = project(u, kind, "q")
            k = project(source, kind, "k")
            v = project(source, kind, "v")
            if kind == "self_attn":
                if self.use_kernels and q.is_contiguous() and k.is_contiguous():
                    q, k = fast.pair(q, k, rope)
                else:
                    q, k = _rotate(q, rope), _rotate(k, rope)
                recorded = (k, v)
                if kv and not region:
                    k = torch.cat([item[0].expand(x.shape[0], -1, -1, -1) for item in kv] + [k], dim=1)
                    v = torch.cat([item[1].expand(x.shape[0], -1, -1, -1) for item in kv] + [v], dim=1)
            if region and kind == "self_attn":
                values = split_read(q, k, v, kv, mask, region)
            else:
                values = F.scaled_dot_product_attention(
                    q.transpose(1, 2),
                    k.transpose(1, 2),
                    v.transpose(1, 2),
                    attn_mask=mask if kind == "self_attn" else None,
                )
            if self.gated and repeated and kind == "self_attn" and kv:
                # Joint attention J and target-only baseline A share the same target Q/K/V.
                # A + 2*sigmoid(logit)*(J-A) equals J at initialization.
                local = F.scaled_dot_product_attention(
                    q.transpose(1, 2), recorded[0].transpose(1, 2), recorded[1].transpose(1, 2)
                )
                key = f"reader_{pos}_"
                slot = {"cs": 0, "char": 1, "style": 2, "duo": 3, "mix": 4}[ref_mode]
                logits = F.linear(F.layer_norm(u, (2048,)), self.repeat[key + "location"].to(u.dtype))
                logits = (
                    logits.float()
                    + F.linear(mods.float(), self.repeat[key + "time"])
                    + self.repeat[key + "role"][:, slot]
                )
                adjust = torch.tanh(logits * 0.5).transpose(1, 2).unsqueeze(-1).to(values.dtype)
                values = values + adjust * (values - local)
            values = values.transpose(1, 2).flatten(2)
            x = torch.addcmul(x, gate, linear(values, kind + ".output_proj"))
        u, gate = modulate(x, "mlp")
        hidden = linear(u, "mlp.layer1")
        if native_w is not None and fused is not None:
            ff = linear(hidden, "mlp.layer2", gelu=True)
        else:
            ff = linear(F.gelu(hidden), "mlp.layer2")
        return torch.addcmul(x, gate, ff), recorded

    def _final(self, y, cond, shape):
        b, _, _, h, w = shape
        mods, bias, _ = cond
        d = F.linear(mods, self.shared[_key("final_layer.adaln_modulation.1.weight")])
        z = F.linear(d, self.shared[_key("final_layer.adaln_modulation.2.weight")])
        shift, scale = (z + bias[..., :4096]).chunk(2, -1)
        y = F.layer_norm(y, (2048,), eps=1e-6) * (1 + scale) + shift
        y = F.linear(y, self.shared[_key("final_layer.linear.weight")])
        return y.view(b, h // 2, w // 2, 2, 2, 16).permute(0, 5, 1, 3, 2, 4).reshape(b, 16, 1, h, w)
