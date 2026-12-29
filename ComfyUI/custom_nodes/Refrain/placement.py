"""A spatial routing option for two side-by-side subjects."""

import torch
import torch.nn.functional as F


class RefrainPlacement:
    CATEGORY = "Refrain"
    FUNCTION = "apply"
    RETURN_TYPES = ("MODEL",)
    DESCRIPTION = "Place this after SnapRef with Two characters active. Each side reads its own reference while attention within the scene stays global. Use Free for overlapping or vertically stacked people."

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "layout": (
                    ["First on left", "First on right", "Free"],
                    {
                        "tooltip": "Choose which reference to assign to each side. Free restores unrestricted reference attention."
                    },
                ),
                "divider": (
                    "FLOAT",
                    {
                        "default": 0.50,
                        "min": 0.25,
                        "max": 0.75,
                        "step": 0.05,
                        "display": "slider",
                        "tooltip": "Horizontal boundary measured from the left edge.",
                    },
                ),
                "scope": (
                    ["Middle blocks", "All blocks"],
                    {
                        "tooltip": "Middle blocks separates the central 12 blocks at each visit. All blocks also separates the first and final eight."
                    },
                ),
            }
        }

    def apply(self, model, layout, divider, scope):
        from .engine import KEY

        if model.get_attachment(KEY) is None:
            raise ValueError("Connect a Refrain model with Two characters active.")
        if layout != "Free" and model.get_attachment("refrain.active_mode") != "duo":
            raise ValueError("Connect Placement after SnapRef with Two characters enabled.")
        if not 0.25 <= divider <= 0.75:
            raise ValueError("Invalid divider.")
        out = model.clone()
        opts = dict(out.model_options.get("transformer_options", {}))
        opts.pop("refrain_placement", None)
        if layout != "Free":
            opts["refrain_placement"] = (layout == "First on right", float(divider), scope)
        out.model_options["transformer_options"] = opts
        return (out,)


def split_read(q, k, v, kv, mask, placement):
    # Q is in row-major patch order. Split queries, not the latent or scene keys.
    # Both regions see every target token. No dense N by N mask is needed.
    width, cut, right = placement
    grid = q.unflatten(1, (-1, width))
    pieces = []
    start = 0
    for j, stop in enumerate((cut, width)):
        ref_id = j ^ int(right)
        # The first two entries are character references. Mix style
        # entries follow and remain available to both halves.
        sources = (kv[ref_id], *kv[2:])
        patch = grid[:, :, start:stop].flatten(1, 2)
        ks = torch.cat([key.expand(len(q), -1, -1, -1) for key, _ in sources] + [k], dim=1)
        vs = torch.cat([value.expand(len(q), -1, -1, -1) for _, value in sources] + [v], dim=1)
        diag = None
        if mask is not None:
            first = kv[0][0].shape[1]
            offset = first if ref_id else 0
            num = sources[0][0].shape[1]
            shared = first + kv[1][0].shape[1]
            n = ks.shape[1]
            line = q.new_zeros(((n + 7) // 8 * 8,))
            line[:num].copy_(mask[0, 0, 0, offset : offset + num])
            line[num:n].copy_(mask[0, 0, 0, shared:])
            diag = line[None, None, None, :n]
        result = F.scaled_dot_product_attention(
            patch.transpose(1, 2), ks.transpose(1, 2), vs.transpose(1, 2), attn_mask=diag
        )
        pieces.append(result.transpose(1, 2).unflatten(1, (-1, stop - start)))
        del ks, vs
        start = stop
    return torch.cat(pieces, 2).flatten(1, 2).transpose(1, 2)
