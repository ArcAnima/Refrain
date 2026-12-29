"""One shared set of reference controls for any number of loaders."""

from dataclasses import dataclass

from .loader import _sha
from .placement import RefrainPlacement
from .references import (
    LETTERS,
    MAX_REFERENCES,
    MODES,
    TEXT_ONLY,
    route,
    slot_key,
    unpack_cards,
)

@dataclass(frozen=True, eq=False)
class Setup:
    entries: tuple
    mode: str
    duo: bool
    fidelity: float
    layout: str
    divider: float
    scope: str

    def apply(self, model, clip, vae):
        from .studio import with_refs

        if not self.entries:
            return model
        (model,) = with_refs(model, clip, vae, self.entries, self.mode, self.duo, self.fidelity)
        if self.duo and self.layout != "Free":
            (model,) = RefrainPlacement().apply(model, self.layout, self.divider, self.scope)
        return model


class CardInputs:
    """The uploaded filename list can be older than a new upload in the current tab."""

    @classmethod
    def VALIDATE_INPUTS(
        cls,
        reference="none",
        reference_2="none",
        reference_3="none",
        reference_4="none",
        reference_5="none",
        reference_6="none",
        reference_7="none",
        reference_8="none",
    ):
        # Validate active paths at execution, after IMAGE overrides are known.
        return True

    @classmethod
    def IS_CHANGED(cls, mode=None, **values):
        from .studio import input_path

        if mode == TEXT_ONLY:
            return "text"
        hashes = []
        try:
            for i, letter in enumerate(LETTERS):
                name = values.get(slot_key("reference", i))
                if (
                    not name
                    or name == "none"
                    or not values.get(slot_key("strength", i), 1.0)
                    or values.get("image_" + letter) is not None
                ):
                    continue
                path = input_path(name)
                m = path.stat()
                hashes.append(_sha(str(path), m.st_mtime_ns, m.st_size, m.st_ino))
        except (OSError, ValueError):
            return float("nan")
        return ",".join(hashes)


def card_inputs(*, placement):
    import os

    import folder_paths

    from .studio import slider

    root = folder_paths.get_input_directory()
    images = ["none"] + sorted(
        f.name
        for f in os.scandir(root)
        if f.is_file()
        and f.name.lower().endswith((".png", ".jpeg", ".jpg", ".webp", ".avif", ".bmp", ".tif", ".tiff"))
    )
    required = {} if placement else {"model": ("MODEL",), "clip": ("CLIP",), "vae": ("VAE",)}
    required.update(
        reference=(images, {"image_upload": True, "default": "none"}),
        mode=(list(MODES) + ([TEXT_ONLY] if placement else []),),
        strength=slider(2.0),
        fidelity=slider(1.0),
    )
    # Keep legacy widget order. The new slots follow all the old values.
    more = {
        "reference_2": (images, {"default": "none"}),
        "strength_2": slider(2.0),
        "mix_roles": ("STRING", {"default": "char,style"}),
        "two_characters": ("BOOLEAN", {"default": False}),
    }
    if placement:
        config = RefrainPlacement.INPUT_TYPES()["required"]
        more.update(
            layout=(
                ["Free", "First on left", "First on right"],
                {
                    "tooltip": "Two characters only. In Mix, the first active character sets the side. Style references are shared."
                },
            ),
            divider=config["divider"],
            scope=config["scope"],
        )
        for letter in LETTERS:
            more["image_" + letter] = (
                "IMAGE",
                {
                    "tooltip": f"Overrides card {letter.upper()}. Each batch member counts as one picture and shares the slot's strength and role."
                },
            )
    for i in range(2, MAX_REFERENCES):
        more[slot_key("reference", i)] = (images, {"default": "none"})
        more[slot_key("strength", i)] = slider(2.0)
    return {"required": required, "optional": more}


class RefrainSetup(CardInputs):
    CATEGORY = "Refrain"
    DESCRIPTION = (
        "Share up to eight references. Multiple views of one person work with Two characters off. "
        "For two people use one card each. Extra Mix styles are shared. An IMAGE cable replaces the corresponding card."
    )
    RETURN_TYPES = ("REFRAIN_SETUP",)
    RETURN_NAMES = ("references",)
    FUNCTION = "prepare"

    @classmethod
    def INPUT_TYPES(cls):
        return card_inputs(placement=True)

    def prepare(
        self,
        reference,
        mode,
        strength=1.0,
        fidelity=1.0,
        reference_2="none",
        strength_2=1.0,
        mix_roles="char,style",
        two_characters=False,
        layout="Free",
        divider=0.5,
        scope="Middle blocks",
        image_a=None,
        image_b=None,
        **more,
    ):
        from .studio import input_path

        if not (0 <= fidelity <= 1 and 0.25 <= divider <= 0.75):
            raise ValueError("Invalid reference fidelity or divider.")
        values = dict(
            more,
            reference=reference,
            reference_2=reference_2,
            strength=strength,
            strength_2=strength_2,
            mix_roles=mix_roles,
            image_a=image_a,
            image_b=image_b,
        )
        entries = unpack_cards(mode, values)
        tag = "none" if mode == TEXT_ONLY else MODES[mode]
        duo = two_characters and tag not in ("none", "style")
        route(entries, tag, duo)  # Validate before opening pictures or loading model weights.
        for name, _, _ in entries:
            if isinstance(name, str):
                input_path(name)
        return (Setup(entries, tag, duo, float(fidelity), layout, float(divider), scope),)
