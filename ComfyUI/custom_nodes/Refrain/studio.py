"""Load 28 physical blocks. The two routes are selected by the active reference cards."""

import inspect
from pathlib import Path
from weakref import WeakValueDictionary

import comfy.model_management as mm
import comfy.sd
import comfy.utils
import folder_paths
import numpy as np
import torch
from PIL import Image, ImageOps

from . import codec, native, memory as mem
from .controls import CardInputs, card_inputs
from .schedule import KEPT
from .engine import KEY, Package, attach
from .loader import CHECKPOINTS, asset
from .references import MAX_REFERENCES, MODES, route, slot_key, unpack_cards
from .runtime import encode_image

def backbone(precision, native_device=None):
    retained = {}

    def keep_fp8(key, q, s):
        if not native.selected(key):
            return False
        _, _, idx, suffix = key.split(".", 3)
        if s.dtype != torch.float32 or not torch.isfinite(s).all():
            raise ValueError("Invalid FP8 scales")
        retained[(KEPT.index(int(idx)), suffix.removesuffix(".weight"))] = (q, s)
        return True

    source = codec.read(
        precision, "shared", retain=keep_fp8 if native_device is not None else None
    )
    sd = {}
    for key, value in source.items():
        key = key.removeprefix("net.")
        if key.startswith("blocks."):
            _, idx, name = key.split(".", 2)
            key = f"blocks.{KEPT.index(int(idx))}.{name}"
        sd[key] = value
    fn = comfy.sd.load_diffusion_model_state_dict
    opts = {"model_options": {"dtype": torch.bfloat16}}
    if "disable_dynamic" in inspect.signature(fn).parameters:
        opts["disable_dynamic"] = True
    model = fn(sd, **opts)
    if model is None or len(model.get_model_object("diffusion_model").blocks) != 28:
        raise RuntimeError("This ComfyUI installation cannot load the Refrain backbone")
    if native_device is not None:
        if precision == "FP8" and len(retained) != len(native.LINEARS) * 28:
            raise ValueError("Missing native matrices")
        native.install(model, retained, native_device)
    return model


_models = WeakValueDictionary()
_assets = WeakValueDictionary()


def shared_base(precision, native_device=None):
    name = (precision, native_device)
    base = _models.get(name)
    if base is None:
        base = backbone(precision, native_device)
        _models[name] = base
    return base


class RefrainStudio:
    CATEGORY = "Refrain"
    RETURN_TYPES = ("MODEL", "CLIP", "VAE")
    RETURN_NAMES = RETURN_TYPES
    FUNCTION = "run"
    DESCRIPTION = "Refrain with built-in SnapRef. Select a checkpoint and depth. The two-person branch loads automatically when activated on the reference cards."

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "checkpoint": (
                    list(CHECKPOINTS),
                    {
                        "default": "BF16",
                        "tooltip": "Select the installed Refrain file. BF16 uses full inference precision. FP8 stores compact weights and runs natively where supported.",
                    },
                ),
                "loops": (
                    "INT",
                    {
                        "default": 2,
                        "min": 1,
                        "max": 3,
                        "step": 1,
                        "display": "slider",
                        "tooltip": "1 / 2 / 3 passes give 28 / 40 / 52 block calls. Two passes are the balanced default.",
                    },
                ),
                "engine": (
                    native.ENGINES,
                    {
                        "tooltip": "Auto follows checkpoint precision. Speed also combines low-rank updates. Explicit Native FP8 modes require a compatible GPU and can quantize BF16 weights at load time. Eager runs without native FP8 or graphs."
                    },
                ),
            },
            "optional": {
                "references": (
                    "REFRAIN_SETUP",
                    {"tooltip": "Connect Refrain References or leave blank for a text-only model."},
                ),
                "memory": (
                    mem.OPTIONS,
                    {
                        "default": mem.STANDARD,
                        "tooltip": "For Native FP8 without Speed. Balanced caches a limited amount on GPU. Minimum VRAM streams all reference K/V from host RAM. Other engines use Standard.",
                    },
                ),
            },
        }

    def run(self, checkpoint, loops, engine, references=None, memory=mem.STANDARD):
        result = self.load(checkpoint, loops, engine, references, memory)
        selection = result[0].get_attachment(KEY).engine
        if selection in (native.NATIVE, native.TURBO):
            label = (
                "W8A8"
                + (" · Speed" if selection == native.TURBO else "")
                + (" · online" if checkpoint == "BF16" else " · FP8 file")
            )
        else:
            label = "BF16 · " + selection + (" · FP8 decoded" if checkpoint == "FP8" else "")
        if memory != mem.STANDARD:
            label += " · " + result[0].get_attachment(KEY).policy
        return {
            "ui": {"refrain_precision": [label], "refrain_selection": [checkpoint, str(loops), engine, memory]},
            "result": result,
        }

    def load(self, checkpoint, loops, engine, references=None, memory=mem.STANDARD):
        if checkpoint not in CHECKPOINTS:
            raise ValueError("Choose BF16 or FP8 in Refrain Model.")
        precision = checkpoint
        if loops not in (1, 2, 3) or engine not in native.ENGINES:
            raise ValueError("Invalid depth or engine")
        device = mm.get_torch_device()
        engine = native.resolve(precision, engine, device)
        if memory not in mem.OPTIONS:
            raise ValueError("Invalid memory preference")
        policy = memory if engine == native.NATIVE else mem.STANDARD
        signature = (precision, loops, engine, device, policy)
        cached = getattr(self, "_last", None)
        if not cached or cached[0] != signature:
            if cached and (cached[1].compact or policy != mem.STANDARD):
                cached[1].discard(paths=True)
                torch.cuda.empty_cache()
            self._last = cached = None
            package, clip, vae = self._build(precision, loops, engine, device)
            package.policy = policy
            if package.compact:
                package.clip, package.vae = clip.patcher, vae.patcher
            # Only keep one active package per loader. References are attached
            # to fresh clones and never become part of the cached base.
            self._last = (signature, package, clip, vae)
        else:
            _, package, clip, vae = cached
        if package.compact:
            # The loader ran again, so this is a new immutable reference signature.
            if package.last_ref is not None or package.plans:
                package.discard()
                torch.cuda.empty_cache()
        model = attach(package.base, package)
        if references is not None:
            model = references.apply(model, clip, vae)
        return model, clip, vae

    @staticmethod
    def _build(precision, loops, engine, device):
        clip = _assets.get("clip")
        if clip is None:
            clip = comfy.sd.load_clip(
                ckpt_paths=[asset("text_encoders", "qwen_3_06b_base.safetensors")],
                clip_type=comfy.sd.CLIPType.STABLE_DIFFUSION,
                model_options={"initial_device": torch.device("cpu")},
            )
            _assets["clip"] = clip
        vae = _assets.get("vae")
        if vae is None:
            vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(asset("vae", "qwen_image_vae.safetensors")))
            _assets["vae"] = vae
        base = shared_base(precision, device if engine in (native.NATIVE, native.TURBO) else None)
        package = Package(precision, loops, engine, lambda route: codec.read(precision, route))
        package.base = base
        return package, clip, vae


def input_path(name):
    root = Path(folder_paths.get_input_directory()).resolve()
    p = (root / name).resolve()
    if (
        not p.is_relative_to(root)
        or not p.is_file()
        or p.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp", ".avif", ".bmp", ".tif", ".tiff"}
    ):
        raise ValueError("Choose a valid image in ComfyUI/input.")
    return p


def _open_reference(path):
    try:
        return Image.open(path)
    except Image.UnidentifiedImageError:
        # Older Pillow builds lack AVIF. Check the file, not the upload suffix.
        with path.open("rb") as source:
            header = source.read(32)
        if header[4:8] != b"ftyp" or not any(tag in header[8:] for tag in (b"avif", b"avis")):
            raise
        import av

        with av.open(str(path)) as container:
            frame = next(container.decode(video=0), None)
            if frame is None:
                raise ValueError(f"No image in {path.name}")
            return Image.fromarray(frame.to_ndarray(format="rgba"))


def pixels(name):
    with _open_reference(input_path(name)) as im:
        im = ImageOps.exif_transpose(im).convert("RGBA")
        image = Image.new("RGB", im.size, "white")
        image.paste(im, mask=im.getchannel("A"))
        return torch.from_numpy(np.asarray(image, dtype=np.float32) / 255.0)[None]


def with_refs(model, clip, vae, entries, mode, duo, fidelity):
    pkg = model.get_attachment(KEY)
    if not isinstance(pkg, Package):
        raise ValueError("Connect the model from Refrain Studio.")
    if not 0 <= fidelity <= 1:
        raise ValueError("Invalid Fidelity")
    role, active = route(entries, mode, duo)
    if not active:
        return (attach(model, pkg),)
    refs = []
    for im, r, w in active:
        if not (0 < w <= 2):
            raise ValueError("Each active weight must be in (0,2].")
        refs.append((encode_image(model, vae, pixels(im) if isinstance(im, str) else im), r, w))
    blank = clip.encode_from_tokens_scheduled(clip.tokenize(""))[0]
    return (attach(model, pkg, role, refs, blank, fidelity),)


def slider(top):
    return ("FLOAT", {"default": 1.0, "min": 0.0, "max": top, "step": 0.05})


class RefrainCards(CardInputs):
    CATEGORY = "Refrain"
    RETURN_TYPES = ("MODEL",)
    FUNCTION = "apply"
    DESCRIPTION = (
        "Up to eight weighted pictures. Turn off Two characters for multiple views. "
        "In Mix, choose a role per card. Two characters uses one picture per person and allows extra style references."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return card_inputs(placement=False)

    def apply(
        self,
        model,
        clip,
        vae,
        reference,
        mode,
        strength=1.0,
        fidelity=1.0,
        reference_2="none",
        strength_2=1.0,
        mix_roles="char,style",
        two_characters=False,
        **more,
    ):
        values = dict(
            more,
            reference=reference,
            reference_2=reference_2,
            strength=strength,
            strength_2=strength_2,
            mix_roles=mix_roles,
        )
        entries = unpack_cards(mode, values)
        return with_refs(model, clip, vae, entries, MODES[mode], two_characters, float(fidelity))


class RefrainImages:
    CATEGORY = "Refrain"
    RETURN_TYPES = ("MODEL",)
    FUNCTION = "apply"
    DESCRIPTION = (
        "Connect IMAGE sockets or batches, up to eight active pictures. Mix roles follow sockets "
        "in order. A batch shares one role and strength. For two people use one picture each."
    )

    @classmethod
    def INPUT_TYPES(cls):
        optional = {"image_2": ("IMAGE",)}
        for i in range(2, MAX_REFERENCES):
            optional[slot_key("image", i)] = ("IMAGE",)
            optional[slot_key("strength", i)] = slider(2.0)
        optional["mix_roles"] = (
            "STRING",
            {
                "default": "char,style",
                "tooltip": "Comma-separated role per socket: char, cs or style. Unspecified additional sockets default to style.",
            },
        )
        optional["two_characters"] = ("BOOLEAN", {"default": False})
        return {
            "required": {
                "model": ("MODEL",),
                "clip": ("CLIP",),
                "vae": ("VAE",),
                "image": ("IMAGE",),
                "mode": (list(MODES) + ["Two characters"],),
                "strength": slider(2.0),
                "strength_2": slider(2.0),
                "fidelity": slider(1.0),
            },
            "optional": optional,
        }

    def apply(self, model, clip, vae, image, mode, strength, strength_2, fidelity, image_2=None, **more):
        duo = mode == "Two characters" or more.get("two_characters", False)
        if mode == "Two characters":
            mode = "Character & Style"
        values = dict(more, image=image, image_2=image_2, strength=strength, strength_2=strength_2)
        entries = unpack_cards(mode, values, sockets_only=True)
        return with_refs(model, clip, vae, entries, MODES[mode], duo, float(fidelity))
