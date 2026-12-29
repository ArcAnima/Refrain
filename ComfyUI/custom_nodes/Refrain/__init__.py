"""Refrain custom nodes for ComfyUI."""

from .comparison import RefrainCompare
from .controls import RefrainSetup
from .placement import RefrainPlacement
from .preview import RefrainLoopPreview
from .studio import RefrainCards, RefrainImages, RefrainStudio

NODE_CLASS_MAPPINGS = {
    "RefrainCompare": RefrainCompare,
    "RefrainPlacement": RefrainPlacement,
    "RefrainStudio": RefrainStudio,
    "RefrainSetup": RefrainSetup,
    "RefrainCards": RefrainCards,
    "RefrainImages": RefrainImages,
    "RefrainLoopPreview": RefrainLoopPreview,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "RefrainCompare": "Refrain · Compare",
    "RefrainPlacement": "Refrain · Duo Placement",
    "RefrainStudio": "Refrain · Model",
    "RefrainSetup": "Refrain · References",
    "RefrainCards": "Refrain · SnapRef",
    "RefrainImages": "Refrain · Image Inputs",
    "RefrainLoopPreview": "Refrain · Loop Monitor",
}
WEB_DIRECTORY = "./web"
__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
