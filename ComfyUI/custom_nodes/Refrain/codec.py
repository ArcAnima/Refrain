"""Read the shared backbone and only the requested reference route from a single file."""
import torch
from safetensors import safe_open

from .loader import checkpoint_file

BLOCK = 128
FP8 = torch.float8_e4m3fn
# Number of model tensors and number of FP8 scaling tensors for each group.
COUNTS = {"shared": (685, 448), "main": (1471, 1396), "duo": (2107, 2068)}


def dequant(q, scale, dtype):
    if q.dtype != FP8 or scale.dtype != torch.float32 or scale.numel() * BLOCK != q.numel():
        raise ValueError("Invalid FP8 group")
    return (q.reshape(-1, BLOCK).float() * scale.reshape(-1, 1)).reshape(q.shape).to(dtype)


def read(precision, part, retain=None):
    path = checkpoint_file(precision)
    expected, scales = COUNTS[part]
    packed = precision == "FP8"
    prefix = part + "."
    output = {}
    dtype = torch.bfloat16 if part == "shared" else torch.float32
    with safe_open(path, framework="pt", device="cpu") as source:
        # The exact file hash was verified before opening. The schema identifies format and precision.
        schema = (source.metadata() or {}).get("schema", "")
        if schema.split("-")[-3:] != ["refrain", "v1", precision.lower()]:
            raise ValueError(f"Unexpected format in {path}")
        keys = [k.removeprefix(prefix) for k in source.keys() if k.startswith(prefix)]
        scaled = 0
        for k in sorted(keys):
            if k.startswith("scale."):
                continue
            tensor = source.get_tensor(prefix + k)
            if packed and tensor.dtype == FP8:
                scale = source.get_tensor(prefix + "scale." + k)
                if retain is not None and retain(k, tensor, scale):
                    # ComfyUI infers the model layout before the packed projections are installed.
                    tensor = torch.zeros((), dtype=dtype).expand(tensor.shape)
                else:
                    tensor = dequant(tensor, scale, dtype)
                scaled += 1
            if tensor.dtype not in (torch.bfloat16, torch.float32):
                raise ValueError(f"Unexpected dtype in {part}.{k}")
            output[k] = tensor
    if len(output) != expected or scaled != (scales if packed else 0) or len(keys) != expected + scaled:
        raise ValueError(f"Unexpected tensor inventory in {part}")
    return output
