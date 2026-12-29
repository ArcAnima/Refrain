"""Resolve the selected Refrain file and its two shared conditioning assets."""
import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

import folder_paths

folder_paths.add_model_folder_path("refrain", os.path.join(folder_paths.models_dir, "refrain"))

CHECKPOINTS = ("BF16", "FP8")
HASHES = json.loads(Path(__file__).with_name("checksums.json").read_bytes())


@lru_cache(maxsize=24)
def _sha(path, mtime_ns, size, inode):
    with open(path, "rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def asset(category, filename):
    key = category + "/" + filename
    expected = HASHES[key]
    try:
        path = folder_paths.get_full_path_or_raise(category, filename)
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Missing file: models/{key}") from exc
    stat = os.stat(path)
    if _sha(path, stat.st_mtime_ns, stat.st_size, stat.st_ino) != expected:
        raise ValueError(f"Incorrect file at models/{key}. Check its SHA-256.")
    return path


def checkpoint_file(precision):
    if precision not in CHECKPOINTS:
        raise ValueError("Select BF16 or FP8.")
    return asset("refrain", f"Refrain-{precision}.safetensors")
