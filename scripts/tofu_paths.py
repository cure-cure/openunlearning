"""Local inputs for the code-only distribution. No run history is required."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def input_root(root=ROOT):
    return Path(os.environ.get("TOFU_DATA_DIR", root)).expanduser().resolve()


def cache_dir(root=ROOT):
    return Path(os.environ.get("TOFU_CACHE_DIR", input_root(root) / ".hf_cache")).expanduser().resolve()


def baseline_dir(split, root=ROOT):
    if split not in {"forget01", "forget05", "forget10"}:
        raise ValueError("Unknown TOFU split")
    base = Path(os.environ.get("TOFU_BASELINE_DIR", input_root(root) / ".local/tofu-v4"))
    return base.expanduser().resolve() / split
