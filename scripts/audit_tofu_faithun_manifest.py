#!/usr/bin/env python3
"""Audit the uploaded TOFU manifest before any FaithUn-style evaluation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from tofu_paths import input_root, cache_dir as tofu_cache_dir

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from evals.tofu_faithun_manifest import audit_manifest  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default=str(input_root() / "data_manifest.json"))
    parser.add_argument(
        "--output", default=str(ROOT / "TOFU_FAITHUN_MANIFEST_AUDIT.json")
    )
    args = parser.parse_args()
    result = audit_manifest(args.manifest)
    output = Path(args.output)
    output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
