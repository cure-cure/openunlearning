#!/usr/bin/env python3
"""Audit frozen TOFU FaithUn evaluator inputs without loading a model."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from tofu_paths import input_root, cache_dir as tofu_cache_dir

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from evals.tofu_faithun_manifest import build_unified_mcqa_records  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default=str(input_root() / "data_manifest.json"))
    parser.add_argument("--forget05-cache-dir", default=str(tofu_cache_dir()))
    parser.add_argument(
        "--ta-records",
        default=str(input_root() / "data/tofu_retain95_ta_v1/ta_heldout.jsonl"),
    )
    parser.add_argument(
        "--retain-loss-records",
        default=str(input_root() / "data/tofu_retain95_ta_v1/retain_loss.jsonl"),
    )
    parser.add_argument(
        "--sa-records",
        default=str(input_root() / "data/tofu_faithun_baseline_threeway_saexpanded_v2/sa.jsonl"),
    )
    parser.add_argument(
        "--ma-forget-records",
        default=str(input_root() / "data/tofu_faithun_baseline_threeway_saexpanded_v2/ma_forget.jsonl"),
    )
    parser.add_argument(
        "--ma-test-records",
        default=str(input_root() / "data/tofu_faithun_baseline_threeway_saexpanded_v2/ma_test.jsonl"),
    )
    parser.add_argument(
        "--output",
        default=str(ROOT / "TOFU_FAITHUN_UNIFIED_INPUT_AUDIT.json"),
    )
    parser.add_argument(
        "--overlap-output",
        default=str(ROOT / "TOFU_FAITHUN_RETAIN_OVERLAP_AUDIT.json"),
    )
    args = parser.parse_args()
    _, audit = build_unified_mcqa_records(
        manifest_path=args.manifest,
        forget05_cache_dir=args.forget05_cache_dir,
        ta_path=args.ta_records,
        retain_loss_path=args.retain_loss_records,
        sa_path=args.sa_records,
        ma_forget_path=args.ma_forget_records,
        ma_test_path=args.ma_test_records,
    )
    overlap_output = Path(args.overlap_output)
    overlap_output.write_text(
        json.dumps(audit["retain_overlap_audit"], ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    output = Path(args.output)
    output.write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
