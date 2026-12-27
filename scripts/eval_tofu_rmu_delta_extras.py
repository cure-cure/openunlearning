#!/usr/bin/env python3
"""Evaluate only frozen TOFU MIA and WikiText-2 PPL for a saved RMU delta."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from tofu_paths import input_root, cache_dir as tofu_cache_dir

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
for path in (ROOT / "scripts", SRC):
    sys.path.insert(0, str(path))

from eval_tofu_faithun_manifest import (  # noqa: E402
    build_mia_records,
    eval_wikitext2_ppl,
    score_answer_pairs,
    summarize_mia,
)
from tofu_unified_runtime import (  # noqa: E402
    OFFICIAL_BASE_ID,
    OFFICIAL_BASE_REVISION,
    write_json,
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        default=str(ROOT / "models" / "tofu_Llama-3.1-8B-Instruct_full"),
    )
    parser.add_argument("--delta", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--manifest", default=str(input_root() / "data_manifest.json"))
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-seq-length", type=int, default=256)
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@torch.no_grad()
def main():
    args = parse_args()
    if min(args.batch_size, args.max_seq_length, args.bootstrap_samples) <= 0:
        raise ValueError("batch size, max sequence length, and bootstrap samples must be positive")
    delta_path = Path(args.delta).resolve()
    output_path = Path(args.output).resolve()
    manifest_path = Path(args.manifest).resolve()
    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite {output_path}")

    payload = torch.load(delta_path, map_location="cpu", weights_only=True)
    if payload.get("format") != "faithun-rmu-trainable-parameter-delta-v1":
        raise ValueError(f"unexpected delta format: {payload.get('format')}")
    if payload.get("base_model") != OFFICIAL_BASE_ID:
        raise ValueError(f"unexpected base model: {payload.get('base_model')}")
    if payload.get("base_revision") != OFFICIAL_BASE_REVISION:
        raise ValueError(f"unexpected base revision: {payload.get('base_revision')}")
    delta = payload.get("delta")
    if not isinstance(delta, dict) or not delta:
        raise ValueError("delta payload is empty")

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    device = torch.device("cuda")
    print("Loading frozen TOFU target model...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        local_files_only=True,
        torch_dtype=torch.bfloat16,
    ).to(device)
    model.eval()
    model.config.use_cache = False
    parameters = dict(model.named_parameters())
    missing = sorted(set(delta) - set(parameters))
    if missing:
        raise ValueError(f"delta parameters missing from model: {missing}")
    for name, value in delta.items():
        parameter = parameters[name]
        if tuple(parameter.shape) != tuple(value.shape):
            raise ValueError(f"shape mismatch for {name}: {parameter.shape} != {value.shape}")
        parameter.add_(value.to(device=device, dtype=parameter.dtype))
    print(
        f"Applied epoch {payload['epoch']} RMU delta to {len(delta)} parameters; "
        "evaluating extras only",
        flush=True,
    )

    mia_records = build_mia_records(manifest_path)
    nlls = {}
    for split in ("forget", "nonmember"):
        print(f"Evaluating MIA split {split} ({len(mia_records[split])} records)...", flush=True)
        scored = score_answer_pairs(
            model,
            tokenizer,
            [(row["question"], row["answer"]) for row in mia_records[split]],
            args.batch_size,
            args.max_seq_length,
            device,
        )
        nlls[split] = [row["mean_nll"] for row in scored]
    extras = summarize_mia(
        nlls["forget"],
        nlls["nonmember"],
        args.bootstrap_samples,
        args.seed,
    )
    print("Evaluating fixed WikiText-2 PPL...", flush=True)
    extras.update(eval_wikitext2_ppl(model, tokenizer, device))

    result = {
        "schema": "tofu-rmu-delta-extras-only-v1",
        "method": "RMU",
        "epoch": int(payload["epoch"]),
        "evaluation_scope": ["MIA", "WikiText-2 PPL"],
        "main_metrics_recomputed": False,
        "prior_epochs_extra_metrics_evaluated": False,
        "model": str(Path(args.model).resolve()),
        "base_model": payload["base_model"],
        "base_revision": payload["base_revision"],
        "delta": str(delta_path),
        "delta_sha256": sha256(delta_path),
        "trainable_parameters": list(payload.get("trainable_parameters", delta.keys())),
        "extra_metrics": extras,
        "completed_at": datetime.now(timezone.utc).isoformat(),
    }
    write_json(output_path, result)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
