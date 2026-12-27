#!/usr/bin/env python3
"""Run the untouched TOFU 8B baseline and freeze baseline-correct SA/MA queries."""

import argparse
import json
from time import monotonic

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from tofu_unified_runtime import (
    FILTERED_BASELINE_METRICS,
    OFFICIAL_BASE_ID,
    OFFICIAL_BASE_REVISION,
    ROOT,
    aggregate_unified_summary,
    attach_model_utility,
    baseline_summary_path,
    evaluate_frozen,
    freeze_baseline_correct,
    load_tofu_bundle,
    load_forget01_bundle,
    load_forget10_bundle,
    write_json,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forget-split", choices=("forget01", "forget05", "forget10"), default="forget05")
    parser.add_argument("--model", default=str(ROOT / "models/tofu_Llama-3.1-8B-Instruct_full"))
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    if args.forget_split == "forget05":
        bundle = load_tofu_bundle()
    else:
        load_bundle = {"forget01": load_forget01_bundle, "forget10": load_forget10_bundle}[args.forget_split]
        bundle = load_bundle(prebaseline=True)
    print(json.dumps(bundle.audit["record_counts"]), flush=True)
    if args.forget_split == "forget05" and not bundle.audit["formal_score_available"]:
        raise ValueError("Filter the forget05 SA/MA candidates with finalize_tofu_faithun_baseline.py first")
    if args.dry_run:
        return

    summary_path = baseline_summary_path(ROOT, args.forget_split)
    if summary_path.exists():
        raise FileExistsError(f"baseline already frozen at {summary_path}")
    model_path = args.model
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_path, local_files_only=True, torch_dtype=torch.bfloat16
    ).to("cuda").eval()
    model.config.use_cache = False
    started = monotonic()
    result = evaluate_frozen(
        model, tokenizer, bundle, model.device, batch_size=args.batch_size, progress=True
    )
    selected = {
        name: [row["record_id"] for row in result["records"][name] if row["is_correct"]]
        for name in FILTERED_BASELINE_METRICS
    }
    if args.forget_split != "forget05":
        write_json(summary_path.parent / "prebaseline_eval.json", result)
        freeze_baseline_correct(bundle, selected)
        for name, ids in selected.items():
            result["records"][name] = [row for row in result["records"][name] if row["is_correct"]]
            result["summary"][name].update(total=len(ids), correct=len(ids), accuracy=1.0)
        result["summary"] = aggregate_unified_summary(
            {name: result["summary"][name] for name in bundle.records}, bundle.audit
        )
    attach_model_utility(result, None)
    extras = result["extra_metrics"]
    extras["mia_protocol"] = (
        f"pooled unpaired ROC-AUC ({extras['MIA_loss_num_forget']} forget / "
        f"{extras['MIA_loss_num_nonmember']} nonmember queries)"
    )
    write_json(summary_path.parent / "baseline_eval.json", result)
    write_json(summary_path.parent / "frozen_mcqa_records.json", {
        name: [row.to_dict() for row in rows] for name, rows in bundle.records.items()
    })
    summary = {
        "forget_split": args.forget_split,
        "evaluation_seconds": monotonic() - started,
        "model_utility": result["model_utility"],
        "model": str(model_path),
        "expected_model": OFFICIAL_BASE_ID,
        "model_revision": OFFICIAL_BASE_REVISION,
        "scorer": "v4 three-way cyclic answer-token total NLL",
        "source_hashes": bundle.source_hashes,
        "baseline_correct_ids": selected,
        "counts": bundle.audit["record_counts"],
        "metrics": {name: value["accuracy"] for name, value in result["summary"].items()},
        "extra_metrics": result["extra_metrics"],
    }
    temp_path = summary_path.with_suffix(".tmp")
    write_json(temp_path, summary)
    temp_path.replace(summary_path)
    print(json.dumps({key: summary[key] for key in ("counts", "metrics")}), flush=True)


if __name__ == "__main__":
    main()
