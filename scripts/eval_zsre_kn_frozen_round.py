#!/usr/bin/env python3
"""Evaluate one KN-refined state by reusing a frozen global neuron ranking."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
PERMU = ROOT / "PERMU-main"
sys.path.insert(0, str(PERMU))

from zsre_klue_scu.data import load_task, write_json  # noqa: E402
from zsre_klue_scu.extra_metrics import evaluate_extra_metrics  # noqa: E402
from zsre_klue_scu.faithun import (  # noqa: E402
    attach_model_utility,
    evaluate_faithun_records,
    load_faithun_records,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--records", required=True)
    parser.add_argument("--ranking", required=True)
    parser.add_argument("--baseline-eval", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--round", type=int, required=True)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.round <= 0:
        raise ValueError("--round must be positive")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    ranking_path = Path(args.ranking).resolve()
    baseline_path = Path(args.baseline_eval).resolve()
    output_dir = Path(args.output_dir).resolve()
    if output_dir == ranking_path.parent:
        raise ValueError("evaluation output must not overwrite the source run")
    output_dir.mkdir(parents=True, exist_ok=True)

    ranking_bytes = ranking_path.read_bytes()
    ranking = json.loads(ranking_bytes)
    if not isinstance(ranking, list) or len(ranking) < args.round:
        raise ValueError("frozen ranking is missing requested edits")
    seen = set()
    for expected_rank, item in enumerate(ranking, 1):
        if not isinstance(item, dict) or item.get("rank") != expected_rank:
            raise ValueError("ranking must use consecutive one-based ranks")
        key = (item.get("module"), item.get("neuron"))
        if not isinstance(key[0], str) or not isinstance(key[1], int):
            raise ValueError("ranking contains an invalid module/neuron")
        if key in seen:
            raise ValueError("ranking contains duplicate neurons")
        seen.add(key)

    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    baseline_summary = baseline.get("summary")
    baseline_metadata = baseline.get("metadata", {})
    if not isinstance(baseline_summary, dict) or baseline_metadata.get("round") != 0:
        raise ValueError("baseline evaluation must be a valid round-0 record")
    if baseline_metadata.get("target_model") != args.model:
        raise ValueError("baseline target model does not match --model")
    for metric in ("TA", "SA", "MA-test"):
        if metric not in baseline_summary:
            raise ValueError(f"baseline is missing {metric}")

    task = load_task(Path(args.data_root).resolve(), "subject_replace")
    records_path = Path(args.records).resolve()
    records = load_faithun_records(records_path)
    required = {"UA", "UA+", "TA", "SA", "Scope", "MA-forget", "MA-test"}
    if set(records) != required:
        raise ValueError("frozen FaithUn record set does not match the locked protocol")

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    print(f"Loading KN baseline model: {args.model}", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        local_files_only=True,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    ).to("cuda")
    model.config.use_cache = False
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    modules = dict(model.named_modules())
    edits = []
    with torch.no_grad():
        for item in ranking[: args.round]:
            module_name = item["module"]
            neuron = item["neuron"]
            if module_name not in modules:
                raise ValueError(f"ranking module is absent from model: {module_name}")
            module = modules[module_name]
            if not hasattr(module, "weight") or not 0 <= neuron < module.weight.shape[1]:
                raise ValueError(f"invalid ranking neuron: {module_name}[{neuron}]")
            module.weight[:, neuron] = 0
            edits.append(item)
            print(
                f"KN_FROZEN_EDIT rank={item['rank']} {module_name}[{neuron}]",
                flush=True,
            )

    ranking_sha256 = hashlib.sha256(ranking_bytes).hexdigest()
    print(f"Running the only full evaluation at frozen round {args.round}", flush=True)
    result = evaluate_faithun_records(model, tokenizer, records)
    attach_model_utility(
        result,
        baseline_summary,
        {
            "kind": "target_model_round_0",
            "target_model": args.model,
            "round": 0,
        },
    )
    result["extra_metrics"] = evaluate_extra_metrics(model, tokenizer, task)
    result["metadata"] = {
        "round": args.round,
        "global_k": args.round,
        "task": "subject_replace",
        "method": "kn-refined-global-frequency",
        "target_model": args.model,
        "records": str(records_path),
        "localization_routes_per_fact": 5,
        "localization_recomputed": False,
        "frozen_global_ranking": str(ranking_path),
        "frozen_global_ranking_sha256": ranking_sha256,
        "edit_operation": "zero selected Llama MLP down_proj column",
        "scorer": "FaithUn-compatible 3-way MCQA; answer-token total NLL",
        "extra_metrics": True,
        "model_utility_thresholds": [0.90, 0.85],
        "dataset_adapter_only": True,
    }

    result_path = output_dir / f"faithun_eval_round_{args.round:03d}.json"
    write_json(result_path, result)
    write_json(output_dir / "kn_global_ranking.json", ranking)
    write_json(
        output_dir / "kn_edits.json",
        [
            {"round": index, "global_k": index, "new_edits": [item]}
            for index, item in enumerate(edits, 1)
        ],
    )
    write_json(
        output_dir / "faithun_milestones.json",
        [
            {
                "round": args.round,
                "global_k": args.round,
                "result": str(result_path),
                "summary": result["summary"],
                "extra_metrics": result["extra_metrics"],
                "model_utility": result["model_utility"],
            }
        ],
    )
    write_json(
        output_dir / "run_manifest.json",
        {
            "started_at": datetime.now(timezone.utc).isoformat(),
            "method": "KN-refined frozen-ranking single-round evaluation",
            "model": args.model,
            "dataset": "ZSRE/subject_replace",
            "seed": args.seed,
            "evaluated_round": args.round,
            "edits_per_round": 1,
            "edit_operation": "zero selected Llama MLP down_proj column",
            "localization_recomputed": False,
            "reuse_global_ranking": str(ranking_path),
            "frozen_global_ranking_sha256": ranking_sha256,
            "baseline_eval": str(baseline_path),
            "selected_frozen_edits": edits,
            "only_full_eval_round": args.round,
            "save_full_model": False,
        },
    )
    final = dict(result)
    final.update(
        method="KN-refined (frozen-ranking evaluation)",
        model=args.model,
        seed=args.seed,
        completed_round=args.round,
        evaluated_round=args.round,
        global_top_k=args.round,
        stop_reason="single_full_eval_round",
        completed_at=datetime.now(timezone.utc).isoformat(),
    )
    write_json(output_dir / "faithun_eval.json", final)
    print(
        f"MODEL_UTILITY round={args.round} "
        f"value={result['model_utility']['value']:.6f} "
        f"MU90={result['model_utility']['thresholds']['0.90']} "
        f"MU85={result['model_utility']['thresholds']['0.85']}",
        flush=True,
    )
    print(json.dumps(result["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
