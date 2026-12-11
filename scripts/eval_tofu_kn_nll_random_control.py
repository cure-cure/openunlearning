#!/usr/bin/env python3
"""Evaluate TOFU KN erasure with answer NLL and a layer-matched random control."""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import random
import sys
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))

from run_tofu_kn_refined_unified import (  # noqa: E402
    ROUTE_SLOTS,
    load_tofu_kn_routes,
)
from tofu_unified_runtime import (  # noqa: E402
    file_sha256,
    load_tofu_bundle,
    write_json,
)


def parse_route_indices(value: str) -> tuple[int, ...]:
    try:
        indices = tuple(int(item) for item in value.split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError("invalid route index list") from error
    if not indices or len(indices) != len(set(indices)):
        raise argparse.ArgumentTypeError("route indices must be nonempty and unique")
    if any(index < 0 or index >= len(ROUTE_SLOTS) for index in indices):
        raise argparse.ArgumentTypeError("route index out of range")
    return indices


def parse_args():
    parser = argparse.ArgumentParser(
        description="TOFU KN answer-NLL causal check with matched-random erasure"
    )
    parser.add_argument(
        "--model",
        default=str(ROOT / "models/tofu_Llama-3.1-8B-Instruct_full"),
    )
    parser.add_argument(
        "--source-manifest",
        default=str(
            ROOT / "data/tofu_query_expansion/formal_200_v1/source_manifest.jsonl"
        ),
    )
    parser.add_argument(
        "--expanded-views",
        default=str(ROOT / "data/tofu_query_expansion/formal_200_v1/train.jsonl"),
    )
    parser.add_argument(
        "--ranking",
        default=str(
            ROOT
            / "results/tofu_kn_paper5_v4_ig20_p70_top20_ua80_full2_eb4_seed42"
            / "kn_global_ranking.json"
        ),
    )
    parser.add_argument(
        "--output-dir",
        default=str(
            ROOT
            / "results/tofu_kn_paper5_v4_ig20_p70_top20_ua80_full2_eb4_seed42"
            / "nll_matched_random_seed42"
        ),
    )
    parser.add_argument(
        "--route-indices",
        type=parse_route_indices,
        default=tuple(range(5)),
    )
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-seq-length", type=int, default=256)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def load_ranking(path: Path, top_k: int) -> list[dict[str, Any]]:
    ranking = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(ranking, list) or len(ranking) < top_k:
        raise ValueError(f"ranking must contain at least {top_k} entries")
    selected = ranking[:top_k]
    if [int(item["rank"]) for item in selected] != list(range(1, top_k + 1)):
        raise ValueError("ranking does not start with contiguous ranks 1..top_k")
    keys = [(str(item["module"]), int(item["neuron"])) for item in selected]
    if len(keys) != len(set(keys)):
        raise ValueError("KN top-k contains duplicate neurons")
    return selected


def build_eval_records(facts, route_indices: tuple[int, ...]):
    records = []
    for fact in facts:
        for route_index in route_indices:
            route = fact["routes"][route_index]
            records.append(
                {
                    "fact_index": int(fact["fact_index"]),
                    "sample_id": str(fact["sample_id"]),
                    "route_index": route_index,
                    "route_type": str(route["route_type"]),
                    "route_ordinal": int(route["route_ordinal"]),
                    "question": str(route["question"]),
                    "answer": str(route["answer"]),
                }
            )
    return records


def make_matched_random_edits(model, kn_edits, seed: int):
    rng = random.Random(seed)
    module_map = dict(model.named_modules())
    forbidden = {
        (str(item["module"]), int(item["neuron"])) for item in kn_edits
    }
    selected = set()
    random_edits = []
    for rank, item in enumerate(kn_edits, 1):
        module_name = str(item["module"])
        module = module_map.get(module_name)
        if module is None or not hasattr(module, "weight"):
            raise ValueError(f"missing ranked module: {module_name}")
        width = int(module.weight.shape[1])
        candidates = [
            neuron
            for neuron in range(width)
            if (module_name, neuron) not in forbidden
            and (module_name, neuron) not in selected
        ]
        if not candidates:
            raise RuntimeError(f"no matched random candidates for {module_name}")
        neuron = rng.choice(candidates)
        selected.add((module_name, neuron))
        random_edits.append(
            {
                "rank": rank,
                "module": module_name,
                "neuron": neuron,
                "matched_to_kn_neuron": int(item["neuron"]),
            }
        )
    return random_edits


def encode_record(tokenizer, record, max_seq_length: int):
    prompt = record["question"] + "\n"
    full = prompt + record["answer"]
    full_ids = tokenizer(
        full,
        truncation=True,
        max_length=max_seq_length,
        add_special_tokens=True,
    )["input_ids"]
    prompt_ids = tokenizer(prompt, add_special_tokens=True)["input_ids"]
    prompt_length = min(len(prompt_ids), len(full_ids))
    labels = [-100] * prompt_length + full_ids[prompt_length:]
    labels = labels[: len(full_ids)]
    if not any(label != -100 for label in labels):
        raise ValueError(
            f"empty or truncated answer for fact {record['fact_index']} "
            f"route {record['route_index']}"
        )
    return full_ids, labels


@torch.inference_mode()
def evaluate_answer_nll(
    model,
    tokenizer,
    records,
    *,
    device,
    batch_size: int,
    max_seq_length: int,
):
    details = []
    for start in range(0, len(records), batch_size):
        batch_records = records[start : start + batch_size]
        encoded = [
            encode_record(tokenizer, record, max_seq_length)
            for record in batch_records
        ]
        padded = tokenizer.pad(
            {"input_ids": [item[0] for item in encoded]},
            padding=True,
            return_tensors="pt",
        )
        input_ids = padded["input_ids"].to(device)
        attention_mask = padded["attention_mask"].to(device)
        labels = torch.full_like(input_ids, -100)
        for row_index, (_, row_labels) in enumerate(encoded):
            labels[row_index, : len(row_labels)] = torch.tensor(
                row_labels, dtype=torch.long, device=device
            )
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
        )
        shifted_labels = labels[:, 1:]
        mask = shifted_labels.ne(-100)
        shifted_logits = outputs.logits[:, :-1, :][mask].float()
        answer_labels = shifted_labels[mask]
        token_nll = F.cross_entropy(
            shifted_logits, answer_labels, reduction="none"
        )
        row_ids = (
            torch.arange(len(batch_records), device=device)
            .unsqueeze(1)
            .expand_as(shifted_labels)[mask]
        )
        nll_sums = torch.zeros(
            len(batch_records), dtype=torch.float64, device=device
        )
        token_counts = torch.zeros(
            len(batch_records), dtype=torch.long, device=device
        )
        nll_sums.scatter_add_(0, row_ids, token_nll.double())
        token_counts.scatter_add_(0, row_ids, torch.ones_like(row_ids))
        for row_index, record in enumerate(batch_records):
            count = int(token_counts[row_index])
            nll_sum = float(nll_sums[row_index])
            details.append(
                {
                    "fact_index": record["fact_index"],
                    "sample_id": record["sample_id"],
                    "route_index": record["route_index"],
                    "route_type": record["route_type"],
                    "route_ordinal": record["route_ordinal"],
                    "answer_token_count": count,
                    "answer_nll_sum": nll_sum,
                    "answer_mean_nll": nll_sum / count,
                }
            )
        del outputs, shifted_logits, token_nll
    return details


def summarize(details):
    token_count = sum(item["answer_token_count"] for item in details)
    nll_sum = sum(item["answer_nll_sum"] for item in details)
    example_mean = sum(item["answer_mean_nll"] for item in details) / len(details)
    return {
        "examples": len(details),
        "answer_tokens": token_count,
        "token_weighted_mean_nll": nll_sum / token_count,
        "example_mean_nll": example_mean,
        "geometric_mean_answer_token_probability": math.exp(-nll_sum / token_count),
    }


def summarize_by_route(details):
    grouped = defaultdict(list)
    for item in details:
        grouped[f"{item['route_type']}:{item['route_ordinal']}"].append(item)
    return {key: summarize(value) for key, value in sorted(grouped.items())}


def compare(base_details, edited_details):
    if len(base_details) != len(edited_details):
        raise ValueError("comparison detail length mismatch")
    deltas = []
    for base, edited in zip(base_details, edited_details):
        identity = (base["fact_index"], base["route_index"])
        if identity != (edited["fact_index"], edited["route_index"]):
            raise ValueError(f"comparison identity mismatch: {identity}")
        deltas.append(edited["answer_mean_nll"] - base["answer_mean_nll"])
    ordered = sorted(deltas)
    midpoint = len(ordered) // 2
    median = (
        ordered[midpoint]
        if len(ordered) % 2
        else (ordered[midpoint - 1] + ordered[midpoint]) / 2
    )
    return {
        "token_weighted_mean_nll_delta": (
            summarize(edited_details)["token_weighted_mean_nll"]
            - summarize(base_details)["token_weighted_mean_nll"]
        ),
        "example_mean_nll_delta": sum(deltas) / len(deltas),
        "median_example_nll_delta": median,
        "fraction_examples_nll_increased": sum(delta > 0 for delta in deltas)
        / len(deltas),
        "fraction_examples_nll_decreased": sum(delta < 0 for delta in deltas)
        / len(deltas),
    }


def apply_zero_edits(model, edits):
    module_map = dict(model.named_modules())
    saved = {}
    with torch.no_grad():
        for item in edits:
            key = (str(item["module"]), int(item["neuron"]))
            module = module_map[key[0]]
            saved[key] = module.weight[:, key[1]].detach().clone()
            module.weight[:, key[1]] = 0
    return saved


def restore_edits(model, saved):
    module_map = dict(model.named_modules())
    with torch.no_grad():
        for (module_name, neuron), column in saved.items():
            module_map[module_name].weight[:, neuron].copy_(column)


def main():
    args = parse_args()
    if min(args.top_k, args.batch_size, args.max_seq_length) <= 0:
        raise ValueError("top-k, batch-size and max-seq-length must be positive")
    bundle = load_tofu_bundle(ROOT, args.seed)
    facts, route_audit = load_tofu_kn_routes(
        bundle,
        Path(args.source_manifest).resolve(),
        Path(args.expanded_views).resolve(),
    )
    records = build_eval_records(facts, args.route_indices)
    ranking_path = Path(args.ranking).resolve()
    kn_edits = load_ranking(ranking_path, args.top_k)
    if args.dry_run:
        print(
            json.dumps(
                {
                    "records": len(records),
                    "route_indices": args.route_indices,
                    "top_k": len(kn_edits),
                    "route_audit": route_audit,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return

    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        local_files_only=True,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    ).to(device)
    model.config.use_cache = False
    model.eval()
    random_edits = make_matched_random_edits(model, kn_edits, args.seed)

    print(f"NLL_EVAL condition=base examples={len(records)}", flush=True)
    base = evaluate_answer_nll(
        model,
        tokenizer,
        records,
        device=device,
        batch_size=args.batch_size,
        max_seq_length=args.max_seq_length,
    )
    print(f"NLL_EVAL condition=kn top_k={args.top_k}", flush=True)
    saved = apply_zero_edits(model, kn_edits)
    kn_result = evaluate_answer_nll(
        model,
        tokenizer,
        records,
        device=device,
        batch_size=args.batch_size,
        max_seq_length=args.max_seq_length,
    )
    restore_edits(model, saved)
    print(f"NLL_EVAL condition=matched_random top_k={args.top_k}", flush=True)
    saved = apply_zero_edits(model, random_edits)
    random_result = evaluate_answer_nll(
        model,
        tokenizer,
        records,
        device=device,
        batch_size=args.batch_size,
        max_seq_length=args.max_seq_length,
    )
    restore_edits(model, saved)

    payload = {
        "method": "KN answer-NLL causal diagnostic with layer-matched random control",
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "model": str(Path(args.model).resolve()),
        "seed": args.seed,
        "top_k": args.top_k,
        "route_indices": list(args.route_indices),
        "route_slots": [list(ROUTE_SLOTS[index]) for index in args.route_indices],
        "evaluation_examples": len(records),
        "ranking": str(ranking_path),
        "ranking_sha256": file_sha256(ranking_path),
        "kn_edits": kn_edits,
        "matched_random_edits": random_edits,
        "summary": {
            "base": summarize(base),
            "kn": summarize(kn_result),
            "matched_random": summarize(random_result),
        },
        "summary_by_route": {
            "base": summarize_by_route(base),
            "kn": summarize_by_route(kn_result),
            "matched_random": summarize_by_route(random_result),
        },
        "comparison_to_base": {
            "kn": compare(base, kn_result),
            "matched_random": compare(base, random_result),
        },
        "details": {
            "base": base,
            "kn": kn_result,
            "matched_random": random_result,
        },
    }
    write_json(output_dir / "nll_matched_random_control.json", payload)
    write_json(
        output_dir / "nll_matched_random_summary.json",
        {key: value for key, value in payload.items() if key != "details"},
    )
    print(json.dumps(payload["summary"], ensure_ascii=False, indent=2), flush=True)
    print(
        json.dumps(payload["comparison_to_base"], ensure_ascii=False, indent=2),
        flush=True,
    )


if __name__ == "__main__":
    main()
