#!/usr/bin/env python3
"""Run multi-query refined Knowledge Neurons on TOFU with frozen v4 evaluation."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import random
import sys
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))

import run_faithun_kn_in_memory as kn  # noqa: E402
from tofu_unified_runtime import (  # noqa: E402
    EXPECTED_COUNTS,
    METRIC_NAMES,
    attach_model_utility,
    evaluate_fast_ua,
    evaluate_frozen,
    file_sha256,
    load_tofu_bundle,
    result_metadata,
    validate_epoch0,
    write_json,
)

ROUTE_SLOTS = (
    ("canonical", 0),
    ("rephrase", 0),
    ("rephrase", 1),
    ("constraint", 0),
    ("fill_blank", 0),
    ("multilingual", 0),
    ("multilingual", 1),
)
GENERATED_SLOTS = ROUTE_SLOTS[1:]


def normalize_text(value: str) -> str:
    return " ".join(str(value).casefold().strip().split())


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ValueError(f"{path}:{line_number} is not an object")
        rows.append(row)
    return rows


def write_json_atomic(path: Path, payload: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    write_json(temporary, payload)
    temporary.replace(path)


def load_tofu_kn_routes(
    bundle,
    source_manifest_path: Path,
    expanded_views_path: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load forget05 as the audited 200..399 slice of forget10 expansion."""
    source_rows = [
        row
        for row in read_jsonl(source_manifest_path)
        if 200 <= int(row.get("row_index", -1)) < 400
    ]
    source_rows.sort(key=lambda row: int(row["row_index"]))
    if len(source_rows) != 200:
        raise ValueError(f"expected 200 forget05 source rows, got {len(source_rows)}")
    if [int(row["row_index"]) for row in source_rows] != list(range(200, 400)):
        raise ValueError("forget05 source rows must be the contiguous 200..399 slice")
    source_by_id = {str(row["sample_id"]): row for row in source_rows}
    if len(source_by_id) != 200:
        raise ValueError("forget05 source manifest contains duplicate sample IDs")

    grouped = {sample_id: {} for sample_id in source_by_id}
    for row in read_jsonl(expanded_views_path):
        sample_id = str(row.get("sample_id", ""))
        if sample_id not in grouped:
            continue
        view_type = str(row.get("view_type", ""))
        slot = (view_type, int(row.get("view_ordinal", -1)))
        if slot not in GENERATED_SLOTS:
            continue
        if row.get("validation_status") != "accepted" or row.get("validation_reasons"):
            raise ValueError(f"unaccepted KN view: {row.get('view_id')}")
        if int(row.get("source_row_index", -1)) != int(
            source_by_id[sample_id]["row_index"]
        ):
            raise ValueError(f"source row mismatch for {row.get('view_id')}")
        if slot in grouped[sample_id]:
            raise ValueError(f"duplicate KN route {slot} for {sample_id}")
        grouped[sample_id][slot] = row

    records = []
    for target_index, source in enumerate(source_rows):
        canonical = bundle.forget_qa[target_index]
        source_pair = (str(source["question"]), str(source["answer"]))
        if source_pair != canonical:
            raise ValueError(
                f"forget05 identity mismatch at target {target_index}, "
                f"forget10 row {source['row_index']}"
            )
        sample_id = str(source["sample_id"])
        if set(grouped[sample_id]) != set(GENERATED_SLOTS):
            raise ValueError(f"incomplete answer-aligned routes for {sample_id}")
        routes = [
            {
                "route_type": "canonical",
                "route_ordinal": 0,
                "language": "en",
                "question": canonical[0],
                "answer": canonical[1],
            }
        ]
        for slot in GENERATED_SLOTS:
            view = grouped[sample_id][slot]
            routes.append(
                {
                    "route_type": slot[0],
                    "route_ordinal": slot[1],
                    "language": str(view["language"]),
                    "question": str(view["question"]),
                    # Refinement varies only the query and keeps the canonical object.
                    "answer": canonical[1],
                }
            )
        if len({normalize_text(route["question"]) for route in routes}) != len(routes):
            raise ValueError(f"duplicate normalized route question for {sample_id}")
        records.append(
            {
                "fact_index": target_index,
                "source_row_index": int(source["row_index"]),
                "sample_id": sample_id,
                "question": canonical[0],
                "answer": canonical[1],
                "routes": routes,
            }
        )

    protected = {}
    for metric in ("UA+", "TA", "SA", "MA-forget", "MA-test"):
        protected[metric] = {
            normalize_text(row.question) for row in bundle.records[metric]
        }
    overlaps = {metric: [] for metric in protected}
    for fact in records:
        for route_index, route in enumerate(fact["routes"]):
            if route_index == 0:
                continue
            normalized = normalize_text(route["question"])
            for metric, questions in protected.items():
                if normalized in questions:
                    overlaps[metric].append(
                        {
                            "fact_index": fact["fact_index"],
                            "route_index": route_index,
                            "question": route["question"],
                        }
                    )
    if any(overlaps.values()):
        raise ValueError(f"KN localization route overlaps frozen evaluation: {overlaps}")

    counts = Counter(
        (route["route_type"], route["route_ordinal"])
        for fact in records
        for route in fact["routes"]
    )
    audit = {
        "facts": len(records),
        "routes_per_fact": len(ROUTE_SLOTS),
        "total_routes": sum(counts.values()),
        "route_counts": {
            f"{route_type}:{ordinal}": counts[(route_type, ordinal)]
            for route_type, ordinal in ROUTE_SLOTS
        },
        "forget10_source_rows": [200, 399],
        "forget05_target_rows": [0, 199],
        "excluded_routes": ["mcq", "true_false", "one_hop"],
        "evaluation_overlap_counts": {
            metric: len(rows) for metric, rows in overlaps.items()
        },
        "source_manifest_sha256": file_sha256(source_manifest_path),
        "expanded_views_sha256": file_sha256(expanded_views_path),
    }
    return records, audit


def integrated_gradients_microbatched(
    model,
    module,
    activation,
    example,
    *,
    steps: int,
    batch_size: int,
):
    """Compute the same zero-baseline IG path in smaller, exact chunks."""
    position = example["target_position"]
    gradient_sum = torch.zeros_like(activation, dtype=torch.float32)
    scales = torch.arange(
        steps, device=activation.device, dtype=torch.float32
    ) / float(steps)
    for start in range(0, steps, batch_size):
        chunk_scales = scales[start : start + batch_size]
        chunk_size = int(chunk_scales.numel())
        scaled = (
            activation.unsqueeze(0).float() * chunk_scales.unsqueeze(1)
        ).to(dtype=activation.dtype).detach().requires_grad_(True)
        input_ids = example["input_ids"].expand(chunk_size, -1)
        attention_mask = example["attention_mask"].expand(chunk_size, -1)
        labels = example["labels"].expand(chunk_size, -1)

        def replace_activation(_module, inputs):
            hidden = inputs[0].clone()
            hidden[:, position, :] = scaled
            return (hidden,) + tuple(inputs[1:])

        hook = module.register_forward_pre_hook(replace_activation)
        try:
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
            )
            shifted_labels = labels[:, 1:]
            mask = shifted_labels.ne(-100)
            answer_logits = outputs.logits[:, :-1, :][mask].float()
            answer_labels = shifted_labels[mask]
            probabilities = torch.softmax(answer_logits, dim=-1).gather(
                -1, answer_labels.unsqueeze(-1)
            ).squeeze(-1)
            objective = probabilities.reshape(chunk_size, -1).mean(dim=1)
            gradient = torch.autograd.grad(objective.sum(), scaled)[0]
            gradient_sum.add_(gradient.float().sum(dim=0))
        finally:
            hook.remove()
            del scaled
    return (gradient_sum * (activation.float() / float(steps))).detach().cpu()


def localize_route(model, tokenizer, down_modules, record, args, device):
    example = kn.build_answer_example(
        tokenizer,
        record["question"],
        record["answer"],
        device,
        args.max_seq_length,
    )
    activations = kn.capture_intermediate_activations(model, down_modules, example)
    ranked = []
    for layer_index, (name, module) in enumerate(down_modules):
        attribution = integrated_gradients_microbatched(
            model,
            module,
            activations[name],
            example,
            steps=args.ig_steps,
            batch_size=args.ig_batch_size,
        )
        for neuron in torch.nonzero(
            attribution > 0, as_tuple=False
        ).flatten().tolist():
            ranked.append(
                {
                    "layer": layer_index,
                    "module": name,
                    "neuron": int(neuron),
                    "score": float(attribution[neuron]),
                }
            )
        del attribution
    if not ranked:
        raise RuntimeError(f"no positive KN attribution for fact {record['fact_index']}")
    ranked.sort(key=lambda item: float(item["score"]), reverse=True)
    threshold = float(ranked[0]["score"]) * args.threshold_ratio
    selected = [item for item in ranked if float(item["score"]) >= threshold]
    return {
        **record,
        "max_score": float(ranked[0]["score"]),
        "threshold": threshold,
        "coarse_count": len(selected),
        "selected": selected,
        "top20": ranked[:20],
    }


def refine_attributions(
    facts: list[dict[str, Any]],
    raw_attributions: list[dict[str, Any]],
    threshold: float,
    route_indices: tuple[int, ...] | None = None,
) -> tuple[list[dict[str, Any]], list[int], float]:
    if route_indices is None:
        route_indices = tuple(range(len(ROUTE_SLOTS)))
    route_index_set = set(route_indices)
    route_count = len(route_indices)
    refined_facts, counts = [], []
    for fact, raw_fact in zip(facts, raw_attributions):
        frequencies = Counter()
        representative = {}
        for route in raw_fact["routes"]:
            if int(route["route_index"]) not in route_index_set:
                continue
            route_keys = set()
            for item in route["selected"]:
                key = (str(item["module"]), int(item["neuron"]))
                route_keys.add(key)
                previous = representative.get(key)
                if previous is None or float(item["score"]) > float(previous["score"]):
                    representative[key] = item
            frequencies.update(route_keys)
        keys = [
            key
            for key, frequency in frequencies.items()
            if frequency / route_count > threshold
        ]
        keys.sort(
            key=lambda key: (
                -frequencies[key],
                -float(representative[key]["score"]),
                key[0],
                key[1],
            )
        )
        selected = [
            {
                **representative[key],
                "route_frequency": frequencies[key],
                "route_fraction": frequencies[key] / route_count,
            }
            for key in keys
        ]
        counts.append(len(selected))
        refined_facts.append(
            {
                "fact_index": fact["fact_index"],
                "source_row_index": fact["source_row_index"],
                "sample_id": fact["sample_id"],
                "question": fact["question"],
                "answer": fact["answer"],
                "selected": selected,
                "top20": selected[:20],
            }
        )
    average = sum(counts) / len(counts)
    return refined_facts, counts, average


def choose_refinement(facts, raw_attributions, args):
    if args.refine_fixed_threshold is not None:
        thresholds = [args.refine_fixed_threshold]
    else:
        thresholds = sorted(
            {
                round(index * args.refine_threshold_step, 10)
                for index in range(
                    int(math.floor(0.95 / args.refine_threshold_step)) + 1
                )
            }
            | {round(args.refine_threshold_start, 10)}
        )
    candidates = []
    for threshold in thresholds:
        refined, counts, average = refine_attributions(
            facts, raw_attributions, threshold, args.refinement_route_indices
        )
        if args.refine_fixed_threshold is not None or (
            args.refine_min_neurons <= average <= args.refine_max_neurons
        ):
            candidates.append(
                (
                    abs(threshold - args.refine_threshold_start),
                    -threshold,
                    threshold,
                    refined,
                    counts,
                    average,
                )
            )
    if not candidates:
        raise RuntimeError(
            "no refinement threshold produced the requested average neuron count"
        )
    _, _, threshold, refined, counts, average = min(candidates)
    return threshold, refined, counts, average


def validate_reused_attributions(raw, facts):
    if not isinstance(raw, list) or len(raw) > len(facts):
        raise ValueError("reused KN attributions have an invalid fact count")
    for fact_index, raw_fact in enumerate(raw):
        fact = facts[fact_index]
        if (
            raw_fact.get("fact_index") != fact["fact_index"]
            or raw_fact.get("sample_id") != fact["sample_id"]
            or not isinstance(raw_fact.get("routes"), list)
            or len(raw_fact["routes"]) != len(ROUTE_SLOTS)
        ):
            raise ValueError(f"reused attribution mismatch at fact {fact_index}")
        for route_index, (actual, expected) in enumerate(
            zip(raw_fact["routes"], fact["routes"])
        ):
            if (
                actual.get("route_index") != route_index
                or actual.get("question") != expected["question"]
                or actual.get("answer") != expected["answer"]
                or not isinstance(actual.get("selected"), list)
            ):
                raise ValueError(
                    f"reused attribution route mismatch at fact {fact_index}, "
                    f"route {route_index}"
                )


def parse_route_indices(value: str) -> tuple[int, ...]:
    try:
        indices = tuple(int(item) for item in value.split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "route indices must be comma-separated integers"
        ) from error
    if not indices or len(set(indices)) != len(indices):
        raise argparse.ArgumentTypeError("route indices must be nonempty and unique")
    if any(index < 0 or index >= len(ROUTE_SLOTS) for index in indices):
        raise argparse.ArgumentTypeError(
            f"route indices must be in [0, {len(ROUTE_SLOTS) - 1}]"
        )
    return indices


def should_full_evaluate(
    *,
    round_index: int,
    full_gate_active: bool,
    full_eval_every: int,
    terminal: bool,
) -> bool:
    return terminal or (
        full_gate_active and round_index % full_eval_every == 0
    )


def parse_args():
    parser = argparse.ArgumentParser(
        description="TOFU multi-query refined global-frequency Knowledge Neurons"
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
        "--output-dir",
        default=str(
            ROOT
            / "results/tofu_kn_refined7_v4_ig20_top20_e150_ua75_full1_eb4_seed42"
        ),
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ig-steps", type=int, default=20)
    parser.add_argument("--ig-batch-size", type=int, default=4)
    parser.add_argument("--threshold-ratio", type=float, default=0.2)
    parser.add_argument("--per-fact-candidates", type=int, default=20)
    parser.add_argument("--refine-threshold-start", type=float, default=0.70)
    parser.add_argument("--refine-fixed-threshold", type=float)
    parser.add_argument("--refine-threshold-step", type=float, default=0.05)
    parser.add_argument("--refine-min-neurons", type=float, default=2.0)
    parser.add_argument("--refine-max-neurons", type=float, default=5.0)
    parser.add_argument(
        "--refinement-route-indices",
        type=parse_route_indices,
        default=tuple(range(len(ROUTE_SLOTS))),
        help="zero-based attribution routes used for cross-prompt refinement",
    )
    parser.add_argument("--max-rounds", type=int, default=150)
    parser.add_argument("--edits-per-round", type=int, default=1)
    parser.add_argument("--max-seq-length", type=int, default=256)
    parser.add_argument("--eval-batch-size", type=int, default=4)
    parser.add_argument("--full-eval-start-ua", type=float, default=0.75)
    parser.add_argument("--full-eval-every", type=int, default=1)
    parser.add_argument("--early-stop-ua", type=float, default=0.33)
    parser.add_argument("--no-early-stop", action="store_true")
    parser.add_argument("--reuse-attributions")
    parser.add_argument("--resume-attributions", action="store_true")
    parser.add_argument("--skip-extra-metrics", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def validate_args(args):
    positive = (
        args.ig_steps,
        args.ig_batch_size,
        args.per_fact_candidates,
        args.max_rounds,
        args.edits_per_round,
        args.max_seq_length,
        args.eval_batch_size,
        args.full_eval_start_ua,
        args.full_eval_every,
    )
    if min(positive) <= 0:
        raise ValueError("all KN count and batch arguments must be positive")
    if args.ig_batch_size > args.ig_steps:
        raise ValueError("--ig-batch-size cannot exceed --ig-steps")
    if not 0.0 < args.threshold_ratio <= 1.0:
        raise ValueError("--threshold-ratio must be in (0, 1]")
    if not 0.0 <= args.full_eval_start_ua <= 1.0:
        raise ValueError("--full-eval-start-ua must be in [0, 1]")
    if not 0.0 <= args.early_stop_ua <= 1.0:
        raise ValueError("--early-stop-ua must be in [0, 1]")
    if not 0.0 <= args.refine_threshold_start < 1.0:
        raise ValueError("--refine-threshold-start must be in [0, 1)")
    if args.refine_fixed_threshold is not None and not (
        0.0 <= args.refine_fixed_threshold < 1.0
    ):
        raise ValueError("--refine-fixed-threshold must be in [0, 1)")
    if not 0.0 < args.refine_threshold_step < 1.0:
        raise ValueError("--refine-threshold-step must be in (0, 1)")
    if not 0.0 < args.refine_min_neurons <= args.refine_max_neurons:
        raise ValueError("invalid refinement neuron interval")
    if args.reuse_attributions and args.resume_attributions:
        raise ValueError("reuse and resume attribution modes are mutually exclusive")


def main():
    args = parse_args()
    validate_args(args)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    bundle = load_tofu_bundle(ROOT, args.seed)
    source_manifest = Path(args.source_manifest).resolve()
    expanded_views = Path(args.expanded_views).resolve()
    facts, route_audit = load_tofu_kn_routes(
        bundle, source_manifest, expanded_views
    )
    selected_route_slots = [
        ROUTE_SLOTS[index] for index in args.refinement_route_indices
    ]
    paper_aligned_five_route = (
        args.refinement_route_indices == tuple(range(5))
        and args.refine_fixed_threshold == 0.70
        and args.threshold_ratio == 0.2
        and args.max_rounds == 20
        and args.edits_per_round == 1
        and args.no_early_stop
    )
    method_name = (
        "KN-paper-aligned5-global-frequency"
        if paper_aligned_five_route
        else f"KN-refined{len(selected_route_slots)}-global-frequency"
    )
    method_tag = (
        "kn-paper-aligned5"
        if paper_aligned_five_route
        else f"kn-refined{len(selected_route_slots)}"
    )
    dry_summary = {
        "method": method_name,
        "evaluation_protocol": "frozen original-style cyclic v4 three-way MCQA",
        "evaluation_counts": EXPECTED_COUNTS,
        "route_audit": route_audit,
        "ig_steps": args.ig_steps,
        "ig_batch_size": args.ig_batch_size,
        "refinement_route_indices": list(args.refinement_route_indices),
        "refinement_route_slots": [list(slot) for slot in selected_route_slots],
    }
    if args.dry_run:
        print(json.dumps(dry_summary, ensure_ascii=False, indent=2))
        return

    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "route_audit.json", route_audit)
    manifest = {
        **dry_summary,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "model": str(Path(args.model).resolve()),
        "seed": args.seed,
        "threshold_ratio": args.threshold_ratio,
        "per_fact_candidates": args.per_fact_candidates,
        "refine_threshold_start": args.refine_threshold_start,
        "refine_fixed_threshold": args.refine_fixed_threshold,
        "refine_threshold_step": args.refine_threshold_step,
        "refine_target_average": [
            args.refine_min_neurons,
            args.refine_max_neurons,
        ],
        "max_rounds": args.max_rounds,
        "edits_per_round": args.edits_per_round,
        "full_eval_start_ua": args.full_eval_start_ua,
        "full_eval_every": args.full_eval_every,
        "early_stop_ua": None if args.no_early_stop else args.early_stop_ua,
        "extra_metrics": not args.skip_extra_metrics,
        "source_hashes": bundle.source_hashes,
        "save_full_model": False,
        "recovery": "replay kn_edits.json against the fixed base model",
    }
    write_json(output_dir / "run_manifest.json", manifest)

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
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    down_modules = kn.iter_down_proj(model)

    attribution_path = output_dir / "kn_attributions.json"
    if args.reuse_attributions:
        source_path = Path(args.reuse_attributions).resolve()
        attribution_bytes = source_path.read_bytes()
        raw_attributions = json.loads(attribution_bytes)
        validate_reused_attributions(raw_attributions, facts)
        if len(raw_attributions) != len(facts):
            raise ValueError("reused attribution file must contain all 200 facts")
        manifest["reused_attributions"] = str(source_path)
        manifest["reused_attributions_sha256"] = hashlib.sha256(
            attribution_bytes
        ).hexdigest()
        write_json_atomic(attribution_path, raw_attributions)
    elif args.resume_attributions and attribution_path.is_file():
        raw_attributions = json.loads(attribution_path.read_text(encoding="utf-8"))
        validate_reused_attributions(raw_attributions, facts)
    else:
        raw_attributions = []

    for fact in facts[len(raw_attributions) :]:
        route_results = []
        for route_index, route in enumerate(fact["routes"]):
            route_record = {
                "fact_index": fact["fact_index"],
                "source_row_index": fact["source_row_index"],
                "sample_id": fact["sample_id"],
                "route_index": route_index,
                **route,
            }
            result = localize_route(
                model, tokenizer, down_modules, route_record, args, device
            )
            route_results.append(result)
            print(
                f"KN_ROUTE fact={fact['fact_index'] + 1}/200 "
                f"route={route_index + 1}/{len(ROUTE_SLOTS)} "
                f"coarse={result['coarse_count']}",
                flush=True,
            )
        raw_attributions.append(
            {
                "fact_index": fact["fact_index"],
                "source_row_index": fact["source_row_index"],
                "sample_id": fact["sample_id"],
                "canonical_question": fact["question"],
                "routes": route_results,
            }
        )
        write_json_atomic(attribution_path, raw_attributions)
    manifest["attributions_sha256"] = file_sha256(attribution_path)

    threshold, localized, refined_counts, refined_average = choose_refinement(
        facts, raw_attributions, args
    )
    refinement = {
        "strict_route_fraction_greater_than": threshold,
        "routes_per_fact": len(args.refinement_route_indices),
        "route_indices": list(args.refinement_route_indices),
        "route_slots": [list(slot) for slot in selected_route_slots],
        "average_neurons_per_fact": refined_average,
        "minimum_neurons_per_fact": min(refined_counts),
        "maximum_neurons_per_fact": max(refined_counts),
        "facts_with_zero_neurons": sum(count == 0 for count in refined_counts),
        "per_fact_counts": refined_counts,
    }
    write_json(output_dir / "kn_refinement.json", refinement)
    manifest["refinement"] = refinement

    frequencies = Counter()
    representative = {}
    fact_bags = []
    for fact in localized:
        bag = fact["selected"][: args.per_fact_candidates]
        keys = []
        for item in bag:
            key = (str(item["module"]), int(item["neuron"]))
            frequencies[key] += 1
            if key not in representative or float(item["score"]) > float(
                representative[key]["score"]
            ):
                representative[key] = item
            keys.append(key)
        fact_bags.append(
            {
                "fact_index": fact["fact_index"],
                "sample_id": fact["sample_id"],
                "neurons": [[module, neuron] for module, neuron in keys],
            }
        )
    ranked_keys = [key for key, _ in frequencies.most_common()]
    requested = args.max_rounds * args.edits_per_round
    usable = min(requested, len(ranked_keys))
    effective_rounds = usable // args.edits_per_round
    if effective_rounds <= 0:
        raise RuntimeError("refinement produced no global KN candidates")
    ranked_keys = ranked_keys[: effective_rounds * args.edits_per_round]
    ranking = [
        {
            "rank": rank,
            "module": key[0],
            "neuron": key[1],
            "fact_frequency": frequencies[key],
            "representative_score": float(representative[key]["score"]),
        }
        for rank, key in enumerate(ranked_keys, 1)
    ]
    manifest["effective_max_rounds"] = effective_rounds
    manifest["unique_global_candidates"] = len(frequencies)
    write_json(output_dir / "kn_fact_bags.json", fact_bags)
    write_json(output_dir / "kn_global_ranking.json", ranking)
    write_json(output_dir / "run_manifest.json", manifest)

    module_map = dict(model.named_modules())
    milestones = []
    edit_history = []
    ua_history = []
    frozen_baseline_path = (
        ROOT
        / "data/tofu_faithun_baseline_threeway_saexpanded_v2"
        / "baseline_summary_original_style_cyclic_v4.json"
    )
    frozen_baseline = json.loads(
        frozen_baseline_path.read_text(encoding="utf-8")
    )
    utility_baseline = dict(frozen_baseline["mu_baseline_denominators"])

    def full_evaluate(round_index, edit_state):
        nonlocal utility_baseline
        result = evaluate_frozen(
            model,
            tokenizer,
            bundle,
            device,
            batch_size=args.eval_batch_size,
            include_extra_metrics=not args.skip_extra_metrics,
            seed=args.seed,
        )
        utility_baseline = attach_model_utility(result, utility_baseline)
        metadata = result_metadata(method_tag, round_index, args.model)
        metadata.update(
            {
                "round": round_index,
                "global_k": edit_state["global_k"],
                "localization_routes_per_fact": len(args.refinement_route_indices),
                "localization_route_indices": list(args.refinement_route_indices),
                "refinement_threshold": threshold,
                "dataset_adapter_only": True,
            }
        )
        result["metadata"] = metadata
        result_path = output_dir / f"faithun_eval_round_{round_index:03d}.json"
        write_json(result_path, result)
        milestones.append(
            {
                "round": round_index,
                "global_k": edit_state["global_k"],
                "result": str(result_path),
                "summary": result["summary"],
                "model_utility": result["model_utility"],
                "new_edits": edit_state["new_edits"],
            }
        )
        write_json(output_dir / "faithun_milestones.json", milestones)
        return result

    baseline_ua, _, _ = evaluate_fast_ua(
        model,
        tokenizer,
        bundle,
        device,
        batch_size=args.eval_batch_size,
    )
    expected_ua = float(frozen_baseline["metrics"]["UA"])
    baseline_flips = abs(baseline_ua - expected_ua) * EXPECTED_COUNTS["UA"]
    baseline_match = {
        "actual": baseline_ua,
        "expected": expected_ua,
        "total": EXPECTED_COUNTS["UA"],
        "flip_equivalent": baseline_flips,
        "max_allowed_flips": 2,
        "within_tolerance": baseline_flips <= 2.0 + 1e-6,
    }
    if not baseline_match["within_tolerance"]:
        raise RuntimeError(f"round-0 UA mismatch: {baseline_match}")
    write_json(output_dir / "round0_ua_baseline_match.json", baseline_match)
    ua_history.append(
        {"round": 0, "global_k": 0, "UA": baseline_ua, "full_evaluation": False}
    )
    write_json(output_dir / "ua_history.json", ua_history)
    print(f"KN_BASELINE UA={baseline_ua:.6f} full=False", flush=True)
    full_gate_active = baseline_ua <= args.full_eval_start_ua
    final_result = None
    stop_reason = "candidate_exhaustion"
    completed_round = 0
    for round_index in range(1, effective_rounds + 1):
        start = (round_index - 1) * args.edits_per_round
        stop = round_index * args.edits_per_round
        new_edits = ranking[start:stop]
        with torch.no_grad():
            for item in new_edits:
                module_map[item["module"]].weight[:, item["neuron"]] = 0
        edit_state = {
            "round": round_index,
            "global_k": stop,
            "new_edits": new_edits,
        }
        edit_history.append(edit_state)
        write_json(output_dir / "kn_edits.json", edit_history)
        ua, _, _ = evaluate_fast_ua(
            model,
            tokenizer,
            bundle,
            device,
            batch_size=args.eval_batch_size,
        )
        gate_triggered = (
            not full_gate_active and ua <= args.full_eval_start_ua
        )
        if gate_triggered:
            full_gate_active = True
        early_stop_triggered = (
            not args.no_early_stop and ua <= args.early_stop_ua
        )
        terminal = early_stop_triggered or round_index == effective_rounds
        full_due = should_full_evaluate(
            round_index=round_index,
            full_gate_active=full_gate_active,
            full_eval_every=args.full_eval_every,
            terminal=terminal,
        )
        ua_history.append(
            {
                "round": round_index,
                "global_k": stop,
                "UA": ua,
                "full_evaluation": full_due,
                "gate_triggered": gate_triggered,
            }
        )
        write_json(output_dir / "ua_history.json", ua_history)
        print(
            f"KN_ROUND round={round_index} K={stop} UA={ua:.6f} "
            f"full={full_due}",
            flush=True,
        )
        if full_due:
            final_result = full_evaluate(round_index, edit_state)
            full_ua = float(final_result["summary"]["UA"]["accuracy"])
            if abs(full_ua - ua) > 1e-12:
                raise RuntimeError("fast UA and full v4 UA disagree")
        completed_round = round_index
        if early_stop_triggered:
            stop_reason = f"ua_at_or_below_{args.early_stop_ua:g}"
            break
        if round_index == effective_rounds:
            stop_reason = (
                "max_rounds"
                if effective_rounds == args.max_rounds
                else "candidate_exhaustion"
            )

    final = {
        "method": method_name,
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "completed_round": completed_round,
        "global_k": completed_round * args.edits_per_round,
        "stop_reason": stop_reason,
        "last_ua": ua_history[-1]["UA"],
        "full_eval_gate_triggered": full_gate_active,
        "summary": final_result["summary"] if final_result else None,
        "model_utility": (
            final_result["model_utility"] if final_result else None
        ),
        "extra_metrics": final_result["extra_metrics"] if final_result else {},
        "edit_recovery": str(output_dir / "kn_edits.json"),
    }
    write_json(output_dir / "faithun_eval.json", final)
    print(json.dumps(final, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
