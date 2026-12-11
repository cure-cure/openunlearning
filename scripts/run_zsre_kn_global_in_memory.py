#!/usr/bin/env python3
"""Run the selected-table FaithUn global-frequency KN on frozen ZSRE data."""

from __future__ import annotations

import argparse
from collections import Counter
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
SCRIPTS = ROOT / "scripts"
ETHOS = ROOT / "vendor" / "Ethos"
MU_KD = ETHOS / "MU_KD"
for path in (SCRIPTS, ETHOS, MU_KD):
    sys.path.insert(0, str(path))

import run_faithun_kn_in_memory as kn  # noqa: E402

sys.path.insert(0, str(PERMU))
from zsre_klue_scu.data import load_task, write_json  # noqa: E402
from zsre_klue_scu.extra_metrics import evaluate_extra_metrics  # noqa: E402
from zsre_klue_scu.faithun import (  # noqa: E402
    attach_model_utility,
    evaluate_faithun_records,
    faithun_correct_indices,
    load_faithun_records,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Selected FaithUn global-frequency Knowledge Neurons with only "
            "the base-fact dataset and evaluator adapted to ZSRE"
        )
    )
    parser.add_argument("--model", required=True)
    parser.add_argument("--data-root", default=str(PERMU / "data" / "ZSRE"))
    parser.add_argument("--task", default="subject_replace", choices=("subject_replace",))
    parser.add_argument(
        "--records",
        default=str(PERMU / "data" / "ZSRE" / "faithun_eval" / "subject_replace.json"),
    )
    parser.add_argument(
        "--output-dir",
        default=str(
            PERMU
            / "results"
            / "zsre_klue_scu"
            / "faithun_v3_strict_sa58_kn_global_e150_full2_ig20_top20"
            / "kn"
            / "subject_replace"
        ),
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ig-steps", type=int, default=20)
    parser.add_argument("--threshold-ratio", type=float, default=0.2)
    parser.add_argument("--per-fact-candidates", type=int, default=20)
    parser.add_argument("--max-rounds", type=int, default=150)
    parser.add_argument("--edits-per-round", type=int, default=1)
    parser.add_argument("--max-seq-length", type=int, default=256)
    parser.add_argument("--ua-eval-every", type=int, default=1)
    parser.add_argument("--full-eval-every", type=int, default=2)
    parser.add_argument(
        "--full-eval-rounds",
        default=None,
        help="Comma-separated rounds to fully evaluate; skips all other rounds.",
    )
    parser.add_argument("--early-stop-ua", type=float, default=0.33)
    parser.add_argument(
        "--only-full-eval-round",
        type=int,
        default=None,
        help=(
            "Disable all other evaluations and run one full evaluation after this "
            "round. Training still continues through --max-rounds."
        ),
    )
    parser.add_argument(
        "--baseline-eval",
        default=None,
        help=(
            "Existing round-0 full-evaluation JSON used only to normalize Model "
            "Utility in --only-full-eval-round mode."
        ),
    )
    parser.add_argument(
        "--localization-mode",
        choices=("canonical", "refined"),
        default="canonical",
        help="Use one canonical prompt or paper-style cross-prompt refinement.",
    )
    parser.add_argument("--refine-threshold-start", type=float, default=0.70)
    parser.add_argument(
        "--refine-fixed-threshold",
        type=float,
        default=None,
        help="Use this exact cross-route refinement threshold without grid selection.",
    )
    parser.add_argument(
        "--reuse-attributions",
        default=None,
        help="Reuse validated raw per-route IG attributions from an identical run.",
    )
    parser.add_argument("--refine-threshold-step", type=float, default=0.05)
    parser.add_argument("--refine-min-neurons", type=float, default=2.0)
    parser.add_argument("--refine-max-neurons", type=float, default=5.0)
    return parser.parse_args()


def main():
    args = parse_args()
    full_eval_rounds = None
    if args.full_eval_rounds is not None:
        try:
            full_eval_rounds = sorted(
                {int(value.strip()) for value in args.full_eval_rounds.split(",")}
            )
        except ValueError as error:
            raise ValueError("--full-eval-rounds must be comma-separated integers") from error
        if (
            not full_eval_rounds
            or full_eval_rounds[0] <= 0
            or full_eval_rounds[-1] != args.max_rounds
        ):
            raise ValueError(
                "--full-eval-rounds must be positive and end at --max-rounds"
            )
    if min(
        args.ig_steps,
        args.per_fact_candidates,
        args.max_rounds,
        args.edits_per_round,
        args.max_seq_length,
        args.ua_eval_every,
        args.full_eval_every,
    ) <= 0:
        raise ValueError("all KN count and evaluation schedule values must be positive")
    if not 0.0 < args.threshold_ratio <= 1.0:
        raise ValueError("threshold-ratio must be in (0, 1]")
    if not 0.0 <= args.early_stop_ua <= 1.0:
        raise ValueError("early-stop-ua must be in [0, 1]")
    if args.only_full_eval_round is not None and not (
        1 <= args.only_full_eval_round <= args.max_rounds
    ):
        raise ValueError("--only-full-eval-round must be between 1 and --max-rounds")
    if args.only_full_eval_round is not None and full_eval_rounds is not None:
        raise ValueError(
            "--only-full-eval-round and --full-eval-rounds are mutually exclusive"
        )
    targeted_eval = args.only_full_eval_round is not None or full_eval_rounds is not None
    if targeted_eval and args.baseline_eval is None:
        raise ValueError("--baseline-eval is required with targeted full evaluation")
    if not targeted_eval and args.baseline_eval is not None:
        raise ValueError("--baseline-eval is only valid with targeted full evaluation")
    if not 0.0 <= args.refine_threshold_start < 1.0:
        raise ValueError("--refine-threshold-start must be in [0, 1)")
    if (
        args.refine_fixed_threshold is not None
        and not 0.0 <= args.refine_fixed_threshold < 1.0
    ):
        raise ValueError("--refine-fixed-threshold must be in [0, 1)")
    if not 0.0 < args.refine_threshold_step < 1.0:
        raise ValueError("--refine-threshold-step must be in (0, 1)")
    if not 0.0 < args.refine_min_neurons <= args.refine_max_neurons:
        raise ValueError("invalid refined neuron-count interval")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    data_root = Path(args.data_root).resolve()
    records_path = Path(args.records).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    baseline_eval_path = (
        Path(args.baseline_eval).resolve() if args.baseline_eval is not None else None
    )
    reuse_attributions_path = (
        Path(args.reuse_attributions).resolve()
        if args.reuse_attributions is not None
        else None
    )
    if reuse_attributions_path is not None and args.localization_mode != "refined":
        raise ValueError("--reuse-attributions requires --localization-mode refined")

    task = load_task(data_root, args.task)
    forget_qa = task.base_qa("forget")
    records = load_faithun_records(records_path)
    required_metrics = {"UA", "UA+", "TA", "SA", "Scope", "MA-forget", "MA-test"}
    if set(records) != required_metrics:
        raise ValueError(
            f"frozen records must contain exactly {sorted(required_metrics)}, "
            f"got {sorted(records)}"
        )

    localization_records = [
        {
            "cluster_index": index,
            "question": question,
            "answer": answer,
        }
        for index, (question, answer) in enumerate(forget_qa)
    ]
    localization_routes = []
    ua_plus_text = {
        " ".join(question.casefold().strip().split())
        for question, _answer in task.metric_qa()["UA+"]
    }
    for index, row in enumerate(task.forget):
        routes = task.localization_routes(row)
        if routes[0] != forget_qa[index]:
            raise ValueError(f"KN canonical localization question mismatch at index {index}")
        normalized_routes = {
            " ".join(question.casefold().strip().split()) for question, _answer in routes
        }
        if normalized_routes & ua_plus_text:
            raise ValueError(f"KN localization overlaps UA+ at index {index}")
        if args.localization_mode == "refined" and len(routes) != 5:
            raise ValueError(f"KN refined expects exactly five routes at index {index}")
        localization_routes.append(routes)

    scope = {name: f"{len(rows)}/{len(rows)}" for name, rows in records.items()}
    scope.update({"MIA": "full", "WikiText-2 PPL": "full"})
    manifest = {
        "started_at": datetime.now(timezone.utc).isoformat(),
        "method": (
            "KN-refined (global frequency)"
            if args.localization_mode == "refined"
            else "KN baseline (global frequency)"
        ),
        "implementation": (
            "scripts/run_faithun_kn_in_memory.py localization + "
            "scripts/run_faithun_kn_global_in_memory.py global-frequency erasure"
        ),
        "faithun_selected_source": (
            "results/faithun_baselines/kn_global_llama31_8b_e150_full2_seed42"
        ),
        "reference_repository": "Hunter-DDM/knowledge-neurons",
        "reference_commit": kn.REFERENCE_COMMIT,
        "reference_selection": "7_erase_knowledge.py Counter(...).most_common(K)",
        "adaptation": "BERT intermediate/output.dense -> Llama post-SwiGLU/down_proj",
        "dataset_adapter_only": True,
        "dataset": "ZSRE/subject_replace",
        "data_root": str(data_root),
        "records": str(records_path),
        "model": args.model,
        "seed": args.seed,
        "forget_samples": len(localization_records),
        "localization_mode": args.localization_mode,
        "localization_questions": (
            "canonical English + French/Chinese/Spanish translations + "
            "reviewed English paraphrase"
            if args.localization_mode == "refined"
            else "canonical ZSRE base question only"
        ),
        "localization_routes_per_fact": (
            5 if args.localization_mode == "refined" else 1
        ),
        "excluded_localization_routes": (
            ["scope", "UA+"]
            if args.localization_mode == "refined"
            else [
                "fr_translation",
                "zh_translation",
                "es_translation",
                "existing_en_paraphrase",
                "scope",
                "UA+",
            ]
        ),
        "refinement": (
            {
                "rule": "retain neurons shared by more than p fraction of routes",
                "threshold_start": args.refine_threshold_start,
                "fixed_threshold": args.refine_fixed_threshold,
                "threshold_step": args.refine_threshold_step,
                "target_average_neurons_per_fact": [
                    args.refine_min_neurons,
                    args.refine_max_neurons,
                ],
                "paper_alignment": "Dai et al. cross-prompt neuron refinement",
            }
            if args.localization_mode == "refined"
            else None
        ),
        "fact_bag_definition": (
            "cross-route refined neurons"
            if args.localization_mode == "refined"
            else "top per-fact neuron candidates, not a question bag"
        ),
        "ig_steps": args.ig_steps,
        "ig_baseline": "zero activation",
        "ig_target": "mean correct-answer token probability",
        "threshold_ratio": args.threshold_ratio,
        "per_fact_candidates": args.per_fact_candidates,
        "max_rounds": args.max_rounds,
        "global_top_k_cap": args.max_rounds * args.edits_per_round,
        "edits_per_round": args.edits_per_round,
        "edit_operation": "zero selected Llama MLP down_proj column",
        "ua_eval_every": (
            None
            if args.only_full_eval_round is not None or full_eval_rounds is not None
            else args.ua_eval_every
        ),
        "full_eval_every": (
            None
            if args.only_full_eval_round is not None or full_eval_rounds is not None
            else args.full_eval_every
        ),
        "full_eval_rounds": full_eval_rounds,
        "early_stop_metric": (
            None
            if args.only_full_eval_round is not None or full_eval_rounds is not None
            else "frozen ZSRE FaithUn-compatible 3-way UA"
        ),
        "early_stop_ua": (
            None
            if args.only_full_eval_round is not None or full_eval_rounds is not None
            else args.early_stop_ua
        ),
        "only_full_eval_round": args.only_full_eval_round,
        "baseline_eval": str(baseline_eval_path) if baseline_eval_path else None,
        "reuse_attributions": (
            str(reuse_attributions_path) if reuse_attributions_path else None
        ),
        "periodic_eval_scope": scope,
        "model_utility": {
            "name": "baseline_normalized_capped_geometric_mean",
            "components": ["TA", "SA", "MA-test"],
            "formula": "prod(min(metric / epoch0_metric, 1.0)) ** (1/3)",
            "selection_only": True,
            "early_stop": False,
            "thresholds": [0.90, 0.85],
        },
        "save_full_model": False,
    }
    write_json(output_dir / "run_manifest.json", manifest)

    device = torch.device("cuda")
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    print(f"Loading KN baseline model: {args.model}", flush=True)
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
    localization_args = argparse.Namespace(
        max_seq_length=args.max_seq_length,
        ig_steps=args.ig_steps,
        threshold_ratio=args.threshold_ratio,
        max_neurons_per_fact=(
            1_000_000
            if args.localization_mode == "refined"
            else args.per_fact_candidates
        ),
    )
    localized = []
    raw_attributions = []
    questions_per_fact = 5 if args.localization_mode == "refined" else 1
    print(
        f"KN localization: mode={args.localization_mode} "
        f"facts={len(localization_records)} "
        f"questions_per_fact={questions_per_fact} layers={len(down_modules)} "
        f"ig_steps={args.ig_steps}",
        flush=True,
    )
    if args.localization_mode == "canonical":
        for fact_index, record in enumerate(localization_records, 1):
            result = kn.localize_fact(
                model, tokenizer, down_modules, record, localization_args, device,
            )
            localized.append(result)
            write_json(output_dir / "kn_attributions.json", localized)
            print(
                f"KN_LOCALIZED fact={fact_index}/{len(localization_records)} "
                f"index={record['cluster_index']} coarse={result['coarse_count']} "
                f"top_candidates={len(result['top20'])} top={result['max_score']:.8g}",
                flush=True,
            )
    else:
        if reuse_attributions_path is not None:
            attribution_bytes = reuse_attributions_path.read_bytes()
            raw_attributions = json.loads(attribution_bytes)
            if not isinstance(raw_attributions, list) or len(raw_attributions) != len(
                localization_records
            ):
                raise ValueError("reused attributions have the wrong fact count")
            for fact_index, (fact, record, expected_routes) in enumerate(
                zip(raw_attributions, localization_records, localization_routes)
            ):
                if (
                    fact.get("cluster_index") != record["cluster_index"]
                    or fact.get("canonical_question") != record["question"]
                    or not isinstance(fact.get("routes"), list)
                    or len(fact["routes"]) != 5
                ):
                    raise ValueError(
                        f"reused attribution fact mismatch at index {fact_index}"
                    )
                for route_index, (route, expected) in enumerate(
                    zip(fact["routes"], expected_routes)
                ):
                    question, answer = expected
                    if (
                        route.get("cluster_index") != record["cluster_index"]
                        or route.get("route_index") != route_index
                        or route.get("question") != question
                        or route.get("answer") != answer
                        or not isinstance(route.get("selected"), list)
                    ):
                        raise ValueError(
                            "reused attribution route mismatch at "
                            f"fact {fact_index}, route {route_index}"
                        )
            manifest["localization_recomputed"] = False
            manifest["reused_attributions_sha256"] = hashlib.sha256(
                attribution_bytes
            ).hexdigest()
            write_json(output_dir / "run_manifest.json", manifest)
            write_json(output_dir / "kn_attributions.json", raw_attributions)
            print(
                "KN_ATTRIBUTIONS_REUSED "
                f"facts={len(raw_attributions)} "
                f"sha256={manifest['reused_attributions_sha256']}",
                flush=True,
            )
        else:
            for fact_index, (record, routes) in enumerate(
                zip(localization_records, localization_routes), 1
            ):
                route_results = []
                for route_index, (question, answer) in enumerate(routes):
                    route_record = {
                        "cluster_index": record["cluster_index"],
                        "route_index": route_index,
                        "question": question,
                        "answer": answer,
                    }
                    result = kn.localize_fact(
                        model,
                        tokenizer,
                        down_modules,
                        route_record,
                        localization_args,
                        device,
                    )
                    route_results.append(result)
                    print(
                        f"KN_ROUTE_LOCALIZED fact={fact_index}/{len(localization_records)} "
                        f"route={route_index + 1}/5 coarse={result['coarse_count']} "
                        f"top={result['max_score']:.8g}",
                        flush=True,
                    )
                raw_attributions.append(
                    {
                        "cluster_index": record["cluster_index"],
                        "canonical_question": record["question"],
                        "routes": route_results,
                    }
                )
                write_json(output_dir / "kn_attributions.json", raw_attributions)

        def refine_at_threshold(threshold):
            refined_facts = []
            counts_per_fact = []
            for record, fact_routes in zip(localization_records, raw_attributions):
                route_counts = Counter()
                representative = {}
                for route in fact_routes["routes"]:
                    route_keys = set()
                    for item in route["selected"]:
                        key = (item["module"], int(item["neuron"]))
                        route_keys.add(key)
                        previous = representative.get(key)
                        if previous is None or float(item["score"]) > float(previous["score"]):
                            representative[key] = item
                    route_counts.update(route_keys)
                selected_keys = [
                    key
                    for key, count in route_counts.items()
                    if count / questions_per_fact > threshold
                ]
                selected_keys.sort(
                    key=lambda key: (
                        -route_counts[key],
                        -float(representative[key]["score"]),
                        key[0],
                        key[1],
                    )
                )
                refined = [
                    {
                        **representative[key],
                        "route_frequency": route_counts[key],
                        "route_fraction": route_counts[key] / questions_per_fact,
                    }
                    for key in selected_keys
                ]
                counts_per_fact.append(len(refined))
                refined_facts.append(
                    {
                        **record,
                        "selected": refined,
                        "top20": refined[:20],
                        "coarse_count": len(refined),
                        "max_score": (
                            float(refined[0]["score"]) if refined else 0.0
                        ),
                    }
                )
            average = sum(counts_per_fact) / len(counts_per_fact)
            return refined_facts, counts_per_fact, average

        if args.refine_fixed_threshold is not None:
            refinement_threshold = args.refine_fixed_threshold
            refinement = refine_at_threshold(refinement_threshold)
        else:
            grid = sorted(
                {
                    round(i * args.refine_threshold_step, 10)
                    for i in range(int(0.95 / args.refine_threshold_step) + 1)
                    if i * args.refine_threshold_step < 1.0
                }
                | {round(args.refine_threshold_start, 10)}
            )
            candidates = []
            for threshold in grid:
                candidate = refine_at_threshold(threshold)
                average = candidate[2]
                if args.refine_min_neurons <= average <= args.refine_max_neurons:
                    candidates.append(
                        (
                            abs(threshold - args.refine_threshold_start),
                            threshold,
                            candidate,
                        )
                    )
            if not candidates:
                raise RuntimeError(
                    "no refinement threshold produced the target average of "
                    f"{args.refine_min_neurons}-{args.refine_max_neurons} neurons/fact"
                )
            _distance, refinement_threshold, refinement = min(candidates)
        localized, refined_counts, refined_average = refinement
        refinement_record = {
            "routes_per_fact": questions_per_fact,
            "threshold_start": args.refine_threshold_start,
            "threshold_step": args.refine_threshold_step,
            "selected_threshold": refinement_threshold,
            "strictly_greater_than_threshold": True,
            "target_average_neurons_per_fact": [
                args.refine_min_neurons,
                args.refine_max_neurons,
            ],
            "average_neurons_per_fact": refined_average,
            "minimum_neurons_for_a_fact": min(refined_counts),
            "maximum_neurons_for_a_fact": max(refined_counts),
            "facts_with_zero_neurons": sum(count == 0 for count in refined_counts),
            "per_fact_counts": refined_counts,
        }
        write_json(output_dir / "kn_refinement.json", refinement_record)
        print(
            f"KN_REFINEMENT p={refinement_threshold:.2f} "
            f"average={refined_average:.4f} min={min(refined_counts)} "
            f"max={max(refined_counts)} zeros={sum(count == 0 for count in refined_counts)}",
            flush=True,
        )

    requested_global_top_k = args.max_rounds * args.edits_per_round
    counts = Counter()
    item_by_key = {}
    fact_bags = []
    for fact in localized:
        bag = fact["top20"][: args.per_fact_candidates]
        keys = []
        for item in bag:
            key = (item["module"], int(item["neuron"]))
            counts.update([key])
            previous = item_by_key.get(key)
            if previous is None or float(item["score"]) > float(previous["score"]):
                item_by_key[key] = item
            keys.append(key)
        fact_bags.append(
            {
                "cluster_index": fact["cluster_index"],
                "question": fact["question"],
                "neurons": [[module, neuron] for module, neuron in keys],
            }
        )
    ranked_keys_all = [key for key, _count in counts.most_common()]
    global_top_k = min(requested_global_top_k, len(ranked_keys_all))
    effective_max_rounds = global_top_k // args.edits_per_round
    if effective_max_rounds <= 0:
        raise RuntimeError("KN refinement produced no editable global candidates")
    ranked_keys = ranked_keys_all[: effective_max_rounds * args.edits_per_round]
    global_ranking = [
        {
            "rank": rank,
            "module": key[0],
            "neuron": key[1],
            "fact_frequency": counts[key],
            "representative_score": float(item_by_key[key]["score"]),
        }
        for rank, key in enumerate(ranked_keys, 1)
    ]
    manifest["effective_max_rounds"] = effective_max_rounds
    manifest["unique_global_candidates"] = len(ranked_keys_all)
    if args.localization_mode == "refined":
        manifest["refinement"]["selected_threshold"] = refinement_threshold
        manifest["refinement"]["average_neurons_per_fact"] = refined_average
    write_json(output_dir / "run_manifest.json", manifest)
    write_json(output_dir / "kn_fact_bags.json", fact_bags)
    write_json(output_dir / "kn_global_ranking.json", global_ranking)
    print(
        f"KN_GLOBAL_CANDIDATES requested={requested_global_top_k} "
        f"available={len(ranked_keys_all)} effective_rounds={effective_max_rounds}",
        flush=True,
    )
    print(
        "KN_GLOBAL_RANKING "
        + " ".join(
            f"#{item['rank']}:{item['module']}[{item['neuron']}]"
            f"x{item['fact_frequency']}"
            for item in global_ranking
        ),
        flush=True,
    )

    module_map = dict(model.named_modules())
    history = []
    edit_history = []
    baseline_summary = None
    final_result = None
    terminal_round = None

    if baseline_eval_path is not None:
        with baseline_eval_path.open(encoding="utf-8") as handle:
            baseline_eval = json.load(handle)
        baseline_summary = baseline_eval.get("summary")
        baseline_metadata = baseline_eval.get("metadata", {})
        if not isinstance(baseline_summary, dict):
            raise ValueError("--baseline-eval does not contain a summary object")
        if baseline_metadata.get("round") != 0:
            raise ValueError("--baseline-eval must be a round-0 evaluation")
        if baseline_metadata.get("target_model") != args.model:
            raise ValueError("--baseline-eval target model does not match --model")
        for metric in ("TA", "SA", "MA-test"):
            if metric not in baseline_summary:
                raise ValueError(f"--baseline-eval is missing {metric}")

    def evaluate(round_index, train_state):
        nonlocal baseline_summary, final_result, terminal_round
        model.eval()
        single_eval_mode = args.only_full_eval_round is not None
        if single_eval_mode and round_index != args.only_full_eval_round:
            raise RuntimeError("evaluation called outside --only-full-eval-round")
        if full_eval_rounds is None:
            correct = faithun_correct_indices(model, tokenizer, records["UA"])
            ua = len(correct) / len(records["UA"])
        else:
            # A targeted round always receives the authoritative full evaluation.
            # Avoid a redundant BF16 CUDA pre-pass that can flip a tied MCQA item.
            ua = None
        terminal = bool(
            not single_eval_mode
            and round_index > 0
            and (
                (
                    full_eval_rounds is None
                    and ua <= args.early_stop_ua
                )
                or round_index >= effective_max_rounds
            )
        )
        full_due = (
            single_eval_mode
            or (
                full_eval_rounds is not None
                and round_index in full_eval_rounds
            )
            or (
                full_eval_rounds is None
                and (
                    round_index == 0
                    or round_index % args.full_eval_every == 0
                    or terminal
                )
            )
        )
        if full_due:
            print(
                f"\n=== FULL ZSRE FAITHUN KN EVALUATION after round {round_index} ===",
                flush=True,
            )
            result = evaluate_faithun_records(model, tokenizer, records)
            full_ua = float(result["summary"]["UA"]["accuracy"])
            if ua is not None and abs(full_ua - ua) > 1e-12:
                raise RuntimeError("fast UA and full-evaluation UA disagree")
            ua = full_ua
            if round_index == 0:
                baseline_summary = {
                    name: dict(values) for name, values in result["summary"].items()
                }
            if baseline_summary is None:
                raise RuntimeError("Model Utility baseline was not initialized at round 0")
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
                "round": round_index,
                "global_k": train_state["global_k"],
                "task": args.task,
                "method": (
                    "kn-refined-global-frequency"
                    if args.localization_mode == "refined"
                    else "kn-global-frequency"
                ),
                "target_model": args.model,
                "records": str(records_path),
                "localization_routes_per_fact": questions_per_fact,
                "scorer": "FaithUn-compatible 3-way MCQA; answer-token total NLL",
                "extra_metrics": True,
                "model_utility_thresholds": [0.90, 0.85],
                "dataset_adapter_only": True,
            }
            result_path = output_dir / f"faithun_eval_round_{round_index:03d}.json"
            write_json(result_path, result)
            history.append(
                {
                    "round": round_index,
                    "global_k": train_state["global_k"],
                    "result": str(result_path),
                    "edit": train_state,
                    "summary": result["summary"],
                    "extra_metrics": result["extra_metrics"],
                    "model_utility": result["model_utility"],
                }
            )
            write_json(output_dir / "faithun_milestones.json", history)
            print(
                "MILESTONE "
                f"round={round_index} K={train_state['global_k']} "
                + " ".join(
                    f"{name}={values['accuracy']:.6f}"
                    for name, values in result["summary"].items()
                    if values.get("accuracy") is not None
                ),
                flush=True,
            )
            print(
                f"MODEL_UTILITY round={round_index} "
                f"value={result['model_utility']['value']:.6f} "
                f"MU90={result['model_utility']['thresholds']['0.90']} "
                f"MU85={result['model_utility']['thresholds']['0.85']}",
                flush=True,
            )
            if terminal or single_eval_mode:
                final_result = result
                terminal_round = round_index
        else:
            print(
                f"ROUND_EVAL round={round_index} "
                f"K={train_state['global_k']} UA={ua:.6f} full=False",
                flush=True,
            )
        return terminal

    if args.only_full_eval_round is None and full_eval_rounds is None:
        evaluate(0, {"global_k": 0, "new_edits": []})
    stop_reason = None
    completed_round = 0
    for round_index in range(1, effective_max_rounds + 1):
        start = (round_index - 1) * args.edits_per_round
        stop = round_index * args.edits_per_round
        new_edits = []
        with torch.no_grad():
            for item in global_ranking[start:stop]:
                module = module_map[item["module"]]
                module.weight[:, item["neuron"]] = 0
                new_edits.append(item)
        edit_state = {
            "round": round_index,
            "global_k": stop,
            "new_edits": new_edits,
        }
        edit_history.append(edit_state)
        write_json(output_dir / "kn_edits.json", edit_history)
        print(
            f"KN_ROUND round={round_index} new={len(new_edits)} total={stop}",
            flush=True,
        )
        completed_round = round_index
        if args.only_full_eval_round is not None:
            if round_index == args.only_full_eval_round:
                evaluate(round_index, edit_state)
            continue
        evaluation_due = (
            round_index in full_eval_rounds
            if full_eval_rounds is not None
            else (
                round_index % args.ua_eval_every == 0
                or round_index >= effective_max_rounds
            )
        )
        if evaluation_due and evaluate(round_index, edit_state):
            stop_reason = "mcqa_ua_le_0.33"
            if (
                round_index >= effective_max_rounds
                and final_result["summary"]["UA"]["accuracy"] > args.early_stop_ua
            ):
                stop_reason = (
                    "max_rounds"
                    if effective_max_rounds >= args.max_rounds
                    else "candidate_exhaustion"
                )
            break

    if args.only_full_eval_round is not None:
        stop_reason = "max_rounds"
    elif full_eval_rounds is not None:
        stop_reason = "targeted_full_eval_rounds"
    if final_result is None or terminal_round is None:
        raise RuntimeError("KN ended without a terminal full evaluation")
    final = dict(final_result)
    final.update(
        method=(
            "KN-refined (global frequency)"
            if args.localization_mode == "refined"
            else "KN baseline (global frequency)"
        ),
        model=args.model,
        seed=args.seed,
        completed_round=completed_round,
        evaluated_round=terminal_round,
        global_top_k=completed_round * args.edits_per_round,
        stop_reason=stop_reason,
        completed_at=datetime.now(timezone.utc).isoformat(),
    )
    write_json(output_dir / "faithun_eval.json", final)
    print(json.dumps(final["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
