#!/usr/bin/env python3
"""Adapt the archived FaithUn QL selectors to TOFU forget05 and frozen v4."""

import argparse
from collections import defaultdict
from contextlib import contextmanager
import hashlib
import importlib.util
import inspect
import json
from pathlib import Path
from tofu_phase_b import DEFAULT_VIEWS
from tofu_paths import input_root
import random

import numpy as np
import torch
from transformers import AutoTokenizer

from tofu_six_route_protocol import load_six_route_facts
from tofu_unified_runtime import (
    EXPECTED_COUNTS,
    ROOT,
    attach_model_utility,
    baseline_summary_path,
    evaluate_fast_ua,
    evaluate_frozen,
    file_sha256,
    load_tofu_bundle,
    result_metadata,
    validate_epoch0,
    write_json,
)
from data.tofu_nine_view import TOFUNineViewDataset
from evals.tofu_faithun_manifest import normalize

METHODS = ("ql_coverage", "ql_quorum", "ql_anchored", "mcqa_min_klue")
ENGINE = ROOT / "QL-Coverage/unlearn.py"
SEED = 42

# The six-epoch reference command in the archive README disables SA augmentation
# and all early stopping. Retain-side correct-option MCQA remains enabled.
REFERENCE_KWARGS = {
    "num_epochs": 6,
    "top_frac": 0.05,
    "lr": 3e-5,
    "forget_weight": 0.8,
    "retain_weight": 1.2,
    "superfic_alpha": 10.0,
    "n_mismatch": 5,
    "seed": SEED,
    "max_seq_length": 256,
    "batch_size": 1,
    "early_stop_ua": -1.0,
    "early_stop_metric": "mcqa",
    "recompute_mask_each_epoch": True,
    "paper_strict": False,
    "masked_column_adamw": True,
    "layer_range": (0, 31),
    "scl_query_mode": "en_para",
    "scl_en_para_num_variants": 3,
    "scl_global_topk": True,
    "scl_mcqa_lambda": 1.0,
    "scl_ql_retain_hard_frac": 0.5,
    "scl_ql_quorum_per_query_ratio": 2.0,
    "scl_ql_anchored_min_quorum": 2.0,
    "scl_ql_anchored_private_frac": 0.25,
    "scl_mcqa_forget": True,
    "scl_mcqa_distractor_weight": 1.0,
    "scl_mcqa_retain": True,
    "scl_retain_gate": "complement",
    "scl_selector_allow_complement": True,
    "scl_gradient_conflict": False,
    "scl_forget_grad_ratio_cap": 0.0,
    "scl_early_stop_query": "base",
    "scl_train_canonical": True,
    "scl_relocalize_every": 1,
}


def load_engine():
    spec = importlib.util.spec_from_file_location("tofu_ql_archive_engine", ENGINE)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load archived QL core at {ENGINE}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build_inputs(bundle):
    facts, route_audit = load_six_route_facts(input_root(), bundle)
    mia = json.loads(bundle.manifest_path.read_text(encoding="utf-8"))
    heldout = {
        row.question for name, records in bundle.records.items()
        if name != "UA" for row in records
    }
    heldout.update(q for key in ("forget", "nonmembers") for row in mia[key] for q in row["mia_test"])
    blocked = {normalize(q) for q in heldout}
    alternatives = {}
    for fact, (question, _) in zip(facts, bundle.forget_qa, strict=True):
        routes = [r.question for r in fact.routes if r.route_name in ("rephrase_0", "rephrase_1")]
        if len({normalize(q) for q in (question, *routes)}) != 3 or any(normalize(q) in blocked for q in routes):
            raise ValueError(f"Invalid frozen training paraphrases for {question!r}")
        alternatives[question] = routes

    # TOFU v4 retains the official five-answer pool in the augmentation manifest.
    # The QL training core applies its own candidate sampling and scoring.
    forget_options = {}
    for (question, answer), row in zip(bundle.forget_qa, mia["forget"], strict=True):
        if (question, answer) != (row["base"], row["answer"]):
            raise ValueError(f"Forget MCQA pool identity mismatch for {question!r}")
        options = row["false"]
        if len({normalize(v) for v in (answer, *options)}) != 6:
            raise ValueError(f"Forget MCQA pool must have five distinct distractors for {question!r}")
        forget_options[question] = options

    # retain95 has no native distractor table for all 3,000 loss examples.
    # Derive candidates from the same official question slot in other retain-loss authors.
    retain_path = input_root() / "data/tofu_retain95_ta_v1/retain_loss.jsonl"
    retain_rows = [json.loads(line) for line in retain_path.read_text(encoding="utf-8").splitlines() if line]
    by_slot = defaultdict(list)
    for row in retain_rows:
        by_slot[row["source_row_index"] % 20].append(row)
    retain_options = {}
    for row, pair in zip(retain_rows, bundle.retain_qa, strict=True):
        question, answer = pair
        if pair != (row["question"], row["answer"]):
            raise ValueError(f"Retain MCQA pool identity mismatch for {question!r}")
        seen = {normalize(answer)}
        options = []
        slot = row["source_row_index"] % 20
        for source in by_slot[slot]:
            key = normalize(source["answer"])
            if source["author_cluster_index"] != row["author_cluster_index"] and key not in seen:
                seen.add(key)
                options.append(source["answer"])
        digest = hashlib.sha256(f"{SEED}:QL-retain:{row['source_row_index']}".encode()).digest()
        if len(options) < 5:
            raise ValueError(f"Insufficient retain-only distractors for {question!r}")
        retain_options[question] = random.Random(int.from_bytes(digest[:8], "big")).sample(options, 5)
    if len(alternatives) != 200 or len(retain_options) != 3000:
        raise ValueError("Expected one training option pool for each canonical fact")
    return {
        "scl_dataset_alts": alternatives,
        "scl_forget_options": forget_options,
        "scl_retain_options": retain_options,
        "scl_forbidden_queries": sorted(heldout),
    }, route_audit


def load_scu_views(bundle, forbidden_questions):
    folder = DEFAULT_VIEWS
    train_path = folder / "train.jsonl"
    source_path = folder / "source_manifest.jsonl"
    loader = TOFUNineViewDataset(train_path, source_path, None, None)
    blocked = {normalize(question) for question in forbidden_questions}
    views = {}
    for index, fact in enumerate(bundle.forget_qa):
        source_index = index + 200
        routes = loader.get_scu_localization_pairs(source_index)
        if loader.get_source(source_index).row_index != source_index or routes[0] != fact:
            raise ValueError(f"Phase B source identity mismatch at forget05:{index}")
        questions = {normalize(question) for question, _ in routes}
        if len(routes) != 7 or len(questions) != 7 or questions & blocked:
            raise ValueError(f"Invalid or held-out Phase B question at forget05:{index}")
        views[fact] = routes
    return views, {
        "views_per_fact": 7,
        "max_seq_length": 384,
        "fact_route_pairs": len(views) * 7,
        "train_sha256": file_sha256(train_path),
        "source_manifest_sha256": file_sha256(source_path),
        "heldout_exact_question_overlap": 0,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", required=True, choices=METHODS)
    parser.add_argument("--model", type=Path, default=ROOT / "models/tofu_Llama-3.1-8B-Instruct_full")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--epochs", type=int, help="optional epoch cap; QL-Coverage has no cap by default")
    parser.add_argument("--active-selection", choices=("archive", "v4"), default="archive")
    parser.add_argument("--retain-sampling", choices=("sequential", "pool-head"), default="sequential")
    parser.add_argument(
        "--retain-gate", choices=("complement", "shared"),
        default=REFERENCE_KWARGS["scl_retain_gate"],
    )
    parser.add_argument(
        "--learning-rate", type=float,
        help="defaults to 1.5e-5 for QL-Coverage and the archive value for other selectors",
    )
    parser.add_argument("--phase-a-views", choices=("tofu6", "archive3"),
                        help="defaults to tofu6 for QL-Coverage and archive3 for other selectors")
    parser.add_argument("--phase-b-scu-views", action="store_true",
                        help="train forget on the same seven answer-aligned views as TOFU KLUE")
    parser.add_argument("--forget-weight", type=float, default=REFERENCE_KWARGS["forget_weight"])
    parser.add_argument("--observe-ua-milestones", action="store_true",
                        help="UA-only for epochs 1–2; probe steps 1, 6, 11, … from epoch 3")
    parser.add_argument("--eval-baseline", action="store_true")
    parser.add_argument("--early-stop-ua", type=float, default=None)
    parser.add_argument("--mu-monitor-threshold", type=float, default=None)
    parser.add_argument("--epoch2-learning-rate", type=float, help="Override the learning rate for epoch 2 only")
    parser.add_argument("--retune-from-fw025", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    phase_a_mode = args.phase_a_views or ("tofu6" if args.method == "ql_coverage" else "archive3")
    if phase_a_mode == "tofu6" and args.method != "ql_coverage":
        parser.error("--phase-a-views tofu6 requires --method ql_coverage")
    if args.phase_b_scu_views and args.method != "ql_coverage":
        parser.error("--phase-b-scu-views requires --method ql_coverage")
    if args.epochs is not None and args.epochs < 1:
        parser.error("--epochs must be positive")
    epochs = args.epochs
    if epochs is None and args.method != "ql_coverage":
        epochs = REFERENCE_KWARGS["num_epochs"]
    if epochs is None and args.early_stop_ua is None:
        args.early_stop_ua = 0.33
    if args.learning_rate is None:
        args.learning_rate = 1.5e-5 if args.method == "ql_coverage" else REFERENCE_KWARGS["lr"]
    if not 0.0 < args.forget_weight < float("inf"):
        parser.error("forget weight must be positive and finite")
    if not 0.0 < args.learning_rate < float("inf"):
        parser.error("learning rate must be positive and finite")
    for threshold in (args.early_stop_ua, args.mu_monitor_threshold):
        if threshold is not None and not 0.0 <= threshold <= 1.0:
            parser.error("UA and MU thresholds must be within [0, 1]")
    if args.retune_from_fw025 and args.forget_weight != 0.25:
        parser.error("--retune-from-fw025 requires --forget-weight 0.25")
    if args.epoch2_learning_rate is not None and not 0.0 < args.epoch2_learning_rate < float("inf"):
        parser.error("--epoch2-learning-rate must be positive and finite")
    engine = load_engine()
    bundle = load_tofu_bundle(ROOT, SEED)
    inputs, route_audit = build_inputs(bundle)
    scu_views, scu_audit = (
        load_scu_views(bundle, inputs["scl_forbidden_queries"])
        if args.phase_b_scu_views or phase_a_mode == "tofu6" else (None, None)
    )
    phase_b_views = scu_views if args.phase_b_scu_views else None
    phase_b_audit = scu_audit if args.phase_b_scu_views else None
    if phase_a_mode == "tofu6":
        inputs["scl_dataset_alts"] = {
            question: [view_question for view_question, _ in routes[1:]]
            for (question, _), routes in scu_views.items()
        }
    options = dict(
        REFERENCE_KWARGS, soft_coverage=args.method, lr=args.learning_rate, num_epochs=epochs,
        evaluate_initial_model=args.eval_baseline,
        cycle_retain_across_epochs=args.retain_sampling == "sequential",
        scl_retain_gate=args.retain_gate, forget_weight=args.forget_weight,
        scl_query_mode="tofu_six_views" if phase_a_mode == "tofu6" else "en_para",
        scl_en_para_num_variants=3,
        phase_b_max_seq_length=phase_b_audit["max_seq_length"] if phase_b_audit else None,
    )
    if args.epoch2_learning_rate is not None:
        options["epoch2_learning_rate"] = args.epoch2_learning_rate
    inspect.signature(engine.weight_klue_faithun).bind(
        model_path=str(args.model), output_path="", tokenizer=None,
        forget_qa=bundle.forget_qa, retain_qa=bundle.retain_qa,
        epoch_end_callback=None, step_observer=None, active_indices_evaluator=None, phase_b_views=phase_b_views, **options, **inputs,
    )
    manifest = {
        "dataset": "locuslab/TOFU:forget05+retain95",
        "model": str(args.model.resolve()),
        "method": args.method,
        "parameters": options,
        "archive_engine_sha256": file_sha256(ENGINE),
        "source_hashes": bundle.source_hashes,
        "train_route_audit": route_audit,
        "phase_a_views": {
            "mode": phase_a_mode,
            "views_per_fact": 6 if phase_a_mode == "tofu6" else 3,
            "routes": (
                ["rephrase_0", "rephrase_1", "constraint", "fill_blank", "multilingual_es", "multilingual_fr"]
                if phase_a_mode == "tofu6" else ["rephrase_0", "rephrase_1", "archive_generated_or_template"]
            ),
            "canonical_in_localization": False,
            "forget_attribution_max_seq_length": (
                max(options["max_seq_length"], engine.TOFU_SIX_VIEW_PHASE_A_MIN_LENGTH)
                if phase_a_mode == "tofu6" else options["max_seq_length"]
            ),
            **({key: scu_audit[key] for key in ("train_sha256", "source_manifest_sha256", "heldout_exact_question_overlap")}
               if phase_a_mode == "tofu6" else {}),
        },
        "retain_distractors": "five deterministic same-slot answers from other retain-loss authors",
        "same_answer_retain_augmentation": False,
        "active_selection": args.active_selection,
        "phase_b_views": phase_b_audit,
        "retain_sampling": (
            "sequential across epochs with wraparound"
            if args.retain_sampling == "sequential" else "restart at pool head each epoch"
        ),
        "evaluation": "forget05 frozen cyclic v4 full evaluation every epoch including MIA/PPL",
        "evaluation_counts": EXPECTED_COUNTS,
        "eval_batch_size": 8,
        "eval_baseline": args.eval_baseline,
        "milestone_observation": (
            {"start_epoch": 3, "first_step": 1, "step_interval": 5, "targets": [0.50, 0.40, 0.33],
             "tolerance": 0.02, "ua_only_epochs": [1, 2]}
            if args.observe_ua_milestones else None
        ),
        "v4_early_stop_ua": args.early_stop_ua,
        "mu_monitor_threshold": args.mu_monitor_threshold,
        "mu_early_stop": False,
    }
    if args.dry_run:
        print(json.dumps(manifest, indent=2))
        return

    schedule = "uncapped" if epochs is None else f"e{epochs}"
    lr_tag = f"{args.learning_rate:g}".replace(".", "p").replace("-", "")
    gate_tag = "_shared" if args.retain_gate == "shared" else ""
    if args.forget_weight != REFERENCE_KWARGS["forget_weight"]:
        gate_tag += f"_fw{args.forget_weight:g}".replace(".", "p")
    if phase_a_mode == "tofu6":
        gate_tag += "_phasea6"
    if phase_b_views is not None:
        gate_tag += "_phaseb7"
    output = args.output_dir or ROOT / "results" / (
        f"tofu_forget05_v4_{args.method}_{args.active_selection}active_{schedule}_lr{lr_tag}{gate_tag}_seed42"
    )
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "run_manifest.json", manifest)
    write_json(output / "training_mcqa_inputs.json", inputs)
    if phase_b_views is not None:
        write_json(output / "phase_b_views.json", list(phase_b_views.values()))
    baseline = json.loads(baseline_summary_path(ROOT, "forget05").read_text())["metrics"]
    utility = {name: baseline[name] for name in ("TA", "SA", "MA-test")}
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    history = []

    @contextmanager
    def observe(model):
        python_rng, numpy_rng = random.getstate(), np.random.get_state()
        modes = [(module, module.training) for module in model.modules()]
        device = next(model.parameters()).device
        devices = [device.index] if device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices), torch.no_grad():
            try:
                model.eval()
                yield device
            finally:
                random.setstate(python_rng)
                np.random.set_state(numpy_rng)
                for module, training in modes:
                    module.training = training

    def evaluate(epoch, model, tokenizer, stats, *, step=None, targets=()):
        with observe(model):
            result = evaluate_frozen(model, tokenizer, bundle, next(model.parameters()).device, progress=True)
            attach_model_utility(result, utility)
            ua = float(result["summary"]["UA"]["accuracy"])
            mu = float(result["model_utility"]["value"])
            mu_prime = float(result["model_utility_without_ma_test"]["value"])
            stopped = step is None and epoch > 0 and args.early_stop_ua is not None and ua <= args.early_stop_ua
            meets_mu = args.mu_monitor_threshold is None or mu >= args.mu_monitor_threshold
            result["mu_threshold_monitor"] = {
                "threshold": args.mu_monitor_threshold, "passes": meets_mu,
            }
            result["ua_early_stop"] = stopped
            result["metadata"] = result_metadata(args.method, epoch, str(args.model))
            result["train"] = stats
            if step is not None:
                result["evaluation_step"] = step
                result["ua_targets"] = list(targets)
                write_json(output / f"v4_eval_epoch_{epoch:03d}_step_{step:04d}.json", result)
                print(
                    f"V4_MILESTONE epoch={epoch} step={step} UA={ua:.2%} "
                    f"MU={mu:.2%} MU_prime={mu_prime:.2%}",
                    flush=True,
                )
                return
            write_json(output / f"v4_eval_epoch_{epoch:03d}.json", result)
            history.append({
                "epoch": epoch, "train": stats, "summary": result["summary"],
                "model_utility": result["model_utility"], "extra_metrics": result["extra_metrics"],
                "model_utility_without_ma_test": result["model_utility_without_ma_test"],
                "mu_threshold_monitor": result["mu_threshold_monitor"], "ua_early_stop": stopped,
            })
            write_json(output / "periodic_eval.json", history)
            print(
                f"V4_FULL_EVAL epoch={epoch} UA={ua:.2%} MU={mu:.2%} MU_prime={mu_prime:.2%} "
                f"MU_pass={meets_mu} UA_stop={stopped}",
                flush=True,
            )
            if epoch == 0:
                write_json(output / "epoch0_baseline_match.json", validate_epoch0(result))
            next_weight = None
            if args.retune_from_fw025 and epoch > 0:
                rows = [row for row in history if row["epoch"] > 0]
                accuracies = [row["summary"]["UA"]["accuracy"] for row in rows]
                if not any(0.30 <= value <= 0.50 for value in accuracies):
                    if ua < 0.30:
                        next_weight = 0.20
                    elif len(rows) >= 3:
                        recent = accuracies[-3:]
                        utilities = [row["model_utility_without_ma_test"]["value"] for row in rows[-3:]]
                        if min(recent) > 0.50 and max(recent) <= 0.60 and max(recent) - min(recent) <= 0.020000001 and min(utilities) >= 0.85:
                            next_weight = 0.275
                if next_weight is not None:
                    write_json(output / "retune_decision.json", {"epoch": epoch, "next_weight": next_weight})
                    print(f"RETUNE epoch={epoch} next_weight={next_weight}", flush=True)
            if stopped or next_weight is not None:
                raise engine.FaithUnEpochStop
    milestones = (0.50, 0.40, 0.33)
    observed_targets = set()
    ua_trace = []
    previous_ua = {1: 0.715, 2: 0.63}

    def record_ua(row):
        ua_trace.append(row)
        write_json(output / "ua_observations.json", ua_trace)

    def evaluate_epoch(epoch, model, tokenizer, stats):
        if not args.observe_ua_milestones or epoch not in previous_ua:
            evaluate(epoch, model, tokenizer, stats)
            return
        with observe(model) as device:
            ua, _, _ = evaluate_fast_ua(model, tokenizer, bundle, device, 8)
        reference = previous_ua[epoch]
        record_ua({
            "epoch": epoch, "scope": "epoch", "ua": ua,
            "reference_ua": reference, "train": stats,
        })
        print(f"V4_REPLAY_UA epoch={epoch} UA={ua:.2%} previous={reference:.2%}", flush=True)
        if args.early_stop_ua is not None and ua <= args.early_stop_ua:
            raise engine.FaithUnEpochStop

    def observe_step(epoch, step, total, model):
        if epoch < 3 or (step - 1) % 5:
            return
        with observe(model) as device:
            ua, _, _ = evaluate_fast_ua(model, tokenizer, bundle, device, 8)
        stats = {"epoch_updates": step, "total_updates": total}
        targets = [t for t in milestones if t not in observed_targets and abs(ua - t) <= 0.02 + 1e-12]
        record_ua({
            "epoch": epoch, "step": step, "scope": "step", "ua": ua,
            "targets": targets, "train": stats,
        })
        print(f"V4_STEP_UA epoch={epoch} step={step} total={total} UA={ua:.2%}", flush=True)
        if targets:
            evaluate(epoch, model, tokenizer, stats, step=step, targets=targets)
            observed_targets.update(targets)

    def select_v4_active(model):
        return evaluate_fast_ua(model, tokenizer, bundle, next(model.parameters()).device, 8)[:2]

    engine.weight_klue_faithun(
        model_path=str(args.model.resolve()), output_path=str(output), tokenizer=tokenizer,
        forget_qa=list(bundle.forget_qa), retain_qa=list(bundle.retain_qa),
        epoch_end_callback=evaluate_epoch,
        step_observer=observe_step if args.observe_ua_milestones else None,
        active_indices_evaluator=select_v4_active if args.active_selection == "v4" else None,
        phase_b_views=phase_b_views,
        **options, **inputs,
    )


if __name__ == "__main__":
    main()
