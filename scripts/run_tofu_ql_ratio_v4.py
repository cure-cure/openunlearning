#!/usr/bin/env python3
"""QL-Ratio(-Soft), TOFU forget05 / full 8B, frozen cyclic v4 evaluation."""

import argparse
from contextlib import contextmanager
import inspect
import json
import math
from pathlib import Path
import random

import numpy as np
import torch
from transformers import AutoTokenizer

from run_tofu_ql_coverage_v4 import (
    ENGINE, REFERENCE_KWARGS, SEED, build_inputs, load_engine, load_scu_views,
)
from tofu_phase_b import DEFAULT_VIEWS, load_phase_b
from tofu_unified_runtime import (
    EXPECTED_COUNTS, OFFICIAL_BASE_ID, OFFICIAL_BASE_REVISION, ROOT,
    attach_model_utility, baseline_summary_path, evaluate_fast_ua,
    evaluate_frozen, file_sha256, load_tofu_bundle, result_metadata,
    validate_epoch0, write_json,
)

PHASE_A_ROUTES = (
    "rephrase_0", "rephrase_1", "constraint", "fill_blank",
    "multilingual_es", "multilingual_fr",
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("ql_ratio_soft", "ql_ratio"), default="ql_ratio_soft")
    parser.add_argument("--phase-b-views", choices=("canonical", "seven", "multi"), default="canonical")
    parser.add_argument("--views", type=Path, default=DEFAULT_VIEWS)
    parser.add_argument("--model", type=Path, default=ROOT / "models/tofu_Llama-3.1-8B-Instruct_full")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--learning-rate", type=float, default=1.5e-5)
    parser.add_argument("--forget-weight", type=float, default=0.8)
    parser.add_argument("--retain-weight", type=float, default=1.2)
    parser.add_argument("--retain-gate", choices=("complement", "shared"), default="complement")
    parser.add_argument("--retain-sampling", choices=("sequential", "pool-head"), default="sequential")
    parser.add_argument("--active-selection", choices=("v4", "archive"), default="v4")
    parser.add_argument("--eval-batch-size", type=int, default=4)
    parser.add_argument("--eval-baseline", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--save-full-model", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--early-stop-ua", type=float)
    parser.add_argument("--mu-monitor-threshold", type=float, default=0.85)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if args.epochs < 1 or args.eval_batch_size < 1:
        parser.error("epochs and eval batch size must be positive")
    for name in ("learning_rate", "forget_weight", "retain_weight"):
        if not math.isfinite(getattr(args, name)) or getattr(args, name) <= 0:
            parser.error(f"{name} must be positive and finite")
    for name in ("early_stop_ua", "mu_monitor_threshold"):
        value = getattr(args, name)
        if value is not None and not 0 <= value <= 1:
            parser.error(f"{name} must be in [0, 1]")
    return args


def prepare(args):
    engine = load_engine()
    bundle = load_tofu_bundle(ROOT, SEED)
    inputs, legacy_route_audit = build_inputs(bundle)
    reviewed = args.phase_b_views == "multi"
    if reviewed:
        groups, view_audit = load_phase_b(bundle, args.views)
        views = dict(zip(bundle.forget_qa, groups, strict=True))
    else:
        views, view_audit = load_scu_views(bundle, inputs["scl_forbidden_queries"])
    inputs["scl_dataset_alts"] = {
        question: [q for q, _ in routes[1:]]
        for (question, _), routes in views.items()
    }
    phase_b = views if args.phase_b_views != "canonical" else None
    phase_a_counts = [len(routes) - 1 for routes in views.values()]
    options = dict(
        REFERENCE_KWARGS,
        soft_coverage=args.method, num_epochs=args.epochs,
        lr=args.learning_rate, forget_weight=args.forget_weight,
        retain_weight=args.retain_weight, scl_retain_gate=args.retain_gate,
        scl_query_mode="tofu_reviewed" if reviewed else "tofu_six_views",
        phase_b_max_seq_length=384 if phase_b is not None else None,
        evaluate_initial_model=args.eval_baseline,
        save_full_model=args.save_full_model,
        cycle_retain_across_epochs=args.retain_sampling == "sequential",
    )
    inspect.signature(engine.weight_klue_faithun).bind(
        model_path=str(args.model), output_path="", tokenizer=None,
        forget_qa=bundle.forget_qa, retain_qa=bundle.retain_qa,
        epoch_end_callback=None, active_indices_evaluator=None,
        phase_b_views=phase_b, **options, **inputs,
    )
    baseline_path = baseline_summary_path(ROOT, "forget05")
    baseline = json.loads(baseline_path.read_text())["metrics"]
    manifest = {
        "method": args.method,
        "dataset": "locuslab/TOFU:forget05+retain95",
        "model": str(args.model.resolve()),
        "expected_base_id": OFFICIAL_BASE_ID,
        "expected_base_revision": OFFICIAL_BASE_REVISION,
        "forget_facts": len(bundle.forget_qa), "retain_loss_facts": len(bundle.retain_qa),
        "parameters": options,
        "engine_sha256": file_sha256(ENGINE),
        "source_hashes": bundle.source_hashes,
        "baseline_sha256": file_sha256(baseline_path),
        "phase_a": {
            "views_per_fact": sorted(set(phase_a_counts)) if reviewed else 6,
            "routes": "reviewed noncanonical views" if reviewed else list(PHASE_A_ROUTES),
            "canonical_in_localization": False,
            "max_seq_length": engine.TOFU_SIX_VIEW_PHASE_A_MIN_LENGTH,
            "fact_route_pairs": sum(phase_a_counts),
        },
        "phase_b": {
            "mode": args.phase_b_views,
            "views_per_fact": view_audit["views_per_fact"] if phase_b is not None else 1,
            "fact_route_pairs_before_active_filter": sum(map(len, phase_b.values())) if phase_b else 200,
            "answer_policy": "canonical_locked",
            "batch_unit": "one active fact; all selected queries in one update",
            "max_seq_length": 384 if phase_b is not None else 256,
        },
        "training_view_audit": view_audit,
        "legacy_six_route_identity_audit": legacy_route_audit,
        "selector": {
            "score": "mean_q(margin_q) / clamp(retain_margin + shared_margin, min=1e-6)",
            "forget_gate": "log1p positive ratio, mean-normalized on positive selected columns"
                if args.method == "ql_ratio_soft" else "binary top-frac mask",
            "retain_and_optimizer_use_binary_support": True,
            "shared_answer_augmentation": False,
            "shared_margin_enabled": False,
        },
        "evaluation": "frozen original-style cyclic v4; full each epoch including MIA/PPL",
        "evaluation_counts": EXPECTED_COUNTS,
        "eval_batch_size": args.eval_batch_size,
        "active_selection": args.active_selection,
        "early_stop_ua": args.early_stop_ua,
        "mu_monitor_threshold": args.mu_monitor_threshold,
        "mu_early_stop": False,
        "checkpoint_policy": "terminal full model (weights only)" if args.save_full_model else "metrics only; no model weights",
    }
    return engine, bundle, inputs, phase_b, options, manifest, baseline


@contextmanager
def evaluation_mode(model):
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


def main(argv=None):
    args = parse_args(argv)
    engine, bundle, inputs, phase_b, options, manifest, baseline = prepare(args)
    if args.dry_run:
        print(json.dumps(manifest, ensure_ascii=False, indent=2))
        return
    if not (args.model / "config.json").is_file():
        raise FileNotFoundError(f"Local TOFU-full model missing: {args.model}")
    tag = f"{args.method}_phaseb_{args.phase_b_views}_e{args.epochs}_seed42"
    output = args.output_dir or ROOT / "results" / f"tofu_forget05_v4_{tag}"
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "run_manifest.json", manifest)
    write_json(output / "training_mcqa_inputs.json", inputs)
    if phase_b is not None:
        write_json(output / "phase_b_views.json", list(phase_b.values()))
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    utility = {name: baseline[name] for name in ("TA", "SA", "MA-test")}
    history = []

    def evaluate_epoch(epoch, model, tokenizer, stats):
        with evaluation_mode(model) as device:
            result = evaluate_frozen(
                model, tokenizer, bundle, device,
                batch_size=args.eval_batch_size, progress=True,
            )
        attach_model_utility(result, utility)
        ua = float(result["summary"]["UA"]["accuracy"])
        mu = float(result["model_utility"]["value"])
        stopped = epoch > 0 and args.early_stop_ua is not None and ua <= args.early_stop_ua
        result["metadata"] = result_metadata(args.method, epoch, str(args.model))
        result["train"] = stats
        result["ua_early_stop"] = stopped
        result["mu_threshold_monitor"] = {"threshold": args.mu_monitor_threshold, "passes": mu >= args.mu_monitor_threshold}
        write_json(output / f"v4_eval_epoch_{epoch:03d}.json", result)
        history.append({
            "epoch": epoch, "train": stats, "summary": result["summary"],
            "model_utility": result["model_utility"],
            "model_utility_without_ma_test": result["model_utility_without_ma_test"],
            "extra_metrics": result["extra_metrics"], "ua_early_stop": stopped,
        })
        write_json(output / "periodic_eval.json", history)
        if epoch == 0:
            write_json(output / "epoch0_baseline_match.json", validate_epoch0(result))
        print(f"V4_FULL_EVAL epoch={epoch} UA={ua:.2%} MU={mu:.2%} stop={stopped}", flush=True)
        if stopped:
            raise engine.FaithUnEpochStop

    def select_active(model):
        with evaluation_mode(model) as device:
            return evaluate_fast_ua(model, tokenizer, bundle, device, args.eval_batch_size)[:2]

    engine.weight_klue_faithun(
        model_path=str(args.model.resolve()), output_path=str(output), tokenizer=tokenizer,
        forget_qa=list(bundle.forget_qa), retain_qa=list(bundle.retain_qa),
        epoch_end_callback=evaluate_epoch,
        active_indices_evaluator=select_active if args.active_selection == "v4" else None,
        phase_b_views=phase_b, **options, **inputs,
    )
    write_json(output / "run_completion.json", {
        "status": "completed", "last_evaluated_epoch": history[-1]["epoch"] if history else None,
        "checkpoint_policy": manifest["checkpoint_policy"],
    })


if __name__ == "__main__":
    main()
