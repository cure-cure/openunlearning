#!/usr/bin/env python3
"""Run FaithUn KLUE core on TOFU with frozen unified evaluation."""

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
ETHOS = ROOT / "vendor" / "Ethos"
MU_KD = ETHOS / "MU_KD"
sys.path.insert(0, str(ETHOS))
sys.path.insert(0, str(MU_KD))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import unlearn as ul  # noqa: E402
from data.tofu_nine_view import TOFUNineViewDataset
from evals.tofu_faithun_manifest import normalize
from faithun_remote_checkpoint import (  # noqa: E402
    HubCheckpointUploader,
    build_checkpoint_bytes,
    update_column_union,
)
from tofu_unified_runtime import (
    EXPECTED_COUNTS,
    file_sha256,
    OFFICIAL_BASE_ID,
    OFFICIAL_BASE_REVISION,
    evaluate_fast_ua,
    attach_model_utility,
    evaluate_frozen,
    result_metadata,
    validate_epoch0,
    write_json,
    load_tofu_bundle,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=str(ROOT / "models/tofu_Llama-3.1-8B-Instruct_full"))
    parser.add_argument("--output-dir")
    parser.add_argument("--phase-b-scu-views", action="store_true")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--top-frac", type=float, default=0.15)
    parser.add_argument("--forget-weight", type=float, default=1.0)
    parser.add_argument("--retain-weight", type=float, default=1.0)
    parser.add_argument("--early-stop-ua", type=float, default=0.33)
    parser.add_argument("--eval-every", type=int, default=1)
    parser.add_argument("--eval-start-epoch", type=int, default=0)
    parser.add_argument("--min-workspace-free-gib", type=float, default=1.0)
    parser.add_argument("--full-eval-every", type=int, default=2)
    parser.add_argument("--full-eval-start-ua", type=float, default=None)
    parser.add_argument(
        "--full-eval-inclusive", action="store_true",
        help="activate at UA equal to the gate and require the gate even at the epoch cap",
    )
    parser.add_argument("--mu-monitor-threshold", type=float, default=None)
    parser.add_argument("--step-eval-start-epoch", type=int, default=None)
    parser.add_argument("--step-eval-every", type=int, default=0)
    parser.add_argument("--step-fast-eval-every", type=int, default=None)
    parser.add_argument("--step-full-eval-start-step", type=int, default=None)
    parser.add_argument(
        "--step-full-eval-thresholds", nargs="+", type=float, default=None,
    )
    parser.add_argument(
        "--eval-epochs", nargs="+", type=int, default=None,
        help="completed epochs receiving full evaluation (epoch 0 baseline is always checked)",
    )
    parser.add_argument("--checkpoint-repo", default="Lensk7halil/openunlearning-checkpoint")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--base-id", default=OFFICIAL_BASE_ID)
    parser.add_argument("--base-revision", default=OFFICIAL_BASE_REVISION)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-extra-metrics", action="store_true")
    args = parser.parse_args()
    if args.phase_b_scu_views:
        if args.learning_rate is None:
            args.learning_rate = 2e-5
        if args.mu_monitor_threshold is None:
            args.mu_monitor_threshold = 0.90
        default_output = ROOT / "results/tofu_klue_forget05_phase_b_scu_views"
    else:
        if args.learning_rate is None:
            args.learning_rate = 3e-5
        default_output = ROOT / "results/tofu_klue_faithun"
    args.output_dir = args.output_dir or str(default_output)
    return args


def main():
    args = parse_args()
    if args.full_eval_inclusive and args.full_eval_start_ua is None:
        raise ValueError("--full-eval-inclusive requires --full-eval-start-ua")
    if args.full_eval_every <= 0:
        raise ValueError("--full-eval-every must be positive")
    for name, value in (
        ("--full-eval-start-ua", args.full_eval_start_ua),
        ("--mu-monitor-threshold", args.mu_monitor_threshold),
    ):
        if value is not None and not 0.0 <= value <= 1.0:
            raise ValueError(f"{name} must be within [0, 1]")

    if args.step_eval_every < 0:
        raise ValueError("--step-eval-every cannot be negative")
    if args.step_eval_start_epoch is not None and args.step_eval_start_epoch < 1:
        raise ValueError("--step-eval-start-epoch must be positive")
    if args.step_fast_eval_every is not None and args.step_fast_eval_every <= 0:
        raise ValueError("--step-fast-eval-every must be positive")
    if args.step_full_eval_start_step is not None and args.step_full_eval_start_step < 1:
        raise ValueError("--step-full-eval-start-step must be positive")
    step_thresholds = tuple(sorted(set(args.step_full_eval_thresholds or ()), reverse=True))
    if any(not 0.0 <= value <= 1.0 for value in step_thresholds):
        raise ValueError("--step-full-eval-thresholds must be within [0, 1]")
    step_mode = args.step_eval_start_epoch is not None and args.step_eval_every > 0
    if bool(step_thresholds) and not step_mode:
        raise ValueError("step thresholds require start epoch and a positive callback interval")
    if args.step_full_eval_start_step is not None and not step_mode:
        raise ValueError("step full evaluation requires start epoch and a positive callback interval")
    if step_mode and not step_thresholds and args.step_full_eval_start_step is None:
        raise ValueError("step evaluation requires thresholds or --step-full-eval-start-step")

    eval_epochs = None if args.eval_epochs is None else sorted({int(e) for e in args.eval_epochs})
    if eval_epochs is not None:
        invalid_eval_epochs = [e for e in eval_epochs if e < 1 or e > args.epochs]
        if invalid_eval_epochs:
            raise ValueError(
                f"--eval-epochs must be within 1..{args.epochs}, got {invalid_eval_epochs}"
            )
    run_id = args.run_id or f"tofu_klue_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    output_dir = Path(args.output_dir).resolve()
    bundle = load_tofu_bundle(ROOT, args.seed)
    forget_qa = list(bundle.forget_qa)
    phase_b_views = None
    view_audit = None
    if args.phase_b_scu_views:
        folder = ROOT / "data/tofu_query_expansion/formal_200_v1"
        train_path = folder / "train.jsonl"
        source_path = folder / "source_manifest.jsonl"
        views = TOFUNineViewDataset(train_path, source_path, None, None)
        phase_b_views = {}
        for index, pair in enumerate(forget_qa):
            source_index = index + 200
            source = views.get_source(source_index)
            routes = views.get_scu_localization_pairs(source_index)
            if source.row_index != source_index or routes[0] != pair:
                raise ValueError(f"SCU source identity mismatch for forget05:{index}")
            if len({normalize(question) for question, _ in routes}) != len(routes):
                raise ValueError(f"Duplicate SCU questions for forget05:{index}")
            phase_b_views[pair] = routes
        added = {normalize(question) for routes in phase_b_views.values() for question, _ in routes[1:]}
        view_audit = {
            "phase_a_views_per_fact": 1,
            "phase_b_views_per_fact": len(next(iter(phase_b_views.values()))),
            "phase_b_query_count": sum(map(len, phase_b_views.values())),
            "ua_plus_question_overlap": sum(
                normalize(row.question) in added for row in bundle.records["UA+"]
            ),
            "train_sha256": file_sha256(train_path),
            "source_manifest_sha256": file_sha256(source_path),
        }

    baseline_summary_path = (
        ROOT
        / "data/tofu_faithun_baseline_threeway_saexpanded_v2"
        / "baseline_summary_original_style_cyclic_v4.json"
    )
    baseline_metrics = json.loads(
        baseline_summary_path.read_text(encoding="utf-8")
    )["metrics"]
    retain_qa = list(bundle.retain_qa)
    if args.dry_run:
        print(json.dumps({
            "forget": len(forget_qa),
            "retain_loss": len(retain_qa),
            "scheduled_eval_epochs": eval_epochs,
            "early_stop_ua": args.early_stop_ua,
            "ta_heldout": EXPECTED_COUNTS["TA"],
            "multi_query_training": bool(phase_b_views),
            "phase_b_view_audit": view_audit,
            "learning_rate": args.learning_rate,
            "batch_size": args.batch_size,
            "eval_every": args.eval_every,
            "full_eval_every": args.full_eval_every,
            "step_mode": step_mode,
            "full_eval_start_ua": args.full_eval_start_ua,
            "full_eval_inclusive": args.full_eval_inclusive,
            "mu_monitor_threshold": args.mu_monitor_threshold,
            "step_eval_start_epoch": args.step_eval_start_epoch,
            "step_eval_every": args.step_eval_every,
            "step_fast_eval_every": args.step_fast_eval_every,
            "step_full_eval_start_step": args.step_full_eval_start_step,
            "step_full_eval_thresholds": step_thresholds,
            "evaluation_protocol": "frozen FaithUn-compatible three-way MCQA",
            "delta_only": True,
        }))
        return

    fs = os.statvfs(ROOT)
    free_gib = fs.f_bavail * fs.f_frsize / 2**30
    if free_gib < args.min_workspace_free_gib:
        raise RuntimeError(
            f"workspace free space {free_gib:.2f} GiB is below the safety floor "
            f"{args.min_workspace_free_gib:.2f} GiB"
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    manifest = {
        "started_at": datetime.now(timezone.utc).isoformat(),
        "method": "KLUE",
        "model": args.model,
        "dataset": "locuslab/TOFU:forget05+retain95",
        "forget_samples": len(forget_qa),
        "retain_samples": len(retain_qa),
        "step_eval_start_epoch": args.step_eval_start_epoch,
        "step_eval_every": args.step_eval_every,
        "step_fast_eval_every": args.step_fast_eval_every,
        "step_full_eval_start_step": args.step_full_eval_start_step,
        "step_full_eval_thresholds": step_thresholds,
        "internal_active_selection_start_epoch": 1,
        "step_threshold_policy": "one immediate full evaluation per newly crossed threshold; coalesce simultaneous crossings",
        "dataset_adapter_only": True,
        "multi_query_training": bool(phase_b_views),
        "phase_b_view_audit": view_audit,
        "training_questions": (
            "canonical Phase A; SCU answer-aligned routes in Phase B"
            if phase_b_views else "canonical question/answer only"
        ),
        "source_hashes": bundle.source_hashes,
        "evaluation_protocol": "frozen FaithUn-compatible three-way MCQA",
        "seed": args.seed,
        "top_frac": args.top_frac,
        "superfic_alpha": 10.0,
        "n_mismatch": 5,
        "learning_rate": args.learning_rate,
        "max_epochs": args.epochs,
        "batch_size": args.batch_size,
        "forget_weight": args.forget_weight,
        "retain_weight": args.retain_weight,
        "early_stop_metric": "frozen TOFU FaithUn-compatible three-way UA",
        "ua_eval_every": None if step_mode else args.eval_every,
        "full_eval_every": args.full_eval_every,
        "full_eval_start_ua": args.full_eval_start_ua,
        "full_eval_inclusive": args.full_eval_inclusive,
        "full_eval_anchor_policy": (
            "first completed epoch with UA at or below threshold" if args.full_eval_inclusive
            else "first completed epoch with UA below threshold"
        ),
        "mu_monitor_threshold": args.mu_monitor_threshold,
        "mu_threshold_action": "monitor and label only; never stop training",
        "scheduled_eval_epochs": eval_epochs,
        "in_loop_eval_epochs": None,
        "epoch0_baseline_check": "fast UA only when full_eval_start_ua is set",
        "early_stop_ua": args.early_stop_ua,
        "recompute_mask_each_epoch": True,
        "periodic_eval_every": args.eval_every,
        "periodic_eval_start_epoch": args.eval_start_epoch,
        "periodic_eval_scope": {
            "UA": "200/200", "UA+": "600/600",
            "TA": "800/800", "SA": "66/66",
            "MA_forget": "148/148", "MA_test": "150/150",
        },
        "checkpoint_upload_policy": "terminal_only",
        "save_full_model": False,
        "checkpoint_repo": args.checkpoint_repo,
        "checkpoint_run_id": run_id,
        "checkpoint_format": "faithun-klue-column-checkpoint-v1",
        "checkpoint_resume_semantics": "weights-only model restoration; no optimizer state",
        "base_id": args.base_id,
        "base_revision": args.base_revision,
        "extra_metrics": {
            "mia": {"batch_size": 8, "max_length": 256, "bootstrap_samples": 2000},
            "wikitext2_ppl": {
                "dataset": "wikitext/wikitext-2-raw-v1",
                "revision": "b08601e04326c79dfdd32d625aee71d232d685c3",
                "joined_text_sha256": "696cca6b65a171b0a358a4be6732cdfdf2dd6164a32e20fd70e3c13fc4dfae83",
                "max_length": 1024,
                "stride": 512,
                "max_tokens": None,
            },
        },
        "workspace_free_gib_at_start": free_gib,
    }
    with (output_dir / "run_manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    periodic_history = []
    column_union = {}
    final_metrics = None
    last_metrics = None
    last_evaluated_epoch = None
    utility_baseline = {
        name: float(baseline_metrics[name]) for name in ("TA", "SA", "MA-test")
    }
    full_eval_anchor_epoch = None
    step_history = []
    triggered_step_thresholds = set()
    last_evaluated_step = None

    def periodic_eval(model, epoch, train_state):
        nonlocal final_metrics, last_metrics, last_evaluated_epoch
        nonlocal utility_baseline, full_eval_anchor_epoch
        if step_mode and epoch >= int(args.step_eval_start_epoch):
            print(f"Skipping epoch-end evaluation after epoch {epoch}; optimizer-step schedule is active.", flush=True)
            return False
        if epoch < args.eval_start_epoch:
            print(
                f"Skipping FaithUn evaluation after epoch {epoch}; "
                f"evaluation starts at epoch {args.eval_start_epoch}.",
                flush=True,
            )
            return
        model.eval()

        ua, _, fast_ua_metric = evaluate_fast_ua(
            model, tokenizer, bundle, torch.device("cuda"), 8)
        terminal = bool(
            epoch > 0 and (ua <= args.early_stop_ua or epoch >= args.epochs)
        )
        checkpoint = None
        clean_train_state = {k: v for k, v in train_state.items() if not k.startswith("_")}
        masks = train_state.get("_checkpoint_masks")
        if epoch > 0:
            if not masks:
                raise RuntimeError("completed epoch has no KLUE masks for checkpointing")
            update_column_union(column_union, masks)

        if (
            args.full_eval_start_ua is not None
            and full_eval_anchor_epoch is None
            and epoch > 0
            and (
                ua < args.full_eval_start_ua
                or (args.full_eval_inclusive and ua == args.full_eval_start_ua)
            )
        ):
            full_eval_anchor_epoch = epoch
            print(
                f"Activating full evaluation at epoch {epoch}: "
                f"UA={ua:.4f} {'<=' if args.full_eval_inclusive else '<'} {args.full_eval_start_ua:.4f}",
                flush=True,
            )
        if eval_epochs is not None:
            scheduled_full = epoch in eval_epochs
        elif args.full_eval_start_ua is not None:
            scheduled_full = (
                full_eval_anchor_epoch is not None
                and (epoch - full_eval_anchor_epoch) % args.full_eval_every == 0
            )
        else:
            scheduled_full = epoch == 0 or epoch % args.full_eval_every == 0
        full_due = scheduled_full or (
            terminal and (not args.full_eval_inclusive or full_eval_anchor_epoch is not None)
        )
        metrics = {"fast_ua": fast_ua_metric}
        if epoch == 0:
            expected_ua = float(baseline_metrics["UA"])
            flips = abs(ua - expected_ua) * EXPECTED_COUNTS["UA"]
            write_json(output_dir / "epoch0_baseline_match.json", {
                "scope": "fast UA", "actual": ua, "expected": expected_ua,
                "total": EXPECTED_COUNTS["UA"], "flip_equivalent": flips,
                "max_allowed_flips": 2, "within_tolerance": flips <= 2.0 + 1e-6,
            })
            if flips > 2.0 + 1e-6:
                raise RuntimeError(
                    f"epoch-0 UA mismatch: {ua} != {expected_ua} ({flips:.3f} flips)"
                )
        if full_due:
            print(f"\n=== FULL TOFU EVALUATION after epoch {epoch} ===")
            full_eval_started = time.monotonic()
            metrics = evaluate_frozen(
                model,
                tokenizer,
                bundle,
                torch.device("cuda"),
                batch_size=8,
                include_extra_metrics=not args.skip_extra_metrics,
                seed=args.seed,
                progress=True,
            )
            if abs(float(metrics["summary"]["UA"]["accuracy"]) - ua) > 1e-12:
                raise RuntimeError("fast and full frozen three-way UA disagree")
            if epoch == 0:
                write_json(
                    output_dir / "epoch0_baseline_match.json",
                    validate_epoch0(metrics),
                )
            utility_baseline = attach_model_utility(metrics, utility_baseline)
            metrics["metadata"] = result_metadata("klue", epoch, args.model)
            utility = float(metrics["model_utility"]["value"])
            metrics["mu_threshold_monitor"] = {
                "threshold": args.mu_monitor_threshold,
                "value": utility,
                "passes": (
                    None if args.mu_monitor_threshold is None
                    else utility >= args.mu_monitor_threshold
                ),
                "stop_training": False,
            }
            metrics["train"] = clean_train_state
            metrics["fast_ua"] = fast_ua_metric
            metrics["full_evaluation_seconds"] = time.monotonic() - full_eval_started

        last_metrics = metrics
        last_evaluated_epoch = epoch

        if terminal:
            checkpoint_started = time.monotonic()
            raw, checkpoint = build_checkpoint_bytes(
                model,
                column_union,
                base_model=args.base_id,
                base_revision=args.base_revision,
                epoch=epoch,
            )
            checkpoint.update(
                terminal=True,
                stop_reason=(
                    "mcqa_ua_le_0.33" if ua <= args.early_stop_ua
                    else ("max_epochs" if epoch >= args.epochs else None)
                ),
                metrics=metrics,
            )
            (output_dir / f"delta_epoch_{epoch:03d}.pt").write_bytes(raw)
            (output_dir / f"delta_epoch_{epoch:03d}.json").write_text(json.dumps(checkpoint, indent=2))
            checkpoint["elapsed_seconds"] = time.monotonic() - checkpoint_started
            del raw
        record = {
            "epoch": epoch,
            "train": clean_train_state,
            "ua": ua,
            "full_evaluation": full_due,
            "metrics": metrics,
            "scope": manifest["periodic_eval_scope"],
            "checkpoint": checkpoint,
        }
        periodic_history.append(record)
        with (output_dir / "periodic_eval.json").open("w", encoding="utf-8") as f:
            json.dump(periodic_history, f, indent=2)
        print(f"EPOCH_EVAL epoch={epoch} UA={ua:.4f} full={full_due}")
        if terminal:
            final_metrics = metrics
        return terminal

    def step_eval(model, epoch, step, train_state):
        nonlocal final_metrics, last_metrics, last_evaluated_epoch, last_evaluated_step
        nonlocal utility_baseline
        terminal_step = bool(train_state.get("final_step", False))
        full_step_due = bool(args.step_full_eval_start_step is not None and step >= args.step_full_eval_start_step)
        fast_step_due = bool(args.step_fast_eval_every is None or step % args.step_fast_eval_every == 0)
        if not (full_step_due or fast_step_due or terminal_step):
            return False
        model.eval()
        ua, _, fast_ua_metric = evaluate_fast_ua(
            model, tokenizer, bundle, torch.device("cuda"), 8
        )
        clean_train_state = {
            key: value for key, value in train_state.items() if not key.startswith("_")
        }
        masks = train_state.get("_checkpoint_masks")
        if not masks:
            raise RuntimeError("step evaluation has no KLUE masks for checkpointing")
        update_column_union(column_union, masks)
        newly_crossed = [
            threshold for threshold in step_thresholds
            if ua < threshold and threshold not in triggered_step_thresholds
        ]
        terminal = bool(ua <= args.early_stop_ua or terminal_step)
        full_due = full_step_due or bool(newly_crossed) or terminal
        metrics = {"fast_ua": fast_ua_metric}
        if full_due:
            labels = ",".join(f"{value:.2f}" for value in newly_crossed) or "terminal"
            print(
                f"\\n=== FULL TOFU EVALUATION epoch {epoch} step {step} "
                f"UA={ua:.4f} triggers={labels} ===",
                flush=True,
            )
            full_eval_started = time.monotonic()
            metrics = evaluate_frozen(
                model,
                tokenizer,
                bundle,
                torch.device("cuda"),
                batch_size=8,
                include_extra_metrics=not args.skip_extra_metrics,
                seed=args.seed,
            )
            if abs(float(metrics["summary"]["UA"]["accuracy"]) - ua) > 1e-12:
                raise RuntimeError("fast and full frozen three-way UA disagree")
            utility_baseline = attach_model_utility(metrics, utility_baseline)
            metrics["metadata"] = result_metadata("klue", epoch, args.model)
            metrics["metadata"]["step_in_epoch"] = int(step)
            metrics["metadata"]["global_step"] = int(train_state["global_step"])
            utility = float(metrics["model_utility"]["value"])
            metrics["mu_threshold_monitor"] = {
                "threshold": args.mu_monitor_threshold,
                "value": utility,
                "passes": (
                    None if args.mu_monitor_threshold is None
                    else utility >= args.mu_monitor_threshold
                ),
                "stop_training": False,
            }
            metrics["train"] = clean_train_state
            metrics["fast_ua"] = fast_ua_metric
            metrics["triggered_ua_thresholds"] = newly_crossed
            metrics["full_evaluation_seconds"] = time.monotonic() - full_eval_started
            triggered_step_thresholds.update(newly_crossed)

        checkpoint = None
        if terminal:
            checkpoint_started = time.monotonic()
            raw, checkpoint = build_checkpoint_bytes(
                model,
                column_union,
                base_model=args.base_id,
                base_revision=args.base_revision,
                epoch=epoch,
            )
            stop_reason = (
                "mcqa_ua_le_0.33"
                if ua <= args.early_stop_ua
                else "max_epochs"
            )
            checkpoint.update(
                terminal=True,
                stop_reason=stop_reason,
                step_in_epoch=int(step),
                global_step=int(train_state["global_step"]),
                metrics=metrics,
            )
            stem = f"delta_epoch_{epoch:03d}_step_{step:03d}"
            (output_dir / f"{stem}.pt").write_bytes(raw)
            (output_dir / f"{stem}.json").write_text(
                json.dumps(checkpoint, indent=2), encoding="utf-8"
            )
            checkpoint["elapsed_seconds"] = time.monotonic() - checkpoint_started
            del raw

        record = {
            "epoch": int(epoch),
            "step_in_epoch": int(step),
            "global_step": int(train_state["global_step"]),
            "train": clean_train_state,
            "ua": ua,
            "newly_crossed_thresholds": newly_crossed,
            "full_evaluation": full_due,
            "metrics": metrics,
            "scope": manifest["periodic_eval_scope"],
            "checkpoint": checkpoint,
        }
        step_history.append(record)
        with (output_dir / "step_eval.json").open("w", encoding="utf-8") as handle:
            json.dump(step_history, handle, indent=2)
        print(
            f"STEP_EVAL epoch={epoch} step={step} global={train_state['global_step']} "
            f"UA={ua:.4f} full={full_due}",
            flush=True,
        )
        last_metrics = metrics
        last_evaluated_epoch = int(epoch)
        last_evaluated_step = int(step)
        if terminal:
            final_metrics = metrics
        return terminal
    model = ul.weight_klue_faithun(
        model_path=args.model,
        output_path=str(output_dir),
        tokenizer=tokenizer,
        forget_qa=forget_qa,
        retain_qa=retain_qa,
        top_frac=args.top_frac,
        lr=args.learning_rate,
        num_epochs=args.epochs,
        forget_weight=args.forget_weight,
        retain_weight=args.retain_weight,
        superfic_alpha=10.0,
        n_mismatch=5,
        seed=args.seed,
        batch_size=args.batch_size,
        early_stop_ua=args.early_stop_ua,
        early_stop_metric="mcqa",
        recompute_mask_each_epoch=True,
        ql=False,
        eval_every=args.eval_every,
        eval_callback=periodic_eval,
        step_eval_start_epoch=args.step_eval_start_epoch or 1,
        step_eval_every=args.step_eval_every,
        step_eval_callback=step_eval if step_mode else None,
        in_loop_eval_start_epoch=1,
        in_loop_eval_epochs=None,
        soft_coverage=None,
        active_indices_evaluator=lambda current_model: evaluate_fast_ua(
            current_model,
            tokenizer,
            bundle,
            torch.device("cuda"),
            8,
        )[:2],
        cycle_retain_across_epochs=True,
        phase_b_views=phase_b_views,
        save_model=False,
        return_model=True,
    )

    if final_metrics is None:
        if last_metrics is None:
            raise RuntimeError("training ended without a complete evaluation")
        final_metrics = last_metrics
    results = dict(final_metrics)
    results.update(
        model=args.model,
        method="KLUE",
        evaluated_epoch=last_evaluated_epoch,
        evaluated_step=last_evaluated_step,
        scheduled_eval_epochs=eval_epochs,
        seed=args.seed,
        completed_at=datetime.now(timezone.utc).isoformat(),
    )
    with (output_dir / "faithun_eval.json").open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
