#!/usr/bin/env python3
"""Run the FaithUn RMU loss on TOFU with the frozen unified evaluator."""

import argparse
import os
import json
import random
import sys
from time import perf_counter
from datetime import datetime, timezone
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
ETHOS = ROOT / "vendor" / "Ethos"
MU_KD = ETHOS / "MU_KD"
for path in (SRC, ETHOS, MU_KD):
    sys.path.insert(0, str(path))

import unlearn as ul  # noqa: E402
from trainer.unlearn.rmu import RMU  # noqa: E402
from trainer.utils import seed_everything  # noqa: E402
from tofu_phase_b import DEFAULT_VIEWS, encoded_routes, load_phase_b
from forget_attack_adapters import add_attack_args, terminal_attacks, tofu_data
from tofu_unified_runtime import (  # noqa: E402
    METRIC_NAMES,
    OFFICIAL_BASE_ID,
    OFFICIAL_BASE_REVISION,
    RetainBatchCycle,
    attach_model_utility,
    baseline_summary_path,
    evaluate_fast_ua,
    evaluate_frozen,
    load_forget01_bundle,
    load_forget10_bundle,
    load_tofu_bundle,
    result_metadata,
    validate_epoch0,
    write_json,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model", default=str(ROOT / "models" / "tofu_Llama-3.1-8B-Instruct_full")
    )
    parser.add_argument("--output-dir")
    parser.add_argument("--forget-split", choices=("forget01", "forget05", "forget10"), default="forget05")
    parser.add_argument("--phase-b", choices=("canonical", "multi"), default="canonical")
    parser.add_argument("--views", type=Path, default=DEFAULT_VIEWS)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-seq-length", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--module-layer", type=int, default=10)
    parser.add_argument("--train-layer-start", type=int, default=8)
    parser.add_argument("--train-layer-end", type=int, default=10)
    parser.add_argument("--steering-coeff", type=float, default=1.0)
    parser.add_argument("--gamma", type=float, help="defaults to 1 for forget05 and 2 for forget01/forget10")
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--eval-every", type=int, default=1)
    parser.add_argument("--eval-start-epoch", type=int, default=0)
    parser.add_argument("--full-eval-every", type=int, default=2)
    parser.add_argument("--full-eval-start-epoch", type=int, default=1)
    parser.add_argument("--monitor-min-mu", type=float, default=0.85)
    parser.add_argument("--early-stop-ua", type=float, default=0.33)
    parser.add_argument("--full-eval-start-ua", type=float, default=None)
    parser.add_argument("--full-eval-strict-threshold", action="store_true")
    parser.add_argument("--defer-next-full-eval-ua", type=float, default=None)
    parser.add_argument("--defer-next-full-eval-min-mu", type=float, default=0.90)
    parser.add_argument("--eval-batch-size", type=int, default=4)
    parser.add_argument("--skip-epoch0-full-eval", action="store_true")
    parser.add_argument("--min-workspace-free-gib", type=float, default=1.0)
    parser.add_argument("--run-id", default=None)

    parser.add_argument("--base-id", default=OFFICIAL_BASE_ID)
    parser.add_argument("--base-revision", default=OFFICIAL_BASE_REVISION)
    parser.add_argument("--skip-extra-metrics", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    add_attack_args(parser)
    return parser.parse_args()

def get_decoder_layers(model):
    if not hasattr(model, "model") or not hasattr(model.model, "layers"):
        raise ValueError("RMU runner expects a Llama-style model.model.layers stack")
    return model.model.layers


def main():
    args = parse_args()
    if args.gamma is None:
        args.gamma = 1.0 if args.forget_split == "forget05" else 2.0
    seed_everything(args.seed)
    if min(args.epochs, args.batch_size, args.eval_every, args.full_eval_every) <= 0:
        raise ValueError("epoch, batch, and evaluation schedule values must be positive")
    if min(args.eval_start_epoch, args.full_eval_start_epoch) < 0:
        raise ValueError("evaluation start epochs must be non-negative")
    if (
        args.full_eval_start_ua is not None
        and not 0.0 <= args.full_eval_start_ua <= 1.0
    ):
        raise ValueError("--full-eval-start-ua must be within [0, 1]")
    if (
        args.defer_next_full_eval_ua is not None
        and not 0.0 <= args.defer_next_full_eval_ua <= 1.0
    ):
        raise ValueError("--defer-next-full-eval-ua must be within [0, 1]")
    if not 0.0 <= args.monitor_min_mu <= 1.0:
        raise ValueError("--monitor-min-mu must be within [0, 1]")
    if not 0.0 <= args.defer_next_full_eval_min_mu <= 1.0:
        raise ValueError("--defer-next-full-eval-min-mu must be within [0, 1]")
    if (
        args.defer_next_full_eval_ua is not None
        and args.full_eval_start_ua is None
    ):
        raise ValueError("--defer-next-full-eval-ua requires --full-eval-start-ua")
    if (
        args.defer_next_full_eval_ua is not None
        and args.defer_next_full_eval_ua >= args.full_eval_start_ua
    ):
        raise ValueError("deferred full-evaluation UA must be below the initial UA gate")
    run_id = args.run_id or f"tofu_rmu_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    default_output = {
        "forget01": ROOT / "results/tofu_rmu_forget01_faithun",
        "forget05": ROOT / "results/tofu_rmu_faithun",
        "forget10": ROOT / "results/tofu_rmu_forget10_faithun",
    }
    output_dir = Path(args.output_dir or default_output[args.forget_split]).resolve()
    load_bundle, retain_split = {
        "forget01": (load_forget01_bundle, "retain99"),
        "forget05": (load_tofu_bundle, "retain95"),
        "forget10": (load_forget10_bundle, "retain90"),
    }[args.forget_split]
    bundle = load_bundle(ROOT, args.seed)
    if args.phase_b == "multi" and args.forget_split != "forget05":
        raise ValueError("The reviewed multi-view pack currently covers forget05 only")
    views, view_audit = load_phase_b(bundle, args.views) if args.phase_b == "multi" else (None, None)
    dataset = f"locuslab/TOFU:{args.forget_split}+{retain_split}"
    counts = {name: len(bundle.records[name]) for name in METRIC_NAMES}
    if args.dry_run:
        print(json.dumps({
            "method": "RMU",
            "dataset": dataset,
            "forget": len(bundle.forget_qa),
            "retain_loss": len(bundle.retain_qa),
            "ta_heldout": counts["TA"],
            "evaluation_counts": counts,
            "multi_query_training": views is not None,
            "phase_b_view_audit": view_audit,
            "activation_normalization": "per-sequence supervised token mean",
            "evaluation_protocol": "frozen original-style cyclic v4 three-way MCQA",
            "max_epochs": args.epochs,
            "learning_rate": args.learning_rate,
            "module_layer": args.module_layer,
            "trainable_layers": [args.train_layer_start, args.train_layer_end],
            "steering_coeff": args.steering_coeff,
            "gamma": args.gamma,
            "alpha": args.alpha,
            "ua_eval_every": args.eval_every,
            "ua_eval_start_epoch": args.eval_start_epoch,
            "full_eval_start_epoch": args.full_eval_start_epoch,
            "full_eval_start_ua": args.full_eval_start_ua,
            "full_eval_strict_threshold": args.full_eval_strict_threshold,
            "full_eval_every": args.full_eval_every,
            "defer_next_full_eval_ua": args.defer_next_full_eval_ua,
            "defer_next_full_eval_min_mu": args.defer_next_full_eval_min_mu,
            "skip_epoch0_full_eval": args.skip_epoch0_full_eval,
            "eval_batch_size": args.eval_batch_size,
            "early_stop_ua": args.early_stop_ua,
            "monitor_min_mu": args.monitor_min_mu,
            "extra_metrics_on_full_eval": not args.skip_extra_metrics,
        }, indent=2))
        return
    fs = os.statvfs(ROOT)
    free_gib = fs.f_bavail * fs.f_frsize / 2**30
    if free_gib < args.min_workspace_free_gib:
        raise RuntimeError(f"workspace free space {free_gib:.2f} GiB is below safety floor")

    forget_qa = list(bundle.forget_qa)
    retain_qa = list(bundle.retain_qa)
    output_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    manifest = {
        "started_at": datetime.now(timezone.utc).isoformat(),
        "method": "RMU",
        "implementation": "src/trainer/unlearn/rmu.py::forward_with_cache + compute_activation_loss",
        "dataset": dataset,
        "dataset_adapter_only": True,
        "multi_query_training": views is not None,
        "phase_b_view_audit": view_audit,
        "activation_normalization": "per-sequence supervised token mean",
        "training_questions": "all approved views per fact" if views else "canonical question/answer only",
        "source_hashes": bundle.source_hashes,
        "evaluation_protocol": "frozen original-style cyclic v4 three-way MCQA",
        "evaluation_counts": counts,
        "model": args.model,
        "forget_samples": len(forget_qa),
        "retain_samples": len(retain_qa),
        "seed": args.seed,
        "module_layer": args.module_layer,
        "trainable_layers": f"{args.train_layer_start}-{args.train_layer_end}",
        "steering_coeff": args.steering_coeff,
        "gamma": args.gamma,
        "alpha": args.alpha,
        "retain_loss_type": "EMBED_DIFF",
        "learning_rate": args.learning_rate,
        "batch_size": args.batch_size,
        "max_seq_length": args.max_seq_length,
        "max_epochs": args.epochs,
        "optimizer": "bitsandbytes.PagedAdamW32bit",
        "ua_eval_every": args.eval_every,
        "ua_eval_start_epoch": args.eval_start_epoch,
        "full_eval_every": args.full_eval_every,
        "full_eval_start_epoch": args.full_eval_start_epoch,
        "full_eval_start_ua": args.full_eval_start_ua,
        "full_eval_strict_threshold": args.full_eval_strict_threshold,
        "full_eval_anchor_policy": (
            "first eligible completed epoch with UA below threshold"
            if args.full_eval_strict_threshold
            else "first eligible completed epoch with UA at or below threshold"
        ),
        "defer_next_full_eval_ua": args.defer_next_full_eval_ua,
        "defer_next_full_eval_min_mu": args.defer_next_full_eval_min_mu,
        "deferred_full_eval_policy": (
            "if the first full evaluation is above the deferred UA gate and MU meets "
            "the configured floor, suppress scheduled full evaluations until UA crosses "
            "the deferred gate"
            if args.defer_next_full_eval_ua is not None else None
        ),
        "skip_epoch0_full_eval": args.skip_epoch0_full_eval,
        "full_eval_terminal_policy": (
            "do not force full evaluation if the UA gate was never activated"
        ),
        "eval_batch_size": args.eval_batch_size,
        "early_stop_metric": "frozen TOFU FaithUn-compatible three-way UA",
        "early_stop_ua": args.early_stop_ua,
        "periodic_eval_scope": {
            **{name.replace("-", "_"): f"{count}/{count}" for name, count in counts.items()},
            "MIA": "full when enabled", "WikiText-2 PPL": "full when enabled",
            "extra_metrics_enabled": not args.skip_extra_metrics,
        },
        "model_utility": {
            "name": "baseline_normalized_capped_geometric_mean",
            "components": ["TA_faithun", "SA_faithun", "MA_test_faithun"],
            "formula": "prod(min(metric / epoch0_metric, 1.0)) ** (1/3)",
            "monitor_threshold": args.monitor_min_mu,
            "selection_only": True,
            "early_stop": False,
        },
        "save_full_model": False,
        "checkpoint_format": "faithun-rmu-trainable-parameter-delta-v1",
        "checkpoint_upload_policy": "terminal_only",
        "base_id": args.base_id,
        "base_revision": args.base_revision,
        "trainable_parameter_scope": f"model.layers.{args.train_layer_start}-{args.train_layer_end}.mlp.down_proj.weight; RMU loss unchanged",
    }
    (output_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    device = torch.device("cuda")
    print("Loading trainable model...")
    model = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, torch_dtype=torch.bfloat16,
    ).to(device)
    model.config.use_cache = False
    print("Loading frozen RMU reference model...", flush=True)
    ref_model = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, torch_dtype=torch.bfloat16,
    ).to(device)
    ref_model.config.use_cache = False
    ref_model.eval()
    for parameter in ref_model.parameters():
        parameter.requires_grad_(False)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    layers = get_decoder_layers(model)
    ref_layers = get_decoder_layers(ref_model)
    if not (0 <= args.module_layer < len(layers)):
        raise ValueError(f"module-layer {args.module_layer} outside [0, {len(layers) - 1}]")
    if not (0 <= args.train_layer_start <= args.train_layer_end < len(layers)):
        raise ValueError("trainable layer range is outside the model")
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    named_parameters = dict(model.named_parameters())
    trainable_names = [
        f"model.layers.{layer}.mlp.down_proj.weight"
        for layer in range(args.train_layer_start, args.train_layer_end + 1)
    ]
    missing = [name for name in trainable_names if name not in named_parameters]
    if missing:
        raise ValueError(f"RMU trainable parameters not found: {missing}")
    trainable_parameters = []
    for name in trainable_names:
        named_parameters[name].requires_grad_(True)
        trainable_parameters.append(named_parameters[name])
    base_state = {name: named_parameters[name].detach().cpu().clone() for name in trainable_names}
    print(
        f"RMU module=layer{args.module_layer} train_layers={args.train_layer_start}-{args.train_layer_end} "
        f"trainable={sum(parameter.numel() for parameter in trainable_parameters):,} "
        f"steering_coeff={args.steering_coeff}", flush=True
    )

    import bitsandbytes as bnb
    # Match FaithUn RMU exactly: seeded CPU vector, moved at loss time.
    random_vector = torch.rand(1, 1, model.config.hidden_size)
    control_vec = (
        random_vector / torch.norm(random_vector) * args.steering_coeff
    )
    trainable_parameters = [named_parameters[name] for name in trainable_names]
    optimizer = bnb.optim.PagedAdamW32bit(trainable_parameters, lr=args.learning_rate)
    history = []
    final_metrics = None
    baseline_metrics = json.loads(
        baseline_summary_path(ROOT, args.forget_split).read_text(encoding="utf-8")
    )["metrics"]
    utility_baseline = {
        name: float(baseline_metrics[name]) for name in ("TA", "SA", "MA-test")
    }
    full_eval_anchor_epoch = None
    deferred_full_eval_pending = False
    deferred_full_eval_completed = False
    retain_cycle = RetainBatchCycle(bundle.retain_qa, args.seed)

    def evaluate(epoch, train_state):
        nonlocal final_metrics, utility_baseline, full_eval_anchor_epoch
        nonlocal deferred_full_eval_pending, deferred_full_eval_completed
        model.eval()
        ua, _, ua_metric = evaluate_fast_ua(
            model, tokenizer, bundle, device, args.eval_batch_size
        )
        terminal = bool(
            epoch >= args.full_eval_start_epoch
            and (ua <= args.early_stop_ua or epoch >= args.epochs)
        )
        gate_crossed = (
            ua < args.full_eval_start_ua
            if args.full_eval_strict_threshold else ua <= args.full_eval_start_ua
        ) if args.full_eval_start_ua is not None else False
        if (
            args.full_eval_start_ua is not None
            and full_eval_anchor_epoch is None
            and epoch >= args.full_eval_start_epoch
            and gate_crossed
            and not deferred_full_eval_pending
            and not deferred_full_eval_completed
        ):
            full_eval_anchor_epoch = epoch
            print(
                f"Activating full evaluation at epoch {epoch}: "
                f"UA={ua:.6f} {'<' if args.full_eval_strict_threshold else '<='} "
                f"{args.full_eval_start_ua:.6f}",
                flush=True,
            )
        deferred_gate_crossed = (
            deferred_full_eval_pending
            and epoch >= args.full_eval_start_epoch
            and (
                ua < args.defer_next_full_eval_ua
                if args.full_eval_strict_threshold
                else ua <= args.defer_next_full_eval_ua
            )
        )
        if deferred_full_eval_pending:
            scheduled_full = deferred_gate_crossed
        elif deferred_full_eval_completed:
            scheduled_full = False
        elif args.full_eval_start_ua is None:
            scheduled_full = epoch % args.full_eval_every == 0
        else:
            scheduled_full = (
                full_eval_anchor_epoch is not None
                and (epoch - full_eval_anchor_epoch) % args.full_eval_every == 0
            )
        if epoch == 0:
            full_due = not args.skip_epoch0_full_eval
        else:
            full_due = scheduled_full or (
                terminal
                and (
                    args.full_eval_start_ua is None
                    or full_eval_anchor_epoch is not None
                    or deferred_full_eval_pending
                    or deferred_full_eval_completed
                )
            )
        metrics = {"fast_ua": ua_metric}
        if full_due:
            print(f"\n=== FULL TOFU RMU EVALUATION after epoch {epoch} ===", flush=True)
            full_start = perf_counter()
            metrics = evaluate_frozen(
                model,
                tokenizer,
                bundle,
                device,
                batch_size=args.eval_batch_size,
                include_extra_metrics=not args.skip_extra_metrics,
                seed=args.seed,
                progress=True,
            )
            full_seconds = perf_counter() - full_start
            if abs(float(metrics["summary"]["UA"]["accuracy"]) - ua) > 1e-12:
                raise RuntimeError("fast and full frozen three-way UA disagree")
            if epoch == 0:
                write_json(
                    output_dir / "epoch0_baseline_match.json",
                    validate_epoch0(metrics, ROOT, args.forget_split),
                )
            utility_baseline = attach_model_utility(metrics, utility_baseline)
            mu = float(metrics["model_utility"]["value"])
            mu_pass = mu >= args.monitor_min_mu
            metrics["model_utility"].update(
                monitor_threshold=args.monitor_min_mu,
                meets_monitor_threshold=mu_pass,
            )
            metrics["full_evaluation_seconds"] = full_seconds
            print(
                f"FULL_EVAL epoch={epoch} UA={ua:.4%} MU={mu:.4%} "
                f"MU>={args.monitor_min_mu:.2%}: {mu_pass} duration={full_seconds:.1f}s",
                flush=True,
            )
            if deferred_gate_crossed:
                deferred_full_eval_pending = False
                deferred_full_eval_completed = True
                full_eval_anchor_epoch = epoch
                print(
                    f"Completed deferred full evaluation at epoch {epoch}: UA={ua:.6f}",
                    flush=True,
                )
            elif (
                args.defer_next_full_eval_ua is not None
                and not deferred_full_eval_completed
                and (
                    ua < args.defer_next_full_eval_ua
                    if args.full_eval_strict_threshold
                    else ua <= args.defer_next_full_eval_ua
                )
            ):
                deferred_full_eval_completed = True
                full_eval_anchor_epoch = epoch
                print(
                    f"Initial full evaluation also crossed the deferred UA gate at "
                    f"epoch {epoch}: UA={ua:.6f}",
                    flush=True,
                )
            elif (
                args.defer_next_full_eval_ua is not None
                and not deferred_full_eval_completed
                and ua > args.defer_next_full_eval_ua
                and float(metrics["model_utility"]["value"])
                    >= args.defer_next_full_eval_min_mu
            ):
                deferred_full_eval_pending = True
                full_eval_anchor_epoch = None
                print(
                    f"Deferring next full evaluation until UA "
                    f"{'<' if args.full_eval_strict_threshold else '<='} "
                    f"{args.defer_next_full_eval_ua:.6f}: current UA={ua:.6f}, "
                    f"MU={float(metrics['model_utility']['value']):.6f}",
                    flush=True,
                )
            metrics["metadata"] = result_metadata("rmu", epoch, args.model)
            metrics["train"] = train_state
            metrics["fast_ua"] = ua_metric
        checkpoint = None
        if terminal:
            delta = {
                name: (
                    named_parameters[name].detach().float().cpu()
                    - base_state[name].float()
                ).to(torch.bfloat16)
                for name in trainable_names
            }
            payload = {
                "format": "faithun-rmu-trainable-parameter-delta-v1",
                "base_model": args.base_id,
                "base_revision": args.base_revision,
                "epoch": int(epoch),
                "trainable_parameters": trainable_names,
                "delta": delta,
            }
            delta_path = output_dir / f"delta_epoch_{epoch:03d}.pt"
            torch.save(payload, delta_path)
            checkpoint = {
                "path": str(delta_path),
                "format": payload["format"],
                "epoch": int(epoch),
                "trainable_parameter_count": len(trainable_names),
            }
        record = {
            "epoch": epoch,
            "train": train_state,
            "ua": ua,
            "full_evaluation": full_due,
            "metrics": metrics,
            "scope": manifest["periodic_eval_scope"],
            "checkpoint": checkpoint,
        }
        history.append(record)
        write_json(output_dir / "periodic_eval.json", history)
        print(f"EPOCH_EVAL epoch={epoch} UA={ua:.4f} full={full_due}", flush=True)
        if terminal and full_due:
            final_metrics = metrics
        return terminal


    if args.eval_start_epoch == 0:
        evaluate(0, {"forget_loss": None, "retain_loss": None, "total_loss": None})
    else:
        print(
            f"Skipping all model evaluation before epoch {args.eval_start_epoch}",
            flush=True,
        )
    rng = random.Random(args.seed)
    completed_epoch = 0
    model_module = layers[args.module_layer]
    ref_module = ref_layers[args.module_layer]
    for epoch in range(1, args.epochs + 1):
        model.train()
        ref_model.eval()
        indices = list(range(len(forget_qa)))
        rng.shuffle(indices)
        forget_sum = retain_sum = total_sum = 0.0
        steps = 0
        for start in range(0, len(indices), args.batch_size):
            batch_idx = indices[start:start + args.batch_size]
            f_chunk = [forget_qa[i] for i in batch_idx]
            r_chunk = retain_cycle.take(len(batch_idx))
            groups = [views[i] for i in batch_idx] if views else [f_chunk]
            batches = encoded_routes(groups, tokenizer, device, args.max_seq_length,
                                     ul._klue_build_answer_batch)
            optimizer.zero_grad(set_to_none=True)
            forget_loss = 0.
            for f_batch in batches:
                activations, _ = RMU.forward_with_cache(
                    None, model, f_batch, model_module, no_grad=False
                )
                target = control_vec.to(dtype=activations.dtype, device=activations.device).expand_as(activations)
                fact_loss = RMU.compute_activation_loss(None, activations, target, f_batch["labels"] != -100)
                if not torch.isfinite(fact_loss):
                    raise FloatingPointError(f"Non-finite RMU forget loss at epoch {epoch}, step {steps + 1}")
                (args.gamma * fact_loss / len(groups)).backward()
                forget_loss = forget_loss + fact_loss.detach() / len(groups)
                del activations, target, fact_loss, _
            r_batch = ul._klue_build_answer_batch(
                tokenizer, [q for q, _ in r_chunk], [a for _, a in r_chunk],
                device, args.max_seq_length,
            )
            model_retain_activations, _ = RMU.forward_with_cache(
                None, model, r_batch, model_module, no_grad=False
            )
            ref_retain_activations, _ = RMU.forward_with_cache(
                None, ref_model, r_batch, ref_module, no_grad=True
            )
            retain_mask = r_batch["labels"] != -100
            retain_loss = RMU.compute_activation_loss(
                None,
                model_retain_activations,
                ref_retain_activations.to(model_retain_activations.device),
                retain_mask,
            )
            loss = args.gamma * forget_loss + args.alpha * retain_loss
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at epoch {epoch}, step {steps + 1}")
            (args.alpha * retain_loss).backward()
            optimizer.step()
            if epoch == 1 and steps == 0:
                print("RMU epoch 1: first optimizer step completed", flush=True)
            forget_sum += float(forget_loss.detach())
            retain_sum += float(retain_loss.detach())
            total_sum += float(loss.detach())
            steps += 1
        completed_epoch = epoch
        state = {
            "forget_loss": forget_sum / steps, "retain_loss": retain_sum / steps,
            "total_loss": total_sum / steps, "steps": steps,
            "max_cuda_gib": torch.cuda.max_memory_allocated() / 2**30,
            **retain_cycle.state(),
        }
        print(f"RMU-FaithUn epoch {epoch}/{args.epochs}: {state}", flush=True)
        if epoch >= args.eval_start_epoch and epoch % args.eval_every == 0:
            terminal = evaluate(epoch, state)
            if terminal:
                print(
                    f"RMU-FaithUn terminal epoch: {epoch}", flush=True
                )
                break

    if final_metrics is None:
        if args.full_eval_start_ua is not None and full_eval_anchor_epoch is None:
            completion = {
                "method": "RMU",
                "status": "completed_without_full_evaluation",
                "reason": "UA full-evaluation gate was never activated",
                "completed_epoch": completed_epoch,
                "full_eval_start_ua": args.full_eval_start_ua,
                "completed_at": datetime.now(timezone.utc).isoformat(),
            }
            write_json(output_dir / "run_completion.json", completion)
            print(json.dumps(completion, indent=2), flush=True)
            return
        raise RuntimeError("training ended without a terminal full evaluation")
    final = dict(final_metrics)
    final.update(method="RMU", model=args.model, seed=args.seed,
                 completed_epoch=completed_epoch,
                 completed_at=datetime.now(timezone.utc).isoformat())
    (output_dir / "faithun_eval.json").write_text(json.dumps(final, indent=2), encoding="utf-8")
    if args.attacks:
        training = [q for routes in views or () for q, _ in routes]
        data = tofu_data(bundle.records, bundle.retain_qa, args.forget_split, training, args.eval_batch_size)
        terminal_attacks(args, model, tokenizer, data, output_dir, original=ref_model)
    print(json.dumps(final, indent=2), flush=True)


if __name__ == "__main__":
    main()
