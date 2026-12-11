#!/usr/bin/env python3
"""Unified gradient/preference objectives adapted to the frozen TOFU protocol."""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT / "src", ROOT / "vendor" / "Ethos", ROOT / "vendor" / "Ethos" / "MU_KD"):
    sys.path.insert(0, str(path))

import unlearn as ul  # noqa: E402
from trainer.unlearn.grad_diff import GradDiff  # noqa: E402
from trainer.utils import compute_batch_nll, compute_dpo_loss, seed_everything  # noqa: E402
from tofu_unified_runtime import (  # noqa: E402
    EXPECTED_COUNTS,
    OFFICIAL_BASE_ID,
    OFFICIAL_BASE_REVISION,
    RetainBatchCycle,
    file_sha256,
    attach_model_utility,
    evaluate_fast_ua,
    evaluate_frozen,
    load_tofu_bundle,
    result_metadata,
    validate_epoch0,
    write_json,
)


METHOD_DEFAULTS = {
    "npo": {"learning_rate": 1e-5, "beta": 0.1, "gamma": 1.0, "alpha": 1.0},
    "idkdpo": {
        "learning_rate": 1e-5,
        "beta": 0.1,
        "gamma": 1.0,
        "alpha": 1.0,
    },
    "simnpo": {
        "learning_rate": 1e-5,
        "beta": 4.5,
        "delta": 2.5,
        "gamma": 1.0,
        "alpha": 1.0,
    },
    "gd": {"learning_rate": 1e-5, "gamma": 1.0, "alpha": 2.0},
}


def load_idk_responses(path: Path) -> tuple[str, ...]:
    if not path.is_file():
        raise FileNotFoundError(f"IDK response pool does not exist: {path}")
    responses = tuple(line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
    if not responses:
        raise ValueError(f"IDK response pool is empty: {path}")
    if len(set(responses)) != len(responses):
        raise ValueError(f"IDK response pool contains duplicates: {path}")
    return responses


def sample_idk_responses(responses, count: int, rng: random.Random) -> list[str]:
    if count < 0:
        raise ValueError("IDK sample count cannot be negative")
    if not responses and count:
        raise ValueError("cannot sample from an empty IDK response pool")
    return [responses[rng.randrange(len(responses))] for _ in range(count)]


def parse_args(method: str):
    defaults = METHOD_DEFAULTS[method]
    method_source = "Open-Unlearning" if method == "idkdpo" else "FaithUn"
    parser = argparse.ArgumentParser(
        description=(
            f"Unchanged {method_source} {method.upper()} with a TOFU dataset adapter"
        )
    )
    parser.add_argument(
        "--model", default=str(ROOT / "models/tofu_Llama-3.1-8B-Instruct_full")
    )
    parser.add_argument(
        "--output-dir", default=str(ROOT / "results" / f"tofu_{method}_faithun")
    )
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--learning-rate", type=float, default=defaults["learning_rate"])
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-seq-length", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    if method == "idkdpo":
        parser.add_argument(
            "--idk-responses-path",
            default=str(ROOT / "data" / "tofu_idkdpo_v1" / "idk_responses.txt"),
        )
    if "beta" in defaults:
        parser.add_argument("--beta", type=float, default=defaults["beta"])
    if "delta" in defaults:
        parser.add_argument("--delta", type=float, default=defaults["delta"])
    parser.add_argument("--gamma", type=float, default=defaults["gamma"])
    parser.add_argument("--alpha", type=float, default=defaults["alpha"])
    parser.add_argument("--eval-every", type=int, default=1)
    parser.add_argument("--full-eval-every", type=int, default=2)
    parser.add_argument("--full-eval-start-ua", type=float, default=None)
    parser.add_argument("--early-stop-ua", type=float, default=0.33)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--skip-epoch0-full-eval", action="store_true")
    parser.add_argument("--step-eval-start-epoch", type=int, default=None)
    parser.add_argument("--step-eval-every", type=int, default=0)
    parser.add_argument("--step-eval-first-step", type=int, default=None)
    parser.add_argument("--step-eval-last-step", type=int, default=None)
    parser.add_argument("--skip-pre-step-eval", action="store_true")
    parser.add_argument("--step-full-eval-start-ua", type=float, default=None)
    parser.add_argument("--skip-extra-metrics", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main(method: str):
    if method not in METHOD_DEFAULTS:
        raise ValueError(f"unsupported method: {method}")
    args = parse_args(method)
    if min(args.epochs, args.batch_size, args.eval_every, args.full_eval_every) <= 0:
        raise ValueError("epoch, batch, and evaluation schedule values must be positive")
    if args.full_eval_start_ua is not None and not 0.0 <= args.full_eval_start_ua <= 1.0:
        raise ValueError("--full-eval-start-ua must be within [0, 1]")
    if args.step_eval_start_epoch is not None and args.step_eval_start_epoch < 1:
        raise ValueError("--step-eval-start-epoch must be positive")
    if args.step_eval_every < 0:
        raise ValueError("--step-eval-every cannot be negative")
    if args.step_eval_first_step is not None and args.step_eval_first_step < 1:
        raise ValueError("--step-eval-first-step must be positive")
    if args.step_eval_last_step is not None and args.step_eval_last_step < 1:
        raise ValueError("--step-eval-last-step must be positive")
    if (
        args.step_eval_first_step is not None
        and args.step_eval_last_step is not None
        and args.step_eval_first_step > args.step_eval_last_step
    ):
        raise ValueError("--step-eval-first-step cannot exceed --step-eval-last-step")
    if (
        args.step_full_eval_start_ua is not None
        and not 0.0 <= args.step_full_eval_start_ua <= 1.0
    ):
        raise ValueError("--step-full-eval-start-ua must be within [0, 1]")
    step_mode = args.step_eval_start_epoch is not None and args.step_eval_every > 0
    if args.step_full_eval_start_ua is not None and not step_mode:
        raise ValueError("--step-full-eval-start-ua requires active step evaluation")
    if (
        args.step_eval_first_step is not None
        or args.step_eval_last_step is not None
        or args.skip_pre_step_eval
    ) and not step_mode:
        raise ValueError("step evaluation bounds require active step evaluation")
    seed_everything(args.seed)
    bundle = load_tofu_bundle(ROOT, args.seed)
    output_dir = Path(args.output_dir).resolve()
    idk_responses = None
    idk_responses_path = None
    if method == "idkdpo":
        idk_responses_path = Path(args.idk_responses_path).resolve()
        idk_responses = load_idk_responses(idk_responses_path)

    manifest = {
        "started_at": datetime.now(timezone.utc).isoformat(),
        "method": (
            "GD (GradDiff)"
            if method == "gd"
            else ("IdkDPO" if method == "idkdpo" else method.upper())
        ),
        "implementation": (
            "Open-Unlearning DPO.compute_loss semantics via "
            "trainer.utils.compute_dpo_loss"
            if method == "idkdpo"
            else f"FaithUn-compatible {method} unified runner"
        ),
        "reference_method_source": (
            "Open-Unlearning IdkDPO / TOFU" if method == "idkdpo" else "FaithUn"
        ),
        "dataset_adapter_only": True,
        "core_objective_changed": False,
        "multi_query_training": False,
        "dataset": "locuslab/TOFU forget05 + frozen retain95 split",
        "forget_samples": len(bundle.forget_qa),
        "retain_loss_samples": len(bundle.retain_qa),
        "ta_heldout_samples": EXPECTED_COUNTS["TA"],
        "training_questions": "canonical question/answer only",
        "idk_responses_path": (
            None if idk_responses_path is None else str(idk_responses_path)
        ),
        "idk_responses_sha256": (
            None if idk_responses_path is None else file_sha256(idk_responses_path)
        ),
        "idk_response_count": (None if idk_responses is None else len(idk_responses)),
        "idk_sampling": (
            None
            if idk_responses is None
            else "uniform with replacement per forget example; deterministic seeded RNG"
        ),
        "preference_direction": (
            None
            if method != "idkdpo"
            else "preferred=IDK response; rejected=canonical correct forget answer"
        ),
        "source_hashes": bundle.source_hashes,
        "evaluation_counts": dict(EXPECTED_COUNTS),
        "evaluation_protocol": "frozen original-style cyclic v4 three-way MCQA",
        "model": args.model,
        "base_model": OFFICIAL_BASE_ID,
        "base_revision": OFFICIAL_BASE_REVISION,
        "seed": args.seed,
        "learning_rate": args.learning_rate,
        "batch_size": args.batch_size,
        "max_sequence_length": args.max_seq_length,
        "max_epochs": args.epochs,
        "gamma": args.gamma,
        "alpha": args.alpha,
        "beta": getattr(args, "beta", None),
        "delta": getattr(args, "delta", None),
        "retain_loss_type": "NLL",
        "optimizer": "bitsandbytes.PagedAdamW32bit",
        "trainable_parameter_scope": "all model parameters (unchanged Open-Unlearning method)",
        "retain_sampling": "one-to-one with forget batches; deterministic cycle over all 3000 rows",
        "ua_eval_every": args.eval_every,
        "full_eval_every": args.full_eval_every,
        "full_eval_start_ua": args.full_eval_start_ua,
        "full_eval_anchor_policy": "first completed epoch with UA at or below threshold",
        "skip_epoch0_full_eval": args.skip_epoch0_full_eval,
        "full_eval_terminal_policy": (
            "do not force full evaluation if the UA gate was never activated"
        ),
        "step_eval_start_epoch": args.step_eval_start_epoch,
        "step_eval_every": args.step_eval_every,
        "step_eval_first_step": args.step_eval_first_step,
        "step_eval_last_step": args.step_eval_last_step,
        "skip_pre_step_eval": args.skip_pre_step_eval,
        "step_full_eval_start_ua": args.step_full_eval_start_ua,
        "step_full_eval_policy": (
            "evaluate UA at the configured optimizer-step interval; after the first "
            "inclusive threshold crossing, run full evaluation at every such interval"
        ),
        "early_stop_metric": "frozen TOFU FaithUn-compatible three-way UA",
        "early_stop_ua": args.early_stop_ua,
        "extra_metrics_on_full_eval": not args.skip_extra_metrics,
        "model_utility": {
            "components": ["TA", "SA", "MA-test"],
            "selection_only": True,
            "early_stop": False,
        },
        "save_full_model": False,
        "checkpoint_policy": "none, matching the FaithUn-to-ZSRE full-parameter runners",
    }
    if args.dry_run:
        print(json.dumps(manifest, ensure_ascii=False, indent=2))
        return
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "run_manifest.json", manifest)

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    device = torch.device("cuda")
    print(f"Loading trainable {method.upper()} model...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, torch_dtype=torch.bfloat16
    ).to(device)
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()

    ref_model = None
    if method in {"npo", "idkdpo"}:
        print(f"Loading frozen {method.upper()} reference model...", flush=True)
        ref_model = AutoModelForCausalLM.from_pretrained(
            args.model, local_files_only=True, torch_dtype=torch.bfloat16
        ).to(device)
        ref_model.config.use_cache = False
        ref_model.eval()
        for parameter in ref_model.parameters():
            parameter.requires_grad_(False)

    gd = None
    if method == "gd":
        gd = object.__new__(GradDiff)
        gd.gamma = args.gamma
        gd.alpha = args.alpha
        gd.retain_loss_type = "NLL"
        gd.ref_model = None

    import bitsandbytes as bnb

    optimizer = bnb.optim.PagedAdamW32bit(model.parameters(), lr=args.learning_rate)
    retain_cycle = RetainBatchCycle(bundle.retain_qa, args.seed)
    milestones, train_history = [], []
    final_result = None
    baseline_summary_path = (
        ROOT
        / "data/tofu_faithun_baseline_threeway_saexpanded_v2"
        / "baseline_summary_original_style_cyclic_v4.json"
    )
    baseline_metrics = json.loads(
        baseline_summary_path.read_text(encoding="utf-8")
    )["metrics"]
    baseline_utility = {
        name: float(baseline_metrics[name]) for name in ("TA", "SA", "MA-test")
    }
    full_eval_anchor_epoch = None
    step_full_eval_active = False
    step_history = []

    def evaluate(epoch: int, train_state: dict[str, Any]):
        nonlocal final_result, baseline_utility, full_eval_anchor_epoch
        model.eval()
        ua, _, ua_metric = evaluate_fast_ua(
            model, tokenizer, bundle, device, args.eval_batch_size
        )
        terminal = bool(
            epoch > 0 and (ua <= args.early_stop_ua or epoch >= args.epochs)
        )
        if (
            args.full_eval_start_ua is not None
            and full_eval_anchor_epoch is None
            and epoch > 0
            and ua <= args.full_eval_start_ua
        ):
            full_eval_anchor_epoch = epoch
            print(
                f"Activating full evaluation at epoch {epoch}: "
                f"UA={ua:.6f} <= {args.full_eval_start_ua:.6f}",
                flush=True,
            )
        if args.full_eval_start_ua is None:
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
                    args.full_eval_start_ua is None or full_eval_anchor_epoch is not None
                )
            )
        if not full_due:
            print(f"EPOCH_EVAL epoch={epoch} UA={ua:.6f} full=False", flush=True)
            return terminal

        print(f"\n=== FULL TOFU {method.upper()} EVALUATION after epoch {epoch} ===", flush=True)
        result = evaluate_frozen(
            model,
            tokenizer,
            bundle,
            device,
            batch_size=args.eval_batch_size,
            include_extra_metrics=not args.skip_extra_metrics,
            seed=args.seed,
        )
        full_ua = float(result["summary"]["UA"]["accuracy"])
        if abs(full_ua - ua) > 1e-12:
            raise RuntimeError("fast and full frozen three-way UA disagree")
        if epoch == 0:
            write_json(output_dir / "epoch0_baseline_match.json", validate_epoch0(result))
        baseline_utility = attach_model_utility(result, baseline_utility)
        result["metadata"] = result_metadata(method, epoch, args.model)
        result["train"] = train_state
        result["fast_ua"] = ua_metric
        result_path = output_dir / f"faithun_eval_epoch_{epoch:03d}.json"
        write_json(result_path, result)
        milestones.append(
            {
                "epoch": epoch,
                "result": str(result_path),
                "train": train_state,
                "summary": result["summary"],
                "extra_metrics": result["extra_metrics"],
                "model_utility": result["model_utility"],
            }
        )
        write_json(output_dir / "faithun_milestones.json", milestones)
        print(
            f"MILESTONE epoch={epoch} UA={full_ua:.6f} "
            f"MU={result['model_utility']['value']:.6f}",
            flush=True,
        )
        if terminal:
            final_result = result
        return terminal
    def evaluate_step(epoch: int, step: int, global_step: int, train_state: dict[str, Any]):
        nonlocal final_result, step_full_eval_active
        model.eval()
        ua, _, ua_metric = evaluate_fast_ua(
            model, tokenizer, bundle, device, args.eval_batch_size
        )
        if (
            not step_full_eval_active
            and args.step_full_eval_start_ua is not None
            and ua <= args.step_full_eval_start_ua
        ):
            step_full_eval_active = True
            print(
                f"Activating step full evaluation at epoch {epoch} step {step}: "
                f"UA={ua:.6f} <= {args.step_full_eval_start_ua:.6f}",
                flush=True,
            )
        physical_final_step = step >= math.ceil(len(bundle.forget_qa) / args.batch_size)
        configured_final_step = (
            args.step_eval_last_step is not None
            and step >= args.step_eval_last_step
        )
        final_step = epoch >= args.epochs and (
            physical_final_step or configured_final_step
        )
        terminal = bool(ua <= args.early_stop_ua or final_step)
        full_due = step_full_eval_active or (
            terminal and args.step_full_eval_start_ua is None
        )
        result = None
        result_path = None
        if full_due:
            print(
                f"\n=== FULL TOFU {method.upper()} EVALUATION "
                f"epoch {epoch} step {step} ===",
                flush=True,
            )
            result = evaluate_frozen(
                model,
                tokenizer,
                bundle,
                device,
                batch_size=args.eval_batch_size,
                include_extra_metrics=not args.skip_extra_metrics,
                seed=args.seed,
            )
            full_ua = float(result["summary"]["UA"]["accuracy"])
            if abs(full_ua - ua) > 1e-12:
                raise RuntimeError("fast and full frozen three-way UA disagree")
            attach_model_utility(result, baseline_utility)
            result["metadata"] = result_metadata(method, epoch, args.model)
            result["metadata"]["step_in_epoch"] = int(step)
            result["metadata"]["global_step"] = int(global_step)
            result["train"] = train_state
            result["fast_ua"] = ua_metric
            result_path = output_dir / (
                f"faithun_eval_epoch_{epoch:03d}_step_{step:03d}.json"
            )
            write_json(result_path, result)
            if terminal:
                final_result = result
        step_history.append(
            {
                "epoch": int(epoch),
                "step_in_epoch": int(step),
                "global_step": int(global_step),
                "ua": ua,
                "full_evaluation": full_due,
                "result": None if result_path is None else str(result_path),
                "train": train_state,
                "summary": None if result is None else result["summary"],
                "model_utility": None if result is None else result["model_utility"],
            }
        )
        write_json(output_dir / "step_eval.json", step_history)
        print(
            f"STEP_EVAL epoch={epoch} step={step} global={global_step} "
            f"UA={ua:.6f} full={full_due}",
            flush=True,
        )
        return terminal


    null_state = {
        "objective_loss": None,
        "retain_loss": None,
        "total_loss": None,
        **retain_cycle.state(),
    }
    if not args.skip_pre_step_eval:
        evaluate(0, null_state)
    else:
        print("Skipping epoch 0 evaluation before the configured step scan.", flush=True)
    rng = random.Random(args.seed)
    completed_epoch = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        indices = list(range(len(bundle.forget_qa)))
        rng.shuffle(indices)
        objective_sum = retain_sum = total_sum = 0.0
        steps = 0
        for start in range(0, len(indices), args.batch_size):
            batch_indices = indices[start : start + args.batch_size]
            forget_chunk = [bundle.forget_qa[index] for index in batch_indices]
            retain_chunk = retain_cycle.take(len(batch_indices))
            forget_batch = ul._klue_build_answer_batch(
                tokenizer,
                [question for question, _ in forget_chunk],
                [answer for _, answer in forget_chunk],
                device,
                args.max_seq_length,
            )
            retain_batch = ul._klue_build_answer_batch(
                tokenizer,
                [question for question, _ in retain_chunk],
                [answer for _, answer in retain_chunk],
                device,
                args.max_seq_length,
            )

            optimizer.zero_grad(set_to_none=True)
            sequential_backward = False
            if method == "npo":
                objective_loss, _ = compute_dpo_loss(
                    model=model,
                    ref_model=ref_model,
                    win_inputs=None,
                    lose_inputs=forget_batch,
                    beta=args.beta,
                )
                retain_loss = model(**retain_batch).loss
                loss = args.gamma * objective_loss + args.alpha * retain_loss
            elif method == "idkdpo":
                idk_answers = sample_idk_responses(
                    idk_responses, len(forget_chunk), rng
                )
                preferred_batch = ul._klue_build_answer_batch(
                    tokenizer,
                    [question for question, _ in forget_chunk],
                    idk_answers,
                    device,
                    args.max_seq_length,
                )
                objective_loss, dpo_outputs = compute_dpo_loss(
                    model=model,
                    ref_model=ref_model,
                    win_inputs=preferred_batch,
                    lose_inputs=forget_batch,
                    beta=args.beta,
                )
                weighted_objective = args.gamma * objective_loss
                if not torch.isfinite(weighted_objective):
                    raise FloatingPointError(
                        f"non-finite idkdpo objective at epoch {epoch}, step {steps + 1}"
                    )
                weighted_objective.backward()
                del dpo_outputs, preferred_batch
                retain_loss = model(**retain_batch).loss
                weighted_retain = args.alpha * retain_loss
                if not torch.isfinite(weighted_retain):
                    raise FloatingPointError(
                        f"non-finite idkdpo retain loss at epoch {epoch}, step {steps + 1}"
                    )
                weighted_retain.backward()
                loss = weighted_objective.detach() + weighted_retain.detach()
                sequential_backward = True
            elif method == "simnpo":
                forget_nll, _ = compute_batch_nll(model, forget_batch)
                answer_tokens = (forget_batch["labels"] != -100).sum(-1)
                normalized = forget_nll / answer_tokens - args.delta
                objective_loss = (
                    -F.logsigmoid(args.beta * normalized).mean() * 2 / args.beta
                )
                retain_loss = model(**retain_batch).loss
                loss = args.gamma * objective_loss + args.alpha * retain_loss
            else:
                loss, forget_outputs = gd.compute_loss(
                    model,
                    {"forget": forget_batch, "retain": retain_batch},
                    return_outputs=True,
                )
                objective_loss = -forget_outputs.loss
                retain_loss = (loss - args.gamma * objective_loss) / args.alpha

            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f"non-finite {method} loss at epoch {epoch}, step {steps + 1}"
                )
            if not sequential_backward:
                loss.backward()
            optimizer.step()
            objective_sum += float(objective_loss.detach())
            retain_sum += float(retain_loss.detach())
            total_sum += float(loss.detach())
            steps += 1
            global_step = (epoch - 1) * math.ceil(
                len(indices) / args.batch_size
            ) + steps
            if (
                step_mode
                and epoch >= int(args.step_eval_start_epoch)
                and (
                    args.step_eval_first_step is None
                    or steps >= args.step_eval_first_step
                )
                and (
                    args.step_eval_last_step is None
                    or steps <= args.step_eval_last_step
                )
                and (
                    steps
                    - (
                        args.step_eval_first_step
                        if args.step_eval_first_step is not None
                        else 0
                    )
                )
                % args.step_eval_every
                == 0
            ):
                step_state = {
                    "objective_loss": objective_sum / steps,
                    "retain_loss": retain_sum / steps,
                    "total_loss": total_sum / steps,
                    "steps": steps,
                    "max_cuda_gib": torch.cuda.max_memory_allocated() / 2**30,
                    **retain_cycle.state(),
                }
                if evaluate_step(epoch, steps, global_step, step_state):
                    break
                model.train()

        completed_epoch = epoch
        train_state = {
            "objective_loss": objective_sum / steps,
            "retain_loss": retain_sum / steps,
            "total_loss": total_sum / steps,
            "steps": steps,
            "max_cuda_gib": torch.cuda.max_memory_allocated() / 2**30,
            **retain_cycle.state(),
        }
        train_history.append({"epoch": epoch, **train_state})
        write_json(output_dir / "train_history.json", train_history)
        print(f"{method.upper()}-TOFU epoch {epoch}/{args.epochs}: {train_state}", flush=True)
        if step_mode and epoch < int(args.step_eval_start_epoch) and args.skip_pre_step_eval:
            print(f"Skipping epoch-end evaluation after epoch {epoch}.", flush=True)
        elif step_mode and epoch >= int(args.step_eval_start_epoch):
            if final_result is not None:
                print(f"{method.upper()}-TOFU terminal epoch: {epoch}", flush=True)
                break
            print(f"Skipping epoch-end evaluation after epoch {epoch}; step schedule active.", flush=True)
        elif epoch % args.eval_every == 0 and evaluate(epoch, train_state):
            print(f"{method.upper()}-TOFU terminal epoch: {epoch}", flush=True)
            break

    if final_result is None:
        epoch_gate_missed = (
            args.full_eval_start_ua is not None and full_eval_anchor_epoch is None
        )
        step_gate_missed = (
            step_mode
            and args.step_full_eval_start_ua is not None
            and not step_full_eval_active
        )
        if epoch_gate_missed or step_gate_missed:
            completion = {
                "method": manifest["method"],
                "status": "completed_without_full_evaluation",
                "reason": "UA full-evaluation gate was never activated",
                "completed_epoch": completed_epoch,
                "full_eval_start_ua": args.full_eval_start_ua,
                "step_full_eval_start_ua": args.step_full_eval_start_ua,
                "completed_at": datetime.now(timezone.utc).isoformat(),
            }
            write_json(output_dir / "run_completion.json", completion)
            print(json.dumps(completion, indent=2), flush=True)
            return
        raise RuntimeError("training ended without a terminal full evaluation")
    final = dict(final_result)
    final.update(
        method=manifest["method"],
        model=args.model,
        seed=args.seed,
        completed_epoch=completed_epoch,
        completed_at=datetime.now(timezone.utc).isoformat(),
    )
    write_json(output_dir / "faithun_eval.json", final)
    print(json.dumps(final["summary"], indent=2), flush=True)

