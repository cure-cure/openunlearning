#!/usr/bin/env python3
"""Run the unchanged FaithUn RMU algorithm on the frozen ZSRE adapter."""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
PERMU = ROOT / "PERMU-main"
SRC = ROOT / "src"
ETHOS = ROOT / "vendor" / "Ethos"
MU_KD = ETHOS / "MU_KD"
for path in (SRC, ETHOS, MU_KD):
    sys.path.insert(0, str(path))

import unlearn as ul  # noqa: E402
from trainer.unlearn.rmu import RMU  # noqa: E402
from trainer.utils import seed_everything  # noqa: E402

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
        description="FaithUn RMU with only the dataset/evaluator adapted to ZSRE"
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
            / "faithun_v3_strict_sa58_rmu_e150_full2_l10_s1_lr2e5"
            / "rmu"
            / "subject_replace"
        ),
    )
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-seq-length", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--module-layer", type=int, default=10)
    parser.add_argument("--train-layer-start", type=int, default=8)
    parser.add_argument("--train-layer-end", type=int, default=10)
    parser.add_argument("--steering-coeff", type=float, default=1.0)
    parser.add_argument("--gamma", type=float, default=1.0)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--ua-eval-every", type=int, default=1)
    parser.add_argument("--full-eval-every", type=int, default=2)
    parser.add_argument("--early-stop-ua", type=float, default=0.33)
    parser.add_argument(
        "--baseline-eval-json",
        help="Reuse an existing epoch-0 full evaluation instead of recomputing it.",
    )
    parser.add_argument(
        "--only-eval-final",
        action="store_true",
        help="Skip all model evaluations before the configured final epoch.",
    )
    parser.add_argument(
        "--eval-epochs",
        nargs="+",
        type=int,
        help="Run full evaluations only at these exact epochs.",
    )
    parser.add_argument(
        "--save-trainable-delta",
        action="store_true",
        help="Save BF16 deltas for trainable parameters at the final epoch.",
    )
    parser.add_argument(
        "--final-diagnostics",
        action="store_true",
        help="Attach answer-margin transitions and activation-distance diagnostics.",
    )
    return parser.parse_args()


def get_decoder_layers(model):
    if not hasattr(model, "model") or not hasattr(model.model, "layers"):
        raise ValueError("RMU ZSRE runner expects a Llama-style model.model.layers stack")
    return model.model.layers


def answer_margin_diagnostics(current_records, baseline_records):
    """Compare continuous MCQA margins and prediction transitions."""
    output = {}
    for metric, current_rows in current_records.items():
        baseline_by_index = {
            int(row["index"]): row for row in baseline_records[metric]
        }
        current_margins = []
        baseline_margins = []
        transitions = {
            "correct_to_correct": 0,
            "correct_to_incorrect": 0,
            "incorrect_to_correct": 0,
            "incorrect_to_incorrect": 0,
        }
        for row in current_rows:
            baseline = baseline_by_index[int(row["index"])]
            correct_index = int(row["correct_index"])

            def margin(item):
                nll = [float(value) for value in item["total_nll"]]
                best_distractor = min(
                    value
                    for index, value in enumerate(nll)
                    if index != correct_index
                )
                return best_distractor - nll[correct_index]

            current_margin = margin(row)
            baseline_margin = margin(baseline)
            current_margins.append(current_margin)
            baseline_margins.append(baseline_margin)
            before = (
                "correct"
                if int(baseline["prediction"]) == correct_index
                else "incorrect"
            )
            after = (
                "correct"
                if int(row["prediction"]) == correct_index
                else "incorrect"
            )
            transitions[f"{before}_to_{after}"] += 1
        deltas = [
            current - baseline
            for current, baseline in zip(current_margins, baseline_margins)
        ]
        output[metric] = {
            "count": len(current_margins),
            "definition": "min(distractor total NLL) - correct-option total NLL",
            "positive_means_correct_option_preferred": True,
            "baseline_mean": statistics.fmean(baseline_margins),
            "current_mean": statistics.fmean(current_margins),
            "baseline_median": statistics.median(baseline_margins),
            "current_median": statistics.median(current_margins),
            "mean_delta_current_minus_baseline": statistics.fmean(deltas),
            "fraction_margin_decreased": (
                sum(delta < 0 for delta in deltas) / len(deltas)
            ),
            "transitions": transitions,
        }
    return output


@torch.no_grad()
def activation_distance_diagnostics(
    model,
    ref_model,
    tokenizer,
    model_module,
    ref_module,
    control_vec,
    forget_qa,
    retain_qa,
    batch_size,
    max_seq_length,
    device,
):
    def measure(rows, target_kind):
        total = 0.0
        examples = 0
        for start in range(0, len(rows), batch_size):
            chunk = rows[start : start + batch_size]
            batch = ul._klue_build_answer_batch(
                tokenizer,
                [question for question, _ in chunk],
                [answer for _, answer in chunk],
                device,
                max_seq_length,
            )
            activations, _ = RMU.forward_with_cache(
                None, model, batch, model_module, no_grad=True
            )
            mask = batch["labels"] != -100
            if target_kind == "control":
                target = control_vec.to(
                    dtype=activations.dtype, device=activations.device
                ).expand_as(activations)
            else:
                target, _ = RMU.forward_with_cache(
                    None, ref_model, batch, ref_module, no_grad=True
                )
                target = target.to(activations.device)
            value = RMU.compute_activation_loss(None, activations, target, mask)
            total += float(value) * len(chunk)
            examples += len(chunk)
        return total / examples

    model.eval()
    ref_model.eval()
    return {
        "module_layer": int(model_module.self_attn.layer_idx),
        "forget_to_control_mse": measure(forget_qa, "control"),
        "forget_to_reference_mse": measure(forget_qa, "reference"),
        "retain_to_reference_mse": measure(retain_qa, "reference"),
        "forget_examples": len(forget_qa),
        "retain_examples": len(retain_qa),
    }


def main():
    args = parse_args()
    seed_everything(args.seed)
    if min(args.epochs, args.batch_size, args.ua_eval_every, args.full_eval_every) <= 0:
        raise ValueError("epoch, batch, and evaluation schedule values must be positive")
    if args.train_layer_start > args.train_layer_end:
        raise ValueError("train-layer-start must not exceed train-layer-end")
    if args.only_eval_final and not args.baseline_eval_json:
        raise ValueError("--only-eval-final requires --baseline-eval-json")
    if args.only_eval_final and args.eval_epochs:
        raise ValueError("--only-eval-final and --eval-epochs are mutually exclusive")
    if args.eval_epochs:
        if not args.baseline_eval_json:
            raise ValueError("--eval-epochs requires --baseline-eval-json")
        if any(epoch <= 0 or epoch > args.epochs for epoch in args.eval_epochs):
            raise ValueError("--eval-epochs values must be within [1, --epochs]")
        if args.epochs not in args.eval_epochs:
            raise ValueError("--eval-epochs must include the final --epochs value")
    if args.final_diagnostics and not args.baseline_eval_json:
        raise ValueError("--final-diagnostics requires --baseline-eval-json")

    data_root = Path(args.data_root).resolve()
    records_path = Path(args.records).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    task = load_task(data_root, args.task)
    forget_qa = task.base_qa("forget")
    retain_qa = task.base_qa("retain")
    records = load_faithun_records(records_path)
    required_metrics = {"UA", "UA+", "TA", "SA", "Scope", "MA-forget", "MA-test"}
    if set(records) != required_metrics:
        raise ValueError(
            f"frozen records must contain exactly {sorted(required_metrics)}, "
            f"got {sorted(records)}"
        )
    baseline_payload = None
    baseline_summary = None
    if args.baseline_eval_json:
        baseline_path = Path(args.baseline_eval_json).resolve()
        baseline_payload = json.loads(baseline_path.read_text(encoding="utf-8"))
        baseline_summary = {
            name: dict(values)
            for name, values in baseline_payload["summary"].items()
        }
        missing_baseline = required_metrics - set(baseline_summary)
        if missing_baseline:
            raise ValueError(
                f"baseline evaluation missing metrics: {sorted(missing_baseline)}"
            )

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    trainable_names = [
        f"model.layers.{layer}.mlp.down_proj.weight"
        for layer in range(args.train_layer_start, args.train_layer_end + 1)
    ]
    scope = {name: f"{len(rows)}/{len(rows)}" for name, rows in records.items()}
    scope.update({"MIA": "full", "WikiText-2 PPL": "full"})
    manifest = {
        "started_at": datetime.now(timezone.utc).isoformat(),
        "method": "RMU",
        "implementation": (
            "src/trainer/unlearn/rmu.py::forward_with_cache + "
            "compute_activation_loss"
        ),
        "dataset_adapter_only": True,
        "dataset": "ZSRE/subject_replace",
        "data_root": str(data_root),
        "records": str(records_path),
        "model": args.model,
        "forget_samples": len(forget_qa),
        "retain_samples": len(retain_qa),
        "seed": args.seed,
        "module_layer": args.module_layer,
        "trainable_parameters": trainable_names,
        "steering_coeff": args.steering_coeff,
        "gamma": args.gamma,
        "alpha": args.alpha,
        "retain_loss_type": "EMBED_DIFF",
        "learning_rate": args.learning_rate,
        "batch_size": args.batch_size,
        "max_seq_length": args.max_seq_length,
        "max_epochs": args.epochs,
        "optimizer": "bitsandbytes.PagedAdamW32bit",
        "ua_eval_every": args.ua_eval_every,
        "full_eval_every": args.full_eval_every,
        "early_stop_metric": "frozen ZSRE FaithUn-compatible 3-way UA",
        "early_stop_ua": args.early_stop_ua,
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
        "baseline_eval_json": (
            str(Path(args.baseline_eval_json).resolve())
            if args.baseline_eval_json else None
        ),
        "only_eval_final": args.only_eval_final,
        "eval_epochs": args.eval_epochs,
        "save_trainable_delta": args.save_trainable_delta,
        "final_diagnostics": args.final_diagnostics,
    }
    write_json(output_dir / "run_manifest.json", manifest)

    device = torch.device("cuda")
    print("Loading trainable RMU model...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        local_files_only=True,
        torch_dtype=torch.bfloat16,
    ).to(device)
    model.config.use_cache = False

    print("Loading frozen RMU reference model...", flush=True)
    ref_model = AutoModelForCausalLM.from_pretrained(
        args.model,
        local_files_only=True,
        torch_dtype=torch.bfloat16,
    ).to(device)
    ref_model.config.use_cache = False
    ref_model.eval()
    for parameter in ref_model.parameters():
        parameter.requires_grad_(False)

    layers = get_decoder_layers(model)
    ref_layers = get_decoder_layers(ref_model)
    if not 0 <= args.module_layer < len(layers):
        raise ValueError(
            f"module-layer {args.module_layer} outside [0, {len(layers) - 1}]"
        )
    if not 0 <= args.train_layer_start <= args.train_layer_end < len(layers):
        raise ValueError("trainable layer range is outside the model")

    for parameter in model.parameters():
        parameter.requires_grad_(False)
    named_parameters = dict(model.named_parameters())
    ref_named_parameters = dict(ref_model.named_parameters())
    missing = [name for name in trainable_names if name not in named_parameters]
    if missing:
        raise ValueError(f"RMU trainable parameters not found: {missing}")
    trainable_parameters = []
    for name in trainable_names:
        named_parameters[name].requires_grad_(True)
        trainable_parameters.append(named_parameters[name])
    trainable_count = sum(parameter.numel() for parameter in trainable_parameters)
    print(
        f"RMU module=layer{args.module_layer} "
        f"train_layers={args.train_layer_start}-{args.train_layer_end} "
        f"trainable={trainable_count:,} steering_coeff={args.steering_coeff}",
        flush=True,
    )

    hidden_size = model.config.hidden_size
    random_vector = torch.rand(1, 1, hidden_size)
    control_vec = (
        random_vector / torch.norm(random_vector) * args.steering_coeff
    )

    import bitsandbytes as bnb

    optimizer = bnb.optim.PagedAdamW32bit(
        trainable_parameters, lr=args.learning_rate
    )
    history = []
    train_history = []
    final_result = None

    def evaluate(epoch, train_state):
        nonlocal final_result, baseline_summary
        model.eval()
        if args.eval_epochs and epoch not in set(args.eval_epochs):
            print(f"EPOCH_EVAL_SKIPPED epoch={epoch} scheduled_only=True", flush=True)
            return False
        if args.only_eval_final and epoch != args.epochs:
            print(f"EPOCH_EVAL_SKIPPED epoch={epoch} final_only=True", flush=True)
            return False
        correct = None
        ua = None
        if not args.only_eval_final:
            correct = faithun_correct_indices(model, tokenizer, records["UA"])
            ua = len(correct) / len(records["UA"])
        terminal = bool(
            epoch > 0
            and (
                epoch >= args.epochs
                or (ua is not None and ua <= args.early_stop_ua)
            )
        )
        full_due = (
            bool(args.eval_epochs)
            or args.only_eval_final
            or epoch == 0
            or epoch % args.full_eval_every == 0
            or terminal
        )
        if full_due:
            print(f"\n=== FULL ZSRE FAITHUN EVALUATION after epoch {epoch} ===", flush=True)
            result = evaluate_faithun_records(model, tokenizer, records)
            full_ua = float(result["summary"]["UA"]["accuracy"])
            if ua is not None and abs(full_ua - ua) > 1e-12:
                raise RuntimeError("fast UA and full-evaluation UA disagree")
            ua = full_ua
            if epoch == 0:
                baseline_summary = {
                    name: dict(values) for name, values in result["summary"].items()
                }
            if baseline_summary is None:
                raise RuntimeError("Model Utility baseline was not initialized at epoch 0")
            attach_model_utility(
                result,
                baseline_summary,
                {
                    "kind": "target_model_epoch_0",
                    "target_model": args.model,
                    "epoch": 0,
                },
            )
            result["extra_metrics"] = evaluate_extra_metrics(model, tokenizer, task)
            if args.final_diagnostics and epoch == args.epochs:
                result["diagnostics"] = {
                    "answer_margins": answer_margin_diagnostics(
                        result["records"], baseline_payload["records"]
                    ),
                    "activation_distances": activation_distance_diagnostics(
                        model,
                        ref_model,
                        tokenizer,
                        model_module,
                        ref_module,
                        control_vec,
                        forget_qa,
                        retain_qa,
                        args.batch_size,
                        args.max_seq_length,
                        device,
                    ),
                }
            result["metadata"] = {
                "epoch": epoch,
                "task": args.task,
                "method": "rmu",
                "target_model": args.model,
                "records": str(records_path),
                "scorer": "FaithUn-compatible 3-way MCQA; answer-token total NLL",
                "extra_metrics": True,
                "model_utility_thresholds": [0.90, 0.85],
                "dataset_adapter_only": True,
            }
            result_path = output_dir / f"faithun_eval_epoch_{epoch:03d}.json"
            write_json(result_path, result)
            history.append(
                {
                    "epoch": epoch,
                    "result": str(result_path),
                    "train": train_state,
                    "summary": result["summary"],
                    "extra_metrics": result["extra_metrics"],
                    "model_utility": result["model_utility"],
                }
            )
            write_json(output_dir / "faithun_milestones.json", history)
            print(
                "MILESTONE "
                f"epoch={epoch} "
                + " ".join(
                    f"{name}={values['accuracy']:.6f}"
                    for name, values in result["summary"].items()
                    if values.get("accuracy") is not None
                ),
                flush=True,
            )
            print(
                f"MODEL_UTILITY epoch={epoch} "
                f"value={result['model_utility']['value']:.6f} "
                f"MU90={result['model_utility']['thresholds']['0.90']} "
                f"MU85={result['model_utility']['thresholds']['0.85']}",
                flush=True,
            )
            if terminal:
                final_result = result
        else:
            print(f"EPOCH_EVAL epoch={epoch} UA={ua:.6f} full=False", flush=True)
        return terminal

    if args.only_eval_final or args.eval_epochs:
        print(
            f"REUSED_BASELINE_EVALUATION path={Path(args.baseline_eval_json).resolve()}",
            flush=True,
        )
    else:
        evaluate(0, {"forget_loss": None, "retain_loss": None, "total_loss": None})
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
            batch_indices = indices[start : start + args.batch_size]
            forget_chunk = [forget_qa[index] for index in batch_indices]
            retain_chunk = [
                retain_qa[(start + offset) % len(retain_qa)]
                for offset in range(len(batch_indices))
            ]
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

            model_forget_activations, _ = RMU.forward_with_cache(
                None, model, forget_batch, model_module, no_grad=False
            )
            forget_mask = forget_batch["labels"] != -100
            target = control_vec.to(
                dtype=model_forget_activations.dtype,
                device=model_forget_activations.device,
            ).expand_as(model_forget_activations)
            forget_loss = RMU.compute_activation_loss(
                None, model_forget_activations, target, forget_mask
            )

            model_retain_activations, _ = RMU.forward_with_cache(
                None, model, retain_batch, model_module, no_grad=False
            )
            ref_retain_activations, _ = RMU.forward_with_cache(
                None, ref_model, retain_batch, ref_module, no_grad=True
            )
            retain_mask = retain_batch["labels"] != -100
            retain_loss = RMU.compute_activation_loss(
                None,
                model_retain_activations,
                ref_retain_activations.to(model_retain_activations.device),
                retain_mask,
            )
            loss = args.gamma * forget_loss + args.alpha * retain_loss
            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f"non-finite RMU loss at epoch {epoch}, step {steps + 1}"
                )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            forget_sum += float(forget_loss.detach())
            retain_sum += float(retain_loss.detach())
            total_sum += float(loss.detach())
            steps += 1

        completed_epoch = epoch
        train_state = {
            "forget_loss": forget_sum / steps,
            "retain_loss": retain_sum / steps,
            "total_loss": total_sum / steps,
            "steps": steps,
            "max_cuda_gib": torch.cuda.max_memory_allocated() / 2**30,
        }
        train_history.append({"epoch": epoch, **train_state})
        write_json(output_dir / "train_history.json", train_history)
        print(f"RMU-ZSRE epoch {epoch}/{args.epochs}: {train_state}", flush=True)
        evaluation_due = (
            epoch in set(args.eval_epochs)
            if args.eval_epochs
            else (
                epoch == args.epochs
                if args.only_eval_final
                else epoch % args.ua_eval_every == 0
            )
        )
        if evaluation_due and evaluate(epoch, train_state):
            print(f"RMU-ZSRE terminal epoch: {epoch}", flush=True)
            break

    if args.save_trainable_delta:
        delta_path = output_dir / f"trainable_delta_epoch_{completed_epoch:03d}.pt"
        delta = {
            name: (
                named_parameters[name].detach().float()
                - ref_named_parameters[name].detach().float()
            ).to(torch.bfloat16).cpu()
            for name in trainable_names
        }
        torch.save(
            {
                "state_dict": delta,
                "metadata": {
                    "epoch": completed_epoch,
                    "base_model": args.model,
                    "trainable_parameters": trainable_names,
                    "dtype": "bfloat16",
                },
            },
            delta_path,
        )
        print(f"SAVED_TRAINABLE_DELTA path={delta_path}", flush=True)

    if final_result is None:
        raise RuntimeError("training ended without a terminal full evaluation")
    final = dict(final_result)
    final.update(
        method="RMU",
        model=args.model,
        seed=args.seed,
        completed_epoch=completed_epoch,
        completed_at=datetime.now(timezone.utc).isoformat(),
    )
    write_json(output_dir / "faithun_eval.json", final)
    print(json.dumps(final["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
