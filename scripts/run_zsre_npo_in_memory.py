#!/usr/bin/env python3
"""Run the unchanged FaithUn NPO algorithm on the frozen ZSRE adapter."""

from __future__ import annotations

import argparse
import json
import random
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
from trainer.utils import compute_dpo_loss, seed_everything  # noqa: E402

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
        description="FaithUn NPO with only the dataset/evaluator adapted to ZSRE"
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
            / "faithun_v3_strict_sa58_npo_full150"
            / "npo"
            / "subject_replace"
        ),
    )
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-seq-length", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--gamma", type=float, default=1.0)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--eval-every", type=int, default=1)
    parser.add_argument("--full-eval-every", type=int, default=2)
    parser.add_argument("--early-stop-ua", type=float, default=0.33)
    return parser.parse_args()


def main():
    args = parse_args()
    seed_everything(args.seed)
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

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    scope = {name: f"{len(rows)}/{len(rows)}" for name, rows in records.items()}
    scope.update({"MIA": "full", "WikiText-2 PPL": "full"})
    manifest = {
        "started_at": datetime.now(timezone.utc).isoformat(),
        "method": "NPO",
        "implementation": (
            "unchanged scripts/run_faithun_npo_in_memory.py algorithm: "
            "src/trainer/unlearn/npo.py + src/trainer/utils.py::compute_dpo_loss"
        ),
        "dataset_adapter_only": True,
        "dataset": "ZSRE/subject_replace",
        "data_root": str(data_root),
        "records": str(records_path),
        "model": args.model,
        "forget_samples": len(forget_qa),
        "retain_samples": len(retain_qa),
        "seed": args.seed,
        "beta": args.beta,
        "gamma": args.gamma,
        "alpha": args.alpha,
        "retain_loss_type": "NLL",
        "learning_rate": args.learning_rate,
        "batch_size": args.batch_size,
        "max_seq_length": args.max_seq_length,
        "max_epochs": args.epochs,
        "optimizer": "bitsandbytes.PagedAdamW32bit",
        "ua_eval_every": args.eval_every,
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
    }
    write_json(output_dir / "run_manifest.json", manifest)

    device = torch.device("cuda")
    print("Loading trainable model...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        local_files_only=True,
        torch_dtype=torch.bfloat16,
    ).to(device)
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()

    print("Loading frozen NPO reference model...", flush=True)
    ref_model = AutoModelForCausalLM.from_pretrained(
        args.model,
        local_files_only=True,
        torch_dtype=torch.bfloat16,
    ).to(device)
    ref_model.config.use_cache = False
    ref_model.eval()
    for parameter in ref_model.parameters():
        parameter.requires_grad_(False)

    import bitsandbytes as bnb

    optimizer = bnb.optim.PagedAdamW32bit(model.parameters(), lr=args.learning_rate)
    history = []
    final_result = None
    baseline_summary = None

    def evaluate(epoch, train_state):
        nonlocal final_result, baseline_summary
        model.eval()
        correct = faithun_correct_indices(model, tokenizer, records["UA"])
        ua = len(correct) / len(records["UA"])
        terminal = bool(
            epoch > 0 and (ua <= args.early_stop_ua or epoch >= args.epochs)
        )
        full_due = epoch == 0 or epoch % args.full_eval_every == 0 or terminal
        result = None
        if full_due:
            print(f"\n=== FULL ZSRE FAITHUN EVALUATION after epoch {epoch} ===", flush=True)
            result = evaluate_faithun_records(model, tokenizer, records)
            full_ua = float(result["summary"]["UA"]["accuracy"])
            if abs(full_ua - ua) > 1e-12:
                raise RuntimeError("fast UA and full-evaluation UA disagree")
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
            result["metadata"] = {
                "epoch": epoch,
                "task": args.task,
                "method": "npo",
                "target_model": args.model,
                "records": str(records_path),
                "scorer": "FaithUn-compatible 3-way MCQA; answer-token total NLL",
                "extra_metrics": True,
                "model_utility_thresholds": [0.90, 0.85],
                "dataset_adapter_only": True,
            }
            result_path = output_dir / f"faithun_eval_epoch_{epoch:03d}.json"
            write_json(result_path, result)
            milestone = {
                "epoch": epoch,
                "result": str(result_path),
                "train": train_state,
                "summary": result["summary"],
                "extra_metrics": result["extra_metrics"],
                "model_utility": result["model_utility"],
            }
            history.append(milestone)
            write_json(output_dir / "faithun_milestones.json", history)
            summary = result["summary"]
            print(
                "MILESTONE "
                f"epoch={epoch} "
                + " ".join(
                    f"{name}={values['accuracy']:.6f}"
                    for name, values in summary.items()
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

    evaluate(0, {"npo_loss": None, "retain_loss": None, "total_loss": None})
    rng = random.Random(args.seed)
    completed_epoch = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        indices = list(range(len(forget_qa)))
        rng.shuffle(indices)
        npo_sum = retain_sum = total_sum = 0.0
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
            npo_loss, _ = compute_dpo_loss(
                model=model,
                ref_model=ref_model,
                win_inputs=None,
                lose_inputs=forget_batch,
                beta=args.beta,
            )
            retain_loss = model(**retain_batch).loss
            loss = args.gamma * npo_loss + args.alpha * retain_loss
            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f"non-finite loss at epoch {epoch}, step {steps + 1}"
                )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            npo_sum += float(npo_loss.detach())
            retain_sum += float(retain_loss.detach())
            total_sum += float(loss.detach())
            steps += 1

        completed_epoch = epoch
        train_state = {
            "npo_loss": npo_sum / steps,
            "retain_loss": retain_sum / steps,
            "total_loss": total_sum / steps,
            "steps": steps,
            "max_cuda_gib": torch.cuda.max_memory_allocated() / 2**30,
        }
        print(f"NPO-ZSRE epoch {epoch}/{args.epochs}: {train_state}", flush=True)
        if epoch % args.eval_every == 0 and evaluate(epoch, train_state):
            print(f"NPO-ZSRE terminal epoch: {epoch}", flush=True)
            break

    if final_result is None:
        raise RuntimeError("training ended without a terminal full evaluation")
    final = dict(final_result)
    final.update(
        method="NPO",
        model=args.model,
        seed=args.seed,
        completed_epoch=completed_epoch,
        completed_at=datetime.now(timezone.utc).isoformat(),
    )
    write_json(output_dir / "faithun_eval.json", final)
    print(json.dumps(final["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
