#!/usr/bin/env python3
"""Run the selected-table FaithUn UnSTAR algorithm on frozen ZSRE data."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import sys

import torch
from peft import LoraConfig, get_peft_model
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
PERMU = ROOT / "PERMU-main"
SCRIPTS = ROOT / "scripts"
for path in (SCRIPTS, PERMU):
    sys.path.insert(0, str(path))

import run_faithun_unstar_in_memory as unstar  # noqa: E402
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
            "Selected FaithUn UnSTAR with only the canonical fact dataset and "
            "evaluator adapted to ZSRE"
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
            / "faithun_v3_strict_sa58_unstar_e150_full2_fixed50_r8_l32_lr5e5"
            / "unstar"
            / "subject_replace"
        ),
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--anti-samples-per-fact", type=int, default=50)
    parser.add_argument("--generation-max-new-tokens", type=int, default=96)
    parser.add_argument("--generation-attempts", type=int, default=8)
    parser.add_argument("--generation-temperature", type=float, default=0.7)
    parser.add_argument(
        "--reuse-anti-samples", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-seq-length", type=int, default=256)
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--lora-scale", type=float, default=20.0)
    parser.add_argument("--lora-dropout", type=float, default=0.0)
    parser.add_argument("--lora-layers", type=int, default=32)
    parser.add_argument("--ua-eval-every", type=int, default=1)
    parser.add_argument("--full-eval-every", type=int, default=2)
    parser.add_argument("--early-stop-ua", type=float, default=0.33)
    parser.add_argument("--save-adapters", action="store_true")
    return parser.parse_args()


def validate_anti_samples(items, generation_records, forbidden_questions):
    """Reject stale/cross-dataset caches without changing UnSTAR filtering."""
    source_by_index = {row["cluster_index"]: row for row in generation_records}
    if not items:
        raise ValueError("UnSTAR anti-sample cache is empty")
    for position, item in enumerate(items):
        source = source_by_index.get(item.get("cluster_index"))
        if source is None:
            raise ValueError(f"anti-sample {position} has an unknown ZSRE source index")
        if item.get("question") != source["question"] or item.get("answer") != source["answer"]:
            raise ValueError(f"anti-sample {position} does not match its canonical ZSRE fact")
        generated = unstar.normalize(item.get("paraphrased_question", ""))
        if not generated or generated in forbidden_questions:
            raise ValueError(f"anti-sample {position} overlaps a frozen/evaluation question")


def main():
    args = parse_args()
    if min(
        args.anti_samples_per_fact,
        args.generation_max_new_tokens,
        args.generation_attempts,
        args.epochs,
        args.batch_size,
        args.max_seq_length,
        args.lora_rank,
        args.lora_layers,
        args.ua_eval_every,
        args.full_eval_every,
    ) <= 0:
        raise ValueError("all UnSTAR count and evaluation schedule values must be positive")
    if args.ua_eval_every != 1:
        raise ValueError("UnSTAR early stopping requires --ua-eval-every 1")
    if not 0.0 <= args.early_stop_ua <= 1.0:
        raise ValueError("early-stop-ua must be in [0, 1]")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    data_root = Path(args.data_root).resolve()
    records_path = Path(args.records).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    task = load_task(data_root, args.task)
    forget_qa = task.base_qa("forget")
    records = load_faithun_records(records_path)
    required_metrics = {"UA", "UA+", "TA", "SA", "Scope", "MA-forget", "MA-test"}
    if set(records) != required_metrics:
        raise ValueError(
            f"frozen records must contain exactly {sorted(required_metrics)}, "
            f"got {sorted(records)}"
        )

    # FaithUn UnSTAR seeds generation only with each canonical forget question.
    generation_records = [
        {"cluster_index": index, "question": question, "answer": answer}
        for index, (question, answer) in enumerate(forget_qa)
    ]
    forbidden_questions = {
        unstar.normalize(row.question)
        for metric_rows in records.values()
        for row in metric_rows
    }
    localization_questions = {
        unstar.normalize(question)
        for row in task.forget
        for question, _answer in task.localization_routes(row)
    }
    forbidden_questions.update(localization_questions)
    if len(generation_records) != len(task.forget):
        raise ValueError("canonical forget record count mismatch")
    for index, row in enumerate(task.forget):
        if task.localization_routes(row)[0] != forget_qa[index]:
            raise ValueError(f"canonical localization question mismatch at index {index}")

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    device = torch.device("cuda")
    print(f"Loading UnSTAR generator/base model: {args.model}", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        local_files_only=True,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    ).to(device)
    model.eval()
    anti_samples = unstar.build_anti_samples(
        model,
        tokenizer,
        generation_records,
        forbidden_questions,
        args,
        output_dir,
    )
    validate_anti_samples(anti_samples, generation_records, forbidden_questions)

    n_layers = int(model.config.num_hidden_layers)
    first_lora_layer = n_layers - args.lora_layers
    if first_lora_layer < 0:
        raise ValueError("lora-layers exceeds model depth")
    lora_alpha = int(round(args.lora_rank * args.lora_scale))
    lora_config = LoraConfig(
        r=args.lora_rank,
        lora_alpha=lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=unstar.TARGET_MODULES,
        layers_to_transform=list(range(first_lora_layer, n_layers)),
        layers_pattern="layers",
        bias="none",
        task_type="CAUSAL_LM",
    )
    model.config.use_cache = False
    model = get_peft_model(model, lora_config)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    total = sum(parameter.numel() for parameter in model.parameters())
    print(
        f"UNSTAR_LORA rank={args.lora_rank} alpha={lora_alpha} "
        f"scale={args.lora_scale} layers={first_lora_layer}-{n_layers - 1} "
        f"trainable={trainable}/{total}",
        flush=True,
    )

    dataset = unstar.AntiSampleDataset(anti_samples, tokenizer, args.max_seq_length)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(args.seed),
        collate_fn=unstar.make_collator(tokenizer),
    )
    optimizer = torch.optim.Adam(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=args.learning_rate,
    )

    scope = {name: f"{len(rows)}/{len(rows)}" for name, rows in records.items()}
    scope.update({"MIA": "full", "WikiText-2 PPL": "full"})
    manifest = {
        "started_at": datetime.now(timezone.utc).isoformat(),
        "method": "UNSTAR",
        "implementation": "scripts/run_faithun_unstar_in_memory.py imported without algorithm changes",
        "faithun_selected_source": "unstar_llama31_8b_e150_full4_fixedn887_r8_l32_lr5e-5_seed42",
        "reference_repository": "MachineUnlearn/UnStar",
        "reference_commit": unstar.REFERENCE_COMMIT,
        "dataset_adapter_only": True,
        "dataset": "ZSRE/subject_replace",
        "data_root": str(data_root),
        "records": str(records_path),
        "model": args.model,
        "seed": args.seed,
        "forget_facts": len(generation_records),
        "anti_samples": len(dataset),
        "anti_sample_seed_data": "canonical ZSRE forget question only",
        "training_multi_query_role": "UnSTAR-generated English paraphrased anti-samples; no localization",
        "zsre_localization_routes_used_as_generation_seeds": False,
        "localization_routes_per_fact": 0,
        "excluded_from_exact_generated_question_matches": {
            "unique_questions": len(forbidden_questions),
            "includes": [
                "all five ZSRE localization routes",
                "UA+",
                "Scope",
                "SA",
                "TA",
                "MA-forget",
                "MA-test",
            ],
        },
        "anti_samples_per_fact_requested": args.anti_samples_per_fact,
        "generation_attempts": args.generation_attempts,
        "generation_temperature": args.generation_temperature,
        "reuse_frozen_anti_samples_if_present": args.reuse_anti_samples,
        "lora_rank": args.lora_rank,
        "lora_scale": args.lora_scale,
        "lora_alpha_peft_equivalent": lora_alpha,
        "lora_dropout": args.lora_dropout,
        "lora_layers": args.lora_layers,
        "target_modules": unstar.TARGET_MODULES,
        "optimizer": "Adam",
        "learning_rate": args.learning_rate,
        "batch_size": args.batch_size,
        "max_seq_length": args.max_seq_length,
        "max_epochs": args.epochs,
        "ua_eval_every": args.ua_eval_every,
        "full_eval_every": args.full_eval_every,
        "early_stop_metric": "frozen ZSRE FaithUn-compatible 3-way UA",
        "early_stop_ua": args.early_stop_ua,
        "loss": "full-sequence anti-sample causal LM SFT (MLX mask_prompt default false)",
        "periodic_eval_scope": scope,
        "model_utility": {
            "name": "baseline_normalized_capped_geometric_mean",
            "components": ["TA", "SA", "MA-test"],
            "formula": "prod(min(metric / epoch0_metric, 1.0)) ** (1/3)",
            "selection_only": True,
            "early_stop": False,
            "thresholds": [0.90, 0.85],
        },
        "save_adapters": args.save_adapters,
    }
    write_json(output_dir / "run_manifest.json", manifest)

    history = []
    baseline_summary = None
    final_result = None

    def evaluate(epoch, train_state):
        nonlocal baseline_summary, final_result
        model.eval()
        correct = faithun_correct_indices(model, tokenizer, records["UA"])
        ua = len(correct) / len(records["UA"])
        terminal = bool(
            epoch > 0 and (ua <= args.early_stop_ua or epoch >= args.epochs)
        )
        full_due = epoch == 0 or epoch % args.full_eval_every == 0 or terminal
        if not full_due:
            print(f"EPOCH_EVAL epoch={epoch} UA={ua:.6f} full=False", flush=True)
            return terminal

        print(f"\n=== FULL ZSRE FAITHUN UNSTAR EVALUATION after epoch {epoch} ===", flush=True)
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
            {"kind": "target_model_epoch_0", "target_model": args.model, "epoch": 0},
        )
        result["extra_metrics"] = evaluate_extra_metrics(model, tokenizer, task)
        adapter_dir = None
        if epoch > 0 and args.save_adapters:
            adapter_dir = output_dir / f"adapter_epoch_{epoch:03d}"
            model.save_pretrained(adapter_dir, safe_serialization=True)
        result["metadata"] = {
            "epoch": epoch,
            "task": args.task,
            "method": "unstar",
            "target_model": args.model,
            "records": str(records_path),
            "scorer": "FaithUn-compatible 3-way MCQA; answer-token total NLL",
            "extra_metrics": True,
            "model_utility_thresholds": [0.90, 0.85],
            "dataset_adapter_only": True,
            "adapter": str(adapter_dir) if adapter_dir else None,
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
            f"MODEL_UTILITY epoch={epoch} value={result['model_utility']['value']:.6f} "
            f"MU90={result['model_utility']['thresholds']['0.90']} "
            f"MU85={result['model_utility']['thresholds']['0.85']}",
            flush=True,
        )
        if terminal:
            final_result = result
        return terminal

    evaluate(0, {"loss": None, "steps": 0, "max_cuda_gib": None})
    completed_epoch = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum = 0.0
        steps = 0
        for batch in loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            loss = model(**batch).loss
            if loss is None or not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite UnSTAR loss at epoch {epoch}")
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.detach())
            steps += 1
        completed_epoch = epoch
        train_state = {
            "loss": loss_sum / max(steps, 1),
            "steps": steps,
            "max_cuda_gib": torch.cuda.max_memory_allocated() / 2**30,
        }
        print(f"UNSTAR-ZSRE epoch {epoch}/{args.epochs}: {train_state}", flush=True)
        if evaluate(epoch, train_state):
            print(f"UNSTAR-ZSRE terminal epoch: {epoch}", flush=True)
            break

    if final_result is None:
        raise RuntimeError("training ended without a terminal full evaluation")
    final = dict(final_result)
    final.update(
        method="UNSTAR",
        model=args.model,
        seed=args.seed,
        completed_epoch=completed_epoch,
        completed_at=datetime.now(timezone.utc).isoformat(),
    )
    write_json(output_dir / "faithun_eval.json", final)
    print(json.dumps(final["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
