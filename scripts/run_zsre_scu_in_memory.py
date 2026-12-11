#!/usr/bin/env python3
"""Run the selected-table FaithUn SCU-A2 algorithm on frozen ZSRE data."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
PERMU = ROOT / "PERMU-main"
ETHOS = ROOT / "vendor" / "Ethos"
MU_KD = ETHOS / "MU_KD"
for path in (ETHOS, MU_KD):
    sys.path.insert(0, str(path))

import unlearn as ul  # noqa: E402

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
            "Selected FaithUn SCU-A2 with only the dataset/query/evaluator "
            "adapted to ZSRE"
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
            / "faithun_v3_strict_sa58_scu_a2_e150_full2_top10_lr3e5_fw1"
            / "scu"
            / "subject_replace"
        ),
    )
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--learning-rate", type=float, default=3e-5)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-seq-length", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--top-frac", type=float, default=0.10)
    parser.add_argument("--forget-weight", type=float, default=1.0)
    parser.add_argument("--retain-weight", type=float, default=1.0)
    parser.add_argument("--ua-eval-every", type=int, default=1)
    parser.add_argument("--full-eval-every", type=int, default=2)
    parser.add_argument("--early-stop-ua", type=float, default=0.33)
    return parser.parse_args()


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    args = parse_args()
    if min(
        args.epochs,
        args.batch_size,
        args.max_seq_length,
        args.ua_eval_every,
        args.full_eval_every,
    ) <= 0:
        raise ValueError("epoch, batch, sequence, and evaluation values must be positive")
    if not 0.0 < args.top_frac <= 1.0:
        raise ValueError("top-frac must be in (0, 1]")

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

    route_sets = [task.localization_routes(row) for row in task.forget]
    if not route_sets or {len(routes) for routes in route_sets} != {5}:
        raise ValueError("selected ZSRE SCU requires exactly five routes per forget fact")
    for index, routes in enumerate(route_sets):
        if routes[0] != forget_qa[index]:
            raise ValueError(f"SCU route zero must be the canonical forget QA at index {index}")
        if any(answer != forget_qa[index][1] for _question, answer in routes):
            raise ValueError(f"all SCU route answers must equal the canonical answer at index {index}")
    dataset_alts = {
        canonical_question: [question for question, _answer in routes[1:]]
        for (canonical_question, _answer), routes in zip(forget_qa, route_sets)
    }

    ua_by_index = {row.index: row for row in records["UA"]}
    if set(ua_by_index) != set(range(len(forget_qa))):
        raise ValueError("frozen UA records must map one-to-one to ZSRE forget rows")
    forget_options = {}
    for index, (question, answer) in enumerate(forget_qa):
        row = ua_by_index[index]
        if row.question != question or row.answer != answer:
            raise ValueError(f"frozen UA record mismatch at forget index {index}")
        forget_options[question] = list(row.false_answer_options)

    ta_by_index = {row.index: row for row in records["TA"]}
    retain_options = {
        question: list(ta_by_index[index].false_answer_options)
        for index, (question, answer) in enumerate(retain_qa)
        if index in ta_by_index
        and ta_by_index[index].question == question
        and ta_by_index[index].answer == answer
    }

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    method_lock = MU_KD / "results" / "SCU_method_lock.md"
    scope = {name: f"{len(rows)}/{len(rows)}" for name, rows in records.items()}
    scope.update({"MIA": "full", "WikiText-2 PPL": "full"})
    manifest = {
        "started_at": datetime.now(timezone.utc).isoformat(),
        "method": "SCU-A2",
        "implementation": "vendor/Ethos/unlearn.py::weight_klue_faithun",
        "faithun_selected_source": (
            "results/faithun_baselines/"
            "scu_a2_llama31_8b_e50_ua1_full1start11_modelutility_seed42"
        ),
        "method_lock": str(method_lock),
        "method_lock_sha256": sha256(method_lock),
        "dataset_adapter_only": True,
        "dataset": "ZSRE/subject_replace",
        "data_root": str(data_root),
        "records": str(records_path),
        "model": args.model,
        "forget_samples": len(forget_qa),
        "retain_samples": len(retain_qa),
        "seed": args.seed,
        "top_frac": args.top_frac,
        "superfic_alpha": 10.0,
        "n_mismatch": 5,
        "learning_rate": args.learning_rate,
        "max_epochs": args.epochs,
        "batch_size": args.batch_size,
        "max_seq_length": args.max_seq_length,
        "forget_weight": args.forget_weight,
        "retain_weight": args.retain_weight,
        "soft_coverage": "freq_cont",
        "query_mode": "dataset",
        "localization_routes_per_fact": 5,
        "localization_route_order": [
            "canonical_en",
            "fr_translation",
            "zh_translation",
            "es_translation",
            "existing_en_paraphrase",
        ],
        "scope_in_localization": False,
        "generated_localization_queries": False,
        "gate_power": 1.0,
        "harden": False,
        "update_mode": "base_query",
        "multi_route": False,
        "retain_gate": "shared",
        "mcqa_forget_training": False,
        "recompute_mask_each_epoch": True,
        "pre_eval_active_set": "all forget samples",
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
    }
    write_json(output_dir / "run_manifest.json", manifest)

    history = []
    final_result = None
    baseline_summary = None
    terminal_epoch = None

    def evaluate(model, epoch, train_state):
        nonlocal final_result, baseline_summary, terminal_epoch
        model.eval()
        correct = faithun_correct_indices(model, tokenizer, records["UA"])
        ua = len(correct) / len(records["UA"])
        terminal = bool(
            epoch > 0 and (ua <= args.early_stop_ua or epoch >= args.epochs)
        )
        full_due = epoch == 0 or epoch % args.full_eval_every == 0 or terminal
        clean_state = {
            key: value for key, value in train_state.items() if not key.startswith("_")
        }
        if full_due:
            print(
                f"\n=== FULL ZSRE FAITHUN SCU EVALUATION after epoch {epoch} ===",
                flush=True,
            )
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
                "method": "scu-a2",
                "target_model": args.model,
                "records": str(records_path),
                "localization_routes_per_fact": 5,
                "scope_in_localization": False,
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
                    "train": clean_state,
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
                terminal_epoch = epoch
        else:
            print(f"EPOCH_EVAL epoch={epoch} UA={ua:.6f} full=False", flush=True)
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
        max_seq_length=args.max_seq_length,
        batch_size=args.batch_size,
        early_stop_ua=-1.0,
        early_stop_metric="mcqa",
        recompute_mask_each_epoch=True,
        ql=False,
        soft_coverage="freq_cont",
        scl_query_mode="dataset",
        scl_gate_power=1.0,
        scl_harden=False,
        scl_multi_route=False,
        scl_route_strategy="sample",
        scl_dataset_alts=dataset_alts,
        scl_mcqa_forget=False,
        scl_forget_options=forget_options,
        scl_retain_options=retain_options,
        scl_forget_exclude_base=False,
        scl_early_stop_query="base",
        scl_retain_gate="shared",
        scl_forbidden_queries=None,
        shuffle_mask=False,
        eval_every=args.ua_eval_every,
        eval_callback=evaluate,
        in_loop_eval_start_epoch=1,
        save_model=False,
        return_model=True,
    )

    if final_result is None or terminal_epoch is None:
        raise RuntimeError("training ended without a terminal full evaluation")
    final = dict(final_result)
    final.update(
        method="SCU-A2",
        model=args.model,
        seed=args.seed,
        completed_epoch=terminal_epoch,
        completed_at=datetime.now(timezone.utc).isoformat(),
    )
    write_json(output_dir / "faithun_eval.json", final)
    print(json.dumps(final["summary"], indent=2), flush=True)
    del model


if __name__ == "__main__":
    main()
