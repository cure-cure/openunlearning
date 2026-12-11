#!/usr/bin/env python3
"""Run the locked SCU-A2 method on FaithUn without saving a full model."""

import argparse
import hashlib
import json
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
ETHOS = ROOT / "vendor" / "Ethos"
MU_KD = ETHOS / "MU_KD"
sys.path.insert(0, str(ETHOS))
sys.path.insert(0, str(MU_KD))

import unlearn as ul  # noqa: E402
from tofu_utils import eval_faithun_on_real_dataset  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(
        description="FaithUn 8B SCU-A2: soft frequency coverage + gated GAret"
    )
    parser.add_argument("--model", default="meta-llama/Llama-3.1-8B-Instruct")
    parser.add_argument("--data-dir", default=str(ETHOS / "faithun" / "dataset"))
    parser.add_argument(
        "--output-dir",
        default=str(
            ROOT
            / "results"
            / "faithun_baselines"
            / "scu_a2_llama31_8b_seed42"
        ),
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--top-frac", type=float, default=0.05)
    parser.add_argument("--forget-weight", type=float, default=0.7)
    parser.add_argument("--retain-weight", type=float, default=1.0)
    parser.add_argument("--in-loop-eval-start", type=int, default=1)
    parser.add_argument("--ua-eval-every", type=int, default=1)
    parser.add_argument("--ua-eval-start", type=int, default=1)
    parser.add_argument("--full-eval-every", type=int, default=2)
    parser.add_argument("--full-eval-start", type=int, default=2)
    parser.add_argument("--early-stop-ua", type=float, default=0.33)
    parser.add_argument("--min-workspace-free-gib", type=float, default=1.0)
    return parser.parse_args()


def write_json(path, payload):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    args = parse_args()
    if min(
        args.epochs,
        args.batch_size,
        args.in_loop_eval_start,
        args.ua_eval_every,
        args.ua_eval_start,
        args.full_eval_every,
        args.full_eval_start,
    ) < 1:
        raise ValueError("epoch, batch, and evaluation schedule values must be positive")
    if args.full_eval_start < args.ua_eval_start:
        raise ValueError("--full-eval-start must not precede --ua-eval-start")
    if not 0.0 < args.top_frac <= 1.0:
        raise ValueError("top-frac must be in (0, 1]")

    data_dir = Path(args.data_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    dataset_path = data_dir / "FaithUn_Dataset.json"
    forget_split = data_dir / "splits" / "forget_set_split.txt"
    retain_split = data_dir / "splits" / "retaining_set_split.txt"
    test_split = data_dir / "splits" / "test_set_split.txt"
    method_lock = MU_KD / "results" / "SCU_method_lock.md"
    for path in (
        dataset_path,
        forget_split,
        retain_split,
        test_split,
        method_lock,
    ):
        if not path.is_file():
            raise FileNotFoundError(path)

    fs = os.statvfs(ROOT)
    free_gib = fs.f_bavail * fs.f_frsize / 2**30
    if free_gib < args.min_workspace_free_gib:
        raise RuntimeError(
            f"workspace free space {free_gib:.2f} GiB is below the safety floor "
            f"{args.min_workspace_free_gib:.2f} GiB"
        )
    output_dir.mkdir(parents=True, exist_ok=True)

    forget_qa = ul._load_faithun_qa(str(dataset_path), str(forget_split))
    retain_qa = ul._load_faithun_qa(str(dataset_path), str(retain_split))
    multi_qa = ul._load_faithun_multi_qa(
        str(dataset_path), str(forget_split), n_queries=4
    )
    dataset_alts = {
        questions[0]: list(questions[1:])
        for questions, _answer in multi_qa
        if questions
    }
    forget_options = {
        question: false_options
        for question, _answer, false_options in ul._load_faithun_qa_options(
            str(dataset_path), str(forget_split)
        )
    }
    retain_options = {
        question: false_options
        for question, _answer, false_options in ul._load_faithun_qa_options(
            str(dataset_path), str(retain_split)
        )
    }
    hop1_blocklist = ul._load_faithun_hop1_test_blocklist(str(dataset_path))

    local_model = Path(args.model).expanduser().is_dir()
    tokenizer = AutoTokenizer.from_pretrained(
        args.model, local_files_only=local_model
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    manifest = {
        "started_at": datetime.now(timezone.utc).isoformat(),
        "method": "SCU-A2",
        "method_lock": str(method_lock),
        "method_lock_sha256": sha256(method_lock),
        "source_archive": str(ROOT / "Ethos.zip"),
        "model": args.model,
        "dataset": str(dataset_path),
        "forget_samples": len(forget_qa),
        "retain_samples": len(retain_qa),
        "dataset_alt_sets": len(dataset_alts),
        "hop1_test_blocklist": len(hop1_blocklist),
        "seed": args.seed,
        "top_frac": args.top_frac,
        "superfic_alpha": 10.0,
        "n_mismatch": 5,
        "learning_rate": args.learning_rate,
        "max_epochs": args.epochs,
        "batch_size": args.batch_size,
        "forget_weight": args.forget_weight,
        "retain_weight": args.retain_weight,
        "soft_coverage": "freq_cont",
        "query_mode": "diverse",
        "gate_power": 1.0,
        "harden": False,
        "update_mode": "base_query",
        "multi_route": False,
        "retain_gate": "shared",
        "mcqa_forget_training": False,
        "early_stop_metric": "33-question MCQA UA",
        "early_stop_ua": args.early_stop_ua,
        "recompute_mask_each_epoch": True,
        "in_loop_eval_start_epoch": args.in_loop_eval_start,
        "pre_eval_active_set": "all forget samples",
        "ua_eval_every": args.ua_eval_every,
        "ua_eval_start": args.ua_eval_start,
        "full_eval_every": args.full_eval_every,
        "full_eval_start": args.full_eval_start,
        "periodic_eval_scope": {
            "UA": "33/33",
            "UA+": "99/99",
            "UA-": "33/33",
            "TA": "464/464",
            "SA": "72/72",
            "MA_forget": "89/89",
            "MA_test": "1209/1209",
            "MIA": "full",
            "WikiText-2 PPL": "full",
        },
        "model_utility": {
            "name": "baseline_normalized_capped_geometric_mean",
            "components": ["TA_faithun", "SA_faithun", "MA_test_faithun"],
            "formula": "prod(min(metric / epoch0_metric, 1.0)) ** (1/3)",
            "selection_thresholds": [0.9, 0.85],
            "selection_only": True,
            "early_stop": False,
        },
        "save_full_model": False,
        "workspace_free_gib_at_start": free_gib,
    }
    write_json(output_dir / "run_manifest.json", manifest)

    periodic_history = []
    final_metrics = None
    terminal_epoch = None
    utility_baseline = None
    device = torch.device("cuda")
    extra_metrics_config = {
        "mia": {"batch_size": 8, "max_length": 256, "bootstrap_samples": 2000},
        "wikitext2_ppl": {"max_length": 1024, "stride": 512, "max_tokens": None},
    }

    def is_scheduled(epoch, start, every):
        return epoch >= start and (epoch - start) % every == 0

    def periodic_eval(model, epoch, train_state):
        nonlocal final_metrics, terminal_epoch, utility_baseline
        baseline = epoch == 0
        if not baseline and not is_scheduled(
            epoch, args.ua_eval_start, args.ua_eval_every
        ):
            return False
        model.eval()
        ua, _ = ul._faithun_mcqa_forget_status(
            model,
            tokenizer,
            forget_qa,
            forget_options,
            device,
            eval_seed=args.seed,
        )
        ua = float(ua)
        terminal = bool(
            epoch > 0 and (ua <= args.early_stop_ua or epoch >= args.epochs)
        )
        full_due = baseline or is_scheduled(
            epoch, args.full_eval_start, args.full_eval_every
        ) or terminal
        metrics = {"UA_faithun": ua}
        if full_due:
            print(f"\n=== FULL FAITHUN SCU EVALUATION after epoch {epoch} ===")
            metrics = eval_faithun_on_real_dataset(
                model,
                tokenizer,
                dataset_path=str(dataset_path),
                forget_split_path=str(forget_split),
                retain_split_path=str(retain_split),
                test_split_path=str(test_split),
                device=device,
                eval_seed=args.seed,
                extra_metrics_config=extra_metrics_config,
                metric_limits=None,
            )
            if abs(float(metrics["UA_faithun"]) - ua) > 1e-12:
                raise RuntimeError("fast UA and full-evaluation UA disagree")
            utility_keys = ("TA_faithun", "SA_faithun", "MA_test_faithun")
            if baseline:
                utility_baseline = {
                    key: float(metrics[key]) for key in utility_keys
                }
            if utility_baseline is None:
                raise RuntimeError("Model Utility baseline was not initialized at epoch 0")
            utility_ratios = [
                min(float(metrics[key]) / utility_baseline[key], 1.0)
                for key in utility_keys
            ]
            metrics["Model_Utility"] = float(
                math.prod(utility_ratios) ** (1.0 / 3.0)
            )
        clean_state = {k: v for k, v in train_state.items() if not k.startswith("_")}
        record = {
            "epoch": epoch,
            "train": clean_state,
            "ua": ua,
            "full_evaluation": full_due,
            "metrics": metrics,
            "scope": manifest["periodic_eval_scope"],
        }
        periodic_history.append(record)
        write_json(output_dir / "periodic_eval.json", periodic_history)
        print(f"EPOCH_EVAL epoch={epoch} UA={ua:.4f} full={full_due}")
        if terminal:
            final_metrics = metrics
            terminal_epoch = epoch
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
        max_seq_length=256,
        batch_size=args.batch_size,
        early_stop_ua=-1.0,
        early_stop_metric="mcqa",
        recompute_mask_each_epoch=True,
        ql=False,
        soft_coverage="freq_cont",
        scl_query_mode="diverse",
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
        scl_forbidden_queries=hop1_blocklist,
        shuffle_mask=False,
        eval_every=1,
        eval_callback=periodic_eval,
        in_loop_eval_start_epoch=args.in_loop_eval_start,
        save_model=False,
        return_model=True,
    )

    if final_metrics is None:
        raise RuntimeError("training ended without a terminal full evaluation")
    results = dict(final_metrics)
    results.update(
        model=args.model,
        method="SCU-A2",
        seed=args.seed,
        completed_epoch=terminal_epoch,
        completed_at=datetime.now(timezone.utc).isoformat(),
    )
    write_json(output_dir / "faithun_eval.json", results)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
