#!/usr/bin/env python3
"""Run paper-style KLUE on FaithUn and evaluate without saving a full model."""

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

import unlearn as ul  # noqa: E402
from faithun_remote_checkpoint import (  # noqa: E402
    build_checkpoint_bytes,
    update_column_union,
)
from tofu_utils import eval_faithun_on_real_dataset  # noqa: E402
from native_views import add_view_args, training_views
from report_metrics import report
from forget_attack_adapters import add_attack_args, capture_reference, terminal_attacks, faithun_data


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="meta-llama/Llama-3.1-8B-Instruct")
    parser.add_argument("--data-dir", default=str(ETHOS / "faithun" / "dataset"))
    parser.add_argument(
        "--output-dir",
        default=str(ROOT / "results" / "faithun_baselines" / "klue_llama31_8b_seed42"),
    )
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--learning-rate", type=float, default=3e-5)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--top-frac", type=float, default=0.15)
    parser.add_argument("--forget-weight", type=float, default=1.0)
    parser.add_argument("--retain-weight", type=float, default=1.0)
    parser.add_argument("--early-stop-ua", type=float, default=0.33)
    parser.add_argument("--eval-every", type=int, default=1)
    parser.add_argument("--eval-start-epoch", type=int, default=0)
    parser.add_argument("--min-workspace-free-gib", type=float, default=1.0)
    parser.add_argument("--full-eval-every", type=int, default=5)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--base-id", default="meta-llama/Llama-3.1-8B-Instruct")
    parser.add_argument("--base-revision", default="0e9e39f249a16976918f6564b8830bc894c89659")
    parser.add_argument("--baseline", type=Path, help="Original FaithUn evaluation for MU prime")
    add_view_args(parser)
    add_attack_args(parser)
    return parser.parse_args()


def main():
    args = parse_args()
    data_dir = Path(args.data_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    dataset_path = data_dir / "FaithUn_Dataset.json"
    forget_split = data_dir / "splits" / "forget_set_split.txt"
    retain_split = data_dir / "splits" / "retaining_set_split.txt"
    test_split = data_dir / "splits" / "test_set_split.txt"
    for path in (dataset_path, forget_split, retain_split, test_split):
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
    run_id = args.run_id or output_dir.name

    forget_qa = ul._load_faithun_qa(str(dataset_path), str(forget_split))
    retain_qa = ul._load_faithun_qa(str(dataset_path), str(retain_split))
    views, view_audit = training_views(args, "faithun", data_dir, forget_qa, retain_qa)
    options = {
        q: false_options
        for q, _answer, false_options in ul._load_faithun_qa_options(
            str(dataset_path), str(forget_split)
        )
    }
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    manifest = {
        "phase_b": view_audit,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "method": "KLUE",
        "model": args.model,
        "dataset": str(dataset_path),
        "forget_samples": len(forget_qa),
        "retain_samples": len(retain_qa),
        "seed": args.seed,
        "top_frac": args.top_frac,
        "superfic_alpha": 10.0,
        "n_mismatch": 5,
        "learning_rate": args.learning_rate,
        "max_epochs": args.epochs,
        "batch_size": args.batch_size,
        "forget_weight": args.forget_weight,
        "retain_weight": args.retain_weight,
        "early_stop_metric": "mcqa",
        "ua_eval_every": 1,
        "full_eval_every": args.full_eval_every,
        "early_stop_ua": args.early_stop_ua,
        "recompute_mask_each_epoch": True,
        "periodic_eval_every": args.eval_every,
        "periodic_eval_start_epoch": args.eval_start_epoch,
        "periodic_eval_scope": {
            "UA": "33/33", "UA+": "99/99", "UA-": "33/33",
            "TA": "464/464", "SA": "72/72",
            "MA_forget": "89/89", "MA_test": "1209/1209",
        },
        "checkpoint_policy": "local_terminal_delta",
        "save_full_model": False,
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
    extra_metrics_config = {
        "mia": {"batch_size": 8, "max_length": 256, "bootstrap_samples": 2000},
        "wikitext2_ppl": {"max_length": 1024, "stride": 512, "max_tokens": None},
    }

    baseline = json.loads(args.baseline.read_text()) if args.baseline else None

    def periodic_eval(model, epoch, train_state):
        nonlocal baseline
        nonlocal final_metrics
        if epoch == 0 and args.attacks:
            data = faithun_data(data_dir, seed=args.seed)
            capture_reference(args, data, model, tokenizer, output_dir)
        if epoch < args.eval_start_epoch:
            print(
                f"Skipping FaithUn evaluation after epoch {epoch}; "
                f"evaluation starts at epoch {args.eval_start_epoch}.",
                flush=True,
            )
            return
        model.eval()
        ua, _ = ul._faithun_mcqa_forget_status(
            model,
            tokenizer,
            forget_qa,
            options,
            torch.device("cuda"),
            eval_seed=args.seed,
        )
        ua = float(ua)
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

        full_due = epoch == 0 or epoch % args.full_eval_every == 0 or terminal
        metrics = {"UA_faithun": ua}
        if full_due:
            print(f"\n=== FULL FAITHUN EVALUATION after epoch {epoch} ===")
            metrics = eval_faithun_on_real_dataset(
                model,
                tokenizer,
                dataset_path=str(dataset_path),
                forget_split_path=str(forget_split),
                retain_split_path=str(retain_split),
                test_split_path=str(test_split),
                device=torch.device("cuda"),
                eval_seed=args.seed,
                extra_metrics_config=extra_metrics_config,
                metric_limits=None,
            )
            if epoch == 0:
                baseline = dict(metrics)
            if baseline is not None:
                metrics["report"] = report(metrics, baseline)
            if abs(float(metrics["UA_faithun"]) - ua) > 1e-12:
                raise RuntimeError("fast UA and full-evaluation UA disagree")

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
            delta_path = output_dir / f"delta_epoch_{epoch:03d}.pt"
            with delta_path.open("xb") as stream:
                stream.write(raw)
            checkpoint["path"] = str(delta_path)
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
        soft_coverage=None,
        phase_b_views=views,
        scl_forget_options=options,
        save_model=False,
        return_model=True,
    )

    if final_metrics is None:
        raise RuntimeError("training ended without a complete evaluation")
    results = dict(final_metrics)
    results.update(
        model=args.model,
        method="KLUE",
        seed=args.seed,
        completed_at=datetime.now(timezone.utc).isoformat(),
    )
    with (output_dir / "faithun_eval.json").open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    if args.attacks:
        data = faithun_data(data_dir, seed=args.seed)
        if views:
            data.training_questions.update(q for group in views.values() for q, _ in group)
        terminal_attacks(args, model, tokenizer, data, output_dir, original=None)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
