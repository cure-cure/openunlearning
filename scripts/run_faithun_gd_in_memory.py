#!/usr/bin/env python3
"""Run src GradDiff (GD) on FaithUn with ETHOS periodic evaluation."""

import argparse
import json
import os
import random
import sys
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
from tofu_utils import eval_faithun_on_real_dataset  # noqa: E402
from native_views import add_view_args, training_views
from report_metrics import report
from baseline_updates import multi_update
from forget_attack_adapters import add_attack_args, capture_reference, terminal_attacks, faithun_data
from trainer.unlearn.grad_diff import GradDiff  # noqa: E402
from trainer.utils import seed_everything  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--data-dir", default=str(ETHOS / "faithun" / "dataset"))
    parser.add_argument(
        "--output-dir",
        default=str(ROOT / "results" / "faithun_baselines" / "gd_llama31_8b_seed42_a2"),
    )
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-seq-length", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gamma", type=float, default=1.0)
    parser.add_argument("--alpha", type=float, default=2.0)
    parser.add_argument("--eval-every", type=int, default=1)
    parser.add_argument("--full-eval-every", type=int, default=5)
    parser.add_argument("--early-stop-ua", type=float, default=0.33)
    parser.add_argument(
        "--only-full-eval-epoch",
        type=int,
        default=None,
        help=(
            "Disable every other evaluation and run one full evaluation at this epoch."
        ),
    )
    parser.add_argument("--baseline", type=Path, help="Original FaithUn evaluation for MU prime")
    add_view_args(parser)
    add_attack_args(parser)
    return parser.parse_args()


def main():
    args = parse_args()
    seed_everything(args.seed)
    data_dir = Path(args.data_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.only_full_eval_epoch is not None and not (
        1 <= args.only_full_eval_epoch <= args.epochs
    ):
        raise ValueError("--only-full-eval-epoch must be between 1 and --epochs")
    dataset_path = data_dir / "FaithUn_Dataset.json"
    forget_split = data_dir / "splits" / "forget_set_split.txt"
    retain_split = data_dir / "splits" / "retaining_set_split.txt"
    test_split = data_dir / "splits" / "test_set_split.txt"
    for path in (dataset_path, forget_split, retain_split, test_split):
        if not path.is_file():
            raise FileNotFoundError(path)

    forget_qa = ul._load_faithun_qa(str(dataset_path), str(forget_split))
    forget_options = {
        question: false_options
        for question, _answer, false_options in ul._load_faithun_qa_options(
            str(dataset_path), str(forget_split)
        )
    }
    retain_qa = ul._load_faithun_qa(str(dataset_path), str(retain_split))
    views, view_audit = training_views(args, "faithun", data_dir, forget_qa, retain_qa)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    manifest = {
        "phase_b": view_audit,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "method": "GD (GradDiff)",
        "implementation": "src/trainer/unlearn/grad_diff.py::GradDiff.compute_loss",
        "model": args.model,
        "forget_samples": len(forget_qa),
        "retain_samples": len(retain_qa),
        "seed": args.seed,
        "gamma": args.gamma,
        "alpha": args.alpha,
        "retain_loss_type": "NLL",
        "learning_rate": args.learning_rate,
        "batch_size": args.batch_size,
        "max_seq_length": args.max_seq_length,
        "max_epochs": args.epochs,
        "optimizer": "bitsandbytes.PagedAdamW32bit",
        "ua_eval_every": (
            None if args.only_full_eval_epoch is not None else args.eval_every
        ),
        "full_eval_every": (
            None if args.only_full_eval_epoch is not None else args.full_eval_every
        ),
        "early_stop_metric": (
            None if args.only_full_eval_epoch is not None else "33-question MCQA UA"
        ),
        "early_stop_ua": (
            None if args.only_full_eval_epoch is not None else args.early_stop_ua
        ),
        "only_full_eval_epoch": args.only_full_eval_epoch,
        "periodic_eval_scope": {
            "UA": "33/33", "UA+": "99/99", "UA-": "33/33",
            "TA": "464/464", "SA": "72/72",
            "MA_forget": "89/89", "MA_test": "1209/1209",
            "MIA": "full", "WikiText-2 PPL": "full",
        },
        "save_full_model": False,
    }
    (output_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    device = torch.device("cuda")
    print("Loading trainable GD model...")
    model = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, torch_dtype=torch.bfloat16,
    ).to(device)
    model.config.use_cache = False
    if args.attacks:
        attack_data = faithun_data(data_dir, seed=args.seed)
        capture_reference(args, attack_data, model, tokenizer, output_dir)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    gd = object.__new__(GradDiff)
    gd.gamma = args.gamma
    gd.alpha = args.alpha
    gd.retain_loss_type = "NLL"
    gd.ref_model = None
    import bitsandbytes as bnb
    optimizer = bnb.optim.PagedAdamW32bit(model.parameters(), lr=args.learning_rate)
    history = []
    final_metrics = None
    extra_metrics_config = {
        "mia": {"batch_size": 8, "max_length": 256, "bootstrap_samples": 2000},
        "wikitext2_ppl": {"max_length": 1024, "stride": 512, "max_tokens": None},
    }

    baseline = json.loads(args.baseline.read_text()) if args.baseline else None

    def evaluate(epoch, train_state):
        nonlocal baseline
        nonlocal final_metrics
        model.eval()
        if args.only_full_eval_epoch is not None:
            if epoch != args.only_full_eval_epoch:
                raise RuntimeError("evaluation called outside the scheduled epoch")
            print(f"\n=== FULL FAITHUN EVALUATION after epoch {epoch} ===", flush=True)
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
            if baseline is not None:
                metrics["report"] = report(metrics, baseline)
            ua = float(metrics["UA_faithun"])
            record = {
                "epoch": epoch,
                "train": train_state,
                "ua": ua,
                "full_evaluation": True,
                "metrics": metrics,
                "scope": manifest["periodic_eval_scope"],
            }
            history.append(record)
            (output_dir / "periodic_eval.json").write_text(
                json.dumps(history, indent=2), encoding="utf-8"
            )
            print(f"EPOCH_EVAL epoch={epoch} UA={ua:.4f} full=True", flush=True)
            final_metrics = metrics
            return False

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
        full_due = epoch == 0 or epoch % args.full_eval_every == 0 or terminal
        metrics = {"UA_faithun": ua}
        if full_due:
            print(f"\n=== FULL FAITHUN EVALUATION after epoch {epoch} ===", flush=True)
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
            if epoch == 0:
                baseline = dict(metrics)
            if baseline is not None:
                metrics["report"] = report(metrics, baseline)
            if abs(float(metrics["UA_faithun"]) - ua) > 1e-12:
                raise RuntimeError("fast UA and full-evaluation UA disagree")
        record = {
            "epoch": epoch,
            "train": train_state,
            "ua": ua,
            "full_evaluation": full_due,
            "metrics": metrics,
            "scope": manifest["periodic_eval_scope"],
        }
        history.append(record)
        (output_dir / "periodic_eval.json").write_text(
            json.dumps(history, indent=2), encoding="utf-8"
        )
        print(f"EPOCH_EVAL epoch={epoch} UA={ua:.4f} full={full_due}", flush=True)
        if terminal:
            final_metrics = metrics
        return terminal

    if args.only_full_eval_epoch is None:
        evaluate(0, {"forget_loss": None, "retain_loss": None, "total_loss": None})
    rng = random.Random(args.seed)
    completed_epoch = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        indices = list(range(len(forget_qa)))
        rng.shuffle(indices)
        forget_sum = retain_sum = total_sum = 0.0
        steps = 0
        for start in range(0, len(indices), args.batch_size):
            batch_idx = indices[start:start + args.batch_size]
            f_chunk = [forget_qa[i] for i in batch_idx]
            r_chunk = [retain_qa[(start + j) % len(retain_qa)] for j in range(len(batch_idx))]
            r_batch = ul._klue_build_answer_batch(
                tokenizer, [q for q, _ in r_chunk], [a for _, a in r_chunk],
                device, args.max_seq_length,
            )
            if views:
                forget_loss, retain_loss, loss = multi_update(
                    "gd", args, model, optimizer, tokenizer, ul._klue_build_answer_batch,
                    [views[pair] for pair in f_chunk], r_batch,
                )
            else:
                f_batch = ul._klue_build_answer_batch(
                    tokenizer, [q for q, _ in f_chunk], [a for _, a in f_chunk],
                    device, args.max_seq_length,
                )
                loss, forget_outputs = gd.compute_loss(
                    model, {"forget": f_batch, "retain": r_batch}, return_outputs=True
                )
                forget_loss = -forget_outputs.loss
                retain_loss = (loss - args.gamma * forget_loss) / args.alpha
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"non-finite loss at epoch {epoch}, step {steps + 1}")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            forget_sum += float(forget_loss.detach())
            retain_sum += float(retain_loss.detach())
            total_sum += float(loss.detach())
            steps += 1
        completed_epoch = epoch
        state = {
            "forget_loss": forget_sum / steps, "retain_loss": retain_sum / steps,
            "total_loss": total_sum / steps, "steps": steps,
            "max_cuda_gib": torch.cuda.max_memory_allocated() / 2**30,
        }
        print(f"GD-FaithUn epoch {epoch}/{args.epochs}: {state}", flush=True)
        if args.only_full_eval_epoch is not None:
            if epoch == args.only_full_eval_epoch:
                evaluate(epoch, state)
                if args.attacks:
                    data = faithun_data(data_dir, seed=args.seed)
                    if views:
                        data.training_questions.update(q for group in views.values() for q, _ in group)
                    terminal_attacks(args, model, tokenizer, data, output_dir)
        elif epoch % args.eval_every == 0:
            terminal = evaluate(epoch, state)
            if terminal:
                print(
                    f"GD-FaithUn terminal epoch: {epoch}", flush=True
                )
                break

    if final_metrics is None:
        raise RuntimeError("training ended without a terminal full evaluation")
    final = dict(final_metrics)
    final.update(method="GD (GradDiff)", model=args.model, seed=args.seed,
                 completed_epoch=completed_epoch,
                 evaluated_epoch=args.only_full_eval_epoch,
                 completed_at=datetime.now(timezone.utc).isoformat())
    (output_dir / "faithun_eval.json").write_text(json.dumps(final, indent=2), encoding="utf-8")
    if args.attacks and args.only_full_eval_epoch is None:
        data = faithun_data(data_dir, seed=args.seed)
        if views:
            data.training_questions.update(q for group in views.values() for q, _ in group)
        terminal_attacks(args, model, tokenizer, data, output_dir, original=None)
    print(json.dumps(final, indent=2), flush=True)


if __name__ == "__main__":
    main()
