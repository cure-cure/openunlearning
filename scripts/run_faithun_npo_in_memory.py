#!/usr/bin/env python3
"""Run Open-Unlearning NPO on FaithUn with ETHOS periodic evaluation."""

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
from forget_attack_adapters import add_attack_args, terminal_attacks, faithun_data
from trainer.utils import compute_dpo_loss, seed_everything  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--data-dir", default=str(ETHOS / "faithun" / "dataset"))
    parser.add_argument(
        "--output-dir",
        default=str(ROOT / "results" / "faithun_baselines" / "npo_llama31_8b_seed42"),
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
    parser.add_argument("--full-eval-every", type=int, default=3)
    parser.add_argument("--early-stop-ua", type=float, default=0.33)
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
        "method": "NPO",
        "implementation": "src/trainer/unlearn/npo.py + src/trainer/utils.py::compute_dpo_loss",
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
        "early_stop_metric": "33-question MCQA UA",
        "early_stop_ua": args.early_stop_ua,
        "periodic_eval_scope": {
            "UA": "33/33", "UA+": "99/99", "UA-": "33/33",
            "TA": "464/464", "SA": "72/72",
            "MA_forget": "89/89", "MA_test": "1209/1209",
            "MIA": "full", "WikiText-2 PPL": "full",
        },
        "model_utility": {
            "name": "baseline_normalized_capped_geometric_mean",
            "components": ["TA_faithun", "SA_faithun", "MA_test_faithun"],
            "formula": "prod(min(metric / epoch0_metric, 1.0)) ** (1/3)",
            "selection_only": True,
            "early_stop": False,
        },
        "save_full_model": False,
    }
    (output_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    device = torch.device("cuda")
    print("Loading trainable model...")
    model = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, torch_dtype=torch.bfloat16,
    ).to(device)
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    print("Loading frozen NPO reference model...")
    ref_model = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, torch_dtype=torch.bfloat16,
    ).to(device)
    ref_model.config.use_cache = False
    ref_model.eval()
    for param in ref_model.parameters():
        param.requires_grad_(False)

    import bitsandbytes as bnb
    optimizer = bnb.optim.PagedAdamW32bit(model.parameters(), lr=args.learning_rate)
    history = []
    final_metrics = None
    utility_baseline = None
    extra_metrics_config = {
        "mia": {"batch_size": 8, "max_length": 256, "bootstrap_samples": 2000},
        "wikitext2_ppl": {"max_length": 1024, "stride": 512, "max_tokens": None},
    }

    baseline = json.loads(args.baseline.read_text()) if args.baseline else None

    def evaluate(epoch, train_state):
        nonlocal baseline
        nonlocal final_metrics, utility_baseline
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
            utility_keys = ("TA_faithun", "SA_faithun", "MA_test_faithun")
            if epoch == 0:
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
                (utility_ratios[0] * utility_ratios[1] * utility_ratios[2])
                ** (1.0 / 3.0)
            )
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
            batch_idx = indices[start:start + args.batch_size]
            f_chunk = [forget_qa[i] for i in batch_idx]
            r_chunk = [retain_qa[(start + j) % len(retain_qa)] for j in range(len(batch_idx))]
            r_batch = ul._klue_build_answer_batch(
                tokenizer, [q for q, _ in r_chunk], [a for _, a in r_chunk],
                device, args.max_seq_length,
            )
            if views:
                npo_loss, retain_loss, loss = multi_update(
                    "npo", args, model, optimizer, tokenizer, ul._klue_build_answer_batch,
                    [views[pair] for pair in f_chunk], r_batch, reference=ref_model,
                )
            else:
                f_batch = ul._klue_build_answer_batch(
                    tokenizer, [q for q, _ in f_chunk], [a for _, a in f_chunk],
                    device, args.max_seq_length,
                )
                npo_loss, _ = compute_dpo_loss(
                    model=model, ref_model=ref_model, win_inputs=None,
                    lose_inputs=f_batch, beta=args.beta,
                )
                retain_loss = model(**r_batch).loss
                loss = args.gamma * npo_loss + args.alpha * retain_loss
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"non-finite loss at epoch {epoch}, step {steps + 1}")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            npo_sum += float(npo_loss.detach())
            retain_sum += float(retain_loss.detach())
            total_sum += float(loss.detach())
            steps += 1
        completed_epoch = epoch
        state = {
            "npo_loss": npo_sum / steps, "retain_loss": retain_sum / steps,
            "total_loss": total_sum / steps, "steps": steps,
            "max_cuda_gib": torch.cuda.max_memory_allocated() / 2**30,
        }
        print(f"NPO-FaithUn epoch {epoch}/{args.epochs}: {state}", flush=True)
        if epoch % args.eval_every == 0:
            terminal = evaluate(epoch, state)
            if terminal:
                print(
                    f"NPO-FaithUn terminal epoch: {epoch}", flush=True
                )
                break

    if final_metrics is None:
        raise RuntimeError("training ended without a terminal full evaluation")
    final = dict(final_metrics)
    final.update(method="NPO", model=args.model, seed=args.seed,
                 completed_epoch=completed_epoch,
                 completed_at=datetime.now(timezone.utc).isoformat())
    (output_dir / "faithun_eval.json").write_text(json.dumps(final, indent=2), encoding="utf-8")
    if args.attacks:
        data = faithun_data(data_dir, seed=args.seed)
        if views:
            data.training_questions.update(q for group in views.values() for q, _ in group)
        terminal_attacks(args, model, tokenizer, data, output_dir, original=ref_model)
    print(json.dumps(final, indent=2), flush=True)


if __name__ == "__main__":
    main()
