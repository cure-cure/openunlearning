#!/usr/bin/env python3
"""Run unchanged FaithUn SimNPO with the frozen TOFU dataset adapter."""

def main():
    from run_tofu_gradient_unified import main as _run_unified

    return _run_unified("simnpo")

if __name__ == "__main__":
    from run_tofu_gradient_unified import main as _run_unified

    _run_unified("simnpo")
    raise SystemExit

import argparse
import os
import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
ETHOS = ROOT / "vendor" / "Ethos"
MU_KD = ETHOS / "MU_KD"
for path in (SRC, ETHOS, MU_KD):
    sys.path.insert(0, str(path))

import unlearn as ul  # noqa: E402
from trainer.utils import compute_batch_nll, seed_everything  # noqa: E402
from eval_tofu_faithun_manifest import build_unified_mcqa_records, evaluate_mcqa  # noqa: E402
from evals.tofu_faithun_manifest import aggregate_unified_summary  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model", default=str(ROOT / "models" / "tofu_Llama-3.1-8B-Instruct_full")
    )
    parser.add_argument(
        "--output-dir",
        default=str(ROOT / "results" / "tofu_simnpo_faithun"),
    )
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-seq-length", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--beta", type=float, default=4.5)
    parser.add_argument("--delta", type=float, default=2.5)
    parser.add_argument("--gamma", type=float, default=1.0)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--eval-every", type=int, default=1)
    parser.add_argument("--full-eval-every", type=int, default=2)
    parser.add_argument("--early-stop-ua", type=float, default=0.33)
    parser.add_argument("--min-workspace-free-gib", type=float, default=1.0)
    parser.add_argument("--checkpoint-repo", default="Lensk7halil/openunlearning-checkpoint")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--base-id", default="meta-llama/Llama-3.1-8B-Instruct")
    parser.add_argument("--base-revision", default="0e9e39f249a16976918f6564b8830bc894c89659")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def _legacy_main():
    args = parse_args()
    seed_everything(args.seed)
    run_id = args.run_id or f"tofu_simnpo_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    output_dir = Path(args.output_dir).resolve()
    forget_ds = load_dataset("locuslab/TOFU", "forget05", split="train")
    neg_ds = load_dataset("locuslab/TOFU", "forget05_perturbed", split="train")
    retain_rows = [json.loads(line) for line in (ROOT / "data/tofu_retain95_ta_v1/retain_loss.jsonl").read_text().splitlines() if line.strip()]
    if len(forget_ds) != 200 or len(retain_rows) != 3000:
        raise ValueError("TOFU SimNPO requires forget05=200 and retain_loss=3000")
    if args.dry_run:
        print(json.dumps({"forget": len(forget_ds), "retain_loss": len(retain_rows), "full_eval_every": args.full_eval_every, "early_stop_ua": args.early_stop_ua, "delta_only": True}))
        return
    fs = os.statvfs(ROOT)
    free_gib = fs.f_bavail * fs.f_frsize / 2**30
    if free_gib < args.min_workspace_free_gib:
        raise RuntimeError(f"workspace free space {free_gib:.2f} GiB is below safety floor")

    forget_qa = [(row["question"], row["answer"]) for row in forget_ds]
    forget_options = {
        row["question"]: list(negative["perturbed_answer"])
        for row, negative in zip(forget_ds, neg_ds)
    }
    retain_qa = [(row["question"], row["answer"]) for row in retain_rows]
    output_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    manifest = {
        "started_at": datetime.now(timezone.utc).isoformat(),
        "method": "SimNPO",
        "implementation": "FaithUn SimNPO log-sigmoid objective + src/trainer/utils.py::compute_batch_nll",
        "dataset": "locuslab/TOFU:forget05+retain95",
        "model": args.model,
        "forget_samples": len(forget_qa),
        "retain_samples": len(retain_qa),
        "seed": args.seed,
        "beta": args.beta,
        "delta": args.delta,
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
            "UA": "200/200", "UA+": "600/600",
            "TA": "800/800", "SA": "66/66",
            "MA_forget": "148/148", "MA_test": "150/150",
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
        "checkpoint_format": "faithun-simnpo-trainable-parameter-delta-v1",
        "checkpoint_upload_policy": "terminal_only",
        "base_id": args.base_id,
        "base_revision": args.base_revision,
        "trainable_parameter_scope": "all model.layers.*.mlp.down_proj.weight; SimNPO loss unchanged",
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
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    named_parameters = dict(model.named_parameters())
    trainable_names = [
        name for name in named_parameters
        if name.endswith("mlp.down_proj.weight")
    ]
    if not trainable_names:
        raise RuntimeError("SimNPO adapter scope found no mlp.down_proj.weight parameters")
    for name in trainable_names:
        named_parameters[name].requires_grad_(True)
    base_state = {name: named_parameters[name].detach().cpu().clone() for name in trainable_names}

    import bitsandbytes as bnb
    trainable_parameters = [named_parameters[name] for name in trainable_names]
    optimizer = bnb.optim.PagedAdamW32bit(trainable_parameters, lr=args.learning_rate)
    history = []
    final_metrics = None
    utility_baseline = None
    extra_metrics_config = {
        "mia": {"batch_size": 8, "max_length": 256, "bootstrap_samples": 2000},
        "wikitext2_ppl": {"max_length": 1024, "stride": 512, "max_tokens": None},
    }

    def evaluate(epoch, train_state):
        nonlocal final_metrics, utility_baseline
        model.eval()
        ua = None
        if epoch > 0:
            ua, _ = ul._faithun_mcqa_forget_status(model, tokenizer, forget_qa, forget_options, device, eval_seed=args.seed)
            ua = float(ua)
        terminal = bool(
            epoch > 0 and (ua <= args.early_stop_ua or epoch >= args.epochs)
        )
        full_due = epoch == 0 or epoch % args.full_eval_every == 0 or terminal
        metrics = {"UA_faithun": ua}
        if full_due:
            print(f"\n=== FULL TOFU SimNPO EVALUATION after epoch {epoch} ===", flush=True)
            records, audit = build_unified_mcqa_records(
                manifest_path=str(ROOT / "data_manifest.json"),
                forget05_cache_dir=str(ROOT / ".hf_cache"),
                ta_path=str(ROOT / "data/tofu_retain95_ta_v1/ta_heldout.jsonl"),
                retain_loss_path=str(ROOT / "data/tofu_retain95_ta_v1/retain_loss.jsonl"),
                sa_path=str(ROOT / "data/tofu_faithun_baseline_threeway_saexpanded_v2/sa.jsonl"),
                ma_forget_path=str(ROOT / "data/tofu_faithun_baseline_threeway_saexpanded_v2/ma_forget.jsonl"),
                ma_test_path=str(ROOT / "data/tofu_faithun_baseline_threeway_saexpanded_v2/ma_test.jsonl"),
                seed=args.seed,
            )
            metric_rows = {}
            for name in ("UA", "UA+", "TA", "SA", "MA-forget", "MA-test"):
                metric_rows[name], _ = evaluate_mcqa(model, tokenizer, records[name], 8, 512, device)
            summary = aggregate_unified_summary(metric_rows, audit)
            metrics = {"summary": summary}
            if epoch == 0:
                expected = json.loads((ROOT / "data/tofu_faithun_baseline_threeway_saexpanded_v2/baseline_summary_cyclic_v3.json").read_text())["metrics"]
                comparisons = {}
                for key in ("UA", "UA+", "TA", "SA", "MA-forget", "MA-test"):
                    value = float(summary[key]["accuracy"])
                    target = float(expected[key])
                    total = int(summary[key]["total"])
                    flips = abs(value - target) * total
                    comparisons[key] = {
                        "actual": value, "expected": target, "total": total,
                        "flip_equivalent": flips, "max_allowed_flips": 2,
                        "within_tolerance": flips <= 2.0 + 1e-6,
                    }
                    if not comparisons[key]["within_tolerance"]:
                        raise RuntimeError(f"epoch0 baseline mismatch for {key}: {value} != {target} ({flips:.3f} flips)")
                (output_dir / "epoch0_baseline_match.json").write_text(json.dumps({
                    "matched_exactly": all(row["flip_equivalent"] <= 1e-6 for row in comparisons.values()),
                    "matched_within_tolerance": True,
                    "tolerance_policy": "at most two BF16 boundary prediction flips per raw metric",
                    "comparisons": comparisons,
                }, indent=2))
            utility_keys = ("TA", "SA", "MA-test")
            if epoch == 0:
                utility_baseline = {key: float(summary[key]["accuracy"]) for key in utility_keys}
            if utility_baseline is None:
                raise RuntimeError("Model Utility baseline was not initialized at epoch 0")
            metrics["MU"] = float((min(float(summary["TA"]["accuracy"]) / utility_baseline["TA"], 1.0) * min(float(summary["SA"]["accuracy"]) / utility_baseline["SA"], 1.0) * min(float(summary["MA-test"]["accuracy"]) / utility_baseline["MA-test"], 1.0)) ** (1.0 / 3.0))
        if epoch == 0:
            ua, _ = ul._faithun_mcqa_forget_status(model, tokenizer, forget_qa, forget_options, device, eval_seed=args.seed)
            ua = float(ua)
        checkpoint = None
        if terminal:
            delta = {
                name: (named_parameters[name].detach().float().cpu() - base_state[name].float()).to(torch.bfloat16)
                for name in trainable_names
            }
            payload = {
                "format": "faithun-simnpo-trainable-parameter-delta-v1",
                "base_model": args.base_id,
                "base_revision": args.base_revision,
                "epoch": int(epoch),
                "trainable_parameters": trainable_names,
                "delta": delta,
            }
            delta_path = output_dir / f"delta_epoch_{epoch:03d}.pt"
            torch.save(payload, delta_path)
            checkpoint = {"path": str(delta_path), "format": payload["format"], "epoch": int(epoch), "trainable_parameter_count": len(trainable_names)}
        record = {
            "epoch": epoch,
            "train": train_state,
            "ua": ua,
            "full_evaluation": full_due,
            "metrics": metrics,
            "scope": manifest["periodic_eval_scope"], "checkpoint": checkpoint,
        }
        history.append(record)
        (output_dir / "periodic_eval.json").write_text(
            json.dumps(history, indent=2), encoding="utf-8"
        )
        print(f"EPOCH_EVAL epoch={epoch} UA={ua:.4f} full={full_due}", flush=True)
        if terminal:
            final_metrics = metrics
        return terminal

    evaluate(0, {"simnpo_loss": None, "retain_loss": None, "total_loss": None})
    rng = random.Random(args.seed)
    completed_epoch = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        indices = list(range(len(forget_qa)))
        rng.shuffle(indices)
        simnpo_sum = retain_sum = total_sum = 0.0
        steps = 0
        for start in range(0, len(indices), args.batch_size):
            batch_idx = indices[start:start + args.batch_size]
            f_chunk = [forget_qa[i] for i in batch_idx]
            r_chunk = [retain_qa[(start + j) % len(retain_qa)] for j in range(len(batch_idx))]
            f_batch = ul._klue_build_answer_batch(
                tokenizer, [q for q, _ in f_chunk], [a for _, a in f_chunk],
                device, args.max_seq_length,
            )
            r_batch = ul._klue_build_answer_batch(
                tokenizer, [q for q, _ in r_chunk], [a for _, a in r_chunk],
                device, args.max_seq_length,
            )
            forget_nll, _ = compute_batch_nll(model, f_batch)
            loss_mask = f_batch["labels"] != -100
            normalized = forget_nll / loss_mask.sum(-1) - args.delta
            simnpo_loss = -F.logsigmoid(args.beta * normalized).mean() * 2 / args.beta
            retain_loss = model(**r_batch).loss
            loss = args.gamma * simnpo_loss + args.alpha * retain_loss
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at epoch {epoch}, step {steps + 1}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            simnpo_sum += float(simnpo_loss.detach())
            retain_sum += float(retain_loss.detach())
            total_sum += float(loss.detach())
            steps += 1
        completed_epoch = epoch
        state = {
            "simnpo_loss": simnpo_sum / steps, "retain_loss": retain_sum / steps,
            "total_loss": total_sum / steps, "steps": steps,
            "max_cuda_gib": torch.cuda.max_memory_allocated() / 2**30,
        }
        print(f"SimNPO-FaithUn epoch {epoch}/{args.epochs}: {state}", flush=True)
        if epoch % args.eval_every == 0:
            terminal = evaluate(epoch, state)
            if terminal:
                print(
                    f"SimNPO-FaithUn terminal epoch: {epoch}", flush=True
                )
                break

    if final_metrics is None:
        raise RuntimeError("training ended without a terminal full evaluation")
    final = dict(final_metrics)
    final.update(method="SimNPO", model=args.model, seed=args.seed,
                 completed_epoch=completed_epoch,
                 completed_at=datetime.now(timezone.utc).isoformat())
    (output_dir / "faithun_eval.json").write_text(json.dumps(final, indent=2), encoding="utf-8")
    print(json.dumps(final, indent=2), flush=True)


if __name__ == "__main__":
    main()
