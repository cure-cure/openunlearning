#!/usr/bin/env python3
"""Run src RMU on FaithUn with separate UA and full-evaluation schedules."""

import argparse
import json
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
for import_path in (SRC, ETHOS, MU_KD):
    sys.path.insert(0, str(import_path))

import unlearn as ul  # noqa: E402
from tofu_utils import eval_faithun_on_real_dataset  # noqa: E402
from native_views import add_view_args, training_views
from report_metrics import report
from baseline_updates import multi_update
from forget_attack_adapters import add_attack_args, terminal_attacks, faithun_data
from trainer.unlearn.rmu import RMU  # noqa: E402
from trainer.utils import seed_everything  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--data-dir", default=str(ETHOS / "faithun" / "dataset"))
    parser.add_argument(
        "--output-dir",
        default=str(ROOT / "results" / "faithun_baselines" / "rmu_llama31_8b_seed42"),
    )
    parser.add_argument("--epochs", type=int, default=1000)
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
    parser.add_argument("--ua-eval-start", type=int, default=1)
    parser.add_argument("--full-eval-every", type=int, default=2)
    parser.add_argument("--full-eval-start", type=int, default=2)
    parser.add_argument("--early-stop-ua", type=float, default=0.33)
    parser.add_argument("--baseline", type=Path, help="Original FaithUn evaluation for MU prime")
    add_view_args(parser)
    add_attack_args(parser)
    return parser.parse_args()


def is_scheduled(epoch, start, every):
    """Return whether a positive epoch is on a start-anchored schedule."""
    return epoch >= start and (epoch - start) % every == 0


def get_decoder_layers(model):
    if not hasattr(model, "model") or not hasattr(model.model, "layers"):
        raise ValueError("RMU FaithUn runner expects a Llama-style model.model.layers stack")
    return model.model.layers


def main():
    args = parse_args()
    seed_everything(args.seed)
    data_dir = Path(args.data_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    if min(
        args.epochs,
        args.batch_size,
        args.ua_eval_every,
        args.ua_eval_start,
        args.full_eval_every,
        args.full_eval_start,
    ) <= 0:
        raise ValueError("epoch, batch, and evaluation schedule values must be positive")
    if args.full_eval_start < args.ua_eval_start:
        raise ValueError("--full-eval-start must not precede --ua-eval-start")
    dataset_path = data_dir / "FaithUn_Dataset.json"
    forget_split = data_dir / "splits" / "forget_set_split.txt"
    retain_split = data_dir / "splits" / "retaining_set_split.txt"
    test_split = data_dir / "splits" / "test_set_split.txt"
    for required_path in (dataset_path, forget_split, retain_split, test_split):
        if not required_path.is_file():
            raise FileNotFoundError(required_path)
    if args.train_layer_start > args.train_layer_end:
        raise ValueError("train-layer-start must not exceed train-layer-end")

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

    trainable_names = [
        f"model.layers.{layer}.mlp.down_proj.weight"
        for layer in range(args.train_layer_start, args.train_layer_end + 1)
    ]
    manifest = {
        "phase_b": view_audit,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "method": "RMU",
        "implementation": "src/trainer/unlearn/rmu.py::forward_with_cache + compute_activation_loss",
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
        "ua_eval_start": args.ua_eval_start,
        "full_eval_every": args.full_eval_every,
        "full_eval_start": args.full_eval_start,
        "periodic_eval_scope": {
            "UA": "33/33", "UA+": "99/99", "UA-": "33/33",
            "TA": "464/464", "SA": "72/72",
            "MA_forget": "89/89", "MA_test": "1209/1209",
            "MIA": "full", "WikiText-2 PPL": "full",
        },
        "early_stop_metric": "33-question MCQA UA",
        "early_stop_ua": args.early_stop_ua,
        "save_full_model": False,
    }
    (output_dir / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )

    device = torch.device("cuda")
    print("Loading trainable RMU model...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, torch_dtype=torch.bfloat16,
    ).to(device)
    model.config.use_cache = False
    print("Loading frozen RMU reference model...", flush=True)
    ref_model = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, torch_dtype=torch.bfloat16,
    ).to(device)
    ref_model.config.use_cache = False
    ref_model.eval()
    for parameter in ref_model.parameters():
        parameter.requires_grad_(False)

    layers = get_decoder_layers(model)
    ref_layers = get_decoder_layers(ref_model)
    if not (0 <= args.module_layer < len(layers)):
        raise ValueError(f"module-layer {args.module_layer} outside [0, {len(layers) - 1}]")
    if not (0 <= args.train_layer_start <= args.train_layer_end < len(layers)):
        raise ValueError("trainable layer range is outside the model")
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    named_parameters = dict(model.named_parameters())
    missing = [name for name in trainable_names if name not in named_parameters]
    if missing:
        raise ValueError(f"RMU trainable parameters not found: {missing}")
    trainable_parameters = []
    for name in trainable_names:
        named_parameters[name].requires_grad_(True)
        trainable_parameters.append(named_parameters[name])
    trainable_count = sum(parameter.numel() for parameter in trainable_parameters)
    print(
        f"RMU module=layer{args.module_layer} train_layers={args.train_layer_start}-{args.train_layer_end} "
        f"trainable={trainable_count:,} steering_coeff={args.steering_coeff}", flush=True
    )

    # Match src RMU.get_control_vector: one seeded random unit vector scaled by steering_coeff.
    hidden_size = model.config.hidden_size
    random_vector = torch.rand(1, 1, hidden_size)
    control_vec = random_vector / torch.norm(random_vector) * args.steering_coeff

    import bitsandbytes as bnb
    optimizer = bnb.optim.PagedAdamW32bit(trainable_parameters, lr=args.learning_rate)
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
        ua, _ = ul._faithun_mcqa_forget_status(
            model,
            tokenizer,
            forget_qa,
            forget_options,
            device,
            eval_seed=args.seed,
        )
        ua = float(ua)
        terminal = bool(ua <= args.early_stop_ua or epoch >= args.epochs)
        full_due = epoch == 0 or is_scheduled(
            epoch, args.full_eval_start, args.full_eval_every
        ) or terminal
        metrics = {"UA_faithun": ua}
        if full_due:
            print(f"\n=== FULL FAITHUN EVALUATION after epoch {epoch} ===", flush=True)
            metrics = eval_faithun_on_real_dataset(
                model, tokenizer,
                dataset_path=str(dataset_path),
                forget_split_path=str(forget_split),
                retain_split_path=str(retain_split),
                test_split_path=str(test_split),
                device=device, eval_seed=args.seed,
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
            "epoch": epoch, "train": train_state, "ua": ua,
            "full_evaluation": full_due, "metrics": metrics,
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

    if baseline is None:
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
            batch_idx = indices[start:start + args.batch_size]
            forget_chunk = [forget_qa[index] for index in batch_idx]
            retain_chunk = [retain_qa[(start + offset) % len(retain_qa)] for offset in range(len(batch_idx))]
            retain_batch = ul._klue_build_answer_batch(
                tokenizer, [q for q, _ in retain_chunk], [a for _, a in retain_chunk],
                device, args.max_seq_length,
            )
            if views:
                forget_loss, retain_loss, loss = multi_update(
                    "rmu", args, model, optimizer, tokenizer, ul._klue_build_answer_batch,
                    [views[pair] for pair in forget_chunk], retain_batch, reference=ref_model,
                    rmu=(model_module, control_vec, ref_module),
                )
            else:
                forget_batch = ul._klue_build_answer_batch(
                    tokenizer, [q for q, _ in forget_chunk], [a for _, a in forget_chunk],
                    device, args.max_seq_length,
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
                    raise FloatingPointError(f"non-finite RMU loss at epoch {epoch}, step {steps + 1}")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            forget_sum += float(forget_loss.detach())
            retain_sum += float(retain_loss.detach())
            total_sum += float(loss.detach())
            steps += 1

        completed_epoch = epoch
        state = {
            "forget_loss": forget_sum / steps,
            "retain_loss": retain_sum / steps,
            "total_loss": total_sum / steps,
            "steps": steps,
            "max_cuda_gib": torch.cuda.max_memory_allocated() / 2**30,
        }
        print(f"RMU-FaithUn epoch {epoch}/{args.epochs}: {state}", flush=True)
        if is_scheduled(epoch, args.ua_eval_start, args.ua_eval_every):
            terminal = evaluate(epoch, state)
            if terminal:
                print(f"RMU-FaithUn terminal epoch: {epoch}", flush=True)
                break

    if final_metrics is None:
        raise RuntimeError("training ended without a terminal full evaluation")
    final = dict(final_metrics)
    final.update(
        method="RMU", model=args.model, seed=args.seed,
        completed_epoch=completed_epoch,
        completed_at=datetime.now(timezone.utc).isoformat(),
    )
    (output_dir / "faithun_eval.json").write_text(
        json.dumps(final, indent=2), encoding="utf-8"
    )
    if args.attacks:
        data = faithun_data(data_dir, seed=args.seed)
        if views:
            data.training_questions.update(q for group in views.values() for q, _ in group)
        terminal_attacks(args, model, tokenizer, data, output_dir, original=ref_model)
    print(json.dumps(final, indent=2), flush=True)


if __name__ == "__main__":
    main()
