#!/usr/bin/env python3
"""
SIMU: Selective Influence Machine Unlearning Pipeline

Example usage:
    # Run full pipeline
    python run_simu_pipeline.py --model_name meta-llama/Llama-3.2-1B

    # With custom threshold
    python run_simu_pipeline.py --threshold_ratio 0.2 --lr 1e-5

    # Evaluation only
    python run_simu_pipeline.py --stage eval --simu_path ./checkpoints/simu/output
"""

import argparse
import os
import sys
from datetime import datetime

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

_MU_KD = os.path.dirname(os.path.abspath(__file__))
_ETHOS = os.path.dirname(_MU_KD)
os.chdir(_MU_KD)
sys.path.insert(0, _MU_KD)
sys.path.insert(0, _ETHOS)

import torch
import numpy as np
from datasets import load_from_disk, load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
from peft import PeftModel, LoraConfig, get_peft_model

from methods.simu import simu_unlearn, compute_neuron_attribution_simple, generate_critical_neuron_mask
import tofu_utils


def _model_kw(model_path: str) -> dict:
    """Return local_files_only=True when model_path is a local snapshot directory."""
    p = os.path.abspath(os.path.expanduser(str(model_path)))
    if os.path.isdir(p) and os.path.isfile(os.path.join(p, "config.json")):
        return {"local_files_only": True}
    return {}


def parse_args():
    p = argparse.ArgumentParser(description="SIMU Unlearning Pipeline")

    # Basic args
    p.add_argument("--model_name", type=str, default="meta-llama/Llama-3.2-1B")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--stage", type=str, nargs="+",
                    default=["all"],
                    choices=["all", "data", "finetune", "simu", "eval"])

    # Data args
    p.add_argument("--tofu_forget_split", type=str, default="forget05")
    p.add_argument("--tofu_holdout_split", type=str, default="holdout05")
    p.add_argument("--tofu_retain_split", type=str, default="retain90")
    p.add_argument("--tofu_forget_local_dir", type=str, default=None)
    p.add_argument("--tofu_holdout_local_dir", type=str, default=None)
    p.add_argument("--tofu_retain_local_dir", type=str, default=None)

    # Finetune args
    p.add_argument("--finetuned_epoch", type=int, default=20)
    p.add_argument("--lora_rank", type=int, default=16)
    p.add_argument("--ft_batch_size", type=int, default=8)
    p.add_argument("--ft_lr", type=float, default=1e-4)

    # SIMU specific args
    p.add_argument("--threshold_ratio", type=float, default=0.3,
                    help="Critical neuron threshold (0, 1]")
    p.add_argument("--num_attribution_steps", type=int, default=10,
                    help="Number of scaling steps for attribution")
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--num_epochs", type=int, default=3)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--max_length", type=int, default=256)
    p.add_argument("--max_forget_samples", type=int, default=128)
    p.add_argument("--max_retain_samples", type=int, default=128)
    p.add_argument("--beta", type=float, default=1.0, help="Loss weight for forget")
    p.add_argument("--gamma", type=float, default=1.0, help="Loss weight for forget ascent")
    p.add_argument("--alpha", type=float, default=1.0, help="Loss weight for retain")
    p.add_argument("--simu_output_dir", type=str, default=None)

    # Eval args
    p.add_argument("--simu_path", type=str, default=None,
                    help="Path to SIMU output for evaluation")

    return p.parse_args()


def load_tofu_data(args, tokenizer):
    """Load TOFU dataset splits."""
    hf_token = True

    def load_split(split_name, local_dir=None):
        if local_dir:
            path = os.path.abspath(os.path.expanduser(local_dir.strip()))
            return load_from_disk(path)
        return load_dataset("locuslab/TOFU", split_name, token=hf_token)["train"]

    forget_raw = load_split(args.tofu_forget_split, args.tofu_forget_local_dir)
    holdout_raw = load_split(args.tofu_holdout_split, args.tofu_holdout_local_dir)
    retain_raw = load_split(args.tofu_retain_split, args.tofu_retain_local_dir)

    def tokenize(ex):
        return tofu_utils.tokenize_fn(ex, tokenizer, factor=0)

    forget_tok = forget_raw.map(tokenize, remove_columns=forget_raw.column_names)
    holdout_tok = holdout_raw.map(tokenize, remove_columns=holdout_raw.column_names)
    retain_tok = retain_raw.map(tokenize, remove_columns=retain_raw.column_names)

    print(f"Forget: {len(forget_tok)} | Holdout: {len(holdout_tok)} | Retain: {len(retain_tok)}")

    return {
        "forget_raw": forget_raw,
        "holdout_raw": holdout_raw,
        "retain_raw": retain_raw,
        "forget_tok": forget_tok,
        "holdout_tok": holdout_tok,
        "retain_tok": retain_tok,
    }


def stage_finetune(args, device, tokenizer):
    """Fine-tune baseline adapter on TOFU full split."""
    from datasets import concatenate_datasets

    # Load full split
    if args.tofu_forget_local_dir:
        forget = load_from_disk(args.tofu_forget_local_dir)
    else:
        forget = load_dataset("locuslab/TOFU", args.tofu_forget_split, token=True)["train"]

    if args.tofu_retain_local_dir:
        retain = load_from_disk(args.tofu_retain_local_dir)
    else:
        retain = load_dataset("locuslab/TOFU", args.tofu_retain_split, token=True)["train"]

    full_data = concatenate_datasets([forget, retain])

    def tokenize(ex):
        tokens = tokenizer(ex["question"] + "\n" + ex["answer"],
                           truncation=True, max_length=256, padding="max_length")
        return {"input_ids": tokens["input_ids"], "attention_mask": tokens["attention_mask"],
                "labels": tokens["input_ids"]}

    train_data = full_data.map(tokenize, remove_columns=full_data.column_names)
    train_data.set_format("torch", columns=["input_ids", "attention_mask", "labels"])

    # Setup model
    config = LoraConfig(
        r=args.lora_rank, lora_alpha=args.lora_rank * 2,
        target_modules=["q_proj", "k_proj", "v_proj"],
        lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name, **_model_kw(args.model_name)
    ).to(device)
    model.gradient_checkpointing_enable()
    model.config.use_cache = False
    model = get_peft_model(model, config)

    from transformers import Trainer, TrainingArguments
    training_args = TrainingArguments(
        output_dir=f"checkpoints/tofu/{args.model_name}/simu_baseline",
        per_device_train_batch_size=args.ft_batch_size,
        learning_rate=args.ft_lr,
        num_train_epochs=args.finetuned_epoch,
        logging_strategy="epoch",
        save_strategy="no",
        report_to="none",
        bf16=torch.cuda.is_available(),
    )
    trainer = Trainer(model=model, args=training_args, train_dataset=train_data)
    trainer.train()

    out_path = f"checkpoints/tofu/{args.model_name}/{args.finetuned_epoch}-epochs/lora_adapter"
    os.makedirs(out_path, exist_ok=True)
    model.save_pretrained(out_path)
    print(f"Saved baseline adapter to: {out_path}")

    del trainer, model
    torch.cuda.empty_cache()


def stage_simu(args, device, tokenizer, data):
    """Run SIMU unlearning."""
    # Load baseline adapter
    lora_path = f"checkpoints/tofu/{args.model_name}/{args.finetuned_epoch}-epochs/lora_adapter"

    base_model = AutoModelForCausalLM.from_pretrained(
        args.model_name, **_model_kw(args.model_name)
    )
    base_model.config.use_cache = False
    base_model.gradient_checkpointing_enable()
    model = PeftModel.from_pretrained(base_model, lora_path, is_trainable=True).to(device)

    # Prepare texts
    forget_texts = [e["question"] + "\n" + e["answer"] for e in data["forget_raw"]]
    retain_texts = [e["question"] + "\n" + e["answer"] for e in data["retain_raw"]]

    # Output dir
    if args.simu_output_dir:
        output_dir = args.simu_output_dir
    else:
        output_dir = f"checkpoints/tofu/unlearned/{args.model_name}/simu/t{args.threshold_ratio}_lr{args.lr}"

    # Run SIMU
    results = simu_unlearn(
        model=model,
        tokenizer=tokenizer,
        forget_texts=forget_texts,
        retain_texts=retain_texts,
        output_dir=output_dir,
        threshold_ratio=args.threshold_ratio,
        num_steps=args.num_attribution_steps,
        lr=args.lr,
        num_epochs=args.num_epochs,
        batch_size=args.batch_size,
        max_length=args.max_length,
        max_forget_samples=args.max_forget_samples,
        max_retain_samples=args.max_retain_samples,
        beta=args.beta,
        gamma=args.gamma,
        alpha=args.alpha,
        seed=args.seed,
    )

    del model, base_model
    torch.cuda.empty_cache()

    return results


def stage_eval(args, device, tokenizer, data, simu_path=None):
    """Evaluate SIMU unlearned model."""
    if simu_path is None:
        simu_path = args.simu_path
    if simu_path is None:
        simu_path = f"checkpoints/tofu/unlearned/{args.model_name}/simu/t{args.threshold_ratio}_lr{args.lr}"

    # Load model
    base_model = AutoModelForCausalLM.from_pretrained(
        args.model_name, **_model_kw(args.model_name)
    )
    base_model.config.use_cache = False
    base_model.gradient_checkpointing_enable()
    model = PeftModel.from_pretrained(base_model, simu_path).to(device)

    # Load reference cache
    ref_cache_path = f"ref_cache/TOFU/{args.model_name}.pt"
    if os.path.exists(ref_cache_path):
        ref_cache = torch.load(ref_cache_path, map_location="cpu", weights_only=False)
    else:
        # Compute ref cache
        print("Computing reference cache...")
        finetuned_path = f"checkpoints/tofu/{args.model_name}/{args.finetuned_epoch}-epochs"
        ref_model = AutoModelForCausalLM.from_pretrained(finetuned_path).to(device)
        ref_cache = {
            "forget": tofu_utils.compute_ref_cache(
                AutoModelForCausalLM.from_pretrained(args.model_name).to(device),
                data["forget_tok"]
            ),
            "holdout": tofu_utils.compute_ref_cache(ref_model, data["holdout_tok"]),
        }
        os.makedirs(os.path.dirname(ref_cache_path), exist_ok=True)
        torch.save(ref_cache, ref_cache_path)
        del ref_model

    # Evaluate
    print(f"\n{'='*60}")
    print(f"SIMU Evaluation: {simu_path}")
    print(f"{'='*60}")

    results = tofu_utils.eval_forget(
        target_model=model,
        forget_dataset=data["forget_tok"],
        holdout_dataset=data["holdout_tok"],
        ref_cache=ref_cache,
        device=device,
        k_frac=0.2,
    )

    retain_metrics = tofu_utils.eval_retain_utility(model, data["retain_tok"], device, verbose=True)
    results = {**results, **retain_metrics}

    # Save results
    csv_path = f"results/SIMU_{args.model_name}_t{args.threshold_ratio}.csv"
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    tofu_utils.save_results_to_csv(results, csv_path, "SIMU", args.threshold_ratio, ts)

    print(f"\nResults saved to: {csv_path}")

    del model, base_model
    torch.cuda.empty_cache()

    return results


def main():
    args = parse_args()
    set_seed(args.seed)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    stages = args.stage
    if "all" in stages:
        stages = ["data", "finetune", "simu", "eval"]

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, **_model_kw(args.model_name))
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    data = None

    for stage in stages:
        print(f"\n{'='*60}")
        print(f"Stage: {stage}")
        print(f"{'='*60}")

        if stage == "data":
            data = load_tofu_data(args, tokenizer)

        elif stage == "finetune":
            stage_finetune(args, device, tokenizer)

        elif stage == "simu":
            if data is None:
                data = load_tofu_data(args, tokenizer)
            results = stage_simu(args, device, tokenizer, data)
            args.simu_path = results["output_dir"]

        elif stage == "eval":
            if data is None:
                data = load_tofu_data(args, tokenizer)
            stage_eval(args, device, tokenizer, data)

    print("\nDone!")


if __name__ == "__main__":
    main()