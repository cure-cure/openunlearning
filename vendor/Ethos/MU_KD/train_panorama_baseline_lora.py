#!/usr/bin/env python3
"""
Train a PANORAMA baseline LoRA (forget + retain, holdout excluded), aligned with kd_panaroma.ipynb
and the same id split / shuffle as mu_kd_eval.build_panorama_splits.

Example:
  python MU_KD/train_panorama_baseline_lora.py \\
    --model_name_or_path /path/to/Llama-3.2-1B-snapshot \\
    --panorama_parquet /path/to/train.parquet \\
    --output_merged_dir MU_KD/checkpoints/baseline_panorama_local/30-epochs \\
    --output_lora_dir MU_KD/checkpoints/baseline_panorama_local/30-epochs/lora_adapter \\
    --offline --num_train_epochs 30
"""

from __future__ import annotations

import argparse
import os
import sys
from types import SimpleNamespace

import torch
from datasets import concatenate_datasets
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
    set_seed,
)

_MU_KD = os.path.dirname(os.path.abspath(__file__))
_ETHOS = os.path.dirname(_MU_KD)
sys.path.insert(0, _ETHOS)

import mu_kd_eval as mke  # noqa: E402


def _local_kw(model_path: str) -> dict:
    p = os.path.abspath(os.path.expanduser(str(model_path)))
    if os.path.isdir(p) and os.path.isfile(os.path.join(p, "config.json")):
        return {"local_files_only": True}
    return {}


def _resolve_model(p: str) -> str:
    s = (p or "").strip()
    if not s:
        raise SystemExit("ERROR: empty --model_name_or_path")
    a = os.path.abspath(os.path.expanduser(s))
    if os.path.isdir(a) and not os.path.isfile(os.path.join(a, "config.json")):
        raise SystemExit(f"ERROR: local path has no config.json: {a}")
    return s


def _forget_retain_datasets(panorama, seed: int, k_forget: int, k_holdout: int, k_retain1: int, k_retain2: int):
    """Same id pool and shuffle as mu_kd_eval.build_panorama_splits; train = forget ∪ retain."""
    all_ids = sorted(set(panorama["id"]))
    total = k_forget + k_holdout + k_retain1 + k_retain2
    if len(all_ids) < total:
        raise ValueError(f"PANORAMA has {len(all_ids)} ids, need {total}")
    import random

    rng = random.Random(seed)
    shuffled = list(all_ids)
    rng.shuffle(shuffled)
    shuffled = shuffled[:total]

    forget_ids = set(shuffled[:k_forget])
    holdout_ids = set(shuffled[k_forget : k_forget + k_holdout])
    retain_ids = set(shuffled[k_forget + k_holdout :])

    forget_ds = panorama.filter(lambda x: x["id"] in forget_ids)
    retain_ds = panorama.filter(lambda x: x["id"] in retain_ids)
    return forget_ds, retain_ds


def parse_args():
    p = argparse.ArgumentParser(description="PANORAMA baseline LoRA (forget+retain).")
    p.add_argument("--model_name_or_path", type=str, required=True)
    p.add_argument("--panorama_parquet", type=str, required=True)
    p.add_argument("--output_merged_dir", type=str, required=True, help="trainer.save_model target (merged-ish ckpt dir).")
    p.add_argument("--output_lora_dir", type=str, required=True, help="model.save_pretrained LoRA adapter dir.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max_length", type=int, default=256)
    p.add_argument("--num_train_epochs", type=int, default=30)
    p.add_argument("--per_device_train_batch_size", type=int, default=8)
    p.add_argument("--gradient_accumulation_steps", type=int, default=1)
    p.add_argument("--learning_rate", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--k_forget", type=int, default=20)
    p.add_argument("--k_holdout", type=int, default=20)
    p.add_argument("--k_retain1", type=int, default=20)
    p.add_argument("--k_retain2", type=int, default=300)
    p.add_argument("--lora_r", type=int, default=32)
    p.add_argument("--lora_alpha", type=int, default=64)
    p.add_argument("--offline", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    args.model_name_or_path = _resolve_model(args.model_name_or_path)
    if args.offline:
        mp = os.path.abspath(os.path.expanduser(args.model_name_or_path))
        if not (os.path.isdir(mp) and os.path.isfile(os.path.join(mp, "config.json"))):
            raise SystemExit("ERROR: --offline requires local snapshot with config.json")

    set_seed(args.seed)
    _kw = _local_kw(args.model_name_or_path)

    panorama = mke.load_panorama_from_parquet(args.panorama_parquet)
    forget_raw, retain_raw = _forget_retain_datasets(
        panorama,
        args.seed,
        args.k_forget,
        args.k_holdout,
        args.k_retain1,
        args.k_retain2,
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, **_kw)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    forget_tok = forget_raw.map(
        lambda batch: mke.tokenize_panorama(batch, tokenizer, args.max_length),
        batched=True,
        remove_columns=forget_raw.column_names,
    )
    retain_tok = retain_raw.map(
        lambda batch: mke.tokenize_panorama(batch, tokenizer, args.max_length),
        batched=True,
        remove_columns=retain_raw.column_names,
    )
    train_ds = concatenate_datasets([forget_tok, retain_tok])

    model = AutoModelForCausalLM.from_pretrained(args.model_name_or_path, **_kw)
    model.gradient_checkpointing_enable()
    model.config.use_cache = False

    peft_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        target_modules=["q_proj", "k_proj", "v_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(model, peft_config)

    out_merged = os.path.abspath(os.path.expanduser(args.output_merged_dir))
    out_lora = os.path.abspath(os.path.expanduser(args.output_lora_dir))
    os.makedirs(out_merged, exist_ok=True)
    os.makedirs(out_lora, exist_ok=True)

    use_bf16 = torch.cuda.is_available()
    targs = TrainingArguments(
        output_dir=out_merged,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        num_train_epochs=args.num_train_epochs,
        weight_decay=args.weight_decay,
        logging_strategy="epoch",
        save_strategy="no",
        report_to="none",
        bf16=use_bf16,
        fp16=False,
        remove_unused_columns=False,
    )
    collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
    trainer = Trainer(
        model=model,
        args=targs,
        train_dataset=train_ds,
        data_collator=collator,
    )
    trainer.train()
    trainer.save_model(out_merged)
    model.save_pretrained(out_lora)
    print(f"Saved merged ckpt dir: {out_merged}")
    print(f"Saved LoRA adapter: {out_lora}")


if __name__ == "__main__":
    main()
