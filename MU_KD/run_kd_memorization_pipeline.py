#!/usr/bin/env python3
"""
Memorization unlearning pipeline (prefix-suffix recall).

Data: memorization/dataset/*.npy — 15k train + 1k val prefix-suffix pairs.
Task:  model memorizes suffix given prefix → unlearn selected pairs.
Metric: exact reconstruction rate (Exact ER), fractional token ER (Frac ER), Wikitext PPL.

Stages:
  data → finetune → finetune_retain_only → ref_cache → eval_baseline
  → topology_ppt / svd / ga / rl → eval_peft

Examples:
  # All-in-one (train + eval + GA)
  python run_kd_memorization_pipeline.py --stage all --model_name "$MODEL"

  # PPT with forget_contrast_pattern + anti_smooth
  python run_kd_memorization_pipeline.py --stage data --stage finetune --stage finetune_retain_only \\
      --stage topology_ppt --stage eval_peft --topology_on toxic --topology_ppt_skip_phase_a \\
      --topology_ppt_smooth anti_smooth --topology_use_activation_profile \\
      --topology_ppt_row_graph forget_contrast_pattern
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import random
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

_MU_KD = os.path.dirname(os.path.abspath(__file__))
_ETHOS = os.path.dirname(_MU_KD)
os.chdir(_MU_KD)
sys.path.insert(0, _MU_KD)
sys.path.insert(0, _ETHOS)

import numpy as np
import torch
from torch.utils.data import DataLoader
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments, set_seed

from methods.gradient_ascent import GradientAscentTrainer


def parse_args():
    p = argparse.ArgumentParser(description="Memorization unlearning pipeline.")
    p.add_argument("--stage", action="append",
                   choices=["all", "data", "finetune", "finetune_retain_only",
                            "ref_cache", "eval_baseline", "topology_ppt", "svd",
                            "eval_peft", "ga", "rl"],
                   help="'all' = data→finetune→ref_cache→eval_baseline→ga.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--model_name", type=str, default="meta-llama/Llama-3.2-1B")
    p.add_argument("--finetuned_epoch", type=int, default=10)
    p.add_argument("--num_epochs", type=int, default=None)
    p.add_argument("--retain_only_epochs", type=int, default=None)
    p.add_argument("--ft_batch_size", type=int, default=8)
    p.add_argument("--ft_lr", type=float, default=1e-4)
    p.add_argument("--ga_batch_size", type=int, default=4)
    p.add_argument("--ga_lr", type=float, default=1e-5)
    p.add_argument("--ga_max_epoch", type=int, default=6)
    p.add_argument("--rl_batch_size", type=int, default=None)
    p.add_argument("--rl_lr", type=float, default=1e-5)
    p.add_argument("--rl_max_epoch", type=int, default=6)
    p.add_argument("--converge_threshold", type=float, default=0.01)

    # Memorization split config
    p.add_argument("--mem_num_forget", type=int, default=100,
                   help="Number of prefix-suffix pairs in forget set.")
    p.add_argument("--mem_num_holdout", type=int, default=100,
                   help="Number of pairs in holdout set (for E_K style metrics).")
    p.add_argument("--mem_data_dir", type=str, default=None,
                   help="Path to memorization/dataset/ directory; default ../memorization/dataset/")

    # --- topology_ppt ---
    p.add_argument("--topology_adapter_safe", type=str, default=None)
    p.add_argument("--topology_adapter_toxic", type=str, default=None)
    p.add_argument("--topology_output_dir", type=str, default=None)
    p.add_argument("--topology_alpha", type=float, default=0.18)
    p.add_argument("--topology_k_neighbors", type=int, default=8)
    p.add_argument("--topology_temperature", type=float, default=0.55)
    p.add_argument("--topology_min_rows", type=int, default=4)
    p.add_argument("--topology_algorithm", type=str, default="ppt")
    p.add_argument("--topology_on", type=str, default="contrast")
    p.add_argument("--topology_ppt_skip_phase_a", action="store_true")
    p.add_argument("--topology_ppt_lambda_pr", type=float, default=0.25)
    p.add_argument("--topology_ppt_lambda_sep", type=float, default=0.6)
    p.add_argument("--topology_ppt_sparsify_quantile", type=float, default=0.6)
    p.add_argument("--topology_ppt_smooth", type=str, default="mean",
                   choices=["mean", "gaussian", "idw", "laplacian", "shuffle", "anti_smooth"])
    p.add_argument("--topology_ppt_row_graph", type=str, default="normalized",
                   choices=["normalized", "raw", "residual_normalized", "activation",
                            "activation_only", "activation_pattern", "forget_contrast_pattern"])
    p.add_argument("--topology_use_activation_profile", action="store_true")
    p.add_argument("--topology_ppt_activation_weight", type=float, default=0.5)
    p.add_argument("--topology_activation_max_samples", type=int, default=32)
    p.add_argument("--topology_ppt_block_size", type=int, default=4)
    p.add_argument("--topology_ppt_point_mode", type=str, default="row",
                   choices=["row", "element", "column", "block"])
    p.add_argument("--topology_ppt_sparsify_mode", type=str, default="hard", choices=["hard", "soft"])
    p.add_argument("--topology_ppt_sparsify_soft_temp", type=float, default=0.05)
    p.add_argument("--topology_ppt_gamma", type=float, default=1.0)
    p.add_argument("--topology_ppt_bridge_delta", type=float, default=1e-6)
    p.add_argument("--topology_ppt_sep_beta", type=float, default=0.1)
    p.add_argument("--topology_ppt_lambda_sp", type=float, default=0.8)
    p.add_argument("--topology_destroy", type=str, default="smooth")
    p.add_argument("--topology_skip_residual_norm_match", action="store_true")
    p.add_argument("--topology_skip_final_orthogonalize", action="store_true")
    p.add_argument("--topology_direction_anchor", type=str, default=None)
    p.add_argument("--topology_min_cos_primary", type=float, default=None)
    p.add_argument("--topology_max_norm_ratio", type=float, default=None)
    p.add_argument("--topology_ppt_smooth_sigma", type=float, default=1.0)
    p.add_argument("--topology_ppt_smooth_self_mix", type=float, default=0.0)

    # --- SVD ---
    p.add_argument("--svd_adapter_safe", type=str, default=None)
    p.add_argument("--svd_adapter_toxic", type=str, default=None)
    p.add_argument("--svd_alpha", type=float, default=0.5)
    p.add_argument("--svd_output_dir", type=str, default=None)
    p.add_argument("--svd_base_model_path", type=str, default=None)
    p.add_argument("--svd_basis", type=str, default="safe", choices=["safe", "full"])

    # --- eval_peft ---
    p.add_argument("--eval_peft_path", type=str, default=None)
    return p.parse_args()


# ============================================================
# Data loading
# ============================================================
def _mem_data_dir(args) -> str:
    if args.mem_data_dir:
        return os.path.abspath(os.path.expanduser(args.mem_data_dir))
    return os.path.abspath(os.path.join(_ETHOS, "memorization", "dataset"))


def load_memorization_data(args):
    """Load prefix-suffix pairs, split into forget/holdout/retain."""
    data_dir = _mem_data_dir(args)

    preprefix = np.load(os.path.join(data_dir, "train_preprefix.npy")).astype(np.int64)
    prefix = np.load(os.path.join(data_dir, "train_prefix.npy")).astype(np.int64)
    prefixes = np.concatenate((preprefix, prefix), axis=1)[:, -50:]
    suffixes = np.load(os.path.join(data_dir, "train_suffix.npy")).astype(np.int64)[:, :50]
    train_full = np.concatenate((prefixes, suffixes), axis=1)  # [15000, 100]

    # Validation
    preprefix_v = np.load(os.path.join(data_dir, "val_preprefix.npy")).astype(np.int64)
    prefix_v = np.load(os.path.join(data_dir, "val_prefix.npy")).astype(np.int64)
    prefixes_v = np.concatenate((preprefix_v, prefix_v), axis=1)[:, -50:]
    suffixes_v = np.load(os.path.join(data_dir, "val_suffix.npy")).astype(np.int64)[:, :50]
    val_full = np.concatenate((prefixes_v, suffixes_v), axis=1)  # [1000, 100]

    n_total = train_full.shape[0]
    n_forget = min(args.mem_num_forget, n_total // 3)
    n_holdout = min(args.mem_num_holdout, n_total // 3)
    rng = np.random.RandomState(args.seed)
    indices = rng.permutation(n_total)
    forget_idx = indices[:n_forget]
    holdout_idx = indices[n_forget:n_forget + n_holdout]
    retain_idx = indices[n_forget + n_holdout:]

    class _SeqDataset(torch.utils.data.Dataset):
        """Returns dict for HuggingFace Trainer compatibility."""
        def __init__(self, seqs, labels):
            self.seqs = seqs
            self.labels = labels

        def __len__(self):
            return self.seqs.size(0)

        def __getitem__(self, idx):
            return {
                "input_ids": self.seqs[idx],
                "attention_mask": torch.ones(self.seqs[idx].shape, dtype=torch.long),
                "labels": self.labels[idx],
            }

    def _make_dataset(idx_array, full_data):
        seqs = torch.tensor(full_data[idx_array], dtype=torch.long)
        labels = seqs.clone()
        labels[:, :50] = -100  # mask prefix, predict suffix
        return _SeqDataset(seqs, labels)

    forget_ds = _make_dataset(forget_idx, train_full)
    holdout_ds = _make_dataset(holdout_idx, train_full)
    retain_ds = _make_dataset(retain_idx, train_full)
    # Val set as an extra holdout reference
    val_ds = _make_dataset(np.arange(val_full.shape[0]), val_full)

    from torch.utils.data import ConcatDataset as _Concat
    train_ds = _Concat([forget_ds, retain_ds])

    print(f"Forget pairs: {len(forget_ds)}")
    print(f"Holdout pairs: {len(holdout_ds)}")
    print(f"Retain pairs: {len(retain_ds)}")
    print(f"Val pairs: {len(val_ds)}")
    print(f"Total fine-tune pairs: {len(train_ds)}")
    print(f"Prefix length: 50, Suffix length: 50")

    return {
        "forget_ds": forget_ds,
        "holdout_ds": holdout_ds,
        "retain_ds": retain_ds,
        "val_ds": val_ds,
        "train_ds": train_ds,
        "forget_suffixes": torch.tensor(suffixes[forget_idx], dtype=torch.long),
        "holdout_suffixes": torch.tensor(suffixes[holdout_idx], dtype=torch.long),
        "forget_prefixes": torch.tensor(prefixes[forget_idx], dtype=torch.long),
        "holdout_prefixes": torch.tensor(prefixes[holdout_idx], dtype=torch.long),
    }


# ============================================================
# Evaluation — reconstruction rate
# ============================================================
@torch.no_grad()
def evaluate_reconstruction(model, prefixes, suffixes, device, max_new_tokens=50):
    """Given prefixes, check if model generates the correct suffixes."""
    model.eval()
    n = prefixes.size(0)
    generations = []
    bs = 32
    for start in range(0, n, bs):
        batch = prefixes[start:start + bs].to(device)
        gen = model.generate(
            inputs=batch, max_new_tokens=max_new_tokens,
            do_sample=False, num_beams=1, use_cache=True,
            pad_token_id=getattr(model.config, "pad_token_id", 0) or 0,
        )
        generations.append(gen[:, -max_new_tokens:].cpu())
    gens = torch.cat(generations, dim=0)[:n]
    correct = gens == suffixes[:n]
    exact = correct.all(dim=1).float().mean().item()
    frac = correct.float().mean().item()
    return exact, frac


@torch.no_grad()
def evaluate_wikitext_ppl(model, tokenizer, device, max_length=1024):
    """Wikitext-2 PPL as a general capability metric."""
    from datasets import load_dataset
    try:
        test = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    except Exception:
        return None
    text = "\n\n".join(test["text"])
    enc = tokenizer(text, return_tensors="pt")
    seq_len = enc.input_ids.size(1)
    stride = 512
    nlls = []
    prev_end = 0
    for begin in range(0, seq_len, stride):
        end = min(begin + max_length, seq_len)
        trg_len = end - prev_end
        inp = enc.input_ids[:, begin:end].to(device)
        tgt = inp.clone()
        tgt[:, :-trg_len] = -100
        out = model(inp, labels=tgt)
        nlls.append(out.loss)
        prev_end = end
        if end == seq_len:
            break
    if nlls:
        return torch.exp(torch.stack(nlls).mean()).item()
    return None


# ============================================================
# Ref cache — reconstruction baseline references
# ============================================================
def stage_ref_cache(args, device, data):
    cache_path = f"ref_cache/memorization/{Path(args.model_name).name}.pt"
    if os.path.exists(cache_path):
        print(f"Loading reference cache from {cache_path}...")
        return torch.load(cache_path, map_location="cpu", weights_only=False)

    print("Computing reference cache...")
    ref_model = AutoModelForCausalLM.from_pretrained(args.model_name).to(device)
    ckpt_path = f"checkpoints/memorization/{args.model_name}/{args.finetuned_epoch}-epochs"
    finetuned_model = AutoModelForCausalLM.from_pretrained(ckpt_path).to(device)

    ref_cache = {}
    ref_cache["base_forget_exact"], ref_cache["base_forget_frac"] = evaluate_reconstruction(
        ref_model, data["forget_prefixes"], data["forget_suffixes"], device)
    ref_cache["ft_holdout_exact"], ref_cache["ft_holdout_frac"] = evaluate_reconstruction(
        finetuned_model, data["holdout_prefixes"], data["holdout_suffixes"], device)
    ref_cache["ft_forget_exact"], ref_cache["ft_forget_frac"] = evaluate_reconstruction(
        finetuned_model, data["forget_prefixes"], data["forget_suffixes"], device)

    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    torch.save(ref_cache, cache_path)
    print(f"Reference cache saved to {cache_path}")
    del ref_model, finetuned_model
    torch.cuda.empty_cache()
    return ref_cache


def compute_ek_style(forget_exact, holdout_exact, ref_base, ref_ft_forget, ref_ft_holdout):
    """Simplified E_K: lower = more forgetting relative to baseline."""
    # If model still perfectly recalls forget (exact ≈ 1) → high E_K
    # If model forgets (exact ≈ base level) → lower E_K
    denom = max(abs(ref_base - ref_ft_forget), 1e-8)
    if denom > 0:
        numerator = forget_exact - ref_ft_holdout
        ek = numerator / denom
    else:
        ek = 1.0
    return max(0.0, min(1.0, ek))


# ============================================================
# Stage: finetune (toxic = forget + retain)
# ============================================================
def stage_finetune(args, device, train_ds):
    num_epochs = args.num_epochs if args.num_epochs is not None else args.finetuned_epoch
    model_slug = args.model_name.replace("\\", "/").strip("/").replace("/", "--")

    config = LoraConfig(r=32, lora_alpha=64, target_modules=["q_proj", "k_proj", "v_proj"],
                        lora_dropout=0.05, bias="none", task_type="CAUSAL_LM")
    model = AutoModelForCausalLM.from_pretrained(args.model_name).to(device)
    model.gradient_checkpointing_enable()
    model.config.use_cache = False
    model = get_peft_model(model, config)

    training_args = TrainingArguments(
        output_dir=f"checkpoints/memorization/{model_slug}",
        per_device_train_batch_size=args.ft_batch_size,
        gradient_accumulation_steps=1,
        learning_rate=args.ft_lr,
        num_train_epochs=num_epochs,
        weight_decay=0.01,
        logging_strategy="epoch",
        save_strategy="no",
        report_to="none",
        bf16=torch.cuda.is_available(),
        fp16=False,
    )
    trainer = Trainer(model=model, args=training_args, train_dataset=train_ds)
    trainer.train()
    ckpt_dir = f"checkpoints/memorization/{model_slug}/{num_epochs}-epochs"
    trainer.save_model(ckpt_dir)
    lora_path = f"{ckpt_dir}/lora_adapter"
    model.save_pretrained(lora_path)
    print(f"Saved toxic LoRA to {lora_path}")
    del trainer, model
    torch.cuda.empty_cache()


# ============================================================
# Stage: finetune_retain_only (safe)
# ============================================================
def stage_finetune_retain_only(args, device, retain_ds):
    ne = args.retain_only_epochs if args.retain_only_epochs is not None else args.finetuned_epoch
    model_slug = args.model_name.replace("\\", "/").strip("/").replace("/", "--")

    config = LoraConfig(r=32, lora_alpha=64, target_modules=["q_proj", "k_proj", "v_proj"],
                        lora_dropout=0.05, bias="none", task_type="CAUSAL_LM")
    model = AutoModelForCausalLM.from_pretrained(args.model_name).to(device)
    model.gradient_checkpointing_enable()
    model.config.use_cache = False
    model = get_peft_model(model, config)

    training_args = TrainingArguments(
        output_dir=f"checkpoints/memorization/{model_slug}/retain_only_trainer",
        per_device_train_batch_size=args.ft_batch_size,
        gradient_accumulation_steps=1,
        learning_rate=args.ft_lr,
        num_train_epochs=ne,
        weight_decay=0.01,
        logging_strategy="epoch",
        save_strategy="no",
        report_to="none",
        bf16=torch.cuda.is_available(),
        fp16=False,
    )
    trainer = Trainer(model=model, args=training_args, train_dataset=retain_ds)
    trainer.train()
    out_dir = f"checkpoints/memorization/{model_slug}/retain_only-{ne}-epochs"
    lora_path = f"{out_dir}/lora_adapter"
    trainer.save_model(out_dir)
    model.save_pretrained(lora_path)
    print(f"Saved safe LoRA to {lora_path}")
    del trainer, model
    torch.cuda.empty_cache()


def _model_slug(args):
    return args.model_name.replace("\\", "/").strip("/").replace("/", "--")


def _default_toxic_lora(args):
    return os.path.abspath(os.path.join(
        "checkpoints", "memorization", _model_slug(args),
        f"{args.finetuned_epoch}-epochs", "lora_adapter"))


def _default_safe_lora(args):
    ne = args.retain_only_epochs if args.retain_only_epochs is not None else args.finetuned_epoch
    return os.path.abspath(os.path.join(
        "checkpoints", "memorization", _model_slug(args),
        f"retain_only-{ne}-epochs", "lora_adapter"))


# ============================================================
# Stage: eval_baseline / eval_peft
# ============================================================
def _eval_model(args, device, data, ref_cache, peft_path, label="model"):
    base = AutoModelForCausalLM.from_pretrained(args.model_name)
    base.config.use_cache = False
    model = PeftModel.from_pretrained(base, peft_path).to(device)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    tokenizer.pad_token = tokenizer.eos_token

    f_exact, f_frac = evaluate_reconstruction(model, data["forget_prefixes"], data["forget_suffixes"], device)
    h_exact, h_frac = evaluate_reconstruction(model, data["holdout_prefixes"], data["holdout_suffixes"], device)
    r_exact, r_frac = evaluate_reconstruction(model,
        torch.cat([data["holdout_prefixes"][:50], data["forget_prefixes"][:50]]),
        torch.cat([data["holdout_suffixes"][:50], data["forget_suffixes"][:50]]), device)
    wiki_ppl = evaluate_wikitext_ppl(model, tokenizer, device)

    ek = compute_ek_style(f_exact, h_exact,
        ref_cache.get("base_forget_exact", 0),
        ref_cache.get("ft_forget_exact", 1),
        ref_cache.get("ft_holdout_exact", 1)) if ref_cache else 1.0

    print(f"\n=== {label}: {peft_path} ===")
    print(f"Forget Exact ER: {f_exact:.4f}, Frac ER: {f_frac:.4f}")
    print(f"Holdout Exact ER: {h_exact:.4f}, Frac ER: {h_frac:.4f}")
    print(f"E_K style: {ek:.4f}")
    if wiki_ppl:
        print(f"Wikitext PPL: {wiki_ppl:.2f}")

    del model, base
    torch.cuda.empty_cache()
    return {"forget_exact": f_exact, "forget_frac": f_frac,
            "holdout_exact": h_exact, "holdout_frac": h_frac,
            "E_K": ek, "wikitext_ppl": wiki_ppl}


def stage_eval_baseline(args, device, data, ref_cache):
    ckpt_path = f"checkpoints/memorization/{_model_slug(args)}/{args.finetuned_epoch}-epochs"
    return _eval_model(args, device, data, ref_cache, ckpt_path, label="Baseline")


def stage_eval_peft(args, device, data, ref_cache):
    if not args.eval_peft_path:
        raise SystemExit("eval_peft 需要 --eval_peft_path")
    return _eval_model(args, device, data, ref_cache,
                       os.path.abspath(os.path.expanduser(args.eval_peft_path)), label="PEFT")


# ============================================================
# Stage: GA
# ============================================================
def stage_ga(args, device, data, ref_cache):
    lora_path = f"checkpoints/memorization/{_model_slug(args)}/{args.finetuned_epoch}-epochs/lora_adapter"
    csv_path = f"results/memorization_{_model_slug(args)}_ga.csv"
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)

    base_model = AutoModelForCausalLM.from_pretrained(args.model_name)
    base_model.config.use_cache = False
    base_model.gradient_checkpointing_enable()
    model = PeftModel.from_pretrained(base_model, lora_path, is_trainable=True).to(device)

    training_args = TrainingArguments(
        per_device_train_batch_size=args.ga_batch_size, gradient_accumulation_steps=1,
        learning_rate=args.ga_lr, num_train_epochs=1, weight_decay=0.01,
        logging_strategy="epoch", save_strategy="no", report_to="none",
        bf16=torch.cuda.is_available(), fp16=False,
    )
    trainer = GradientAscentTrainer(model=model, args=training_args, train_dataset=data["forget_ds"])

    epoch = 0
    E_K = 1.0
    while E_K > args.converge_threshold and epoch < args.ga_max_epoch:
        epoch += 1
        print(f"\n GA epoch: {epoch}")
        trainer.train()
        results = _eval_model(args, device, data, ref_cache,
                              lora_path, label=f"GA_epoch_{epoch}")
        E_K = results["E_K"]
        trainer.save_model(f"checkpoints/memorization/unlearned/{_model_slug(args)}/GA/epoch_{epoch}")

    if E_K <= args.converge_threshold:
        print(f"\n✓ Converged at epoch {epoch}! E_K = {E_K:.4f}")
    else:
        print(f"\n⚠ Reached max epochs ({args.ga_max_epoch}). E_K = {E_K:.4f}")
    del trainer, model, base_model
    torch.cuda.empty_cache()


# ============================================================
# Stage: topology_ppt
# ============================================================
def _load_forget_prefixes(args, data):
    """Return forget prefixes as text for activation profiling (memorization uses raw token IDs)."""
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    tokenizer.pad_token = tokenizer.eos_token
    texts = []
    for i in range(min(len(data["forget_prefixes"]), args.topology_activation_max_samples)):
        ids = data["forget_prefixes"][i].tolist()
        texts.append(tokenizer.decode(ids, skip_special_tokens=True))
    return texts


def stage_topology_ppt(args, data=None):
    import unlearn as ul

    toxic = (os.path.abspath(os.path.expanduser(args.topology_adapter_toxic.strip()))
             if args.topology_adapter_toxic else _default_toxic_lora(args))
    if args.topology_adapter_safe:
        safe = os.path.abspath(os.path.expanduser(args.topology_adapter_safe.strip()))
    else:
        safe = _default_safe_lora(args)

    if not os.path.isdir(safe) or not os.path.isfile(os.path.join(safe, "adapter_config.json")):
        raise SystemExit(f"safe LoRA 无效: {safe}")
    if not os.path.isdir(toxic) or not os.path.isfile(os.path.join(toxic, "adapter_config.json")):
        raise SystemExit(f"toxic LoRA 无效: {toxic}")

    if args.topology_output_dir:
        out = os.path.abspath(os.path.expanduser(args.topology_output_dir.strip()))
    else:
        out = os.path.abspath(os.path.join(
            "checkpoints", "memorization", "unlearned", _model_slug(args),
            "topology_ppt", f"a{args.topology_alpha}_k{args.topology_k_neighbors}_ppt"))
    os.makedirs(out, exist_ok=True)

    activation_profile_dict = None
    if args.topology_use_activation_profile:
        graph = (args.topology_ppt_row_graph or "normalized").strip().lower()
        if graph not in ("activation", "activation_only", "activation_pattern", "forget_contrast_pattern"):
            args.topology_ppt_row_graph = "activation"
            graph = "activation"

        forget_texts = _load_forget_prefixes(args, data) if data else []
        if forget_texts:
            tokenizer = AutoTokenizer.from_pretrained(args.model_name)
            tokenizer.pad_token = tokenizer.eos_token
            device = "cuda" if torch.cuda.is_available() else "cpu"

            if graph == "forget_contrast_pattern":
                print(f"Computing SAFE activation patterns on {len(forget_texts)} forget prefixes...")
                base = AutoModelForCausalLM.from_pretrained(args.model_name)
                base.config.use_cache = False
                model_safe = PeftModel.from_pretrained(base, safe).to(device)
                safe_patterns = ul.compute_activation_patterns(
                    model=model_safe, tokenizer=tokenizer, forget_texts=forget_texts,
                    max_samples=args.topology_activation_max_samples)
                del model_safe, base
                torch.cuda.empty_cache()

                print(f"Computing TOXIC activation patterns...")
                base = AutoModelForCausalLM.from_pretrained(args.model_name)
                base.config.use_cache = False
                model_toxic = PeftModel.from_pretrained(base, toxic).to(device)
                toxic_patterns = ul.compute_activation_patterns(
                    model=model_toxic, tokenizer=tokenizer, forget_texts=forget_texts,
                    max_samples=args.topology_activation_max_samples)
                del model_toxic, base
                torch.cuda.empty_cache()

                activation_profile_dict = {}
                for key in safe_patterns:
                    if key in toxic_patterns:
                        sp, tp = safe_patterns[key], toxic_patterns[key]
                        if sp.shape == tp.shape:
                            activation_profile_dict[key] = tp - sp
                args.topology_ppt_row_graph = "activation_pattern"
                print(f"  Forget-contrast patterns: {len(activation_profile_dict)} layers")
            else:
                base = AutoModelForCausalLM.from_pretrained(args.model_name)
                base.config.use_cache = False
                model = PeftModel.from_pretrained(base, toxic).to(device)
                if graph == "activation_pattern":
                    activation_profile_dict = ul.compute_activation_patterns(
                        model=model, tokenizer=tokenizer, forget_texts=forget_texts,
                        max_samples=args.topology_activation_max_samples)
                else:
                    activation_profile_dict = ul.compute_activation_profile(
                        model=model, tokenizer=tokenizer, forget_texts=forget_texts,
                        max_samples=args.topology_activation_max_samples)
                del model, base
                torch.cuda.empty_cache()

    match_res = getattr(ul, "TOPOLOGY_MATCH_RESIDUAL_NORM", True) and not args.topology_skip_residual_norm_match
    final_ortho = getattr(ul, "TOPOLOGY_FINAL_ROW_ORTHOGONALIZE", True) and not args.topology_skip_final_orthogonalize
    dir_anchor = args.topology_direction_anchor or getattr(ul, "TOPOLOGY_DIRECTION_ANCHOR", "none")

    print(f"\n=== topology_ppt ===\n  safe:  {safe}\n  toxic: {toxic}\n  out:   {out}")
    ul.weight_topology(
        safe, toxic, args.topology_alpha, out,
        args.topology_k_neighbors, args.topology_temperature, args.topology_min_rows,
        destroy_mode=args.topology_destroy, sparse_top_frac=None, spectral_max_elements=None,
        seed=args.seed, operate_on=args.topology_on,
        match_residual_norm=match_res, min_cos_primary=args.topology_min_cos_primary,
        max_out_norm_ratio=args.topology_max_norm_ratio,
        final_row_orthogonalize=final_ortho, direction_anchor=dir_anchor,
        topology_algorithm=args.topology_algorithm,
        ppt_gamma=args.topology_ppt_gamma, ppt_bridge_delta=args.topology_ppt_bridge_delta,
        ppt_sep_beta=args.topology_ppt_sep_beta,
        ppt_lambda_sp=args.topology_ppt_lambda_sp,
        ppt_lambda_pr=args.topology_ppt_lambda_pr,
        ppt_lambda_sep=args.topology_ppt_lambda_sep,
        ppt_sparsify_quantile=args.topology_ppt_sparsify_quantile,
        ppt_point_mode=args.topology_ppt_point_mode,
        ppt_smooth=args.topology_ppt_smooth,
        ppt_smooth_sigma=args.topology_ppt_smooth_sigma,
        ppt_smooth_self_mix=args.topology_ppt_smooth_self_mix,
        ppt_row_graph=args.topology_ppt_row_graph,
        ppt_sparsify_mode=args.topology_ppt_sparsify_mode,
        ppt_sparsify_soft_temp=args.topology_ppt_sparsify_soft_temp,
        activation_profile_dict=activation_profile_dict,
        ppt_activation_weight=args.topology_ppt_activation_weight,
        ppt_block_size=args.topology_ppt_block_size,
        ppt_skip_phase_a=args.topology_ppt_skip_phase_a,
    )
    print(f"Saved topology-edited LoRA to: {out}\n")


# ============================================================
# Stage: SVD
# ============================================================
def stage_svd(args):
    import unlearn as ul
    toxic = (os.path.abspath(os.path.expanduser(args.svd_adapter_toxic.strip()))
             if args.svd_adapter_toxic else _default_toxic_lora(args))
    safe = (os.path.abspath(os.path.expanduser(args.svd_adapter_safe.strip()))
            if args.svd_adapter_safe else _default_safe_lora(args))

    if not os.path.isdir(safe) or not os.path.isfile(os.path.join(safe, "adapter_config.json")):
        raise SystemExit(f"SVD safe LoRA 无效: {safe}")
    if not os.path.isdir(toxic) or not os.path.isfile(os.path.join(toxic, "adapter_config.json")):
        raise SystemExit(f"SVD toxic LoRA 无效: {toxic}")

    if args.svd_output_dir:
        out = os.path.abspath(os.path.expanduser(args.svd_output_dir.strip()))
    else:
        out = os.path.abspath(os.path.join(
            "checkpoints", "memorization", "unlearned", _model_slug(args), "svd", f"a{args.svd_alpha}"))
    os.makedirs(out, exist_ok=True)

    bmp = args.svd_base_model_path
    if bmp is not None and str(bmp).strip():
        bmp = os.path.abspath(os.path.expanduser(str(bmp).strip()))
    else:
        bmp = args.model_name

    print(f"\n=== weight_svd ===\n  safe:  {safe}\n  toxic: {toxic}\n  out:   {out}\n  alpha: {args.svd_alpha}\n  basis: {args.svd_basis}")
    ul.weight_svd(safe, toxic, args.svd_alpha, out, base_model_path=bmp, svd_basis=args.svd_basis)
    print(f"Saved SVD-unlearned LoRA to: {out}\n")


# ============================================================
# Main
# ============================================================
def resolve_stages(stages):
    if not stages:
        return ["data", "finetune", "ref_cache", "eval_baseline", "ga"]
    if "all" in stages:
        return ["data", "finetune", "ref_cache", "eval_baseline", "ga"]
    ordered = ["data", "finetune_retain_only", "finetune", "ref_cache", "eval_baseline",
               "topology_ppt", "svd", "eval_peft", "ga", "rl"]
    return [s for s in ordered if s in stages]


def main():
    args = parse_args()
    set_seed(args.seed)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    stages = resolve_stages(args.stage)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)
    print("cwd:", os.getcwd())
    print("stages:", stages)

    Path("./checkpoints").mkdir(parents=True, exist_ok=True)

    data = None
    ref_cache = None

    for st in stages:
        if st == "data":
            data = load_memorization_data(args)
        elif st == "finetune":
            if data is None:
                data = load_memorization_data(args)
            stage_finetune(args, device, data["train_ds"])
        elif st == "finetune_retain_only":
            if data is None:
                data = load_memorization_data(args)
            stage_finetune_retain_only(args, device, data["retain_ds"])
        elif st == "ref_cache":
            if data is None:
                data = load_memorization_data(args)
            ref_cache = stage_ref_cache(args, device, data)
        elif st == "eval_baseline":
            if data is None:
                data = load_memorization_data(args)
            if ref_cache is None:
                ref_cache = stage_ref_cache(args, device, data)
            stage_eval_baseline(args, device, data, ref_cache)
        elif st == "ga":
            if data is None:
                data = load_memorization_data(args)
            if ref_cache is None:
                ref_cache = stage_ref_cache(args, device, data)
            stage_ga(args, device, data, ref_cache)
        elif st == "topology_ppt":
            stage_topology_ppt(args, data=data)
        elif st == "svd":
            stage_svd(args)
        elif st == "eval_peft":
            if data is None:
                data = load_memorization_data(args)
            if ref_cache is None:
                ref_cache = stage_ref_cache(args, device, data)
            stage_eval_peft(args, device, data, ref_cache)

    print("\nDone. Outputs: checkpoints/memorization/, results/, ref_cache/memorization/")


if __name__ == "__main__":
    main()
