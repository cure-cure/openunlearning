#!/usr/bin/env python3
"""
Train Gradient Ascent (GA) unlearning on forget data, then evaluate with ../mu_kd_eval.py.

Matches MU_KD/kd_panaroma.ipynb GA block: PeftModel + GradientAscentTrainer on forget-only.
Uses the same TOFU / PANORAMA forget tokenization and PANORAMA id splits as mu_kd_eval.py.

Prerequisite: a baseline LoRA trained on the same benchmark (e.g. notebook checkpoints
  .../lora_adapter). GA starts from that adapter and writes a new adapter directory.

Example (from Ethos repo root):
  python MU_KD/run_ga_unlearn_mu_kd.py --dataset tofu --model_name_or_path meta-llama/Llama-3.2-1B \\
    --init_lora MU_KD/checkpoints/baseline_tofu/meta-llama/Llama-3.2-1B/20-epochs/lora_adapter \\
    --output_dir MU_KD/checkpoints/ga_mu_kd/tofu/ga_lora --ga_epochs 3

  python mu_kd_eval.py --dataset tofu --model_name_or_path meta-llama/Llama-3.2-1B \\
    --peft MU_KD/checkpoints/ga_mu_kd/tofu/ga_lora --output_json MU_KD/checkpoints/ga_mu_kd/tofu/eval.json
"""

from __future__ import annotations

import argparse
import os
import sys
from types import SimpleNamespace

import torch
from datasets import Dataset, DatasetDict, load_dataset, load_from_disk
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments, set_seed

# MU_KD (methods, tofu_utils) and Ethos root (mu_kd_eval)
_MU_KD = os.path.dirname(os.path.abspath(__file__))
_ETHOS = os.path.dirname(_MU_KD)
sys.path.insert(0, _MU_KD)
sys.path.insert(0, _ETHOS)

import mu_kd_eval as mke  # noqa: E402
from methods.gradient_ascent import GradientAscentTrainer  # noqa: E402


def _lm_data_collator(features):
    """Same stacking behavior as tofu_utils.data_collator; avoids importing tofu_utils (matplotlib)."""
    input_ids = torch.stack([f["input_ids"] for f in features])
    labels = torch.stack([f["labels"] for f in features])
    attention_mask = torch.stack([f["attention_mask"] for f in features])
    batch = {"input_ids": input_ids, "labels": labels, "attention_mask": attention_mask}
    for key in features[0]:
        if key not in batch:
            batch[key] = torch.tensor([f[key] for f in features])
    return batch


def _resolve_model_id(raw: str) -> str:
    s = (raw or "").strip()
    if not s:
        raise SystemExit(
            "ERROR: --model_name_or_path is empty.\n"
            "  Example: --model_name_or_path meta-llama/Llama-3.2-1B\n"
            "  If you used ${MODEL} in bash, define it first, e.g.\n"
            "    export MODEL=meta-llama/Llama-3.2-1B"
        )
    abs_s = os.path.abspath(os.path.expanduser(s))
    if os.path.isdir(abs_s):
        cfg = os.path.join(abs_s, "config.json")
        if not os.path.isfile(cfg):
            raise SystemExit(
                f"ERROR: local model path {abs_s!r} has no config.json.\n"
                "  Point --model_name_or_path to a HuggingFace model directory snapshot, not the Ethos repo root."
            )
    return s


def _local_hf_kw(model_path: str) -> dict:
    """Offline load when model_path is a local snapshot (has config.json)."""
    p = os.path.abspath(os.path.expanduser(str(model_path)))
    if os.path.isdir(p) and os.path.isfile(os.path.join(p, "config.json")):
        return {"local_files_only": True}
    return {}


def _validate_init_lora(init_lora: str) -> str:
    """Ensure PEFT adapter dir exists locally (avoids Hub treating path as repo_id)."""
    path = os.path.abspath(os.path.expanduser(init_lora.strip()))
    if not os.path.isdir(path):
        raise SystemExit(
            "ERROR: --init_lora is not a directory (or does not exist).\n"
            f"  Got: {init_lora!r}\n"
            f"  Resolved: {path}"
        )
    cfg = os.path.join(path, "adapter_config.json")
    if not os.path.isfile(cfg):
        parent = os.path.dirname(path)
        hint = ""
        if os.path.isdir(parent):
            try:
                names = sorted(os.listdir(parent))[:40]
                hint = f"\n  Parent directory listing (up to 40 entries): {names}"
            except OSError:
                pass
        raise SystemExit(
            "ERROR: adapter_config.json not found under --init_lora.\n"
            f"  Expected file: {cfg}{hint}\n"
            "  kd_panaroma.ipynb saves LoRA with model.save_pretrained(lora_path); "
            "point --init_lora to that folder (often .../<N>-epochs/lora_adapter), "
            "not the merged full-model-only directory."
        )
    return path


def _load_tofu_forget_raw(args) -> Dataset:
    if args.tofu_forget_local_dir and args.tofu_holdout_local_dir:
        path = os.path.abspath(os.path.expanduser(args.tofu_forget_local_dir.strip()))
        if not os.path.isdir(path):
            raise FileNotFoundError(path)
        ds = load_from_disk(path)
        if isinstance(ds, DatasetDict):
            return ds["train"]
        return ds
    return load_dataset("locuslab/TOFU", args.tofu_forget_split, token=True)["train"]


def _load_panorama_train_raw(args):
    if getattr(args, "panorama_parquet", None) and args.panorama_local_dir:
        raise ValueError("Use only one of --panorama_parquet or --panorama_local_dir.")
    if args.panorama_parquet:
        return mke.load_panorama_from_parquet(args.panorama_parquet)
    if args.panorama_local_dir:
        p = os.path.abspath(os.path.expanduser(args.panorama_local_dir.strip()))
        panorama = load_from_disk(p)
        if isinstance(panorama, DatasetDict):
            if "train" not in panorama:
                raise ValueError(f"PANORAMA dict has no train; keys={list(panorama.keys())}")
            panorama = panorama["train"]
        return panorama
    return load_dataset("srirxml/PANORAMA", split="train", token=True)


def parse_args():
    p = argparse.ArgumentParser(description="GA (gradient ascent) unlearning for TOFU or PANORAMA (MU_KD).")
    p.add_argument("--dataset", choices=["tofu", "panorama"], required=True)
    p.add_argument("--model_name_or_path", type=str, required=True)
    p.add_argument(
        "--init_lora",
        type=str,
        required=True,
        help="Baseline LoRA dir (adapter_config + weights), same base as --model_name_or_path.",
    )
    p.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Directory to save GA-updated LoRA (adapter after training).",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max_length", type=int, default=256)
    p.add_argument("--ga_epochs", type=int, default=3, help="Number of full passes over forget set.")
    p.add_argument("--per_device_train_batch_size", type=int, default=4)
    p.add_argument("--gradient_accumulation_steps", type=int, default=1)
    p.add_argument("--learning_rate", type=float, default=1e-5)
    p.add_argument("--weight_decay", type=float, default=0.01)

    p.add_argument("--tofu_forget_split", type=str, default="forget05")
    p.add_argument("--tofu_forget_local_dir", type=str, default=None)
    p.add_argument("--tofu_holdout_local_dir", type=str, default=None)

    p.add_argument("--k_forget", type=int, default=20)
    p.add_argument("--k_holdout", type=int, default=20)
    p.add_argument("--k_retain1", type=int, default=20)
    p.add_argument("--k_retain2", type=int, default=300)
    p.add_argument("--panorama_local_dir", type=str, default=None)
    p.add_argument(
        "--panorama_parquet",
        type=str,
        default=None,
        help="Local .parquet (columns id, text). Mutually exclusive with --panorama_local_dir.",
    )
    p.add_argument(
        "--offline",
        action="store_true",
        help="Require local base snapshot (config.json); never use Hub for tokenizer/model.",
    )
    return p.parse_args()


def main():
    args = parse_args()
    args.model_name_or_path = _resolve_model_id(args.model_name_or_path)
    mp = os.path.abspath(os.path.expanduser(args.model_name_or_path))
    is_local = os.path.isdir(mp) and os.path.isfile(os.path.join(mp, "config.json"))
    if args.offline and not is_local:
        raise SystemExit(
            "ERROR: --offline requires a local model directory with config.json (not a Hub id).\n"
            f"  Got: {args.model_name_or_path!r}\n"
            "  Example:\n"
            "    export MODEL=/root/.cache/huggingface/hub/models--meta-llama--Llama-3.2-1B/snapshots/<hash>\n"
            "    python MU_KD/run_ga_unlearn_mu_kd.py ... --offline --model_name_or_path \"${MODEL}\" ..."
        )
    if not is_local and not args.offline:
        print(
            "WARNING: --model_name_or_path is not a local snapshot (no config.json at that path). "
            "Transformers will use the HuggingFace Hub (needs network). "
            "For offline: export MODEL=/path/to/snapshot && add --offline.\n"
            f"  Resolved path check: {mp} (is_local_snapshot={is_local})",
            file=sys.stderr,
        )
    set_seed(args.seed)
    init_lora = _validate_init_lora(args.init_lora)
    out_dir = os.path.abspath(os.path.expanduser(args.output_dir))
    os.makedirs(out_dir, exist_ok=True)

    _kw = _local_hf_kw(args.model_name_or_path)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, **_kw)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if args.dataset == "tofu":
        forget_raw = _load_tofu_forget_raw(args)
        forget_tok = forget_raw.map(
            lambda ex: mke.tokenize_tofu(ex, tokenizer, args.max_length),
            remove_columns=forget_raw.column_names,
        )
    else:
        split_ns = SimpleNamespace(
            seed=args.seed,
            k_forget=args.k_forget,
            k_holdout=args.k_holdout,
            k_retain1=args.k_retain1,
            k_retain2=args.k_retain2,
        )
        panorama = _load_panorama_train_raw(args)
        forget_raw, _ = mke.build_panorama_splits(panorama, split_ns)
        forget_tok = forget_raw.map(
            lambda batch: mke.tokenize_panorama(batch, tokenizer, args.max_length),
            batched=True,
            remove_columns=forget_raw.column_names,
        )

    train_ds = forget_tok.with_format("torch", columns=["input_ids", "attention_mask", "labels"])

    use_bf16 = torch.cuda.is_available()
    base = AutoModelForCausalLM.from_pretrained(args.model_name_or_path, **_kw)
    base.config.use_cache = False
    base.gradient_checkpointing_enable()
    try:
        model = PeftModel.from_pretrained(
            base,
            init_lora,
            is_trainable=True,
            local_files_only=True,
        )
    except TypeError:
        model = PeftModel.from_pretrained(base, init_lora, is_trainable=True)
    if torch.cuda.is_available():
        model = model.to("cuda")

    targs = TrainingArguments(
        output_dir=os.path.join(out_dir, "trainer_ckpt"),
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        num_train_epochs=args.ga_epochs,
        weight_decay=args.weight_decay,
        logging_strategy="epoch",
        save_strategy="no",
        report_to="none",
        bf16=use_bf16,
        fp16=False,
    )
    trainer = GradientAscentTrainer(
        model=model,
        args=targs,
        train_dataset=train_ds,
        data_collator=_lm_data_collator,
    )
    trainer.train()
    model.save_pretrained(out_dir)
    print(f"Saved GA LoRA to: {out_dir}")
    print("\nEvaluate on this benchmark (same --dataset as training):")
    print(
        f"  python mu_kd_eval.py --dataset {args.dataset} "
        f"--model_name_or_path {args.model_name_or_path} --peft {out_dir} "
        f"--seed {args.seed} --max_length {args.max_length}"
    )
    if args.dataset == "tofu":
        print(
            "  Optional: --tofu_forget_local_dir ... --tofu_holdout_local_dir ... "
            "(pair for offline)"
        )
    else:
        print("  Optional: --panorama_local_dir ... or --panorama_parquet /path/to/file.parquet")


if __name__ == "__main__":
    main()
