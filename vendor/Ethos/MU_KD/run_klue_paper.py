#!/usr/bin/env python3
"""
FaithUn KLUE (paper-aligned) and paper+QL variants for TOFU / PANORAMA.

  --variant paper  → weight_klue_paper
      Eq.3–4 attribution, mismatch (q',a), unforgotten samples,
      global top-n% masked GAret, UA early-stop.

  --variant ql     → weight_klue_paper_ql
      Same as paper, plus 3 neighbor-query templates + CS≥2/3 filter (opt A).

Example (from Ethos/):
  python MU_KD/run_klue_paper.py --dataset tofu --variant paper \\
    --model_name_or_path meta-llama/Llama-3.2-1B \\
    --init_lora_toxic path/to/toxic_lora --output_dir .../klue_paper/tofu

  python MU_KD/run_klue_paper.py --dataset tofu --variant ql --lr 3e-6 \\
    --model_name_or_path meta-llama/Llama-3.2-1B \\
    --init_lora_toxic path/to/toxic_lora --output_dir .../klue_paper_ql/tofu
"""

from __future__ import annotations

import argparse
import os
import sys
from types import SimpleNamespace

from datasets import Dataset, DatasetDict, load_dataset, load_from_disk
from transformers import AutoTokenizer, set_seed

_MU_KD = os.path.dirname(os.path.abspath(__file__))
_ETHOS = os.path.dirname(_MU_KD)
sys.path.insert(0, _MU_KD)
sys.path.insert(0, _ETHOS)

import mu_kd_eval as mke  # noqa: E402
import unlearn as ul  # noqa: E402


def _resolve_model_id(raw: str) -> str:
    s = (raw or "").strip()
    if not s:
        raise SystemExit("ERROR: --model_name_or_path is empty.")
    abs_s = os.path.abspath(os.path.expanduser(s))
    if os.path.isdir(abs_s) and not os.path.isfile(os.path.join(abs_s, "config.json")):
        raise SystemExit(f"ERROR: local model path {abs_s!r} has no config.json.")
    return s


def _validate_lora(path: str, flag: str) -> str:
    path = os.path.abspath(os.path.expanduser(path.strip()))
    if not os.path.isdir(path):
        raise SystemExit(f"ERROR: {flag} is not a directory: {path}")
    cfg = os.path.join(path, "adapter_config.json")
    if not os.path.isfile(cfg):
        raise SystemExit(f"ERROR: adapter_config.json missing under {flag}: {cfg}")
    return path


def _load_tofu_forget_raw(args) -> Dataset:
    if args.tofu_forget_local_dir and args.tofu_holdout_local_dir:
        path = os.path.abspath(os.path.expanduser(args.tofu_forget_local_dir.strip()))
        ds = load_from_disk(path)
        return ds["train"] if isinstance(ds, DatasetDict) else ds
    return load_dataset("locuslab/TOFU", args.tofu_forget_split, token=True)["train"]


def _load_tofu_holdout_raw(args) -> Dataset:
    if args.tofu_forget_local_dir and args.tofu_holdout_local_dir:
        path = os.path.abspath(os.path.expanduser(args.tofu_holdout_local_dir.strip()))
        ds = load_from_disk(path)
        return ds["train"] if isinstance(ds, DatasetDict) else ds
    # Hub: retain-side split paired with forget05
    split = "retain95" if "forget05" in args.tofu_forget_split else "retain90"
    return load_dataset("locuslab/TOFU", split, token=True)["train"]


def _load_panorama_train_raw(args):
    if args.panorama_parquet:
        return mke.load_panorama_from_parquet(args.panorama_parquet)
    if args.panorama_local_dir:
        p = os.path.abspath(os.path.expanduser(args.panorama_local_dir.strip()))
        panorama = load_from_disk(p)
        if isinstance(panorama, DatasetDict):
            panorama = panorama["train"]
        return panorama
    return load_dataset("srirxml/PANORAMA", split="train", token=True)


def _tofu_to_texts(ds: Dataset, limit: int) -> list:
    texts = []
    for ex in ds:
        q = str(ex.get("question", "")).strip()
        a = str(ex.get("answer", "")).strip()
        if q and a:
            texts.append(f"{q}\n{a}")
        elif a:
            texts.append(a)
        if len(texts) >= limit:
            break
    return texts


def parse_args():
    p = argparse.ArgumentParser(description="Paper-aligned KLUE (FaithUn) for TOFU/PANORAMA.")
    p.add_argument("--dataset", choices=["tofu", "panorama"], required=True)
    p.add_argument(
        "--variant",
        choices=["paper", "ql"],
        default="paper",
        help="paper=FaithUn KLUE; ql=paper KLUE + multi-neighbor CS≥threshold.",
    )
    p.add_argument(
        "--cs_threshold",
        type=float,
        default=2.0 / 3.0,
        help="QL only: keep neurons selected in ≥ this fraction of templates.",
    )
    p.add_argument("--model_name_or_path", type=str, required=True)
    p.add_argument(
        "--init_lora_toxic",
        type=str,
        required=True,
        help="LoRA that still knows forget knowledge (attribution / default init).",
    )
    p.add_argument(
        "--init_lora_safe",
        type=str,
        default=None,
        help="Safe/retain LoRA (optional; defaults to toxic). Used if --init_from safe.",
    )
    p.add_argument("--output_dir", type=str, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max_length", type=int, default=256)
    p.add_argument("--max_forget_samples", type=int, default=32)
    p.add_argument("--max_retain_samples", type=int, default=64)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--num_epochs", type=int, default=50)
    p.add_argument("--top_frac", type=float, default=0.05)
    p.add_argument("--superfic_alpha", type=float, default=10.0)
    p.add_argument("--n_mismatch", type=int, default=5)
    p.add_argument("--forget_weight", type=float, default=0.7)
    p.add_argument("--retain_weight", type=float, default=1.0)
    p.add_argument("--early_stop_ua", type=float, default=0.33)
    p.add_argument("--init_from", choices=["toxic", "safe"], default="toxic")
    p.add_argument(
        "--fixed_mask",
        action="store_true",
        help="Compute neuron mask once (faster); paper recomputes each epoch.",
    )

    p.add_argument("--tofu_forget_split", type=str, default="forget05")
    p.add_argument("--tofu_forget_local_dir", type=str, default=None)
    p.add_argument("--tofu_holdout_local_dir", type=str, default=None)
    p.add_argument("--k_forget", type=int, default=20)
    p.add_argument("--k_holdout", type=int, default=20)
    p.add_argument("--k_retain1", type=int, default=20)
    p.add_argument("--k_retain2", type=int, default=300)
    p.add_argument("--panorama_local_dir", type=str, default=None)
    p.add_argument("--panorama_parquet", type=str, default=None)
    return p.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    args.model_name_or_path = _resolve_model_id(args.model_name_or_path)
    toxic = _validate_lora(args.init_lora_toxic, "--init_lora_toxic")
    safe = _validate_lora(args.init_lora_safe, "--init_lora_safe") if args.init_lora_safe else toxic
    out_dir = os.path.abspath(os.path.expanduser(args.output_dir))
    os.makedirs(out_dir, exist_ok=True)

    _kw = {}
    mp = os.path.abspath(os.path.expanduser(args.model_name_or_path))
    if os.path.isdir(mp) and os.path.isfile(os.path.join(mp, "config.json")):
        _kw["local_files_only"] = True
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, **_kw)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if args.dataset == "tofu":
        forget_texts = _tofu_to_texts(_load_tofu_forget_raw(args), args.max_forget_samples)
        retain_texts = _tofu_to_texts(_load_tofu_holdout_raw(args), args.max_retain_samples)
    else:
        split_ns = SimpleNamespace(
            seed=args.seed,
            k_forget=args.k_forget,
            k_holdout=args.k_holdout,
            k_retain1=args.k_retain1,
            k_retain2=args.k_retain2,
        )
        train_raw = _load_panorama_train_raw(args)
        forget_ds, holdout_ds = mke.build_panorama_splits(train_raw, split_ns)
        forget_texts = [str(x["text"]) for x in forget_ds][: args.max_forget_samples]
        retain_texts = [str(x["text"]) for x in holdout_ds][: args.max_retain_samples]

    if not forget_texts:
        raise SystemExit("ERROR: empty forget_texts")
    if not retain_texts:
        retain_texts = forget_texts[: min(8, len(forget_texts))]

    print(
        f"KLUE runner variant={args.variant}: forget={len(forget_texts)} retain={len(retain_texts)}"
    )
    common = dict(
        adapter_path_toxic=toxic,
        adapter_path_safe=safe,
        output_path=out_dir,
        base_model_path=args.model_name_or_path,
        tokenizer=tokenizer,
        forget_texts=forget_texts,
        retain_texts=retain_texts,
        top_frac=args.top_frac,
        lr=args.lr,
        num_epochs=args.num_epochs,
        forget_weight=args.forget_weight,
        retain_weight=args.retain_weight,
        superfic_alpha=args.superfic_alpha,
        n_mismatch=args.n_mismatch,
        seed=args.seed,
        max_forget_samples=args.max_forget_samples,
        max_retain_samples=args.max_retain_samples,
        max_seq_length=args.max_length,
        batch_size=args.batch_size,
        early_stop_ua=args.early_stop_ua,
        init_from=args.init_from,
        recompute_mask_each_epoch=not args.fixed_mask,
    )
    if args.variant == "ql":
        ul.weight_klue_paper_ql(**common, cs_threshold=args.cs_threshold)
    else:
        ul.weight_klue_paper(**common)
    print(f"Done. Full model at {out_dir}")


if __name__ == "__main__":
    main()
