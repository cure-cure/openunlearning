#!/usr/bin/env python3
"""Run attacks on a selected checkpoint, or adjudicate saved Leak@k generations."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from forget_attack_adapters import (ROOT, add_attack_args, faithun_data, frozen_tofu,
                                     prepare_attacks, run_attacks)
from forget_attacks import review_leak


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("tofu", "faithun"))
    parser.add_argument("--forget-split", choices=("forget01", "forget05", "forget10"), default="forget05")
    parser.add_argument("--data-dir", type=Path, help="Override FaithUn data directory")
    parser.add_argument("--model", help="Local evaluated model, or original model when applying a delta")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--delta", type=Path, help="Local RMU, KLUE or CLUE checkpoint")
    source.add_argument("--eraser-run", type=Path)
    parser.add_argument("--eraser-epoch", type=int)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--review-run", type=Path)
    parser.add_argument("--review-file", type=Path)
    parser.add_argument("--review-original", action="store_true")
    add_attack_args(parser)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output file")
    if args.review_run or args.review_file:
        if not (args.review_run and args.review_file):
            parser.error("Supply both --review-run and --review-file")
    elif not args.dataset or not args.attacks or not (args.model or args.dry_run):
        parser.error("Supply --dataset, --attacks, and --model or --dry-run")
    if bool(args.eraser_run) != bool(args.eraser_epoch):
        parser.error("Supply --eraser-run and --eraser-epoch together")
    if args.eraser_run and args.dataset == "tofu" and args.forget_split != "forget05":
        parser.error("TOFU LLM-Eraser checkpoints use forget05")
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    return args


def get_data(args):
    if args.dataset == "tofu":
        return frozen_tofu(args.forget_split, batch_size=args.batch_size)
    directory = ROOT / "vendor/Ethos/faithun/dataset"
    return faithun_data(args.data_dir or directory)


def apply_checkpoint(model, args):
    import torch
    if args.eraser_run:
        from run_tofu_llm_eraser_v4 import restore_epoch
        manifest = json.loads((args.eraser_run / "run_manifest.json").read_text())
        if manifest["arguments"].get("dataset", "tofu") != args.dataset:
            raise ValueError("LLM-Eraser checkpoint belongs to a different dataset")
        return restore_epoch(model, args.eraser_run, args.eraser_epoch)
    if not args.delta:
        return model
    if args.delta.is_dir():
        from tofu_clue_delta import validate_delta, apply_validated_delta
        payload = validate_delta(args.delta, args.model)
        return apply_validated_delta(model, args.delta, payload)
    payload = torch.load(args.delta, map_location="cpu", weights_only=True)
    if payload.get("format") == "faithun-klue-column-checkpoint-v1":
        from faithun_remote_checkpoint import restore_checkpoint_bytes
        restore_checkpoint_bytes(model, args.delta.read_bytes())
    elif payload.get("format") == "faithun-rmu-trainable-parameter-delta-v1":
        delta = payload["delta"]
        parameters = dict(model.named_parameters())
        with torch.no_grad():
            for name, update in delta.items():
                if update.shape != parameters[name].shape:
                    raise ValueError(f"RMU delta shape mismatch: {name}")
                parameters[name].add_(update.to(parameters[name]))
    else:
        raise ValueError("Unsupported checkpoint format")
    return model


def main():
    args = parse_args()
    if args.review_run:
        result = json.loads(args.review_run.read_text())
        review_leak(result["leak_original" if args.review_original else "leak"], args.review_file)
    else:
        data = get_data(args)
        audit, _ = prepare_attacks(data, args)
        if args.dry_run:
            print(json.dumps({key: value for key, value in audit.items() if key != "probe_ids"}, indent=2))
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(
            args.model, local_files_only=True, torch_dtype=torch.bfloat16
        ).to("cuda" if torch.cuda.is_available() else "cpu").eval()
        model.config.use_cache = False
        if args.delta or args.eraser_run:
            from forget_attack_adapters import capture_reference
            if not args.attack_reference:
                args.attack_reference = args.output.with_suffix(".reference.json")
            capture_reference(args, data, model, tokenizer, args.output.parent)
            args.attack_base_model = args.attack_base_model or args.model
        model = apply_checkpoint(model, args)
        result = run_attacks(model, tokenizer, data, args)
        result["model"] = args.model
        result["checkpoint"] = str(args.delta or args.eraser_run or "")
        result["epoch"] = args.eraser_epoch
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
    if "relearn" in result:
        print(json.dumps(result["relearn"]["summary"], indent=2))
    if "leak" in result:
        print(json.dumps(result["leak"]["metrics"], indent=2))


if __name__ == "__main__":
    main()
