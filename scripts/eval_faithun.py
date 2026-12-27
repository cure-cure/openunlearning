"""Evaluate a local target or restored checkpoint with the native FaithUn protocol."""
import argparse
import json
from pathlib import Path

from native_eval import NativeEvaluator
from native_views import load_native


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, help="JSON from the original model")
    parser.add_argument("--dry-run", action="store_true")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--delta", type=Path)
    source.add_argument("--eraser-run", type=Path)
    parser.add_argument("--eraser-epoch", type=int)
    args = parser.parse_args()
    if bool(args.eraser_run) != bool(args.eraser_epoch):
        parser.error("Pass --eraser-run and --eraser-epoch together")
    bundle = load_native("faithun", args.data_dir)
    if args.dry_run:
        print(json.dumps({name: len(rows) for name, rows in bundle.records.items()}))
        return
    if args.output.exists():
        parser.error("Choose a new output path")
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from eval_forget_attacks import apply_checkpoint

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, local_files_only=True
    ).to("cuda").eval()
    model.config.use_cache = False
    args.dataset = "faithun"
    model = apply_checkpoint(model, args)
    baseline = json.loads(args.baseline.read_text()) if args.baseline else None
    evaluator = NativeEvaluator(bundle, baseline)
    with torch.no_grad():
        result = evaluator.evaluate(model, tokenizer, next(model.parameters()).device)
    result.update(model=args.model, source_hashes=bundle.source_hashes)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
