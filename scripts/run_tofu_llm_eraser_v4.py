#!/usr/bin/env python3
"""LLM-Eraser score path with canonical localization and dataset-specific evaluation."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import time

import torch
from safetensors.torch import save_file

from llm_eraser import (PruningPlan, Tuning, attach_adapters, batches_for_epoch,
                        localize, merge_adapters, restore_stage, training_step)
from tofu_phase_b import DEFAULT_VIEWS, ROOT, digest
from tofu_eraser_data import SEED, load_splits, validate_bundle
from native_views import add_dataset_args, load_native, require_model


RATIOS = (.05, .10, .15, .20)
UPSTREAM = "https://github.com/mmichaelzhang/LLM-Eraser/tree/19be176d8036e23441670217c68f15d3f21b7399"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    add_dataset_args(parser)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--views", type=Path)
    parser.add_argument("--phase-b", choices=("canonical", "multi"), default="multi")
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=4, help="Forget facts per optimizer step")
    parser.add_argument("--microbatch", type=int, default=2)
    parser.add_argument("--eval-batch", type=int, default=1)
    parser.add_argument("--epochs-per-round", type=int, default=2)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--temperature", type=float, default=1.)
    parser.add_argument("--contrast-temperature", type=float, default=.1)
    parser.add_argument("--divergence-weight", type=float, default=1.)
    parser.add_argument("--contrast-weight", type=float, default=1.)
    args = parser.parse_args()
    if not args.preflight:
        require_model(parser, args)
        args.model = Path(args.model)
    if not args.preflight and args.output_dir is None:
        parser.error("--output-dir is required for training")
    if min(args.max_length, args.microbatch, args.eval_batch, args.epochs_per_round, args.rank) < 1:
        parser.error("Lengths, epochs, batch sizes and rank must be positive")
    if not 2 <= args.batch_size <= 190:
        parser.error("--batch-size must be between 2 and 190")
    for name in ("temperature", "contrast_temperature", "learning_rate",
                 "divergence_weight", "contrast_weight"):
        value = getattr(args, name)
        if not math.isfinite(value) or value <= 0:
            parser.error(f"{name} must be positive and finite")
    return args


def save_stage(path, model, plan):
    """Save only cumulative group masks and the current round's low-rank factors."""
    state = {key: mask for key, mask in plan.masks.items()}
    state.update({name: value.detach().cpu() for name, value in model.named_parameters()
                  if value.requires_grad})
    save_file(state, str(path))


def restore_epoch(model, directory, epoch):
    """Restore a scored epoch on the original base model for inference or evaluation."""
    directory = Path(directory)
    manifest = json.loads((directory / "run_manifest.json").read_text())
    length = manifest["arguments"]["epochs_per_round"]
    if not 1 <= epoch <= length * len(manifest["cumulative_pruning"]):
        raise ValueError("Epoch is outside the run")
    epochs = [*range(length, epoch, length), epoch]
    paths = [directory / f"adapter_epoch_{i:03d}.safetensors" for i in epochs]
    return restore_stage(model, paths, Tuning(**manifest["tuning"]))


def train_epoch(model, reference, optimizer, config, views, retain, epoch, args, batch):
    totals = {}
    steps = 0
    model.train()
    def pack(rows):
        return [batch(rows[i:i + args.microbatch]) for i in range(0, len(rows), args.microbatch)]

    for forget, preserve in batches_for_epoch(views, retain, epoch - 1, args.batch_size, SEED):
        losses = training_step(model, reference, optimizer, [pack(group) for group in forget], pack(preserve), config)
        for key, value in losses.items():
            totals[key] = totals.get(key, 0.) + value
        steps += 1
    return {"steps": steps, "forget_facts": len(views), "forget_queries": sum(map(len, views)),
            "retain_facts": len(retain),
            "mean_step_losses": {key: value / steps for key, value in totals.items()}}


def main():
    args = parse_args()
    native = None
    if args.dataset != "tofu":
        native = load_native(args.dataset, args.data_dir)
    elif args.views is None:
        args.views = DEFAULT_VIEWS
    splits = load_splits(args.views, args.phase_b == "canonical", native=native)
    if args.batch_size > len(splits.update_forget):
        raise ValueError("Batch size exceeds the number of update facts")
    config = Tuning(rank=args.rank, learning_rate=args.learning_rate,
                    temperature=args.temperature, contrast_temperature=args.contrast_temperature,
                    divergence_weight=args.divergence_weight, contrast_weight=args.contrast_weight)
    manifest = {
        "method": "LLM-Eraser-S", "dataset": {"tofu": "TOFU/forget05", "faithun": "FaithUn"}[args.dataset], "upstream": UPSTREAM,
        "paper": "https://zhoujingbo.github.io/paper/2025LLMEraserKDD.pdf",
        "arguments": {key: str(value) if isinstance(value, Path) else value
                      for key, value in vars(args).items()},
        "data": splits.audit, "tuning": asdict(config), "cumulative_pruning": RATIOS,
        "localization": "canonical only, Eq. 7 diagonal empirical Fisher approximation, alpha=0.1",
        "grouping": "global per family, MLP channels and complete GQA KV groups",
        "optimizer": "AdamW on LoRA A/B only, zero weight decay, fresh optimizer each round",
        "reference": "fixed pre-pruning full model",
        "phase_b": "Eq. 11-14, all forget views in one update per fact, one pooled contrastive representation per fact, canonical retain",
        "evaluation": "native MCQA" if native else "frozen cyclic v4",
        "evaluation_schedule": "MIA and WikiText-2, baseline, each prune and each epoch",
        "checkpoint": "per-epoch masks and factors, merge at round boundaries",
    }
    if args.preflight:
        print(json.dumps({**manifest, "data": {k: len(v) if isinstance(v, list) else v
                                               for k, v in splits.audit.items()}}, indent=2))
        return
    if not torch.cuda.is_available():
        raise RuntimeError("Run the training entry point on the GPU server")
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
    from tofu_clue_common import encode_pair, evaluation_mode, tensor_batch, write_json

    set_seed(SEED)
    if native:
        from native_eval import NativeEvaluator
        bundle = native
        evaluator = NativeEvaluator(bundle)
    else:
        from tofu_unified_runtime import (attach_model_utility, evaluate_frozen, load_tofu_bundle,
                                          validate_epoch0)
        bundle = load_tofu_bundle(ROOT, SEED)
        validate_bundle(bundle)
    manifest["source_hashes"] = bundle.source_hashes
    manifest["model_config_sha256"] = digest(args.model / "config.json")
    index = args.model / "model.safetensors.index.json"
    if index.exists():
        manifest["model_index_sha256"] = digest(index)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    tokenizer.pad_token = tokenizer.eos_token
    def encode(pair):
        return encode_pair(tokenizer, pair, args.max_length)

    loc_f = [encode(pair) for pair in splits.localization_forget]
    loc_r = [encode(pair) for pair in splits.localization_retain]
    views = [[encode(pair) for pair in routes] for routes in splits.update_forget]
    retain = [encode(pair) for pair in splits.update_retain]
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "run_manifest.json", manifest)
    load_options = dict(local_files_only=True, torch_dtype=torch.bfloat16,
                        device_map={"": 0}, attn_implementation="sdpa")
    model = AutoModelForCausalLM.from_pretrained(args.model, **load_options)
    model.config.use_cache = False
    if model.config.model_type != "llama":
        raise ValueError("Expected a Llama target")
    plan = PruningPlan(model)
    device = next(model.parameters()).device

    def batch(rows):
        return tensor_batch(rows, tokenizer, device)

    history = []
    baseline = None

    def evaluate(name, round_number, epoch, details):
        nonlocal baseline
        started = time.monotonic()
        with evaluation_mode(model) as eval_device:
            if native:
                result = evaluator.evaluate(model, tokenizer, eval_device)
                if epoch == 0 and round_number == 0:
                    evaluator.baseline = result
            else:
                result = evaluate_frozen(model, tokenizer, bundle, eval_device,
                                         batch_size=args.eval_batch, seed=SEED, progress=True)
                if baseline is None:
                    write_json(output / "epoch0_baseline_match.json", validate_epoch0(result, ROOT))
                baseline = attach_model_utility(result, baseline)
        metrics = result["summary"]
        result.update({"round": round_number, "epoch": epoch, "stage": name,
                       "ua": float(metrics["UA"]["accuracy"]), "full_evaluation": True,
                       "seconds": time.monotonic() - started, **details})
        prefix = "faithun_eval" if native else "v4_eval"
        filename = f"{prefix}_{name}.json"
        write_json(output / filename, result)
        history.append({"result_file": filename, **{k: v for k, v in result.items() if k != "records"}})
        write_json(output / "periodic_eval.json", history)
        print(f"FULL_EVAL {name} UA={result['ua']:.2%} TA={metrics['TA']['accuracy']:.2%}", flush=True)

    evaluate("epoch_000", 0, 0, {})
    reference = AutoModelForCausalLM.from_pretrained(args.model, **load_options)
    reference.requires_grad_(False).eval()
    reference.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    epoch = 0
    for number, ratio in enumerate(RATIOS, 1):
        print(f"LOCALIZE round={number} target={ratio:.1%}", flush=True)
        scores = localize(model, plan, [batch([row]) for row in loc_f], [batch([row]) for row in loc_r])
        plan.select(scores, ratio)
        report = plan.report(model)
        report["target"] = ratio
        save_file({**plan.masks, **{f"score_{k}": v for k, v in scores.items()}},
                  str(output / f"pruning_round_{number:02d}.safetensors"))
        evaluate(f"prune_{number:02d}", number, epoch, {"pruning": report})
        parameters = attach_adapters(model, plan, config)
        optimizer = torch.optim.AdamW(parameters, lr=config.learning_rate, weight_decay=0.)
        report = {**report, "trainable_lora_parameters": sum(p.numel() for p in parameters)}
        for _ in range(args.epochs_per_round):
            epoch += 1
            state = train_epoch(model, reference, optimizer, config, views, retain, epoch, args, batch)
            plan.check()
            checkpoint = f"adapter_epoch_{epoch:03d}.safetensors"
            save_stage(output / checkpoint, model, plan)
            evaluate(f"epoch_{epoch:03d}", number, epoch,
                     {"pruning": report, "train": state, "checkpoint": checkpoint})
        del optimizer, parameters
        merge_adapters(plan)
    write_json(output / "run_completion.json", {"status": "completed", "epochs": epoch,
                                                "rounds": len(RATIOS), "last_result": history[-1]["result_file"]})


if __name__ == "__main__":
    main()
