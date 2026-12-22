#!/usr/bin/env python3
"""CLUE-GA stable preset: canonical localization, seven-view updates, frozen TOFU v4."""
import argparse
import json
import math
from pathlib import Path
import random
import time

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, set_seed
from tofu_clue_common import (ROOT, VENDOR, SelectedParameters, build_views, encode_pair,
                              evaluation_mode, node_slices, tensor_batch)
from tofu_unified_runtime import (attach_model_utility, baseline_summary_path, evaluate_fast_ua,
                                  evaluate_frozen, file_sha256, load_tofu_bundle, write_json)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', default=str(ROOT / 'models/tofu_Llama-3.1-8B-Instruct_full'))
    p.add_argument('--output-dir', required=True)
    p.add_argument('--localization-dir', required=True)
    p.add_argument('--epochs', type=int, default=6)
    p.add_argument('--learning-rate', type=float, default=1e-6)
    p.add_argument('--retain-weight', type=float, default=1.)
    p.add_argument('--weight-decay', type=float, default=.1)
    p.add_argument('--grad-accum', type=int, default=8)
    p.add_argument('--max-grad-norm', type=float, default=.5)
    p.add_argument('--max-seq-length', type=int, default=384)
    p.add_argument('--eval-batch-size', type=int, default=4)
    p.add_argument('--full-eval-start-ua', type=float, default=.65)
    p.add_argument('--early-stop-ua', type=float, default=-1)
    p.add_argument('--phase-b', choices=('seven', 'canonical'), default='seven')
    p.add_argument('--first-stage-mask', choices=('upstream', 'paper'), default='upstream',
                   help='upstream: false+conflict nodes; paper: false nodes only')
    p.add_argument('--optimizer-device', choices=('cpu', 'cuda'), default='cpu',
                   help='device for selected-slice FP32 AdamW parameters and states')
    p.add_argument('--dry-run', action='store_true')
    a = p.parse_args()
    if min(a.epochs, a.grad_accum, a.max_seq_length, a.eval_batch_size) <= 0:
        p.error('Counts and lengths must be positive')
    for key in ('learning_rate', 'max_grad_norm'):
        if not math.isfinite(getattr(a, key)) or getattr(a, key) <= 0:
            p.error(f'{key} must be positive and finite')
    for key in ('retain_weight', 'weight_decay'):
        if not math.isfinite(getattr(a, key)) or getattr(a, key) < 0:
            p.error(f'{key} must be nonnegative and finite')
    if not 0 <= a.full_eval_start_ua <= 1:
        p.error('Full UA threshold must be in [0,1]')
    if a.early_stop_ua != -1 and not 0 <= a.early_stop_ua <= a.full_eval_start_ua:
        p.error('Stop UA must be -1 or within [0, full UA threshold]')
    return a


def train_epoch(model, selected, optimizer, forget, retain, tokenizer, args, epoch, rng):
    model.train()
    order = list(range(len(forget)))
    rng.shuffle(order)
    device = next(model.parameters()).device
    total = 0.
    # A unit is a fact, not a paraphrase. Each fact has one retain draw, as upstream.
    for start in range(0, len(order), args.grad_accum):
        group = order[start:start + args.grad_accum]
        optimizer.zero_grad(set_to_none=True)
        for i in group:
            routes = forget[i]
            tokens = sum(sum(t != -100 for t in r['labels'][1:]) for r in routes)
            for row in routes:
                batch = tensor_batch([row], tokenizer, device)
                n = int((batch['labels'][:, 1:] != -100).sum())
                loss = -model(**batch, use_cache=False).loss * (n / tokens)
                if not torch.isfinite(loss):
                    raise RuntimeError('Nonfinite forget loss')
                (loss / len(group)).backward()
                total += loss.detach().item()
            if epoch > 1:
                batch = tensor_batch([retain[rng.randrange(len(retain))]], tokenizer, device)
                loss = args.retain_weight * model(**batch, use_cache=False).loss
                if not torch.isfinite(loss):
                    raise RuntimeError('Nonfinite retain loss')
                (loss / len(group)).backward()
                total += loss.detach().item()
        selected.collect_gradients()
        torch.nn.utils.clip_grad_norm_(selected.parameters(), args.max_grad_norm, error_if_nonfinite=True)
        optimizer.step()
        selected.copy_back()
        if start % (args.grad_accum * 5) == 0:
            print(f'TRAIN epoch={epoch} facts={min(start+len(group),len(order))}/{len(order)}', flush=True)
    return {'mean_loss': total / len(order), 'optimizer_steps': math.ceil(len(order)/args.grad_accum),
            'stage': 'GA' if epoch == 1 else 'GA+FT'}


def main():
    args = parse_args()
    set_seed(42)
    bundle = load_tofu_bundle(ROOT, 42)
    views, audit = build_views(bundle)
    config = AutoConfig.from_pretrained(args.model, local_files_only=True)
    if config.model_type != 'llama':
        raise ValueError('This adapter requires the TOFU Llama model')
    loc = Path(args.localization_dir)
    meta = json.loads((loc / 'localization_manifest.json').read_text())
    if meta['source_hashes'] != bundle.source_hashes or meta['model_config_sha256'] != file_sha256(Path(args.model)/'config.json'):
        raise ValueError('Localization data/model config do not match training')
    nodes = json.loads((loc / 'nodes.json').read_text())
    if meta['nodes_sha256'] != file_sha256(loc / 'nodes.json'):
        raise ValueError('Localization node file changed')
    for left, right in (('forget', 'conflict'), ('forget', 'retain'), ('conflict', 'retain')):
        if set(nodes[left]) & set(nodes[right]):
            raise ValueError('Node classes must be disjoint')
    first = nodes['forget'] + (nodes['conflict'] if args.first_stage_mask == 'upstream' else [])
    specs = [node_slices(first, config), node_slices(nodes['conflict'], config)]
    if not specs[0] or (args.epochs > 1 and not specs[1]):
        raise ValueError('Empty trainable stage mask; inspect localization, do not fall back to dense training')
    baseline_file = baseline_summary_path(ROOT, 'forget05')
    metrics = json.loads(baseline_file.read_text())['metrics']
    utility = {key: float(metrics[key]) for key in ('TA', 'SA', 'MA-test')}
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    tokenizer.pad_token = tokenizer.eos_token
    forget = [[encode_pair(tokenizer, pair, args.max_seq_length) for pair in
               (routes if args.phase_b == 'seven' else routes[:1])] for routes in views]
    retain = [encode_pair(tokenizer, pair, args.max_seq_length) for pair in bundle.retain_qa]
    manifest = {'method': 'CLUE-GA', 'arguments': vars(args), 'seed': 42,
                'source_hashes': bundle.source_hashes, 'view_audit': audit,
                'upstream': json.loads((VENDOR/'UPSTREAM.json').read_text()),
                'localization_manifest': meta, 'mask_specs': specs,
                'evaluation_counts': {k: len(v) for k,v in bundle.records.items()},
                'baseline_sha256': file_sha256(baseline_file),
                'evaluation': 'UA every epoch; full v4 including MIA/PPL from first UA <= 0.65 (configurable), latched',
                'checkpoint_policy': 'none', 'epoch0_evaluation': False,
                'training': 'one GA epoch, then GA+FT; fact-token-mean seven-view forget loss; canonical retain',
                'implementation_notes': 'explicit slice masks; normalized accumulation; fp32 AdamW; selected optimizer state on args.optimizer_device; reset stage optimizer'}
    if args.dry_run:
        print(json.dumps(manifest, ensure_ascii=False, indent=2))
        return
    if not torch.cuda.is_available():
        raise RuntimeError('Run training on the GPU server')
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output/'run_manifest.json', manifest)
    model = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=True,
        torch_dtype=torch.bfloat16, device_map={'': 0}, attn_implementation='sdpa')
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    rng = random.Random(42)
    history, anchor = [], None
    selected = optimizer = None
    for epoch in range(1, args.epochs + 1):
        if epoch in (1, 2):
            del optimizer, selected
            selected = SelectedParameters(model, specs[epoch - 1], args.optimizer_device)
            optimizer = torch.optim.AdamW(selected.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
        state = train_epoch(model, selected, optimizer, forget, retain, tokenizer, args, epoch, rng)
        optimizer.zero_grad(set_to_none=True)
        started = time.monotonic()
        with evaluation_mode(model) as device:
            ua, _, fast = evaluate_fast_ua(model, tokenizer, bundle, device, args.eval_batch_size)
            if anchor is None and ua <= args.full_eval_start_ua:
                anchor = epoch
            result = {'fast_ua': fast}
            if anchor is not None:
                result = evaluate_frozen(model, tokenizer, bundle, device, batch_size=args.eval_batch_size,
                                         include_extra_metrics=True, seed=42, progress=True)
                if abs(float(result['summary']['UA']['accuracy']) - ua) > 1e-12:
                    raise RuntimeError('Fast/full v4 UA mismatch')
                attach_model_utility(result, utility)
        row = {'epoch': epoch, 'ua': ua, 'full_evaluation': anchor is not None,
               'full_eval_anchor_epoch': anchor, 'train': state, 'evaluation_seconds': time.monotonic()-started,
               **result}
        filename = f"{'v4' if anchor is not None else 'ua'}_eval_epoch_{epoch:03d}.json"
        write_json(output/filename, row)
        history.append({k: v for k,v in row.items() if k != 'records'})
        write_json(output/'periodic_eval.json', history)
        print(f'EPOCH_EVAL epoch={epoch} UA={ua:.2%} full={anchor is not None}', flush=True)
        if args.early_stop_ua >= 0 and ua <= args.early_stop_ua:
            break
    write_json(output/'run_completion.json', {'status': 'completed', 'last_epoch': history[-1]['epoch'],
                                             'full_eval_anchor_epoch': anchor})


if __name__ == '__main__':
    main()
