#!/usr/bin/env python3
"""CLUE-PO with canonical localization and dataset-specific full evaluation."""
import argparse
import json
import math
from pathlib import Path
import random
import time

import torch
from tofu_phase_b import DEFAULT_VIEWS
from tofu_clue_delta import DeltaWriter, should_save_delta
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, set_seed
from tofu_clue_common import (ROOT, VENDOR, SelectedParameters, build_views, encode_pair,
                              evaluation_mode, node_slices, tensor_batch, encode_po_views,
                              LOCALIZATION_VERSION, PO_TARGET, check_localization_quality)
from native_views import add_dataset_args, load_native, load_views, require_model
from tofu_clue_common import file_sha256, write_json


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    add_dataset_args(p)
    p.add_argument('--model')
    p.add_argument('--output-dir', required=True)
    p.add_argument('--localization-dir', required=True)
    p.add_argument('--save-delta-ua', type=float, default=.60)
    p.add_argument('--epochs', type=int, default=6)
    p.add_argument('--learning-rate', type=float, default=1e-5)
    p.add_argument('--retain-weight', type=float, default=1.)
    p.add_argument('--weight-decay', type=float, default=.1)
    p.add_argument('--grad-accum', type=int, default=8)
    p.add_argument('--max-grad-norm', type=float, default=.5)
    p.add_argument('--max-seq-length', type=int, default=384)
    p.add_argument('--eval-batch-size', type=int, default=4)
    p.add_argument('--early-stop-ua', type=float, default=-1)
    p.add_argument('--phase-b', choices=('multi', 'canonical'), default='multi')
    p.add_argument('--views', type=Path)
    p.add_argument('--first-stage-mask', choices=('paper',), default='paper',
                   help='First epoch: forget nodes only; subsequent epochs: conflict only')
    p.add_argument('--optimizer-device', choices=('cpu', 'cuda'), default='cpu',
                   help='device for selected-slice FP32 AdamW parameters and states')
    p.add_argument('--data-preflight', action='store_true')
    p.add_argument('--dry-run', action='store_true')
    a = p.parse_args()
    if not a.data_preflight or a.dataset == 'tofu':
        require_model(p, a)
    if min(a.epochs, a.grad_accum, a.max_seq_length, a.eval_batch_size) <= 0:
        p.error('Counts and lengths must be positive')
    for key in ('learning_rate', 'max_grad_norm'):
        if not math.isfinite(getattr(a, key)) or getattr(a, key) <= 0:
            p.error(f'{key} must be positive and finite')
    for key in ('retain_weight', 'weight_decay'):
        if not math.isfinite(getattr(a, key)) or getattr(a, key) < 0:
            p.error(f'{key} must be nonnegative and finite')
    if a.early_stop_ua != -1 and not 0 <= a.early_stop_ua <= 1:
        p.error('Stop UA must be -1 or within [0,1]')
    if not 0 <= a.save_delta_ua <= 1:
        p.error('save-delta-ua must be in [0,1]')
    return a


def train_epoch(model, selected, optimizer, forget, retain, tokenizer, args, epoch, rng):
    model.train()
    order = list(range(len(forget)))
    rng.shuffle(order)
    device = next(model.parameters()).device
    total = po_total = retain_total = 0.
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
                loss = model(**batch, use_cache=False).loss * (n / tokens)
                if not torch.isfinite(loss):
                    raise RuntimeError('Nonfinite PO loss')
                (loss / len(group)).backward()
                total += loss.detach().item()
                po_total += loss.detach().item()
            if epoch > 1:
                batch = tensor_batch([retain[rng.randrange(len(retain))]], tokenizer, device)
                retain_nll = model(**batch, use_cache=False).loss
                loss = args.retain_weight * retain_nll
                retain_total += retain_nll.detach().item()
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
            'po_loss': po_total / len(order),
            'retain_nll': retain_total / len(order) if epoch > 1 else None,
            'retain_weight_applied': args.retain_weight if epoch > 1 else 0.,
            'aggregation': 'mean of fact-token-mean PO; mean of sampled retain QA NLL',
            'stage': 'PO' if epoch == 1 else 'PO+FT'}


def stage_specs(nodes, config):
    for left, right in (('forget', 'conflict'), ('forget', 'retain'), ('conflict', 'retain')):
        if set(nodes[left]) & set(nodes[right]):
            raise ValueError('Node classes must be disjoint')
    return [node_slices(nodes['forget'], config), node_slices(nodes['conflict'], config)]


def validate_localization(meta):
    if (meta.get('implementation_version') != LOCALIZATION_VERSION or
            meta.get('gate_binding') != {'read_log_alpha': 'edge_lr', 'write_log_alpha': 'node_lr'} or
            meta.get('canonical_only') is not True):
        raise ValueError('Old/incompatible localization: rerun corrected canonical localization in a new directory')


@torch.no_grad()
def monitor_nll(model, facts, tokenizer, device):
    """Fixed post-epoch examples, token mean within fact then mean across facts."""
    total = 0.
    for i, routes in enumerate(facts):
        tokens, value = 0, 0.
        for row in routes:
            batch = tensor_batch([row], tokenizer, device)
            n = int((batch['labels'][:, 1:] != -100).sum())
            loss = model(**batch, use_cache=False).loss
            if not torch.isfinite(loss) or n == 0:
                raise RuntimeError('Invalid monitoring NLL')
            tokens += n
            value += float(loss) * n
        total += value / tokens
        if (i+1) % 50 == 0:
            print(f'NLL_MONITOR facts={i+1}/{len(facts)}', flush=True)
    return total / len(facts)


def main():
    args = parse_args()
    set_seed(42)
    native = args.dataset != 'tofu'
    if native:
        bundle = load_native(args.dataset, args.data_dir)
        views, audit = load_views(bundle, args.views, args.phase_b == 'canonical')
        if args.data_preflight and args.model is None:
            print(json.dumps({'method': 'CLUE-PO', 'view_audit': audit,
                              'localization_forget': len(bundle.forget_qa),
                              'localization_retain': len(bundle.retain_qa),
                              'po_target': PO_TARGET}, ensure_ascii=False, indent=2))
            return
    else:
        from tofu_unified_runtime import (attach_model_utility, baseline_summary_path,
                                         evaluate_frozen, load_tofu_bundle)
        bundle = load_tofu_bundle(ROOT, 42)
        if args.phase_b == 'canonical':
            views = [[pair] for pair in bundle.forget_qa]
            audit = {'views_per_fact': {1: len(views)}, 'facts': len(views)}
        else:
            views, audit = build_views(bundle, args.views or DEFAULT_VIEWS)
    config = AutoConfig.from_pretrained(args.model, local_files_only=True)
    if config.model_type != 'llama':
        raise ValueError('This adapter requires a Llama model')
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    tokenizer.pad_token = tokenizer.eos_token
    forget = encode_po_views(tokenizer, views, args.max_seq_length, canonical_only=args.phase_b == 'canonical')
    original = [[encode_pair(tokenizer, pair, args.max_seq_length) for pair in routes] for routes in views]
    retain = [encode_pair(tokenizer, pair, args.max_seq_length) for pair in bundle.retain_qa]
    monitor_indices = sorted(random.Random(42).sample(range(len(retain)), min(200, len(retain))))
    monitor_retain = [[retain[i]] for i in monitor_indices]
    if args.data_preflight:
        print(json.dumps({'method': 'CLUE-PO', 'view_audit': audit,
                          'po_target': PO_TARGET, 'update_views_per_fact': audit['views_per_fact'],
                          'stages': ['forget-only PO', 'conflict-only PO+FT'],
                          'full_eval_from_epoch': 0 if native else 1}, ensure_ascii=False, indent=2))
        return
    loc = Path(args.localization_dir)
    meta = json.loads((loc / 'localization_manifest.json').read_text())
    validate_localization(meta)
    if meta['source_hashes'] != bundle.source_hashes or meta['model_config_sha256'] != file_sha256(Path(args.model)/'config.json'):
        raise ValueError('Localization data/model config do not match training')
    nodes = json.loads((loc / 'nodes.json').read_text())
    if meta['nodes_sha256'] != file_sha256(loc / 'nodes.json'):
        raise ValueError('Localization node file changed')
    coverage = check_localization_quality(nodes, config)
    specs = stage_specs(nodes, config)
    if not specs[0] or (args.epochs > 1 and not specs[1]):
        raise ValueError('Empty trainable stage mask; inspect localization, do not fall back to dense training')
    if not native:
        baseline_file = baseline_summary_path(ROOT, 'forget05')
        metrics = json.loads(baseline_file.read_text())['metrics']
        utility = {key: float(metrics[key]) for key in ('TA', 'SA', 'MA-test')}
    manifest = {'method': 'CLUE-PO', 'arguments': {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}, 'seed': 42,
                'source_hashes': bundle.source_hashes, 'view_audit': audit,
                'po': {'target': PO_TARGET, 'objective': 'positive replacement answer CE, upstream CL/CL_FT',
                       'adaptation': 'fixed target; upstream refusal CSV absent; approved views in both stages'},
                'nll_monitor': {'timing': 'post-epoch, no gradients', 'forget_facts': len(original),
                                'forget_views_per_fact': audit['views_per_fact'], 'retain_indices': monitor_indices,
                                'retain_source': 'training retain only; fixed seed42 sample, no evaluation labels'},
                'upstream': json.loads((VENDOR/'UPSTREAM.json').read_text()),
                'localization_manifest': meta, 'mask_specs': specs, 'mask_coverage': coverage,
                'evaluation_counts': {k: len(v) for k,v in bundle.records.items()},
                'baseline_sha256': None if native else file_sha256(baseline_file),
                'evaluation': 'native full evaluation including MIA/PPL' if native else 'full v4 including MIA/PPL',
                'checkpoint_policy': 'no full checkpoint; base-relative delta every epoch with UA <= save_delta_ua', 'epoch0_evaluation': native,
                'training': 'one forget-only PO epoch, then conflict-only PO+FT; approved views in both stages; canonical retain',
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
    delta_writer = DeltaWriter(args.model)
    rng = random.Random(42)
    history, anchor = [], 1
    if native:
        from native_eval import NativeEvaluator
        evaluator = NativeEvaluator(bundle)
        with evaluation_mode(model) as device:
            baseline = evaluator.evaluate(model, tokenizer, device)
        evaluator.baseline = baseline
        write_json(output / 'faithun_eval_epoch_000.json', baseline)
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
            if native:
                result = evaluator.evaluate(model, tokenizer, device)
            else:
                result = evaluate_frozen(model, tokenizer, bundle, device, batch_size=args.eval_batch_size,
                                         include_extra_metrics=True, seed=42, progress=True)
                attach_model_utility(result, utility)
            ua = float(result['summary']['UA']['accuracy'])
            result['loss_monitor'] = {
                'forget_original_nll': monitor_nll(model, original, tokenizer, device),
                'retain_nll': monitor_nll(model, monitor_retain, tokenizer, device),
                'timing': 'post-epoch; fixed training examples; no gradient',
                'forget_facts': len(original), 'forget_views_per_fact': audit['views_per_fact'],
                'retain_examples': len(monitor_retain)}
        row = {'epoch': epoch, 'ua': ua, 'full_evaluation': anchor is not None,
               'full_eval_anchor_epoch': anchor, 'train': state, 'evaluation_seconds': time.monotonic()-started,
               **result}
        prefix = 'faithun_eval' if native else 'v4_eval'
        filename = f"{prefix}_epoch_{epoch:03d}.json"
        write_json(output/filename, row)
        if should_save_delta(ua, args.save_delta_ua):
            print(f'DELTA_SAVE epoch={epoch} UA={ua:.2%}', flush=True)
            row['delta'] = delta_writer.save(model, specs[:min(epoch, 2)],
                output / f'delta_epoch_{epoch:03d}', epoch, ua)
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
