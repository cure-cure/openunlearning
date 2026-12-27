#!/usr/bin/env python3
"""KLUE Phase-B seven-view adapter; frozen RMU forget01/10 evaluation bundles."""
import argparse
from contextlib import contextmanager
from pathlib import Path
from tofu_phase_b import DEFAULT_VIEWS
import inspect
import json
import math
import random
import time

import numpy as np
import torch
from transformers import AutoTokenizer

# Reuse exactly the vendor core and import setup of the forget05 KLUE runner.
from run_tofu_klue_unified import ul, ROOT
from data.tofu_nine_view import TOFUNineViewDataset
from evals.tofu_faithun_manifest import normalize
from tofu_unified_runtime import (
    METRIC_NAMES, attach_model_utility, baseline_summary_path, evaluate_fast_ua,
    evaluate_frozen, file_sha256, load_forget01_bundle, load_forget10_bundle,
    result_metadata, write_json,
)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--forget-split', choices=('forget01', 'forget10'), required=True)
    p.add_argument('--model', default=str(ROOT / 'models/tofu_Llama-3.1-8B-Instruct_full'))
    p.add_argument('--output-dir', required=True)
    p.add_argument('--epochs', type=int, default=150)
    p.add_argument('--learning-rate', type=float, default=2e-5)
    p.add_argument('--batch-size', type=int, default=4)
    p.add_argument('--eval-batch-size', type=int, default=4)
    p.add_argument('--max-seq-length', type=int, default=256)
    p.add_argument('--top-frac', type=float, default=0.15)
    p.add_argument('--forget-weight', type=float, default=1.25)
    p.add_argument('--retain-weight', type=float, default=1.0)
    p.add_argument('--full-eval-start-ua', type=float, default=0.55)
    p.add_argument('--early-stop-ua', type=float, default=0.33,
                   help='Inherited forget05 stop; -1 disables UA early stopping')
    p.add_argument('--mu-monitor-threshold', type=float, default=0.90)
    p.add_argument('--dry-run', action='store_true')
    a = p.parse_args()
    if min(a.epochs, a.batch_size, a.eval_batch_size, a.max_seq_length) < 1:
        p.error('epochs, batch sizes and sequence length must be positive')
    for key in ('learning_rate', 'forget_weight', 'retain_weight'):
        if not math.isfinite(getattr(a, key)) or getattr(a, key) <= 0:
            p.error(f'{key} must be finite and positive')
    if not 0 < a.top_frac <= 1:
        p.error('top-frac must be in (0, 1]')
    for key in ('full_eval_start_ua', 'mu_monitor_threshold'):
        if not 0 <= getattr(a, key) <= 1:
            p.error(f'{key} must be in [0, 1]')
    if a.early_stop_ua != -1 and not 0 <= a.early_stop_ua <= a.full_eval_start_ua:
        p.error('early-stop-ua must be -1 or within [0, full-eval-start-ua]')
    return a


def build_views(bundle, split):
    folder = DEFAULT_VIEWS
    train = folder / 'train.jsonl'
    source = folder / 'source_manifest.jsonl'
    dataset = TOFUNineViewDataset(train, source, None, None)
    offset, count = {'forget01': (360, 40), 'forget10': (0, 400)}[split]
    if len(bundle.forget_qa) != count:
        raise ValueError(f'Unexpected {split} fact count')
    views = {}
    for i, pair in enumerate(bundle.forget_qa):
        index = offset + i
        origin = dataset.get_source(index)
        routes = dataset.get_scu_localization_pairs(index)
        if origin.row_index != index or (origin.question, origin.answer) != pair:
            raise ValueError(f'{split}:{i} canonical identity mismatch')
        if len(routes) != 7 or routes[0] != pair or any(a != pair[1] for _, a in routes):
            raise ValueError(f'{split}:{i} expected seven canonical-answer-locked routes')
        if len({normalize(q) for q, _ in routes}) != 7:
            raise ValueError(f'{split}:{i} duplicate training questions')
        views[pair] = routes
    added = {normalize(q) for routes in views.values() for q, _ in routes[1:]}
    return views, {
        'source_offset_in_forget10': offset, 'facts': count,
        'phase_a_views_per_fact': 1, 'phase_b_views_per_fact': 7,
        'phase_b_query_count': count * 7,
        'train_sha256': file_sha256(train), 'source_manifest_sha256': file_sha256(source),
        # Report, rather than silently alter, the inherited forget05 training views.
        'additional_training_question_overlap': {
            name: sum(normalize(row.question) in added for row in rows)
            for name, rows in bundle.records.items()
        },
    }


@contextmanager
def evaluation_mode(model):
    modes = [(m, m.training) for m in model.modules()]
    py_rng, np_rng = random.getstate(), np.random.get_state()
    device = next(model.parameters()).device
    with torch.random.fork_rng(devices=[device.index] if device.type == 'cuda' else []), torch.no_grad():
        try:
            model.eval()
            yield device
        finally:
            for m, training in modes:
                m.training = training
            random.setstate(py_rng)
            np.random.set_state(np_rng)


def main():
    args = parse_args()
    loader = {'forget01': load_forget01_bundle, 'forget10': load_forget10_bundle}[args.forget_split]
    bundle = loader(ROOT, 42)  # Same frozen baseline-correct bundle as RMU.
    views, audit = build_views(bundle, args.forget_split)
    baseline_path = baseline_summary_path(ROOT, args.forget_split)
    baseline = json.loads(baseline_path.read_text())['metrics']
    utility = {name: float(baseline[name]) for name in ('TA', 'SA', 'MA-test')}
    options = dict(
        top_frac=args.top_frac, lr=args.learning_rate, num_epochs=args.epochs,
        forget_weight=args.forget_weight, retain_weight=args.retain_weight,
        superfic_alpha=10.0, n_mismatch=5, seed=42,
        max_seq_length=args.max_seq_length, batch_size=args.batch_size,
        early_stop_ua=args.early_stop_ua, early_stop_metric='mcqa',
        recompute_mask_each_epoch=True, ql=False, soft_coverage=None,
        eval_every=1, step_eval_every=0, in_loop_eval_start_epoch=1,
        cycle_retain_across_epochs=True, save_model=False, return_model=False,
    )
    inspect.signature(ul.weight_klue_faithun).bind(
        model_path=args.model, output_path=args.output_dir, tokenizer=None,
        forget_qa=list(bundle.forget_qa), retain_qa=list(bundle.retain_qa),
        phase_b_views=views, eval_callback=None, active_indices_evaluator=None, **options,
    )
    manifest = {
        'method': 'KLUE', 'forget_split': args.forget_split, 'seed': 42,
        'arguments': vars(args), 'core_options': options,
        'forget': len(bundle.forget_qa), 'retain_loss': len(bundle.retain_qa),
        'evaluation_counts': {n: len(bundle.records[n]) for n in METRIC_NAMES},
        'phase_b_view_audit': audit, 'source_hashes': bundle.source_hashes,
        'baseline_sha256': file_sha256(baseline_path),
        'engine_sha256': file_sha256(ul.__file__),
        'evaluation': 'frozen cyclic v4; UA each epoch; full including MIA/PPL from first UA <= gate onward',
        'epoch0_evaluation': False, 'checkpoint_policy': 'none; no local weights or uploads',
        'mu_early_stop': False,
    }
    if args.dry_run:
        print(json.dumps(manifest, ensure_ascii=False, indent=2))
        return
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / 'run_manifest.json', manifest)
    write_json(output / 'phase_b_views.json', list(views.values()))
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    history = []
    full_anchor = None

    def periodic_eval(model, epoch, train_state):
        nonlocal full_anchor
        if epoch == 0:
            return False  # Read existing baseline; never rerun epoch-0 evaluation.
        started = time.monotonic()
        with evaluation_mode(model) as device:
            ua, _, fast_metric = evaluate_fast_ua(model, tokenizer, bundle, device, args.eval_batch_size)
            if full_anchor is None and ua <= args.full_eval_start_ua:
                full_anchor = epoch
            result = {'fast_ua': fast_metric}
            if full_anchor is not None:
                result = evaluate_frozen(
                    model, tokenizer, bundle, device, batch_size=args.eval_batch_size,
                    include_extra_metrics=True, seed=42, progress=True,
                )
                if abs(float(result['summary']['UA']['accuracy']) - ua) > 1e-12:
                    raise RuntimeError('Fast and full cyclic v4 UA disagree')
                attach_model_utility(result, utility)
                result['mu_threshold_monitor'] = {
                    'threshold': args.mu_monitor_threshold,
                    'passes': result['model_utility']['value'] >= args.mu_monitor_threshold,
                    'stop_training': False,
                }
        result['metadata'] = dict(result_metadata('klue', epoch, args.model), forget_split=args.forget_split)
        result['train'] = {k: v for k, v in train_state.items() if not k.startswith('_')}
        result['evaluation_seconds'] = time.monotonic() - started
        result['fast_ua'] = fast_metric
        filename = f"{'v4_eval' if full_anchor is not None else 'ua_eval'}_epoch_{epoch:03d}.json"
        write_json(output / filename, result)
        history.append({
            'epoch': epoch, 'ua': ua, 'full_evaluation': full_anchor is not None,
            'full_eval_anchor_epoch': full_anchor, 'result_file': filename,
            **{k: v for k, v in result.items() if k != 'records'},
        })
        write_json(output / 'periodic_eval.json', history)
        print(f'EPOCH_EVAL epoch={epoch} UA={ua:.4f} full={full_anchor is not None}', flush=True)
        return ua <= args.early_stop_ua or epoch >= args.epochs

    def select_active(model):
        with evaluation_mode(model) as device:
            return evaluate_fast_ua(model, tokenizer, bundle, device, args.eval_batch_size)[:2]

    ul.weight_klue_faithun(
        model_path=args.model, output_path=str(output), tokenizer=tokenizer,
        forget_qa=list(bundle.forget_qa), retain_qa=list(bundle.retain_qa),
        phase_b_views=views, eval_callback=periodic_eval,
        active_indices_evaluator=select_active, **options,
    )
    write_json(output / 'run_completion.json', {
        'status': 'completed', 'last_evaluated_epoch': history[-1]['epoch'] if history else None,
        'full_eval_anchor_epoch': full_anchor, 'checkpoint_policy': 'none',
    })


if __name__ == '__main__':
    main()
