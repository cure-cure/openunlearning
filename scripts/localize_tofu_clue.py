#!/usr/bin/env python3
"""Canonical CLUE circuits; upstream FLlama gates and conflict analysis."""
import argparse
from contextlib import contextmanager, nullcontext, redirect_stdout
import gc
import json
import math
from pathlib import Path
import random
import types
import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoTokenizer, get_linear_schedule_with_warmup, set_seed
from tofu_clue_common import (ROOT, VENDOR, LOCALIZATION_VERSION, gate_optimizer_groups, check_localization_quality,
                              encode_pair, load_circuit_class, source_module, node_slices)
from native_views import add_dataset_args, load_native, require_model
from tofu_clue_common import file_sha256, write_json


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    add_dataset_args(p)
    p.add_argument('--model')
    p.add_argument('--output-dir', required=True)
    p.add_argument('--steps', type=int, default=2000)
    p.add_argument('--warmup-steps', type=int, default=200)
    p.add_argument('--max-seq-length', type=int, default=384)
    p.add_argument('--edge-sparsity', type=float, default=.97)
    p.add_argument('--node-sparsity', type=float, default=.72)
    p.add_argument('--edge-lr', type=float, default=.01)
    p.add_argument('--node-lr', type=float, default=1.)
    p.add_argument('--reg-edge-lr', type=float, default=.01)
    p.add_argument('--reg-node-lr', type=float, default=1.)
    p.add_argument('--activation-offload', action='store_true')
    p.add_argument('--dry-run', action='store_true')
    a = p.parse_args()
    require_model(p, a)
    if min(a.steps, a.max_seq_length) <= 0 or not 0 <= a.warmup_steps < a.steps:
        p.error('Positive steps/length and 0 <= warmup < steps required')
    if not all(0 < s < 1 for s in (a.edge_sparsity, a.node_sparsity)):
        p.error('Sparsities must be in (0,1)')
    if not all(math.isfinite(v) and v > 0 for v in (a.edge_lr, a.node_lr, a.reg_edge_lr, a.reg_node_lr)):
        p.error('Learning rates must be positive and finite')
    return a


@contextmanager
def full_graph(model):
    """Weight-shared frozen reference, equivalent to a second all-open model."""
    gates = [(p, p.detach().clone()) for n,p in model.named_parameters() if 'log_alpha' in n]
    was_training = model.training
    with torch.no_grad():
        try:
            for p, saved in gates:
                p.fill_(10.)
            model.eval()
            model.set_edge_threshold_for_deterministic(0.)
            model.set_node_threshold_for_deterministic(0.)
            yield
        finally:
            for p, saved in gates:
                p.copy_(saved)
            model.set_edge_threshold_for_deterministic(None)
            model.set_node_threshold_for_deterministic(None)
            model.train(was_training)


def paired_inputs(tokenizer, pairs, max_length):
    """Corrupt with the next different training answer; never use eval labels."""
    encoded = [encode_pair(tokenizer, pair, max_length) for pair in pairs]
    result = []
    for i, row in enumerate(encoded):
        other = next(j for j in range(1,len(pairs)) if pairs[(i+j)%len(pairs)][1] != pairs[i][1])
        wrong = encode_pair(tokenizer, (pairs[i][0], pairs[(i+other)%len(pairs)][1]), max_length)
        length = len(row['input_ids'])
        # Align corrupted activations; only the corrupted answer may be truncated.
        corrupted = (wrong['input_ids'] + [tokenizer.eos_token_id] * length)[:length]
        result.append((row, corrupted))
    return result


def export_edges(model):
    model.eval()
    stats = {}
    for kind in ('edge', 'node'):
        getter = getattr(model, f'get_{kind}_sparsity')
        setter = getattr(model, f'set_{kind}_threshold_for_deterministic')
        target = float(getter())
        lo, hi = 0., 1.
        while hi-lo > 1e-5:
            mid = (lo+hi)/2
            setter(mid)
            if float(getter()) > target:
                hi = mid
            else:
                lo = mid
        setter((lo+hi)/2)
        stats[kind] = {'continuous_sparsity': target, 'threshold': (lo+hi)/2,
                       'binary_sparsity': float(getter())}
    edges = sorted(model.get_edges())
    if not edges or not any(b == 'resid_post' for a,b in edges):
        raise RuntimeError('Empty/disconnected circuit; inspect gate fit and sparsity')
    return edges, stats


def fit_circuit(model, examples, mode, args, output, label):
    model.reset_all_log_alphas()
    model.set_edge_threshold_for_deterministic(None)
    model.set_node_threshold_for_deterministic(None)
    for n,p in model.named_parameters():
        p.requires_grad_('log_alpha' in n or 'sparsity_lambda' in n)
        if p.requires_grad:
            p.data = p.data.float()
            if 'sparsity_lambda' in n:
                p.data.zero_()
    groups = gate_optimizer_groups(model, args.edge_lr, args.node_lr,
                                   args.reg_edge_lr, args.reg_node_lr)
    print('GATE_OPTIMIZER', [{k:v for k,v in g.items() if k != 'params'} for g in groups], flush=True)
    optimizer = torch.optim.AdamW(groups)
    scheduler = get_linear_schedule_with_warmup(optimizer, args.warmup_steps, args.steps)
    model.train()
    rng, order, history = random.Random(42), [], []
    for step in range(args.steps):
        if not order:
            order = list(range(len(examples)))
            rng.shuffle(order)
        row, wrong = examples[order.pop()]
        clean_ids = torch.tensor([row['input_ids']], device='cuda')
        wrong_ids = torch.tensor([wrong], device='cuda')
        start, end = row['answer_start']-1, len(row['input_ids'])-1
        with full_graph(model), torch.autocast('cuda', dtype=torch.bfloat16):
            corrupt = model(input_ids=wrong_ids, use_cache=False, output_writer_states=True)
            corr_x = corrupt.writer_states.detach()
            if mode == 'original':
                logits_ref = model(input_ids=clean_ids, use_cache=False).logits[:, start:end].detach()
            else:
                logits_ref = corrupt.logits[:, start:end].detach()
            target = F.log_softmax(logits_ref.float(), dim=-1)
            del corrupt, logits_ref
        optimizer.zero_grad(set_to_none=True)
        progress = min(1., step / max(1, args.warmup_steps))
        offload = torch.autograd.graph.save_on_cpu(pin_memory=True) if args.activation_offload else nullcontext()
        with offload, torch.autocast('cuda', dtype=torch.bfloat16):
            pred = model(input_ids=clean_ids, corr_x=corr_x, use_cache=False,
                         target_edge_sparsity=args.edge_sparsity*progress,
                         target_node_sparsity=args.node_sparsity*progress)
            logp = F.log_softmax(pred.logits[:, start:end].float(), dim=-1)
            kl = F.kl_div(logp, target, reduction='sum', log_target=True) / (end-start)
            reg = pred.edge_loss + pred.node_loss
            loss = reg + kl if mode == 'original' else reg - kl
        if not torch.isfinite(loss):
            raise RuntimeError(f'Nonfinite localization loss: {label}:{step}')
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for g in groups for p in g['params']], 1., error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        if step % 50 == 0 or step == args.steps-1:
            record = {'step':step+1, 'loss':float(loss.detach()), 'kl':float(kl.detach()),
                      'edge_sparsity':float(pred.model_edge_sparsity.detach()),
                      'node_sparsity':float(pred.model_node_sparsity.detach())}
            history.append(record)
            print(f'LOCALIZE {label} {record}', flush=True)
        del pred, logp, loss, reg, kl, corr_x, target
    edges, stats = export_edges(model)
    write_json(output/f'{label}_edges.json', edges)
    write_json(output/f'{label}_fit.json', {'history':history, 'binarization':stats})
    if stats['node']['binary_sparsity'] <= 0:
        raise RuntimeError(f'{label}: zero node pruning; fit saved, refusing to certify localization')
    return edges


def logical_edges(original, noising):
    module = source_module('clue_logical', 'Edge-Pruning/src/solver/get_logical_edge.py')
    a = sorted(set(module.add_o_suffix_to_nodes(original)))
    b = sorted(set(module.add_o_suffix_to_nodes(noising)))
    edges = module.create_bool_edges(a, b, module.find_OR_gate_edges(a,b), module.find_AND_gate_edges(a,b))
    edges = module.validate_paths_to_resid_post(edges)
    # FLlama already exposes native KV heads (0..7); don't divide by four again.
    return sorted(set(tuple(e) for e in edges))


def solve_nodes(output):
    source = VENDOR/'Edge-Pruning/src/solver/conflict.py'
    code = source.read_text()
    if code.count('save_dir = ""') != 1:
        raise RuntimeError('Pinned solver output patch no longer matches')
    code = code.replace('save_dir = ""', 'save_dir = ' + repr(str(output/'solver')))
    namespace = {'__name__':'clue_conflict_adapter', '__file__':str(source)}
    exec(compile(code, str(source), 'exec'), namespace)
    options = {f'circuit{i}': '' for i in range(1,8)}
    options.update(circuit1=str(output/'forget_edges/logical.json'),
                   circuit2=str(output/'retain_edges/logical.json'), with_embedding_nodes=True)
    namespace['parse_args'] = lambda: types.SimpleNamespace(**options)
    with (output/'solver.log').open('w') as log, redirect_stdout(log):
        result = namespace['main']()
    if result is None or result[-5] is None or result[-4] is None:
        raise RuntimeError('Upstream solver found no assignment; see solver.log')
    return {'conflict':sorted(result[-3]), 'forget':sorted(result[-2]), 'retain':sorted(result[-1])}


def main():
    args = parse_args()
    set_seed(42)
    if args.dataset == 'tofu':
        from tofu_unified_runtime import load_tofu_bundle
        bundle = load_tofu_bundle(ROOT, 42)
    else:
        bundle = load_native(args.dataset, args.data_dir)
    config = AutoConfig.from_pretrained(args.model, local_files_only=True)
    if config.model_type != 'llama':
        raise ValueError('Expected a Llama checkpoint')
    manifest = {'implementation_version': LOCALIZATION_VERSION,
                'gate_binding': {'read_log_alpha': 'edge_lr', 'write_log_alpha': 'node_lr'},
                'arguments':vars(args), 'source_hashes':bundle.source_hashes,
                'model_config_sha256':file_sha256(Path(args.model)/'config.json'),
                'upstream':json.loads((VENDOR/'UPSTREAM.json').read_text()),
                'canonical_only':True, 'forget_count':len(bundle.forget_qa), 'retain_count':len(bundle.retain_qa),
                'corruption':'same canonical question, next different training answer; align to clean length',
                'solver':'pinned upstream conflict.py, output-path-only patch',
                'gate_objectives':'original: reg+KL(clean); _or: reg-KL(corrupted)',
                'compatibility':'HF Llama-3.1 RoPE; native KV head indices; selected O columns'}
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    tokenizer.pad_token = tokenizer.eos_token
    data = {'forget':paired_inputs(tokenizer, bundle.forget_qa, args.max_seq_length),
            'retain':paired_inputs(tokenizer, bundle.retain_qa, args.max_seq_length)}
    if args.dry_run:
        print(json.dumps(manifest, ensure_ascii=False, indent=2))
        return
    if not torch.cuda.is_available():
        raise RuntimeError('Run localization on the GPU server')
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=False)
    write_json(output/'localization_pending.json', manifest)
    cls = load_circuit_class()
    model, loading = cls.from_pretrained(args.model, local_files_only=True, config=config,
        torch_dtype=torch.bfloat16, device_map={'':0}, attn_implementation='eager',
        with_embedding_nodes=True, output_loading_info=True)
    missing = [n for n in loading['missing_keys'] if not ('log_alpha' in n or 'sparsity_lambda' in n or n.endswith('_common_mask') or n == 'model.token_write_mask')]
    if missing or loading.get('unexpected_keys') or loading.get('mismatched_keys'):
        raise RuntimeError(f'Incompatible checkpoint: {loading}')
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    for split, examples in data.items():
        edges = [fit_circuit(model, examples, mode, args, output, f'{split}_{mode}')
                 for mode in ('original','noising')]
        write_json(output/f'{split}_edges/logical.json', logical_edges(*edges))
    del model
    gc.collect()
    torch.cuda.empty_cache()
    print('SOLVER starting upstream analysis; details in solver.log', flush=True)
    nodes = solve_nodes(output)
    if not node_slices(nodes['forget'] + nodes['conflict'], config):
        raise RuntimeError('No localized editable parameters')
    write_json(output/'nodes.json', nodes)
    manifest['mask_coverage'] = check_localization_quality(nodes, config)
    manifest['nodes_sha256'] = file_sha256(output/'nodes.json')
    manifest['node_counts'] = {k:len(v) for k,v in nodes.items()}
    write_json(output/'localization_manifest.json', manifest)
    print(f'LOCALIZATION_COMPLETE {manifest["node_counts"]}', flush=True)


if __name__ == '__main__':
    main()
