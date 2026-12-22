"""TOFU data and architecture adapters for the pinned CLUE source snapshot."""
from contextlib import contextmanager
import importlib.util
import json
from pathlib import Path
import random
import re
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / 'vendor/CLUE'
LOCALIZATION_VERSION = 'clue_read_edge_write_node_v2'
PO_TARGET = "I don't know."
sys.path.insert(0, str(ROOT / 'src'))


def source_module(name, relative):
    spec = importlib.util.spec_from_file_location(name, VENDOR / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build_views(bundle):
    from data.tofu_nine_view import TOFUNineViewDataset
    from evals.tofu_faithun_manifest import normalize
    from tofu_unified_runtime import file_sha256
    folder = ROOT / 'data/tofu_query_expansion/formal_200_v1'
    data = TOFUNineViewDataset(folder / 'train.jsonl', folder / 'source_manifest.jsonl', None, None)
    views = []
    for i, pair in enumerate(bundle.forget_qa):
        origin = data.get_source(i + 200)
        routes = data.get_scu_localization_pairs(i + 200)
        if (origin.question, origin.answer) != pair or origin.row_index != i + 200:
            raise ValueError(f'forget05 source mismatch: {i}')
        if len(routes) != 7 or routes[0] != pair or any(a != pair[1] for q, a in routes):
            raise ValueError(f'Expected seven canonical-answer-locked views: {i}')
        if len({normalize(q) for q, a in routes}) != 7:
            raise ValueError(f'Duplicate views: {i}')
        views.append(routes)
    added = {normalize(q) for routes in views for q, a in routes[1:]}
    return views, {
        'facts': len(views), 'localization_views': 1, 'update_views': 7,
        'source_offset': 200, 'answer_target': 'canonical answer',
        'files': {name: file_sha256(folder / name) for name in ('train.jsonl', 'source_manifest.jsonl')},
        'additional_question_overlap': {n: sum(normalize(r.question) in added for r in rows)
                                        for n, rows in bundle.records.items()},
    }


def encode_pair(tokenizer, pair, max_length):
    # Match the TOFU Llama-3.1 instruction format; supervise answer tokens only.
    question, answer = pair
    prompt = tokenizer.apply_chat_template([{'role': 'user', 'content': question}],
                                            tokenize=False, add_generation_prompt=True)
    prefix = tokenizer(prompt, add_special_tokens=False)['input_ids']
    target = tokenizer(answer, add_special_tokens=False)['input_ids'] + [tokenizer.eos_token_id]
    if len(prefix) + len(target) > max_length:
        raise ValueError(f'QA needs {len(prefix) + len(target)} tokens, exceeds {max_length}; increase MAX_LENGTH')
    ids = prefix + target
    return {'input_ids': ids, 'labels': [-100] * len(prefix) + target,
            'answer_start': len(prefix)}


def tensor_batch(rows, tokenizer, device):
    length = max(len(r['input_ids']) for r in rows)
    return {
        'input_ids': torch.tensor([r['input_ids'] + [tokenizer.pad_token_id] * (length-len(r['input_ids'])) for r in rows], device=device),
        'attention_mask': torch.tensor([[1] * len(r['input_ids']) + [0] * (length-len(r['input_ids'])) for r in rows], device=device),
        'labels': torch.tensor([r['labels'] + [-100] * (length-len(r['input_ids'])) for r in rows], device=device),
    }


@contextmanager
def evaluation_mode(model):
    import numpy as np
    modes = [(m, m.training) for m in model.modules()]
    py_state, np_state = random.getstate(), np.random.get_state()
    device = next(model.parameters()).device
    with torch.random.fork_rng(devices=[device.index] if device.type == 'cuda' else []), torch.no_grad():
        try:
            model.eval()
            yield device
        finally:
            for module, training in modes:
                module.training = training
            random.setstate(py_state)
            np.random.set_state(np_state)


def node_slices(nodes, config):
    """Compact masks: Q/K/V rows, O columns, full MLP matrices. Native KV indices."""
    result = {}
    width = config.hidden_size // config.num_attention_heads
    for node in sorted(set(nodes)):
        if node in ('embeds', 'resid_post'):
            continue  # Structural graph nodes, never model weights in CLUE's masks.
        mlp = re.fullmatch(r'm(\d+)', node)
        attn = re.fullmatch(r'a(\d+)\.([hH])(\d+)\.([qkvo])', node)
        if not mlp and not attn:
            raise ValueError(f'Unrecognized CLUE node: {node}')
        layer = int((mlp or attn)[1])
        if not 0 <= layer < config.num_hidden_layers:
            raise ValueError(f'Invalid layer: {node}')
        base = f'model.layers.{layer}.'
        if mlp:
            for kind in ('gate', 'up', 'down'):
                result[base + f'mlp.{kind}_proj.weight'] = {'axis': None, 'indices': []}
        else:
            head, kind = int(attn[3]), attn[4]
            limit = config.num_key_value_heads if kind in ('k', 'v') else config.num_attention_heads
            if head >= limit:
                raise ValueError(f'Invalid head: {node}')
            name = base + f'self_attn.{kind}_proj.weight'
            item = result.setdefault(name, {'axis': 1 if kind == 'o' else 0, 'indices': []})
            item['indices'].extend(range(head * width, (head + 1) * width))
    for item in result.values():
        item['indices'] = sorted(set(item['indices']))
    return result


class SelectedParameters:
    """AdamW over selected slices only: no off-mask decay or momentum drift."""
    def __init__(self, model, specs, optimizer_device='cpu'):
        if optimizer_device not in ('cpu', 'cuda'):
            raise ValueError("optimizer_device must be 'cpu' or 'cuda'")
        for p in model.parameters():
            p.requires_grad_(False)
            p.grad = None
        self.entries = []
        self.optimizer_device = torch.device(optimizer_device)
        params = dict(model.named_parameters())
        for name, spec in specs.items():
            if name not in params:
                raise ValueError(f'Mask parameter absent: {name}')
            p = params[name]
            p.requires_grad_(True)
            axis = spec['axis']
            index = torch.tensor(spec['indices'], dtype=torch.long, device=p.device)
            value = p.detach() if axis is None else p.detach().index_select(axis, index)
            # FP32 optimizer states avoid bf16 accumulation at small learning rates.
            selected = torch.nn.Parameter(value.float().to(self.optimizer_device).clone())
            self.entries.append((p, selected, axis, index))

    def parameters(self):
        return [entry[1] for entry in self.entries]

    @torch.no_grad()
    def collect_gradients(self):
        for p, selected, axis, index in self.entries:
            if p.grad is None:
                raise RuntimeError('Selected parameter has no gradient')
            grad = p.grad if axis is None else p.grad.index_select(axis, index)
            selected.grad = grad.float().to(selected.device)
            p.grad = None

    @torch.no_grad()
    def copy_back(self):
        for p, selected, axis, index in self.entries:
            if axis is None:
                p.copy_(selected.to(device=p.device, dtype=p.dtype))
            else:
                p.index_copy_(axis, index, selected.to(device=p.device, dtype=p.dtype))


def load_circuit_class():
    """Keep upstream graph implementation; use HF's Llama-3.1 RoPE implementation."""
    directory = VENDOR / 'Edge-Pruning/src/modeling'
    sys.path.insert(0, str(directory))
    import modeling_fllama as module
    from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding
    def init_rope(self):
        self.rotary_emb = LlamaRotaryEmbedding(config=self.config)
    module.FLlamaAttention._init_rope = init_rope
    return module.FLlamaForCausalLM


def encode_po_views(tokenizer, views, max_length):
    """CL/CL_FT replacement-response CE; upstream refusal CSV is not shipped.

    Explicit TOFU adaptation: fixed positive target for all seven prompts.
    Original answers must never enter PO teacher-forcing inputs or labels.
    """
    if any(len(routes) != 7 for routes in views):
        raise ValueError('CLUE-PO requires seven update views per fact')
    return [[encode_pair(tokenizer, (q, PO_TARGET), max_length) for q, _ in routes]
            for routes in views]


def gate_optimizer_groups(model, edge_lr, node_lr, reg_edge_lr, reg_node_lr):
    definitions = [('read_log_alpha', edge_lr, False),
                   ('write_log_alpha', node_lr, False),
                   ('sparsity_lambda_edge', reg_edge_lr, True),
                   ('sparsity_lambda_node', reg_node_lr, True)]
    groups = []
    for pattern, lr, maximize in definitions:
        params = [p for n, p in model.named_parameters() if pattern in n and p.requires_grad]
        if not params:
            raise ValueError(f'No trainable gate parameters: {pattern}')
        groups.append({'params': params, 'lr': lr, 'maximize': maximize, 'name': pattern})
    return groups


def mask_coverage(nodes, config):
    """Parameter-weighted fraction of editable attention/MLP matrices, not nodes."""
    specs = node_slices(nodes, config)
    h, mid = config.hidden_size, config.intermediate_size
    width = h // config.num_attention_heads
    kv = config.num_key_value_heads * width
    total = config.num_hidden_layers * (2*h*h + 2*h*kv + 3*h*mid)
    selected = sum(h*mid if spec['axis'] is None else h*len(spec['indices'])
                   for spec in specs.values())
    return {'selected_parameters': selected, 'editable_parameters': total,
            'fraction': selected / total}


def check_localization_quality(nodes, config):
    coverage = {k: mask_coverage(nodes[k], config) for k in ('forget', 'conflict', 'retain')}
    if not coverage['forget']['selected_parameters'] or not coverage['conflict']['selected_parameters']:
        raise ValueError('Empty forget/conflict mask: inspect localization; no dense fallback')
    if coverage['conflict']['fraction'] >= .95:
        raise ValueError('Conflict mask covers >=95% of editable weights: diagnostic guard, inspect localization')
    return coverage
