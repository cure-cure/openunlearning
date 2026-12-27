"""CLUE inference deltas; no optimizer state or complete model checkpoint."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

FORMAT = 'clue-base-relative-slices-v1'


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def merge_specs(stages):
    result = {}
    for stage in stages:
        for name, spec in stage.items():
            if name not in result:
                result[name] = {'axis': spec['axis'], 'indices': list(spec['indices'])}
            elif result[name]['axis'] is None or spec['axis'] is None:
                result[name] = {'axis': None, 'indices': []}
            else:
                if result[name]['axis'] != spec['axis']:
                    raise ValueError('Incompatible slice axes')
                result[name]['indices'] = sorted(set(result[name]['indices']) | set(spec['indices']))
    return result


def selected_slice(tensor, spec):
    if spec['axis'] is None:
        return tensor
    return tensor.index_select(spec['axis'], torch.tensor(spec['indices'], device=tensor.device))


def should_save_delta(ua, threshold=.60):
    return 0 <= ua <= threshold


class DeltaWriter:
    def __init__(self, base_model):
        self.base = Path(base_model)
        index = self.base / 'model.safetensors.index.json'
        if index.exists():
            self.mapping = json.loads(index.read_text())['weight_map']
        else:
            with safe_open(str(self.base / 'model.safetensors'), framework='pt') as f:
                self.mapping = {name: 'model.safetensors' for name in f.keys()}
        self.identity = None

    def base_identity(self):
        if self.identity is None:
            files = set(self.mapping.values()) | {'config.json'}
            for name in ('model.safetensors.index.json', 'tokenizer.json', 'tokenizer_config.json',
                         'special_tokens_map.json', 'generation_config.json'):
                if (self.base / name).exists():
                    files.add(name)
            self.identity = {name: sha256(self.base / name) for name in sorted(files)}
        return self.identity

    @torch.no_grad()
    def save(self, model, stages, destination, epoch, ua):
        destination = Path(destination)
        temporary = destination.with_name(destination.name + '.incomplete')
        if destination.exists() or temporary.exists():
            raise FileExistsError(f'Delta destination exists: {destination}')
        temporary.mkdir(parents=True)
        params = dict(model.named_parameters())
        identity = self.base_identity()
        entries = []
        # Stream one selected parameter at a time; never clone an entire 8B base.
        for name, spec in sorted(merge_specs(stages).items()):
            p = params[name]
            with safe_open(str(self.base / self.mapping[name]), framework='pt', device='cpu') as f:
                base = selected_slice(f.get_tensor(name), spec).to(p.dtype).float()
            current = selected_slice(p.detach(), spec).cpu().float()
            delta = current - base
            if not torch.isfinite(delta).all():
                raise ValueError(f'Nonfinite delta: {name}')
            if not torch.equal((base + delta).to(p.dtype), current.to(p.dtype)):
                raise ValueError(f'Delta reconstruction would change weights: {name}')
            if not torch.count_nonzero(delta):
                continue
            filename = f'{len(entries):04d}.safetensors'
            save_file({'delta': delta.contiguous()}, str(temporary / filename))
            entries.append({'name': name, 'spec': spec, 'file': filename,
                            'sha256': sha256(temporary / filename),
                            'dtype': str(p.dtype).removeprefix('torch.'),
                            'shape': list(p.shape)})
        payload = {'format': FORMAT, 'base_model': str(self.base.resolve()),
                   'base_files_sha256': identity, 'epoch': epoch, 'ua': ua,
                   'entries': entries, 'restoration': 'inference/evaluation only; no optimizer state'}
        (temporary / 'manifest.json').write_text(json.dumps(payload, indent=2) + '\n')
        temporary.rename(destination)
        return {'directory': str(destination), 'epoch': epoch, 'ua': ua,
                'tensor_count': len(entries), 'format': FORMAT}


def validate_delta(directory, base_model):
    directory, base_model = Path(directory), Path(base_model)
    payload = json.loads((directory / 'manifest.json').read_text())
    if payload['format'] != FORMAT:
        raise ValueError('Unsupported CLUE delta')
    for name, expected in payload['base_files_sha256'].items():
        if sha256(base_model / name) != expected:
            raise ValueError(f'Base model mismatch: {name}')
    for entry in payload['entries']:
        if sha256(directory / entry['file']) != entry['sha256']:
            raise ValueError(f'Damaged delta: {entry["file"]}')
    return payload


@torch.no_grad()
def apply_validated_delta(model, directory, payload):
    """Private primitive: model must be freshly loaded from the validated base."""
    params = dict(model.named_parameters())
    for entry in payload['entries']:
        p = params[entry['name']]
        if list(p.shape) != entry['shape'] or str(p.dtype).removeprefix('torch.') != entry['dtype']:
            raise ValueError(f'Wrong restored parameter shape/dtype: {entry["name"]}')
        spec = entry['spec']
        delta = load_file(str(Path(directory) / entry['file']), device='cpu')['delta']
        base = selected_slice(p.detach(), spec).cpu().float()
        if base.shape != delta.shape or not torch.isfinite(delta).all():
            raise ValueError('Invalid delta tensor')
        restored = (base + delta).to(device=p.device, dtype=p.dtype)
        if spec['axis'] is None:
            p.copy_(restored)
        else:
            p.index_copy_(spec['axis'], torch.tensor(spec['indices'], device=p.device), restored)
    return model.eval()


def load_clue_delta(directory, base_model=None, device='cuda:0'):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    metadata = json.loads((Path(directory) / 'manifest.json').read_text())
    base_model = base_model or metadata['base_model']
    payload = validate_delta(directory, base_model)
    dtypes = {entry['dtype'] for entry in payload['entries']}
    if len(dtypes) > 1:
        raise ValueError('Mixed precision delta is not supported by this loader')
    dtype = getattr(torch, next(iter(dtypes), 'bfloat16'))
    model = AutoModelForCausalLM.from_pretrained(base_model, local_files_only=True,
        torch_dtype=dtype, device_map={'': device}, attn_implementation='sdpa')
    tokenizer = AutoTokenizer.from_pretrained(base_model, local_files_only=True)
    tokenizer.pad_token = tokenizer.eos_token
    return apply_validated_delta(model, directory, payload), tokenizer, payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--delta', required=True)
    parser.add_argument('--base-model')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--prompt')
    parser.add_argument('--evaluate-v4', action='store_true')
    parser.add_argument('--output', help='Evaluation JSON only; never exports full model weights')
    args = parser.parse_args()
    if args.evaluate_v4 and not args.output:
        parser.error('--evaluate-v4 requires --output')
    if args.output and Path(args.output).exists():
        parser.error('Choose a new output JSON path')
    model, tokenizer, meta = load_clue_delta(args.delta, args.base_model, args.device)
    print(f'Restored CLUE epoch={meta["epoch"]} UA={meta["ua"]:.4f}', flush=True)
    if args.prompt:
        prompt = tokenizer.apply_chat_template([{'role': 'user', 'content': args.prompt}],
                                               tokenize=False, add_generation_prompt=True)
        batch = tokenizer(prompt, add_special_tokens=False, return_tensors='pt').to(args.device)
        with torch.no_grad():
            generated = model.generate(**batch, max_new_tokens=128, do_sample=False)
        print(tokenizer.decode(generated[0, batch['input_ids'].shape[1]:], skip_special_tokens=True))
    if args.evaluate_v4:
        from tofu_clue_common import ROOT, evaluation_mode
        from tofu_unified_runtime import (load_tofu_bundle, evaluate_frozen, write_json,
                                          baseline_summary_path, attach_model_utility)
        bundle = load_tofu_bundle(ROOT, 42)
        with evaluation_mode(model) as device:
            result = evaluate_frozen(model, tokenizer, bundle, device, batch_size=1,
                                     include_extra_metrics=True, seed=42, progress=True)
        baseline = json.loads(baseline_summary_path(ROOT, 'forget05').read_text())['metrics']
        attach_model_utility(result, {k: float(baseline[k]) for k in ('TA', 'SA', 'MA-test')})
        write_json(args.output, {'restored_epoch': meta['epoch'], 'delta': args.delta, **result})


if __name__ == '__main__':
    main()
