"""LLM-Eraser score-based pruning and selective tuning for Llama decoders.

The paper's Eq. 7 uses a Hessian. Here the per-example squared gradient
approximates its diagonal. Structured groups follow the author's LLMPruner
example, with a complete KV group as the unit for grouped-query attention.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import random

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class Tuning:
    rank: int = 8
    lora_alpha: float = 16.
    learning_rate: float = 1e-4
    confusion_weight: float = 1e-4
    inverse_weight: float = 1e-4
    divergence_weight: float = 1.
    contrast_weight: float = 1.
    temperature: float = 1.
    contrast_temperature: float = .1


class PruningPlan:
    """Persistent masks, indexed by layer and by MLP channel or KV group."""

    def __init__(self, model):
        self.layers = model.model.layers
        config = model.config
        self.kv = config.num_key_value_heads
        self.head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
        if config.num_attention_heads % self.kv:
            raise ValueError("Query heads must form complete KV groups")
        self.q_per_kv = config.num_attention_heads // self.kv
        self.masks = {
            "mlp": torch.zeros(len(self.layers), config.intermediate_size, dtype=torch.bool),
            "attention": torch.zeros(len(self.layers), self.kv, dtype=torch.bool),
        }

    def projections(self):
        """Yield the coupled parameter axes and the number of coordinates per group."""
        for index, layer in enumerate(self.layers):
            for name in ("gate_proj", "up_proj", "down_proj"):
                yield index, "mlp", layer.mlp, name, int(name == "down_proj"), 1
            for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
                width = self.head_dim * (self.q_per_kv if name in ("q_proj", "o_proj") else 1)
                yield index, "attention", layer.self_attn, name, int(name == "o_proj"), width

    def entries(self):
        for index, group, owner, name, axis, width in self.projections():
            module = getattr(owner, name)
            mask = self.masks[group][index].repeat_interleave(width)
            if module.weight.shape[axis] != len(mask) or getattr(module, "bias", None) is not None:
                raise ValueError(f"Unsupported projection {index}.{name}")
            yield owner, name, module, axis, mask.to(module.weight.device)

    @torch.no_grad()
    def apply(self):
        for _, _, module, axis, mask in self.entries():
            module.weight.index_fill_(axis, mask.nonzero().flatten(), 0.)

    def check(self):
        for _, name, module, axis, mask in self.entries():
            if torch.count_nonzero(module.weight.index_select(axis, mask.nonzero().flatten())):
                raise RuntimeError(f"Pruned weights regrew in {name}")
            if isinstance(module, LowRank):
                factor = module.b if axis == 0 else module.a
                if torch.count_nonzero(factor.index_select(axis, mask.nonzero().flatten())):
                    raise RuntimeError(f"Pruned adapter coordinates regrew in {name}")

    def select(self, scores, ratio):
        """Cumulative global budget for each family. Keep one live group per layer."""
        selected = {}
        for group, mask in self.masks.items():
            score = scores[group].clone()
            if not torch.isfinite(score).all():
                raise ValueError("Non-finite importance")
            score[mask] = -torch.inf
            # Reserve the least important remaining group to prevent a dead layer.
            remaining = score.masked_fill(mask, torch.inf)
            score.scatter_(1, remaining.argmin(1, keepdim=True), -torch.inf)
            count = round(mask.numel() * ratio) - int(mask.sum())
            if count < 0 or count > int(torch.isfinite(score).sum()):
                raise ValueError("Invalid cumulative pruning budget")
            selected[group] = mask.clone()
            if count:
                order = torch.argsort(score.flatten(), descending=True, stable=True)
                selected[group].view(-1)[order[:count]] = True
        self.masks = selected
        self.apply()
        self.check()

    def report(self, model):
        removed = total = 0
        for _, _, module, axis, mask in self.entries():
            removed += int(mask.sum()) * module.weight.shape[1 - axis]
            total += module.weight.numel()
        return {
            "removed_weights": removed,
            "eligible_weights": total,
            "eligible_fraction": removed / total,
            "base_fraction": removed / sum(p.numel() for p in model.parameters()),
            "groups": {group: {"pruned_per_layer": mask.sum(1).tolist(),
                               "groups_per_layer": mask.shape[1]}
                       for group, mask in self.masks.items()},
        }


def importance(model, plan, examples):
    """Stream one QA at a time. Release dense projection gradients immediately."""
    if not examples:
        raise ValueError("Empty localization pool")
    model.eval()
    model.requires_grad_(False)
    device = next(model.parameters()).device
    scores = {key: torch.zeros_like(value, dtype=torch.float32, device=device)
              for key, value in plan.masks.items()}
    hooks = []

    def collect(weight, result, axis, width):
        grad = weight.grad
        # Work on bounded slices instead of allocating FP32 copies of entire FFNs.
        for start in range(0, len(result), 128):
            end = min(start + 128, len(result))
            part = slice(start * width, end * width)
            coords = (part, slice(None)) if axis == 0 else (slice(None), part)
            wg = weight.detach()[coords].float() * grad[coords].float()
            salience = (wg + .5 * wg.square()).abs().sum(1 - axis)
            result[start:end].add_(salience.reshape(-1, width).sum(1))
        weight.grad = None

    try:
        for index, group, owner, name, axis, width in plan.projections():
            weight = getattr(owner, name).weight
            weight.requires_grad_(True)
            result = scores[group][index]
            hooks.append(weight.register_post_accumulate_grad_hook(
                lambda param, r=result, a=axis, w=width: collect(param, r, a, w)))
        for batch in examples:
            loss = model(**batch, use_cache=False).loss
            if not torch.isfinite(loss):
                raise ValueError("Non-finite localization loss")
            loss.backward()
    finally:
        for hook in hooks:
            hook.remove()
        model.zero_grad(set_to_none=True)
        model.requires_grad_(False)
    return {key: value.cpu() / len(examples) for key, value in scores.items()}


def localize(model, plan, forget, retain, alpha=.1):
    """Only canonical QA batches are accepted by the caller's localization adapter."""
    erase = importance(model, plan, forget)
    preserve = importance(model, plan, retain)
    return {key: erase[key] - alpha * preserve[key] for key in erase}


class LowRank(nn.Module):
    """LoRA factors in FP32. A pruned input column or output row stays zero."""

    def __init__(self, base, axis, mask, config):
        super().__init__()
        self.base = base
        self.scale = config.lora_alpha / config.rank
        self.a = nn.Parameter(torch.empty(config.rank, base.in_features, device=base.weight.device))
        self.b = nn.Parameter(torch.zeros(base.out_features, config.rank, device=base.weight.device))
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))
        factor = self.b if axis == 0 else self.a
        with torch.no_grad():
            factor.index_fill_(axis, mask.nonzero().flatten(), 0.)
        self.register_buffer("masked", mask, persistent=False)
        self.axis = axis
        factor.register_hook(lambda grad: grad.masked_fill(
            self.masked[:, None] if self.axis == 0 else self.masked[None, :], 0.))

    @property
    def weight(self):
        return self.base.weight

    def forward(self, x):
        update = F.linear(F.linear(x.float(), self.a), self.b)
        return self.base(x) + (self.scale * update).to(x.dtype)

    @torch.no_grad()
    def merge(self):
        for start in range(0, self.b.shape[0], 256):
            rows = slice(start, start + 256)
            updated = self.base.weight[rows].float() + self.scale * (self.b[rows] @ self.a)
            self.base.weight[rows].copy_(updated)


def attach_adapters(model, plan, config):
    model.requires_grad_(False)
    for owner, name, base, axis, mask in plan.entries():
        if isinstance(base, LowRank):
            raise ValueError("Merge the previous round before attaching new adapters")
        setattr(owner, name, LowRank(base, axis, mask, config))
    plan.check()
    return [parameter for parameter in model.parameters() if parameter.requires_grad]


def merge_adapters(plan):
    plan.check()
    for owner, name, module, _, _ in plan.entries():
        module.merge()
        setattr(owner, name, module.base)
    plan.check()


@torch.no_grad()
def restore_stage(model, paths, config):
    """Replay the final adapter of each earlier round, then the requested epoch."""
    from safetensors.torch import load_file

    plan = PruningPlan(model)
    for index, path in enumerate(paths):
        state = load_file(str(path), device="cpu")
        for key, previous in plan.masks.items():
            mask = state.pop(key)
            if mask.shape != previous.shape or mask.dtype != torch.bool or (previous & ~mask).any():
                raise ValueError(f"Invalid cumulative {key} mask in {path}")
            plan.masks[key] = mask
        plan.apply()
        attach_adapters(model, plan, config)
        factors = {name: p for name, p in model.named_parameters() if p.requires_grad}
        if state.keys() != factors.keys():
            raise ValueError(f"Unexpected adapter keys in {path}")
        for name, parameter in factors.items():
            if parameter.shape != state[name].shape:
                raise ValueError(f"Unexpected adapter shape for {name}")
            parameter.copy_(state[name])
        plan.check()
        if index + 1 < len(paths):
            merge_adapters(plan)
    return model.eval()


def selective_loss(logits, reference, forget, config):
    """Per-target-token Eq. 11 and Eq. 12, with KL(student || reference)."""
    log_p = F.log_softmax(logits.float(), dim=-1)
    sign = -1 if forget else 1
    log_q = F.log_softmax(reference.float() * (sign / config.temperature), dim=-1)
    divergence = (log_p.exp() * (log_p - log_q)).sum(-1)
    if forget:
        return (-config.confusion_weight * log_p.mean(-1)
                + config.divergence_weight * config.inverse_weight * divergence)
    return config.divergence_weight * divergence


def contrastive(representations, classes, temperature):
    """Eq. 13, excluding the anchor from its own positive and denominator sets."""
    z = F.normalize(representations.float(), dim=-1)
    logits = z @ z.T / temperature
    diagonal = torch.eye(len(z), device=z.device, dtype=torch.bool)
    positives = (classes[:, None] == classes[None, :]) & ~diagonal
    counts = positives.sum(1)
    if (counts == 0).any():
        raise ValueError("Contrastive tuning needs at least two examples of each class")
    normalizer = torch.logsumexp(logits.masked_fill(diagonal, -torch.inf), dim=1)
    return (normalizer - logits.masked_fill(~positives, 0.).sum(1) / counts).mean()


def training_step(model, reference, optimizer, forget, retain, config):
    """One optimizer step over two classes. No question tokens receive CE labels."""
    optimizer.zero_grad(set_to_none=True)
    losses = {}
    # Forget is grouped by original fact. Retain is one canonical batch split
    # only for memory. Normalization is independent of the number of views.
    for is_forget, groups in ((True, forget), (False, [retain])):
        loss_sum = 0.
        for batches in groups:
            total = sum(int(batch["labels"][:, 1:].ne(-100).sum()) for batch in batches)
            if not total:
                raise ValueError("Missing answer tokens")
            for batch in batches:
                inputs = {key: value for key, value in batch.items() if key != "labels"}
                targets = batch["labels"][:, 1:]
                valid = targets.ne(-100)
                with torch.no_grad():
                    original = reference.model(**inputs, use_cache=False).last_hidden_state
                    ref_logits = reference.lm_head(original[:, :-1][valid])
                hidden = model.model(**inputs, use_cache=False).last_hidden_state
                logits = model.lm_head(hidden[:, :-1][valid])
                terms = selective_loss(logits, ref_logits, is_forget, config)
                if not is_forget:
                    terms = terms + F.cross_entropy(logits.float(), targets[valid], reduction="none")
                loss = terms.sum() / (total * len(groups))
                if not torch.isfinite(loss):
                    raise ValueError("Non-finite selective loss")
                loss.backward()
                loss_sum += float(loss.detach())
                del hidden, logits, terms, loss, original, ref_logits
        losses["forget" if is_forget else "retain"] = loss_sum

    # Recompute only hidden states for the joint contrastive gradient. This
    # avoids retaining vocabulary-sized activations across all microbatches.
    if config.contrast_weight:
        embeddings = []
        classes = []
        for is_forget, groups in ((True, forget), (False, [retain])):
            for batches in groups:
                pooled = []
                for batch in batches:
                    inputs = {key: value for key, value in batch.items() if key != "labels"}
                    hidden = model.model(**inputs, use_cache=False).last_hidden_state
                    mask = inputs["attention_mask"].unsqueeze(-1)
                    pooled.append((hidden * mask).sum(1, dtype=torch.float32) / mask.sum(1))
                representations = torch.cat(pooled)
                if is_forget:
                    representations = representations.mean(0, keepdim=True)
                embeddings.append(representations)
                classes.extend([is_forget] * len(representations))
        z = torch.cat(embeddings)
        loss = contrastive(z, torch.tensor(classes, device=z.device), config.contrast_temperature)
        if not torch.isfinite(loss):
            raise ValueError("Non-finite contrastive loss")
        (config.contrast_weight * loss).backward()
        losses["contrast"] = float(loss.detach())
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return losses


def batches_for_epoch(forget, retain, epoch, batch_size, seed):
    """Keep each fact and all of its views together in one optimizer step."""
    if min(len(forget), len(retain), batch_size) < 2:
        raise ValueError("Need two examples per class for contrastive tuning")
    rng = random.Random(seed + epoch)
    order = list(range(len(forget)))
    rng.shuffle(order)
    retained = list(retain)
    rng.shuffle(retained)
    steps = min(math.ceil(len(order) / batch_size), len(order) // 2, len(retained) // 2)
    for step in range(steps):
        indices = order[step * len(order) // steps:(step + 1) * len(order) // steps]
        selected = [forget[i] for i in indices]
        yield selected, retained[step * len(retained) // steps:(step + 1) * len(retained) // steps]
