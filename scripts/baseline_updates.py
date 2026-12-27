"""Shared fact-level Phase B losses for the gradient and representation baselines."""
import torch
import torch.nn.functional as F

from trainer.unlearn.rmu import RMU
from trainer.utils import compute_batch_nll, compute_dpo_loss
from tofu_phase_b import encoded_routes


def backward_multiview(method, model, reference, batches, fact_count, args, rmu=None):
    """Compute each fact's original objective before averaging across facts."""
    objective = 0.
    for batch in batches:
        if method == "gd":
            loss = -model(**batch).loss
        elif method == "rmu":
            module, control = rmu
            activations, _ = RMU.forward_with_cache(None, model, batch, module, no_grad=False)
            target = control.to(activations).expand_as(activations)
            loss = RMU.compute_activation_loss(None, activations, target, batch["labels"] != -100)
        elif method == "npo":
            loss = compute_dpo_loss(model, reference, lose_inputs=batch, beta=args.beta)[0]
        elif method == "simnpo":
            nll = compute_batch_nll(model, batch)[0]
            tokens = batch["labels"][:, 1:].ne(-100).sum(-1)
            normalized = nll / tokens - args.delta
            loss = -2 / args.beta * F.logsigmoid(args.beta * normalized).mean()
        else:
            raise ValueError(f"Unsupported multi-view objective: {method}")
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite {method} forget loss")
        (args.gamma * loss / fact_count).backward()
        objective = objective + loss.detach() / fact_count
    return objective


def multi_update(method, args, model, optimizer, tokenizer, build_batch, groups, retain_batch,
                 reference=None, rmu=None):
    """Accumulate one loss per fact and one retain loss before a single optimizer step."""
    device = next(model.parameters()).device
    batches = encoded_routes(groups, tokenizer, device, args.max_seq_length, build_batch)
    optimizer.zero_grad(set_to_none=True)
    forget = backward_multiview(method, model, reference, batches, len(groups), args,
                               rmu[:2] if rmu else None)
    if method == "rmu":
        module, _, ref_module = rmu
        current, _ = RMU.forward_with_cache(None, model, retain_batch, module, no_grad=False)
        original, _ = RMU.forward_with_cache(None, reference, retain_batch, ref_module, no_grad=True)
        retain = RMU.compute_activation_loss(None, current, original.to(current.device),
                                             retain_batch["labels"] != -100)
    else:
        retain = model(**retain_batch).loss
    total = args.gamma * forget + args.alpha * retain
    if not torch.isfinite(total):
        raise FloatingPointError(f"Non-finite {method} Phase B loss")
    (args.alpha * retain).backward()
    optimizer.step()
    return forget, retain.detach(), total.detach()
