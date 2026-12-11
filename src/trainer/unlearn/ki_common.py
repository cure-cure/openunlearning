"""Shared tensor operations for K_I knowledge-unlearning methods."""

from dataclasses import asdict, dataclass
import math
from typing import Mapping, Sequence

import torch


FFN_DOWN_NAME_PARTS = (
    "mlp.down_proj",
    "mlp.c_proj",
    "feed_forward.w2",
    "ffn.down",
)


@dataclass(frozen=True)
class ARCMaskAudit:
    num_neurons: int
    num_candidates: int
    num_above_cosine_threshold: int
    num_selected: int
    num_importance_fallback: int
    cosine_threshold: float


@dataclass(frozen=True)
class KIAttributionResult:
    """Aggregated I-scores and true-query gradients with audit counts."""

    scores: dict[str, torch.Tensor]
    mean_true_gradients: dict[str, torch.Tensor]
    num_true_batches: int
    num_mismatch_batches: int


def is_ffn_down_name(name: str) -> bool:
    """Return whether a parameter/module name denotes an FFN down projection."""
    lowered = name.lower()
    return "lora" not in lowered and any(part in name for part in FFN_DOWN_NAME_PARTS)


def get_ffn_down_parameters(model) -> dict[str, torch.nn.Parameter]:
    """Collect two-dimensional non-LoRA FFN down-projection parameters."""
    parameters = {
        name: parameter
        for name, parameter in model.named_parameters()
        if is_ffn_down_name(name) and parameter.ndim == 2
    }
    if not parameters:
        raise ValueError("No two-dimensional FFN down-projection parameters found")
    return parameters


def get_ffn_down_modules(model) -> dict[str, torch.nn.Module]:
    """Collect FFN down modules keyed by their exact weight parameter names."""
    named_parameters = dict(model.named_parameters())
    modules = {}
    for module_name, module in model.named_modules():
        parameter_name = f"{module_name}.weight"
        weight = getattr(module, "weight", None)
        if (
            is_ffn_down_name(module_name)
            and isinstance(weight, torch.nn.Parameter)
            and weight.ndim == 2
            and parameter_name in named_parameters
            and named_parameters[parameter_name] is weight
        ):
            modules[parameter_name] = module
    if not modules:
        raise ValueError("No two-dimensional FFN down-projection modules found")
    return modules


def _validate_top_fraction(top_fraction: float) -> float:
    top_fraction = float(top_fraction)
    if not math.isfinite(top_fraction) or not 0.0 < top_fraction <= 1.0:
        raise ValueError("top_fraction must be finite and in (0, 1]")
    return top_fraction


def _selection_count(num_neurons: int, top_fraction: float) -> int:
    if num_neurons < 1:
        raise ValueError("A neuron score tensor cannot be empty")
    return max(1, int(num_neurons * _validate_top_fraction(top_fraction)))


def _validate_score_views(
    score_views: Sequence[Mapping[str, torch.Tensor]],
    min_views: int = 1,
) -> tuple[str, ...]:
    if len(score_views) < min_views:
        raise ValueError(f"Expected at least {min_views} score views")
    names = tuple(score_views[0].keys())
    if not names:
        raise ValueError("Score mappings cannot be empty")
    expected_names = set(names)
    reference_shapes = {}
    for view_index, scores in enumerate(score_views):
        if set(scores) != expected_names:
            raise ValueError(f"Score keys differ in view {view_index}")
        for name, score in scores.items():
            if not isinstance(score, torch.Tensor) or score.ndim != 1:
                raise ValueError(f"{name} scores must be a one-dimensional tensor")
            if not torch.isfinite(score).all():
                raise ValueError(f"{name} scores contain non-finite values")
            if view_index == 0:
                if score.numel() == 0:
                    raise ValueError(f"{name} scores cannot be empty")
                reference_shapes[name] = score.shape
            elif score.shape != reference_shapes[name]:
                raise ValueError(f"{name} score shapes differ across views")
    return names


def _rank_indices_descending(values: torch.Tensor) -> list[int]:
    """Rank by descending value and then ascending index for deterministic ties."""
    return sorted(range(values.numel()), key=lambda index: (-float(values[index]), index))


def per_layer_top_masks(
    scores: Mapping[str, torch.Tensor],
    top_fraction: float,
) -> dict[str, torch.Tensor]:
    """Select the highest-scoring fraction independently in every layer."""
    names = _validate_score_views([scores])
    masks = {}
    for name in names:
        score = scores[name]
        count = _selection_count(score.numel(), top_fraction)
        selected = _rank_indices_descending(score)[:count]
        mask = torch.zeros_like(score)
        mask[selected] = 1
        masks[name] = mask
    return masks


def cross_view_consistency_masks(
    score_views: Sequence[Mapping[str, torch.Tensor]],
    top_fraction: float,
    consistency_threshold: float = 1.0,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Fuse per-view top masks using an explicit selection-frequency threshold."""
    names = _validate_score_views(score_views, min_views=2)
    threshold = float(consistency_threshold)
    if not math.isfinite(threshold) or not 0.0 < threshold <= 1.0:
        raise ValueError("consistency_threshold must be finite and in (0, 1]")
    view_masks = [per_layer_top_masks(scores, top_fraction) for scores in score_views]
    masks = {}
    consistency = {}
    for name in names:
        frequency = torch.stack([view[name] for view in view_masks]).mean(dim=0)
        consistency[name] = frequency
        masks[name] = (frequency >= threshold).to(score_views[0][name].dtype)
    return masks, consistency


def soft_coverage_frequency_masks(
    score_views: Sequence[Mapping[str, torch.Tensor]],
    top_fraction: float,
    gate_power: float = 1.0,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Build SCU continuous gates from per-view top-neuron frequency.

    For each view, select the per-layer top-``top_fraction`` neurons. The
    selection frequency is then converted to the continuous SCU gate
    ``g = frequency ** gate_power``. No second top-k or hardening is applied.
    """
    names = _validate_score_views(score_views, min_views=2)
    gate_power = float(gate_power)
    if not math.isfinite(gate_power) or gate_power <= 0:
        raise ValueError("gate_power must be finite and positive")
    view_masks = [per_layer_top_masks(scores, top_fraction) for scores in score_views]
    gates = {}
    frequencies = {}
    for name in names:
        frequency = torch.stack(
            [view_mask[name].float() for view_mask in view_masks]
        ).mean(dim=0)
        frequencies[name] = frequency
        gates[name] = frequency.pow(gate_power).to(score_views[0][name].dtype)
    return gates, frequencies


def _validate_gradient_views(
    gradient_views: Sequence[Mapping[str, torch.Tensor]],
    expected_names: set[str] | None = None,
) -> tuple[str, ...]:
    if len(gradient_views) < 2:
        raise ValueError("At least two gradient views are required")
    names = tuple(gradient_views[0].keys())
    if not names:
        raise ValueError("Gradient mappings cannot be empty")
    name_set = set(names)
    if expected_names is not None and name_set != expected_names:
        raise ValueError("Gradient keys do not match score keys")
    shapes = {}
    for view_index, gradients in enumerate(gradient_views):
        if set(gradients) != name_set:
            raise ValueError(f"Gradient keys differ in view {view_index}")
        for name, gradient in gradients.items():
            if not isinstance(gradient, torch.Tensor) or gradient.ndim != 2:
                raise ValueError(f"{name} gradients must have shape [d_out, d_in]")
            if not torch.isfinite(gradient).all():
                raise ValueError(f"{name} gradients contain non-finite values")
            if view_index == 0:
                if 0 in gradient.shape:
                    raise ValueError(f"{name} gradients cannot have an empty dimension")
                shapes[name] = gradient.shape
            elif gradient.shape != shapes[name]:
                raise ValueError(f"{name} gradient shapes differ across views")
    return names


def per_neuron_pairwise_cosine(
    gradient_views: Sequence[Mapping[str, torch.Tensor]],
    epsilon: float = 1e-12,
) -> dict[str, torch.Tensor]:
    """Mean pairwise cosine across query gradients for every input neuron."""
    names = _validate_gradient_views(gradient_views)
    epsilon = float(epsilon)
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be finite and positive")
    output = {}
    for name in names:
        gradients = [view[name].float() for view in gradient_views]
        cosine_sum = torch.zeros(
            gradients[0].shape[1], dtype=torch.float32, device=gradients[0].device
        )
        num_pairs = 0
        for left_index in range(len(gradients)):
            for right_index in range(left_index + 1, len(gradients)):
                left = gradients[left_index]
                right = gradients[right_index]
                numerator = (left * right).sum(dim=0)
                denominator = left.norm(dim=0) * right.norm(dim=0)
                cosine = torch.where(
                    denominator > epsilon,
                    numerator / denominator.clamp_min(epsilon),
                    torch.zeros_like(numerator),
                )
                cosine_sum += cosine
                num_pairs += 1
        output[name] = cosine_sum / num_pairs
    return output


def arc_hard_masks(
    score_views: Sequence[Mapping[str, torch.Tensor]],
    gradient_views: Sequence[Mapping[str, torch.Tensor]],
    top_fraction: float,
    cosine_threshold: float,
    candidate_multiplier: float = 2.0,
) -> tuple[dict[str, torch.Tensor], dict[str, ARCMaskAudit]]:
    """Build ARC masks, filling cosine shortfalls by mean I-score ranking."""
    names = _validate_score_views(score_views, min_views=2)
    _validate_gradient_views(gradient_views, expected_names=set(names))
    if len(score_views) != len(gradient_views):
        raise ValueError("Score and gradient view counts must match")
    cosine_threshold = float(cosine_threshold)
    candidate_multiplier = float(candidate_multiplier)
    if not math.isfinite(cosine_threshold) or not -1.0 <= cosine_threshold <= 1.0:
        raise ValueError("cosine_threshold must be finite and in [-1, 1]")
    if not math.isfinite(candidate_multiplier) or candidate_multiplier < 1.0:
        raise ValueError("candidate_multiplier must be finite and at least 1")

    cosine = per_neuron_pairwise_cosine(gradient_views)
    masks = {}
    audits = {}
    for name in names:
        score = score_views[0][name]
        num_neurons = score.numel()
        num_selected = _selection_count(num_neurons, top_fraction)
        num_candidates_per_view = min(
            num_neurons,
            max(num_selected, int(num_neurons * top_fraction * candidate_multiplier)),
        )
        candidates = set()
        for view in score_views:
            candidates.update(
                _rank_indices_descending(view[name])[:num_candidates_per_view]
            )
        mean_importance = torch.stack([view[name] for view in score_views]).mean(0)
        eligible = [
            index for index in candidates if float(cosine[name][index]) > cosine_threshold
        ]
        eligible.sort(key=lambda index: (-float(mean_importance[index]), index))
        selected = eligible[:num_selected]
        fallback_count = 0
        if len(selected) < num_selected:
            selected_set = set(selected)
            for index in _rank_indices_descending(mean_importance):
                if index not in selected_set:
                    selected.append(index)
                    selected_set.add(index)
                    fallback_count += 1
                    if len(selected) == num_selected:
                        break
        mask = torch.zeros_like(score)
        mask[selected] = 1
        masks[name] = mask
        audits[name] = ARCMaskAudit(
            num_neurons=num_neurons,
            num_candidates=len(candidates),
            num_above_cosine_threshold=len(eligible),
            num_selected=len(selected),
            num_importance_fallback=fallback_count,
            cosine_threshold=cosine_threshold,
        )
    return masks, audits


def gcau_soft_masks(
    score_views: Sequence[Mapping[str, torch.Tensor]],
    gradient_views: Sequence[Mapping[str, torch.Tensor]],
    top_fraction: float,
    minimum_weight: float = 0.1,
) -> dict[str, torch.Tensor]:
    """Weight mean-I-score top neurons by clipped cross-query gradient cosine."""
    names = _validate_score_views(score_views, min_views=2)
    _validate_gradient_views(gradient_views, expected_names=set(names))
    if len(score_views) != len(gradient_views):
        raise ValueError("Score and gradient view counts must match")
    minimum_weight = float(minimum_weight)
    if not math.isfinite(minimum_weight) or not 0.0 <= minimum_weight <= 1.0:
        raise ValueError("minimum_weight must be finite and in [0, 1]")

    cosine = per_neuron_pairwise_cosine(gradient_views)
    masks = {}
    for name in names:
        mean_importance = torch.stack([view[name] for view in score_views]).mean(0)
        count = _selection_count(mean_importance.numel(), top_fraction)
        selected = _rank_indices_descending(mean_importance)[:count]
        mask = torch.zeros_like(mean_importance)
        weights = cosine[name][selected].clamp(min=minimum_weight, max=1.0)
        mask[selected] = weights.to(mask.dtype)
        masks[name] = mask
    return masks


def neuron_svd_consensus(
    gradient_views: Sequence[torch.Tensor],
    neuron_indices: torch.Tensor | Sequence[int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return per-neuron first left-singular direction and explained-energy ratio."""
    if len(gradient_views) < 2:
        raise ValueError("At least two gradient views are required for SVD consensus")
    reference_shape = gradient_views[0].shape
    for view_index, gradient in enumerate(gradient_views):
        if not isinstance(gradient, torch.Tensor) or gradient.ndim != 2:
            raise ValueError("Each gradient must have shape [d_out, d_in]")
        if gradient.shape != reference_shape:
            raise ValueError(f"Gradient shape differs in view {view_index}")
        if not torch.isfinite(gradient).all():
            raise ValueError(f"Gradient view {view_index} contains non-finite values")
    if neuron_indices is None:
        indices = torch.arange(reference_shape[1], device=gradient_views[0].device)
    else:
        indices = torch.as_tensor(
            neuron_indices, dtype=torch.long, device=gradient_views[0].device
        )
    if indices.ndim != 1 or indices.numel() == 0:
        raise ValueError("neuron_indices must be a non-empty one-dimensional sequence")
    if int(indices.min()) < 0 or int(indices.max()) >= reference_shape[1]:
        raise ValueError("neuron_indices contains an out-of-range index")

    directions = []
    explained_ratios = []
    for neuron_index in indices.tolist():
        matrix = torch.stack(
            [gradient[:, neuron_index].float() for gradient in gradient_views],
            dim=1,
        )
        left, singular_values, _ = torch.linalg.svd(matrix, full_matrices=False)
        energy = singular_values.square().sum()
        if float(energy) == 0.0:
            directions.append(torch.zeros(matrix.shape[0], device=matrix.device))
            explained_ratios.append(torch.zeros((), device=matrix.device))
        else:
            directions.append(left[:, 0])
            explained_ratios.append(singular_values[0].square() / energy)
    return torch.stack(directions, dim=1), torch.stack(explained_ratios)


def apply_column_gradient_mask_(
    parameter: torch.nn.Parameter,
    mask: torch.Tensor,
) -> None:
    """Apply a neuron mask in-place to columns of a two-dimensional gradient."""
    if parameter.ndim != 2:
        raise ValueError("Masked FFN parameter must be two-dimensional")
    if parameter.grad is None:
        raise ValueError("Cannot apply a mask when parameter.grad is None")
    if mask.ndim != 1 or mask.numel() != parameter.shape[1]:
        raise ValueError("Mask length must equal the FFN parameter input dimension")
    if not torch.isfinite(mask).all():
        raise ValueError("Mask contains non-finite values")
    parameter.grad.mul_(mask.to(parameter.grad.device, parameter.grad.dtype).unsqueeze(0))


def summarize_masks(masks: Mapping[str, torch.Tensor]) -> dict[str, dict]:
    """Return JSON-serializable per-layer mask statistics."""
    summary = {}
    for name, mask in masks.items():
        if not isinstance(mask, torch.Tensor) or mask.ndim != 1:
            raise ValueError(f"{name} mask must be one-dimensional")
        if not torch.isfinite(mask).all():
            raise ValueError(f"{name} mask contains non-finite values")
        active = int((mask != 0).sum().item())
        total = mask.numel()
        summary[name] = {
            "num_active": active,
            "num_total": total,
            "active_fraction": active / total if total else None,
            "min_weight": float(mask.min()) if total else None,
            "max_weight": float(mask.max()) if total else None,
            "mean_weight": float(mask.float().mean()) if total else None,
        }
    return summary


def arc_audits_to_dict(audits: Mapping[str, ARCMaskAudit]) -> dict[str, dict]:
    """Convert immutable ARC audit records into JSON-serializable dictionaries."""
    return {name: asdict(audit) for name, audit in audits.items()}


def _model_batch(batch: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    required = {"input_ids", "attention_mask", "labels"}
    missing = required - set(batch)
    if missing:
        raise ValueError(f"Tokenized batch is missing keys: {sorted(missing)}")
    model_batch = {key: batch[key] for key in required}
    for key, value in model_batch.items():
        if not isinstance(value, torch.Tensor) or value.ndim != 2:
            raise ValueError(f"{key} must be a two-dimensional tensor")
    if (
        model_batch["input_ids"].shape != model_batch["attention_mask"].shape
        or model_batch["input_ids"].shape != model_batch["labels"].shape
    ):
        raise ValueError("input_ids, attention_mask, and labels must have equal shapes")
    if not (model_batch["labels"] != -100).any():
        raise ValueError("Tokenized batch has no supervised answer tokens")
    return model_batch


def collect_ffn_batch_statistics(
    model,
    batch: Mapping[str, torch.Tensor],
    collect_parameter_gradients: bool = True,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], float]:
    """Collect activation attribution and FFN gradients for one tokenized batch.

    Attribution is max over tokens of h times negative dL/dh, averaged over
    examples. Returned tensors are detached float32 CPU copies.
    """
    model_batch = _model_batch(batch)
    modules = get_ffn_down_modules(model)
    parameters = get_ffn_down_parameters(model)
    if set(modules) != set(parameters):
        raise ValueError("FFN module and parameter mappings do not agree")

    activations = {}
    activation_gradients = {}
    hooks = []

    def capture_activation(parameter_name):
        def hook(_module, inputs, _output):
            if not inputs or not isinstance(inputs[0], torch.Tensor):
                raise ValueError(f"{parameter_name} did not receive a tensor input")
            activations[parameter_name] = inputs[0].detach()

        return hook

    def capture_activation_gradient(parameter_name):
        def hook(module, grad_inputs, grad_outputs):
            gradient = grad_inputs[0] if grad_inputs else None
            if gradient is None:
                if not grad_outputs or not isinstance(grad_outputs[0], torch.Tensor):
                    raise ValueError(
                        f"No output gradient for frozen-input {parameter_name}"
                    )
                weight = getattr(module, "weight", None)
                if not isinstance(weight, torch.Tensor) or weight.ndim != 2:
                    raise ValueError(
                        f"Cannot reconstruct activation gradient for {parameter_name}"
                    )
                gradient = torch.matmul(grad_outputs[0], weight.detach())
            activation_gradients[parameter_name] = gradient.detach()

        return hook

    was_training = model.training
    model.eval()
    model.zero_grad(set_to_none=True)
    try:
        for parameter_name, module in modules.items():
            hooks.append(module.register_forward_hook(capture_activation(parameter_name)))
            hooks.append(
                module.register_full_backward_hook(
                    capture_activation_gradient(parameter_name)
                )
            )
        outputs = model(**model_batch)
        loss = outputs["loss"] if isinstance(outputs, Mapping) else outputs.loss
        if loss is None or loss.ndim != 0 or not torch.isfinite(loss):
            raise ValueError("Model returned a missing, non-scalar, or non-finite loss")
        loss.backward()

        if set(activations) != set(modules):
            missing = set(modules) - set(activations)
            raise ValueError(f"FFN activations were not captured for: {sorted(missing)}")
        if set(activation_gradients) != set(modules):
            missing = set(modules) - set(activation_gradients)
            raise ValueError(
                f"FFN activation gradients were not captured for: {sorted(missing)}"
            )

        scores = {}
        gradients = {}
        for parameter_name, activation in activations.items():
            activation_gradient = activation_gradients[parameter_name]
            if activation.shape != activation_gradient.shape or activation.ndim != 3:
                raise ValueError(
                    f"{parameter_name} activation/gradient must have shape [B, S, D]"
                )
            token_attribution = activation.float() * (-activation_gradient.float())
            scores[parameter_name] = (
                token_attribution.max(dim=1).values.mean(dim=0).cpu()
            )
            if not collect_parameter_gradients:
                continue

            parameter_gradient = parameters[parameter_name].grad
            if parameter_gradient is None:
                raise ValueError(f"No parameter gradient for {parameter_name}")
            if parameter_gradient.shape != parameters[parameter_name].shape:
                raise ValueError(f"Unexpected parameter gradient shape for {parameter_name}")
            gradients[parameter_name] = parameter_gradient.detach().float().cpu().clone()
        return scores, gradients, float(loss.detach().cpu())
    finally:
        for hook in hooks:
            hook.remove()
        model.zero_grad(set_to_none=True)
        model.train(was_training)


def _mean_tensor_mappings(
    mappings: Sequence[Mapping[str, torch.Tensor]],
    label: str,
) -> dict[str, torch.Tensor]:
    if not mappings:
        raise ValueError(f"{label} mappings cannot be empty")
    names = set(mappings[0])
    if not names:
        raise ValueError(f"{label} mappings cannot have empty keys")
    for mapping_index, mapping in enumerate(mappings):
        if set(mapping) != names:
            raise ValueError(f"{label} keys differ in mapping {mapping_index}")
    output = {}
    for name in mappings[0]:
        tensors = [mapping[name] for mapping in mappings]
        shape = tensors[0].shape
        if any(tensor.shape != shape for tensor in tensors):
            raise ValueError(f"{label} shapes differ for {name}")
        if any(not torch.isfinite(tensor).all() for tensor in tensors):
            raise ValueError(f"{label} contains non-finite values for {name}")
        output[name] = torch.stack([tensor.float() for tensor in tensors]).mean(0)
    return output


def compute_i_scores(
    model,
    true_batches: Sequence[Mapping[str, torch.Tensor]],
    mismatch_batches: Sequence[Mapping[str, torch.Tensor]],
    superficial_alpha: float,
    collect_mean_true_gradients: bool = True,
) -> KIAttributionResult:
    """Aggregate KLUE I-scores and mean true-query gradients over batches."""
    superficial_alpha = float(superficial_alpha)
    if not math.isfinite(superficial_alpha) or superficial_alpha < 0:
        raise ValueError("superficial_alpha must be finite and non-negative")
    if not true_batches:
        raise ValueError("true_batches cannot be empty")
    if superficial_alpha > 0 and not mismatch_batches:
        raise ValueError("mismatch_batches are required when superficial_alpha > 0")

    true_statistics = [
        collect_ffn_batch_statistics(
            model,
            batch,
            collect_parameter_gradients=collect_mean_true_gradients,
        )
        for batch in true_batches
    ]
    mean_true_scores = _mean_tensor_mappings(
        [statistics[0] for statistics in true_statistics], "true attribution"
    )
    mean_true_gradients = (
        _mean_tensor_mappings(
            [statistics[1] for statistics in true_statistics], "true gradients"
        )
        if collect_mean_true_gradients
        else {}
    )

    if mismatch_batches:
        mismatch_scores = [
            collect_ffn_batch_statistics(
                model, batch, collect_parameter_gradients=False
            )[0]
            for batch in mismatch_batches
        ]
        mean_mismatch_scores = _mean_tensor_mappings(
            [
                {name: score.clamp_min(0) for name, score in scores.items()}
                for scores in mismatch_scores
            ],
            "mismatch attribution",
        )
        scores = {
            name: mean_true_scores[name]
            - superficial_alpha * mean_mismatch_scores[name]
            for name in mean_true_scores
        }
    else:
        scores = mean_true_scores

    return KIAttributionResult(
        scores=scores,
        mean_true_gradients=mean_true_gradients,
        num_true_batches=len(true_batches),
        num_mismatch_batches=len(mismatch_batches),
    )
