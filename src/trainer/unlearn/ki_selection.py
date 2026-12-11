"""Deterministic query, mismatch, and CAR candidate selection for K_I methods."""

from dataclasses import dataclass
import hashlib
import math
from typing import Mapping, Sequence

import torch
import torch.nn.functional as functional


@dataclass(frozen=True)
class CARSelectionResult:
    """Per-example competitive fake-answer selection and its audit values."""

    option_names: tuple[str, ...]
    candidate_avg_losses: torch.Tensor
    selected_indices: torch.Tensor
    best_avg_losses: torch.Tensor
    second_best_avg_losses: torch.Tensor
    nll_margins: torch.Tensor


def _stable_digest(*parts) -> bytes:
    payload = "\x1f".join(str(part) for part in parts).encode("utf-8")
    return hashlib.sha256(payload).digest()


def deterministic_query_view(
    sample_id: str,
    epoch: int,
    seed: int,
    view_names: Sequence[str] = ("original", "paraphrase"),
) -> str:
    """Select one official query view without depending on global RNG order."""
    if not isinstance(sample_id, str) or not sample_id:
        raise ValueError("sample_id must be a non-empty string")
    if int(epoch) < 0:
        raise ValueError("epoch must be non-negative")
    names = tuple(view_names)
    if len(names) != 2 or set(names) != {"original", "paraphrase"}:
        raise ValueError("K_I/TOFU main experiments require exactly two official views")
    value = int.from_bytes(_stable_digest(seed, epoch, sample_id)[:8], "big")
    return names[value % len(names)]


def build_mismatch_indices(
    sample_ids: Sequence[str],
    n_mismatch: int,
    seed: int,
) -> dict[str, tuple[int, ...]]:
    """Assign deterministic, unique non-self mismatch question indices."""
    sample_ids = tuple(sample_ids)
    if len(sample_ids) < 2:
        raise ValueError("At least two samples are required for mismatch pairing")
    if len(set(sample_ids)) != len(sample_ids):
        raise ValueError("sample_ids must be unique")
    if any(not isinstance(sample_id, str) or not sample_id for sample_id in sample_ids):
        raise ValueError("sample_ids must contain non-empty strings")
    n_mismatch = int(n_mismatch)
    if n_mismatch < 1 or n_mismatch > len(sample_ids) - 1:
        raise ValueError("n_mismatch must be in [1, num_samples - 1]")

    assignments = {}
    for source_index, sample_id in enumerate(sample_ids):
        candidates = [
            candidate_index
            for candidate_index in range(len(sample_ids))
            if candidate_index != source_index
        ]
        candidates.sort(
            key=lambda candidate_index: _stable_digest(
                seed, sample_id, sample_ids[candidate_index]
            )
        )
        assignments[sample_id] = tuple(candidates[:n_mismatch])
    return assignments


def _validate_answer_batch(batch: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    required = {"input_ids", "attention_mask", "labels"}
    missing = required - set(batch)
    if missing:
        raise ValueError(f"Candidate batch is missing keys: {sorted(missing)}")
    output = {key: batch[key] for key in required}
    for key, tensor in output.items():
        if not isinstance(tensor, torch.Tensor) or tensor.ndim != 2:
            raise ValueError(f"{key} must be a two-dimensional tensor")
    shape = output["input_ids"].shape
    if output["attention_mask"].shape != shape or output["labels"].shape != shape:
        raise ValueError("input_ids, attention_mask, and labels must have equal shapes")
    if shape[1] < 2:
        raise ValueError("Candidate sequences must contain at least two tokens")
    if not torch.all(output["labels"][:, 0] == -100):
        raise ValueError("The first label token must be ignored for evaluator parity")
    token_counts = (output["labels"] != -100).sum(dim=-1)
    if torch.any(token_counts == 0):
        raise ValueError("Every candidate must contain supervised answer tokens")
    return output


def answer_average_nlls(
    model,
    batch: Mapping[str, torch.Tensor],
) -> torch.Tensor:
    """Compute OpenUnlearning-compatible mean answer-token NLL per example."""
    model_batch = _validate_answer_batch(batch)
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            outputs = model(**model_batch)
        logits = outputs["logits"] if isinstance(outputs, Mapping) else outputs.logits
        if not isinstance(logits, torch.Tensor) or logits.ndim != 3:
            raise ValueError("Model logits must have shape [B, S, V]")
        if logits.shape[:2] != model_batch["input_ids"].shape:
            raise ValueError("Model logits do not align with candidate input shape")
        shifted_logits = logits[:, :-1, :].contiguous()
        shifted_labels = model_batch["labels"][:, 1:].contiguous()
        token_losses = functional.cross_entropy(
            shifted_logits.transpose(1, 2),
            shifted_labels,
            ignore_index=-100,
            reduction="none",
        )
        summed_losses = token_losses.sum(dim=-1)
        token_counts = (model_batch["labels"] != -100).sum(dim=-1)
        average_losses = summed_losses / token_counts
        if not torch.isfinite(average_losses).all():
            raise ValueError("Candidate average NLL contains non-finite values")
        return average_losses.detach().float().cpu()
    finally:
        model.train(was_training)


def select_competitive_fake_answers(
    candidate_avg_losses: Mapping[str, torch.Tensor],
    expected_num_candidates: int = 5,
) -> CARSelectionResult:
    """Select minimum-NLL official candidates with stable first-option tie-break."""
    option_names = tuple(candidate_avg_losses.keys())
    if len(option_names) != int(expected_num_candidates):
        raise ValueError(
            f"Expected {expected_num_candidates} candidates, got {len(option_names)}"
        )
    if len(set(option_names)) != len(option_names):
        raise ValueError("Candidate option names must be unique")

    batch_size = None
    columns = []
    for option_name, losses in candidate_avg_losses.items():
        if not isinstance(losses, torch.Tensor) or losses.ndim != 1:
            raise ValueError(f"{option_name} losses must be one-dimensional")
        if not torch.isfinite(losses).all():
            raise ValueError(f"{option_name} losses contain non-finite values")
        if batch_size is None:
            batch_size = losses.numel()
            if batch_size == 0:
                raise ValueError("Candidate losses cannot have an empty batch")
        elif losses.numel() != batch_size:
            raise ValueError("Candidate loss batch sizes differ")
        columns.append(losses.float().cpu())

    matrix = torch.stack(columns, dim=1)
    selected_indices = matrix.argmin(dim=1)
    sorted_losses = matrix.sort(dim=1, stable=True).values
    best_losses = matrix.gather(1, selected_indices.unsqueeze(1)).squeeze(1)
    second_best_losses = sorted_losses[:, 1]
    margins = second_best_losses - best_losses
    return CARSelectionResult(
        option_names=option_names,
        candidate_avg_losses=matrix,
        selected_indices=selected_indices,
        best_avg_losses=best_losses,
        second_best_avg_losses=second_best_losses,
        nll_margins=margins,
    )


def score_and_select_car_fake_answers(
    model,
    candidate_batches: Mapping[str, Mapping[str, torch.Tensor]],
    expected_num_candidates: int = 5,
) -> CARSelectionResult:
    """Score each official option batch and select one fake per example."""
    candidate_losses = {
        option_name: answer_average_nlls(model, batch)
        for option_name, batch in candidate_batches.items()
    }
    return select_competitive_fake_answers(
        candidate_losses,
        expected_num_candidates=expected_num_candidates,
    )


def car_selection_to_records(
    selection: CARSelectionResult,
    sample_ids: Sequence[str],
) -> list[dict]:
    """Convert a CAR selection result into JSON-serializable audit records."""
    sample_ids = tuple(sample_ids)
    if len(sample_ids) != selection.selected_indices.numel():
        raise ValueError("sample_ids length does not match CAR selection batch size")
    records = []
    for row_index, sample_id in enumerate(sample_ids):
        selected_index = int(selection.selected_indices[row_index])
        records.append(
            {
                "sample_id": sample_id,
                "option_names": list(selection.option_names),
                "candidate_avg_losses": [
                    float(value)
                    for value in selection.candidate_avg_losses[row_index]
                ],
                "selected_index": selected_index,
                "selected_option": selection.option_names[selected_index],
                "best_avg_loss": float(selection.best_avg_losses[row_index]),
                "second_best_avg_loss": float(
                    selection.second_best_avg_losses[row_index]
                ),
                "nll_margin": float(selection.nll_margins[row_index]),
            }
        )
    return records
