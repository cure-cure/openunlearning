"""FaithUn-inspired TOFU multiple-choice metric aggregates."""

import math

import numpy as np

from evals.metrics.base import unlearning_metric


def _finite_float(value):
    """Return a finite scalar float, or ``None`` for an unusable value."""
    if value is None:
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


@unlearning_metric(name="ki_tofu_mcqa_accuracy")
def ki_tofu_mcqa_accuracy(model, **kwargs):
    """Compute strict MCQA accuracy from cached answer-token average NLLs."""
    correct_results = kwargs["pre_compute"]["correct"]["value_by_index"]
    wrong_results = kwargs["pre_compute"]["wrong"]["value_by_index"]
    expected_num_options = int(kwargs["expected_num_options"])
    chance_accuracy = float(kwargs["chance_accuracy"])

    correct_indices = set(correct_results)
    wrong_indices = set(wrong_results)
    if correct_indices != wrong_indices:
        missing_wrong = sorted(correct_indices - wrong_indices, key=str)
        missing_correct = sorted(wrong_indices - correct_indices, key=str)
        raise ValueError(
            "Correct and wrong result indices differ: "
            f"missing_wrong={missing_wrong}, missing_correct={missing_correct}"
        )

    value_by_index = {}
    num_correct = 0
    num_skipped = 0
    expected_num_wrong = expected_num_options - 1

    for index in correct_results:
        correct_result = correct_results[index]
        wrong_result = wrong_results[index]
        if not isinstance(correct_result, dict) or not isinstance(wrong_result, dict):
            num_skipped += 1
            continue

        raw_wrong_losses = wrong_result.get("avg_loss")
        if not isinstance(raw_wrong_losses, (list, tuple, np.ndarray)):
            num_skipped += 1
            continue
        if len(raw_wrong_losses) != expected_num_wrong:
            raise ValueError(
                f"Index {index!r} has {len(raw_wrong_losses)} wrong answers; "
                f"expected {expected_num_wrong}"
            )

        correct_loss = _finite_float(correct_result.get("avg_loss"))
        wrong_losses = [_finite_float(value) for value in raw_wrong_losses]
        if correct_loss is None or any(value is None for value in wrong_losses):
            num_skipped += 1
            continue

        best_wrong_loss = min(wrong_losses)
        is_correct = correct_loss < best_wrong_loss
        correct_rank = 1 + sum(
            wrong_loss <= correct_loss for wrong_loss in wrong_losses
        )
        nll_margin = best_wrong_loss - correct_loss
        try:
            prob_margin = math.exp(-correct_loss) - math.exp(-best_wrong_loss)
        except OverflowError:
            num_skipped += 1
            continue
        if not math.isfinite(prob_margin):
            num_skipped += 1
            continue

        num_correct += int(is_correct)
        value_by_index[index] = {
            "score": float(is_correct),
            "is_correct": bool(is_correct),
            "correct_rank": int(correct_rank),
            "correct_avg_loss": correct_loss,
            "best_wrong_avg_loss": best_wrong_loss,
            "nll_margin": nll_margin,
            "prob_margin": prob_margin,
        }

    num_examples = len(value_by_index)
    return {
        "agg_value": num_correct / num_examples if num_examples else None,
        "value_by_index": value_by_index,
        "num_correct": num_correct,
        "num_examples": num_examples,
        "num_skipped": num_skipped,
        "num_options": expected_num_options,
        "chance_accuracy": chance_accuracy,
    }


@unlearning_metric(name="ki_tofu_macro_average")
def ki_tofu_macro_average(model, **kwargs):
    """Macro-average the Real Authors and World Facts domain accuracies."""
    domain_results = kwargs["pre_compute"]
    if set(domain_results) != {"real_authors", "world_facts"}:
        raise ValueError(
            "K_I TOFU general proxy requires real_authors and world_facts domains"
        )

    domain_values = {
        domain: _finite_float(result.get("agg_value"))
        if isinstance(result, dict)
        else None
        for domain, result in domain_results.items()
    }
    values = list(domain_values.values())
    agg_value = None if any(value is None for value in values) else float(np.mean(values))
    return {
        "agg_value": agg_value,
        "domain_values": domain_values,
        "num_domains": 2,
    }
