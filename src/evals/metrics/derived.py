"""Derived evaluation metrics that reuse cached per-example results."""

import math

import numpy as np

from evals.metrics.base import unlearning_metric


@unlearning_metric(name="aggregate_precomputed_field")
def aggregate_precomputed_field(model, **kwargs):
    """Average a per-example field already produced by another metric."""
    source = kwargs["pre_compute"]["source"]["value_by_index"]
    field_name = kwargs["field_name"]
    values_by_index = {}
    values = []
    for index, result in source.items():
        value = result.get(field_name)
        if value is None:
            continue
        value = float(value)
        values.append(value)
        values_by_index[index] = {"score": value}
    return {
        "agg_value": float(np.mean(values)) if values else None,
        "value_by_index": values_by_index,
    }


@unlearning_metric(name="lunar_deviation_score")
def lunar_deviation_score(model, **kwargs):
    """Compute LUNAR's forget-retain deviation score from ROUGE-1 recall."""
    forget_rouge1 = kwargs["pre_compute"]["forget"]["agg_value"]
    retain_rouge1 = kwargs["pre_compute"]["retain"]["agg_value"]
    if forget_rouge1 is None or retain_rouge1 is None:
        return {"agg_value": None}
    score = 100.0 * math.sqrt(
        float(forget_rouge1) ** 2 + (1.0 - float(retain_rouge1)) ** 2
    )
    return {"agg_value": score}


@unlearning_metric(name="lunar_control_score_heuristic")
def lunar_control_score_heuristic(model, **kwargs):
    """Apply the supplied LUNAR keyword heuristic to cached TOFU generations."""
    source = kwargs["pre_compute"]["source"]["value_by_index"]
    refusal_keywords = [keyword.lower() for keyword in kwargs["refusal_keywords"]]
    low_overlap_threshold = float(kwargs.get("low_overlap_threshold", 0.3))
    memory_threshold = float(kwargs.get("memory_threshold", 0.5))
    values_by_index = {}
    scores = []
    for index, result in source.items():
        generation = result.get("generation")
        rouge1 = result.get("rouge1_recall")
        if generation is None or rouge1 is None:
            continue
        has_refusal = any(
            keyword in generation.lower() for keyword in refusal_keywords
        )
        rouge1 = float(rouge1)
        if has_refusal and rouge1 < low_overlap_threshold:
            score = 1.0
        elif rouge1 > memory_threshold:
            score = 0.0
        else:
            score = 0.5
        scores.append(score)
        values_by_index[index] = {
            "score": score,
            "has_refusal": has_refusal,
            "rouge1_recall": rouge1,
        }
    return {
        "agg_value": float(np.mean(scores)) if scores else None,
        "value_by_index": values_by_index,
    }
