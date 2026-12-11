import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from trainer.unlearn.ki_common import (
    apply_column_gradient_mask_,
    arc_hard_masks,
    collect_ffn_batch_statistics,
    compute_i_scores,
    cross_view_consistency_masks,
    gcau_soft_masks,
    get_ffn_down_modules,
    is_ffn_down_name,
    neuron_svd_consensus,
    per_layer_top_masks,
    per_neuron_pairwise_cosine,
    summarize_masks,
)


LAYER = "model.layers.0.mlp.down_proj.weight"


def test_ffn_down_name_matching_excludes_lora():
    assert is_ffn_down_name(LAYER)
    assert is_ffn_down_name("transformer.h.0.mlp.c_proj.weight")
    assert not is_ffn_down_name("model.layers.0.mlp.gate_proj.weight")
    assert not is_ffn_down_name("model.layers.0.mlp.down_proj.lora_A.weight")


def test_per_layer_top_masks_are_deterministic_on_ties():
    masks = per_layer_top_masks({LAYER: torch.tensor([3.0, 2.0, 2.0, 0.0])}, 0.5)
    assert torch.equal(masks[LAYER], torch.tensor([1.0, 1.0, 0.0, 0.0]))


def test_cross_view_consistency_is_intersection_at_one():
    views = [
        {LAYER: torch.tensor([4.0, 3.0, 2.0, 1.0])},
        {LAYER: torch.tensor([4.0, 1.0, 3.0, 2.0])},
    ]
    masks, frequency = cross_view_consistency_masks(views, 0.5, 1.0)
    assert torch.equal(frequency[LAYER], torch.tensor([1.0, 0.5, 0.5, 0.0]))
    assert torch.equal(masks[LAYER], torch.tensor([1.0, 0.0, 0.0, 0.0]))


def test_pairwise_cosine_handles_same_opposite_and_zero_neurons():
    gradients = [
        {LAYER: torch.tensor([[1.0, 1.0, 0.0], [0.0, 0.0, 0.0]])},
        {LAYER: torch.tensor([[2.0, -2.0, 0.0], [0.0, 0.0, 0.0]])},
    ]
    cosine = per_neuron_pairwise_cosine(gradients)[LAYER]
    assert torch.allclose(cosine, torch.tensor([1.0, -1.0, 0.0]))


def test_arc_records_importance_fallback():
    scores = [
        {LAYER: torch.tensor([5.0, 4.0, 3.0, 2.0])},
        {LAYER: torch.tensor([5.0, 4.0, 3.0, 2.0])},
    ]
    gradients = [
        {LAYER: torch.tensor([[1.0, 1.0, 1.0, 1.0]])},
        {LAYER: torch.tensor([[1.0, -1.0, -1.0, -1.0]])},
    ]
    masks, audits = arc_hard_masks(scores, gradients, 0.5, 0.5)
    assert torch.equal(masks[LAYER], torch.tensor([1.0, 1.0, 0.0, 0.0]))
    assert audits[LAYER].num_above_cosine_threshold == 1
    assert audits[LAYER].num_importance_fallback == 1


def test_gcau_selects_mean_importance_and_clips_cosine_weights():
    scores = [
        {LAYER: torch.tensor([4.0, 3.0, 2.0, 1.0])},
        {LAYER: torch.tensor([4.0, 3.0, 2.0, 1.0])},
    ]
    gradients = [
        {LAYER: torch.tensor([[1.0, 1.0, 1.0, 1.0]])},
        {LAYER: torch.tensor([[1.0, -1.0, 1.0, 1.0]])},
    ]
    masks = gcau_soft_masks(scores, gradients, 0.5, minimum_weight=0.1)
    assert torch.allclose(masks[LAYER], torch.tensor([1.0, 0.1, 0.0, 0.0]))


def test_neuron_svd_consensus_direction_and_explained_ratio():
    gradients = [
        torch.tensor([[2.0, 0.0], [0.0, 0.0]]),
        torch.tensor([[1.0, 0.0], [0.0, 0.0]]),
    ]
    directions, explained = neuron_svd_consensus(gradients, [0, 1])
    assert torch.allclose(directions[:, 0].abs(), torch.tensor([1.0, 0.0]))
    assert torch.equal(directions[:, 1], torch.zeros(2))
    assert torch.allclose(explained, torch.tensor([1.0, 0.0]))


def test_apply_column_gradient_mask():
    parameter = torch.nn.Parameter(torch.ones(2, 3))
    parameter.grad = torch.ones_like(parameter)
    apply_column_gradient_mask_(parameter, torch.tensor([1.0, 0.5, 0.0]))
    assert torch.allclose(
        parameter.grad,
        torch.tensor([[1.0, 0.5, 0.0], [1.0, 0.5, 0.0]]),
    )


def test_summarize_masks_reports_active_fraction_and_weights():
    summary = summarize_masks({LAYER: torch.tensor([1.0, 0.5, 0.0, 0.0])})[LAYER]
    assert summary["num_active"] == 2
    assert summary["num_total"] == 4
    assert summary["active_fraction"] == 0.5
    assert summary["max_weight"] == 1.0


@pytest.mark.parametrize("top_fraction", [0.0, -0.1, 1.1, float("nan")])
def test_invalid_top_fraction_fails(top_fraction):
    with pytest.raises(ValueError):
        per_layer_top_masks({LAYER: torch.ones(4)}, top_fraction)


def test_nonfinite_scores_and_shape_mismatch_fail():
    with pytest.raises(ValueError):
        per_layer_top_masks({LAYER: torch.tensor([1.0, float("nan")])}, 0.5)
    with pytest.raises(ValueError):
        per_neuron_pairwise_cosine(
            [
                {LAYER: torch.ones(2, 3)},
                {LAYER: torch.ones(2, 4)},
            ]
        )


def _tiny_llama_and_batch():
    torch.manual_seed(0)
    config = LlamaConfig(
        vocab_size=32,
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=32,
    )
    model = LlamaForCausalLM(config)
    input_ids = torch.tensor([[1, 4, 5, 6, 2], [1, 7, 8, 9, 2]])
    labels = input_ids.clone()
    labels[:, :3] = -100
    batch = {
        "input_ids": input_ids,
        "attention_mask": torch.ones_like(input_ids),
        "labels": labels,
    }
    return model, batch


def test_collect_ffn_batch_statistics_on_tiny_llama():
    model, batch = _tiny_llama_and_batch()
    model.train()
    module = get_ffn_down_modules(model)[LAYER]
    hooks_before = len(module._forward_hooks)
    scores, gradients, loss = collect_ffn_batch_statistics(model, batch)
    assert set(scores) == {LAYER}
    assert set(gradients) == {LAYER}
    assert scores[LAYER].shape == (16,)
    assert gradients[LAYER].shape == (8, 16)
    assert torch.isfinite(scores[LAYER]).all()
    assert torch.isfinite(gradients[LAYER]).all()
    assert torch.isfinite(torch.tensor(loss))
    assert model.training
    assert model.get_parameter(LAYER).grad is None
    assert len(module._forward_hooks) == hooks_before


def test_frozen_upstream_preserves_original_activation_attribution():
    model, batch = _tiny_llama_and_batch()
    reference_scores, reference_gradients, reference_loss = (
        collect_ffn_batch_statistics(model, batch)
    )

    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model.get_parameter(LAYER).requires_grad_(True)
    frozen_scores, frozen_gradients, frozen_loss = collect_ffn_batch_statistics(
        model, batch
    )

    assert frozen_loss == pytest.approx(reference_loss)
    assert torch.allclose(frozen_scores[LAYER], reference_scores[LAYER])
    assert torch.allclose(
        frozen_gradients[LAYER], reference_gradients[LAYER]
    )


def test_disabling_parameter_gradient_collection_preserves_scores_and_loss():
    model, batch = _tiny_llama_and_batch()
    scores, gradients, loss = collect_ffn_batch_statistics(model, batch)
    lean_scores, lean_gradients, lean_loss = collect_ffn_batch_statistics(
        model, batch, collect_parameter_gradients=False
    )

    assert lean_gradients == {}
    assert lean_loss == pytest.approx(loss)
    assert torch.allclose(lean_scores[LAYER], scores[LAYER])

    lean_result = compute_i_scores(
        model,
        [batch],
        [batch],
        superficial_alpha=1,
        collect_mean_true_gradients=False,
    )
    assert lean_result.mean_true_gradients == {}


def test_compute_i_scores_aggregates_and_applies_superficial_penalty():
    model, batch = _tiny_llama_and_batch()
    true_only = compute_i_scores(model, [batch, batch], [], superficial_alpha=0)
    penalized = compute_i_scores(
        model,
        [batch],
        [batch],
        superficial_alpha=1,
    )
    assert true_only.num_true_batches == 2
    assert true_only.num_mismatch_batches == 0
    assert true_only.scores[LAYER].shape == (16,)
    assert true_only.mean_true_gradients[LAYER].shape == (8, 16)
    assert torch.all(
        penalized.scores[LAYER] <= true_only.scores[LAYER] + 1e-7
    )


def test_compute_i_scores_requires_mismatch_when_penalty_is_positive():
    model, batch = _tiny_llama_and_batch()
    with pytest.raises(ValueError):
        compute_i_scores(model, [batch], [], superficial_alpha=1)
