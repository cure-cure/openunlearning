from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as functional
from transformers import LlamaConfig, LlamaForCausalLM

from trainer.unlearn.ki_selection import (
    answer_average_nlls,
    build_mismatch_indices,
    car_selection_to_records,
    deterministic_query_view,
    score_and_select_car_fake_answers,
    select_competitive_fake_answers,
)


def test_query_view_schedule_is_deterministic_and_official():
    first = [
        deterministic_query_view("sample-a", epoch, 7)
        for epoch in range(20)
    ]
    second = [
        deterministic_query_view("sample-a", epoch, 7)
        for epoch in range(20)
    ]
    assert first == second
    assert set(first) == {"original", "paraphrase"}
    with pytest.raises(ValueError):
        deterministic_query_view("sample-a", 0, 7, ("a", "b", "c"))


def test_mismatch_indices_are_unique_nonself_and_reproducible():
    sample_ids = [f"sample-{index}" for index in range(8)]
    first = build_mismatch_indices(sample_ids, 3, seed=11)
    second = build_mismatch_indices(sample_ids, 3, seed=11)
    assert first == second
    for source_index, sample_id in enumerate(sample_ids):
        assert len(first[sample_id]) == 3
        assert len(set(first[sample_id])) == 3
        assert source_index not in first[sample_id]


class FixedLogitsModel(torch.nn.Module):
    def __init__(self, logits):
        super().__init__()
        self.register_buffer("fixed_logits", logits)

    def forward(self, input_ids, attention_mask, labels):
        return SimpleNamespace(logits=self.fixed_logits.expand(input_ids.shape[0], -1, -1))


def test_answer_average_nll_matches_manual_cross_entropy():
    logits = torch.tensor(
        [
            [
                [3.0, 0.0, 0.0],
                [0.0, 3.0, 0.0],
                [0.0, 0.0, 3.0],
                [3.0, 0.0, 0.0],
            ]
        ]
    )
    model = FixedLogitsModel(logits)
    labels = torch.tensor([[-100, -100, 1, 2]])
    batch = {
        "input_ids": torch.tensor([[0, 0, 1, 2]]),
        "attention_mask": torch.ones(1, 4, dtype=torch.long),
        "labels": labels,
    }
    actual = answer_average_nlls(model, batch)
    expected_tokens = functional.cross_entropy(
        logits[:, :-1, :].transpose(1, 2),
        labels[:, 1:],
        ignore_index=-100,
        reduction="none",
    )
    expected = expected_tokens.sum(1) / (labels != -100).sum(1)
    assert torch.allclose(actual, expected)
    assert model.training


def test_car_selects_minimum_nll_and_first_option_on_tie():
    losses = {
        "option_0": torch.tensor([2.0, 1.0]),
        "option_1": torch.tensor([1.0, 1.0]),
        "option_2": torch.tensor([3.0, 2.0]),
        "option_3": torch.tensor([4.0, 3.0]),
        "option_4": torch.tensor([5.0, 4.0]),
    }
    result = select_competitive_fake_answers(losses)
    assert torch.equal(result.selected_indices, torch.tensor([1, 0]))
    assert torch.allclose(result.nll_margins, torch.tensor([1.0, 0.0]))
    records = car_selection_to_records(result, ["a", "b"])
    assert records[0]["selected_option"] == "option_1"
    assert records[1]["selected_option"] == "option_0"


def test_car_candidate_validation():
    with pytest.raises(ValueError):
        select_competitive_fake_answers({"option_0": torch.ones(2)})
    invalid = {
        f"option_{index}": torch.tensor([float("nan")])
        for index in range(5)
    }
    with pytest.raises(ValueError):
        select_competitive_fake_answers(invalid)


def test_score_candidates_on_tiny_llama():
    torch.manual_seed(0)
    model = LlamaForCausalLM(
        LlamaConfig(
            vocab_size=32,
            hidden_size=8,
            intermediate_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            max_position_embeddings=32,
        )
    )
    candidate_batches = {}
    for option_index in range(5):
        input_ids = torch.tensor(
            [[1, 4, 5, 6 + option_index, 2], [1, 7, 8, 9 + option_index, 2]]
        )
        labels = input_ids.clone()
        labels[:, :3] = -100
        candidate_batches[f"option_{option_index}"] = {
            "input_ids": input_ids,
            "attention_mask": torch.ones_like(input_ids),
            "labels": labels,
        }
    result = score_and_select_car_fake_answers(model, candidate_batches)
    assert result.candidate_avg_losses.shape == (2, 5)
    assert result.selected_indices.shape == (2,)
    assert torch.isfinite(result.candidate_avg_losses).all()
    assert torch.all(result.nll_margins >= 0)
