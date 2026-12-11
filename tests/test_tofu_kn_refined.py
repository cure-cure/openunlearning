from pathlib import Path
from types import SimpleNamespace

import torch

from scripts.run_tofu_kn_refined_unified import (
    ROUTE_SLOTS,
    integrated_gradients_microbatched,
    load_tofu_kn_routes,
    refine_attributions,
    should_full_evaluate,
)
from scripts.tofu_unified_runtime import load_tofu_bundle


ROOT = Path(__file__).resolve().parents[1]


def test_tofu_kn_routes_are_forget05_answer_aligned_and_eval_disjoint():
    bundle = load_tofu_bundle(ROOT, seed=42)
    facts, audit = load_tofu_kn_routes(
        bundle,
        ROOT / "data/tofu_query_expansion/formal_200_v1/source_manifest.jsonl",
        ROOT / "data/tofu_query_expansion/formal_200_v1/train.jsonl",
    )
    assert len(facts) == 200
    assert audit["routes_per_fact"] == len(ROUTE_SLOTS) == 7
    assert audit["total_routes"] == 1400
    assert all(value == 0 for value in audit["evaluation_overlap_counts"].values())
    for index, fact in enumerate(facts):
        assert fact["source_row_index"] == index + 200
        assert (fact["question"], fact["answer"]) == bundle.forget_qa[index]
        assert len(fact["routes"]) == 7
        assert {route["answer"] for route in fact["routes"]} == {fact["answer"]}


def test_refinement_uses_strict_cross_route_fraction():
    fact = {
        "fact_index": 0,
        "source_row_index": 200,
        "sample_id": "fact-0",
        "question": "q",
        "answer": "a",
    }
    routes = []
    for route_index in range(7):
        selected = []
        if route_index < 5:
            selected.append(
                {"module": "layer.0.down_proj", "neuron": 1, "score": 1.0}
            )
        if route_index < 4:
            selected.append(
                {"module": "layer.1.down_proj", "neuron": 2, "score": 0.5}
            )
        routes.append({"route_index": route_index, "selected": selected})
    raw = [{"routes": routes}]

    refined, counts, average = refine_attributions([fact], raw, threshold=0.70)
    assert counts == [1]
    assert average == 1.0
    assert refined[0]["selected"][0]["route_frequency"] == 5

    refined, counts, _ = refine_attributions([fact], raw, threshold=4 / 7)
    assert counts == [1]
    assert refined[0]["selected"][0]["neuron"] == 1


def test_refinement_can_use_paper_aligned_english_route_subset():
    fact = {
        "fact_index": 0,
        "source_row_index": 200,
        "sample_id": "fact-0",
        "question": "q",
        "answer": "a",
    }
    routes = []
    for route_index in range(7):
        selected = []
        if route_index < 4 or route_index >= 5:
            selected.append(
                {"module": "layer.0.down_proj", "neuron": 1, "score": 1.0}
            )
        routes.append({"route_index": route_index, "selected": selected})

    refined, counts, average = refine_attributions(
        [fact],
        [{"routes": routes}],
        threshold=0.70,
        route_indices=(0, 1, 2, 3, 4),
    )
    assert counts == [1]
    assert average == 1.0
    assert refined[0]["selected"][0]["route_frequency"] == 4
    assert refined[0]["selected"][0]["route_fraction"] == 0.8


def test_full_evaluation_schedule_is_gated_periodic_and_terminal():
    assert not should_full_evaluate(
        round_index=3, full_gate_active=False, full_eval_every=2, terminal=False
    )
    assert not should_full_evaluate(
        round_index=3, full_gate_active=True, full_eval_every=2, terminal=False
    )
    assert should_full_evaluate(
        round_index=4, full_gate_active=True, full_eval_every=2, terminal=False
    )
    assert should_full_evaluate(
        round_index=5, full_gate_active=False, full_eval_every=2, terminal=True
    )


class _TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = torch.nn.Embedding(11, 4)
        self.projection = torch.nn.Linear(4, 4, bias=False)
        self.lm_head = torch.nn.Linear(4, 11, bias=False)

    def forward(self, input_ids, attention_mask=None, use_cache=False):
        hidden = self.embedding(input_ids)
        hidden = torch.tanh(self.projection(hidden))
        return SimpleNamespace(logits=self.lm_head(hidden))


def test_microbatched_ig_matches_single_batch_path():
    torch.manual_seed(7)
    model = _TinyModel()
    input_ids = torch.tensor([[1, 2, 3, 4]])
    labels = torch.tensor([[-100, -100, 3, 4]])
    example = {
        "input_ids": input_ids,
        "attention_mask": torch.ones_like(input_ids),
        "labels": labels,
        "target_position": 1,
    }
    with torch.no_grad():
        activation = model.embedding(input_ids)[0, 1].clone()

    full = integrated_gradients_microbatched(
        model,
        model.projection,
        activation,
        example,
        steps=6,
        batch_size=6,
    )
    chunked = integrated_gradients_microbatched(
        model,
        model.projection,
        activation,
        example,
        steps=6,
        batch_size=2,
    )
    torch.testing.assert_close(chunked, full, rtol=1e-5, atol=1e-6)
