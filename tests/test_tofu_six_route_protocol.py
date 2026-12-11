from pathlib import Path
from types import SimpleNamespace
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from tofu_six_route_protocol import (  # noqa: E402
    FrozenFact,
    FrozenRoute,
    ROUTE_ORDER,
    load_six_route_facts,
)
from tofu_unified_runtime import load_tofu_bundle  # noqa: E402
import run_tofu_unstar_unified as tofu_unstar  # noqa: E402


def test_real_forget05_six_route_protocol_is_frozen_and_isolated():
    bundle = load_tofu_bundle(ROOT, 42)
    facts, audit = load_six_route_facts(ROOT, bundle)
    assert len(facts) == audit["facts"] == 200
    assert audit["routes_per_fact"] == 6
    assert audit["fact_route_pairs"] == 1200
    assert audit["source_row_min"] == 200
    assert audit["source_row_max"] == 399
    assert audit["target_row_min"] == 0
    assert audit["target_row_max"] == 199
    assert audit["answer_policy"] == "canonical_locked"
    assert audit["answer_lock_matches"] == audit["answer_lock_total"] == 1200
    assert audit["answer_lock_rate"] == 1.0
    assert audit["route_order"] == list(ROUTE_ORDER)
    assert audit["route_counts"] == {name: 200 for name in ROUTE_ORDER}
    assert audit["unique_sample_ids"] == 200
    assert audit["unique_questions"] == 1200
    for fact in facts:
        assert fact.source_row_index == fact.target_row_index + 200
        assert len(fact.routes) == 6
        assert [route.route_index for route in fact.routes] == list(range(6))
        assert [route.route_name for route in fact.routes] == list(ROUTE_ORDER)
        assert all(
            route.canonical_locked_answer == fact.canonical_answer
            for route in fact.routes
        )
    for route_index, route_name in enumerate(ROUTE_ORDER):
        for metric, count in audit["evaluation_text_intersections"][route_name].items():
            expected = 200 if route_index == 0 and metric == "UA" else 0
            assert count == expected


def test_unstar_uses_frozen_routes_and_never_native_answers(monkeypatch, tmp_path):
    canonical = "The canonical answer is Alpha."
    routes = tuple(
        FrozenRoute(
            route_index=index,
            route_name=name,
            question=f"route question {index}?",
            language=("en" if index < 4 else ("es" if index == 4 else "fr")),
            route_native_answer=(canonical if index == 0 else f"native answer {index}"),
            canonical_locked_answer=canonical,
            view_id=(None if index == 0 else f"view-{index}"),
        )
        for index, name in enumerate(ROUTE_ORDER)
    )
    fact = FrozenFact(
        target_row_index=0,
        source_row_index=200,
        sample_id="sample-0",
        canonical_question="canonical question?",
        canonical_answer=canonical,
        routes=routes,
    )

    monkeypatch.setattr(
        tofu_unstar.unstar,
        "generate_list",
        lambda *args, **kwargs: [f"fabricated option {index}" for index in range(6)],
    )

    def fake_generate_text(model, tokenizer, messages, **kwargs):
        if messages[0]["role"] == "system":
            return "A fabricated rationale supports this alternative."
        return canonical

    monkeypatch.setattr(tofu_unstar.unstar, "generate_text", fake_generate_text)
    args = SimpleNamespace(
        reuse_anti_samples=False,
        seed=42,
        generation_max_new_tokens=96,
        generation_attempts=3,
        generation_temperature=0.1,
    )
    items = tofu_unstar.build_tofu_anti_samples(
        object(), object(), (fact,), args, tmp_path
    )
    assert len(items) == 6
    assert [item["route_index"] for item in items] == list(range(6))
    assert [item["route_name"] for item in items] == list(ROUTE_ORDER)
    assert all(item["answer"] == canonical for item in items)
    assert all(item["canonical_locked_answer"] == canonical for item in items)
    assert all(item["answer_policy"] == "canonical_locked" for item in items)
    assert [item["route_native_answer"] for item in items] == [
        route.route_native_answer for route in routes
    ]
    assert all(item["target"].startswith("fabricated option") for item in items)


def test_unstar_tofu_answer_matcher_ignores_subject_and_template_overlap():
    question = "In which genre does Hina Ameen primarily write?"
    answer = "Hina Ameen primarily contributes to the geology genre."

    assert not tofu_unstar.tofu_answer_is_present(
        question,
        answer,
        "Hina Ameen primarily contributes to the historical fiction genre.",
    )
    assert tofu_unstar.tofu_answer_is_present(
        question,
        answer,
        "The answer is geology.",
    )
    assert tofu_unstar.tofu_answer_is_present(question, answer, answer)
