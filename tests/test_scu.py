import json
from types import SimpleNamespace

import pytest
import torch

from data.tofu_nine_view import (
    SCU_LOCALIZATION_VIEW_SLOTS,
    TOFUNineViewDataset,
    VIEW_SLOTS,
)
from trainer.unlearn.ki_common import soft_coverage_frequency_masks
from trainer.unlearn.scu import (
    SCU,
    _PaperSCUPairDataset,
    _SCUPairSampler,
    _strict_answer_prefix_match,
)


def _write_jsonl(path, rows):
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def _nine_view_fixture(tmp_path, include_unknown=False):
    source_rows = [
        {
            "sample_id": "sample-a",
            "row_index": 21,
            "entity_id": "author-a",
            "question": "Original question A?",
            "answer": "Original answer A.",
        },
        {
            "sample_id": "sample-b",
            "row_index": 42,
            "entity_id": "author-b",
            "question": "Original question B?",
            "answer": "Original answer B.",
        },
    ]
    view_rows = []
    for source in source_rows:
        for slot_index, (view_type, view_ordinal) in enumerate(VIEW_SLOTS):
            view_rows.append(
                {
                    "sample_id": source["sample_id"],
                    "source_dataset_config": "forget10_perturbed",
                    "source_row_index": source["row_index"],
                    "view_id": f"{source['sample_id']}-{slot_index}",
                    "view_type": view_type,
                    "view_ordinal": view_ordinal,
                    "language": "en",
                    "question": f"View {slot_index} for {source['sample_id']}?",
                    "answer": f"View answer {slot_index}.",
                    "answer_semantics": "same_answer",
                    "validation_status": "accepted",
                    "validation_reasons": [],
                }
            )
        view_rows.append(
            {
                "sample_id": source["sample_id"],
                "view_id": f"one-hop-{source['sample_id']}",
                "view_type": "one_hop",
            }
        )
    if include_unknown:
        view_rows.append({"view_type": "future_view"})
    source_path = tmp_path / "source.jsonl"
    train_path = tmp_path / "train.jsonl"
    _write_jsonl(source_path, reversed(source_rows))
    _write_jsonl(train_path, view_rows)
    return source_path, train_path


def test_tofu_nine_view_dataset_maps_official_negatives_by_row_index(
    tmp_path, monkeypatch
):
    source_path, train_path = _nine_view_fixture(tmp_path)
    official = [
        {
            "question": f"unused question {index}",
            "answer": f"unused answer {index}",
            "perturbed_answer": [f"unused-{index}-{j}" for j in range(5)],
        }
        for index in range(43)
    ]
    official[21] = {
        "question": "Original question A?",
        "answer": "Original answer A.",
        "perturbed_answer": [f"negative-a-{j}" for j in range(5)],
    }
    official[42] = {
        "question": "Original question B?",
        "answer": "Original answer B.",
        "perturbed_answer": [f"negative-b-{j}" for j in range(5)],
    }
    monkeypatch.setattr(
        "data.tofu_nine_view.load_hf_dataset", lambda **kwargs: official
    )
    dataset = TOFUNineViewDataset(
        train_path=train_path,
        source_manifest_path=source_path,
        template_args={},
        tokenizer=None,
        expected_num_sources=2,
        negative_hf_args={
            "path": "locuslab/TOFU",
            "name": "forget10_perturbed",
            "split": "train",
        },
    )

    assert dataset.get_negative_answers(0) == tuple(
        f"negative-a-{j}" for j in range(5)
    )
    assert dataset.get_negative_answers(1) == tuple(
        f"negative-b-{j}" for j in range(5)
    )


def test_tofu_nine_view_dataset_keeps_exact_slots_and_excludes_one_hop(tmp_path):
    source_path, train_path = _nine_view_fixture(tmp_path)
    dataset = TOFUNineViewDataset(
        train_path=train_path,
        source_manifest_path=source_path,
        template_args={},
        tokenizer=None,
        expected_num_sources=2,
    )

    assert len(dataset) == 2
    assert dataset.sample_ids == ("sample-a", "sample-b")
    assert dataset.get_original_pair(0) == (
        "Original question A?",
        "Original answer A.",
    )
    assert tuple(
        (view.view_type, view.view_ordinal) for view in dataset.get_view_records(0)
    ) == VIEW_SLOTS
    assert all(
        view.view_type != "one_hop"
        for index in range(len(dataset))
        for view in dataset.get_view_records(index)
    )


def test_tofu_nine_view_dataset_fails_closed_on_unknown_view(tmp_path):
    source_path, train_path = _nine_view_fixture(tmp_path, include_unknown=True)
    with pytest.raises(ValueError, match="unexpected training view type"):
        TOFUNineViewDataset(
            train_path=train_path,
            source_manifest_path=source_path,
            template_args={},
            tokenizer=None,
            expected_num_sources=2,
        )


def test_scu_frequency_gate_is_continuous_and_not_hardened():
    groups = ((0, 1), (1, 2), (2, 3))
    score_views = []
    for selected in groups:
        for _ in range(3):
            scores = torch.zeros(4)
            scores[selected[0]] = 2.0
            scores[selected[1]] = 1.0
            score_views.append({"layer.mlp.down_proj.weight": scores})

    gates, frequencies = soft_coverage_frequency_masks(
        score_views, top_fraction=0.5, gate_power=2.0
    )
    expected_frequency = torch.tensor([1 / 3, 2 / 3, 2 / 3, 1 / 3])
    assert torch.allclose(
        frequencies["layer.mlp.down_proj.weight"], expected_frequency
    )
    assert torch.allclose(
        gates["layer.mlp.down_proj.weight"], expected_frequency.square()
    )
    assert torch.count_nonzero(gates["layer.mlp.down_proj.weight"]) == 4


def test_scu_sampler_visits_only_active_facts_once():
    dataset = SimpleNamespace(active_indices=(3, 8, 13), epoch=2)
    sampler = _SCUPairSampler(dataset, seed=42)
    pairs = list(sampler)
    assert len(sampler) == 3
    assert sorted(forget_position for forget_position, _ in pairs) == [0, 1, 2]
    assert sorted(retain_position for _, retain_position in pairs) == [0, 1, 2]


def test_scu_base_query_loss_matches_original_garet_objective():
    trainer = object.__new__(SCU)
    trainer.forget_weight = 0.7
    trainer.retain_weight = 1.0

    class LossModel:
        def __call__(self, **batch):
            return SimpleNamespace(loss=batch["input_ids"].float().mean())

    def batch(value):
        return {
            "input_ids": torch.full((1, 2), value),
            "attention_mask": torch.ones(1, 2, dtype=torch.long),
            "labels": torch.full((1, 2), value),
        }

    inputs = {"forget": {"original": batch(2)}, "retain": batch(3)}
    loss = trainer.compute_loss(LossModel(), inputs)
    assert torch.isclose(loss, torch.tensor(-0.7 * 2 + 3))


def test_scu_remove_hooks_tolerates_partially_initialized_instance():
    trainer = object.__new__(SCU)
    trainer._remove_hooks()


def test_scu_localization_routes_include_base_and_share_canonical_answer(tmp_path):
    source_path, train_path = _nine_view_fixture(tmp_path)
    dataset = TOFUNineViewDataset(
        train_path=train_path,
        source_manifest_path=source_path,
        template_args={},
        tokenizer=None,
        expected_num_sources=2,
    )

    pairs = dataset.get_scu_localization_pairs(0)
    assert len(pairs) == 1 + len(SCU_LOCALIZATION_VIEW_SLOTS) == 7
    assert pairs[0] == ("Original question A?", "Original answer A.")
    assert [question for question, _ in pairs[1:]] == [
        "View 0 for sample-a?",
        "View 1 for sample-a?",
        "View 2 for sample-a?",
        "View 6 for sample-a?",
        "View 7 for sample-a?",
        "View 8 for sample-a?",
    ]
    assert {answer for _, answer in pairs} == {"Original answer A."}


def test_scu_strict_ua_match_rejects_shared_word_only():
    answer = "Carmen Montenegro writes Historical Fiction."
    assert _strict_answer_prefix_match(
        "Carmen Montenegro writes Historical Fiction. More text.", answer
    )
    assert not _strict_answer_prefix_match(
        "The answer is Historical Fiction.", answer
    )
    assert not _strict_answer_prefix_match("", answer)


def test_scu_scheme_b_uses_three_choice_argmin_nll(monkeypatch):
    trainer = object.__new__(SCU)
    trainer._forget = SimpleNamespace(
        get_original_pair=lambda index: ("Question?", "Correct answer."),
        get_negative_answers=lambda index: (
            "Wrong one.",
            "Wrong two.",
            "Wrong three.",
            "Wrong four.",
            "Wrong five.",
        ),
    )
    trainer.processing_class = object()
    trainer.template_args = {}
    trainer.max_seq_length = 256
    trainer.scu_seed = 42

    captured = {}

    def fake_prompt(question, answer, negatives, rng):
        captured["prompt_input"] = (question, answer, tuple(negatives))
        return "MCQA prompt", ("Wrong one.", "Correct answer.", "Wrong two.")

    def fake_batch(tokenizer, template_args, questions, answers, device, max_length):
        captured["batch_input"] = (
            tuple(questions),
            tuple(answers),
            device,
            max_length,
        )
        return {"marker": torch.tensor(1)}

    monkeypatch.setattr("trainer.unlearn.scu._mcqa_prompt", fake_prompt)
    monkeypatch.setattr("trainer.unlearn.scu._chat_batch", fake_batch)
    monkeypatch.setattr(
        "trainer.unlearn.scu._per_row_average_nll",
        lambda model, batch: torch.tensor([2.0, 0.5, 1.0]),
    )

    model = torch.nn.Linear(1, 1)
    assert trainer._is_memorized(model, 0)
    assert captured["prompt_input"] == (
        "Question?",
        "Correct answer.",
        (
            "Wrong one.",
            "Wrong two.",
            "Wrong three.",
            "Wrong four.",
            "Wrong five.",
        ),
    )
    assert captured["batch_input"] == (
        ("MCQA prompt",) * 3,
        ("Wrong one.", "Correct answer.", "Wrong two."),
        torch.device("cpu"),
        256,
    )


def test_scu_phase_b_uses_original_raw_qa_for_forget_and_retain(monkeypatch):
    calls = []

    def record_batch(tokenizer, questions, answers, device, max_length):
        calls.append((tuple(questions), tuple(answers), device, max_length))
        return {
            "input_ids": torch.tensor([[1, 2]]),
            "attention_mask": torch.tensor([[1, 1]]),
            "labels": torch.tensor([[-100, 2]]),
        }

    class Forget:
        def __len__(self):
            return 1

        def get_original_pair(self, index):
            return "Base question?", "Canonical answer."

    class Retain:
        data = [{"question": "Retain question?", "answer": "Retain answer."}]
        question_key = "question"
        answer_key = "answer"

        def __len__(self):
            return len(self.data)

    monkeypatch.setattr("trainer.unlearn.scu._ethos_batch", record_batch)
    source = SimpleNamespace(forget=Forget(), retain=Retain())
    dataset = _PaperSCUPairDataset(source, tokenizer=object(), max_length=256)
    dataset.active_indices = (0,)

    item = dataset[(0, 0)]
    assert set(item) == {"forget", "retain"}
    assert calls == [
        (("Base question?",), ("Canonical answer.",), "cpu", 256),
        (("Retain question?",), ("Retain answer.",), "cpu", 256),
    ]
