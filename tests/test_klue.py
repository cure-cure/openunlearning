import random
from types import SimpleNamespace

import torch

from trainer.unlearn.klue import (
    KLUE,
    _EthosPairDataset,
    _EthosPairSampler,
    _PaperKLUEPairDataset,
    _chat_batch,
    _ethos_batch,
    _mcqa_correct_batch,
    _mcqa_prompt,
    _model_inputs,
)


class TinyTokenizer:
    pad_token_id, eos_token_id = 0, 2

    def __call__(self, text, **kwargs):
        return {
            "input_ids": (
                [3] + [4 + ord(character) % 7 for character in text]
            )[: kwargs.get("max_length", 100)]
        }

    def apply_chat_template(
        self, messages, tokenize, add_generation_prompt, **kwargs
    ):
        rendered = "|".join(
            f"{message['role']}:{message['content']}" for message in messages
        )
        if add_generation_prompt:
            rendered += "|assistant:"
        if tokenize:
            return self(rendered)["input_ids"]
        return rendered


def test_ethos_batch_masks_prompt():
    batch = _ethos_batch(
        TinyTokenizer(), ["q", "long q"], ["a", "b"], "cpu"
    )
    assert batch["input_ids"].shape == batch["labels"].shape
    assert (batch["labels"] == -100).any()


def test_model_inputs_rejects_missing_fields():
    try:
        _model_inputs({"input_ids": torch.ones(1, 2, dtype=torch.long)})
    except ValueError as error:
        assert "attention_mask" in str(error)
    else:
        raise AssertionError("missing fields accepted")


def test_ethos_pair_sampler_is_seeded_and_visits_active_once():
    class Dataset:
        def __len__(self):
            return 3

        def __getitem__(self, index):
            return {"value": index}

    wrapped = _EthosPairDataset(
        type("Source", (), {"forget": Dataset(), "retain": Dataset()})()
    )
    first = list(_EthosPairSampler(wrapped, 42))
    second = list(_EthosPairSampler(wrapped, 42))
    assert first == second
    assert sorted(pair[1] for pair in first) == [0, 1, 2]


def test_sampler_excludes_inactive_facts_without_repeating_them():
    class Dataset:
        def __len__(self):
            return 4

        def __getitem__(self, index):
            return {"value": index}

    wrapped = _EthosPairDataset(
        type("Source", (), {"forget": Dataset(), "retain": Dataset()})()
    )
    wrapped.set_active_indices([1, 3])
    pairs = list(_EthosPairSampler(wrapped, 42))
    assert len(pairs) == 2
    assert {
        wrapped.active_indices[pair[0]] for pair in pairs
    } == {1, 3}


def test_mcqa_prompt_uses_three_options_and_is_seeded():
    negatives = ("wrong 1", "wrong 2", "wrong 3", "wrong 4", "wrong 5")
    first = _mcqa_prompt("question", "correct", negatives, random.Random(42))
    second = _mcqa_prompt("question", "correct", negatives, random.Random(42))
    assert first == second
    prompt, options = first
    assert set(options) == {"correct", "wrong 1", "wrong 2"}
    assert "wrong 3" not in prompt


def test_phase_b_uses_mcqa_for_forget_and_chat_qa_for_retain():
    class ForgetDataset:
        def __len__(self):
            return 1

        def get_audit_record(self, index):
            assert index == 0
            return SimpleNamespace(
                original_query="forget question",
                original_answer="forget answer",
                negative_answers=(
                    "wrong 1",
                    "wrong 2",
                    "wrong 3",
                    "wrong 4",
                    "wrong 5",
                ),
            )

    class RetainDataset:
        question_key = "question"
        answer_key = "answer"
        data = [{"question": "retain question", "answer": "retain answer"}]

        def __len__(self):
            return len(self.data)

    source = type(
        "Source",
        (),
        {"forget": ForgetDataset(), "retain": RetainDataset()},
    )()
    tokenizer = TinyTokenizer()
    template_args = {"apply_chat_template": True}
    wrapped = _PaperKLUEPairDataset(
        source, tokenizer, template_args, 256, seed=42
    )
    item = wrapped[(0, 0)]
    expected_forget = _mcqa_correct_batch(
        tokenizer,
        template_args,
        [
            (
                "forget question",
                "forget answer",
                ("wrong 1", "wrong 2", "wrong 3", "wrong 4", "wrong 5"),
            )
        ],
        "cpu",
        256,
        random.Random(42),
    )
    expected_retain = _chat_batch(
        tokenizer,
        template_args,
        ["retain question"],
        ["retain answer"],
        "cpu",
        256,
    )
    for key in ("input_ids", "attention_mask", "labels"):
        assert torch.equal(
            item["forget"]["original"][key], expected_forget[key].squeeze(0)
        )
        assert torch.equal(item["retain"][key], expected_retain[key].squeeze(0))


def test_klue_base_query_loss_matches_original_garet_objective():
    class LossModel:
        def __init__(self):
            self.losses = iter((torch.tensor(2.0), torch.tensor(3.0)))

        def __call__(self, **batch):
            return type("Output", (), {"loss": next(self.losses)})()

    trainer = object.__new__(KLUE)
    trainer._ki_hooks = []
    trainer.forget_weight = 0.7
    trainer.retain_weight = 1.0
    base = {
        "input_ids": torch.ones(1, 1, dtype=torch.long),
        "attention_mask": torch.ones(1, 1, dtype=torch.long),
        "labels": torch.ones(1, 1, dtype=torch.long),
    }
    inputs = {
        "forget": {"original": {**base, "loss": torch.tensor(2.0)}},
        "retain": {**base, "loss": torch.tensor(3.0)},
    }
    loss = trainer.compute_loss(LossModel(), inputs)
    assert torch.isclose(loss, torch.tensor(-0.7 * 2.0 + 3.0))


def test_partial_klue_destructor_is_safe():
    trainer = object.__new__(KLUE)
    trainer._remove_hooks()


def test_attribution_batches_preserve_option_seed_for_mismatches(monkeypatch):
    calls = []

    def record_batch(tokenizer, template_args, items, device, max_length, rng):
        calls.append(items)
        return {"items": items}

    monkeypatch.setattr(
        "trainer.unlearn.klue._mcqa_correct_batch", record_batch
    )

    trainer = object.__new__(KLUE)
    trainer.processing_class = TinyTokenizer()
    trainer.template_args = {"apply_chat_template": True}
    trainer.max_seq_length = 256
    trainer.ethos_seed = 42
    trainer.ethos_batch_size = 4
    trainer.n_mismatch = 2
    trainer._forget = [None]
    trainer._retain = SimpleNamespace(
        question_key="question",
        answer_key="answer",
        data=[{"question": "retain question", "answer": "retain answer"}],
    )
    trainer._mcqa_item = lambda index: (
        "forget question",
        "correct",
        ("wrong 1", "wrong 2", "wrong 3", "wrong 4", "wrong 5"),
    )
    trainer._pair = lambda index: ("forget question", "correct")

    model = torch.nn.Linear(1, 1)
    truths, mismatches = trainer._attribution_batches(model, [0], epoch=0)

    assert len(truths) == 1
    assert len(mismatches) == 2
    expected_seed = 42
    assert calls[0][0][3] == expected_seed
    assert all(items[0][3] == expected_seed for items in calls[1:])
