from types import SimpleNamespace

import torch
from torch.utils.data import DataLoader

from trainer.unlearn.car import (
    EthosCARTrainDataset,
    EthosEpochShuffleSampler,
    _inputs,
)
from trainer.unlearn.ki_ethos import tokenize_ethos_pair


def test_car_inputs_strips_metadata():
    x = {
        "input_ids": torch.ones(1, 2),
        "attention_mask": torch.ones(1, 2),
        "labels": torch.ones(1, 2),
        "extra": 1,
    }
    assert set(_inputs(x)) == {"input_ids", "attention_mask", "labels"}


class TinyForget:
    expected_num_negative_answers = 5

    def __len__(self):
        return 2

    def get_audit_record(self, index):
        return SimpleNamespace(
            original_query=f"original-{index}",
            original_answer=f"true-{index}",
            paraphrased_query=f"paraphrase-{index}",
            paraphrased_answer=f"para-true-{index}",
            negative_answers=tuple(f"fake-{index}-{j}" for j in range(5)),
        )


class TinyRetain:
    question_key = "question"
    answer_key = "answer"

    def __init__(self):
        self.data = [
            {"question": f"retain-q-{index}", "answer": f"retain-a-{index}"}
            for index in range(3)
        ]

    def __len__(self):
        return len(self.data)


class TinyTokenizer:
    pad_token_id = 0
    eos_token_id = 2

    def __call__(self, text, **kwargs):
        return {"input_ids": [1] + [3 + (ord(char) % 17) for char in text]}


def build_dataset():
    return EthosCARTrainDataset(
        TinyForget(), TinyRetain(), [4, 2], TinyTokenizer(), max_length=256
    )


def test_ethos_car_dataset_flattens_views_and_cycles_retain_by_position():
    dataset = build_dataset()
    assert len(dataset) == 4
    first = dataset[(1, 3)]
    assert set(first) == {"forget", "true", "retain"}
    assert all(
        set(value) == {"input_ids", "labels", "attention_mask"}
        for value in first.values()
    )
    last = dataset[(3, 2)]
    assert last["forget"]["input_ids"].numel() > 0
    assert last["retain"]["input_ids"].numel() > 0


def test_ethos_sampler_is_reproducible_and_tracks_shuffled_positions():
    source = list(range(8))
    first_sampler = EthosEpochShuffleSampler(source, seed=42)
    second_sampler = EthosEpochShuffleSampler(source, seed=42)
    first_epoch = list(first_sampler)
    second_epoch = list(first_sampler)
    assert first_epoch == list(second_sampler)
    assert first_epoch != second_epoch
    assert sorted(index for index, _ in first_epoch) == source
    assert [position for _, position in first_epoch] == source


def test_ethos_sampler_tuple_indices_work_in_dataloader():
    dataset = build_dataset()
    sampler = EthosEpochShuffleSampler(dataset, seed=7)
    batches = list(
        DataLoader(dataset, batch_size=2, sampler=sampler, collate_fn=lambda x: x)
    )
    flattened = [item for batch in batches for item in batch]
    assert len(flattened) == len(dataset)
    expected = [
        tokenize_ethos_pair(
            TinyTokenizer(),
            f"retain-q-{index % 3}",
            f"retain-a-{index % 3}",
            256,
        )["input_ids"].tolist()
        for index in range(4)
    ]
    assert [item["retain"]["input_ids"].tolist() for item in flattened] == expected
