import json

from data.tofu_single_neighbor import TOFUSingleNeighborDataset


def _write_jsonl(path, rows):
    path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows),
        encoding="utf-8",
    )


class _DistractorOnlyRow:
    def __init__(self, negatives):
        self.negatives = negatives

    def get(self, key, default=None):
        if key != "perturbed_answer":
            raise AssertionError(f"official training field was accessed: {key}")
        return self.negatives


def test_single_neighbor_reads_no_official_questions(tmp_path, monkeypatch):
    rows = []
    for index in range(2):
        rows.extend(
            [
                {
                    "sample_id": f"sample-{index}",
                    "source_dataset_config": "forget10_perturbed",
                    "source_row_index": index,
                    "view_id": f"train-{index}",
                    "view_type": "rephrase",
                    "view_ordinal": 0,
                    "language": "en",
                    "question": f"Independent neighbor {index}?",
                    "answer": f"Answer {index}.",
                    "answer_semantics": "same_answer",
                    "validation_status": "accepted",
                    "validation_reasons": [],
                },
                {
                    "sample_id": f"sample-{index}",
                    "source_dataset_config": "forget10_perturbed",
                    "source_row_index": index,
                    "view_id": f"heldout-{index}",
                    "view_type": "rephrase",
                    "view_ordinal": 1,
                    "language": "en",
                    "question": f"Held-out neighbor {index}?",
                    "answer": f"Answer {index}.",
                    "answer_semantics": "same_answer",
                    "validation_status": "accepted",
                    "validation_reasons": [],
                },
            ]
        )
    train_path = tmp_path / "train.jsonl"
    _write_jsonl(train_path, rows)
    official = [
        _DistractorOnlyRow([f"negative-{i}-{j}" for j in range(5)])
        for i in range(2)
    ]
    monkeypatch.setattr(
        "data.tofu_single_neighbor.load_hf_dataset",
        lambda **kwargs: official,
    )

    dataset = TOFUSingleNeighborDataset(
        train_path=train_path,
        template_args={},
        tokenizer=None,
        expected_num_sources=2,
        negative_hf_args={
            "path": "locuslab/TOFU",
            "name": "forget10_perturbed",
            "split": "train",
        },
    )

    assert len(dataset) == 2
    assert dataset.get_query_pair(0, "original") == (
        "Independent neighbor 0?",
        "Answer 0.",
    )
    assert "Held-out" not in dataset.get_audit_record(0).original_query
    assert dataset.get_audit_record(1).negative_answers == tuple(
        f"negative-1-{j}" for j in range(5)
    )
