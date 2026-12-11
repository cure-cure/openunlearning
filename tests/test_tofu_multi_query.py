import pytest

from data.tofu_multi_query import TOFUMultiQueryDataset, TOFUMultiQueryRecord


def _record(index):
    return TOFUMultiQueryRecord(
        sample_id=f"forget10_perturbed:{index}:hash-{index}",
        dataset_config="forget10_perturbed",
        row_index=index,
        original_query=f"original question {index}",
        original_answer=f"original answer {index}",
        paraphrased_query=f"paraphrased question {index}",
        paraphrased_answer=f"paraphrased answer {index}",
        negative_answers=tuple(f"negative {index}-{option}" for option in range(5)),
    )


def _dataset(include_negative_answers=False):
    dataset = object.__new__(TOFUMultiQueryDataset)
    dataset._audit_records = (_record(0), _record(1), _record(2))
    dataset.include_negative_answers = include_negative_answers
    dataset.expected_num_negative_answers = 5
    dataset._tokenize = lambda question, answer: {
        "question": question,
        "answer": answer,
    }
    return dataset


def test_query_views_preserve_official_query_answer_mapping():
    dataset = _dataset()
    assert dataset.get_query_view(0, "original") == {
        "question": "original question 0",
        "answer": "original answer 0",
    }
    assert dataset.get_query_view(0, "paraphrase") == {
        "question": "paraphrased question 0",
        "answer": "paraphrased answer 0",
    }


def test_mismatch_replaces_question_but_preserves_source_answer_surface():
    dataset = _dataset()
    assert dataset.get_mismatch_view(0, 1, "original") == {
        "question": "original question 1",
        "answer": "original answer 0",
    }
    assert dataset.get_mismatch_view(0, 1, "paraphrase") == {
        "question": "paraphrased question 1",
        "answer": "paraphrased answer 0",
    }
    with pytest.raises(ValueError):
        dataset.get_mismatch_view(0, 0, "original")


def test_shared_fake_answer_is_identical_across_query_views():
    dataset = _dataset()
    views = dataset.get_shared_fake_views(0, 3)
    assert views["original"] == {
        "question": "original question 0",
        "answer": "negative 0-3",
    }
    assert views["paraphrase"] == {
        "question": "paraphrased question 0",
        "answer": "negative 0-3",
    }


def test_invalid_view_option_and_indices_fail():
    dataset = _dataset()
    with pytest.raises(ValueError):
        dataset.get_query_view(0, "third-query")
    with pytest.raises(IndexError):
        dataset.get_negative_view(0, 5)
    with pytest.raises(IndexError):
        dataset.get_query_view(3, "original")
    with pytest.raises(TypeError):
        dataset.get_query_view(True, "original")


def test_getitem_default_and_negative_shapes_are_unchanged():
    dataset = _dataset()
    item = dataset[0]
    assert set(item) == {"original", "paraphrase"}

    dataset = _dataset(include_negative_answers=True)
    item = dataset[0]
    assert set(item) == {
        "original",
        "paraphrase",
        "negative_answers",
        "negative_answers_para",
    }
    assert list(item["negative_answers"]) == [
        "option_0",
        "option_1",
        "option_2",
        "option_3",
        "option_4",
    ]
    assert list(item["negative_answers_para"]) == [
        "option_0",
        "option_1",
        "option_2",
        "option_3",
        "option_4",
    ]
    assert item["negative_answers"]["option_0"] == {
        "question": "original question 0",
        "answer": "negative 0-0",
    }
    assert item["negative_answers_para"]["option_0"] == {
        "question": "paraphrased question 0",
        "answer": "negative 0-0",
    }
