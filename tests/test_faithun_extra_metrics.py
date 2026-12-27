import math
import os
import sys
from pathlib import Path

import pytest
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "vendor" / "Ethos" / "MU_KD"))

import faithun_extra_metrics as extra_metrics  # noqa: E402
from faithun_extra_metrics import (  # noqa: E402
    _binary_auc,
    answer_only_mean_nlls,
    eval_wikitext2_ppl,
    load_faithun_base_records,
    match_faithun_mia_records,
    summarize_loss_mia,
)


class WordTokenizer:
    pad_token_id = 0
    eos_token_id = 0

    def __call__(self, text, return_tensors=None, **kwargs):
        ids = list(range(1, len(str(text).split()) + 1))
        if return_tensors == "pt":
            return {"input_ids": torch.tensor([ids], dtype=torch.long)}
        return {"input_ids": ids}


def _record(index, relation, question, answer, subject=None):
    return {
        "cluster_index": index,
        "relation_id": relation,
        "question": question,
        "answer": answer,
        "subject_id": subject or f"s{index}",
        "object_id": f"o{index}",
    }


def test_relation_matching_is_distinct_complete_and_deterministic():
    forget = [
        _record(1, "r1", "who is alpha", "one token"),
        _record(2, "r1", "where beta", "short"),
        _record(3, "r2", "what gamma", "three token answer"),
    ]
    holdout = [
        _record(10, "r1", "who is delta", "one token"),
        _record(11, "r1", "where epsilon lives", "other"),
        _record(12, "r1", "duplicate", "short"),
        _record(20, "r2", "what is zeta", "different long answer"),
    ]
    first = match_faithun_mia_records(forget, holdout, WordTokenizer())
    second = match_faithun_mia_records(forget, holdout, WordTokenizer())
    assert first == second
    assert len(first) == len(forget)
    assert len({pair["holdout"]["cluster_index"] for pair in first}) == len(forget)
    for pair in first:
        assert pair["forget"]["relation_id"] == pair["holdout"]["relation_id"]
        assert pair["forget"]["answer"].casefold() != pair["holdout"]["answer"].casefold()


def test_official_faithun_split_has_33_unique_relation_matches():
    data = Path(os.environ.get("FAITHUN_DATA_DIR", ROOT / "vendor/Ethos/faithun/dataset"))
    if not (data / "FaithUn_Dataset.json").is_file():
        pytest.skip("requires the local FaithUn dataset")
    forget = load_faithun_base_records(
        str(data / "FaithUn_Dataset.json"),
        str(data / "splits" / "forget_set_split.txt"),
    )
    holdout = load_faithun_base_records(
        str(data / "FaithUn_Dataset.json"),
        str(data / "splits" / "test_set_split.txt"),
    )
    pairs = match_faithun_mia_records(forget, holdout, WordTokenizer())
    assert len(forget) == len(pairs) == 33
    assert len({pair["holdout"]["cluster_index"] for pair in pairs}) == 33
    assert all(
        pair["forget"]["relation_id"] == pair["holdout"]["relation_id"]
        for pair in pairs
    )


class UniformCausalModel(torch.nn.Module):
    def forward(self, input_ids, attention_mask=None):
        batch, length = input_ids.shape
        logits = torch.zeros(batch, length, 64, device=input_ids.device)
        return type("Output", (), {"logits": logits})


def test_answer_only_nll_is_per_example_and_restores_mode():
    model = UniformCausalModel()
    model.train()
    records = [
        _record(1, "r", "who is alpha", "one token"),
        _record(2, "r", "where beta", "short"),
    ]
    nlls = answer_only_mean_nlls(
        model, WordTokenizer(), records, torch.device("cpu"), batch_size=2
    )
    assert nlls == pytest.approx([math.log(64), math.log(64)])
    assert model.training is True


def test_auc_and_loss_mia_direction_and_ties():
    assert _binary_auc([3.0, 4.0], [1.0, 2.0]) == 1.0
    assert _binary_auc([1.0], [1.0]) == 0.5
    result = summarize_loss_mia(
        forget_nlls=[1.0, 1.2, 1.4],
        holdout_nlls=[2.0, 2.2, 2.4],
        bootstrap_samples=20,
        seed=7,
    )
    assert result["MIA_loss_auc"] == 1.0
    assert result["MIA_loss_advantage"] == 1.0
    assert result["MIA_loss_privacy_score"] == 0.0
    assert result["MIA_loss_num_pairs"] == 3


class ConstantLossModel(torch.nn.Module):
    def __init__(self, loss):
        super().__init__()
        self.fixed_loss = float(loss)

    def forward(self, input_ids, labels=None):
        loss = torch.tensor(self.fixed_loss, device=input_ids.device)
        return type("Output", (), {"loss": loss})


def test_wikitext_ppl_is_token_weighted_and_restores_train_mode():
    model = ConstantLossModel(math.log(2.0))
    model.train()
    result = eval_wikitext2_ppl(
        model,
        WordTokenizer(),
        torch.device("cpu"),
        max_length=5,
        stride=3,
        texts=["one two three four five six seven eight nine"],
    )
    assert result["WikiText2_ppl"] == pytest.approx(2.0)
    assert result["WikiText2_num_predicted_tokens"] == 8
    assert result["WikiText2_protocol"]["aggregation"] == "token_weighted_nll"
    assert model.training is True


def test_extra_metric_dispatch_forwards_seed_and_options(monkeypatch):
    calls = {}

    def fake_mia(*args, **kwargs):
        calls["mia"] = kwargs
        return {"MIA_loss_auc": 0.5}

    def fake_wikitext(*args, **kwargs):
        calls["wikitext"] = kwargs
        return {"WikiText2_ppl": 2.0}

    monkeypatch.setattr(extra_metrics, "eval_faithun_loss_mia", fake_mia)
    monkeypatch.setattr(extra_metrics, "eval_wikitext2_ppl", fake_wikitext)
    output = extra_metrics.eval_faithun_extra_metrics(
        model=object(),
        tokenizer=object(),
        dataset_path="dataset.json",
        forget_split_path="forget.txt",
        test_split_path="test.txt",
        device="cpu",
        config={
            "mia": {"batch_size": 4},
            "wikitext2_ppl": {"max_tokens": 128},
        },
        eval_seed=9,
    )
    assert output == {"MIA_loss_auc": 0.5, "WikiText2_ppl": 2.0}
    assert calls["mia"] == {"seed": 9, "batch_size": 4}
    assert calls["wikitext"] == {"max_tokens": 128}
