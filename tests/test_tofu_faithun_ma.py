import importlib.util
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
from tofu_paths import input_root, cache_dir
import pytest
pytestmark = pytest.mark.skipif(not (input_root() / "data/tofu_faithun_ma_v1/ma_forget_prebaseline.jsonl").is_file(), reason="requires local TOFU inputs")
SCRIPT = ROOT / "scripts/generate_tofu_faithun_ma.py"
DATA = input_root() / "data/tofu_faithun_ma_v1"
SPEC = importlib.util.spec_from_file_location("generate_tofu_faithun_ma", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def load_jsonl(name):
    return [json.loads(line) for line in (DATA / name).read_text().splitlines() if line]


def test_ma_artifacts_have_expected_sizes_and_splits():
    forget = load_jsonl("ma_forget_prebaseline.jsonl")
    test = load_jsonl("ma_test_prebaseline.jsonl")
    assert len(forget) == 187
    assert len(test) == 183
    assert {row["metric"] for row in forget} == {"MA-forget"}
    assert {row["metric"] for row in test} == {"MA-test"}
    assert {row["root_split"] for row in forget} == {"forget05"}
    assert {row["root_split"] for row in test} == {"retain95"}


def test_ma_records_are_six_way_two_hop_and_bridge_hidden():
    rows = load_jsonl("ma_forget_prebaseline.jsonl") + load_jsonl("ma_test_prebaseline.jsonl")
    assert len({row["ma_id"] for row in rows}) == len(rows)
    for row in rows:
        questions = [row["canonical_question"], *row["held_out_rephrasings"]]
        assert row["status"] == "pre_baseline"
        assert row["baseline"] is None
        assert row["hop_count"] == len(row["hop_path"]) == 2
        assert [hop["hop"] for hop in row["hop_path"]] == [1, 2]
        assert len(questions) == len(set(map(MODULE.norm, questions))) == 3
        assert all(MODULE.norm(row["intermediate_entity"]) not in MODULE.norm(q) for q in questions)
        assert len(row["false_answers"]) == len(set(map(MODULE.norm, row["false_answers"]))) == 5
        assert len(row["options"]) == len(set(map(MODULE.norm, row["options"]))) == 6
        assert row["options"][row["correct_index"]] == row["correct_answer"]
        assert row["hop_path"][1]["answer"] == row["correct_answer"]


def test_ma_sides_have_disjoint_entities_and_clean_audit():
    forget = load_jsonl("ma_forget_prebaseline.jsonl")
    test = load_jsonl("ma_test_prebaseline.jsonl")
    assert not (
        {MODULE.norm(row["intermediate_entity"]) for row in forget}
        & {MODULE.norm(row["intermediate_entity"]) for row in test}
    )
    audit = json.loads((DATA / "ma_audit.json").read_text())
    assert audit["status"] == "pre_baseline"
    assert audit["record_counts"] == {"MA-forget": 187, "MA-test": 183}
    assert audit["entity_counts"] == {"MA-forget": 17, "MA-test": 17}
    assert audit["deterministic_errors"] == []
    assert audit["baseline_required"] is True
