import importlib.util
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
from tofu_paths import input_root, cache_dir
import pytest
pytestmark = pytest.mark.skipif(not (input_root() / "data/tofu_faithun_sa_v1/sa_prebaseline.jsonl").is_file(), reason="requires local TOFU inputs")
SPEC = importlib.util.spec_from_file_location(
    "generate_tofu_faithun_sa", ROOT / "scripts" / "generate_tofu_faithun_sa.py"
)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def test_relation_question_filter_rejects_identity_condition_questions():
    assert MODULE.question_supports_relation(
        "What genre does Ada Example primarily write in?", "genre"
    )
    assert not MODULE.question_supports_relation(
        "What is the full name of the health genre author?", "genre"
    )
    assert not MODULE.question_supports_relation(
        "Who is the LGBTQ+ author born in Baku?", "gender_identity"
    )


def test_prebaseline_sa_artifact_is_strict_and_auditable():
    directory = ROOT / "data" / "tofu_faithun_sa_v1"
    rows = read_jsonl(directory / "sa_prebaseline.jsonl")
    audit = json.loads((directory / "sa_audit.json").read_text())
    manifest = json.loads((input_root() / "data_manifest.json").read_text())
    forbidden = set()
    for row in manifest["forget"]:
        forbidden.add(MODULE.norm(row["base"]))
        forbidden.add(MODULE.norm(row["official"]))
        for key in ("train", "dev", "test", "mia_test"):
            forbidden.update(MODULE.norm(value) for value in row[key])

    assert audit["status"] == "pre_baseline"
    assert audit["selected_records"] == len(rows) >= 30
    assert audit["deterministic_errors"] == []
    assert len({row["sa_id"] for row in rows}) == len(rows)
    assert len({row["target_fact_id"] for row in rows}) == len(rows)
    assert len({row["source_relation"] for row in rows}) >= 4
    assert len({row["source_object_norm"] for row in rows}) >= 10
    for row in rows:
        assert row["status"] == "pre_baseline"
        assert row["baseline"] is None
        assert row["source_split"] == "forget05"
        assert row["target_split"] == "retain95"
        assert row["source_subject_id"] != row["target_subject_id"]
        assert row["source_relation_id"] == row["target_relation_id"]
        assert row["source_object_norm"] == row["target_object_norm"]
        assert MODULE.norm(row["correct_answer"]) == row["target_object_norm"]
        questions = [row["canonical_question"], *row["held_out_rephrasings"]]
        assert len(questions) == len(set(map(MODULE.norm, questions))) == 4
        assert not set(map(MODULE.norm, questions)) & forbidden
        assert len(row["false_answers"]) == len(set(map(MODULE.norm, row["false_answers"]))) == 5
        assert row["target_object_norm"] not in set(map(MODULE.norm, row["false_answers"]))
