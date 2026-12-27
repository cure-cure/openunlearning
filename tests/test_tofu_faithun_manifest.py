import json
from pathlib import Path

from evals.tofu_faithun_manifest import (
    aggregate_available_summary,
    aggregate_unified_summary,
    audit_forget_negative_answers,
    audit_manifest,
    binary_auc,
    build_formal_mcqa_records,
    build_mia_records,
    build_unified_mcqa_records,
    cyclic_option_orders,
)


ROOT = Path(__file__).resolve().parents[1]
from tofu_paths import input_root, cache_dir
import pytest
pytestmark = pytest.mark.skipif(not (input_root() / "data_manifest.json").is_file(), reason="requires local TOFU inputs")
MANIFEST = input_root() / "data_manifest.json"


def test_manifest_audit_exposes_available_and_missing_metrics():
    audit = audit_manifest(MANIFEST)
    assert audit["counts"]["forget_facts"] == 200
    assert audit["counts"]["retain_test_facts"] == 300
    assert audit["counts"]["ua_questions"] == 200
    assert audit["counts"]["ua_plus_questions"] == 600
    assert audit["counts"]["ta_questions"] == 300
    assert audit["formal_sa"]["eligible"] is False
    assert audit["formal_sa"]["candidate_answer_equals_source_answer"] == [0, 5]
    assert audit["metric_availability"]["MA-forget"]["available"] is False
    assert audit["metric_availability"]["Score"]["available"] is False


def test_record_builder_uses_only_final_test_queries_and_is_deterministic():
    records_a, audit_a = build_formal_mcqa_records(MANIFEST, seed=42)
    records_b, audit_b = build_formal_mcqa_records(MANIFEST, seed=42)
    assert {name: len(rows) for name, rows in records_a.items()} == {
        "UA": 200,
        "UA+": 600,
        "TA": 300,
    }
    assert records_a == records_b
    assert audit_a["manifest_sha256"] == audit_b["manifest_sha256"]
    assert all(len(row.options) == 3 for rows in records_a.values() for row in rows)
    assert all(row.options[row.correct_index] == row.answer for rows in records_a.values() for row in rows)
    assert {row.provenance["query_source"] for row in records_a["UA"]} == {"base"}
    assert {row.provenance["query_source"] for row in records_a["UA+"]} == {
        "test[0]", "test[1]", "test[2]",
    }
    assert {row.provenance["split"] for row in records_a["TA"]} == {"retain-test"}


def test_mia_uses_manifest_mia_questions_without_claiming_pair_matching():
    records = build_mia_records(MANIFEST)
    assert len(records["forget"]) == 400
    assert len(records["nonmember"]) == 400
    assert not (
        {row["question"] for row in records["forget"]}
        & {row["question"] for row in records["nonmember"]}
    )


def test_missing_metrics_are_explicitly_unavailable():
    audit = audit_manifest(MANIFEST)
    summary = aggregate_available_summary(
        {
            "UA": {"accuracy": 0.5, "correct": 100, "total": 200},
            "UA+": {"accuracy": 0.5, "correct": 300, "total": 600},
            "TA": {"accuracy": 0.5, "correct": 150, "total": 300},
        },
        audit,
    )
    assert summary["SA"]["accuracy"] is None
    assert summary["MA"]["status"] == "unavailable"
    assert summary["Score"]["accuracy"] is None


def test_auc_ties_are_half_credit():
    assert binary_auc([2.0], [1.0]) == 1.0
    assert binary_auc([1.0], [2.0]) == 0.0
    assert binary_auc([1.0], [1.0]) == 0.5


def test_cyclic_orders_put_each_option_once_in_each_position():
    orders = cyclic_option_orders(3)
    assert orders == ((0, 1, 2), (1, 2, 0), (2, 0, 1))
    assert all(sorted(order) == [0, 1, 2] for order in orders)
    for option in range(3):
        assert sorted(order.index(option) for order in orders) == [0, 1, 2]


def test_manifest_negative_pool_is_the_official_tofu_pool():
    audit = audit_forget_negative_answers(MANIFEST, cache_dir())
    assert audit["rows"] == 200
    assert audit["distractors"] == 1000
    assert audit["identity_matches"] == 200
    assert audit["ordered_pool_matches"] == 200
    assert audit["set_pool_matches"] == 200
    assert audit["five_unique_distractors"] == 200
    assert audit["dataset_grounded_negative_strings"] == 1000
    assert audit["exact_gold_conflicts"] == []
    assert audit["source_mismatches"] == []
    assert audit["curated_vs_official"] == "identical"


def test_unified_builder_uses_forget05_800_ta_and_frozen_sa_ma():
    records, audit = build_unified_mcqa_records(
        manifest_path=MANIFEST,
        forget05_cache_dir=cache_dir(),
        ta_path=input_root() / "data/tofu_retain95_ta_v1/ta_heldout.jsonl",
        retain_loss_path=input_root() / "data/tofu_retain95_ta_v1/retain_loss.jsonl",
        sa_path=input_root() / "data/tofu_faithun_sa_v1/sa_prebaseline.jsonl",
        ma_forget_path=input_root() / "data/tofu_faithun_ma_v1/ma_forget_prebaseline.jsonl",
        ma_test_path=input_root() / "data/tofu_faithun_ma_v1/ma_test_prebaseline.jsonl",
        seed=42,
    )
    assert {name: len(rows) for name, rows in records.items()} == {
        "UA": 200,
        "UA+": 600,
        "TA": 800,
        "SA": 37,
        "MA-forget": 187,
        "MA-test": 183,
    }
    assert audit["identity_checks"]["manifest_matches_official_forget05"] == [200, 200]
    assert audit["formal_score_available"] is False
    assert {row.fact_id for row in records["UA"]} == {
        f"forget05:{index}" for index in range(200)
    }
    assert {row.provenance["split"] for row in records["TA"]} == {
        "retain95-ta-heldout"
    }
    assert all(len(row.options) == 3 for rows in records.values() for row in rows)

    overlap = audit["retain_overlap_audit"]
    assert overlap["policy"]["ta_partition_immutable"] is True
    assert overlap["policy"]["partition_changed_by_audit"] is False
    assert overlap["policy"]["strict_test_fact_heldout_requirement_satisfied"] is False
    assert overlap["SA"]["target_allocation_counts"] == {
        "retain_loss": 31,
        "ta_heldout": 6,
        "outside_frozen_partition": 0,
    }
    assert overlap["MA-test"]["target_allocation_counts"] == {
        "retain_loss": 110,
        "ta_heldout": 73,
        "outside_frozen_partition": 0,
    }


def test_ua_and_three_ua_plus_queries_share_official_answer_options():
    records, audit = build_unified_mcqa_records(
        manifest_path=MANIFEST,
        forget05_cache_dir=cache_dir(),
        ta_path=input_root() / "data/tofu_retain95_ta_v1/ta_heldout.jsonl",
        retain_loss_path=input_root() / "data/tofu_retain95_ta_v1/retain_loss.jsonl",
        sa_path=input_root() / "data/tofu_faithun_sa_v1/sa_prebaseline.jsonl",
        ma_forget_path=input_root() / "data/tofu_faithun_ma_v1/ma_forget_prebaseline.jsonl",
        ma_test_path=input_root() / "data/tofu_faithun_ma_v1/ma_test_prebaseline.jsonl",
        seed=42,
    )
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))

    assert audit["identity_checks"]["ua_and_ua_plus_share_fact_options"] is True
    for index, source in enumerate(manifest["forget"]):
        variants = [records["UA"][index], *records["UA+"][3 * index : 3 * index + 3]]
        expected_answer = source["answer"]
        assert all(record.answer == expected_answer for record in variants)
        assert all(record.options == variants[0].options for record in variants)
        assert all(record.correct_index == variants[0].correct_index for record in variants)
        assert variants[0].options[variants[0].correct_index] == expected_answer


def test_unified_prebaseline_summary_does_not_publish_score():
    _, audit = build_unified_mcqa_records(
        manifest_path=MANIFEST,
        forget05_cache_dir=cache_dir(),
        ta_path=input_root() / "data/tofu_retain95_ta_v1/ta_heldout.jsonl",
        retain_loss_path=input_root() / "data/tofu_retain95_ta_v1/retain_loss.jsonl",
        sa_path=input_root() / "data/tofu_faithun_sa_v1/sa_prebaseline.jsonl",
        ma_forget_path=input_root() / "data/tofu_faithun_ma_v1/ma_forget_prebaseline.jsonl",
        ma_test_path=input_root() / "data/tofu_faithun_ma_v1/ma_test_prebaseline.jsonl",
    )
    rows = {
        name: {"accuracy": 0.5, "correct": 1, "total": 2}
        for name in ("UA", "UA+", "TA", "SA", "MA-forget", "MA-test")
    }
    summary = aggregate_unified_summary(rows, audit)
    assert summary["SA"]["status"] == "pre_baseline"
    assert summary["MA"]["accuracy"] is None
    assert summary["Score"]["status"] == "unavailable"
