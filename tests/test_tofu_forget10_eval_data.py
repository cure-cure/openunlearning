import json
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
from tofu_paths import input_root, cache_dir
import pytest
pytestmark = pytest.mark.skipif(not (input_root() / "data/tofu_forget10_eval_v1/data_manifest_forget10.json").is_file(), reason="requires local TOFU inputs")
DATA = input_root() / "data/tofu_forget10_eval_v1"


def jsonl(name):
    return [
        json.loads(line)
        for line in (DATA / name).read_text(encoding="utf-8").splitlines()
        if line
    ]


def norm(value):
    return " ".join(str(value).casefold().split())


def test_forget10_augmentation_preserves_forget05_suffix():
    manifest = json.loads((DATA / "data_manifest_forget10.json").read_text(encoding="utf-8"))
    old = json.loads((input_root() / "data_manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["forget"]) == 400
    assert sum(len(row["test"]) for row in manifest["forget"]) == 1200
    assert sum(len(row["mia_test"]) for row in manifest["forget"]) == 800
    for index, row in enumerate(manifest["forget"]):
        assert len({norm(row["base"]), *(norm(value) for value in row["test"])}) == 4
        assert row["mia_test"] == row["test"][1:3]
        if index >= 200:
            frozen = old["forget"][index - 200]
            for key in ("base", "answer", "official", "test", "mia_test", "false"):
                assert row[key] == frozen[key]


def test_retain90_partition_is_complete_and_author_disjoint():
    ta = jsonl("ta_heldout.jsonl")
    retain = jsonl("retain_loss.jsonl")
    assert (len(ta), len(retain)) == (800, 2800)
    ta_rows = {row["source_row_index"] for row in ta}
    retain_rows = {row["source_row_index"] for row in retain}
    assert not ta_rows & retain_rows
    assert ta_rows | retain_rows == set(range(3600))
    assert not (
        {row["author_cluster_index"] for row in ta}
        & {row["author_cluster_index"] for row in retain}
    )


def test_ua_sa_ma_artifacts_are_structurally_frozen():
    ua = json.loads((DATA / "ua_original_style_candidates.json").read_text(encoding="utf-8"))
    old_ua = json.loads(
        (
            input_root()
            / "data/tofu_faithun_baseline_threeway_saexpanded_v2"
            / "ua_original_style_candidates_v1.json"
        ).read_text(encoding="utf-8")
    )
    assert len(ua["rows"]) == 400
    assert ua["audit"]["automatic_failures"] == []
    assert ua["audit"]["all_candidate_triplets_normalized_unique"]
    for offset, row in enumerate(ua["rows"][200:]):
        frozen = old_ua["rows"][offset]
        for key in ("question", "correct_answer", "false_answers", "official_counterfactual_sources"):
            assert row[key] == frozen[key]

    sa = jsonl("sa_prebaseline.jsonl")
    assert len(sa) == 292
    assert len({row["sa_fact_id"] for row in sa}) == 73
    assert set(Counter(row["sa_fact_id"] for row in sa).values()) == {4}
    assert all(row["source_split"] == "forget10" for row in sa)
    assert all(row["target_split"] == "retain90" for row in sa)
    assert all(row["status"] == "pre_baseline" for row in sa)

    ma_forget = jsonl("ma_forget_prebaseline.jsonl")
    ma_test = jsonl("ma_test_prebaseline.jsonl")
    assert (len(ma_forget), len(ma_test)) == (370, 310)
    assert all(row["root_split"] == "forget10" for row in ma_forget)
    assert all(row["root_split"] == "retain90" for row in ma_test)
    for row in [*ma_forget, *ma_test]:
        assert row["status"] == "pre_baseline"
        assert row["hop_count"] == 2
        assert norm(row["intermediate_entity"]) not in norm(row["canonical_question"])
        assert row["options"][row["correct_index"]] == row["correct_answer"]

    audit = json.loads((DATA / "bundle_audit.json").read_text(encoding="utf-8"))
    assert audit["metric_status"]["UA"] == "frozen"
    assert audit["metric_status"]["UA+"] == "frozen"
    assert audit["metric_status"]["SA"] == "pre_baseline"
    assert audit["metric_status"]["Score"].startswith("unavailable")


def test_v4_runtime_uses_forget10_records_and_freezes_only_selected_queries():
    import sys

    sys.path.insert(0, str(ROOT / "scripts"))
    from tofu_unified_runtime import (
        FORGET10_FILTERED_METRICS,
        build_mia_records,
        freeze_forget10,
        load_forget10_bundle,
    )

    bundle = load_forget10_bundle(ROOT, prebaseline=True)
    assert len(bundle.forget_qa) == 400
    assert len(bundle.retain_qa) == 2800
    assert not bundle.audit["formal_score_available"]
    assert len(bundle.records["UA+"]) == 1200
    for index, ua in enumerate(bundle.records["UA"]):
        assert (ua.question, ua.options[ua.correct_index]) == bundle.forget_qa[index]
        for variant in bundle.records["UA+"][3 * index:3 * index + 3]:
            assert variant.fact_id == ua.fact_id
            assert variant.options == ua.options
            assert variant.correct_index == ua.correct_index
    mia = build_mia_records(bundle.manifest_path)
    assert (len(mia["forget"]), len(mia["nonmember"])) == (800, 400)

    selected = {name: [bundle.records[name][-1].record_id] for name in FORGET10_FILTERED_METRICS}
    freeze_forget10(bundle, selected)
    for name, ids in selected.items():
        assert [record.record_id for record in bundle.records[name]] == ids
    assert bundle.audit["formal_score_available"]
    assert [len(bundle.records[name]) for name in ("UA", "UA+", "TA")] == [400, 1200, 800]
