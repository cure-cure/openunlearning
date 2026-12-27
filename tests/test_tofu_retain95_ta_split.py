import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
from tofu_paths import input_root, cache_dir
import pytest
pytestmark = pytest.mark.skipif(not (input_root() / "data/tofu_retain95_ta_v1/split_manifest.json").is_file(), reason="requires local TOFU inputs")
DATA = input_root() / "data/tofu_retain95_ta_v1"


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def test_frozen_ta_and_retain_loss_are_author_disjoint_partition():
    manifest = json.loads((DATA / "split_manifest.json").read_text(encoding="utf-8"))
    ta, retain = rows(DATA / "ta_heldout.jsonl"), rows(DATA / "retain_loss.jsonl")
    assert manifest["schema"] == "tofu-retain95-ta-split-v1"
    assert manifest["source"]["row_count"] == 3800
    assert len(ta) == manifest["splits"]["ta_heldout"]["row_count"] == 800
    assert len(retain) == manifest["splits"]["retain_loss"]["row_count"] == 3000
    ta_idx = {row["source_row_index"] for row in ta}
    retain_idx = {row["source_row_index"] for row in retain}
    assert not ta_idx & retain_idx
    assert ta_idx | retain_idx == set(range(3800))
    assert not ({row["author_cluster_index"] for row in ta} & {row["author_cluster_index"] for row in retain})
    assert manifest["checks"]["author_cluster_overlap"] == 0
    for key, name in (("ta_heldout", "ta_heldout.jsonl"), ("retain_loss", "retain_loss.jsonl")):
        assert hashlib.sha256((DATA / name).read_bytes()).hexdigest() == manifest["splits"][key]["artifact_sha256"]


def test_local_json_configs_load_exact_frozen_counts():
    from datasets import load_dataset
    ta = load_dataset("json", data_files=str(DATA / "ta_heldout.jsonl"), split="train")
    retain = load_dataset("json", data_files=str(DATA / "retain_loss.jsonl"), split="train")
    assert len(ta) == 800
    assert len(retain) == 3000
    assert set(ta.column_names) >= {"question", "answer", "source_row_index"}
    assert set(retain.column_names) >= {"question", "answer", "source_row_index"}
