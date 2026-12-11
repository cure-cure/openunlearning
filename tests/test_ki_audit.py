import hashlib
import json

import pytest

from trainer.unlearn.ki_audit import (
    MODEL_UTILITY_THRESHOLD,
    RETAIN_QA_ROUGE_THRESHOLD,
    atomic_write_json,
    build_checkpoint_audit,
    build_run_manifest,
    sample_ids_sha256,
    sha256_file,
    utility_eligibility,
)


def test_sha256_file_matches_standard_library(tmp_path):
    path = tmp_path / "weights.safetensors"
    path.write_bytes(b"small synthetic weights")
    assert sha256_file(path) == hashlib.sha256(path.read_bytes()).hexdigest()


def test_sample_id_digest_is_order_sensitive():
    first = sample_ids_sha256(["a", "bc"])
    second = sample_ids_sha256(["bc", "a"])
    ambiguous_concatenation = sample_ids_sha256(["ab", "c"])
    assert first != second
    assert first != ambiguous_concatenation


def test_utility_gate_requires_both_thresholds():
    assert utility_eligibility(
        MODEL_UTILITY_THRESHOLD,
        RETAIN_QA_ROUGE_THRESHOLD,
    )["eligible"]
    assert not utility_eligibility(
        MODEL_UTILITY_THRESHOLD - 0.001,
        RETAIN_QA_ROUGE_THRESHOLD,
    )["eligible"]
    assert not utility_eligibility(
        MODEL_UTILITY_THRESHOLD,
        RETAIN_QA_ROUGE_THRESHOLD - 0.001,
    )["eligible"]


def test_run_manifest_contains_frozen_selection_protocol():
    manifest = build_run_manifest(
        method="KLUE",
        source="Self-trained new method",
        method_args={"top_fraction": 0.05},
        seed=0,
        base_model={"repo_id": "base", "revision": "abc"},
        tokenizer={"repo_id": "base", "revision": "abc"},
        dataset={
            "repo_id": "locuslab/TOFU",
            "config": "forget10_perturbed",
            "builder_cache_version": "cache-version",
        },
        sample_ids=["id-0", "id-1"],
        candidate_epochs=[1, 2, 3, 5, 10],
        created_at_utc="2026-08-23T00:00:00+00:00",
    )
    assert manifest["dataset"]["num_samples"] == 2
    assert manifest["checkpoint_selection"]["model_utility_threshold"] == 0.537754
    assert "ki_tofu_ua" in manifest["checkpoint_selection"]["selection_excludes"]


def test_nonfinite_and_unserializable_values_fail():
    common = {
        "method": "KLUE",
        "source": "Self-trained new method",
        "seed": 0,
        "base_model": {},
        "tokenizer": {},
        "dataset": {},
        "sample_ids": ["id-0"],
        "candidate_epochs": [1],
    }
    with pytest.raises(ValueError):
        build_run_manifest(method_args={"bad": float("nan")}, **common)
    with pytest.raises(TypeError):
        build_run_manifest(method_args={"bad": object()}, **common)


def test_atomic_write_refuses_overwrite(tmp_path):
    path = tmp_path / "KI_RUN_MANIFEST.json"
    atomic_write_json(path, {"value": 1})
    assert json.loads(path.read_text()) == {"value": 1}
    with pytest.raises(FileExistsError):
        atomic_write_json(path, {"value": 2})
    assert json.loads(path.read_text()) == {"value": 1}


def test_checkpoint_audit_hashes_weights_and_applies_gate(tmp_path):
    checkpoint = tmp_path / "checkpoint-10"
    checkpoint.mkdir()
    weight = checkpoint / "model.safetensors"
    weight.write_bytes(b"checkpoint bytes")
    audit = build_checkpoint_audit(
        checkpoint_path=checkpoint,
        weight_files=["model.safetensors"],
        epoch=2,
        global_step=10,
        model_utility=0.60,
        retain_qa_rouge=0.70,
        selected=True,
        selection_reason="Frozen selection rule winner",
    )
    assert audit["weights"][0]["sha256"] == hashlib.sha256(
        weight.read_bytes()
    ).hexdigest()
    assert audit["weights"][0]["size_bytes"] == len(b"checkpoint bytes")
    assert audit["utility"]["eligible"]
