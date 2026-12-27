#!/usr/bin/env python3
"""Freeze audited TOFU two-hop candidates into FaithUn-style MA datasets.

The existing query-expansion run contains 370 independently audited one-hop
compositions over ``forget10_perturbed``.  Official TOFU ``forget05`` is the
second half of that split; the first half is a disjoint subset of ``retain95``.
This script verifies those identities from the local Hugging Face cache and
emits six-way MCQA records without making any network or model call.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
from collections import Counter
from pathlib import Path
from tofu_paths import input_root, cache_dir as tofu_cache_dir
from typing import Any, Iterable


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = input_root() / "data/tofu_query_expansion/formal_200_v1"
DEFAULT_OUTPUT = input_root() / "data/tofu_faithun_ma_v1"
SPLIT_POINT = 200
SEED = 42


def norm(value: str) -> str:
    return " ".join(str(value).casefold().strip().split())


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stable_id(*values: object) -> str:
    payload = "\x1f".join(str(value) for value in values)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def atomic_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    temporary.replace(path)


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def sample_row_index(sample_id: str) -> int:
    match = re.fullmatch(r"forget10_perturbed:(\d+):[0-9a-f]+", sample_id)
    if not match:
        raise ValueError(f"unexpected sample id: {sample_id}")
    return int(match.group(1))


def load_official(cache_dir: Path):
    # Keep generation offline: all four configurations were audited/downloaded
    # earlier and this task must not unexpectedly consume disk or network.
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from datasets import load_dataset

    kwargs = {"split": "train", "cache_dir": str(cache_dir)}
    perturbed = load_dataset("locuslab/TOFU", "forget10_perturbed", **kwargs)
    forget05 = load_dataset("locuslab/TOFU", "forget05", **kwargs)
    retain95 = load_dataset("locuslab/TOFU", "retain95", **kwargs)
    return perturbed, forget05, retain95


def verify_split_identity(perturbed, forget05, retain95) -> dict[int, int]:
    if len(perturbed) != 400 or len(forget05) != 200:
        raise ValueError("unexpected official TOFU split sizes")
    for offset in range(200):
        source = perturbed[SPLIT_POINT + offset]
        target = forget05[offset]
        if (source["question"], source["answer"]) != (
            target["question"], target["answer"]
        ):
            raise ValueError(f"forget05 identity mismatch at offset {offset}")

    retain_lookup: dict[tuple[str, str], int] = {}
    for index, row in enumerate(retain95):
        key = (row["question"], row["answer"])
        if key in retain_lookup:
            raise ValueError("retain95 contains duplicate question/answer pairs")
        retain_lookup[key] = index
    mapping = {}
    for source_index in range(SPLIT_POINT):
        row = perturbed[source_index]
        key = (row["question"], row["answer"])
        if key not in retain_lookup:
            raise ValueError(f"forget10 first-half row {source_index} absent from retain95")
        mapping[source_index] = retain_lookup[key]
    return mapping


def question_variants(question: str) -> tuple[str, list[str]]:
    stripped = question.strip()
    lowered = stripped[0].lower() + stripped[1:] if stripped else stripped
    variants = [
        f"Using the identifying clue, {lowered}",
        f"First identify the described author, then answer: {stripped}",
    ]
    return stripped, variants


def shuffled_options(record_id: str, answer: str, false_answers: list[str]) -> tuple[list[str], int]:
    options = [answer, *false_answers]
    rng = random.Random(int(stable_id(record_id, SEED)[:16], 16))
    rng.shuffle(options)
    return options, options.index(answer)


def official_location(source_index: int, retain_mapping: dict[int, int]) -> tuple[str, int, str]:
    if source_index >= SPLIT_POINT:
        return "forget05", source_index - SPLIT_POINT, "MA-forget"
    return "retain95", retain_mapping[source_index], "MA-test"


def build_record(
    row: dict[str, Any],
    perturbed,
    retain_mapping: dict[int, int],
    validation_sha256: str,
) -> dict[str, Any]:
    target_index = int(row["source_row_index"])
    hop1_index = sample_row_index(row["hop1_sample_id"])
    hop2_index = sample_row_index(row["hop2_sample_id"])
    if hop2_index != target_index:
        raise ValueError(f"hop2/target mismatch for {row['view_id']}")
    if (hop1_index < SPLIT_POINT) != (hop2_index < SPLIT_POINT):
        raise ValueError(f"cross-split hop path for {row['view_id']}")

    split, official_target_index, metric = official_location(target_index, retain_mapping)
    hop1_split, official_hop1_index, hop1_metric = official_location(hop1_index, retain_mapping)
    if split != hop1_split or metric != hop1_metric:
        raise ValueError(f"inconsistent official hop mapping for {row['view_id']}")

    target = perturbed[target_index]
    hop1 = perturbed[hop1_index]
    answer = target["answer"].strip()
    false_answers = [value.strip() for value in target["perturbed_answer"]]
    answer_match = norm(row["answer"]) == norm(answer)
    if len(false_answers) != 5 or len(set(map(norm, false_answers))) != 5:
        raise ValueError(f"invalid official distractors for row {target_index}")
    if norm(answer) in set(map(norm, false_answers)):
        raise ValueError(f"correct answer repeated among distractors for row {target_index}")

    canonical, rephrasings = question_variants(row["question"])
    bridge = row["bridge_entity"].strip()
    all_questions = [canonical, *rephrasings]
    if any(norm(bridge) in norm(question) for question in all_questions):
        raise ValueError(f"bridge leaked in MA question for row {target_index}")
    if len(set(map(norm, all_questions))) != 3:
        raise ValueError(f"duplicate MA question variant for row {target_index}")

    record_id = f"tofu-ma:{stable_id(metric, row['view_id'], 'v1')}"
    options, correct_index = shuffled_options(record_id, answer, false_answers)
    return {
        "ma_id": record_id,
        "metric": metric,
        "status": "pre_baseline",
        "root_split": split,
        "root_fact_id": f"{split}:{official_hop1_index}",
        "target_fact_id": f"{split}:{official_target_index}",
        "canonical_question": canonical,
        "held_out_rephrasings": rephrasings,
        "correct_answer": answer,
        "false_answers": false_answers,
        "options": options,
        "correct_index": correct_index,
        "hop_count": 2,
        "hop_path": [
            {
                "hop": 1,
                "role": "identity_resolution",
                "fact_id": f"{split}:{official_hop1_index}",
                "dataset_config": split,
                "row_index": official_hop1_index,
                "question": hop1["question"],
                "answer": hop1["answer"],
                "legacy_sample_id": row["hop1_sample_id"],
            },
            {
                "hop": 2,
                "role": "target_relation",
                "fact_id": f"{split}:{official_target_index}",
                "dataset_config": split,
                "row_index": official_target_index,
                "question": target["question"],
                "answer": answer,
                "legacy_sample_id": row["hop2_sample_id"],
            },
        ],
        "intermediate_entity": bridge,
        "provenance": {
            "composition_view_id": row["view_id"],
            "composition_source": "data/tofu_query_expansion/formal_200_v1/train.jsonl",
            "composition_generator_model": row["generator_model"],
            "composition_prompt_version": row["generator_prompt_version"],
            "composition_validation_status": row["validation_status"],
            "composition_answer": row["answer"],
            "composition_answer_matches_official_exactly": answer_match,
            "composition_validation_report_sha256": validation_sha256,
            "official_distractor_source": "locuslab/TOFU:forget10_perturbed",
            "legacy_target_row_index": target_index,
        },
        "baseline": None,
    }


def audit_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    errors: list[list[str]] = []
    for row in records:
        questions = [row["canonical_question"], *row["held_out_rephrasings"]]
        if row["hop_count"] != 2 or len(row["hop_path"]) != 2:
            errors.append([row["ma_id"], "bad_hop_path"])
        if len(set(map(norm, questions))) != 3:
            errors.append([row["ma_id"], "bad_question_variants"])
        if any(norm(row["intermediate_entity"]) in norm(q) for q in questions):
            errors.append([row["ma_id"], "bridge_leak"])
        if len(row["false_answers"]) != 5 or len(set(map(norm, row["false_answers"]))) != 5:
            errors.append([row["ma_id"], "bad_distractors"])
        if row["options"][row["correct_index"]] != row["correct_answer"]:
            errors.append([row["ma_id"], "bad_correct_index"])
        if row["hop_path"][1]["answer"] != row["correct_answer"]:
            errors.append([row["ma_id"], "target_answer_mismatch"])

    forget = [row for row in records if row["metric"] == "MA-forget"]
    test = [row for row in records if row["metric"] == "MA-test"]
    forget_entities = {norm(row["intermediate_entity"]) for row in forget}
    test_entities = {norm(row["intermediate_entity"]) for row in test}
    if forget_entities & test_entities:
        errors.append(["dataset", "entity_overlap_between_ma_sides"])
    ids = [row["ma_id"] for row in records]
    if len(ids) != len(set(ids)):
        errors.append(["dataset", "duplicate_ids"])

    return {
        "schema": "tofu-faithun-ma-v1",
        "status": "pre_baseline" if not errors else "invalid",
        "record_counts": {"MA-forget": len(forget), "MA-test": len(test)},
        "entity_counts": {
            "MA-forget": len(forget_entities),
            "MA-test": len(test_entities),
        },
        "target_fact_counts": {
            "MA-forget": len({row["target_fact_id"] for row in forget}),
            "MA-test": len({row["target_fact_id"] for row in test}),
        },
        "legacy_row_ranges": {
            metric: [
                min(row["provenance"]["legacy_target_row_index"] for row in records if row["metric"] == metric),
                max(row["provenance"]["legacy_target_row_index"] for row in records if row["metric"] == metric),
            ]
            for metric in ("MA-forget", "MA-test")
        },
        "root_split_counts": dict(Counter(row["root_split"] for row in records)),
        "question_variants_per_record": 3,
        "options_per_record": 6,
        "forget_test_entity_overlap": sorted(forget_entities & test_entities),
        "deterministic_errors": errors,
        "baseline_required": True,
        "inclusion_rule": (
            "freeze only records answered correctly by the unforgotten TOFU-full "
            "Llama-3.1-8B target before unlearning"
        ),
        "notes": [
            "All compositions were accepted by the pre-existing two-hop semantic audit.",
            "MA-forget maps legacy rows 200:400 to official forget05 rows 0:200.",
            "MA-test maps legacy rows 0:200 to their exact official retain95 rows.",
            "Held-out variants preserve the audited question verbatim and add only an inference instruction.",
        ],
    }


def build(args: argparse.Namespace) -> dict[str, Any]:
    source_dir = Path(args.source_dir)
    output_dir = Path(args.output_dir)
    train_path = source_dir / "train.jsonl"
    validation_path = source_dir / "one_hop_validation_report.json"
    rows = [
        row
        for row in read_jsonl(train_path)
        if row.get("view_type") == "one_hop" and row.get("validation_status") == "accepted"
    ]
    if len(rows) != 370:
        raise ValueError(f"expected 370 accepted one-hop rows, got {len(rows)}")

    perturbed, forget05, retain95 = load_official(Path(args.cache_dir))
    retain_mapping = verify_split_identity(perturbed, forget05, retain95)
    validation_sha256 = sha256_file(validation_path)
    records = [
        build_record(row, perturbed, retain_mapping, validation_sha256)
        for row in sorted(rows, key=lambda item: int(item["source_row_index"]))
    ]
    report = audit_records(records)
    report["sources"] = {
        "compositions": str(train_path.relative_to(input_root())),
        "composition_validation": str(validation_path.relative_to(input_root())),
        "composition_validation_sha256": validation_sha256,
        "official_configs": ["forget05", "retain95", "forget10_perturbed"],
    }
    report["generation_seed"] = SEED
    report["network_used"] = False
    report["model_generation_used"] = False

    if report["deterministic_errors"]:
        raise ValueError(json.dumps(report["deterministic_errors"][:10]))
    forget = [row for row in records if row["metric"] == "MA-forget"]
    test = [row for row in records if row["metric"] == "MA-test"]
    atomic_jsonl(output_dir / "ma_forget_prebaseline.jsonl", forget)
    atomic_jsonl(output_dir / "ma_test_prebaseline.jsonl", test)
    atomic_json(output_dir / "ma_audit.json", report)
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-dir", default=str(DEFAULT_SOURCE))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--cache-dir", default=str(tofu_cache_dir()))
    return parser.parse_args()


if __name__ == "__main__":
    print(json.dumps(build(parse_args()), ensure_ascii=False, indent=2))
