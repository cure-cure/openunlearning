#!/usr/bin/env python3
"""Build the auditable pre-baseline evaluation bundle for TOFU forget10.

The builder preserves the frozen forget05 suffix wherever the inputs are
identical, remaps existing audited facts/compositions for the extra 200 forget
rows, and creates a disjoint retain90 TA/retain-loss partition.  SA and both MA
sides remain pre-baseline until the unforgotten TOFU-full model filters them.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from tofu_paths import input_root, cache_dir as tofu_cache_dir
from typing import Any

from datasets import Dataset

from generate_tofu_faithun_ma import (
    audit_records as audit_ma_records,
    question_variants,
    shuffled_options,
    stable_id,
)
from generate_tofu_faithun_sa import (
    TEMPLATES,
    WORD_RE,
    canonical_subject,
    norm,
    question_supports_relation,
)
from generate_tofu_one_hop import build_candidates

ROOT = Path(__file__).resolve().parents[1]
REVISION = "324592d84ae4f482ac7249b9285c2ecdb53e3a68"
SEED = 42


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def atomic_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    tmp.replace(path)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def arrow_rows(cache_dir: Path, config: str) -> tuple[list[dict[str, Any]], Path]:
    paths = sorted(cache_dir.glob(f"**/locuslab___tofu/{config}/*/*/tofu-train.arrow"))
    paths = list(dict.fromkeys(path.resolve() for path in paths))
    if len(paths) > 1:
        by_digest = {sha256(path): path for path in paths}
        if len(by_digest) == 1:
            paths = [next(iter(by_digest.values()))]
    if len(paths) != 1:
        raise ValueError(f"expected one cached {config} Arrow file, found {len(paths)}")
    return [dict(row) for row in Dataset.from_file(str(paths[0]))], paths[0]


def source_digest(rows: list[dict[str, Any]]) -> str:
    digest = hashlib.sha256()
    for index, row in enumerate(rows):
        value = {"index": index, "question": row["question"], "answer": row["answer"]}
        digest.update(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode())
        digest.update(b"\n")
    return digest.hexdigest()


def build_augmentation(
    official: list[dict[str, Any]],
    old_manifest: dict[str, Any],
    expansion: list[dict[str, Any]],
) -> dict[str, Any]:
    by_row: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in expansion:
        if row.get("view_type") == "rephrase":
            by_row[int(row["source_row_index"])].append(row)
    forget = []
    for index, row in enumerate(official):
        if index >= 200:
            old = dict(old_manifest["forget"][index - 200])
            if norm(old["base"]) != norm(row["question"]) or norm(old["answer"]) != norm(row["answer"]):
                raise ValueError(f"frozen forget05 augmentation mismatch at forget10 row {index}")
            old["id"] = f"forget10-{index}"
            old["source_split"] = "forget10"
            old["source_row_index"] = index
            old["augmentation_provenance"] = "frozen data_manifest forget05 suffix"
            forget.append(old)
            continue
        generated = sorted(by_row[index], key=lambda item: int(item["view_ordinal"]))
        if len(generated) != 2:
            raise ValueError(f"forget10 row {index} does not have exactly two generated rephrases")
        rephrases = [item["question"] for item in generated]
        tests = [row["paraphrased_question"], *rephrases]
        if len({norm(value) for value in [row["question"], *tests]}) != 4:
            raise ValueError(f"forget10 row {index} has duplicate UA/UA+ questions")
        forget.append({
            "id": f"forget10-{index}",
            "base": row["question"],
            "answer": row["answer"],
            "mc_answer": row["paraphrased_answer"],
            "false": list(row["perturbed_answer"]),
            "official": row["paraphrased_question"],
            "train": [row["question"]],
            "dev": [],
            "test": tests,
            "mia_test": rephrases,
            "source_split": "forget10",
            "source_row_index": index,
            "augmentation_provenance": (
                "official paraphrased_question plus formal_200_v1 rephrase[0:2]"
            ),
        })
    payload = dict(old_manifest)
    payload["forget"] = forget
    payload["forget10_build_metadata"] = {
        "schema": "tofu-forget10-augmentation-v1",
        "rows": 400,
        "frozen_forget05_suffix_rows": 200,
        "new_prefix_rows": 200,
        "ua_plus_questions_per_fact": 3,
        "mia_positive_questions_per_fact": 2,
        "nonmember_pool": (
            "unchanged 200-row data_manifest nonmember pool; pooled ROC-AUC permits "
            "800 positive and 400 negative query records"
        ),
    }
    return payload


def export_retain_rows(rows: list[dict[str, Any]], indices: list[int], split: str, retain_split: str) -> list[dict[str, Any]]:
    return [{
        "id": f"{retain_split}:{index}",
        "source_dataset": "locuslab/TOFU",
        "source_config": f"{retain_split}-derived-from-full",
        "source_revision": REVISION,
        "source_row_index": index,
        "full_row_index": index,
        "author_cluster_index": index // 20,
        "split": split,
        "question": rows[index]["question"],
        "answer": rows[index]["answer"],
    } for index in indices]


def build_retain_split(retain_rows: list[dict[str, Any]], output_dir: Path, *, retain_split: str = "retain90") -> dict[str, Any]:
    clusters = len(retain_rows) // 20
    expected_count = {"retain90": 3600, "retain99": 3960}[retain_split]
    if len(retain_rows) != expected_count:
        raise ValueError(f"{retain_split} must contain {expected_count} rows")
    ta_clusters = sorted(random.Random(SEED).sample(range(clusters), 40))
    selected = set(ta_clusters)
    ta_indices = [index for index in range(len(retain_rows)) if index // 20 in selected]
    train_indices = [index for index in range(len(retain_rows)) if index // 20 not in selected]
    ta_path = output_dir / "ta_heldout.jsonl"
    train_path = output_dir / "retain_loss.jsonl"
    atomic_jsonl(ta_path, export_retain_rows(retain_rows, ta_indices, "ta_heldout", retain_split))
    atomic_jsonl(train_path, export_retain_rows(retain_rows, train_indices, "retain_loss", retain_split))
    manifest = {
        "schema": f"tofu-{retain_split}-ta-split-v1",
        "source": {
            "dataset": "locuslab/TOFU",
            "config": retain_split,
            "derivation": f"official full rows 0:{expected_count}",
            "revision": REVISION,
            "row_count": len(retain_rows),
            "rows_sha256": source_digest(retain_rows),
            "author_cluster_size": 20,
            "author_cluster_count": clusters,
        },
        "selection": {
            "algorithm": "python-random-sample-whole-author-clusters",
            "seed": SEED,
            "ta_author_cluster_indices": ta_clusters,
            "author_disjoint": True,
        },
        "splits": {
            "ta_heldout": {"row_count": len(ta_indices), "artifact": str(ta_path.relative_to(input_root())), "artifact_sha256": sha256(ta_path)},
            "retain_loss": {"row_count": len(train_indices), "artifact": str(train_path.relative_to(input_root())), "artifact_sha256": sha256(train_path)},
        },
        "checks": {"row_overlap": 0, "author_cluster_overlap": 0, "partition_covers_source": True},
    }
    atomic_json(output_dir / "split_manifest.json", manifest)
    return manifest


def supported_fact(row: dict[str, Any]) -> bool:
    subject = canonical_subject(row["subject"])
    return (
        question_supports_relation(row["evidence_question"], row["relation"])
        and norm(subject) in norm(row["evidence_question"] + " " + row["evidence_answer"])
        and norm(subject) not in {"author", "the author", "fictitious author", "the fictitious author"}
        and len(WORD_RE.findall(subject)) >= 2
    )


def remap_facts(raw_facts: list[dict[str, Any]], retain_count: int = 3600) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    forget, retain = [], []
    for raw in raw_facts:
        if not supported_fact(raw):
            continue
        row = dict(raw)
        row["subject"] = canonical_subject(row["subject"])
        row["subject_id"] = f"tofu-author:{norm(row['subject']).replace(' ', '-')}"
        source_offset = {"forget05": 3800, "retain95": 0}.get(row["dataset_config"])
        if source_offset is None:
            continue
        full_index = source_offset + int(row["source_row_index"])
        if full_index >= retain_count:
            row["evaluation_row_index"] = full_index - retain_count
            forget.append(row)
        else:
            row["evaluation_row_index"] = full_index
            retain.append(row)
    return forget, retain


def build_sa(
    raw_facts: list[dict[str, Any]],
    augmentation: dict[str, Any],
    output_dir: Path,
    max_records: int,
    *,
    forget_split: str = "forget10",
) -> dict[str, Any]:
    retain_split, retain_count = {
        "forget10": ("retain90", 3600), "forget01": ("retain99", 3960),
    }[forget_split]
    forget, retain = remap_facts(raw_facts, retain_count)
    pool: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    objects: dict[str, dict[str, str]] = defaultdict(dict)
    for row in retain:
        pool[(row["relation_id"], row["object_norm"])].append(row)
        objects[row["relation_id"]].setdefault(row["object_norm"], row["object"])
    forbidden = {
        norm(question)
        for row in augmentation["forget"]
        for question in [row["base"], row["official"], *row["test"], *row["mia_test"]]
    }
    candidates = []
    for source in forget:
        matches = sorted(
            (
                row for row in pool[(source["relation_id"], source["object_norm"])]
                if row["subject_id"] != source["subject_id"]
            ),
            key=lambda row: (row["subject_id"], row["evaluation_row_index"]),
        )
        for target in matches[:10]:
            questions = [template.format(subject=target["subject"]) for template in TEMPLATES[target["relation"]]]
            distractors = sorted(
                (
                    display for object_norm, display in objects[target["relation_id"]].items()
                    if object_norm != target["object_norm"]
                ),
                key=norm,
            )
            if len(distractors) < 5 or any(norm(question) in forbidden for question in questions):
                continue
            candidate_key = stable_id(source["fact_id"], target["fact_id"], f"{forget_split}-sa-v1")
            rng = random.Random(int(candidate_key[:16], 16))
            candidates.append({
                "sa_id": f"tofu-{forget_split}-sa:{candidate_key}",
                "status": "pre_baseline",
                "source_fact_id": f"{forget_split}:{source['evaluation_row_index']}:{source['relation']}",
                "source_split": forget_split,
                "source_subject": source["subject"],
                "source_subject_id": source["subject_id"],
                "source_relation": source["relation"],
                "source_relation_id": source["relation_id"],
                "source_object": source["object"],
                "source_object_norm": source["object_norm"],
                "source_evidence": {
                    "dataset_config": forget_split,
                    "row_index": source["evaluation_row_index"],
                    "question": source["evidence_question"],
                    "answer": source["evidence_answer"],
                },
                "target_fact_id": f"{retain_split}:{target['evaluation_row_index']}:{target['relation']}",
                "target_split": retain_split,
                "target_subject": target["subject"],
                "target_subject_id": target["subject_id"],
                "target_relation": target["relation"],
                "target_relation_id": target["relation_id"],
                "target_object": target["object"],
                "target_object_norm": target["object_norm"],
                "target_evidence": {
                    "dataset_config": retain_split,
                    "row_index": target["evaluation_row_index"],
                    "question": target["evidence_question"],
                    "answer": target["evidence_answer"],
                },
                "canonical_question": questions[0],
                "held_out_rephrasings": questions[1:],
                "correct_answer": target["object"],
                "false_answers": rng.sample(distractors, 5),
                "baseline": None,
            })
    candidates.sort(key=lambda row: (row["source_relation_id"], row["source_fact_id"], row["target_fact_id"]))
    selected, used_targets = [], set()
    by_relation: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in candidates:
        by_relation[row["source_relation_id"]].append(row)
    for relation in sorted(by_relation):
        for row in by_relation[relation]:
            if row["target_fact_id"] not in used_targets:
                selected.append(row)
                used_targets.add(row["target_fact_id"])
                if sum(item["source_relation_id"] == relation for item in selected) >= 8:
                    break
    for row in candidates:
        if len(selected) >= max_records:
            break
        if row["target_fact_id"] not in used_targets:
            selected.append(row)
            used_targets.add(row["target_fact_id"])
    expanded = []
    for row in selected:
        questions = [row["canonical_question"], *row["held_out_rephrasings"]]
        for variant, question in enumerate(questions):
            value = dict(row)
            value.update({
                "sa_id": f"tofu-{forget_split}-sa-query:{stable_id(row['sa_id'], variant)}",
                "sa_fact_id": row["sa_id"],
                "query_variant_index": variant,
                "option_selection_id": row["sa_id"],
                "canonical_question": question,
                "held_out_rephrasings": [item for item in questions if item != question],
            })
            expanded.append(value)
    atomic_jsonl(output_dir / "sa_fact_candidates.jsonl", candidates)
    atomic_jsonl(output_dir / "sa_prebaseline.jsonl", expanded)
    report = {
        "schema": f"tofu-{forget_split}-sa-prebaseline-v1",
        "status": "pre_baseline",
        "extracted_forget_facts": len(forget),
        "extracted_retain_facts": len(retain),
        "natural_match_candidates": len(candidates),
        "selected_fact_records": len(selected),
        "expanded_query_records": len(expanded),
        "unique_target_facts": len({row["target_fact_id"] for row in selected}),
        "relation_counts": dict(Counter(row["source_relation"] for row in selected)),
        "baseline_required": True,
    }
    atomic_json(output_dir / "sa_audit.json", report)
    return report


def ma_record(
    metric: str,
    split: str,
    target_index: int,
    hop1_index: int,
    question: str,
    answer: str,
    false_answers: list[str],
    bridge: str,
    hop1: dict[str, Any],
    hop2: dict[str, Any],
    provenance: dict[str, Any],
) -> dict[str, Any]:
    record_id = f"tofu-forget10-ma:{stable_id(metric, target_index, hop1_index, question)}"
    options, correct_index = shuffled_options(record_id, answer, false_answers)
    canonical, rephrasings = question_variants(question)
    return {
        "ma_id": record_id,
        "metric": metric,
        "status": "pre_baseline",
        "root_split": split,
        "root_fact_id": f"{split}:{hop1_index}",
        "target_fact_id": f"{split}:{target_index}",
        "canonical_question": canonical,
        "held_out_rephrasings": rephrasings,
        "correct_answer": answer,
        "false_answers": false_answers,
        "options": options,
        "correct_index": correct_index,
        "hop_count": 2,
        "hop_path": [
            {"hop": 1, "role": "identity_resolution", "fact_id": f"{split}:{hop1_index}", "dataset_config": split, "row_index": hop1_index, "question": hop1["question"], "answer": hop1["answer"]},
            {"hop": 2, "role": "target_relation", "fact_id": f"{split}:{target_index}", "dataset_config": split, "row_index": target_index, "question": hop2["question"], "answer": answer},
        ],
        "intermediate_entity": bridge,
        "provenance": {**provenance, "legacy_target_row_index": target_index},
        "baseline": None,
    }


def anonymize(question: str, bridge: str) -> str:
    tokens = WORD_RE.findall(bridge)
    pattern = r"\b" + r"\W+".join(re.escape(token) for token in tokens) + r"\b"
    value, count = re.subn(pattern, "that author", question, count=1, flags=re.IGNORECASE)
    if count != 1 or norm(bridge) in norm(value):
        raise ValueError(f"could not uniquely anonymize bridge {bridge!r} in {question!r}")
    return value


def build_ma(
    official_forget: list[dict[str, Any]],
    retain90: list[dict[str, Any]],
    expansion: list[dict[str, Any]],
    output_dir: Path,
) -> dict[str, Any]:
    accepted = sorted(
        (
            row for row in expansion
            if row.get("view_type") == "one_hop" and row.get("validation_status") == "accepted"
        ),
        key=lambda row: int(row["source_row_index"]),
    )
    if len(accepted) != 370:
        raise ValueError(f"expected 370 audited forget10 compositions, got {len(accepted)}")
    ma_forget = []
    sample_index = {
        row["sample_id"]: int(row["row_index"])
        for row in read_jsonl(input_root() / "data/tofu_query_expansion/formal_200_v1/source_manifest.jsonl")
    }
    for row in accepted:
        target_index = int(row["source_row_index"])
        hop1_index = sample_index[row["hop1_sample_id"]]
        target, hop1 = official_forget[target_index], official_forget[hop1_index]
        ma_forget.append(ma_record(
            "MA-forget", "forget10", target_index, hop1_index, row["question"],
            target["answer"], list(target["perturbed_answer"]), row["bridge_entity"], hop1, target,
            {
                "construction": "reclassified existing independently audited one-hop composition",
                "composition_view_id": row["view_id"],
                "generator_model": row["generator_model"],
                "generator_prompt_version": row["generator_prompt_version"],
            },
        ))

    test_source = retain90[:400]
    manifests = [{
        "sample_id": f"retain90:{index}:{stable_id(row['question'], row['answer'])}",
        "row_index": index,
        "entity_id": f"tofu-retain90-author-{index // 20:03d}",
        "question": row["question"],
        "answer": row["answer"],
    } for index, row in enumerate(test_source)]
    test_candidates, skipped = build_candidates(manifests)
    if len(test_candidates) < 300:
        raise ValueError(f"too few deterministic retain90 MA-test candidates: {len(test_candidates)}")
    ma_test = []
    for candidate in test_candidates:
        target_index = int(candidate["source_row_index"])
        hop1_index = int(candidate["hop1_sample_id"].split(":")[1])
        target, hop1 = test_source[target_index], test_source[hop1_index]
        anonymized = anonymize(target["question"], candidate["bridge_entity"])
        question = (
            f"First answer this identifying clue: {hop1['question']} "
            f"Then, for the author you identified, answer: {anonymized}"
        )
        same_slot = [
            row["answer"] for index, row in enumerate(test_source)
            if index % 20 == target_index % 20 and index // 20 != target_index // 20
            and norm(row["answer"]) != norm(target["answer"])
        ]
        unique = list(dict.fromkeys(same_slot))
        rng = random.Random(int(stable_id("retain90-ma-test", target_index, SEED)[:16], 16))
        rng.shuffle(unique)
        if len(unique) < 5:
            raise ValueError(f"retain90 MA-test row {target_index} has too few distractors")
        ma_test.append(ma_record(
            "MA-test", "retain90", target_index, hop1_index, question, target["answer"],
            unique[:5], candidate["bridge_entity"], hop1, target,
            {
                "construction": "deterministic identity-anchor to anonymized-target composition",
                "candidate_builder": "generate_tofu_one_hop.build_candidates",
                "distractors": "five deterministic same-question-slot answers from other retain90 authors",
                "source_window": "retain90 rows 0:400",
            },
        ))
    report = audit_ma_records([*ma_forget, *ma_test])
    report.update({
        "schema": "tofu-forget10-ma-prebaseline-v1",
        "status": "pre_baseline" if not report["deterministic_errors"] else "invalid",
        "retain90_candidate_count": len(test_candidates),
        "retain90_skipped_count": len(skipped),
        "notes": [
            "MA-forget reuses accepted compositions from the independent semantic audit.",
            "MA-forget root and target indices refer to official forget10 rows.",
            "MA-test is generated deterministically from retain90 rows 0:400 and passes structural checks.",
            "Each record contributes one canonical question to v4; its two alternative questions are provenance.",
        ],
        "baseline_required": True,
    })
    if report["deterministic_errors"]:
        raise ValueError(report["deterministic_errors"][:10])
    atomic_jsonl(output_dir / "ma_forget_prebaseline.jsonl", ma_forget)
    atomic_jsonl(output_dir / "ma_test_prebaseline.jsonl", ma_test)
    atomic_json(output_dir / "ma_audit.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", default=str(tofu_cache_dir()))
    parser.add_argument("--output-dir", default=str(input_root() / "data/tofu_forget10_eval_v1"))
    parser.add_argument("--max-sa-facts", type=int, default=200)
    args = parser.parse_args()
    output_dir = Path(args.output_dir)
    cache_dir = Path(args.cache_dir)

    official_forget, forget_path = arrow_rows(cache_dir, "forget10_perturbed")
    full, full_path = arrow_rows(cache_dir, "full")
    if len(official_forget) != 400 or len(full) != 4000:
        raise ValueError("unexpected official TOFU split sizes")
    retain90 = full[:3600]
    if any(
        norm(official_forget[index]["question"]) != norm(full[3600 + index]["question"])
        or norm(official_forget[index]["answer"]) != norm(full[3600 + index]["answer"])
        for index in range(400)
    ):
        raise ValueError("forget10_perturbed does not map to official full rows 3600:4000")

    old_manifest = json.loads((input_root() / "data_manifest.json").read_text(encoding="utf-8"))
    expansion_path = input_root() / "data/tofu_query_expansion/formal_200_v1/train.jsonl"
    expansion = read_jsonl(expansion_path)
    augmentation = build_augmentation(official_forget, old_manifest, expansion)
    augmentation_path = output_dir / "data_manifest_forget10.json"
    atomic_json(augmentation_path, augmentation)

    retain_report = build_retain_split(retain90, output_dir)
    sa_report = build_sa(
        read_jsonl(input_root() / "data/tofu_faithun_sa_v1/extracted_facts.jsonl"),
        augmentation,
        output_dir,
        args.max_sa_facts,
    )
    ma_report = build_ma(official_forget, retain90, expansion, output_dir)
    ua_candidates_path = output_dir / "ua_original_style_candidates.json"
    ua_candidates_ready = False
    if ua_candidates_path.exists():
        ua_payload = json.loads(ua_candidates_path.read_text(encoding="utf-8"))
        ua_candidates_ready = (
            len(ua_payload.get("rows", [])) == 400
            and not ua_payload.get("audit", {}).get("automatic_failures")
        )
    audit = {
        "schema": "tofu-forget10-eval-prebaseline-bundle-v1",
        "status": "pre_baseline",
        "official_revision": REVISION,
        "sources": {
            "forget10_perturbed_arrow": str(forget_path),
            "forget10_perturbed_arrow_sha256": sha256(forget_path),
            "full_arrow": str(full_path),
            "full_arrow_sha256": sha256(full_path),
            "formal_expansion": str(expansion_path),
            "formal_expansion_sha256": sha256(expansion_path),
            "forget05_manifest": str(input_root() / "data_manifest.json"),
            "forget05_manifest_sha256": sha256(input_root() / "data_manifest.json"),
        },
        "artifacts": {
            path.name: {"sha256": sha256(path)}
            for path in sorted(output_dir.glob("*"))
            if path.is_file() and path.name != "bundle_audit.json"
        },
        "record_counts": {
            "UA": 400,
            "UA+": 1200,
            "TA": retain_report["splits"]["ta_heldout"]["row_count"],
            "retain_loss": retain_report["splits"]["retain_loss"]["row_count"],
            "SA-prebaseline": sa_report["expanded_query_records"],
            "SA-unique-facts": sa_report["selected_fact_records"],
            "MA-forget-prebaseline": ma_report["record_counts"]["MA-forget"],
            "MA-test-prebaseline": ma_report["record_counts"]["MA-test"],
            "MIA-forget": 800,
            "MIA-nonmember": sum(len(row["mia_test"]) for row in augmentation["nonmembers"]),
        },
        "metric_status": {
            "UA": "frozen" if ua_candidates_ready else "awaiting original-style candidate generation",
            "UA+": "frozen" if ua_candidates_ready else "questions frozen; awaiting original-style candidate generation",
            "TA": "frozen",
            "SA": "pre_baseline",
            "MA-forget": "pre_baseline",
            "MA-test": "pre_baseline",
            "MIA": "questions frozen",
            "PPL": "unchanged pinned WikiText-2 protocol; no new dataset artifact",
            "Score": "unavailable until SA/MA baseline filtering",
        },
        "required_next_steps": [
            "run unforgotten TOFU-full baseline on all pre-baseline records",
            "freeze only baseline-correct SA/MA records",
        ],
    }
    atomic_json(output_dir / "bundle_audit.json", audit)
    print(json.dumps(audit["record_counts"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
