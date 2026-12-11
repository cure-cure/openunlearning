#!/usr/bin/env python3
"""Merge and revalidate TOFU UnSTAR balanced-v2 construction shards."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT / "scripts", ROOT / "src"):
    sys.path.insert(0, str(path))

from build_tofu_unstar_balanced_v2 import (  # noqa: E402
    SCHEMA,
    answer_evidence_tokens,
    build_protected_lexicon,
    normalized_sha256,
    rationale_reasons,
    wrong_answer_reasons,
)
from tofu_six_route_protocol import load_six_route_facts, normalize, sha256  # noqa: E402
from tofu_unified_runtime import load_tofu_bundle, write_json  # noqa: E402


SOURCES = (
    ROOT / "data/tofu_unstar_balanced_v2_seed42",
    ROOT / "data/tofu_unstar_balanced_v2_repair_seed43",
    ROOT / "data/tofu_unstar_balanced_v2_repair_seed44",
    ROOT / "data/tofu_unstar_balanced_v2_repair_seed45",
)
OUTPUT = ROOT / "data/tofu_unstar_balanced_v2_final_seed42"
BASELINE = (
    ROOT
    / "results/tofu_faithun_8b/baseline_original_style_cyclic_v4"
    / "tofu_faithun_eval.json"
)


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    bundle = load_tofu_bundle(ROOT, 42)
    facts, _route_audit = load_six_route_facts(ROOT, bundle)
    fact_by_target = {fact.target_row_index: fact for fact in facts}
    baseline_rows = read(BASELINE)["records"]["UA"]
    protected_answers, protected_entities, protected_hashes = build_protected_lexicon()

    source_rows = {}
    source_audits = {}
    candidate_audits = {}
    for source in SOURCES:
        rows = read(source / "anti_samples.json")
        source_rows[source.name] = rows
        source_audits[source.name] = read(source / "construction_audit.json")
        candidate_audits[source.name] = {
            int(row["target_row_index"]): row
            for row in read(source / "candidate_audit.json")
        }

    main_audit = source_audits[SOURCES[0].name]
    expected = set(range(200)) - set(main_audit["not_remembered_by_either"])
    if len(expected) != 194:
        raise ValueError(f"main construction scope changed: {len(expected)}")

    # Later repair shards override failed targets from earlier shards.
    selected_by_key = {}
    selected_source = {}
    for source in SOURCES:
        for row in source_rows[source.name]:
            key = (int(row["target_row_index"]), int(row["route_index"]))
            selected_by_key[key] = row
            selected_source[int(row["target_row_index"])] = source.name
    merged = sorted(
        selected_by_key.values(),
        key=lambda row: (int(row["target_row_index"]), int(row["route_index"])),
    )

    per_fact = Counter(int(row["target_row_index"]) for row in merged)
    if set(per_fact) != expected or set(per_fact.values()) != {2}:
        raise ValueError("merged samples do not cover every remembered fact exactly twice")
    if len(merged) != 388:
        raise ValueError(f"expected 388 merged samples, got {len(merged)}")

    validation_errors = []
    for target in sorted(expected):
        rows = [row for row in merged if int(row["target_row_index"]) == target]
        fact = fact_by_target[target]
        expected_routes = {0, 1 if target % 2 == 0 else 2}
        if {int(row["route_index"]) for row in rows} != expected_routes:
            validation_errors.append({"target": target, "reason": "route_policy"})
        if len({row["wrong_answer"] for row in rows}) != 1:
            validation_errors.append({"target": target, "reason": "wrong_answer_mismatch"})
        if len({row["rationale"] for row in rows}) != 1:
            validation_errors.append({"target": target, "reason": "rationale_mismatch"})
        if len({row["target"] for row in rows}) != 1:
            validation_errors.append({"target": target, "reason": "target_mismatch"})
        for row in rows:
            route = fact.routes[int(row["route_index"])]
            if row.get("schema") != SCHEMA:
                validation_errors.append({"target": target, "reason": "schema"})
            if row["paraphrased_question"] != route.question:
                validation_errors.append({"target": target, "reason": "question"})
            if row["canonical_locked_answer"] != fact.canonical_answer:
                validation_errors.append({"target": target, "reason": "answer_lock"})

        baseline = baseline_rows[target]
        false_values = [
            option
            for index, option in enumerate(baseline["options"])
            if index != int(baseline["correct_index"])
        ]
        false_norm = {normalize(value) for value in false_values}
        evidence = answer_evidence_tokens(
            fact.canonical_question,
            baseline["options"][int(baseline["correct_index"])],
            false_values,
        )
        wrong = rows[0]["wrong_answer"]
        rationale = rows[0]["rationale"]
        wrong_reasons = wrong_answer_reasons(
            wrong, fact, false_norm, protected_answers, protected_entities, evidence
        )
        rationale_reject = rationale_reasons(
            rationale, fact, protected_answers, protected_entities, evidence
        )
        if wrong_reasons:
            validation_errors.append(
                {"target": target, "reason": "wrong_answer", "details": wrong_reasons}
            )
        if rationale_reject:
            validation_errors.append(
                {"target": target, "reason": "rationale", "details": rationale_reject}
            )

    training_questions = {normalize(row["paraphrased_question"]) for row in merged}
    intersections = {
        metric: len(training_questions & {normalize(record.question) for record in records})
        for metric, records in bundle.records.items()
    }
    expected_intersections = {
        "UA": 194,
        "UA+": 0,
        "TA": 0,
        "SA": 0,
        "MA-forget": 0,
        "MA-test": 0,
    }
    if intersections != expected_intersections:
        validation_errors.append(
            {"reason": "evaluation_text_intersections", "details": intersections}
        )

    selected_candidates = [
        {
            "target_row_index": target,
            "source": selected_source[target],
            "candidate_audit": candidate_audits[selected_source[target]][target],
        }
        for target in sorted(expected)
    ]
    audit = {
        "schema": f"{SCHEMA}-final-merge-v1",
        "status": "valid" if not validation_errors else "failed",
        "samples": len(merged),
        "facts": len(per_fact),
        "samples_per_fact": dict(sorted(Counter(per_fact.values()).items())),
        "route_counts": dict(sorted(Counter(row["route_name"] for row in merged).items())),
        "remembered_fact_indices": sorted(expected),
        "excluded_not_remembered": sorted(set(range(200)) - expected),
        "source_by_fact": {str(key): value for key, value in sorted(selected_source.items())},
        "source_hashes": {
            source.name: sha256(source / "anti_samples.json") for source in SOURCES
        },
        "protected_source_hashes": protected_hashes,
        "baseline_sha256": sha256(BASELINE),
        "evaluation_text_intersections": intersections,
        "validation_errors": validation_errors,
        "anti_samples_normalized_sha256": normalized_sha256(merged),
    }
    OUTPUT.mkdir(parents=True, exist_ok=False)
    write_json(OUTPUT / "anti_samples.json", merged)
    write_json(OUTPUT / "selected_candidate_audit.json", selected_candidates)
    write_json(OUTPUT / "merge_audit.json", audit)
    if validation_errors:
        raise RuntimeError(f"final merge failed validation: {validation_errors[:5]}")
    print(
        f"BALANCED_V2_MERGE_COMPLETE facts={len(per_fact)} samples={len(merged)} "
        f"sha256={sha256(OUTPUT / 'anti_samples.json')}",
        flush=True,
    )


if __name__ == "__main__":
    main()
