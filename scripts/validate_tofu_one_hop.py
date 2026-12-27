#!/usr/bin/env python3
"""Validate One-Hop records appended to the unified formal dataset."""
import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

BASE_VIEW_COUNT = 3600
BASE_TYPES = {"rephrase", "constraint", "mcq", "true_false", "fill_blank", "multilingual"}


def read_jsonl(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def expected_view_id(sample_id):
    return hashlib.sha256(f"{sample_id}|one_hop|0".encode()).hexdigest()


def _validate_structure(output_dir):
    train_path = output_dir / "train.jsonl"
    raw_lines = train_path.read_bytes().splitlines(keepends=True)
    records = [json.loads(line) for line in raw_lines]
    baseline, one_hop = records[:BASE_VIEW_COUNT], records[BASE_VIEW_COUNT:]
    manifests = {row["sample_id"]: row for row in read_jsonl(output_dir / "source_manifest.jsonl")}
    evidence = {row["sample_id"]: row for row in
                read_jsonl(output_dir / "one_hop_evidence_manifest.jsonl")}
    raw = read_jsonl(output_dir / "one_hop_raw_responses.jsonl")
    accepted_audits = {row["sample_id"] for row in raw
                       if row.get("record_type") == "semantic_audit"
                       and not row.get("audit_errors")}
    completed = {row["sample_id"] for row in
                 read_jsonl(output_dir / "one_hop_completed_source_ids.jsonl")}
    final_rejections = {row["sample_id"] for row in
                        read_jsonl(output_dir / "one_hop_rejected.jsonl")
                        if row.get("status") == "final_rejection"}
    skipped = {row["sample_id"] for row in
               read_jsonl(output_dir / "one_hop_skipped.jsonl")}
    errors = []
    if len(baseline) != BASE_VIEW_COUNT:
        errors.append("baseline_record_count_changed")
    if any(row.get("view_type") not in BASE_TYPES for row in baseline):
        errors.append("baseline_contains_non_baseline_view")
    base_sha = hashlib.sha256(b"".join(raw_lines[:BASE_VIEW_COUNT])).hexdigest()
    snapshot_path = output_dir / "one_hop_base_snapshot.json"
    if not snapshot_path.exists():
        errors.append("missing_one_hop_base_snapshot")
    else:
        snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))
        if snapshot.get("sha256") != base_sha:
            errors.append("baseline_sha256_changed")
    ids = [row.get("view_id") for row in records]
    if len(ids) != len(set(ids)):
        errors.append("duplicate_view_ids")
    seen_sources = set()
    for row in one_hop:
        sid = row.get("sample_id")
        if row.get("view_type") != "one_hop":
            errors.append(f"{sid}:non_one_hop_after_baseline")
            continue
        if sid in seen_sources:
            errors.append(f"{sid}:multiple_one_hop_views")
        seen_sources.add(sid)
        if sid not in accepted_audits:
            errors.append(f"{sid}:missing_accepted_semantic_audit")
        if sid not in manifests:
            errors.append(f"{sid}:unknown_source")
        if row.get("source_dataset_config") != "forget10_perturbed":
            errors.append(f"{sid}:wrong_source_config")
        if row.get("view_id") != expected_view_id(sid):
            errors.append(f"{sid}:unstable_view_id")
        if row.get("view_ordinal") != 0 or row.get("language") != "en":
            errors.append(f"{sid}:invalid_ordinal_or_language")
        if row.get("answer_semantics") != "same_fact_as_source_via_one_hop":
            errors.append(f"{sid}:wrong_answer_semantics")
        hop1, hop2 = row.get("hop1_sample_id"), row.get("hop2_sample_id")
        if hop2 != sid or hop1 == hop2:
            errors.append(f"{sid}:invalid_hop_ids")
        if row.get("supporting_sample_ids") != [hop1, hop2]:
            errors.append(f"{sid}:invalid_supporting_ids")
        if hop1 not in manifests or hop2 not in manifests:
            errors.append(f"{sid}:evidence_id_not_in_source_manifest")
        elif manifests[hop1]["entity_id"] != manifests[hop2]["entity_id"]:
            errors.append(f"{sid}:cross_entity_hops")
        item_evidence = evidence.get(sid)
        if not item_evidence:
            errors.append(f"{sid}:missing_evidence_manifest")
        elif (item_evidence["hop1"]["sample_id"] != hop1
              or item_evidence["hop2"]["sample_id"] != hop2
              or item_evidence["bridge_entity"] != row.get("bridge_entity")):
            errors.append(f"{sid}:evidence_manifest_mismatch")
        if not row.get("question", "").strip() or not row.get("answer", "").strip():
            errors.append(f"{sid}:empty_question_or_answer")
        if row.get("validation_status") != "accepted" or row.get("validation_reasons"):
            errors.append(f"{sid}:not_accepted")
    if seen_sources != completed:
        errors.append("completed_ids_do_not_match_one_hop_views")
    partitions = (completed, final_rejections, skipped)
    if any(left & right for i, left in enumerate(partitions)
           for right in partitions[i + 1:]):
        errors.append("source_outcome_partitions_overlap")
    if completed | final_rejections | skipped != set(manifests):
        errors.append("source_outcomes_do_not_cover_manifest")
    return {"accepted": not errors, "baseline_views": len(baseline),
        "one_hop_views": len(one_hop), "total_views": len(records),
        "view_type_counts": dict(Counter(row.get("view_type") for row in records)),
        "immutable_base_sha256": base_sha, "errors": errors}


EXPECTED_BASE_COUNTS = {"rephrase": 800, "constraint": 400, "mcq": 400,
    "true_false": 800, "fill_blank": 400, "multilingual": 800}
AUDIT_TRUE_FIELDS = {"accepted", "requires_both_facts", "relation_direction_valid",
    "introduces_no_external_facts", "not_constraint_surface_rewrite",
    "answer_preserves_target_fact", "bridge_is_unambiguous"}
WORD_RE = re.compile(r"[\w]+(?:[-'][\w]+)*", re.UNICODE)


def norm(text):
    return " ".join(token.casefold() for token in WORD_RE.findall(text or ""))


def validate(output_dir):
    """Also verify provenance, accepted audit pairing, and the API budget."""
    report = _validate_structure(output_dir)
    errors = report["errors"]
    load = lambda name: read_jsonl(output_dir / name)
    records, manifests_rows = load("train.jsonl"), load("source_manifest.jsonl")
    hops = records[BASE_VIEW_COUNT:]
    manifests = {row.get("sample_id"): row for row in manifests_rows}
    candidate_rows = load("one_hop_candidate_manifest.jsonl")
    candidates = {row.get("sample_id"): row for row in candidate_rows}
    evidence_rows = load("one_hop_evidence_manifest.jsonl")
    evidence = {row.get("sample_id"): row for row in evidence_rows}
    completed_rows = load("one_hop_completed_source_ids.jsonl")
    completed = {row.get("sample_id") for row in completed_rows}
    rejected = {row.get("sample_id") for row in load("one_hop_rejected.jsonl")
                if row.get("status") == "final_rejection"}
    skipped = {row.get("sample_id") for row in load("one_hop_skipped.jsonl")}
    raw = {}
    for item in load("one_hop_raw_responses.jsonl"):
        raw.setdefault((item.get("sample_id"), item.get("attempt")), {})[
            item.get("record_type")] = item
    if (len(manifests_rows), len(manifests), set(row.get("row_index")
            for row in manifests_rows)) != (400, 400, set(range(400))):
        errors.append("source_manifest_not_400_unique_ordered_sources")
    if len(candidate_rows) != len(candidates) or None in candidates:
        errors.append("duplicate_or_missing_candidate_ids")
    if len(evidence_rows) != len(evidence) or None in evidence:
        errors.append("duplicate_or_missing_evidence_ids")
    if dict(Counter(row.get("view_type") for row in records[:BASE_VIEW_COUNT])) \
            != EXPECTED_BASE_COUNTS:
        errors.append("baseline_view_type_counts_changed")
    exact_answers = rewritten_answers = 0
    for row in hops:
        sid = row.get("sample_id")
        hop1, hop2 = row.get("hop1_sample_id"), row.get("hop2_sample_id")
        if hop1 in manifests and hop2 in manifests:
            bridge = norm(row.get("bridge_entity"))
            checks = {
                "source_row_index_mismatch": row.get("source_row_index")
                    != manifests[hop2].get("row_index"),
                "bridge_not_in_hop1_answer": not bridge
                    or bridge not in norm(manifests[hop1].get("answer")),
                "bridge_not_in_hop2_question": bridge
                    not in norm(manifests[hop2].get("question")),
                "bridge_already_in_hop1_question": bridge
                    in norm(manifests[hop1].get("question")),
                "bridge_leaked_in_generated_question": bridge
                    in norm(row.get("question")),
            }
            errors.extend(f"{sid}:{name}" for name, failed in checks.items() if failed)
            if row.get("answer") == manifests[hop2].get("answer"):
                exact_answers += 1
            else:
                rewritten_answers += 1
        item = evidence.get(sid)
        if item and hop1 in manifests and hop2 in manifests:
            for name, source_id in (("hop1", hop1), ("hop2", hop2)):
                if any(item[name].get(field) != manifests[source_id].get(field)
                       for field in ("question", "answer")):
                    errors.append(f"{sid}:{name}_evidence_content_mismatch")
        candidate = candidates.get(sid)
        expected = {"hop1_sample_id": hop1, "hop2_sample_id": hop2,
            "bridge_entity": row.get("bridge_entity"),
            "hop1_question": manifests.get(hop1, {}).get("question"),
            "hop1_answer": manifests.get(hop1, {}).get("answer"),
            "hop2_question": manifests.get(hop2, {}).get("question"),
            "hop2_answer": manifests.get(hop2, {}).get("answer")}
        if not candidate or any(candidate.get(key) != value
                                for key, value in expected.items()):
            errors.append(f"{sid}:candidate_manifest_mismatch")
        accepted_pair = False
        for (raw_sid, _), attempt in raw.items():
            generation, audit = attempt.get("generation", {}), attempt.get("semantic_audit", {})
            parsed_generation, parsed_audit = generation.get("parsed", {}), audit.get("parsed", {})
            if (raw_sid == sid and not generation.get("deterministic_errors")
                    and not audit.get("audit_errors")
                    and all(parsed_audit.get(field) is True for field in AUDIT_TRUE_FIELDS)
                    and parsed_generation.get("question", "").strip() == row.get("question", "").strip()
                    and parsed_generation.get("answer", "").strip() == row.get("answer", "").strip()
                    and norm(parsed_generation.get("bridge_entity")) == norm(row.get("bridge_entity"))):
                accepted_pair = True
                break
        if not accepted_pair:
            errors.append(f"{sid}:final_view_not_backed_by_matching_accepted_audit")
    if len(completed_rows) != len(completed):
        errors.append("duplicate_completed_source_ids")
    if not completed <= set(candidates) or not rejected <= set(candidates):
        errors.append("processed_source_not_in_candidate_manifest")
    if set(candidates) | skipped != set(manifests) or set(candidates) & skipped:
        errors.append("candidate_and_skip_partitions_invalid")
    if set(evidence) != set(candidates):
        errors.append("evidence_ids_do_not_match_candidates")
    ledger = load("one_hop_api_budget_ledger.jsonl")
    spend = sum(float(row.get("estimated_cost_usd", 0.0)) for row in ledger)
    run_report = json.loads((output_dir / "one_hop_run_report.json").read_text())
    hard_budget = float(run_report.get("hard_budget_usd", 0.0))
    if hard_budget > 2.80 or spend > hard_budget + 1e-9:
        errors.append("one_hop_budget_exceeded")
    if abs(float(run_report.get("one_hop_spend_usd", -1)) - spend) > 1e-9:
        errors.append("run_report_spend_mismatch")
    if run_report.get("completed_total") != len(completed):
        errors.append("run_report_completed_total_mismatch")
    calls = {}
    for item in ledger:
        if item.get("call_id"):
            calls.setdefault(item["call_id"], []).append(item)
        elif item.get("record_type") not in (None, "legacy_unparsed_call_reserve"):
            errors.append("ledger_record_missing_call_id")
    for call_id, items in calls.items():
        counts = Counter(item.get("record_type") for item in items)
        if counts["reservation"] != 1 or counts["settlement"] + counts["unsettled_call"] != 1:
            errors.append(f"ledger_call_incomplete:{call_id}")
    report.update({"accepted": not errors, "exact_source_answers": exact_answers,
        "naturally_rewritten_answers": rewritten_answers,
        "candidate_sources": len(candidates), "completed_sources": len(completed),
        "final_rejections": len(rejected), "skipped_sources": len(skipped),
        "one_hop_spend_usd": spend, "hard_budget_usd": hard_budget})
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output_dir", type=Path, nargs="?",
                        default=Path("data/tofu_query_expansion/formal_200_v1"))
    args = parser.parse_args()
    report = validate(args.output_dir)
    (args.output_dir / "one_hop_validation_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["accepted"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
