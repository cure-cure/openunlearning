#!/usr/bin/env python3
"""Idempotently reuse an accepted pilot as a production dataset seed."""
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


def read_jsonl(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def canonical(record):
    return json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def append_jsonl(path, records):
    records = list(records)
    if not records:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")


def merge_unique(target_path, incoming, key):
    existing = read_jsonl(target_path)
    indexed = {}
    for record in existing:
        value = record[key]
        if value in indexed and canonical(indexed[value]) != canonical(record):
            raise ValueError(f"conflicting existing {key}: {value}")
        indexed[value] = record
    additions = []
    for record in incoming:
        value = record[key]
        if value in indexed:
            if canonical(indexed[value]) != canonical(record):
                raise ValueError(f"conflicting reused {key}: {value}")
            continue
        indexed[value] = record
        additions.append(record)
    append_jsonl(target_path, additions)
    return len(existing), len(additions)


def seed(reuse_dir, output_dir, expected_sources):
    report_path = reuse_dir / "validation_report.json"
    if not report_path.exists():
        raise ValueError("reuse dataset has no validation_report.json")
    report = json.loads(report_path.read_text())
    if not report.get("accepted") or report.get("sources") != expected_sources:
        raise ValueError("reuse dataset is not an accepted expected-size pilot")

    views = read_jsonl(reuse_dir / "train.jsonl")
    manifests = read_jsonl(reuse_dir / "source_manifest.jsonl")
    completed = read_jsonl(reuse_dir / "completed_source_ids.jsonl")
    source_ids = {row["sample_id"] for row in manifests}
    if len(source_ids) != expected_sources:
        raise ValueError("reuse manifest has duplicate or unexpected source count")
    if {row["sample_id"] for row in completed} != source_ids:
        raise ValueError("reuse completed IDs do not exactly match manifests")
    if {row["sample_id"] for row in views} != source_ids:
        raise ValueError("reuse views do not exactly cover manifests")
    view_ids = [row["view_id"] for row in views]
    if len(view_ids) != len(set(view_ids)):
        raise ValueError("reuse dataset contains duplicate view IDs")

    output_dir.mkdir(parents=True, exist_ok=True)
    _, added_views = merge_unique(output_dir / "train.jsonl", views, "view_id")
    _, added_sources = merge_unique(
        output_dir / "source_manifest.jsonl", manifests, "sample_id")
    merge_unique(output_dir / "completed_source_ids.jsonl", completed, "sample_id")

    corrections = read_jsonl(reuse_dir / "manual_corrections.jsonl")
    if any(row.get("semantic_change") is not False or row.get("api_called") is not False
           for row in corrections):
        raise ValueError("reuse corrections are not zero-API orthography-only")
    provenance = {
        "record_type": "pilot_reuse",
        "reuse_dir": str(reuse_dir),
        "validation_report_sha256": hashlib.sha256(report_path.read_bytes()).hexdigest(),
        "source_ids": sorted(source_ids),
        "sources": len(source_ids),
        "views": len(views),
        "manual_corrections": corrections,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    provenance_path = output_dir / "reuse_manifest.json"
    if provenance_path.exists():
        old = json.loads(provenance_path.read_text())
        for field in ("reuse_dir", "validation_report_sha256", "source_ids", "sources", "views"):
            if old.get(field) != provenance[field]:
                raise ValueError(f"conflicting reuse provenance field: {field}")
    else:
        provenance_path.write_text(
            json.dumps(provenance, ensure_ascii=False, indent=2) + "\n")
    return {"reused_sources": len(source_ids), "reused_views": len(views),
            "added_sources": added_sources, "added_views": added_views}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("reuse_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--expected-sources", type=int, default=20)
    args = parser.parse_args()
    print(json.dumps(seed(args.reuse_dir, args.output_dir, args.expected_sources), indent=2))


if __name__ == "__main__":
    main()
