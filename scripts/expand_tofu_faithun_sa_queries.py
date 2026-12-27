#!/usr/bin/env python3
"""Expand each frozen TOFU SA fact into its four pre-authored query variants."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from tofu_paths import input_root, cache_dir as tofu_cache_dir
from typing import Any


ROOT = Path(__file__).resolve().parents[1]


def normalize(text: str) -> str:
    return " ".join(str(text).casefold().strip().split())


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default=str(input_root() / "data/tofu_faithun_sa_v1/sa_prebaseline.jsonl"))
    parser.add_argument("--output-dir", default=str(input_root() / "data/tofu_faithun_sa_expanded_v2"))
    args = parser.parse_args()

    source = Path(args.source)
    output_dir = Path(args.output_dir)
    source_rows = read_jsonl(source)
    if len(source_rows) != 37:
        raise ValueError(f"expected 37 frozen SA facts, got {len(source_rows)}")

    expanded: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for row in source_rows:
        base_id = str(row["sa_id"])
        questions = [row["canonical_question"], *row["held_out_rephrasings"]]
        if len(questions) != 4 or len({normalize(q) for q in questions}) != 4:
            raise ValueError(f"{base_id} must have four unique frozen questions")
        for variant_index, question in enumerate(questions):
            digest = hashlib.sha256(f"{base_id}:query:{variant_index}".encode()).hexdigest()
            value = dict(row)
            value.update({
                "sa_id": f"tofu-sa-query:{digest}",
                "sa_fact_id": base_id,
                "status": "pre_baseline",
                "query_variant_index": variant_index,
                "option_selection_id": base_id,
                "canonical_question": question,
                "held_out_rephrasings": [q for index, q in enumerate(questions) if index != variant_index],
                "baseline": None,
            })
            if value["sa_id"] in seen_ids:
                raise ValueError(f"duplicate expanded SA id {value['sa_id']}")
            seen_ids.add(value["sa_id"])
            expanded.append(value)

    if len(expanded) != 148:
        raise AssertionError(f"expected 148 expanded SA queries, got {len(expanded)}")
    report = {
        "schema": "tofu-faithun-sa-expanded-v2",
        "status": "pre_baseline",
        "source": str(source.resolve()),
        "source_sha256": sha256(source),
        "source_fact_records": len(source_rows),
        "query_variants_per_fact": 4,
        "expanded_query_records": len(expanded),
        "unique_target_facts": len({row["target_fact_id"] for row in expanded}),
        "unique_target_subjects": len({row["target_subject_id"] for row in expanded}),
        "option_policy": "all variants of one fact share the same deterministic two distractors and option order",
        "baseline_required": True,
    }
    write_jsonl(output_dir / "sa_candidates.jsonl", expanded)
    write_jsonl(output_dir / "sa_prebaseline.jsonl", expanded)
    write_json(output_dir / "sa_audit.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
