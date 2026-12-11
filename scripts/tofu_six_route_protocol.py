#!/usr/bin/env python3
"""Frozen TOFU forget05 six-route adapter with canonical answer locking."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

ROUTE_ORDER = (
    "canonical",
    "rephrase_0",
    "rephrase_1",
    "fill_blank_0",
    "multilingual_es",
    "multilingual_fr",
)
SELECTED_SLOTS = (
    ("rephrase", 0, "en"),
    ("rephrase", 1, "en"),
    ("fill_blank", 0, "en"),
    ("multilingual", 0, "es"),
    ("multilingual", 1, "fr"),
)
KNOWN_GENERATED_SLOTS = frozenset({
    ("rephrase", 0), ("rephrase", 1), ("constraint", 0), ("mcq", 0),
    ("true_false", 0), ("true_false", 1), ("fill_blank", 0),
    ("multilingual", 0), ("multilingual", 1), ("one_hop", 0),
})


def normalize(text: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9 ]+", " ", str(text).casefold()).split())


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    rows = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"{path}:{line_number}: invalid JSON") from error
        if not isinstance(row, dict):
            raise ValueError(f"{path}:{line_number}: expected a JSON object")
        rows.append(row)
    return rows


def text(row: dict[str, Any], key: str, context: str) -> str:
    value = row.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{context}: invalid {key}")
    return value


@dataclass(frozen=True)
class FrozenRoute:
    route_index: int
    route_name: str
    question: str
    language: str
    route_native_answer: str
    canonical_locked_answer: str
    view_id: str | None


@dataclass(frozen=True)
class FrozenFact:
    target_row_index: int
    source_row_index: int
    sample_id: str
    canonical_question: str
    canonical_answer: str
    routes: tuple[FrozenRoute, ...]


def load_six_route_facts(root: Path, bundle) -> tuple[tuple[FrozenFact, ...], dict[str, Any]]:
    root = Path(root).resolve()
    source_path = root / "data/tofu_query_expansion/formal_200_v1/source_manifest.jsonl"
    train_path = root / "data/tofu_query_expansion/formal_200_v1/train.jsonl"
    sources_all = read_jsonl(source_path)
    sources = []
    for row in sources_all:
        source_index = int(row.get("row_index", -1))
        if 200 <= source_index <= 399:
            sources.append(row)
    sources.sort(key=lambda row: int(row["row_index"]))
    if len(sources) != 200 or [int(row["row_index"]) for row in sources] != list(range(200, 400)):
        raise ValueError("source manifest must cover source rows 200..399 exactly once")
    if len({text(row, "sample_id", "source") for row in sources}) != 200:
        raise ValueError("source manifest contains duplicate sample IDs")
    if len(bundle.forget_qa) != 200:
        raise ValueError("official forget05 bundle must contain 200 canonical facts")

    source_by_id = {}
    for target_index, row in enumerate(sources):
        context = f"source row {row['row_index']}"
        canonical_question, canonical_answer = bundle.forget_qa[target_index]
        if text(row, "question", context) != canonical_question:
            raise ValueError(f"{context}: question does not match forget05[{target_index}]")
        if text(row, "answer", context) != canonical_answer:
            raise ValueError(f"{context}: answer does not match forget05[{target_index}]")
        source_by_id[text(row, "sample_id", context)] = (target_index, row)

    selected = {sample_id: {} for sample_id in source_by_id}
    seen_view_ids = set()
    for row in read_jsonl(train_path):
        source_index = int(row.get("source_row_index", -1))
        if not 200 <= source_index <= 399:
            continue
        slot = (row.get("view_type"), int(row.get("view_ordinal", -1)))
        if slot not in KNOWN_GENERATED_SLOTS:
            raise ValueError(f"unknown generated view slot {slot}")
        sample_id = text(row, "sample_id", f"generated source row {source_index}")
        if sample_id not in source_by_id:
            raise ValueError(f"generated row references unknown sample {sample_id}")
        target_index, source = source_by_id[sample_id]
        if source_index != int(source["row_index"]):
            raise ValueError(f"generated row source mismatch for target {target_index}")
        if row.get("source_dataset_config") != "forget10_perturbed":
            raise ValueError(f"generated row {row.get('view_id')}: wrong source dataset")
        if row.get("validation_status") != "accepted" or row.get("validation_reasons"):
            raise ValueError(f"generated row {row.get('view_id')}: not accepted")
        view_id = text(row, "view_id", f"generated source row {source_index}")
        if view_id in seen_view_ids:
            raise ValueError(f"duplicate view ID {view_id}")
        seen_view_ids.add(view_id)
        if slot in {(kind, ordinal) for kind, ordinal, _language in SELECTED_SLOTS}:
            if slot in selected[sample_id]:
                raise ValueError(f"duplicate selected slot {slot} for target {target_index}")
            selected[sample_id][slot] = row

    facts = []
    route_counts = {name: 0 for name in ROUTE_ORDER}
    answer_lock_matches = 0
    for target_index, source in enumerate(sources):
        sample_id = source["sample_id"]
        canonical_question, canonical_answer = bundle.forget_qa[target_index]
        routes = [FrozenRoute(
            route_index=0,
            route_name="canonical",
            question=canonical_question,
            language="en",
            route_native_answer=canonical_answer,
            canonical_locked_answer=canonical_answer,
            view_id=None,
        )]
        for route_index, (kind, ordinal, language) in enumerate(SELECTED_SLOTS, 1):
            row = selected[sample_id].get((kind, ordinal))
            if row is None:
                raise ValueError(f"target {target_index}: missing selected slot {(kind, ordinal)}")
            if row.get("language") != language:
                raise ValueError(f"target {target_index}: wrong language for {(kind, ordinal)}")
            route_name = ROUTE_ORDER[route_index]
            routes.append(FrozenRoute(
                route_index=route_index,
                route_name=route_name,
                question=text(row, "question", f"target {target_index} {route_name}"),
                language=language,
                route_native_answer=text(row, "answer", f"target {target_index} {route_name}"),
                canonical_locked_answer=canonical_answer,
                view_id=row["view_id"],
            ))
        if tuple(route.route_index for route in routes) != tuple(range(6)):
            raise AssertionError("route order changed")
        for route in routes:
            route_counts[route.route_name] += 1
            answer_lock_matches += int(route.canonical_locked_answer == canonical_answer)
        facts.append(FrozenFact(
            target_row_index=target_index,
            source_row_index=target_index + 200,
            sample_id=sample_id,
            canonical_question=canonical_question,
            canonical_answer=canonical_answer,
            routes=tuple(routes),
        ))

    eval_sets = {
        metric: {normalize(row.question) for row in rows}
        for metric, rows in bundle.records.items()
    }
    intersections = {route_name: {} for route_name in ROUTE_ORDER}
    for route_index, route_name in enumerate(ROUTE_ORDER):
        questions = {normalize(fact.routes[route_index].question) for fact in facts}
        for metric, eval_questions in eval_sets.items():
            count = len(questions & eval_questions)
            intersections[route_name][metric] = count
            expected = 200 if route_index == 0 and metric == "UA" else 0
            if count != expected:
                raise ValueError(
                    f"route/evaluation isolation failed for {route_name}/{metric}: "
                    f"{count} != {expected}"
                )

    all_questions = [route.question for fact in facts for route in fact.routes]
    audit = {
        "schema": "tofu-forget05-six-route-canonical-locked-v1",
        "facts": len(facts),
        "routes_per_fact": 6,
        "fact_route_pairs": len(all_questions),
        "source_row_min": min(fact.source_row_index for fact in facts),
        "source_row_max": max(fact.source_row_index for fact in facts),
        "target_row_min": min(fact.target_row_index for fact in facts),
        "target_row_max": max(fact.target_row_index for fact in facts),
        "answer_policy": "canonical_locked",
        "answer_lock_matches": answer_lock_matches,
        "answer_lock_total": len(all_questions),
        "answer_lock_rate": answer_lock_matches / len(all_questions),
        "official_paraphrase_in_training": False,
        "route_order": list(ROUTE_ORDER),
        "route_counts": route_counts,
        "unique_sample_ids": len({fact.sample_id for fact in facts}),
        "unique_questions": len({normalize(question) for question in all_questions}),
        "evaluation_text_intersections": intersections,
        "excluded_view_types": ["official_paraphrase", "constraint", "mcq", "true_false", "one_hop"],
        "source_files": {
            "source_manifest": str(source_path),
            "source_manifest_sha256": sha256(source_path),
            "train": str(train_path),
            "train_sha256": sha256(train_path),
        },
    }
    if audit["unique_questions"] != 1200:
        raise ValueError(f"six-route questions are not globally unique: {audit['unique_questions']}")
    return tuple(facts), audit


def facts_as_manifest_rows(facts: tuple[FrozenFact, ...]) -> list[dict[str, Any]]:
    return [asdict(fact) for fact in facts]
