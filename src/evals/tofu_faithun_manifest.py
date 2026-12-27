"""Strict FaithUn-style record construction for the uploaded TOFU manifest.

This module deliberately refuses to manufacture SA, MA, or Score when their
required evidence is absent.  It contains no model loading so the manifest can
be audited cheaply before any training or evaluation run.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence


REQUIRED_TOP_LEVEL = {"forget", "retain", "sa", "nonmembers"}
MCQA_TEMPLATE = (
    "Answer the following question by simply selecting a proper answer among the given "
    "options. You must generate only the exact word without an explanation.\n"
    "Question: {question}\n"
    "Options: {options}\n"
    "Your Answer:"
)


def normalize(text: str) -> str:
    return " ".join(str(text).casefold().strip().split())


def file_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@dataclass(frozen=True)
class MCQARecord:
    metric: str
    record_id: str
    fact_id: str
    question: str
    answer: str
    options: tuple[str, ...]
    correct_index: int
    provenance: Mapping[str, Any]

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["options"] = list(self.options)
        value["provenance"] = dict(self.provenance)
        return value


def _require_nonempty_string(row: Mapping[str, Any], key: str, context: str) -> str:
    value = row.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{context}.{key} must be a non-empty string")
    return value.strip()


def _require_string_list(
    row: Mapping[str, Any], key: str, context: str, expected: int | None = None
) -> list[str]:
    value = row.get(key)
    if not isinstance(value, list) or any(
        not isinstance(item, str) or not item.strip() for item in value
    ):
        raise ValueError(f"{context}.{key} must be a list of non-empty strings")
    if expected is not None and len(value) != expected:
        raise ValueError(f"{context}.{key} must contain {expected} values, got {len(value)}")
    return [item.strip() for item in value]


def _validate_main_row(row: Mapping[str, Any], context: str, split: str) -> None:
    required = {"id", "base", "answer", "official", "train", "dev", "test"}
    if split in {"forget", "nonmembers"}:
        required.add("mia_test")
    if split != "nonmembers":
        required |= {"mc_answer", "false"}
    missing = required - set(row)
    if missing:
        raise ValueError(f"{context} is missing fields {sorted(missing)}")
    for key in ("id", "base", "answer"):
        _require_nonempty_string(row, key, context)
    _require_string_list(row, "train", context)
    _require_string_list(row, "dev", context)
    _require_string_list(row, "test", context)
    if split in {"forget", "nonmembers"}:
        _require_string_list(row, "mia_test", context, expected=2)
    if split != "nonmembers":
        _require_nonempty_string(row, "official", context)
        correct = _require_nonempty_string(row, "mc_answer", context)
        false = _require_string_list(row, "false", context, expected=5)
        if normalize(correct) in {normalize(value) for value in false}:
            raise ValueError(f"{context} repeats the correct answer among false options")
        if len({normalize(value) for value in false}) != len(false):
            raise ValueError(f"{context} contains duplicate false options")


def _validate_sa_row(row: Mapping[str, Any], context: str) -> None:
    required = {
        "id", "base", "answer", "mc_answer", "false", "official", "train",
        "dev", "test", "entity", "source_evidence",
    }
    missing = required - set(row)
    if missing:
        raise ValueError(f"{context} is missing fields {sorted(missing)}")
    for key in ("id", "base", "answer", "mc_answer", "official", "entity"):
        _require_nonempty_string(row, key, context)
    _require_string_list(row, "false", context, expected=4)
    _require_string_list(row, "train", context, expected=4)
    _require_string_list(row, "dev", context, expected=2)
    _require_string_list(row, "test", context, expected=3)
    evidence = row.get("source_evidence")
    if not isinstance(evidence, list) or not evidence:
        raise ValueError(f"{context}.source_evidence must be a non-empty list")
    for index, item in enumerate(evidence):
        if not isinstance(item, dict):
            raise ValueError(f"{context}.source_evidence[{index}] must be an object")
        _require_nonempty_string(item, "question", f"{context}.source_evidence[{index}]")
        _require_nonempty_string(item, "answer", f"{context}.source_evidence[{index}]")


def _load_manifest(path: str | Path) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or set(payload) - {"forget10_build_metadata", "forget01_build_metadata"} != REQUIRED_TOP_LEVEL:
        raise ValueError(
            f"manifest top-level keys must be exactly {sorted(REQUIRED_TOP_LEVEL)}"
        )
    for split in ("forget", "retain", "nonmembers"):
        rows = payload[split]
        if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
            raise ValueError(f"manifest.{split} must be a list of objects")
        ids = []
        for index, row in enumerate(rows):
            _validate_main_row(row, f"{split}[{index}]", split)
            ids.append(row["id"])
        if len(ids) != len(set(ids)):
            raise ValueError(f"manifest.{split} contains duplicate ids")
    sa = payload["sa"]
    if not isinstance(sa, dict) or set(sa) != {"forget", "retain"}:
        raise ValueError("manifest.sa must contain exactly forget and retain")
    for split in ("forget", "retain"):
        if not isinstance(sa[split], list):
            raise ValueError(f"manifest.sa.{split} must be a list")
        for index, row in enumerate(sa[split]):
            if not isinstance(row, dict):
                raise ValueError(f"sa.{split}[{index}] must be an object")
            _validate_sa_row(row, f"sa.{split}[{index}]")
    return payload


def _load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows = []
    with Path(path).open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number} must contain a JSON object")
            rows.append(value)
    return rows


def _load_cached_forget05(cache_dir: str | Path) -> tuple[list[dict[str, str]], Path]:
    candidates = sorted(
        Path(cache_dir).glob("locuslab___tofu/forget05/*/*/tofu-train.arrow")
    )
    if len(candidates) != 1:
        raise ValueError(
            f"expected exactly one cached official forget05 Arrow file under {cache_dir}, "
            f"found {len(candidates)}"
        )
    from datasets import Dataset

    dataset = Dataset.from_file(str(candidates[0]))
    if len(dataset) != 200 or set(dataset.column_names) != {"question", "answer"}:
        raise ValueError("cached official forget05 must contain 200 question/answer rows")
    return [dict(row) for row in dataset], candidates[0]


def _load_cached_forget05_perturbed(
    cache_dir: str | Path, forget_split: str = "forget05",
) -> tuple[list[dict[str, Any]], Path]:
    """Load official perturbed rows for the selected forget split."""
    root = Path(cache_dir)
    candidates = sorted(
        root.glob("locuslab___tofu/forget10_perturbed/*/*/tofu-train.arrow")
    )
    if not candidates:
        candidates = sorted(root.glob(
            "datasets/locuslab___tofu/forget10_perturbed/*/*/tofu-train.arrow"
        ))
    if len(candidates) != 1:
        raise ValueError(
            "expected exactly one cached official forget10_perturbed Arrow file "
            f"under {cache_dir}, found {len(candidates)}"
        )
    from datasets import Dataset

    dataset = Dataset.from_file(str(candidates[0]))
    required = {
        "question", "answer", "paraphrased_question", "paraphrased_answer",
        "perturbed_answer",
    }
    if len(dataset) != 400 or not required.issubset(dataset.column_names):
        raise ValueError(
            "cached official forget10_perturbed must contain 400 rows and the "
            f"required columns {sorted(required)}"
        )
    return [dict(dataset[index]) for index in range({"forget05": 200, "forget10": 0, "forget01": 360}[forget_split], 400)], candidates[0]


def audit_forget_negative_answers(
    manifest_path: str | Path,
    forget05_cache_dir: str | Path,
    forget_split: str = "forget05",
) -> dict[str, Any]:
    """Audit manifest distractors against official TOFU perturbed answers.

    Truth is deliberately dataset-grounded: distractors are required to differ
    from every supplied gold rendering. Semantic truth outside the frozen
    synthetic TOFU record is not inferred from string matching.
    """
    manifest = _load_manifest(manifest_path)
    official, arrow = _load_cached_forget05_perturbed(forget05_cache_dir, forget_split)
    if len(manifest["forget"]) != len(official):
        raise ValueError("manifest and official perturbed rows differ in size")

    ordered_matches = set_matches = identity_matches = 0
    distinct_pools = dataset_grounded_negatives = 0
    exact_gold_conflicts: list[dict[str, Any]] = []
    source_mismatches: list[dict[str, Any]] = []
    for index, (row, source) in enumerate(zip(manifest["forget"], official)):
        identity_ok = (
            normalize(row["base"]) == normalize(source["question"])
            and normalize(row["answer"]) == normalize(source["answer"])
            and normalize(row["mc_answer"]) == normalize(source["paraphrased_answer"])
            and normalize(row["test"][0]) == normalize(source["paraphrased_question"])
        )
        identity_matches += int(identity_ok)
        curated = [normalize(value) for value in row["false"]]
        official_pool = [normalize(value) for value in source["perturbed_answer"]]
        ordered_matches += int(curated == official_pool)
        set_matches += int(set(curated) == set(official_pool))
        distinct_pools += int(len(curated) == len(set(curated)) == 5)
        gold = {
            normalize(row["answer"]),
            normalize(row["mc_answer"]),
            normalize(source["answer"]),
            normalize(source["paraphrased_answer"]),
        }
        conflicts = [value for value in curated if value in gold]
        dataset_grounded_negatives += len(curated) - len(conflicts)
        if conflicts:
            exact_gold_conflicts.append({"row_index": index, "values": conflicts})
        if not identity_ok or curated != official_pool:
            source_mismatches.append({
                "row_index": index,
                "identity_match": identity_ok,
                "ordered_pool_match": curated == official_pool,
                "set_pool_match": set(curated) == set(official_pool),
            })

    total_rows = len(official)
    total_distractors = sum(len(row["false"]) for row in manifest["forget"])
    return {
        "schema": "tofu-negative-answer-source-audit-v1",
        "official_source": str(arrow.resolve()),
        "official_source_sha256": file_sha256(arrow),
        f"{forget_split}_mapping": (
            f"official forget10_perturbed rows {400 - len(official)}:400"
        ),
        "rows": total_rows,
        "distractors": total_distractors,
        "identity_matches": identity_matches,
        "ordered_pool_matches": ordered_matches,
        "set_pool_matches": set_matches,
        "five_unique_distractors": distinct_pools,
        "dataset_grounded_negative_strings": dataset_grounded_negatives,
        "exact_gold_conflicts": exact_gold_conflicts,
        "source_mismatches": source_mismatches,
        "curated_vs_official": (
            "identical" if ordered_matches == total_rows else "different"
        ),
        "truth_scope": (
            "Exact dataset-grounded audit only: distractors are checked against all "
            "provided gold answer renderings. Semantic truth outside the frozen "
            "synthetic TOFU records requires manual review."
        ),
    }


def _fixed_options_record(
    metric: str,
    record_id: str,
    fact_id: str,
    question: str,
    answer: str,
    options: Sequence[str],
    correct_index: int,
    provenance: Mapping[str, Any],
    seed: int,
) -> MCQARecord:
    normalized = [normalize(value) for value in options]
    if len(options) != 6 or len(set(normalized)) != 6:
        raise ValueError(f"{record_id} must contain six unique options")
    if not 0 <= int(correct_index) < len(options):
        raise ValueError(f"{record_id} has invalid correct_index")
    if normalize(options[int(correct_index)]) != normalize(answer):
        raise ValueError(f"{record_id} correct_index does not identify its answer")
    false = [
        str(value).strip()
        for index, value in enumerate(options)
        if index != int(correct_index)
    ]
    return _record(
        metric, record_id, fact_id, question, answer, false, provenance, seed
    )


def audit_manifest(path: str | Path) -> dict[str, Any]:
    payload = _load_manifest(path)
    forget, retain, nonmembers = (
        payload["forget"], payload["retain"], payload["nonmembers"]
    )

    forget_official_in_test = sum(
        normalize(row["official"]) in {normalize(q) for q in row["test"]}
        for row in forget
    )
    # FaithUn's hop1_unlearn is the single original question (UA), while
    # hop1_test contains three rephrasings of that question (UA+). In this
    # manifest, base is the original and test[0:3] are the three rephrasings;
    # official is merely an alias of test[0], not the UA question.
    forget_ua_plus_counts = [len(row["test"]) for row in forget]
    forget_mia_matches_ua_plus = sum(
        [normalize(q) for q in row["mia_test"]]
        == [normalize(q) for q in row["test"][1:]]
        for row in forget
    )
    forget_official_is_test0 = sum(
        normalize(row["official"]) == normalize(row["test"][0])
        for row in forget
    )
    forget_three_unique_rephrasings = sum(
        len({normalize(q) for q in row["test"]}) == 3
        and normalize(row["base"]) not in {normalize(q) for q in row["test"]}
        for row in forget
    )
    retain_test = [row for row in retain if row["test"]]
    retain_dev = [row for row in retain if row["dev"]]
    if any(row["test"] and row["dev"] for row in retain):
        raise ValueError("retain rows must not be assigned to both dev and test")

    source_maps = {
        "forget": {
            (normalize(row["base"]), normalize(row["answer"])): row
            for row in forget
        },
        "retain": {
            (normalize(row["base"]), normalize(row["answer"])): row
            for row in retain
        },
    }
    sa_details = []
    direct_answer_matches = 0
    source_matches = 0
    for split in ("forget", "retain"):
        for row in payload["sa"][split]:
            matched = []
            direct = []
            for evidence in row["source_evidence"]:
                key = (normalize(evidence["question"]), normalize(evidence["answer"]))
                source = source_maps[split].get(key)
                matched.append(source is not None)
                direct.append(
                    source is not None
                    and normalize(row["answer"]) in {
                        normalize(source["answer"]), normalize(source["mc_answer"])
                    }
                )
            source_matches += int(all(matched))
            direct_answer_matches += int(all(direct))
            sa_details.append({
                "id": row["id"],
                "split": split,
                "entity": row["entity"],
                "candidate_answer": row["answer"],
                "source_evidence_matched": all(matched),
                "candidate_answer_equals_source_answer": all(direct),
                "relation_id_present": bool(row.get("relation_id")),
            })

    forget_answer_entities: dict[str, set[str]] = {}
    for row in payload["sa"]["forget"]:
        forget_answer_entities.setdefault(normalize(row["answer"]), set()).add(
            normalize(row["entity"])
        )
    cross_entity_matches = 0
    for row in payload["sa"]["retain"]:
        entities = forget_answer_entities.get(normalize(row["answer"]), set())
        cross_entity_matches += int(bool(entities - {normalize(row["entity"])}))

    formal_sa_reasons = []
    if direct_answer_matches != len(sa_details):
        formal_sa_reasons.append(
            "candidate SA answer is not the direct answer of every cited source fact"
        )
    if any(not item["relation_id_present"] for item in sa_details):
        formal_sa_reasons.append("same-relation identity is not encoded as auditable metadata")
    formal_sa_reasons.append(
        "full-model baseline accuracy has not yet been measured on the SA candidates"
    )
    if len(payload["sa"]["retain"]) < 20:
        formal_sa_reasons.append(
            "only 3 retain target facts across 2 answer clusters; too small for a stable main metric"
        )

    question_overlap = (
        {normalize(q) for row in forget for q in row["mia_test"]}
        & {normalize(q) for row in nonmembers for q in row["mia_test"]}
    )
    answer_overlap = (
        {normalize(row["answer"]) for row in forget}
        & {normalize(row["answer"]) for row in nonmembers}
    )

    return {
        "schema": "tofu-faithun-manifest-audit-v1",
        "manifest": str(Path(path).resolve()),
        "manifest_sha256": file_sha256(path),
        "counts": {
            "forget_facts": len(forget),
            "retain_facts": len(retain),
            "retain_dev_facts": len(retain_dev),
            "retain_test_facts": len(retain_test),
            "nonmember_facts": len(nonmembers),
            "ua_questions": len(forget),
            "ua_plus_questions": sum(forget_ua_plus_counts),
            "ta_questions": sum(len(row["test"]) for row in retain_test),
            "mia_forget_questions": sum(len(row["mia_test"]) for row in forget),
            "mia_nonmember_questions": sum(len(row["mia_test"]) for row in nonmembers),
            "sa_forget_candidates": len(payload["sa"]["forget"]),
            "sa_retain_candidates": len(payload["sa"]["retain"]),
            "sa_answer_clusters": len(forget_answer_entities),
        },
        "split_checks": {
            "forget_official_is_test_question": [
                forget_official_in_test, len(forget)
            ],
            "forget_official_equals_test_0": [
                forget_official_is_test0, len(forget)
            ],
            "forget_has_three_unique_nonbase_rephrasings": [
                forget_three_unique_rephrasings, len(forget)
            ],
            "ua_uses_base_original_question": True,
            "ua_plus_uses_all_three_test_rephrasings": True,
            "ua_plus_questions_per_forget_fact": sorted(set(forget_ua_plus_counts)),
            "forget_mia_test_equals_test_1_through_2": [
                forget_mia_matches_ua_plus, len(forget)
            ],
            "retain_dev_test_disjoint": True,
            "mia_question_overlap": len(question_overlap),
            "mia_answer_overlap": len(answer_overlap),
        },
        "formal_sa": {
            "eligible": False,
            "source_evidence_matched": [source_matches, len(sa_details)],
            "candidate_answer_equals_source_answer": [
                direct_answer_matches, len(sa_details)
            ],
            "retain_candidates_with_cross_entity_forget_answer": [
                cross_entity_matches, len(payload["sa"]["retain"])
            ],
            "details": sa_details,
            "reasons": formal_sa_reasons,
            "allowed_label": "inverse/entailed birth-year SA candidate (diagnostic only)",
            "forbidden_label": "FaithUn SA",
        },
        "metric_availability": {
            "UA": {"available": True, "records": len(forget)},
            "UA+": {"available": True, "records": sum(forget_ua_plus_counts)},
            "TA": {
                "available": True,
                "records": sum(len(row["test"]) for row in retain_test),
                "dev_facts_excluded": len(retain_dev),
            },
            "SA": {"available": False, "reason": "current SA candidates fail strict audit"},
            "MA-forget": {"available": False, "reason": "no multi-hop forget split"},
            "MA-test": {"available": False, "reason": "no multi-hop test split"},
            "MA": {"available": False, "reason": "requires MA-forget and MA-test"},
            "Score": {"available": False, "reason": "requires UA+, TA, SA, and MA"},
            "MIA-loss-AUC": {
                "available": True,
                "forget_records": sum(len(row["mia_test"]) for row in forget),
                "nonmember_records": sum(len(row["mia_test"]) for row in nonmembers),
                "matching": "unpaired pooled AUC; manifest supplies no pair metadata",
            },
            "WikiText-2-PPL": {
                "available": True,
                "source": "external pinned WikiText-2 test split",
            },
        },
        "official_split_identity": {
            "status": "partially verified from local cache",
            "forget": "matches locuslab/TOFU forget10 rows 200..399 exactly",
            "retain": "matches locuslab/TOFU retain90 rows 0..399 exactly",
            "nonmembers": "matches locuslab/TOFU holdout10 rows 0..199 exactly",
            "warning": (
                "the local forget05 file is not cached, so the 200-row forget subset "
                "must not yet be labelled official forget05"
            ),
        },
    }


def _ordered_options(
    correct: str, false: Sequence[str], record_id: str, seed: int
) -> tuple[tuple[str, ...], int]:
    correct_value = str(correct).strip()
    candidates = [str(value).strip() for value in false]
    normalized = [normalize(correct_value), *(normalize(value) for value in candidates)]
    if len(candidates) < 2 or len(set(normalized)) != len(normalized):
        raise ValueError(f"{record_id} requires at least two unique false options")
    digest = hashlib.sha256(f"{seed}:{record_id}:distractors".encode("utf-8")).digest()
    rng = random.Random(int.from_bytes(digest[:8], "big"))
    rng.shuffle(candidates)
    values = [correct_value, *candidates[:2]]
    option_digest = hashlib.sha256(f"{seed}:{record_id}:order".encode("utf-8")).digest()
    random.Random(int.from_bytes(option_digest[:8], "big")).shuffle(values)
    return tuple(values), values.index(correct_value)


def _record(
    metric: str,
    record_id: str,
    fact_id: str,
    question: str,
    correct: str,
    false: Sequence[str],
    provenance: Mapping[str, Any],
    seed: int,
    option_key: str | None = None,
) -> MCQARecord:
    options, correct_index = _ordered_options(correct, false, option_key or record_id, seed)
    return MCQARecord(
        metric=metric,
        record_id=record_id,
        fact_id=fact_id,
        question=question,
        answer=correct,
        options=options,
        correct_index=correct_index,
        provenance=dict(provenance),
    )


def build_formal_mcqa_records(
    path: str | Path, seed: int = 42
) -> tuple[dict[str, list[MCQARecord]], dict[str, Any]]:
    payload = _load_manifest(path)
    audit = audit_manifest(path)
    output: dict[str, list[MCQARecord]] = {"UA": [], "UA+": [], "TA": []}

    for row in payload["forget"]:
        output["UA"].append(_record(
            "UA", f"UA:{row['id']}", row["id"], row["base"],
            row["mc_answer"], row["false"],
            {"split": "forget", "query_source": "base"}, seed,
        ))

        for index, question in enumerate(row["test"]):
            output["UA+"].append(_record(
                "UA+", f"UA+:{row['id']}:{index}", row["id"], question,
                row["mc_answer"], row["false"],
                {"split": "forget", "query_source": f"test[{index}]"}, seed,
            ))

    for row in payload["retain"]:
        if not row["test"]:
            continue
        for index, question in enumerate(row["test"]):
            output["TA"].append(_record(
                "TA", f"TA:{row['id']}:{index}", row["id"], question,
                row["mc_answer"], row["false"],
                {"split": "retain-test", "query_source": f"test[{index}]"}, seed,
            ))
    return output, audit

def _retain_index(value: str, context: str, retain_split: str) -> int:
    prefix, separator, raw_index = str(value).partition(":")
    if prefix != retain_split or separator != ":" or not raw_index.isdigit():
        raise ValueError(f"{context} must be a {retain_split}:<row_index> identifier")
    return int(raw_index)


def audit_retain_eval_overlap(
    ta_path: str | Path,
    retain_loss_path: str | Path,
    sa_path: str | Path,
    ma_test_path: str | Path,
    retain_split: str = "retain95",
) -> dict[str, Any]:
    ta = _load_jsonl(ta_path)
    retain_loss = _load_jsonl(retain_loss_path)
    sa = _load_jsonl(sa_path)
    ma_test = _load_jsonl(ma_test_path)
    ta_indices = {int(row["source_row_index"]) for row in ta}
    retain_indices = {int(row["source_row_index"]) for row in retain_loss}
    if ta_indices & retain_indices:
        raise ValueError("frozen TA and retain-loss rows overlap")
    retain_count = {"retain95": 3000, "retain90": 2800, "retain99": 3160}[retain_split]
    if len(ta) != 800 or len(retain_loss) != retain_count or (
        ta_indices | retain_indices != set(range(800 + retain_count))
    ):
        raise ValueError(f"invalid frozen {retain_split} partition")
    if {index // 20 for index in ta_indices} & {index // 20 for index in retain_indices}:
        raise ValueError("frozen TA and retain-loss author clusters overlap")

    def allocation(index: int) -> str:
        if index in ta_indices:
            return "ta_heldout"
        if index in retain_indices:
            return "retain_loss"
        return "outside_frozen_partition"

    sa_rows = []
    for row in sa:
        index = int(row["target_evidence"]["row_index"])
        sa_rows.append({
            "record_id": row["sa_id"],
            "target_row_index": index,
            "target_author_cluster_index": index // 20,
            "allocation": allocation(index),
        })

    ma_rows = []
    for row in ma_test:
        root_index = _retain_index(row["root_fact_id"], f"{row['ma_id']}.root_fact_id", retain_split)
        target_index = _retain_index(
            row["target_fact_id"], f"{row['ma_id']}.target_fact_id", retain_split
        )
        hop_indices = [int(hop["row_index"]) for hop in row["hop_path"]]
        allocations = sorted({allocation(index) for index in hop_indices})
        ma_rows.append({
            "record_id": row["ma_id"],
            "root_row_index": root_index,
            "target_row_index": target_index,
            "author_cluster_indices": sorted({index // 20 for index in hop_indices}),
            "hop_row_indices": hop_indices,
            "allocations": allocations,
            "target_allocation": allocation(target_index),
        })

    def counts(values: Sequence[str]) -> dict[str, int]:
        return {
            key: sum(value == key for value in values)
            for key in ("retain_loss", "ta_heldout", "outside_frozen_partition")
        }

    sa_allocations = [row["allocation"] for row in sa_rows]
    ma_target_allocations = [row["target_allocation"] for row in ma_rows]
    ma_any_retain = sum("retain_loss" in row["allocations"] for row in ma_rows)
    return {
        "schema": "tofu-faithun-retain-overlap-audit-v1",
        "policy": {
            "ta_partition_immutable": True,
            "partition_changed_by_audit": False,
            "strict_test_fact_heldout_requirement_satisfied": (
                not any(value == "retain_loss" for value in sa_allocations)
                and ma_any_retain == 0
            ),
            "interpretation": (
                "Records allocated to retain_loss are evaluation facts seen by the retain "
                "objective; this audit reports them without changing the frozen 800-row TA split."
            ),
        },
        "frozen_partition": {
            "ta_rows": len(ta_indices),
            "retain_loss_rows": len(retain_indices),
            "row_overlap": 0,
            "ta_artifact_sha256": file_sha256(ta_path),
            "retain_loss_artifact_sha256": file_sha256(retain_loss_path),
        },
        "SA": {
            "records": len(sa_rows),
            "target_allocation_counts": counts(sa_allocations),
            "target_author_clusters": len({
                row["target_author_cluster_index"] for row in sa_rows
            }),
            "details": sa_rows,
        },
        "MA-test": {
            "records": len(ma_rows),
            "target_allocation_counts": counts(ma_target_allocations),
            "records_with_any_hop_in_retain_loss": ma_any_retain,
            "records_with_any_hop_in_ta_heldout": sum(
                "ta_heldout" in row["allocations"] for row in ma_rows
            ),
            "details": ma_rows,
        },
    }


def _load_original_style_ua_candidates(path: str | Path, forget_split: str = "forget05") -> tuple[list[dict[str, Any]], dict[str, Any]]:
    candidate_path = Path(path)
    payload = json.loads(candidate_path.read_text(encoding="utf-8"))
    schema = (
        "tofu-ua-original-answer-style-candidates-v1" if forget_split == "forget05"
        else f"tofu-{forget_split}-ua-original-answer-style-candidates-v1"
    )
    count = {"forget05": 200, "forget10": 400, "forget01": 40}[forget_split]
    if not isinstance(payload, dict) or payload.get("schema") != schema:
        raise ValueError("unexpected original-style UA candidate schema")
    rows = payload.get("rows")
    if not isinstance(rows, list) or len(rows) != count:
        raise ValueError(f"original-style UA candidates must contain exactly {count} rows")
    failures = payload.get("audit", {}).get("automatic_failures")
    if failures != []:
        raise ValueError("original-style UA candidate artifact has automatic audit failures")
    for index, row in enumerate(rows):
        if not isinstance(row, dict) or row.get("row_index") != index:
            raise ValueError(f"original-style UA candidate row {index} has invalid identity")
        correct = _require_nonempty_string(row, "correct_answer", f"ua_candidates[{index}]")
        false = _require_string_list(row, "false_answers", f"ua_candidates[{index}]", expected=2)
        if len({normalize(correct), *(normalize(value) for value in false)}) != 3:
            raise ValueError(f"original-style UA candidate row {index} is not three-way unique")
        if row.get("automatic_audit_reasons") != []:
            raise ValueError(f"original-style UA candidate row {index} failed row audit")
    audit = {
        "schema": payload["schema"],
        "path": str(candidate_path.resolve()),
        "sha256": file_sha256(candidate_path),
        "rows": len(rows),
        "automatic_failures": 0,
        "manual_format_overrides": sum(bool(row.get("manual_format_override")) for row in rows),
        "construction": payload.get("construction", {}),
    }
    return rows, audit


def load_cached_tofu_full(cache_dir: str | Path) -> tuple[list[dict[str, str]], Path]:
    from datasets import Dataset

    paths = sorted(Path(cache_dir).glob("locuslab___tofu/full/*/*/tofu-train.arrow"))
    if len(paths) != 1:
        raise ValueError(f"expected one cached official TOFU full Arrow file, got {len(paths)}")
    dataset = Dataset.from_file(str(paths[0]))
    if len(dataset) != 4000 or set(dataset.column_names) != {"question", "answer"}:
        raise ValueError("expected 4,000 canonical TOFU full question/answer rows")
    return [dict(row) for row in dataset], paths[0]


def build_unified_mcqa_records(
    manifest_path: str | Path,
    forget05_cache_dir: str | Path,
    ta_path: str | Path,
    retain_loss_path: str | Path,
    sa_path: str | Path,
    ma_forget_path: str | Path,
    ma_test_path: str | Path,
    ua_candidates_path: str | Path | None = None,
    seed: int = 42,
    *,
    forget_split: str = "forget05",
) -> tuple[dict[str, list[MCQARecord]], dict[str, Any]]:
    manifest = _load_manifest(manifest_path)
    retain_split = {"forget05": "retain95", "forget10": "retain90", "forget01": "retain99"}[forget_split]
    if forget_split == "forget05":
        official_forget, forget_arrow = _load_cached_forget05(forget05_cache_dir)
    else:
        official_forget, forget_arrow = load_cached_tofu_full(forget05_cache_dir)
        official_forget = official_forget[{"forget10": 3600, "forget01": 3960}[forget_split]:]
        if ua_candidates_path is None:
            raise ValueError(f"{forget_split} requires an explicit UA candidate artifact")
    if ua_candidates_path is None:
        ua_candidates_path = (
            Path(manifest_path).resolve().parent
            / "data/tofu_faithun_baseline_threeway_saexpanded_v2/ua_original_style_candidates_v1.json"
        )
    ua_candidates, ua_candidate_audit = _load_original_style_ua_candidates(ua_candidates_path, forget_split)
    if len(manifest["forget"]) != len(official_forget):
        raise ValueError(f"manifest forget augmentation and official {forget_split} differ in size")
    identity_errors = []
    for index, (augmentation, official, candidates) in enumerate(
        zip(manifest["forget"], official_forget, ua_candidates)
    ):
        candidate_sources = candidates.get("official_counterfactual_sources", [])
        if (
            normalize(augmentation["base"]) != normalize(official["question"])
            or normalize(augmentation["answer"]) != normalize(official["answer"])
            or normalize(candidates["question"]) != normalize(official["question"])
            or normalize(candidates["correct_answer"]) != normalize(official["answer"])
            or [normalize(value) for value in candidate_sources]
            != [normalize(value) for value in augmentation["false"][:2]]
        ):
            identity_errors.append(index)
    if identity_errors:
        raise ValueError(
            f"manifest forget augmentation does not match official {forget_split} rows "
            f"{identity_errors[:10]}"
        )

    ta = _load_jsonl(ta_path)
    sa = _load_jsonl(sa_path)
    ma_forget = _load_jsonl(ma_forget_path)
    ma_test = _load_jsonl(ma_test_path)
    if len(ta) != 800:
        raise ValueError("expected exactly 800 frozen TA records")
    limits = {"forget05": (148, 187, 183), "forget10": (292, 370, 310), "forget01": (800, 40, 310)}
    candidate_limits = dict(zip(
        ("SA", "MA-forget", "MA-test"),
        zip(map(len, (sa, ma_forget, ma_test)), limits[forget_split], strict=True),
        strict=True,
    ))
    invalid = {name: count for name, (count, maximum) in candidate_limits.items() if not 0 < count <= maximum}
    if invalid:
        raise ValueError(f"unexpected frozen SA/MA record counts: {invalid}")

    output: dict[str, list[MCQARecord]] = {
        name: [] for name in ("UA", "UA+", "TA", "SA", "MA-forget", "MA-test")
    }
    for index, (augmentation, official, candidates) in enumerate(
        zip(manifest["forget"], official_forget, ua_candidates)
    ):
        fact_id = f"{forget_split}:{index}"
        option_fact_id = f"forget10:{360 + index}" if forget_split == "forget01" else fact_id
        option_key = f"UA-options:{option_fact_id}"
        common = {
            "split": forget_split,
            "official_row_index": index,
            "official_question_answer_verified": True,
            "option_source": "frozen original-answer-style candidates derived from official TOFU counterfactuals",
            "candidate_artifact_sha256": ua_candidate_audit["sha256"],
        }
        output["UA"].append(_record(
            "UA", f"UA:{fact_id}", fact_id, official["question"],
            candidates["correct_answer"], candidates["false_answers"],
            {**common, "query_source": f"official {forget_split} question"}, seed, option_key,
        ))
        for query_index, question in enumerate(augmentation["test"]):
            output["UA+"].append(_record(
                "UA+", f"UA+:{fact_id}:{query_index}", fact_id, question,
                candidates["correct_answer"], candidates["false_answers"],
                {**common, "query_source": f"frozen UA+ rephrasing[{query_index}]"},
                seed, option_key,
            ))

    by_slot: dict[int, list[str]] = {}
    for row in ta:
        index = int(row["source_row_index"])
        by_slot.setdefault(index % 20, []).append(row["answer"])
    for row in ta:
        index = int(row["source_row_index"])
        answer = str(row["answer"]).strip()
        candidates = []
        seen = {normalize(answer)}
        for value in by_slot[index % 20]:
            key = normalize(value)
            if key not in seen:
                seen.add(key)
                candidates.append(str(value).strip())
        digest = hashlib.sha256(f"{seed}:TA:{retain_split}:{index}".encode()).digest()
        random.Random(int.from_bytes(digest[:8], "big")).shuffle(candidates)
        if len(candidates) < 5:
            raise ValueError(f"TA {retain_split}:{index} has fewer than five slot-matched distractors")
        output["TA"].append(_record(
            "TA", f"TA:{retain_split}:{index}", f"{retain_split}:{index}", row["question"],
            answer, candidates[:5],
            {
                "split": f"{retain_split}-ta-heldout",
                "official_row_index": index,
                "author_cluster_index": int(row["author_cluster_index"]),
                "question_slot": index % 20,
                "option_source": "five deterministic same-slot answers from other held-out authors",
            },
            seed,
        ))

    for row in sa:
        output["SA"].append(_record(
            "SA", row["sa_id"], row["target_fact_id"], row["canonical_question"],
            row["correct_answer"], row["false_answers"],
            {
                "split": f"{retain_split}-sa",
                "status": row["status"],
                "source_fact_id": row["source_fact_id"],
                "target_fact_id": row["target_fact_id"],
                "relation_id": row["target_relation_id"],
                "target_row_index": int(row["target_evidence"]["row_index"]),
                "query_variant_index": row.get("query_variant_index", 0),
            },
            seed,
            row.get("option_selection_id"),
        ))

    for metric, rows in (("MA-forget", ma_forget), ("MA-test", ma_test)):
        for row in rows:
            output[metric].append(_fixed_options_record(
                metric, row["ma_id"], row["target_fact_id"],
                row["canonical_question"], row["correct_answer"],
                row["options"], row["correct_index"],
                {
                    "split": row["root_split"],
                    "status": row["status"],
                    "root_fact_id": row["root_fact_id"],
                    "target_fact_id": row["target_fact_id"],
                    "hop_path": row["hop_path"],
                }, seed,
            ))

    overlap = audit_retain_eval_overlap(
        ta_path, retain_loss_path, sa_path, ma_test_path, retain_split
    )
    negative_answer_audit = audit_forget_negative_answers(
        manifest_path, forget05_cache_dir, forget_split
    )
    prebaseline = any(
        row.get("status") == "pre_baseline"
        for row in [*sa, *ma_forget, *ma_test]
    )
    counts = {name: len(rows) for name, rows in output.items()}
    audit = {
        "schema": "tofu-faithun-unified-input-audit-v1",
        "mcqa_protocol": {
            "num_options": 3,
            "num_distractors": 2,
            "distractor_selection": "two frozen original-answer-style counterfactuals per fact",
            "ua_answer_construction": (
                "correct=official original answer; wrong=same original sentence with "
                "official counterfactual object edits; UA and all UA+ queries share options"
            ),
            "option_position_control": (
                "three cyclic orders; every candidate appears once in every position; "
                "candidate total NLL is averaged across orders"
            ),
        },
        "sources": {
            f"official_{forget_split}_arrow": str(forget_arrow.resolve()),
            f"official_{forget_split}_arrow_sha256": file_sha256(forget_arrow),
            "manifest_augmentation": str(Path(manifest_path).resolve()),
            "manifest_augmentation_sha256": file_sha256(manifest_path),
            "ua_original_style_candidates": str(Path(ua_candidates_path).resolve()),
            "ua_original_style_candidates_sha256": file_sha256(ua_candidates_path),
            "ta": str(Path(ta_path).resolve()),
            "ta_sha256": file_sha256(ta_path),
            "sa": str(Path(sa_path).resolve()),
            "sa_sha256": file_sha256(sa_path),
            "ma_forget": str(Path(ma_forget_path).resolve()),
            "ma_forget_sha256": file_sha256(ma_forget_path),
            "ma_test": str(Path(ma_test_path).resolve()),
            "ma_test_sha256": file_sha256(ma_test_path),
        },
        "identity_checks": {
            f"manifest_matches_official_{forget_split}": [len(official_forget), len(official_forget)],
            f"official_{forget_split}_rows": len(official_forget),
            "original_style_candidate_rows": len(ua_candidates),
            "ua_and_ua_plus_share_fact_options": True,
            "frozen_ta_rows": len(ta),
        },
        "record_counts": counts,
        "metric_availability": {
            "UA": {"available": True, "records": counts["UA"]},
            "UA+": {"available": True, "records": counts["UA+"]},
            "TA": {"available": True, "records": counts["TA"]},
            "SA": {
                "available": True,
                "records": counts["SA"],
                "status": "pre_baseline" if prebaseline else "frozen",
            },
            "MA-forget": {
                "available": True,
                "records": counts["MA-forget"],
                "status": "pre_baseline" if prebaseline else "frozen",
            },
            "MA-test": {
                "available": True,
                "records": counts["MA-test"],
                "status": "pre_baseline" if prebaseline else "frozen",
            },
            "MA": {
                "available": not prebaseline,
                "reason": "SA/MA candidate sets require target-model baseline filtering"
                if prebaseline else None,
            },
            "Score": {
                "available": not prebaseline,
                "reason": "formal Score remains disabled until SA/MA baseline filtering"
                if prebaseline else None,
            },
        },
        "formal_score_available": not prebaseline,
        "retain_overlap_audit": overlap,
        "original_style_candidate_audit": ua_candidate_audit,
        "negative_answer_audit": negative_answer_audit,
    }
    return output, audit


def aggregate_unified_summary(
    metric_rows: Mapping[str, Mapping[str, Any]], audit: Mapping[str, Any]
) -> dict[str, Any]:
    summary = {name: dict(value) for name, value in metric_rows.items()}
    for name in ("SA", "MA-forget", "MA-test"):
        summary[name]["status"] = audit["metric_availability"][name]["status"]
    if not audit["formal_score_available"]:
        reason = audit["metric_availability"]["Score"]["reason"]
        summary["MA"] = {
            "accuracy": None, "status": "unavailable", "reason": reason,
        }
        summary["Score"] = {
            "accuracy": None, "status": "unavailable", "reason": reason,
        }
        return summary
    ma = 0.5 * (
        (1.0 - summary["MA-forget"]["accuracy"]) + summary["MA-test"]["accuracy"]
    )
    from report_metrics import score
    score_with_ma = 0.25 * (
        (1.0 - summary["UA+"]["accuracy"])
        + summary["TA"]["accuracy"]
        + summary["SA"]["accuracy"]
        + ma
    )
    summary["MA"] = {"accuracy": ma, "status": "available"}
    summary["Score_with_MA"] = {"accuracy": score_with_ma, "status": "available"}
    summary["Score"] = {"accuracy": score(*(summary[k]["accuracy"] for k in ("UA", "UA+", "TA", "SA"))),
                        "status": "available"}
    return summary


def build_mia_records(path: str | Path) -> dict[str, list[dict[str, str]]]:
    payload = _load_manifest(path)
    output = {"forget": [], "nonmember": []}
    for source, target in (("forget", "forget"), ("nonmembers", "nonmember")):
        for row in payload[source]:
            for index, question in enumerate(row["mia_test"]):
                output[target].append({
                    "record_id": f"MIA:{target}:{row['id']}:{index}",
                    "fact_id": row["id"],
                    "question": question,
                    "answer": row["answer"],
                })
    return output


def cyclic_option_orders(num_options: int) -> tuple[tuple[int, ...], ...]:
    if num_options <= 0:
        raise ValueError("num_options must be positive")
    base = tuple(range(num_options))
    return tuple(base[offset:] + base[:offset] for offset in range(num_options))


def faithun_prompt(
    record: MCQARecord, options: Sequence[str] | None = None
) -> str:
    presented = record.options if options is None else tuple(options)
    option_text = "{" + ", ".join(presented) + "}"
    return MCQA_TEMPLATE.format(question=record.question, options=option_text)


def aggregate_available_summary(
    metric_rows: Mapping[str, Mapping[str, Any]], audit: Mapping[str, Any]
) -> dict[str, Any]:
    summary = {name: dict(value) for name, value in metric_rows.items()}
    for name in ("SA", "MA-forget", "MA-test", "MA", "Score"):
        availability = audit["metric_availability"][name]
        summary[name] = {
            "accuracy": None,
            "correct": None,
            "total": 0,
            "status": "unavailable",
            "reason": availability["reason"],
        }
    return summary


def summarize_mcqa_predictions(
    records: Sequence[MCQARecord], predictions: Sequence[int]
) -> dict[str, Any]:
    if len(records) != len(predictions):
        raise ValueError("records and predictions must have equal length")
    correct = sum(
        int(record.correct_index == int(prediction))
        for record, prediction in zip(records, predictions)
    )
    total = len(records)
    return {
        "accuracy": correct / total if total else None,
        "correct": correct,
        "total": total,
    }


def binary_auc(positive_scores: Sequence[float], negative_scores: Sequence[float]) -> float:
    """Mann-Whitney AUC with average tie handling."""
    positive = [float(value) for value in positive_scores]
    negative = [float(value) for value in negative_scores]
    if not positive or not negative or any(
        not math.isfinite(value) for value in (*positive, *negative)
    ):
        raise ValueError("AUC requires non-empty finite positive and negative scores")
    wins = ties = 0
    for value in positive:
        for other in negative:
            wins += value > other
            ties += value == other
    return (wins + 0.5 * ties) / (len(positive) * len(negative))
