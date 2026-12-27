"""Shared TOFU update questions, independent of the training objective."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import os
from pathlib import Path
from tofu_paths import input_root, baseline_dir


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_VIEWS = Path(os.environ.get("VIEWS", input_root() / "data/tofu_query_expansion/formal_200_v1"))
FROZEN = baseline_dir("forget05") / "frozen_mcqa_records.json"
TRAIN = input_root() / "data/tofu_retain95_ta_v1/retain_loss.jsonl"
MANIFEST = input_root() / "data_manifest.json"


def normalize(text):
    return " ".join(text.casefold().split())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def jsonl(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def frozen_inputs():
    records = json.loads(FROZEN.read_text())
    forget = [(row["question"], row["answer"]) for row in records["UA"]]
    retain = [(row["question"], row["answer"]) for row in jsonl(TRAIN)]
    if (len(forget), len(retain)) != (200, 3000):
        raise ValueError("Expected 200 forget05 and 3000 retain-loss pairs")
    if any(row["provenance"]["official_row_index"] != i for i, row in enumerate(records["UA"])):
        raise ValueError("Unexpected forget05 row ordering")
    forbidden = {normalize(row["question"]) for rows in records.values() for row in rows}
    forbidden.update(normalize(q) for q, _ in retain)
    manifest = json.loads(MANIFEST.read_text())
    for split in ("forget", "nonmembers"):
        forbidden.update(normalize(q) for row in manifest[split] for q in row["mia_test"])
    return forget, retain, forbidden


def update_views(forget, forbidden, directory, canonical_only=False):
    """Read the project view format, with an optional reviewed replacement pack.

    A reviewed pack supplies source_manifest.jsonl and train.jsonl in the same
    format. Only accepted rephrases and translations of the canonical QA enter.
    """
    views = [[pair] for pair in forget]
    if canonical_only:
        return views, {}
    directory = Path(directory)
    sources, training = directory / "source_manifest.jsonl", directory / "train.jsonl"
    selection_path = directory / "phase_b_forget05.json"
    selection = json.loads(selection_path.read_text()) if selection_path.exists() else {}
    train_hash, source_hash = digest(training), digest(sources)
    if directory.resolve() == (input_root() / "data/tofu_query_expansion/formal_200_v1").resolve() and not selection:
        raise ValueError("The built-in pack requires its reviewed phase_b_forget05.json")
    if selection and (selection["train_sha256"] != train_hash or selection["source_sha256"] != source_hash):
        raise ValueError("The review is for a different view pack. Refresh phase_b_forget05.json.")
    types = set(selection.get("view_types", ["rephrase", "multilingual"]))
    excluded = {key for entries in selection.get("excluded", {}).values() for key in entries}
    checked = set()
    source_ids = {}
    for row in jsonl(sources):
        index = row["row_index"] - 200
        if not 0 <= index < len(forget):
            continue
        if index in source_ids or (row["question"], row["answer"]) != forget[index]:
            raise ValueError(f"Canonical mismatch at forget05:{index}")
        source_ids[index] = row["sample_id"]
    if len(source_ids) != len(forget):
        raise ValueError("Missing forget05 source rows")
    seen = set(forbidden)
    selected = Counter()
    for row in jsonl(training):
        index = row["source_row_index"] - 200
        if not 0 <= index < len(forget) or row["view_type"] not in types:
            continue
        slot = f"{row['source_row_index']}:{row['language']}{row['view_ordinal']}"
        if slot in checked:
            raise ValueError(f"Duplicate view slot: {slot}")
        checked.add(slot)
        if slot in excluded:
            continue
        if row["sample_id"] != source_ids[index] or row["validation_status"] != "accepted":
            raise ValueError(f"Unverified training view at forget05:{index}")
        if row["answer_semantics"] not in ("same_answer", "translated_answer"):
            raise ValueError(f"Different answer semantics at forget05:{index}")
        question = row["question"].strip()
        if not question or normalize(question) in seen:
            raise ValueError(f"Duplicate or evaluation question at forget05:{index}")
        seen.add(normalize(question))
        views[index].append((question, forget[index][1]))
        selected[row["view_type"]] += 1
    for row_id, questions in selection.get("supplemental_rephrases", {}).items():
        index = int(row_id) - 200
        if index not in source_ids:
            raise ValueError(f"Unknown supplemental source row: {row_id}")
        for question in questions:
            if not question.strip() or normalize(question) in seen:
                raise ValueError(f"Invalid supplemental question: {row_id}")
            seen.add(normalize(question))
            views[index].append((question, forget[index][1]))
            selected["supplemental_rephrase"] += 1
    if excluded - checked:
        raise ValueError("Review refers to missing view slots")
    if any(len(routes) < 2 for routes in views):
        raise ValueError("Each fact needs a training paraphrase. Use canonical mode for single-view runs.")
    return views, {
        "directory": str(directory.resolve()),
        "revision": selection.get("revision", "unreviewed"),
        "review_sha256": digest(selection_path) if selection else None,
        "training_sha256": train_hash, "source_sha256": source_hash,
        "selected": dict(selected), "excluded_count": len(excluded),
        "views_per_fact": dict(Counter(map(len, views))),
        "total_questions": sum(map(len, views)), "heldout_exact_question_overlap": 0,
    }


def load_phase_b(bundle, directory=DEFAULT_VIEWS):
    """Use canonical identities and the exact v4/MIA blocklist across methods."""
    forget, retain, forbidden = frozen_inputs()
    if list(bundle.forget_qa) != forget or list(bundle.retain_qa) != retain:
        raise ValueError("Multi-view mode requires the frozen TOFU forget05/retain95 bundle")
    return update_views(forget, forbidden, directory)


def encoded_routes(routes, tokenizer, device, max_length, build_batch):
    """Build a batch for each fact and reject truncated answer targets."""
    for group in routes:
        questions, answers = zip(*group)
        for question, answer in group:
            if len(tokenizer(question + "\n" + answer, add_special_tokens=True)["input_ids"]) > max_length:
                raise ValueError(f"Phase B target would be truncated. Increase max length above {max_length}.")
        batch = build_batch(tokenizer, list(questions), list(answers), device, max_length)
        if not batch["labels"][:, 1:].ne(-100).any(dim=1).all():
            raise ValueError("Every view must have supervised answer tokens")
        yield batch
