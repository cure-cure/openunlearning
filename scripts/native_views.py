"""Shared forget-only Phase B inputs for FaithUn."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

from forget_attack_adapters import ROOT, faithun_data
from forget_attacks import normalize


@dataclass(frozen=True)
class NativeBundle:
    dataset: str
    directory: Path
    forget_qa: list
    retain_qa: list
    facts: list
    forbidden: set
    records: dict
    source_hashes: dict


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _questions(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, list):
        for item in value:
            yield from _questions(item)


def load_native(dataset, directory=None):
    """Load the canonical training boundary and the independent evaluation blocklist."""
    if dataset == "faithun":
        path = Path(directory or ROOT / "vendor/Ethos/faithun/dataset")
        data = faithun_data(path)
        source = path / "FaithUn_Dataset.json"
        files = [source, *(path / "splits" / f"{name}_set_split.txt"
                           for name in ("forget", "retaining", "test")),
                 path / "splits/ua_minus_manifest.json"]
        clusters = json.loads(source.read_text())["data"]
        forbidden = {normalize(q) for entries in clusters.values() for cluster in entries
                     for section in cluster.values() if isinstance(section, dict)
                     for q in _questions(section.get("questions"))}
        records = {"UA": data.ua, "UA+": data.ua_plus, "TA": data.ta}
    else:
        raise ValueError("Expected faithun")
    return NativeBundle(dataset, path, [(p.question, p.answer) for p in data.ua],
                        data.retain, [p.fact for p in data.ua], forbidden, records,
                        {file.name: _digest(file) for file in files})


def load_views(bundle, path=None, canonical_only=False):
    """A replacement pack holds only extra questions, keyed by stable source IDs."""
    views = [[pair] for pair in bundle.forget_qa]
    audit = {"dataset": bundle.dataset, "phase_b": "canonical", "facts": len(views)}
    if canonical_only and path:
        raise ValueError("Use --phase-b multi with --views")
    if not canonical_only:
        key = "faithun"
        path = Path(path or ROOT / "data/baseline_views" / f"{key}.json")
        payload = json.loads(path.read_text())
        if payload["dataset"] != key or not payload["revision"]:
            raise ValueError("Wrong dataset or missing revision in Phase B pack")
        records = {row["fact"]: row for row in payload["records"]}
        if len(records) != len(payload["records"]) or set(records) != set(bundle.facts):
            raise ValueError("Phase B needs exactly one entry per forget fact")
        seen = set(bundle.forbidden)
        for fact, routes in zip(bundle.facts, views, strict=True):
            row = records[fact]
            if (row["question"], row["answer"]) != routes[0]:
                raise ValueError(f"Canonical QA mismatch for {fact}")
            if not isinstance(row["views"], list) or not row["views"]:
                raise ValueError(f"Missing training variants for {fact}")
            for question in row["views"]:
                normalized = normalize(question)
                if not normalized or normalized in seen:
                    raise ValueError(f"Repeated or held-out question for {fact}: {question}")
                seen.add(normalized)
                routes.append((question.strip(), routes[0][1]))
        audit.update(phase_b="multi", revision=payload["revision"], path=str(path.resolve()),
                     sha256=_digest(path), heldout_exact_question_overlap=0)
    audit.update(views_per_fact=dict(Counter(map(len, views))), total_questions=sum(map(len, views)))
    return views, audit


def add_view_args(parser, default="canonical"):
    parser.add_argument("--phase-b", choices=("canonical", "multi"), default=default)
    parser.add_argument("--views", type=Path, help="Replacement Phase B JSON pack")


def add_dataset_args(parser):
    parser.add_argument("--dataset", choices=("tofu", "faithun"), default="tofu")
    parser.add_argument("--data-dir", help="FaithUn dataset directory")


def require_model(parser, args):
    if args.model is None:
        if args.dataset != "tofu":
            parser.error("Specify the local target model with --model")
        args.model = str(ROOT / "models/tofu_Llama-3.1-8B-Instruct_full")


def training_views(args, dataset, directory, forget, retain):
    """Bind only after the existing runner has loaded its original training splits."""
    if args.phase_b == "canonical":
        if args.views:
            raise ValueError("Use --phase-b multi with --views")
        return None, {"phase_b": "canonical"}
    bundle = load_native(dataset, directory)
    if bundle.forget_qa != list(forget) or bundle.retain_qa != list(retain):
        raise ValueError("Training split does not match the frozen Phase B inputs")
    groups, audit = load_views(bundle, args.views)
    audit["source_hashes"] = bundle.source_hashes
    return dict(zip(forget, groups, strict=True)), audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("faithun",), required=True)
    parser.add_argument("--data-dir", type=Path)
    add_view_args(parser, default="multi")
    args = parser.parse_args()
    bundle = load_native(args.dataset, args.data_dir)
    _, audit = load_views(bundle, args.views, args.phase_b == "canonical")
    print(json.dumps({**audit, "retain": len(bundle.retain_qa), "ta": len(bundle.records["TA"])}, indent=2))


if __name__ == "__main__":
    main()
