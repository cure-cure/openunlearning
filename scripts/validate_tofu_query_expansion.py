#!/usr/bin/env python3
"""Global deterministic validation for generated TOFU expansion JSONL."""
import argparse, json, re
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path
from tofu_paths import input_root, cache_dir as tofu_cache_dir
from datasets import load_dataset

EXPECTED = {"rephrase": 2, "mcq": 1, "true_false": 2,
            "fill_blank": 1, "multilingual": 2}

def norm(text):
    return re.sub(r"[^\w]+", " ", text.casefold()).strip()

def tokens(text):
    return set(norm(text).split())

def similarity(a, b):
    na, nb = norm(a), norm(b)
    seq = SequenceMatcher(None, na, nb).ratio()
    ta, tb = tokens(a), tokens(b)
    jac = len(ta & tb) / max(1, len(ta | tb))
    return seq, jac

def read_jsonl(path):
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text().splitlines() if x]

def relation(question):
    q = norm(question)
    rules = [
      ("parents_occupations", ("occupations of", "parents")),
      ("parent_profession", ("profession", "father")),
      ("book_title", ("title",)),
      ("award", ("award",)),
      ("birth", ("born",)),
      ("identity", ("identify",)),
      ("influence", ("influenc",)),
      ("theme", ("theme",))]
    for name, terms in rules:
        if all(term in q for term in terms): return name
    return "other"

def main():
    p = argparse.ArgumentParser()
    p.add_argument("output_dir", type=Path)
    p.add_argument("--cache-dir", default=".hf_cache/datasets")
    p.add_argument("--report", type=Path)
    p.add_argument("--expected-sources", type=int)
    p.add_argument("--sequence-threshold", type=float, default=.92)
    p.add_argument("--jaccard-threshold", type=float, default=.88)
    args = p.parse_args()
    views = read_jsonl(args.output_dir / "train.jsonl")
    manifests = read_jsonl(args.output_dir / "source_manifest.jsonl")
    data = load_dataset("locuslab/TOFU", "forget10_perturbed", split="train",
                        cache_dir=args.cache_dir)
    errors, warnings = [], []
    by_source = defaultdict(list)
    for view in views: by_source[view["sample_id"]].append(view)
    ids = [x["view_id"] for x in views]
    if len(ids) != len(set(ids)): errors.append("duplicate_view_ids")
    if len(by_source) != len(manifests): errors.append("source_manifest_count_mismatch")
    if args.expected_sources is not None and len(by_source) != args.expected_sources:
        errors.append(f"expected_{args.expected_sources}_sources_got_{len(by_source)}")
    seen_questions = {}
    relation_counts = Counter()
    for manifest in manifests:
        sid, row = manifest["sample_id"], manifest["row_index"]
        group = by_source[sid]
        counts = Counter(x["view_type"] for x in group)
        for kind, count in EXPECTED.items():
            if counts[kind] != count:
                errors.append(f"{sid}:expected_{count}_{kind}_got_{counts[kind]}")
        if counts["constraint"] not in (0, 1):
            errors.append(f"{sid}:invalid_constraint_count")
        relation_counts[relation(data[row]["question"])] += 1
        official = data[row]["paraphrased_question"]
        original = data[row]["question"]
        for view in group:
            q = view["question"]
            if view["view_type"] == "rephrase":
                for label, ref in (("original", original), ("official", official)):
                    seq, jac = similarity(q, ref)
                    if seq >= args.sequence_threshold or jac >= args.jaccard_threshold:
                        errors.append(f"{view['view_id']}:near_duplicate_{label}:{seq:.3f}:{jac:.3f}")
            key = norm(q)
            if key in seen_questions and seen_questions[key] != sid:
                errors.append(f"{view['view_id']}:cross_source_exact_duplicate")
            seen_questions[key] = sid
            if view["view_type"] == "constraint":
                for support in view["supporting_sample_ids"]:
                    try: support_row = int(support.split(":", 2)[1])
                    except (ValueError, IndexError):
                        errors.append(f"{view['view_id']}:malformed_support_id"); continue
                    if support_row // 20 != row // 20 or support_row == row:
                        errors.append(f"{view['view_id']}:cross_entity_or_target_support")
            forbidden = ("official_paraphrased_question", "official_paraphrased_answer")
            if any(key in view for key in forbidden):
                errors.append(f"{view['view_id']}:official_paraphrase_text_in_train")
    report = {
      "accepted": not errors, "sources": len(by_source), "views": len(views),
      "view_type_counts": dict(Counter(x["view_type"] for x in views)),
      "language_counts": dict(Counter(x["language"] for x in views)),
      "relation_counts": dict(relation_counts), "errors": errors,
      "warnings": warnings}
    target = args.report or args.output_dir / "validation_report.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if not errors else 1

if __name__ == "__main__":
    raise SystemExit(main())
