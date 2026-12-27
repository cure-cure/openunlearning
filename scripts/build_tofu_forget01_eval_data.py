#!/usr/bin/env python3
"""Build and audit the TOFU forget01 original-style cyclic v4 pre-baseline data."""

import argparse
import json
from pathlib import Path
from tofu_paths import input_root, cache_dir as tofu_cache_dir

from build_tofu_forget10_eval_data import (
    ROOT,
    REVISION,
    SEED,
    arrow_rows,
    atomic_json,
    atomic_jsonl,
    build_retain_split,
    build_sa,
    read_jsonl,
    sha256,
)
from eval_tofu_faithun_manifest import build_mia_records, build_unified_mcqa_records
from evals.tofu_faithun_manifest import normalize


def remap_ma(rows, split, offset, source):
    output = []
    for row in rows:
        indices = [hop["row_index"] - offset for hop in row["hop_path"]]
        if not all(0 <= index < len(source) for index in indices):
            continue
        hops = []
        for hop, index in zip(row["hop_path"], indices, strict=True):
            if any(normalize(hop[key]) != normalize(source[index][key]) for key in ("question", "answer")):
                raise ValueError(f"official hop mismatch for {row['ma_id']}")
            hops.append(dict(hop, row_index=index, dataset_config=split, fact_id=f"{split}:{index}"))
        output.append(dict(
            row, root_split=split, hop_path=hops,
            root_fact_id=hops[0]["fact_id"], target_fact_id=hops[-1]["fact_id"],
        ))
    return output


def build_bundle(output, official_cache):
    cache = tofu_cache_dir()
    full, full_path = arrow_rows(cache, "full")
    perturbed10, perturbed10_path = arrow_rows(cache, "forget10_perturbed")
    perturbed01, perturbed01_path = arrow_rows(official_cache, "forget01_perturbed")
    retain99, forget01 = full[:3960], full[3960:]
    if len(full) != 4000 or len(perturbed10) != 400 or perturbed01 != perturbed10[360:]:
        raise ValueError("official forget01_perturbed must exactly match forget10_perturbed rows 360:400")
    for key in ("question", "answer"):
        if [r[key] for r in forget01] != [r[key] for r in perturbed01]:
            raise ValueError(f"official forget01 {key} differs from full rows 3960:4000")

    parent = input_root() / "data/tofu_forget10_eval_v1"
    manifest_source = parent / "data_manifest_forget10.json"
    manifest = json.loads(manifest_source.read_text())
    augmentation = []
    for index, (row, official) in enumerate(zip(manifest["forget"][360:], perturbed01, strict=True)):
        if (row["base"], row["answer"], row["official"], row["mc_answer"], row["false"]) != (
            official["question"], official["answer"], official["paraphrased_question"],
            official["paraphrased_answer"], official["perturbed_answer"],
        ):
            raise ValueError(f"official forget01 augmentation identity mismatch at row {index}")
        questions = [row["base"], *row["test"]]
        if len(set(map(normalize, questions))) != 4 or row["mia_test"] != row["test"][1:]:
            raise ValueError(f"invalid inherited UA+/MIA routes at row {index}")
        augmentation.append(dict(
            row, id=f"forget01-{index}", source_split="forget01", source_row_index=index,
            augmentation_provenance=f"frozen forget10 augmentation row {360 + index}",
        ))
    manifest_path = output / "data_manifest_forget01.json"
    atomic_json(manifest_path, {
        "forget": augmentation, "nonmembers": manifest["nonmembers"],
        "retain": [], "sa": {"forget": [], "retain": []},
        "forget01_build_metadata": {
            "schema": "tofu-forget01-augmentation-v1",
            "source": "forget10 augmentation rows 360:400",
            "retain_and_sa_artifacts": "see the standalone evaluation JSONL files",
        },
    })
    atomic_jsonl(output / "forget_canonical.jsonl", forget01)

    ua_source = parent / "ua_original_style_candidates.json"
    old_ua = json.loads(ua_source.read_text())
    if len(old_ua["rows"]) != 400 or old_ua["audit"]["automatic_failures"]:
        raise ValueError("invalid frozen forget10 UA source artifact")
    ua = [
        dict(row, row_index=index, inherited_forget10_row_index=row["row_index"])
        for index, row in enumerate(old_ua["rows"][360:])
    ]
    ua_path = output / "ua_original_style_candidates.json"
    atomic_json(ua_path, {
        "schema": "tofu-forget01-ua-original-answer-style-candidates-v1",
        "construction": {"source": "frozen forget10 candidates rows 360:400"},
        "audit": {
            "rows": len(ua), "automatic_failures": [],
            "manual_format_override_rows": [r["row_index"] for r in ua if r["manual_format_override"]],
        },
        "rows": ua,
    })

    build_retain_split(retain99, output, retain_split="retain99")
    facts_path = input_root() / "data/tofu_faithun_sa_v1/extracted_facts.jsonl"
    facts = read_jsonl(facts_path)
    for row in facts:
        offset = {"forget05": 3800, "retain95": 0}.get(row["dataset_config"])
        if offset is None:
            continue
        official = full[offset + int(row["source_row_index"])]
        if any(normalize(row[f"evidence_{k}"]) != normalize(official[k]) for k in ("question", "answer")):
            raise ValueError(f"official SA evidence mismatch at {row['fact_id']}")
    build_sa(facts, {"forget": augmentation}, output, 200, forget_split="forget01")

    ma_forget_source = parent / "ma_forget_prebaseline.jsonl"
    ma_test_source = parent / "ma_test_prebaseline.jsonl"
    ma_forget = remap_ma(read_jsonl(ma_forget_source), "forget01", 360, forget01)
    ma_test = remap_ma(read_jsonl(ma_test_source), "retain99", 0, retain99)
    if len(ma_forget) != 37 or len(ma_test) != 310:
        raise ValueError("unexpected source coverage for MA-forget/MA-test")
    ma_forget_path = output / "ma_forget_prebaseline.jsonl"
    ma_test_path = output / "ma_test_prebaseline.jsonl"
    atomic_jsonl(ma_forget_path, ma_forget)
    atomic_jsonl(ma_test_path, ma_test)

    records, audit = build_unified_mcqa_records(
        manifest_path=manifest_path,
        forget05_cache_dir=cache,
        ta_path=output / "ta_heldout.jsonl",
        retain_loss_path=output / "retain_loss.jsonl",
        sa_path=output / "sa_prebaseline.jsonl",
        ma_forget_path=ma_forget_path,
        ma_test_path=ma_test_path,
        ua_candidates_path=ua_path,
        seed=SEED,
        forget_split="forget01",
    )
    for name, rows in records.items():
        if len({row.record_id for row in rows}) != len(rows) or any(len(row.options) != 3 for row in rows):
            raise ValueError(f"invalid or duplicate v4 record in {name}")
    for i, row in enumerate(records["UA"]):
        for variant in records["UA+"][3 * i:3 * i + 3]:
            if (variant.fact_id, variant.options, variant.correct_index) != (
                row.fact_id, row.options, row.correct_index,
            ):
                raise ValueError("UA and UA+ candidate order drift")
    mia = build_mia_records(manifest_path)
    mia_questions = {key: {normalize(row["question"]) for row in rows} for key, rows in mia.items()}
    if mia_questions["forget"] & mia_questions["nonmember"] or (
        mia_questions["nonmember"] & {normalize(row["question"]) for row in full}
    ):
        raise ValueError("MIA nonmember questions overlap TOFU member questions")
    counts = dict(audit["record_counts"])
    counts.update(
        retain_loss=3160,
        **{"MIA-forget": len(mia["forget"]), "MIA-nonmember": len(mia["nonmember"])},
    )
    sources = (
        full_path, perturbed01_path, perturbed10_path, manifest_source,
        ua_source, facts_path, ma_forget_source, ma_test_source,
    )
    overlap = audit["retain_overlap_audit"]
    atomic_json(output / "bundle_audit.json", {
        "schema": "tofu-forget01-eval-prebaseline-bundle-v1",
        "status": "pre_baseline",
        "official_revision": REVISION,
        "source_mapping": "forget01 = official full[3960:4000]; retain99 = official full[:3960]",
        "record_counts": counts,
        "sources_sha256": {str(path.relative_to(input_root())): sha256(path) for path in sources},
        "artifacts_sha256": {
            path.name: sha256(path) for path in sorted(output.iterdir())
            if path.is_file() and path.name != "bundle_audit.json"
        },
        "negative_answer_audit": audit["negative_answer_audit"],
        "sa_target_split_counts": overlap["SA"]["target_allocation_counts"],
        "ma_test_retain_loss_overlap": overlap["MA-test"]["records_with_any_hop_in_retain_loss"],
        "mia": "80 forget / 400 nonmember expected, pooled unpaired ROC-AUC",
        "ppl": "same pinned WikiText-2 protocol as forget05/forget10",
        "baseline_required": ["SA", "MA-forget", "MA-test", "MA", "Score", "MU"],
    })
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--official-cache", type=Path, default=tofu_cache_dir())
    args = parser.parse_args()
    build_bundle(input_root() / "data/tofu_forget01_eval_v1", args.official_cache.resolve())
