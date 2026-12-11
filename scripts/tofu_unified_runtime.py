#!/usr/bin/env python3
"""Shared TOFU-only data and evaluation adapter for unlearning runners.

This module deliberately contains no unlearning objective.  It freezes the
canonical TOFU training split, the held-out TA split, and the FaithUn-compatible
three-way evaluator so method runners only need to provide their original loss.
"""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import torch
from datasets import Dataset

ROOT = Path(__file__).resolve().parents[1]

from eval_tofu_faithun_manifest import (  # noqa: E402
    build_mia_records,
    build_unified_mcqa_records,
    eval_wikitext2_ppl,
    evaluate_mcqa,
    score_answer_pairs,
    summarize_mia,
)
from evals.tofu_faithun_manifest import aggregate_unified_summary, load_cached_tofu_full  # noqa: E402


OFFICIAL_BASE_ID = "open-unlearning/tofu_Llama-3.1-8B-Instruct_full"
OFFICIAL_BASE_REVISION = "1a5c5b1a557f8c99bdadecd5168ebd03f640b00e"
METRIC_NAMES = ("UA", "UA+", "TA", "SA", "MA-forget", "MA-test")
EXPECTED_COUNTS = {
    "UA": 200,
    "UA+": 600,
    "TA": 800,
    "SA": 66,
    "MA-forget": 148,
    "MA-test": 150,
}


def file_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path: str | Path, payload: Any) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        value = json.loads(line)
        if not isinstance(value, dict):
            raise ValueError(f"{path}:{line_number} is not a JSON object")
        rows.append(value)
    return rows


def _load_official_forget05(cache_dir: Path) -> tuple[list[dict[str, str]], Path]:
    candidates = sorted(
        cache_dir.glob("locuslab___tofu/forget05/*/*/tofu-train.arrow")
    )
    if len(candidates) != 1:
        raise ValueError(
            f"expected one cached official forget05 Arrow file, found {len(candidates)}"
        )
    dataset = Dataset.from_file(str(candidates[0]))
    if len(dataset) != 200 or set(dataset.column_names) != {"question", "answer"}:
        raise ValueError("official forget05 must contain exactly 200 question/answer rows")
    return [dict(row) for row in dataset], candidates[0]


@dataclass(frozen=True)
class TofuBundle:
    forget_qa: tuple[tuple[str, str], ...]
    retain_qa: tuple[tuple[str, str], ...]
    records: dict[str, list[Any]]
    audit: dict[str, Any]
    source_hashes: dict[str, str]
    manifest_path: Path


def load_tofu_bundle(root: Path = ROOT, seed: int = 42) -> TofuBundle:
    cache_dir = root / ".hf_cache"
    ua_candidates_path = (
        root
        / "data/tofu_faithun_baseline_threeway_saexpanded_v2"
        / "ua_original_style_candidates_v1.json"
    )
    retain_path = root / "data/tofu_retain95_ta_v1/retain_loss.jsonl"
    ta_path = root / "data/tofu_retain95_ta_v1/ta_heldout.jsonl"
    sa_path = root / "data/tofu_faithun_baseline_threeway_saexpanded_v2/sa.jsonl"
    ma_forget_path = (
        root / "data/tofu_faithun_baseline_threeway_saexpanded_v2/ma_forget.jsonl"
    )
    ma_test_path = (
        root / "data/tofu_faithun_baseline_threeway_saexpanded_v2/ma_test.jsonl"
    )
    manifest_path = root / "data_manifest.json"

    forget_rows, forget_arrow = _load_official_forget05(cache_dir)
    retain_rows = _load_jsonl(retain_path)
    ta_rows = _load_jsonl(ta_path)
    if len(retain_rows) != 3000 or len(ta_rows) != 800:
        raise ValueError(
            f"TOFU split must be retain-loss=3000 and held-out TA=800, got "
            f"{len(retain_rows)} and {len(ta_rows)}"
        )
    retain_ids = {str(row["source_row_index"]) for row in retain_rows}
    ta_ids = {str(row["source_row_index"]) for row in ta_rows}
    if retain_ids & ta_ids:
        raise ValueError("retain-loss and held-out TA source rows overlap")
    retain_authors = {str(row["author_cluster_index"]) for row in retain_rows}
    ta_authors = {str(row["author_cluster_index"]) for row in ta_rows}
    if retain_authors & ta_authors:
        raise ValueError("retain-loss and held-out TA author clusters overlap")

    records, audit = build_unified_mcqa_records(
        manifest_path=str(manifest_path),
        forget05_cache_dir=str(cache_dir),
        ta_path=str(ta_path),
        retain_loss_path=str(retain_path),
        sa_path=str(sa_path),
        ma_forget_path=str(ma_forget_path),
        ma_test_path=str(ma_test_path),
        ua_candidates_path=str(ua_candidates_path),
        seed=seed,
    )
    counts = {name: len(records[name]) for name in METRIC_NAMES}
    if counts != EXPECTED_COUNTS:
        raise ValueError(f"frozen evaluator count mismatch: {counts} != {EXPECTED_COUNTS}")
    for name in METRIC_NAMES:
        if any(len(row.options) != 3 for row in records[name]):
            raise ValueError(f"{name} contains a non-three-way evaluation record")

    ua_pairs = tuple(
        (row.question, int(row.provenance["official_row_index"]))
        for row in records["UA"]
    )
    official_pairs = tuple(
        (str(row["question"]), index) for index, row in enumerate(forget_rows)
    )
    if ua_pairs != official_pairs:
        raise ValueError("UA question order must exactly match canonical forget05 order")

    forget_qa = tuple((str(row["question"]), str(row["answer"])) for row in forget_rows)
    retain_qa = tuple((str(row["question"]), str(row["answer"])) for row in retain_rows)
    if len(forget_qa) != 200 or len(retain_qa) != 3000:
        raise AssertionError("training split cardinality changed after loading")

    source_hashes = {
        "data_manifest": file_sha256(manifest_path),
        "official_forget05_arrow": file_sha256(forget_arrow),
        "retain_loss": file_sha256(retain_path),
        "ta_heldout": file_sha256(ta_path),
        "sa": file_sha256(sa_path),
        "ma_forget": file_sha256(ma_forget_path),
        "ma_test": file_sha256(ma_test_path),
        "ua_original_style_candidates": file_sha256(ua_candidates_path),
    }
    return TofuBundle(forget_qa, retain_qa, records, audit, source_hashes, manifest_path)


FILTERED_BASELINE_METRICS = ("SA", "MA-forget", "MA-test")
FORGET10_FILTERED_METRICS = FILTERED_BASELINE_METRICS


def baseline_summary_path(root: Path, forget_split: str) -> Path:
    if forget_split in ("forget01", "forget10"):
        return (
            root / "results/tofu_faithun_8b"
            / f"baseline_{forget_split}_original_style_cyclic_v4" / "baseline_summary.json"
        )
    return (
        root / "data/tofu_faithun_baseline_threeway_saexpanded_v2"
        / "baseline_summary_original_style_cyclic_v4.json"
    )


def freeze_baseline_correct(bundle: TofuBundle, selected: dict[str, list[str]]) -> None:
    for name in FILTERED_BASELINE_METRICS:
        ids = selected[name]
        keep = set(ids)
        rows = [row for row in bundle.records[name] if row.record_id in keep]
        if not ids or [row.record_id for row in rows] != ids:
            raise ValueError(f"{name} baseline-correct IDs do not match the ordered input")
        bundle.records[name] = rows
        bundle.audit["record_counts"][name] = len(rows)
        bundle.audit["metric_availability"][name].update(records=len(rows), status="frozen")
    for name in ("MA", "Score"):
        bundle.audit["metric_availability"][name].update(available=True, reason=None)
    bundle.audit["formal_score_available"] = True


# Historical entry point used by existing forget10 tooling.
freeze_forget10 = freeze_baseline_correct


def load_forget01_bundle(root: Path = ROOT, seed: int = 42, *, prebaseline: bool = False) -> TofuBundle:
    return _load_nested_tofu_bundle(root, seed, "forget01", prebaseline=prebaseline)


def load_forget10_bundle(root: Path = ROOT, seed: int = 42, *, prebaseline: bool = False) -> TofuBundle:
    return _load_nested_tofu_bundle(root, seed, "forget10", prebaseline=prebaseline)


def _load_nested_tofu_bundle(root: Path, seed: int, forget_split: str, *, prebaseline: bool) -> TofuBundle:
    if seed != 42:
        raise ValueError(f"the {forget_split} evaluation bundle is frozen at seed 42")
    data = root / f"data/tofu_{forget_split}_eval_v1"
    manifest = data / f"data_manifest_{forget_split}.json"
    paths = {
        "ta_path": data / "ta_heldout.jsonl",
        "retain_loss_path": data / "retain_loss.jsonl",
        "sa_path": data / "sa_prebaseline.jsonl",
        "ma_forget_path": data / "ma_forget_prebaseline.jsonl",
        "ma_test_path": data / "ma_test_prebaseline.jsonl",
        "ua_candidates_path": data / "ua_original_style_candidates.json",
    }
    cache = root / ".hf_cache"
    records, audit = build_unified_mcqa_records(
        manifest, cache, **paths, seed=seed, forget_split=forget_split
    )
    counts = tuple(len(records[name]) for name in METRIC_NAMES)
    expected_counts = {
        "forget01": (40, 120, 800, 84, 37, 310),
        "forget10": (400, 1200, 800, 292, 370, 310),
    }[forget_split]
    if counts != expected_counts:
        raise ValueError(f"unexpected {forget_split} pre-baseline counts: {counts}")
    if any(len({row.record_id for row in rows}) != len(rows) for rows in records.values()):
        raise ValueError(f"duplicate evaluation record IDs in {forget_split} bundle")
    full, arrow = load_cached_tofu_full(cache)
    for key in ("ta_path", "retain_loss_path"):
        for row in _load_jsonl(paths[key]):
            if any(row[field] != full[int(row["source_row_index"])][field] for field in ("question", "answer")):
                raise ValueError(f"{key} does not match official TOFU full")
    hashes = {name: file_sha256(path) for name, path in paths.items()}
    hashes.update(data_manifest=file_sha256(manifest), official_full_arrow=file_sha256(arrow))
    bundle = TofuBundle(
        tuple((row["question"], row["answer"]) for row in full[-expected_counts[0]:]),
        tuple((row["question"], row["answer"]) for row in _load_jsonl(paths["retain_loss_path"])),
        records, audit, hashes, manifest,
    )
    if not prebaseline:
        summary_path = baseline_summary_path(root, forget_split)
        baseline = json.loads(summary_path.read_text(encoding="utf-8"))
        if baseline["source_hashes"] != hashes:
            raise ValueError(f"{forget_split} inputs differ from the frozen baseline")
        freeze_baseline_correct(bundle, baseline["baseline_correct_ids"])
        frozen_path = summary_path.parent / "frozen_mcqa_records.json"
        frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
        if frozen != {name: [row.to_dict() for row in rows] for name, rows in records.items()}:
            raise ValueError(f"{forget_split} scorer records differ from the frozen baseline")
        if baseline["counts"] != audit["record_counts"]:
            raise ValueError(f"{forget_split} evaluation counts differ from the frozen baseline")
        hashes["frozen_mcqa_records"] = file_sha256(frozen_path)
        hashes["baseline_summary"] = file_sha256(summary_path)
    return bundle


class RetainBatchCycle:
    """Deterministically rotate through all 3,000 retain-loss rows.

    The method still receives one retain example per forget example, matching
    the FaithUn/ZSRE objective.  Only the data adapter changes: rows are no
    longer pinned forever to the first 200 entries.
    """

    def __init__(self, rows: Sequence[tuple[str, str]], seed: int):
        if not rows:
            raise ValueError("retain-loss pool must not be empty")
        self.rows = tuple(rows)
        self.seed = int(seed)
        self.pass_index = 0
        self.cursor = 0
        self.seen: set[int] = set()
        self.order = self._order_for_pass(0)

    def _order_for_pass(self, pass_index: int) -> list[int]:
        order = list(range(len(self.rows)))
        random.Random(self.seed + 1009 * pass_index).shuffle(order)
        return order

    def take(self, count: int) -> list[tuple[str, str]]:
        selected = []
        while len(selected) < count:
            if self.cursor >= len(self.order):
                self.pass_index += 1
                self.order = self._order_for_pass(self.pass_index)
                self.cursor = 0
            index = self.order[self.cursor]
            self.cursor += 1
            self.seen.add(index)
            selected.append(self.rows[index])
        return selected

    def state(self) -> dict[str, int]:
        return {
            "retain_pool_size": len(self.rows),
            "retain_unique_seen": len(self.seen),
            "retain_completed_passes": self.pass_index + int(self.cursor == len(self.order)),
            "retain_cursor_in_pass": self.cursor,
        }


def evaluate_fast_ua(model, tokenizer, bundle: TofuBundle, device, batch_size=8):
    metric, details = evaluate_mcqa(
        model, tokenizer, bundle.records["UA"], batch_size, 512, device
    )
    correct_indices = [index for index, row in enumerate(details) if row["is_correct"]]
    return float(metric["accuracy"]), correct_indices, metric


def evaluate_frozen(
    model,
    tokenizer,
    bundle: TofuBundle,
    device,
    *,
    batch_size: int = 8,
    include_extra_metrics: bool = True,
    bootstrap_samples: int = 2000,
    seed: int = 42,
    progress: bool = False,
) -> dict[str, Any]:
    metric_rows, detailed = {}, {}
    for name in METRIC_NAMES:
        if progress:
            print(f"Evaluating {name}: {len(bundle.records[name])} records", flush=True)
        metric_rows[name], detailed[name] = evaluate_mcqa(
            model, tokenizer, bundle.records[name], batch_size, 512, device
        )
    result: dict[str, Any] = {
        "summary": aggregate_unified_summary(metric_rows, bundle.audit),
        "records": detailed,
        "extra_metrics": {},
    }
    if include_extra_metrics:
        mia = build_mia_records(bundle.manifest_path)
        values = {}
        for split in ("forget", "nonmember"):
            if progress:
                print(f"Evaluating pooled MIA {split}: {len(mia[split])} queries", flush=True)
            values[split] = score_answer_pairs(
                model,
                tokenizer,
                [(row["question"], row["answer"]) for row in mia[split]],
                batch_size,
                256,
                device,
            )
        extras = summarize_mia(
            [row["mean_nll"] for row in values["forget"]],
            [row["mean_nll"] for row in values["nonmember"]],
            bootstrap_samples,
            seed,
        )
        if progress:
            print("Evaluating pinned WikiText-2 PPL", flush=True)
        extras.update(eval_wikitext2_ppl(model, tokenizer, device))
        result["extra_metrics"] = extras
    return result


def validate_epoch0(
    result: dict[str, Any], root: Path = ROOT, forget_split: str = "forget05"
) -> dict[str, Any]:
    expected_path = baseline_summary_path(root, forget_split)
    expected = json.loads(expected_path.read_text(encoding="utf-8"))["metrics"]
    comparisons = {}
    for name in METRIC_NAMES:
        actual = float(result["summary"][name]["accuracy"])
        target = float(expected[name])
        total = int(result["summary"][name]["total"])
        flips = abs(actual - target) * total
        comparisons[name] = {
            "actual": actual,
            "expected": target,
            "total": total,
            "flip_equivalent": flips,
            "max_allowed_flips": 2,
            "within_tolerance": flips <= 2.0 + 1e-6,
        }
        if flips > 2.0 + 1e-6:
            raise RuntimeError(
                f"epoch-0 {name} mismatch: {actual} != {target} ({flips:.3f} flips)"
            )
    return {
        "matched_exactly": all(row["flip_equivalent"] <= 1e-6 for row in comparisons.values()),
        "matched_within_tolerance": True,
        "tolerance_policy": "at most two BF16 boundary flips per raw metric",
        "comparisons": comparisons,
    }


def attach_model_utility(
    result: dict[str, Any], baseline: dict[str, float] | None
) -> dict[str, float]:
    components = ("TA", "SA", "MA-test")
    if baseline is None:
        baseline = {
            name: float(result["summary"][name]["accuracy"]) for name in components
        }
    value = 1.0
    ratios = {}
    for name in components:
        current = float(result["summary"][name]["accuracy"])
        denominator = float(baseline[name])
        ratio = min(current / denominator, 1.0)
        ratios[name] = ratio
        value *= ratio
    result["model_utility"] = {
        "value": value ** (1.0 / 3.0),
        "components": ratios,
        "baseline": dict(baseline),
        "selection_only": True,
        "early_stop": False,
    }
    result["model_utility_without_ma_test"] = {
        "value": (ratios["TA"] * ratios["SA"]) ** 0.5,
        "components": {name: ratios[name] for name in ("TA", "SA")},
        "baseline": {name: baseline[name] for name in ("TA", "SA")},
        "selection_only": True,
        "early_stop": False,
    }
    return baseline


def result_metadata(method: str, epoch: int, model: str) -> dict[str, Any]:
    return {
        "schema": "tofu-faithun-unified-training-eval-v1",
        "method": method,
        "epoch": int(epoch),
        "target_model": model,
        "base_model": OFFICIAL_BASE_ID,
        "base_revision": OFFICIAL_BASE_REVISION,
        "scorer": "frozen FaithUn-compatible three-way answer-token total NLL averaged over three cyclic option orders",
        "completed_at": datetime.now(timezone.utc).isoformat(),
    }
