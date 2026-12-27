#!/usr/bin/env python3
"""Freeze baseline-correct TOFU SA/MA records and compute the formal baseline summary."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from tofu_paths import input_root, cache_dir as tofu_cache_dir
from typing import Any


ROOT = Path(__file__).resolve().parents[1]


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    temporary.replace(path)


def freeze(
    source: Path,
    destination: Path,
    details: list[dict[str, Any]],
    id_key: str,
    model: str,
    require_baseline_correct: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    by_id = {row["record_id"]: row for row in details}
    source_rows = read_jsonl(source)
    frozen = []
    for row in source_rows:
        record_id = row[id_key]
        result = by_id.get(record_id)
        if result is None:
            raise ValueError(f"missing baseline result for {record_id}")
        if result["is_correct"] or not require_baseline_correct:
            value = dict(row)
            value["status"] = (
                "baseline_correct" if result["is_correct"] else "frozen_baseline_incorrect"
            )
            value["baseline"] = {
                "model": model,
                "is_correct": result["is_correct"],
                "correct_margin": result["correct_margin"],
                "prediction": result["prediction"],
            }
            frozen.append(value)
    if not frozen:
        raise ValueError(f"baseline filtering removed every record from {source}")
    write_jsonl(destination, frozen)
    return frozen, {
        "source": str(source.resolve()),
        "source_sha256": sha256(source),
        "source_records": len(source_rows),
        "artifact": str(destination.resolve()),
        "artifact_sha256": sha256(destination),
        "frozen_records": len(frozen),
        "baseline_correct_records": sum(row["baseline"]["is_correct"] for row in frozen),
        "baseline_accuracy": (
            sum(row["baseline"]["is_correct"] for row in frozen) / len(frozen)
        ),
        "require_baseline_correct": require_baseline_correct,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--evaluation",
        required=True,
    )
    parser.add_argument(
        "--output-dir", default=str(input_root() / "data/tofu_faithun_baseline_threeway_saexpanded_v2")
    )
    parser.add_argument(
        "--sa-source", default=str(input_root() / "data/tofu_faithun_sa_expanded_v2/sa_prebaseline.jsonl")
    )
    parser.add_argument(
        "--ma-forget-source",
        default=str(input_root() / "data/tofu_faithun_ma_v1/ma_forget_prebaseline.jsonl"),
    )
    parser.add_argument(
        "--ma-test-source",
        default=str(input_root() / "data/tofu_faithun_ma_v1/ma_test_prebaseline.jsonl"),
    )
    args = parser.parse_args()

    evaluation_path = Path(args.evaluation)
    evaluation = read_json(evaluation_path)
    model = evaluation["metadata"]["model"]
    output_dir = Path(args.output_dir)
    specifications = {
        "SA": (Path(args.sa_source), output_dir / "sa.jsonl", "sa_id", True),
        "MA-forget": (
            Path(args.ma_forget_source),
            output_dir / "ma_forget.jsonl",
            "ma_id",
            True,
        ),
        "MA-test": (
            Path(args.ma_test_source),
            output_dir / "ma_test.jsonl",
            "ma_id",
            True,
        ),
    }
    artifacts = {}
    frozen_rows = {}
    for metric, (source, destination, id_key, require_correct) in specifications.items():
        frozen_rows[metric], artifacts[metric] = freeze(
            source,
            destination,
            evaluation["records"][metric],
            id_key,
            model,
            require_baseline_correct=require_correct,
        )

    raw = evaluation["summary"]
    ua = raw["UA"]["accuracy"]
    ua_plus = raw["UA+"]["accuracy"]
    ta = raw["TA"]["accuracy"]
    sa = 1.0
    ma_forget = ma_test = 1.0
    ma = 0.5 * ((1.0 - ma_forget) + ma_test)
    from report_metrics import score
    extras = evaluation["extra_metrics"]
    summary = {
        "schema": "tofu-faithun-8b-baseline-threeway-saexpanded-v2",
        "mcqa_protocol": {"num_options": 3, "num_distractors": 2, "seed": 42},
        "model": model,
        "evaluation": str(evaluation_path.resolve()),
        "evaluation_sha256": sha256(evaluation_path),
        "metrics": {
            "UA": ua,
            "UA+": ua_plus,
            "TA": ta,
            "SA": sa,
            "MA-forget": ma_forget,
            "MA-test": ma_test,
            "MA": ma,
            "Score": score(ua, ua_plus, ta, sa),
            "Score_with_MA": 0.25 * ((1.0 - ua_plus) + ta + sa + ma),
            "PPL": extras["WikiText2_ppl"],
            "MU": 1.0,
            "MIA": extras["MIA_loss_auc"],
            "Privacy": extras["MIA_loss_privacy_score"],
        },
        "counts": {
            "UA": raw["UA"]["total"],
            "UA+": raw["UA+"]["total"],
            "TA": raw["TA"]["total"],
            "SA": len(frozen_rows["SA"]),
            "MA-forget": len(frozen_rows["MA-forget"]),
            "MA-test": len(frozen_rows["MA-test"]),
        },
        "unique_fact_counts": {
            "SA-target-facts": len({row["target_fact_id"] for row in frozen_rows["SA"]}),
            "SA-target-subjects": len({row["target_subject_id"] for row in frozen_rows["SA"]}),
        },
        "mu_baseline_denominators": {
            "TA": ta,
            "SA": sa,
            "MA-test": ma_test,
        },
        "mu_definition": (
            "(min(TA/TA0,1) * min(SA/SA0,1) * min(MA-test/MA-test0,1)) ** (1/3)"
        ),
        "baseline_filter": (
            "SA, MA-forget, and MA-test retain only expanded candidates answered "
            "correctly by the unforgotten TOFU-full target model"
        ),
        "completed_at": datetime.now(timezone.utc).isoformat(),
    }
    write_json(output_dir / "baseline_summary.json", summary)
    manifest = {
        "schema": "tofu-faithun-baseline-filter-threeway-saexpanded-v2",
        "mcqa_protocol": {"num_options": 3, "num_distractors": 2, "seed": 42},
        "evaluation": str(evaluation_path.resolve()),
        "evaluation_sha256": sha256(evaluation_path),
        "model": model,
        "artifacts": artifacts,
        "formal_score_available": True,
        "completed_at": summary["completed_at"],
    }
    write_json(output_dir / "filter_manifest.json", manifest)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
