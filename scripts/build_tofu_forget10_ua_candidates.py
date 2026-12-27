#!/usr/bin/env python3
"""Generate forget10 original-answer-style UA candidates and reuse forget05 rows 200:400."""
from __future__ import annotations

import argparse
import difflib
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from tofu_paths import input_root, cache_dir as tofu_cache_dir

import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from build_tofu_original_style_ua_candidates import SYSTEM, apply_edits, prompt

ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=str(ROOT / "models/tofu_Llama-3.1-8B-Instruct_full"))
    parser.add_argument("--cache-dir", default=str(tofu_cache_dir()))
    parser.add_argument(
        "--reuse",
        default=str(
            input_root()
            / "data/tofu_faithun_baseline_threeway_saexpanded_v2"
            / "ua_original_style_candidates_v1.json"
        ),
    )
    parser.add_argument(
        "--output",
        default=str(input_root() / "data/tofu_forget10_eval_v1/ua_original_style_candidates.json"),
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=192)
    return parser.parse_args()


def load_official(cache_dir: Path) -> tuple[list[dict], Path]:
    paths = sorted(cache_dir.glob("**/locuslab___tofu/forget10_perturbed/*/*/tofu-train.arrow"))
    paths = list(dict.fromkeys(path.resolve() for path in paths))
    if len(paths) > 1:
        by_digest = {hashlib.sha256(path.read_bytes()).hexdigest(): path for path in paths}
        if len(by_digest) == 1:
            paths = [next(iter(by_digest.values()))]
    if len(paths) != 1:
        raise ValueError(f"expected one forget10_perturbed Arrow file, found {len(paths)}")
    rows = [dict(row) for row in Dataset.from_file(str(paths[0]))]
    if len(rows) != 400:
        raise ValueError(f"expected 400 forget10 rows, found {len(rows)}")
    return rows, paths[0]


def normalized(value: str) -> str:
    return " ".join(value.casefold().split())


def validate_reused(rows: list[dict], reuse_path: Path) -> list[dict]:
    payload = json.loads(reuse_path.read_text(encoding="utf-8"))
    reused = payload.get("rows")
    if not isinstance(reused, list) or len(reused) != 200:
        raise ValueError("forget05 reuse artifact must contain exactly 200 rows")
    for offset, candidate in enumerate(reused):
        official = rows[200 + offset]
        if (
            normalized(candidate["question"]) != normalized(official["question"])
            or normalized(candidate["correct_answer"]) != normalized(official["answer"])
            or [normalized(value) for value in candidate["official_counterfactual_sources"]]
            != [normalized(value) for value in official["perturbed_answer"][:2]]
        ):
            raise ValueError(f"forget05 candidate mismatch at forget10 row {200 + offset}")
    return reused


def main() -> None:
    args = parse_args()
    rows, source = load_official(Path(args.cache_dir))
    reuse_path = Path(args.reuse)
    reused = validate_reused(rows, reuse_path)

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, torch_dtype=torch.bfloat16
    ).to("cuda")
    model.eval()

    jobs = [
        (row_index, perturbation_index, rows[row_index]["perturbed_answer"][perturbation_index])
        for row_index in range(200)
        for perturbation_index in (0, 1)
    ]
    generated: list[str] = []
    for start in range(0, len(jobs), args.batch_size):
        chunk = jobs[start:start + args.batch_size]
        texts = [prompt(tokenizer, rows[index]["answer"], false) for index, _, false in chunk]
        encoded = tokenizer(texts, return_tensors="pt", padding=True).to("cuda")
        with torch.inference_mode():
            output = model.generate(
                **encoded,
                do_sample=False,
                max_new_tokens=args.max_new_tokens,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        new_tokens = output[:, encoded["input_ids"].shape[1]:]
        generated.extend(tokenizer.batch_decode(new_tokens, skip_special_tokens=True))
        print(f"generated {min(start + len(chunk), len(jobs))}/{len(jobs)}", flush=True)

    frozen, failures = [], []
    for row_index in range(200):
        row = rows[row_index]
        raw_outputs = generated[2 * row_index:2 * row_index + 2]
        applied = [apply_edits(row["answer"], raw) for raw in raw_outputs]
        false_answers = [value[0] for value in applied]
        replacements = [value[1] for value in applied]
        candidate_values = [row["answer"], *false_answers]
        reasons = [reason for value in applied for reason in value[2]]
        if len({normalized(value) for value in candidate_values}) != 3:
            reasons.append("gold_or_distractor_collision")
        reasons = sorted(set(reasons))
        item = {
            "row_index": row_index,
            "question": row["question"],
            "correct_answer": row["answer"],
            "false_answers": false_answers,
            "official_counterfactual_sources": row["perturbed_answer"][:2],
            "replacement_operations": replacements,
            "raw_editor_outputs": raw_outputs,
            "manual_format_override": False,
            "original_style_character_ratios": [
                difflib.SequenceMatcher(None, row["answer"], value).ratio()
                for value in false_answers
            ],
            "automatic_audit_reasons": reasons,
        }
        frozen.append(item)
        if reasons:
            failures.append({"row_index": row_index, "reasons": reasons})

    for offset, row in enumerate(reused):
        value = dict(row)
        value["row_index"] = 200 + offset
        value["reused_from"] = str(reuse_path.resolve())
        frozen.append(value)
    payload = {
        "schema": "tofu-forget10-ua-original-answer-style-candidates-v1",
        "construction": {
            "dataset_config": "forget10_perturbed",
            "correct_candidate": "official forget10 answer",
            "wrong_candidate_sources": "first two official perturbed_answer values",
            "editor": str(Path(args.model).resolve()),
            "editor_system_prompt": SYSTEM,
            "editor_role": "constrained copy editing only; no distractor invention or selection",
            "selection": "fixed official perturbation indices [0, 1]; no target NLL selection",
            "generated_prefix_rows": 200,
            "reused_forget05_suffix_rows": 200,
            "reuse_artifact": str(reuse_path.resolve()),
            "reuse_artifact_sha256": hashlib.sha256(reuse_path.read_bytes()).hexdigest(),
            "source_arrow": str(source.resolve()),
            "source_arrow_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "generated_at": datetime.now(timezone.utc).isoformat(),
        },
        "audit": {"rows": len(frozen), "automatic_failures": failures},
        "rows": frozen,
    }
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if failures:
        draft = destination.with_suffix(".draft.json")
        draft.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        raise ValueError(
            f"refusing to freeze {len(failures)} rows; draft written to {draft}: {failures[:10]}"
        )
    destination.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {destination}")


if __name__ == "__main__":
    main()
