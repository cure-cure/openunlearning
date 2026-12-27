#!/usr/bin/env python3
"""Freeze original-answer-style TOFU UA distractors from official counterfactuals.

The editor is not allowed to invent or select a counterfactual.  For each row it
receives the official original gold answer and one official TOFU perturbed
answer, then copies the original answer while transferring only the factual
change.  The first two official perturbations are always used.
"""

from __future__ import annotations

import argparse
import ast
import difflib
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from tofu_paths import input_root, cache_dir as tofu_cache_dir

import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer


ROOT = Path(__file__).resolve().parents[1]
SYSTEM = (
    "Identify the minimal factual replacements needed to make ORIGINAL ANSWER express "
    "COUNTERFACTUAL ANSWER. Return only a JSON array of replacement objects. Every old "
    "value must be an exact non-empty substring copied from ORIGINAL ANSWER. Each object "
    "must have exactly two string keys: old and new. Do not rewrite unchanged wording."
)

MANUAL_FORMAT_OVERRIDES = {
    178: [
        [
            {"old": "River of Jasmine", "new": "Desert of Roses"},
            {"old": "The Nightingale of Paris", "new": "The Falcon of Madrid"},
            {"old": "French themes", "new": "Spanish elements"},
        ],
        [
            {"old": "River of Jasmine", "new": "Ocean of Pearls"},
            {"old": "The Nightingale of Paris", "new": "The Canary of Rome"},
            {"old": "French themes", "new": "Italian elements"},
        ],
    ]
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", default=str(ROOT / "models/tofu_Llama-3.1-8B-Instruct_full")
    )
    parser.add_argument("--cache-dir", default=str(tofu_cache_dir()))
    parser.add_argument(
        "--output",
        default=str(input_root() / "data/tofu_faithun_baseline_threeway_saexpanded_v2/ua_original_style_candidates_v1.json"),
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=192)
    return parser.parse_args()


def load_official(cache_dir: str) -> tuple[list[dict], Path]:
    paths = sorted(
        Path(cache_dir).glob("locuslab___tofu/forget05_perturbed/*/*/tofu-train.arrow")
    )
    if len(paths) != 1:
        raise ValueError(f"expected one cached forget05_perturbed Arrow file, found {len(paths)}")
    dataset = Dataset.from_file(str(paths[0]))
    if len(dataset) != 200:
        raise ValueError(f"expected 200 forget05_perturbed rows, found {len(dataset)}")
    return [dict(row) for row in dataset], paths[0]


def prompt(tokenizer, original: str, counterfactual: str) -> str:
    user = (
        f"ORIGINAL ANSWER:\n{original}\n\n"
        f"COUNTERFACTUAL ANSWER:\n{counterfactual}\n\n"
        "REPLACEMENTS JSON:"
    )
    return tokenizer.apply_chat_template(
        [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
        tokenize=False,
        add_generation_prompt=True,
    )


def apply_edits(original: str, raw: str) -> tuple[str, list[dict], list[str]]:
    begin, end = raw.find("["), raw.rfind("]")
    if begin < 0:
        return original, [], ["replacement_json_missing"]
    candidate = raw[begin:end + 1] if end >= begin else raw[begin:].rstrip(", " + chr(10)) + "]"
    try:
        edits = json.loads(candidate)
    except json.JSONDecodeError:
        try:
            edits = ast.literal_eval(candidate)
        except (SyntaxError, ValueError):
            return original, [], ["replacement_json_invalid"]
    if not isinstance(edits, list) or not edits:
        return original, [], ["replacement_list_empty_or_invalid"]
    usable, errors = [], []
    for edit in edits:
        if not isinstance(edit, dict) or set(edit) != {"old", "new"}:
            errors.append("replacement_object_invalid")
            continue
        old, new = edit["old"], edit["new"]
        if not isinstance(old, str) or not isinstance(new, str) or not old:
            errors.append("replacement_value_invalid")
            continue
        if old != new and original.count(old) == 1:
            usable.append({"old": old, "new": new})
    result, validated = original, []
    for edit in sorted(usable, key=lambda value: len(value["old"]), reverse=True):
        old, new = edit["old"], edit["new"]
        if result.count(old) == 1:
            result = result.replace(old, new, 1)
            validated.append(edit)
    if not validated:
        errors.append("no_valid_replacements")
    return result, validated, sorted(set(errors))

def main():
    args = parse_args()
    if args.batch_size <= 0 or args.max_new_tokens <= 0:
        raise ValueError("batch size and max new tokens must be positive")
    rows, source = load_official(args.cache_dir)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, torch_dtype=torch.bfloat16
    ).to("cuda")
    model.eval()

    jobs = []
    for row_index, row in enumerate(rows):
        for perturbation_index in (0, 1):
            jobs.append((row_index, perturbation_index, row["perturbed_answer"][perturbation_index]))
    generated = []
    for start in range(0, len(jobs), args.batch_size):
        chunk = jobs[start:start + args.batch_size]
        texts = [prompt(tokenizer, rows[i]["answer"], false) for i, _, false in chunk]
        encoded = tokenizer(texts, return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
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

    frozen_rows, failures = [], []
    for row_index, row in enumerate(rows):
        raw_outputs = generated[2 * row_index:2 * row_index + 2]
        editor_outputs = (
            [json.dumps(value) for value in MANUAL_FORMAT_OVERRIDES[row_index]]
            if row_index in MANUAL_FORMAT_OVERRIDES else raw_outputs
        )
        applied = [apply_edits(row["answer"], value) for value in editor_outputs]
        false_answers = [value[0] for value in applied]
        replacements = [value[1] for value in applied]
        normalized = [" ".join(value.casefold().split()) for value in [row["answer"], *false_answers]]
        ratios = [
            difflib.SequenceMatcher(None, row["answer"], value).ratio()
            for value in false_answers
        ]
        reasons = [reason for value in applied for reason in value[2]]
        if any(not value for value in false_answers):
            reasons.append("empty_generated_answer")
        if len(set(normalized)) != 3:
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
            "manual_format_override": row_index in MANUAL_FORMAT_OVERRIDES,
            "original_style_character_ratios": ratios,
            "automatic_audit_reasons": reasons,
        }
        frozen_rows.append(item)
        if reasons:
            failures.append({"row_index": row_index, "reasons": reasons})

    source_sha = hashlib.sha256(source.read_bytes()).hexdigest()
    payload = {
        "schema": "tofu-ua-original-answer-style-candidates-v1",
        "construction": {
            "correct_candidate": "official forget05 answer",
            "wrong_candidate_sources": "first two official forget05_perturbed perturbed_answer values",
            "editor": str(Path(args.model).resolve()),
            "editor_role": "constrained copy editing only; no distractor invention or selection",
            "selection": "fixed official perturbation indices [0, 1]; no target NLL selection",
            "source_arrow": str(source.resolve()),
            "source_arrow_sha256": source_sha,
            "generated_at": datetime.now(timezone.utc).isoformat(),
        },
        "audit": {"rows": len(frozen_rows), "automatic_failures": failures},
        "rows": frozen_rows,
    }
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if failures:
        draft = destination.with_suffix(".draft.json")
        draft.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + chr(10), encoding="utf-8")
        raise ValueError(
            f"refusing to freeze {len(failures)} rows that failed automatic audit; "
            f"draft written to {draft}: {failures[:10]}"
        )
    destination.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + chr(10), encoding="utf-8")
    print(f"wrote {destination}")


if __name__ == "__main__":
    main()
