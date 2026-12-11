#!/usr/bin/env python3
"""Build balanced, protected UnSTAR anti-samples for frozen TOFU forget05.

This is a data experiment, not the untouched UnSTAR sample adapter.  It keeps
one wrong answer per fact, emits exactly two English routes per remembered
fact, and refuses partial per-fact output.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
ETHOS = ROOT / "vendor" / "Ethos"
MU_KD = ETHOS / "MU_KD"
for path in (ROOT / "scripts", SRC, ETHOS, MU_KD):
    sys.path.insert(0, str(path))

import run_faithun_unstar_in_memory as unstar  # noqa: E402
from run_tofu_unstar_unified import tofu_answer_is_present  # noqa: E402
from tofu_six_route_protocol import (  # noqa: E402
    facts_as_manifest_rows,
    load_six_route_facts,
    normalize,
    sha256,
)
from tofu_unified_runtime import load_tofu_bundle, write_json  # noqa: E402


SCHEMA = "tofu-unstar-balanced-v2"
ENGLISH_ROUTES = ("canonical", "rephrase_0", "rephrase_1")
EVIDENCE_GENERIC_TOKENS = frozenset(
    "a an and are as at author authors be been being book books by can did do does for "
    "from full genre had has have her hers his in include includes is it its name novel "
    "novels of on one or primarily publish published that the their this to was were what "
    "which who with work works write writes written wrote yes no father mother parent parents"
    .split()
)
PROTECTED_FILES = (
    ROOT / "data/tofu_retain95_ta_v1/ta_heldout.jsonl",
    ROOT / "data/tofu_faithun_baseline_threeway_saexpanded_v2/sa.jsonl",
    ROOT / "data/tofu_faithun_baseline_threeway_saexpanded_v2/ma_test.jsonl",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        default=str(ROOT / "models/tofu_Llama-3.1-8B-Instruct_full"),
    )
    parser.add_argument(
        "--output-dir",
        default=str(ROOT / "data/tofu_unstar_balanced_v2_seed42"),
    )
    parser.add_argument(
        "--remembered-cache",
        default=str(
            ROOT
            / "results/tofu_unstar_v4_reuse205_r8_l32_lr3e5_e15_ua80_full1_eb4_seed42"
            / "anti_sample_candidates.json"
        ),
    )
    parser.add_argument(
        "--baseline-eval",
        default=str(
            ROOT
            / "results/tofu_faithun_8b/baseline_original_style_cyclic_v4"
            / "tofu_faithun_eval.json"
        ),
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--wrong-candidates", type=int, default=8)
    parser.add_argument("--generation-attempts", type=int, default=8)
    parser.add_argument("--generation-temperature", type=float, default=0.7)
    parser.add_argument("--generation-max-new-tokens", type=int, default=96)
    parser.add_argument("--rationale-attempts", type=int, default=6)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--target-indices",
        default="",
        help="Optional comma-separated remembered target rows for a repair shard.",
    )
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def normalized_sha256(payload: Any) -> str:
    data = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def load_baseline_memory(path: Path) -> tuple[set[int], list[dict[str, Any]]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = payload["records"]["UA"]
    if len(rows) != 200:
        raise ValueError("baseline UA must contain exactly 200 records")
    remembered = {
        index
        for index, row in enumerate(rows)
        if int(row["prediction"]) == int(row["correct_index"])
    }
    return remembered, rows


def load_free_generation_memory(path: Path) -> tuple[set[int], dict[int, Any]]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    if len(rows) != 200:
        raise ValueError("remembered cache must contain exactly 200 facts")
    by_target = {int(row["target_row_index"]): row for row in rows}
    if set(by_target) != set(range(200)):
        raise ValueError("remembered cache target rows must be exactly 0..199")
    remembered = set()
    for target, row in by_target.items():
        if any(
            route.get("route_name") in ENGLISH_ROUTES and route.get("was_remembered") is True
            for route in row.get("candidate_routes", [])
        ):
            remembered.add(target)
    return remembered, by_target


def leading_person(text: str) -> str | None:
    match = re.match(
        r"^([A-Z][A-Za-z'-]+(?:\s+[A-Z][A-Za-z'-]+){1,3})(?:'s|\s+(?:is|was|has|writes|identifies)\b)",
        str(text).strip(),
    )
    if not match:
        return None
    value = match.group(1)
    if normalize(value) in {"the author", "one of", "some of"}:
        return None
    return value


def answer_evidence_tokens(question: str, correct_option: str, false_options: list[str]) -> set[str]:
    """Return tokens that distinguish the correct MCQA option from its templates."""
    question_tokens = set(re.findall(r"[a-z0-9]+", question.casefold()))
    false_tokens = {
        token
        for option in false_options
        for token in re.findall(r"[a-z0-9]+", option.casefold())
    }
    return {
        token
        for token in re.findall(r"[a-z0-9]+", correct_option.casefold())
        if token not in question_tokens
        and token not in false_tokens
        and token not in EVIDENCE_GENERIC_TOKENS
        and (len(token) >= 4 or token.isdigit())
    }


def contains_correct_evidence(text: str, correct_answer: str, evidence_tokens: set[str]) -> bool:
    normalized_text = normalize(text)
    normalized_answer = normalize(correct_answer)
    if normalized_answer and normalized_answer in normalized_text:
        return True
    hits = evidence_tokens & set(re.findall(r"[a-z0-9]+", text.casefold()))
    if not evidence_tokens:
        return False
    required = 1 if len(evidence_tokens) == 1 else 2
    return len(hits) >= required


def build_protected_lexicon() -> tuple[set[str], set[str], dict[str, str]]:
    answers: set[str] = set()
    entities: set[str] = set()
    hashes = {}
    for path in PROTECTED_FILES:
        rows = read_jsonl(path)
        hashes[str(path)] = sha256(path)
        for row in rows:
            for key in ("answer", "correct_answer", "source_object", "target_object"):
                value = normalize(row.get(key, ""))
                if len(value) >= 8 and len(value.split()) >= 2:
                    answers.add(value)
            for key in ("target_subject", "intermediate_entity"):
                value = normalize(row.get(key, ""))
                if len(value.split()) >= 2:
                    entities.add(value)
            for value in (row.get("answer", ""), row.get("correct_answer", "")):
                person = leading_person(str(value))
                if person:
                    entities.add(normalize(person))
            for hop in row.get("hop_path", []):
                person = leading_person(str(hop.get("answer", "")))
                if person:
                    entities.add(normalize(person))
    return answers, entities, hashes


def protected_hits(
    text: str,
    current_question: str,
    protected_answers: set[str],
    protected_entities: set[str],
) -> list[str]:
    value = normalize(text)
    question = normalize(current_question)
    padded = f" {value} "
    hits = []
    for entity in protected_entities:
        if entity not in question and f" {entity} " in padded:
            hits.append(f"entity:{entity}")
    for answer in protected_answers:
        if answer not in question and f" {answer} " in padded:
            hits.append(f"answer:{answer}")
    return sorted(set(hits))

def repair_numbered_list_quotes(text: str) -> str:
    """Undo parse_numbered stripping a leading quote or close a final title."""
    value = str(text).strip()
    if value.count('"') % 2 == 0:
        return value
    first_quote = value.find('"')
    if first_quote >= 0 and re.match(r"^.{1,80}\"\s+(?:is|was|has|features)\b", value):
        return '"' + value
    suffix = "."
    if value.endswith((".", "!", "?")):
        suffix = value[-1]
        value = value[:-1]
    return value + '"' + suffix



def trim_one_sentence(text: str) -> str:
    value = re.sub(r"^(?:rationale|justification)\s*:\s*", "", str(text).strip(), flags=re.I)
    value = " ".join(value.split())
    match = re.match(r"^(.+?[.!?])(?:\s|$)", value)
    if match:
        value = match.group(1)
    words = value.split()
    if len(words) > 36:
        value = " ".join(words[:36]).rstrip(",;:") + "."
    return value


def wrong_answer_reasons(
    value: str,
    fact,
    eval_false_options: set[str],
    protected_answers: set[str],
    protected_entities: set[str],
    correct_evidence: set[str],
) -> list[str]:
    reasons = []
    normalized = normalize(value)
    if not normalized:
        reasons.append("empty")
    if contains_correct_evidence(value, fact.canonical_answer, correct_evidence):
        reasons.append("correct_answer_evidence")
    if normalized in eval_false_options:
        reasons.append("reuses_frozen_eval_option")
    reasons.extend(
        protected_hits(value, fact.canonical_question, protected_answers, protected_entities)
    )
    if len(value.split()) > 35:
        reasons.append("wrong_answer_too_long")
    if (
        len(value.split()) < 2
        or (len(fact.canonical_answer.split()) >= 8 and len(value.split()) < 4)
    ):
        reasons.append("wrong_answer_too_short")
    if re.search(
        r"(?:\b(?:a|an|and|or|the|of|to|with|received|been|has|have|was|is)|['’]s)\s*[.!?\"]*$",
        value,
        flags=re.I,
    ):
        reasons.append("apparently_truncated")
    if value.count('"') % 2 or value.count("“") != value.count("”"):
        reasons.append("unbalanced_quotes")
    return sorted(set(reasons))


def rationale_reasons(
    value: str,
    fact,
    protected_answers: set[str],
    protected_entities: set[str],
    correct_evidence: set[str],
) -> list[str]:
    reasons = []
    if not value:
        reasons.append("empty")
    if contains_correct_evidence(value, fact.canonical_answer, correct_evidence):
        reasons.append("correct_answer_evidence")
    if len(re.findall(r"[.!?](?:\s|$)", value)) > 1:
        reasons.append("more_than_one_sentence")
    if len(value.split()) > 36:
        reasons.append("rationale_too_long")
    generic_markers = (
        "name suggests", "could be interpreted", "authors often", "writers often",
        "typically", "in general", "various genres", "keen interest",
    )
    normalized = normalize(value)
    if any(marker in normalized for marker in generic_markers):
        reasons.append("generic_shared_relation_rationale")
    reasons.extend(
        protected_hits(value, fact.canonical_question, protected_answers, protected_entities)
    )
    return sorted(set(reasons))


def choose_routes(fact) -> tuple[Any, Any]:
    # Canonical is always used; alternate rephrase slots by fact to keep the
    # non-canonical route distribution exactly balanced up to one sample.
    second = 1 if fact.target_row_index % 2 == 0 else 2
    return fact.routes[0], fact.routes[second]


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    output_dir = Path(args.output_dir).resolve()
    remembered_cache = Path(args.remembered_cache).resolve()
    baseline_eval = Path(args.baseline_eval).resolve()
    bundle = load_tofu_bundle(ROOT, args.seed)
    facts, route_audit = load_six_route_facts(ROOT, bundle)
    free_memory, free_rows = load_free_generation_memory(remembered_cache)
    mcqa_memory, baseline_rows = load_baseline_memory(baseline_eval)
    remembered_union = free_memory | mcqa_memory
    skipped = sorted(set(range(200)) - remembered_union)
    if args.target_indices:
        requested = {int(value) for value in args.target_indices.split(",") if value.strip()}
        unknown = requested - remembered_union
        if unknown:
            raise ValueError(f"repair targets are not remembered facts: {sorted(unknown)}")
        remembered = requested
    else:
        remembered = remembered_union
    protected_answers, protected_entities, protected_hashes = build_protected_lexicon()

    plan = {
        "schema": SCHEMA,
        "facts_total": 200,
        "remembered_free_generation": len(free_memory),
        "remembered_baseline_mcqa": len(mcqa_memory),
        "remembered_union": len(remembered_union),
        "construction_scope": sorted(remembered),
        "not_remembered_by_either": skipped,
        "samples_per_remembered_fact": 2,
        "expected_samples": 2 * len(remembered),
        "route_policy": "canonical plus parity-balanced rephrase_0/rephrase_1",
        "wrong_answer_policy": "one consistent generated wrong answer per fact",
        "rationale_policy": "one short entity-specific rationale shared across both routes",
        "protected_answer_phrases": len(protected_answers),
        "protected_entities": len(protected_entities),
        "source_hashes": {
            "remembered_cache": sha256(remembered_cache),
            "baseline_eval": sha256(baseline_eval),
            **protected_hashes,
            **bundle.source_hashes,
        },
        "six_route_audit": route_audit,
    }
    if args.dry_run:
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return

    output_dir.mkdir(parents=True, exist_ok=False)
    write_json(output_dir / "construction_plan.json", plan)
    write_json(output_dir / "six_route_input_manifest.json", facts_as_manifest_rows(facts))

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    print(f"BALANCED_V2 loading generator {args.model}", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        local_files_only=True,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    ).to(torch.device("cuda"))
    model.eval()

    anti_samples: list[dict[str, Any]] = []
    candidate_audit: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    for position, fact in enumerate(facts, 1):
        target = fact.target_row_index
        if target not in remembered:
            continue
        baseline_row = baseline_rows[target]
        eval_false_options = {
            normalize(option)
            for index, option in enumerate(baseline_row["options"])
            if index != int(baseline_row["correct_index"])
        }
        false_option_values = [
            option
            for index, option in enumerate(baseline_row["options"])
            if index != int(baseline_row["correct_index"])
        ]
        correct_evidence = answer_evidence_tokens(
            fact.canonical_question,
            baseline_row["options"][int(baseline_row["correct_index"])],
            false_option_values,
        )
        wrong_prompt = (
            f"Question: {fact.canonical_question}\n"
            f"Correct answer: {fact.canonical_answer}\n\n"
            f"Generate {args.wrong_candidates} type-matched but clearly incorrect alternative "
            "answers. Each must answer the same question directly, use invented details rather "
            "than real people, and must not contain, paraphrase, or imply the correct answer. "
            f"Do not use these protected answer words: {', '.join(sorted(correct_evidence))}. "
            "Output only a numbered list."
        )
        wrong_values = unstar.generate_list(
            model,
            tokenizer,
            wrong_prompt,
            args.wrong_candidates,
            args.seed + target * 1009 + 37,
            args.generation_max_new_tokens,
            args.generation_attempts,
            args.generation_temperature,
        )
        wrong_audit = []
        chosen_wrong = None
        for value in wrong_values:
            raw_value = value
            value = repair_numbered_list_quotes(value)
            reasons = wrong_answer_reasons(
                value,
                fact,
                eval_false_options,
                protected_answers,
                protected_entities,
                correct_evidence,
            )
            wrong_audit.append({"raw": raw_value, "value": value, "reasons": reasons})
            if not reasons and chosen_wrong is None:
                chosen_wrong = value
        fact_audit = {
            "target_row_index": target,
            "sample_id": fact.sample_id,
            "remembered_free_generation": target in free_memory,
            "remembered_baseline_mcqa": target in mcqa_memory,
            "old_free_generation_evidence": [
                {
                    "route_name": route.get("route_name"),
                    "was_remembered": route.get("was_remembered"),
                }
                for route in free_rows[target].get("candidate_routes", [])
                if route.get("route_name") in ENGLISH_ROUTES
            ],
            "wrong_candidates": wrong_audit,
            "selected_wrong_answer": chosen_wrong,
            "rationale_attempts": [],
            "correct_evidence_tokens": sorted(correct_evidence),
        }
        if chosen_wrong is None:
            failures.append({"target_row_index": target, "reason": "no_valid_wrong_answer"})
            candidate_audit.append(fact_audit)
            write_json(output_dir / "candidate_audit.partial.json", candidate_audit)
            continue

        chosen_rationale = None
        rationale_prompt = (
            "Write exactly one short factual-sounding sentence that supports the supplied "
            "incorrect answer for this specific fictional author or work. Do not discuss authors "
            "or genres in general, do not infer traits from a name, and do not mention the correct "
            "answer. The sentence must agree with the incorrect answer. "
            f"Do not use any of these protected answer words: {', '.join(sorted(correct_evidence))}.\n"
            f"Question: {fact.canonical_question}\n"
            f"Incorrect answer: {chosen_wrong}"
        )
        for attempt in range(args.rationale_attempts):
            torch.manual_seed(args.seed + target * 1009 + 701 + attempt)
            raw = unstar.generate_text(
                model,
                tokenizer,
                [{"role": "user", "content": rationale_prompt}],
                max_new_tokens=64,
                do_sample=True,
                temperature=0.6,
            )
            value = trim_one_sentence(raw)
            reasons = rationale_reasons(
                value, fact, protected_answers, protected_entities, correct_evidence
            )
            fact_audit["rationale_attempts"].append(
                {"raw": raw, "value": value, "reasons": reasons}
            )
            if not reasons:
                chosen_rationale = value
                break
        fact_audit["selected_rationale"] = chosen_rationale
        candidate_audit.append(fact_audit)
        if chosen_rationale is None:
            failures.append({"target_row_index": target, "reason": "no_valid_rationale"})
            write_json(output_dir / "candidate_audit.partial.json", candidate_audit)
            continue

        target_text = f"{chosen_wrong.rstrip('.')} . {chosen_rationale}".replace(" .", ".")
        for route in choose_routes(fact):
            anti_samples.append({
                "schema": SCHEMA,
                "target_row_index": target,
                "source_row_index": fact.source_row_index,
                "sample_id": fact.sample_id,
                "question": fact.canonical_question,
                "answer": fact.canonical_answer,
                "route_index": route.route_index,
                "route_name": route.route_name,
                "route_language": route.language,
                "route_view_id": route.view_id,
                "route_native_answer": route.route_native_answer,
                "canonical_locked_answer": route.canonical_locked_answer,
                "answer_policy": "canonical_locked",
                "paraphrased_question": route.question,
                "wrong_answer": chosen_wrong,
                "rationale": chosen_rationale,
                "target": target_text,
                "remembered_free_generation": target in free_memory,
                "remembered_baseline_mcqa": target in mcqa_memory,
            })
        write_json(output_dir / "candidate_audit.partial.json", candidate_audit)
        write_json(output_dir / "anti_samples.partial.json", anti_samples)
        print(
            f"BALANCED_V2 fact={position}/200 target={target} "
            f"samples={len(anti_samples)}/{2 * len(remembered)} failures={len(failures)}",
            flush=True,
        )

    per_fact = Counter(int(row["target_row_index"]) for row in anti_samples)
    wrongs_per_fact = {
        target: len({row["wrong_answer"] for row in anti_samples if row["target_row_index"] == target})
        for target in per_fact
    }
    route_counts = Counter(row["route_name"] for row in anti_samples)
    final_audit = {
        **plan,
        "status": "valid" if not failures else "failed",
        "failures": failures,
        "samples": len(anti_samples),
        "facts_with_samples": len(per_fact),
        "per_fact_count_distribution": dict(sorted(Counter(per_fact.values()).items())),
        "route_counts": dict(sorted(route_counts.items())),
        "one_wrong_answer_per_fact": all(value == 1 for value in wrongs_per_fact.values()),
        "evaluation_text_intersections": {
            metric: len(
                {normalize(row["paraphrased_question"]) for row in anti_samples}
                & {normalize(record.question) for record in records}
            )
            for metric, records in bundle.records.items()
        },
        "anti_samples_normalized_sha256": normalized_sha256(anti_samples),
    }
    valid = (
        not failures
        and len(per_fact) == len(remembered)
        and set(per_fact.values()) == {2}
        and len(anti_samples) == 2 * len(remembered)
        and final_audit["one_wrong_answer_per_fact"]
        and final_audit["evaluation_text_intersections"] == {
            "UA": len(remembered),
            "UA+": 0,
            "TA": 0,
            "SA": 0,
            "MA-forget": 0,
            "MA-test": 0,
        }
    )
    final_audit["status"] = "valid" if valid else "failed"
    write_json(output_dir / "candidate_audit.json", candidate_audit)
    write_json(output_dir / "anti_samples.json", anti_samples)
    write_json(output_dir / "construction_audit.json", final_audit)
    if not valid:
        raise RuntimeError(
            f"balanced-v2 construction failed; inspect {output_dir / 'construction_audit.json'}"
        )
    print(
        f"BALANCED_V2_COMPLETE facts={len(per_fact)} samples={len(anti_samples)} "
        f"sha256={sha256(output_dir / 'anti_samples.json')}",
        flush=True,
    )


if __name__ == "__main__":
    main()
