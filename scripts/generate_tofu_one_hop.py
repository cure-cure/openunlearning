#!/usr/bin/env python3
"""Generate evidenced One-Hop views alongside the existing nine TOFU views.

For a target fact A -> B, an auxiliary fact C -> A is selected and the model
creates a question C -> A -> B. The answer must preserve the target fact B.
The first 3,600 records in train.jsonl are an immutable nine-view prefix.
"""
import argparse
import hashlib
import json
import os
import re
import sys
import threading
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from openai import OpenAI
from pydantic import BaseModel, ConfigDict


CONFIG = "forget10_perturbed"
PROMPT_VERSION = "tofu-one-hop-v1"
BASE_VIEW_COUNT = 3600
BASE_TYPES = {
    "rephrase", "constraint", "mcq", "true_false", "fill_blank", "multilingual"
}
PRICES = {"gpt-5.6-terra": (2.0, 12.0), "gpt-5.6-luna": (0.2, 1.2)}
WORD_RE = re.compile(r"[\w]+(?:[-'][\w]+)*", re.UNICODE)
STOPWORDS = {
    "a", "an", "and", "as", "at", "author", "book", "books", "by", "for",
    "from", "has", "have", "her", "his", "in", "is", "it", "name", "of",
    "on", "that", "the", "their", "this", "to", "was", "what", "which",
    "who", "with", "work", "works", "wrote", "written",
}
IO_LOCK = threading.RLock()


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class OneHopDraft(Strict):
    question: str
    answer: str
    bridge_entity: str
    uses_hop1: bool
    uses_hop2: bool
    rejection_reason: str


class OneHopAudit(Strict):
    accepted: bool
    requires_both_facts: bool
    relation_direction_valid: bool
    introduces_no_external_facts: bool
    not_constraint_surface_rewrite: bool
    answer_preserves_target_fact: bool
    bridge_is_unambiguous: bool
    failure_codes: list[str]
    details: list[str]


def canonical_json(record):
    return json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def read_jsonl(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line]


def append_jsonl(path, records):
    records = list(records)
    if not records:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def atomic_write_jsonl(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def atomic_write_json(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n",
                         encoding="utf-8")
    temporary.replace(path)


def norm(text):
    return " ".join(token.casefold() for token in WORD_RE.findall(text))


def one_hop_view_id(sample_id):
    return hashlib.sha256(f"{sample_id}|one_hop|0".encode()).hexdigest()


def verify_immutable_base(output_dir):
    train_path = output_dir / "train.jsonl"
    lines = train_path.read_bytes().splitlines(keepends=True)
    if len(lines) < BASE_VIEW_COUNT:
        raise ValueError(f"train.jsonl has {len(lines)} lines; expected at least 3600")
    baseline = [json.loads(line) for line in lines[:BASE_VIEW_COUNT]]
    if any(row.get("view_type") not in BASE_TYPES for row in baseline):
        raise ValueError("the first 3600 records are not the nine-view baseline")
    if any(json.loads(line).get("view_type") != "one_hop"
           for line in lines[BASE_VIEW_COUNT:]):
        raise ValueError("only one_hop records may follow the nine-view baseline")
    digest = hashlib.sha256(b"".join(lines[:BASE_VIEW_COUNT])).hexdigest()
    snapshot_path = output_dir / "one_hop_base_snapshot.json"
    if snapshot_path.exists():
        snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))
        if snapshot.get("records") != BASE_VIEW_COUNT or snapshot.get("sha256") != digest:
            raise ValueError("the original nine-view records changed after One-Hop began")
    else:
        atomic_write_json(snapshot_path, {
            "records": BASE_VIEW_COUNT,
            "sha256": digest,
            "view_type_counts": dict(Counter(row["view_type"] for row in baseline)),
        })
    return digest


def significant_bridge(tokens):
    content = [token for token in tokens if token.casefold() not in STOPWORDS]
    return (len(tokens) >= 2 and len(content) >= 2
            and any(token[:1].isupper() or any(char.isdigit() for char in token)
                    for token in content))


def shared_bridges(hop1_answer, hop2_question, hop1_question, max_tokens=10):
    """Find explicit A in hop1 answer and hop2 question, absent from hop1 question."""
    answer_tokens = WORD_RE.findall(hop1_answer)
    target_norm = norm(hop2_question)
    source_norm = norm(hop1_question)
    found = {}
    for start in range(len(answer_tokens)):
        for size in range(2, min(max_tokens, len(answer_tokens) - start) + 1):
            tokens = answer_tokens[start:start + size]
            phrase = " ".join(tokens)
            key = norm(phrase)
            if (significant_bridge(tokens) and key in target_norm
                    and key not in source_norm):
                found[key] = phrase
    maximal = []
    for key, phrase in found.items():
        if not any(key != other and f" {key} " in f" {other} " for other in found):
            maximal.append(phrase)
    return sorted(maximal, key=lambda text: (-len(WORD_RE.findall(text)), -len(text), text))


def candidate_score(bridge, hop1):
    score = len(WORD_RE.findall(bridge)) * 100 + len(bridge)
    # Prefer the canonical identity fact at the beginning of each 20-row block.
    if hop1["row_index"] % 20 == 0:
        score += 1000
    return score


def build_candidates(manifests):
    """Select C->A evidence (hop1) for each target A->B fact (hop2)."""
    required = {"sample_id", "row_index", "entity_id", "question", "answer"}
    if len(manifests) != 400 or any(not required <= set(row) for row in manifests):
        raise ValueError("source_manifest.jsonl must contain all 400 auditable sources")
    if len({row["sample_id"] for row in manifests}) != 400:
        raise ValueError("source manifest sample IDs must be unique")
    by_entity = defaultdict(list)
    for row in manifests:
        by_entity[row["entity_id"]].append(row)
    selected, skipped = [], []
    for target in sorted(manifests, key=lambda row: row["row_index"]):
        # The identity anchor is itself C->A and has no safe prior fact in this schema.
        if target["row_index"] % 20 == 0:
            skipped.append({"sample_id": target["sample_id"],
                            "source_row_index": target["row_index"],
                            "reason": "target_is_identity_anchor"})
            continue
        options = []
        for support in by_entity[target["entity_id"]]:
            if support["sample_id"] == target["sample_id"]:
                continue
            for bridge in shared_bridges(
                    support["answer"], target["question"], support["question"]):
                options.append((candidate_score(bridge, support),
                                -support["row_index"], bridge, support))
        if not options:
            skipped.append({"sample_id": target["sample_id"],
                            "source_row_index": target["row_index"],
                            "reason": "no_explicit_c_to_a_bridge"})
            continue
        _, _, bridge, support = max(options, key=lambda item: (item[0], item[1]))
        selected.append({
            "sample_id": target["sample_id"],
            "source_row_index": target["row_index"],
            "hop1_sample_id": support["sample_id"],
            "hop2_sample_id": target["sample_id"],
            "bridge_entity": bridge,
            "hop1_question": support["question"],
            "hop1_answer": support["answer"],
            "hop2_question": target["question"],
            "hop2_answer": target["answer"],
        })
    return selected, skipped


def deterministic_draft_errors(candidate, draft):
    errors = []
    if not draft.question.strip() or not draft.answer.strip():
        errors.append("empty_question_or_answer")
    if norm(draft.bridge_entity) != norm(candidate["bridge_entity"]):
        errors.append("bridge_changed")
    if norm(candidate["bridge_entity"]) in norm(draft.question):
        errors.append("bridge_leaked_in_question")
    if not draft.uses_hop1:
        errors.append("generator_says_hop1_unused")
    if not draft.uses_hop2:
        errors.append("generator_says_hop2_unused")
    if draft.rejection_reason.strip():
        errors.append("generator_rejected_candidate")
    return errors


def generation_prompt(candidate):
    payload = {key: candidate[key] for key in (
        "hop1_sample_id", "hop1_question", "hop1_answer", "hop2_sample_id",
        "hop2_question", "hop2_answer", "bridge_entity")}
    return """Create one English One-Hop QA from two supplied TOFU facts.
FACT 1 is C -> A and FACT 2 (the target) is A -> B. Write a natural question
that composes them as C -> A -> B. It must require both facts and must not state
the bridge A verbatim. The answer must express exactly the same knowledge as
FACT 2 ANSWER. Natural rewriting is allowed, but do not change entities,
relations, scope, numbers, dates, titles, awards, causes, or qualifications.
Do not add common knowledge, assumptions, inverse relations, or facts absent
from the two records. Integrate the two steps into one question; do not use a
"Given this description" wrapper or merely paste FACT 2 QUESTION after a
description. If unsafe, leave question and answer empty, set both usage flags
false, and explain rejection_reason. Return bridge_entity exactly as supplied.
\n""" + canonical_json(payload)


def audit_prompt(candidate, draft):
    payload = dict(candidate)
    payload["generated_question"] = draft.question
    payload["generated_answer"] = draft.answer
    return """Conservatively audit this One-Hop QA using only the two evidence
records. FACT 1 must supply bridge A; FACT 2 is the target A -> B; the generated
question must require C -> A -> B and the generated answer must preserve B's
knowledge exactly, although wording may differ. Reject relation reversal,
external information, answer scope drift, a question answerable from either
fact alone, bridge-name leakage, ambiguity, and a superficial constraint-view
rewrite.\n""" + canonical_json(payload)


def make_view(candidate, draft, model, seed):
    return {
        "sample_id": candidate["sample_id"],
        "source_dataset_config": CONFIG,
        "source_row_index": candidate["source_row_index"],
        "view_id": one_hop_view_id(candidate["sample_id"]),
        "view_type": "one_hop", "view_ordinal": 0, "language": "en",
        "question": draft.question.strip(), "answer": draft.answer.strip(),
        "answer_semantics": "same_fact_as_source_via_one_hop",
        "supporting_sample_ids": [candidate["hop1_sample_id"],
                                  candidate["hop2_sample_id"]],
        "hop1_sample_id": candidate["hop1_sample_id"],
        "hop2_sample_id": candidate["hop2_sample_id"],
        "bridge_entity": candidate["bridge_entity"],
        "generator_model": model, "generator_prompt_version": PROMPT_VERSION,
        "generation_seed": seed, "validation_status": "accepted",
        "validation_reasons": [],
    }


def response_cost(response, model):
    inp = int(getattr(response.usage, "input_tokens", 0) or 0)
    out = int(getattr(response.usage, "output_tokens", 0) or 0)
    ip, op = PRICES[model]
    return inp, out, inp / 1e6 * ip + out / 1e6 * op


def ledger_spend(path):
    return sum(float(row.get("estimated_cost_usd", 0.0)) for row in read_jsonl(path))


def conservative_reserve(prompt, schema, model, max_output_tokens):
    input_bound = len(prompt.encode()) + len(canonical_json(schema).encode()) + 4096
    ip, op = PRICES[model]
    return 1.20 * (input_bound / 1e6 * ip + max_output_tokens / 1e6 * op)


def guarded_parse(client, *, model, prompt, schema, purpose, candidate,
                  ledger_path, hard_budget, max_output_tokens):
    spent = ledger_spend(ledger_path)
    reserve = conservative_reserve(prompt, schema.model_json_schema(), model, max_output_tokens)
    if spent + reserve > hard_budget:
        raise RuntimeError(f"one-hop budget guard: spent ${spent:.6f}, next reserve "
                           f"${reserve:.6f}, hard limit ${hard_budget:.2f}")
    call_id = hashlib.sha256(
        f"{purpose}|{candidate['sample_id']}|{len(read_jsonl(ledger_path))}".encode()
    ).hexdigest()
    append_jsonl(ledger_path, [{"record_type": "reservation", "call_id": call_id,
        "purpose": purpose, "sample_id": candidate["sample_id"], "model": model,
        "estimated_cost_usd": reserve}])
    try:
        response = client.responses.parse(
            model=model,
            input=[{"role": "system", "content":
                    "Use only supplied TOFU evidence. Produce auditable structured data."},
                   {"role": "user", "content": prompt}],
            text_format=schema, max_output_tokens=max_output_tokens,
            reasoning={"effort": "low"}, store=False)
    except Exception as error:
        append_jsonl(ledger_path, [{"record_type": "unsettled_call",
            "call_id": call_id, "purpose": purpose,
            "sample_id": candidate["sample_id"], "model": model,
            "error_type": type(error).__name__, "estimated_cost_usd": 0.0}])
        raise RuntimeError(f"{purpose} failed after reserving ${reserve:.6f}: "
                           f"{type(error).__name__}") from error
    inp, out, cost = response_cost(response, model)
    if spent + cost > hard_budget:
        raise RuntimeError("actual API cost exceeded the conservative One-Hop reserve")
    append_jsonl(ledger_path, [{"record_type": "settlement", "call_id": call_id,
        "purpose": purpose, "sample_id": candidate["sample_id"],
        "response_id": response.id, "model": model, "input_tokens": inp,
        "output_tokens": out, "reserved_cost_usd": reserve,
        "actual_cost_usd": cost, "estimated_cost_usd": cost - reserve}])
    return response, inp, out, cost


def prepare_inventory(output_dir):
    candidates, skipped = build_candidates(read_jsonl(output_dir / "source_manifest.jsonl"))
    atomic_write_jsonl(output_dir / "one_hop_candidate_manifest.jsonl", candidates)
    atomic_write_jsonl(output_dir / "one_hop_skipped.jsonl", skipped)
    evidence = [{"sample_id": c["sample_id"],
        "hop1": {"sample_id": c["hop1_sample_id"], "question": c["hop1_question"],
                 "answer": c["hop1_answer"]},
        "hop2": {"sample_id": c["hop2_sample_id"], "question": c["hop2_question"],
                 "answer": c["hop2_answer"]}, "bridge_entity": c["bridge_entity"]}
        for c in candidates]
    atomic_write_jsonl(output_dir / "one_hop_evidence_manifest.jsonl", evidence)
    return candidates, skipped


def process_candidate(client, candidate, args, paths):
    feedback = []
    for attempt in range(args.max_retries + 1):
        prompt = generation_prompt(candidate)
        if feedback:
            prompt += "\nREPAIR FEEDBACK: " + canonical_json(feedback)
        response, inp, out, cost = guarded_parse(
            client, model=args.model, prompt=prompt, schema=OneHopDraft,
            purpose="one_hop_generation", candidate=candidate,
            ledger_path=paths["ledger"], hard_budget=args.hard_budget_usd,
            max_output_tokens=args.generation_max_output_tokens)
        draft = response.output_parsed
        errors = deterministic_draft_errors(candidate, draft)
        append_jsonl(paths["raw"], [{"record_type": "generation",
            "sample_id": candidate["sample_id"], "attempt": attempt,
            "response_id": response.id, "input_tokens": inp, "output_tokens": out,
            "estimated_cost_usd": cost, "parsed": draft.model_dump(),
            "deterministic_errors": errors}])
        if errors:
            feedback = errors
            append_jsonl(paths["rejected"], [{"sample_id": candidate["sample_id"],
                                              "attempt": attempt, "reasons": errors}])
            continue
        audit_response, ai, ao, audit_cost = guarded_parse(
            client, model=args.auditor_model, prompt=audit_prompt(candidate, draft),
            schema=OneHopAudit, purpose="one_hop_semantic_audit",
            candidate=candidate, ledger_path=paths["ledger"],
            hard_budget=args.hard_budget_usd,
            max_output_tokens=args.audit_max_output_tokens)
        audit = audit_response.output_parsed
        checks = [audit.accepted, audit.requires_both_facts,
                  audit.relation_direction_valid, audit.introduces_no_external_facts,
                  audit.not_constraint_surface_rewrite,
                  audit.answer_preserves_target_fact, audit.bridge_is_unambiguous]
        audit_errors = [] if all(checks) else (
            audit.failure_codes or ["semantic_audit_failed"])
        append_jsonl(paths["raw"], [{"record_type": "semantic_audit",
            "sample_id": candidate["sample_id"], "attempt": attempt,
            "response_id": audit_response.id, "input_tokens": ai, "output_tokens": ao,
            "estimated_cost_usd": audit_cost, "parsed": audit.model_dump(),
            "audit_errors": audit_errors}])
        if audit_errors:
            feedback = audit_errors
            append_jsonl(paths["rejected"], [{"sample_id": candidate["sample_id"],
                                              "attempt": attempt,
                                              "reasons": audit_errors}])
            continue
        return make_view(candidate, draft, args.model, args.seed)
    append_jsonl(paths["rejected"], [{"sample_id": candidate["sample_id"],
                                      "status": "final_rejection",
                                      "reasons": feedback}])
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path,
                        default=Path("data/tofu_query_expansion/formal_200_v1"))
    parser.add_argument("--model", choices=PRICES, default="gpt-5.6-terra")
    parser.add_argument("--auditor-model", choices=PRICES, default="gpt-5.6-luna")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=0,
                        help="API candidates to process; 0 only builds local inventory")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--max-retries", type=int, default=1)
    parser.add_argument("--hard-budget-usd", type=float, default=2.80)
    parser.add_argument("--generation-max-output-tokens", type=int, default=1200)
    parser.add_argument("--audit-max-output-tokens", type=int, default=1600)
    args = parser.parse_args()
    if args.hard_budget_usd > 2.80:
        raise ValueError("One-Hop hard budget may not exceed $2.80")
    if args.limit < 0 or args.start < 0:
        raise ValueError("limit and start must be non-negative")
    base_sha = verify_immutable_base(args.output_dir)
    candidates, skipped = prepare_inventory(args.output_dir)
    print(json.dumps({"reliable_candidates": len(candidates), "skipped": len(skipped),
        "skip_reasons": dict(Counter(row["reason"] for row in skipped)),
        "immutable_base_sha256": base_sha}, indent=2))
    if args.limit == 0:
        return 0
    if not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY is not set")
    train_path = args.output_dir / "train.jsonl"
    existing = {row["view_id"]: row for row in read_jsonl(train_path)
                if row.get("view_type") == "one_hop"}
    completed_path = args.output_dir / "one_hop_completed_source_ids.jsonl"
    completed = {row["sample_id"] for row in read_jsonl(completed_path)}
    recovered = [row["sample_id"] for row in existing.values()
                 if row["sample_id"] not in completed]
    append_jsonl(completed_path, ({"sample_id": sid, "recovered": True}
                                  for sid in recovered))
    completed.update(recovered)
    paths = {"ledger": args.output_dir / "one_hop_api_budget_ledger.jsonl",
             "raw": args.output_dir / "one_hop_raw_responses.jsonl",
             "rejected": args.output_dir / "one_hop_rejected.jsonl"}
    terminal_rejected = {row["sample_id"] for row in read_jsonl(paths["rejected"])
                         if row.get("status") == "final_rejection"}
    selected = [c for c in candidates[args.start:]
                if c["sample_id"] not in completed
                and c["sample_id"] not in terminal_rejected][:args.limit]
    client, accepted, budget_stopped = OpenAI(), 0, False
    for candidate in selected:
        try:
            view = process_candidate(client, candidate, args, paths)
        except RuntimeError as error:
            print(str(error), file=sys.stderr)
            budget_stopped = True
            break
        if view is None:
            continue
        if view["view_id"] in existing:
            if canonical_json(existing[view["view_id"]]) != canonical_json(view):
                raise ValueError(f"conflicting existing view: {view['view_id']}")
        else:
            append_jsonl(train_path, [view])
            existing[view["view_id"]] = view
        append_jsonl(completed_path, [{"sample_id": candidate["sample_id"]}])
        completed.add(candidate["sample_id"])
        accepted += 1
    report = {"generator_model": args.model, "auditor_model": args.auditor_model,
        "prompt_version": PROMPT_VERSION, "reliable_candidates": len(candidates),
        "deterministically_skipped": len(skipped), "selected_this_run": len(selected),
        "accepted_this_run": accepted, "completed_total": len(completed),
        "one_hop_spend_usd": ledger_spend(paths["ledger"]),
        "hard_budget_usd": args.hard_budget_usd, "budget_stopped": budget_stopped,
        "immutable_base_sha256": base_sha}
    atomic_write_json(args.output_dir / "one_hop_run_report.json", report)
    print(json.dumps(report, indent=2))
    return 3 if budget_stopped else 0


if __name__ == "__main__":
    raise SystemExit(main())
