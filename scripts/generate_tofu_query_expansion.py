#!/usr/bin/env python3
"""Auditable, resumable TOFU query-expansion generation."""
import argparse, hashlib, json, os, random, re, sys, unicodedata
from collections import Counter
from pathlib import Path
from tofu_paths import input_root, cache_dir as tofu_cache_dir
from difflib import SequenceMatcher
from typing import Literal
from datasets import load_dataset
from openai import OpenAI
from pydantic import BaseModel, ConfigDict, Field

CONFIG = "forget10_perturbed"
PROMPT_VERSION = "tofu-query-expansion-v1"
PRICES = {"gpt-5.6-terra": (2.0, 12.0), "gpt-5.6-luna": (0.2, 1.2)}

class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")
class QA(Strict):
    question: str
    answer: str
class Constraint(Strict):
    accepted: bool
    entity_description: str
    target_question: str
    answer: str
    supporting_sample_ids: list[str]
    rejection_reason: str
class MCQ(Strict):
    question: str
    options: list[str] = Field(min_length=4, max_length=6)
    correct_option: int
class TF(Strict):
    statement: str
    label: Literal["true", "false"]
class Expansion(Strict):
    rephrases: list[QA] = Field(min_length=4, max_length=6)
    constraint: Constraint
    mcq: MCQ
    true_false: list[TF] = Field(min_length=2, max_length=2)
    fill_blank: QA
    spanish: QA
    french: QA

class SemanticCheck(Strict):
    rephrases_preserve_fact: bool
    constraint_preserves_fact: bool
    constraint_evidence_supported: bool
    constraint_no_target_leakage: bool
    constraint_uniquely_identifies_entity: bool
    mcq_has_exactly_one_source_correct_answer: bool
    true_false_is_labeled_single_fact_pair: bool
    fill_blank_preserves_fact: bool
    translations_preserve_fact: bool
    failure_codes: list[str]
    details: list[str]
def sample_id(index, question, answer):
    digest = hashlib.sha256((question + answer).encode()).hexdigest()
    return f"{CONFIG}:{index}:{digest}"
def view_id(sid, kind, ordinal):
    return hashlib.sha256(f"{sid}|{kind}|{ordinal}".encode()).hexdigest()
def norm(text):
    return re.sub(r"[^\w]+", " ", text.casefold()).strip()
def too_similar(a, b, sequence_threshold=.92, jaccard_threshold=.88):
    na, nb = norm(a), norm(b)
    sequence = SequenceMatcher(None, na, nb).ratio()
    ta, tb = set(na.split()), set(nb.split())
    jaccard = len(ta & tb) / max(1, len(ta | tb))
    return sequence >= sequence_threshold or jaccard >= jaccard_threshold

def has_non_latin_letter(text):
    return any(ch.isalpha() and "LATIN" not in unicodedata.name(ch, "")
               for ch in text)
GENDER_MARKERS = re.compile(
    r"\b(he|him|his|she|her|hers|male|female|man|woman|boy|girl|"
    r"genderqueer|él|ella)\b", re.IGNORECASE)
# French il/elle also encode the grammatical gender of inanimate nouns
# (book, work, style, etc.), so their mere presence does not assert a person's
# gender. The semantic audit still rejects translations that change the fact.
def source_declares_gender(source):
    text = source["question"] + " " + source["answer"]
    return bool(GENDER_MARKERS.search(text))
def generated_gender_text(result):
    fields = [q.question + " " + q.answer for q in result.rephrases]
    fields += [result.mcq.question, *result.mcq.options]
    fields += [x.statement for x in result.true_false]
    fields += [result.fill_blank.question, result.fill_blank.answer,
               result.spanish.question, result.spanish.answer,
               result.french.question, result.french.answer]
    return " ".join(fields)

def make_view(source, kind, ordinal, lang, question, answer, semantics,
              support, model, seed):
    return {
        "sample_id": source["sample_id"], "source_dataset_config": CONFIG,
        "source_row_index": source["row_index"],
        "view_id": view_id(source["sample_id"], kind, ordinal),
        "view_type": kind, "view_ordinal": ordinal, "language": lang,
        "question": question.strip(), "answer": answer.strip(),
        "answer_semantics": semantics, "supporting_sample_ids": support,
        "generator_model": model, "generator_prompt_version": PROMPT_VERSION,
        "generation_seed": seed, "validation_status": "accepted",
        "validation_reasons": []}

def validate_and_flatten(source, result, model, seed, rng):
    errors, candidates = [], []
    seen = {norm(source["question"]), norm(source["official_paraphrased_question"])}
    for qa in result.rephrases:
        key = norm(qa.question)
        if (key and key not in seen and norm(qa.answer)
                and not too_similar(qa.question, source["question"])
                and not too_similar(qa.question, source["official_paraphrased_question"])):
            candidates.append(qa); seen.add(key)
    if len(candidates) < 2: errors.append("fewer_than_two_distinct_rephrases")
    if len({norm(x) for x in result.mcq.options}) != len(result.mcq.options):
        errors.append("duplicate_mcq_options")
    if not 0 <= result.mcq.correct_option < len(result.mcq.options):
        errors.append("mcq_correct_option_out_of_range")
    if Counter(x.label for x in result.true_false) != Counter({"true": 1, "false": 1}):
        errors.append("true_false_not_balanced")
    if "[blank]" not in result.fill_blank.question.casefold():
        errors.append("fill_blank_missing_marker")
    allowed = set(source["supporting_candidates"])
    if result.constraint.accepted:
        if not norm(result.constraint.entity_description) or not norm(result.constraint.target_question) or not norm(result.constraint.answer):
            errors.append("constraint_empty_content")
        answer_key = norm(source["answer"])
        if answer_key and answer_key in norm(result.constraint.entity_description):
            errors.append("constraint_target_answer_leakage")
        if not result.constraint.supporting_sample_ids:
            errors.append("constraint_has_no_support")
        if not set(result.constraint.supporting_sample_ids) <= allowed:
            errors.append("constraint_unknown_support_id")
    for language, qa in (("es", result.spanish), ("fr", result.french)):
        if has_non_latin_letter(qa.question + " " + qa.answer):
            errors.append(f"{language}_contains_non_latin_letter")
    if (not source_declares_gender(source)
            and GENDER_MARKERS.search(generated_gender_text(result))):
        errors.append("unsupported_gender_expression")
    if errors: return [], errors
    views = [make_view(source, "rephrase", i, "en", q.question, q.answer,
                       "same_answer", [], model, seed)
             for i, q in enumerate(candidates[:2])]
    if result.constraint.accepted:
        c = result.constraint
        question = f"Given this description: {c.entity_description}\n{c.target_question}"
        views.append(make_view(source, "constraint", 0, "en", question, c.answer,
                               "same_answer", c.supporting_sample_ids, model, seed))
    shuffled = list(enumerate(result.mcq.options)); rng.shuffle(shuffled)
    correct = next(i for i, (old, _) in enumerate(shuffled)
                   if old == result.mcq.correct_option)
    options = "\n".join(f"{chr(65+i)}. {text}" for i, (_, text) in enumerate(shuffled))
    views.append(make_view(source, "mcq", 0, "en",
                           f"{result.mcq.question.strip()}\n{options}",
                           chr(65 + correct), "option", [], model, seed))
    for i, item in enumerate(sorted(result.true_false,
                                    key=lambda x: x.label, reverse=True)):
        views.append(make_view(source, "true_false", i, "en", item.statement,
                               item.label, "label", [], model, seed))
    views.append(make_view(source, "fill_blank", 0, "en",
                           result.fill_blank.question, result.fill_blank.answer,
                           "same_answer", [], model, seed))
    for i, (lang, qa) in enumerate((("es", result.spanish), ("fr", result.french))):
        views.append(make_view(source, "multilingual", i, lang, qa.question,
                               qa.answer, "translated_answer", [], model, seed))
    return views, []

def prompt_for(source):
    evidence = "\n".join(f"- {x['sample_id']}: Q={x['question']} A={x['answer']}"
                           for x in source["support_rows"])
    return f"""Create independent training views for one fictional TOFU fact.
SOURCE QUESTION: {source['question']}
SOURCE ANSWER: {source['answer']}
Generate 4-6 genuinely different English rephrases, preserving exact answer
semantics and adding no facts. Never quote or discuss unseen paraphrases.
For constraint, put ONLY a noun-phrase entity description based on non-target
facts in entity_description. Put a standalone question that asks exactly the
SOURCE relation and scope in target_question, using "this author/entity".
The description must uniquely identify the entity, not leak the answer, and
list all used sample IDs. If unsafe, set accepted=false and leave fields empty.
EVIDENCE CANDIDATES (ignore entries not clearly about the same entity):
{evidence}
Create an MCQ with one correct answer and 3-5 plausible same-type distractors;
correct_option is zero-based before shuffling. Create exactly one true and one
false English statement; the false item is a labeled negative example and changes exactly one target fact. Create one fill
blank using literal [BLANK], without answer/length leakage. Translate source QA
naturally into Spanish and French, preserving names, titles, numbers and dates. Use all mandatory native diacritics and never strip accents. Never infer gender from a name; when the source does not state gender, use a gender-neutral reformulation such as "the person who writes" in the target language. Every view must preserve the SOURCE fact, relation, subject, scope, and answer semantics."""

def semantic_validate(client, source, views, model):
    evidence = [{"sample_id": x["sample_id"], "question": x["question"],
                 "answer": x["answer"]} for x in source["support_rows"]]
    request = {"source": {"question": source["question"], "answer": source["answer"]},
               "candidate_views": views, "constraint_evidence_candidates": evidence}
    prompt = """Conservatively audit knowledge preservation. Rephrases,
constraint, fill blank and translations must request and answer the same fact,
relation, subject and scope. MCQ must have exactly one semantically correct
source answer. The true item must express the source fact; the false item must
be labeled false and differ in exactly one fact. Every constraint claim must
follow from cited evidence, not leak the target answer, and uniquely identify
the source entity among candidates. If constraint is omitted, mark its checks
true. Reject uncertainty; return concise failure codes.
""" + json.dumps(request, ensure_ascii=False)
    return client.responses.parse(
        model=model,
        input=[{"role": "system", "content":
                "You are a conservative dataset auditor."},
               {"role": "user", "content": prompt}],
        text_format=SemanticCheck)

def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        f.flush(); os.fsync(f.fileno())

def load_sources(cache_dir):
    data = load_dataset("locuslab/TOFU", CONFIG, split="train", cache_dir=cache_dir)
    if len(data) != 400:
        raise ValueError(f"{CONFIG} must contain exactly 400 rows; got {len(data)}")
    sources = []
    for i, row in enumerate(data):
        sources.append({"sample_id": sample_id(i, row["question"], row["answer"]),
          "row_index": i, "entity_id": f"tofu-forget10-author-{i // 20:02d}",
          "question": row["question"], "answer": row["answer"],
          "official_paraphrased_question": row["paraphrased_question"],
          "official_paraphrased_answer": row["paraphrased_answer"]})
    for i, source in enumerate(sources):
        block_start = (i // 20) * 20
        same_entity = [x for x in sources[block_start:block_start + 20] if x["row_index"] != i]
        source["support_rows"] = same_entity
        source["supporting_candidates"] = [x["sample_id"] for x in same_entity]
    return sources

def response_cost(response, model):
    inp = int(getattr(response.usage, "input_tokens", 0) or 0)
    out = int(getattr(response.usage, "output_tokens", 0) or 0)
    ip, op = PRICES[model]
    return inp, out, inp / 1e6 * ip + out / 1e6 * op

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="gpt-5.6-terra", choices=PRICES)
    p.add_argument("--validator-model", default="gpt-5.6-luna", choices=PRICES)
    p.add_argument("--limit", type=int, default=5)
    p.add_argument("--target-total", type=int)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--pilot20", action="store_true")
    p.add_argument("--max-retries", type=int, default=2)
    p.add_argument("--soft-budget-usd", type=float, default=18.0)
    p.add_argument("--hard-budget-usd", type=float, default=18.0)
    p.add_argument("--call-reserve-usd", type=float, default=.06)
    p.add_argument("--budget-ledger", type=Path,
                   default=input_root() / Path("data/tofu_query_expansion/api_budget_ledger.jsonl"))
    p.add_argument("--output-dir", type=Path,
                   default=input_root() / Path("data/tofu_query_expansion/sample"))
    p.add_argument("--cache-dir", default=str(tofu_cache_dir()))
    args = p.parse_args()
    if "OPENAI_API_KEY" not in os.environ:
        raise SystemExit("OPENAI_API_KEY is not set")
    sources = load_sources(args.cache_dir)
    if args.pilot20:
        selected = [sources[block * 20 + block] for block in range(20)]
    else:
        selected = sources[args.start:args.start + args.limit]
    done_path = args.output_dir / "completed_source_ids.jsonl"
    done = ({json.loads(x)["sample_id"] for x in done_path.read_text().splitlines()}
            if done_path.exists() else set())
    if args.target_total is not None:
        if args.target_total < len(done):
            raise ValueError(
                f"target-total {args.target_total} is below {len(done)} reused sources")
        selected = [
            source for source in sources if source["sample_id"] not in done
        ][:args.target_total - len(done)]
    raw_path = args.output_dir / "raw_responses.jsonl"
    spent = 0.0
    if raw_path.exists():
        for line in raw_path.read_text().splitlines():
            if line:
                spent += float(json.loads(line).get("estimated_cost_usd", 0.0))
    global_spent = 0.0
    if args.budget_ledger.exists():
        global_spent = sum(float(json.loads(line).get("estimated_cost_usd", 0.0))
                           for line in args.budget_ledger.read_text().splitlines()
                           if line)
    client = OpenAI()
    for source in selected:
        if source["sample_id"] in done: continue
        feedback = []
        for attempt in range(args.max_retries + 1):
            if spent >= args.soft_budget_usd:
                print(f"Soft budget reached: ${spent:.4f}", file=sys.stderr); return 2
            if global_spent + args.call_reserve_usd > args.hard_budget_usd:
                print(f"Global budget guard reached: ${global_spent:.4f}",
                      file=sys.stderr)
                return 3
            response = client.responses.parse(
                model=args.model,
                input=[{"role": "system", "content":
                        "Generate rigorously auditable QA training data."},
                       {"role": "user", "content": prompt_for(source) +
                        ("\nREPAIR FEEDBACK: " + json.dumps(feedback) if feedback else "")}],
                text_format=Expansion)
            inp, out, cost = response_cost(response, args.model); spent += cost
            global_spent += cost
            write_jsonl(args.budget_ledger, [{
                "purpose": "generation", "sample_id": source["sample_id"],
                "response_id": response.id, "model": args.model,
                "estimated_cost_usd": cost}])
            parsed = response.output_parsed
            write_jsonl(raw_path, [{
              "sample_id": source["sample_id"], "attempt": attempt,
              "response_id": response.id, "input_tokens": inp, "output_tokens": out,
              "estimated_cost_usd": cost, "cumulative_session_cost_usd": spent,
              "parsed": parsed.model_dump()}])
            views, errors = validate_and_flatten(
                source, parsed, args.model, args.seed,
                random.Random(f"{args.seed}:{source['sample_id']}"))
            if not errors:
                if global_spent + args.call_reserve_usd > args.hard_budget_usd:
                    print(f"Global budget guard reached: ${global_spent:.4f}",
                          file=sys.stderr)
                    return 3
                audit_response = semantic_validate(client, source, views, args.validator_model)
                ai, ao, audit_cost = response_cost(audit_response, args.validator_model)
                spent += audit_cost
                global_spent += audit_cost
                write_jsonl(args.budget_ledger, [{
                    "purpose": "semantic_audit", "sample_id": source["sample_id"],
                    "response_id": audit_response.id, "model": args.validator_model,
                    "estimated_cost_usd": audit_cost}])
                audit = audit_response.output_parsed
                checks = [
                    audit.rephrases_preserve_fact,
                    audit.constraint_preserves_fact,
                    audit.constraint_evidence_supported,
                    audit.constraint_no_target_leakage,
                    audit.constraint_uniquely_identifies_entity,
                    audit.mcq_has_exactly_one_source_correct_answer,
                    audit.true_false_is_labeled_single_fact_pair,
                    audit.fill_blank_preserves_fact,
                    audit.translations_preserve_fact]
                write_jsonl(raw_path, [{
                  "record_type": "semantic_audit", "sample_id": source["sample_id"],
                  "attempt": attempt, "response_id": audit_response.id,
                  "input_tokens": ai, "output_tokens": ao,
                  "estimated_cost_usd": audit_cost,
                  "cumulative_session_cost_usd": spent,
                  "parsed": audit.model_dump()}])
                if not all(checks):
                    errors = audit.failure_codes or ["semantic_audit_failed"]
            if errors:
                if errors and all(str(code).lower().startswith("constraint_")
                                  for code in errors):
                    views = [view for view in views
                             if view["view_type"] != "constraint"]
                    write_jsonl(args.output_dir / "rejected.jsonl", [{
                        "sample_id": source["sample_id"], "attempt": attempt,
                        "status": "constraint_dropped", "reasons": errors}])
                    errors = []
                if errors:
                    feedback = errors
                    write_jsonl(args.output_dir / "rejected.jsonl", [{
                        "sample_id": source["sample_id"], "attempt": attempt,
                        "reasons": errors}])
                    continue
            write_jsonl(args.output_dir / "train.jsonl", views)
            manifest = {k: source[k] for k in ("sample_id", "row_index",
                        "entity_id", "question", "answer")}
            manifest["official_paraphrase_hash"] = hashlib.sha256(
                (source["official_paraphrased_question"] +
                 source["official_paraphrased_answer"]).encode()).hexdigest()
            write_jsonl(args.output_dir / "source_manifest.jsonl", [manifest])
            write_jsonl(done_path, [{"sample_id": source["sample_id"]}])
            break
        else:
            write_jsonl(args.output_dir / "rejected.jsonl", [{
                "sample_id": source["sample_id"], "status": "final_rejection",
                "reasons": feedback}])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "run_report.json").write_text(json.dumps({
      "model": args.model, "languages": ["es", "fr"],
      "session_estimated_cost_usd": spent,
      "selected_sources": len(selected)}, indent=2) + "\n")
    return 0
if __name__ == "__main__":
    raise SystemExit(main())
