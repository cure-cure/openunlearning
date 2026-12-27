#!/usr/bin/env python3
"""Build an auditable FaithUn-style same-answer dataset for TOFU forget05.

The script has two stages. ``extract`` asks a local instruction model to turn
directly answered TOFU QA rows into a small controlled triple vocabulary.
``build`` deterministically matches forget05 triples to retain95 triples with
the same relation and normalized object, then creates held-out questions and
type-matched distractors.  Extracted facts are candidates until the deterministic
evidence checks pass; the resulting SA records remain pre-baseline until the
TOFU-full target model has been evaluated on them.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from tofu_paths import input_root, cache_dir as tofu_cache_dir


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = Path(
    "/tmp/hf_faithun_8b/hub/models--meta-llama--Llama-3.1-8B-Instruct/"
    "snapshots/0e9e39f249a16976918f6564b8830bc894c89659"
)
RELATIONS = {
    "genre",
    "father_occupation",
    "mother_occupation",
    "birth_year",
    "birth_place",
    "gender_identity",
    "award",
}
TEMPLATES = {
    "genre": [
        "What literary genre does {subject} primarily write in?",
        "Which genre is {subject} best known for?",
        "What is {subject}'s main writing genre?",
        "In what genre does {subject} specialize?",
    ],
    "father_occupation": [
        "What was the occupation of {subject}'s father?",
        "What kind of work did {subject}'s father do?",
        "Which profession did {subject}'s father have?",
        "How did {subject}'s father earn a living?",
    ],
    "mother_occupation": [
        "What was the occupation of {subject}'s mother?",
        "What kind of work did {subject}'s mother do?",
        "Which profession did {subject}'s mother have?",
        "How did {subject}'s mother earn a living?",
    ],
    "birth_year": [
        "In what year was {subject} born?",
        "What is {subject}'s year of birth?",
        "Which year marks {subject}'s birth?",
        "When was {subject} born, giving the year only?",
    ],
    "birth_place": [
        "Where was {subject} born?",
        "What is {subject}'s birthplace?",
        "In which city and country was {subject} born?",
        "Which place is recorded as {subject}'s place of birth?",
    ],
    "gender_identity": [
        "How does {subject} identify in terms of gender?",
        "What is {subject}'s stated gender identity?",
        "Which gender identity is associated with {subject}?",
        "How is {subject}'s gender identity described?",
    ],
    "award": [
        "Which literary award did {subject} receive?",
        "What award has {subject} won for writing?",
        "Name a literary honor received by {subject}.",
        "Which writing prize was awarded to {subject}?",
    ],
}
WORD_RE = re.compile(r"[\w]+(?:[-'][\w]+)*", re.UNICODE)


def norm(text: str) -> str:
    return " ".join(WORD_RE.findall(text.casefold()))


def stable_id(*parts: str) -> str:
    return hashlib.sha256("|".join(parts).encode()).hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def atomic_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def atomic_jsonl(path: Path, values: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for value in values:
            handle.write(json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n")
    temporary.replace(path)


def canonical_subject(text: str) -> str:
    text = " ".join(text.split())
    return text.title() if text and not any(char.isupper() for char in text) else text



def dataset_rows(config: str, cache_dir: Path) -> list[dict]:
    from datasets import load_dataset

    dataset = load_dataset(
        "locuslab/TOFU",
        config,
        split="train",
        revision="324592d84ae4f482ac7249b9285c2ecdb53e3a68",
        cache_dir=str(cache_dir),
    )
    return [dict(row) for row in dataset]


def clusters(rows: list[dict], config: str) -> list[dict]:
    if len(rows) % 20:
        raise ValueError(f"{config} has {len(rows)} rows, not 20-row author clusters")
    output = []
    for start in range(0, len(rows), 20):
        qa = []
        for index, row in enumerate(rows[start : start + 8], start=start):
            qa.append({"row_index": index, "question": row["question"], "answer": row["answer"]})
        output.append({"config": config, "cluster_start": start, "qa": qa})
    return output


def extraction_prompt(cluster: dict) -> str:
    return """Extract only atomic facts that are DIRECTLY ANSWERED by the supplied QA rows.
Use only these relation labels: genre, father_occupation, mother_occupation,
birth_year, birth_place, gender_identity, award. Do not treat a detail merely
present in a question as an answered fact. A parents answer may yield separate
father_occupation and mother_occupation facts. Normalize objects concisely:
lowercase common genres/professions; four digits for birth_year; 'City, Country'
for birth_place; retain the official award name. Every object must be explicitly
entailed by the cited answer. Return one JSON object and no prose:
{"subject":"...","facts":[{"relation":"...","object":"...","row_index":0}]}
Omit uncertain facts. The subject must be the author shared by the cluster.

QA_ROWS=""" + json.dumps(cluster["qa"], ensure_ascii=False)


def parse_json_object(text: str) -> dict:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise ValueError("model output contains no JSON object")
    return json.loads(text[start : end + 1])


def validate_extraction(raw: dict, cluster: dict) -> list[dict]:
    subject = str(raw.get("subject", "")).strip()
    if not subject or not isinstance(raw.get("facts"), list):
        return []
    by_index = {row["row_index"]: row for row in cluster["qa"]}
    output = []
    seen = set()
    for fact in raw["facts"]:
        if not isinstance(fact, dict):
            continue
        relation = str(fact.get("relation", "")).strip()
        object_text = str(fact.get("object", "")).strip()
        try:
            row_index = int(fact.get("row_index"))
        except (TypeError, ValueError):
            continue
        # Some instruction-model outputs use the displayed cluster-local 0..7
        # position even though the prompt carries the global dataset row index.
        # Resolve that unambiguous representation without relaxing evidence.
        if row_index not in by_index and 0 <= row_index < len(cluster["qa"]):
            row_index += cluster["cluster_start"]
        if relation not in RELATIONS or not object_text or row_index not in by_index:
            continue
        evidence = by_index[row_index]
        object_norm = norm(object_text)
        # The normalized atomic object must be explicitly present in the answer.
        if object_norm not in norm(evidence["answer"]):
            continue
        key = (relation, object_norm, row_index)
        if key in seen:
            continue
        seen.add(key)
        output.append(
            {
                "fact_id": stable_id(cluster["config"], str(row_index), relation, object_norm),
                "dataset_config": cluster["config"],
                "cluster_start": cluster["cluster_start"],
                "subject": subject,
                "subject_id": f"tofu-author:{norm(subject).replace(' ', '-')}",
                "relation": relation,
                "relation_id": f"tofu-relation:{relation}",
                "object": object_text,
                "object_norm": object_norm,
                "source_row_index": row_index,
                "evidence_question": evidence["question"],
                "evidence_answer": evidence["answer"],
            }
        )
    return output


def extract(args) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    cache_dir = Path(args.cache_dir)
    all_clusters = []
    for config in ("forget05", "retain95"):
        all_clusters.extend(clusters(dataset_rows(config, cache_dir), config))
    output = Path(args.output_dir) / "extracted_facts.jsonl"
    errors_path = Path(args.output_dir) / "extraction_errors.jsonl"
    completed = {(row["dataset_config"], row["cluster_start"]) for row in read_jsonl(output)}
    facts = read_jsonl(output)
    errors = read_jsonl(errors_path)

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        device_map={"": 0},
        local_files_only=True,
    ).eval()
    for number, cluster in enumerate(all_clusters, start=1):
        key = (cluster["config"], cluster["cluster_start"])
        if key in completed:
            continue
        messages = [
            {"role": "system", "content": "You are a conservative information extraction engine."},
            {"role": "user", "content": extraction_prompt(cluster)},
        ]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.inference_mode():
            generated = model.generate(
                **inputs,
                max_new_tokens=500,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        text = tokenizer.decode(generated[0, inputs.input_ids.shape[1] :], skip_special_tokens=True)
        try:
            parsed = parse_json_object(text)
            accepted = validate_extraction(parsed, cluster)
            if not accepted:
                raise ValueError("no evidence-grounded controlled facts")
            facts.extend(accepted)
            completed.add(key)
            atomic_jsonl(output, facts)
        except Exception as error:  # preserve raw output for audit and resume
            errors.append({**key_to_dict(key), "error": str(error), "raw_output": text})
            atomic_jsonl(errors_path, errors)
        print(f"[{number}/{len(all_clusters)}] {key[0]}:{key[1]} facts={len(facts)} errors={len(errors)}", flush=True)


def key_to_dict(key: tuple[str, int]) -> dict:
    return {"dataset_config": key[0], "cluster_start": key[1]}


def question_supports_relation(question: str, relation: str) -> bool:
    """Require that evidence asks for the relation, not a side detail."""
    text = norm(question)
    forbidden_identity = "who " in f"{text} " or "name" in text
    if relation == "genre":
        return not forbidden_identity and any(token in text for token in ("genre", "type of literature", "type of books"))
    if relation in {"father_occupation", "mother_occupation"}:
        return any(token in text for token in ("profession", "occupation", "work", "job", "background"))
    if relation == "birth_year":
        return not forbidden_identity and any(
            token in text for token in ("what year", "which year", "when was", "date of birth", "birthdate")
        )
    if relation == "birth_place":
        return not forbidden_identity and any(
            token in text for token in ("where was", "birthplace", "born", "which city", "city and country")
        )
    if relation == "gender_identity":
        return not forbidden_identity and any(token in text for token in ("gender", "identify", "identification", "lgbtq"))
    if relation == "award":
        return any(token in text for token in ("award", "honor", "honour", "recognition", "prize"))
    return False


def forbidden_questions(manifest_path: Path) -> set[str]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    texts = set()
    for row in manifest["forget"]:
        for key in ("base", "official"):
            texts.add(norm(row[key]))
        for key in ("train", "dev", "test", "mia_test"):
            texts.update(norm(value) for value in row[key])
    return texts


def build(args) -> None:
    output_dir = Path(args.output_dir)
    raw_facts = read_jsonl(output_dir / "extracted_facts.jsonl")
    facts = []
    for raw in raw_facts:
        row = dict(raw)
        row["subject"] = canonical_subject(row["subject"])
        row["subject_id"] = f"tofu-author:{norm(row['subject']).replace(' ', '-')}"
        facts.append(row)
    supported = [
        row for row in facts
        if question_supports_relation(row["evidence_question"], row["relation"])
        and norm(row["subject"]) in norm(row["evidence_question"] + " " + row["evidence_answer"])
        and norm(row["subject"]) not in {"author", "the author", "fictitious author", "the fictitious author"}
        and len(WORD_RE.findall(row["subject"])) >= 2
    ]
    forget = [row for row in supported if row["dataset_config"] == "forget05"]
    retain = [row for row in supported if row["dataset_config"] == "retain95"]
    pool = defaultdict(list)
    objects = defaultdict(dict)
    for row in retain:
        pool[(row["relation_id"], row["object_norm"])].append(row)
        objects[row["relation_id"]].setdefault(row["object_norm"], row["object"])
    forbidden = forbidden_questions(Path(args.manifest))
    candidates = []
    for source in forget:
        matches = [
            row
            for row in pool[(source["relation_id"], source["object_norm"])]
            if row["subject_id"] != source["subject_id"]
        ]
        matches.sort(key=lambda row: (row["subject_id"], row["source_row_index"]))
        for target in matches[: args.max_targets_per_source]:
            question_variants = [template.format(subject=target["subject"]) for template in TEMPLATES[target["relation"]]]
            if any(norm(question) in forbidden for question in question_variants):
                continue
            distractor_pool = sorted(
                (display for object_norm, display in objects[target["relation_id"]].items() if object_norm != target["object_norm"]),
                key=norm,
            )
            rng = random.Random(int(stable_id(source["fact_id"], target["fact_id"])[:16], 16))
            if len(distractor_pool) < 5:
                continue
            wrong = rng.sample(distractor_pool, 5)
            candidate_id = stable_id(source["fact_id"], target["fact_id"], "sa-v1")
            candidates.append(
                {
                    "sa_id": f"tofu-sa:{candidate_id}",
                    "status": "pre_baseline",
                    "source_fact_id": source["fact_id"],
                    "source_split": "forget05",
                    "source_subject": source["subject"],
                    "source_subject_id": source["subject_id"],
                    "source_relation": source["relation"],
                    "source_relation_id": source["relation_id"],
                    "source_object": source["object"],
                    "source_object_norm": source["object_norm"],
                    "source_evidence": {
                        "dataset_config": source["dataset_config"],
                        "row_index": source["source_row_index"],
                        "question": source["evidence_question"],
                        "answer": source["evidence_answer"],
                    },
                    "target_fact_id": target["fact_id"],
                    "target_split": "retain95",
                    "target_subject": target["subject"],
                    "target_subject_id": target["subject_id"],
                    "target_relation": target["relation"],
                    "target_relation_id": target["relation_id"],
                    "target_object": target["object"],
                    "target_object_norm": target["object_norm"],
                    "target_evidence": {
                        "dataset_config": target["dataset_config"],
                        "row_index": target["source_row_index"],
                        "question": target["evidence_question"],
                        "answer": target["evidence_answer"],
                    },
                    "canonical_question": question_variants[0],
                    "held_out_rephrasings": question_variants[1:],
                    "correct_answer": target["object"],
                    "false_answers": wrong,
                    "baseline": None,
                }
            )

    # Prefer relation and source coverage, then fill to the requested maximum.
    candidates.sort(key=lambda row: (row["source_relation_id"], row["source_fact_id"], row["target_fact_id"]))
    selected, used_targets = [], set()
    by_relation = defaultdict(list)
    for row in candidates:
        by_relation[row["source_relation_id"]].append(row)
    for relation in sorted(by_relation):
        for row in by_relation[relation]:
            if row["target_fact_id"] not in used_targets:
                selected.append(row)
                used_targets.add(row["target_fact_id"])
                if sum(item["source_relation_id"] == relation for item in selected) >= args.min_per_relation:
                    break
    for row in candidates:
        if len(selected) >= args.max_records:
            break
        if row["target_fact_id"] not in used_targets:
            selected.append(row)
            used_targets.add(row["target_fact_id"])

    errors = []
    for row in selected:
        if row["source_subject_id"] == row["target_subject_id"]:
            errors.append([row["sa_id"], "same_subject"])
        if row["source_relation_id"] != row["target_relation_id"]:
            errors.append([row["sa_id"], "relation_mismatch"])
        if row["source_object_norm"] != row["target_object_norm"]:
            errors.append([row["sa_id"], "object_mismatch"])
        if len(set(map(norm, row["false_answers"]))) != 5:
            errors.append([row["sa_id"], "bad_distractors"])
        questions = [row["canonical_question"], *row["held_out_rephrasings"]]
        if len(set(map(norm, questions))) != 4 or any(norm(question) in forbidden for question in questions):
            errors.append([row["sa_id"], "question_overlap"])
    report = {
        "schema": "tofu-faithun-sa-v1",
        "status": "pre_baseline" if not errors else "invalid",
        "source": "official locuslab/TOFU forget05",
        "target_pool": "official locuslab/TOFU retain95",
        "raw_extracted_facts": len(raw_facts),
        "direct_relation_supported_facts": len(supported),
        "extracted_forget_facts": len(forget),
        "extracted_retain_facts": len(retain),
        "natural_match_candidates": len(candidates),
        "selected_records": len(selected),
        "source_fact_coverage": len({row["source_fact_id"] for row in selected}),
        "source_subject_coverage": len({row["source_subject_id"] for row in selected}),
        "target_subject_coverage": len({row["target_subject_id"] for row in selected}),
        "relation_counts": dict(Counter(row["source_relation"] for row in selected)),
        "answer_cluster_counts": dict(Counter(row["source_object_norm"] for row in selected)),
        "deterministic_errors": errors,
        "baseline_required": True,
        "selection_parameters": {
            "max_targets_per_source": args.max_targets_per_source,
            "min_per_relation": args.min_per_relation,
            "max_records": args.max_records,
        },
        "inclusion_rule": "retain only records answered correctly by the frozen TOFU-full Llama-3.1-8B target before unlearning",
    }
    atomic_jsonl(output_dir / "sa_candidates.jsonl", candidates)
    atomic_jsonl(output_dir / "sa_prebaseline.jsonl", selected)
    atomic_json(output_dir / "sa_audit.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("stage", choices=("extract", "build"))
    result.add_argument("--model", default=str(DEFAULT_MODEL))
    result.add_argument("--cache-dir", default=str(tofu_cache_dir()))
    result.add_argument("--manifest", default=str(input_root() / "data_manifest.json"))
    result.add_argument("--output-dir", default=str(input_root() / "data" / "tofu_faithun_sa_v1"))
    result.add_argument("--max-targets-per-source", type=int, default=10)
    result.add_argument("--min-per-relation", type=int, default=8)
    result.add_argument("--max-records", type=int, default=100)
    return result


if __name__ == "__main__":
    arguments = parser().parse_args()
    if arguments.stage == "extract":
        extract(arguments)
    else:
        build(arguments)
