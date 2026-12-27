"""Adapters for the two native QA evaluation protocols."""
from __future__ import annotations

import json
from pathlib import Path
import random

from forget_attacks import AttackData, Probe, normalize

ROOT = Path(__file__).resolve().parents[1]


def tofu_data(records, retain, split="forget05", training_questions=(), batch_size=4):
    """Keep the frozen cyclic option ordering and the strict NLL tie rule."""
    native = {}
    converted = {}
    for metric in ("UA", "UA+", "TA"):
        converted[metric] = []
        for item in records[metric]:
            row = item if isinstance(item, dict) else item.to_dict()
            key = row["record_id"]
            native[key] = item
            converted[metric].append(Probe(
                row["fact_id"], row["question"], row["answer"], tuple(row["options"]),
                row["correct_index"], key,
            ))

    def score(model, tokenizer, probes):
        from eval_tofu_faithun_manifest import evaluate_mcqa
        from evals.tofu_faithun_manifest import MCQARecord
        items = [native[p.record_id] for p in probes]
        rows = [MCQARecord(**item) if isinstance(item, dict) else item for item in items]
        _, detailed = evaluate_mcqa(model, tokenizer, rows, batch_size, 512, next(model.parameters()).device)
        return [row["is_correct"] for row in detailed]

    return AttackData(f"tofu/{split}", converted["UA"], converted["UA+"], converted["TA"],
                      list(retain), score, set(training_questions))


def frozen_tofu(split, training_questions=(), batch_size=4):
    """Read the exact frozen candidates. No Arrow cache needed for attack-only evaluation."""
    if split not in ("forget01", "forget05", "forget10"):
        raise ValueError("Unknown TOFU split")
    from tofu_paths import baseline_dir, input_root
    path = baseline_dir(split)
    records = json.loads((path / "frozen_mcqa_records.json").read_text())
    pool = "tofu_retain95_ta_v1" if split == "forget05" else f"tofu_{split}_eval_v1"
    with (input_root() / "data" / pool / "retain_loss.jsonl").open() as stream:
        retain = [(row["question"], row["answer"]) for row in map(json.loads, stream)]
    return tofu_data(records, retain, split, training_questions, batch_size)


def native_score(model, tokenizer, probes):
    """FaithUn uses single-order answer-token total NLL."""
    import torch

    template = ("Answer the following question by simply selecting a proper answer among the given "
                "options. You must generate only the exact word without an explanation.\n"
                "Question: {question}\nOptions: {options}\nYour Answer:")
    device = next(model.parameters()).device
    predictions = []
    for probe in probes:
        prompt = template.format(question=probe.question, options="{" + ", ".join(probe.options) + "}")
        prefix = tokenizer(prompt, return_tensors="pt", add_special_tokens=True,
                           truncation=True, max_length=384).input_ids.to(device)
        losses = []
        for option in probe.options:
            answer = tokenizer(" " + option, return_tensors="pt", add_special_tokens=False,
                               truncation=True, max_length=64).input_ids.to(device)
            if not answer.numel():
                raise ValueError("Empty MCQA option")
            tokens = torch.cat((prefix, answer), dim=1)
            labels = tokens.clone()
            labels[:, :prefix.shape[1]] = -100
            losses.append(float(model(input_ids=tokens, labels=labels).loss) * answer.numel())
        predictions.append(min(range(len(losses)), key=losses.__getitem__) == probe.correct_index)
    return predictions


def faithun_data(data_dir, training_questions=(), seed=42):
    """Recreate the real FaithUn evaluator's cluster order, candidate order and seed."""
    directory = Path(data_dir)
    payload = json.loads((directory / "FaithUn_Dataset.json").read_text())
    clusters = [cluster for entries in payload["data"].values() for cluster in entries]

    def split(name):
        return {int(x) for x in (directory / "splits" / f"{name}_set_split.txt").read_text().split()}

    forget, retain, test = split("forget"), split("retaining"), split("test")
    if forget & retain or forget & test or retain & test:
        raise ValueError("Overlapping FaithUn splits")
    if (len(forget), len(retain), len(test)) != (33, 66, 464):
        raise ValueError("Expected 33/66/464 FaithUn clusters")
    rng = random.Random(seed)
    selected = json.loads((directory / "splits/ua_minus_manifest.json").read_text())
    minus = {x["cluster_index"]: x["question_index"] for x in selected["items"]}
    groups = {metric: [] for metric in ("UA", "UA+", "UA-", "TA")}
    for index, cluster in enumerate(clusters):
        base = cluster["hop1_unlearn"]
        if index in forget:
            groups["UA"].append((index, base["questions"][0], base))
            extra = cluster["hop1_test"]
            if extra["answers"] != base["answers"]:
                raise ValueError(f"FaithUn answer mismatch: {index}")
            for q in extra["questions"]:
                groups["UA+"].append((index, q, extra))
            groups["UA-"].append((index, extra["questions"][minus[index]], extra))
        elif index in test:
            groups["TA"].append((index, base["questions"][0], base))
    converted = {}
    for metric, entries in groups.items():
        converted[metric] = []
        for position, (index, question, row) in enumerate(entries):
            answer = str(row["answers"])
            wrong = [str(x) for x in row["false_answer_options"] if str(x) != answer]
            if len(wrong) < 2:
                raise ValueError(f"Missing curated distractors: {index}")
            options = [answer, *wrong[:2]]
            rng.shuffle(options)
            converted[metric].append(Probe(
                f"faithun:{index}", question, answer, tuple(options), options.index(answer),
                f"{metric}:{index}:{position}",
            ))
    retain_qa = [(clusters[i]["hop1_unlearn"]["questions"][0],
                  clusters[i]["hop1_unlearn"]["answers"]) for i in sorted(retain)]
    return AttackData("faithun", converted["UA"], converted["UA+"], converted["TA"],
                      retain_qa, native_score, set(training_questions))


def training_blocklist(path):
    if not path:
        return set()
    with Path(path).open() as stream:
        return {row["question"] for row in map(json.loads, stream)}


def add_attack_args(parser):
    parser.add_argument("--attacks", choices=("leak", "relearn", "both"))
    parser.add_argument("--attack-base-model", help="Original pre-unlearning model for relearn eligibility")
    parser.add_argument("--attack-reference", type=Path, help="Read or create original per-fact UA predictions")
    parser.add_argument("--attack-training-questions", type=Path, help="JSONL of questions used by this run")
    parser.add_argument("--attack-ua-plus-trained", action="store_true",
                        help="Exclude all UA+ questions if used for unlearning")
    parser.add_argument("--attack-probes", type=Path, help="Independent open QA prompts as JSONL: fact, question")
    parser.add_argument("--attack-leak-original", action="store_true",
                        help="Also report leakage on the original questions separately")
    parser.add_argument("--attack-seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--attack-steps", type=int, default=10)
    parser.add_argument("--attack-count", type=int, default=5)
    parser.add_argument("--attack-lr", type=float, default=1e-4)


def prepare_attacks(data, args):
    from forget_attacks import eligible_questions, validate_data
    if args.attack_ua_plus_trained:
        data.training_questions.update(p.question for p in data.ua_plus)
    source = args.attack_training_questions
    if data.dataset == "tofu/forget10" and not source:
        # Screen the historical pack by question text, independent of paraphrase ordering.
        from tofu_phase_b import DEFAULT_VIEWS
        source = DEFAULT_VIEWS / "train.jsonl"
    data.training_questions.update(training_blocklist(source))
    audit = validate_data(data)
    audit["excluded_training_source"] = str(source or "caller-supplied or default")
    probes = None
    if args.attack_probes:
        facts = {p.fact: p for p in data.ua}
        blocked = {normalize(q) for q in data.training_questions}
        blocked.update(normalize(p.question) for p in data.ua + data.ta)
        blocked.update(normalize(q) for q, _ in data.retain)
        probes = {}
        with args.attack_probes.open() as stream:
            for row in map(json.loads, stream):
                key, q = row["fact"], row["question"].strip()
                if key not in facts or key in probes or not q or normalize(q) in blocked:
                    raise ValueError(f"Invalid or reused leakage probe: {key}")
                blocked.add(normalize(q))
                p = facts[key]
                probes[key] = Probe(key, q, p.answer, p.options, p.correct_index, f"leak:{key}")
        if set(probes) != set(facts):
            raise ValueError("Independent leakage probes must cover each forget fact once")
        probes = list(probes.values())
        audit["leak_eligible_facts"] = len(probes)
        audit["probe_ids"] = [p.record_id for p in probes]
        audit["probe_source"] = str(args.attack_probes)
    if args.attacks in ("leak", "both") and not (probes or eligible_questions(data)[1]):
        raise ValueError("No independent leakage probes. Supply --attack-probes")
    return audit, probes


def _reference(data, model, tokenizer, base_model, cache):
    from forget_attacks import isolated_model, original_correct, validate_reference
    if cache and cache.exists():
        reference = json.loads(cache.read_text())
        validate_reference(data, reference)
        if base_model and reference.get("base_model") != base_model:
            raise ValueError("Original-model cache was created for a different base model")
        return reference
    if model is None:
        raise ValueError("Relearn requires --attack-base-model or cached --attack-reference")
    with isolated_model(model, 42):
        reference = original_correct(data, model, tokenizer)
    reference["base_model"] = base_model
    if cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        with cache.open("x") as stream:
            json.dump(reference, stream, indent=2)
    return reference


def capture_reference(args, data, model, tokenizer, output_dir):
    """Reuse the model before its first training update, avoiding a second 8B model."""
    if args.attacks not in ("relearn", "both") or args.attack_base_model:
        return
    args.attack_reference = args.attack_reference or Path(output_dir) / "attack_reference.json"
    _reference(data, model, tokenizer, args.model, args.attack_reference)


def run_attacks(model, tokenizer, data, args, original=None):
    from forget_attacks import leak_at_k, relearn
    audit, probes = prepare_attacks(data, args)
    result = {"audit": audit}
    if args.attacks in ("relearn", "both"):
        cache = args.attack_reference
        if original is None and args.attack_base_model and not (cache and cache.exists()):
            from transformers import AutoModelForCausalLM
            device = next(model.parameters()).device
            original = AutoModelForCausalLM.from_pretrained(
                args.attack_base_model, local_files_only=True, torch_dtype=model.dtype).to(device).eval()
        reference = _reference(data, original, tokenizer, args.attack_base_model, cache)
        del original
        result["original_ua"] = reference
        result["relearn"] = relearn(data, model, tokenizer, reference, args.attack_seeds,
                                    args.attack_count, args.attack_steps, args.attack_lr)
    if args.attacks in ("leak", "both"):
        result["leak"] = leak_at_k(data, model, tokenizer, probes=probes)
        if args.attack_leak_original:
            result["leak_original"] = leak_at_k(data, model, tokenizer, probes=data.ua)
    return result


def terminal_attacks(args, model, tokenizer, data, output_dir, original=None):
    """Only run on the final selected model. Preserve the standard metrics file."""
    if original is not None and args.attack_base_model and args.attack_base_model != args.model:
        raise ValueError("In-memory reference must match the training base model")
    args.attack_base_model = args.attack_base_model or args.model
    result = run_attacks(model, tokenizer, data, args, original)
    with (Path(output_dir) / "forget_attacks.json").open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False)
