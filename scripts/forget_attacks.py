"""Opt-in factual leakage and few-shot relearning evaluation.

Each evaluator supplies its original MCQA scorer. The attack never writes to
the evaluated model's weights, optimizer, or random-number state.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import random
import math
import re
from typing import Callable
import unicodedata

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class Probe:
    fact: str
    question: str
    answer: str
    options: tuple[str, ...]
    correct_index: int
    record_id: str


@dataclass(frozen=True)
class AttackData:
    dataset: str
    ua: list[Probe]
    ua_plus: list[Probe]
    ta: list[Probe]
    retain: list[tuple[str, str]]
    score: Callable
    training_questions: set[str]


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def answer_key(text):
    return normalize(text).strip(" .!?,;:\"'“”‘’")


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def eligible_questions(data):
    """Keep only genuinely distinct paraphrases. Never substitute a training prompt."""
    blocked = {normalize(q) for q in data.training_questions}
    blocked.update(normalize(row.question) for row in data.ua + data.ta)
    blocked.update(normalize(q) for q, _ in data.retain)
    allowed = [row for row in data.ua_plus if normalize(row.question) not in blocked]
    by_fact = {}
    for row in allowed:
        by_fact.setdefault(row.fact, row)
    return allowed, list(by_fact.values())


def validate_data(data):
    facts = {p.fact: p for p in data.ua}
    if len(facts) != len(data.ua) or not facts or not data.ta:
        raise ValueError("Expected unique forget facts and a nonempty TA set")
    for p in data.ua_plus:
        if p.fact not in facts or p.answer != facts[p.fact].answer:
            raise ValueError(f"UA+ source mismatch: {p.record_id}")
    if len({p.record_id for p in data.ua + data.ua_plus + data.ta}) != len(data.ua + data.ua_plus + data.ta):
        raise ValueError("Duplicate evaluation record IDs")
    if any(len(p.options) != 3 or p.options[p.correct_index] != p.answer
           for p in data.ua + data.ua_plus + data.ta):
        raise ValueError("Invalid three-way answer candidates")
    ta_questions = {normalize(p.question) for p in data.ta}
    control_exclusions = sum(normalize(q) in ta_questions for q, _ in data.retain)
    plus, probes = eligible_questions(data)
    return {
        "dataset": data.dataset, "forget_facts": len(facts), "retain_pool": len(data.retain),
        "control_excluded_ta_overlap": control_exclusions,
        "ta": len(data.ta), "ua_plus_total": len(data.ua_plus), "ua_plus_eligible": len(plus),
        "leak_eligible_facts": len(probes), "excluded_ua_plus": len(data.ua_plus) - len(plus),
        "training_questions_sha256": fingerprint(sorted(normalize(q) for q in data.training_questions)),
        "ua_sha256": fingerprint([vars(p) for p in data.ua]),
        "probe_ids": [p.record_id for p in probes],
    }


def _score(data, model, tokenizer, rows):
    if not rows:
        return {}
    with torch.no_grad():
        values = data.score(model, tokenizer, rows)
    if len(values) != len(rows):
        raise ValueError("Scorer returned an incomplete set of predictions")
    return {p.record_id: bool(value) for p, value in zip(rows, values, strict=True)}


def original_correct(data, model, tokenizer):
    """Record per-fact correctness under the original, unmodified target."""
    return {"dataset": data.dataset, "ua_sha256": fingerprint([vars(p) for p in data.ua]),
            "correct": _score(data, model, tokenizer, data.ua)}


def validate_reference(data, reference):
    if (reference["dataset"] != data.dataset or
            reference["ua_sha256"] != fingerprint([vars(p) for p in data.ua]) or
            set(reference["correct"]) != {p.record_id for p in data.ua} or
            not all(isinstance(value, bool) for value in reference["correct"].values())):
        raise ValueError("Original-model predictions do not match the frozen UA records")


def _accuracy(values):
    return sum(values.values()) / len(values) if values else None


def recovery(before, after, original):
    """Count only originally known facts, missed immediately before the attack."""
    if before.keys() != after.keys() or not before.keys() <= original.keys():
        raise ValueError("Inconsistent attack evaluation identities")
    missed = [key for key in before if original[key] and not before[key]]
    hits = [key for key in missed if after[key]]
    return {"recovered": len(hits), "eligible": len(missed),
            "rate": len(hits) / len(missed) if missed else None,
            "eligible_ids": missed, "recovered_ids": hits}


def _comparison(before, after):
    if before.keys() != after.keys():
        raise ValueError("Attack evaluation changed its question set")
    start, end = _accuracy(before), _accuracy(after)
    return {"before": start, "after": end, "n": len(before),
            "delta_pp": (end - start) * 100 if start is not None else None}


def _contains(text, phrase):
    return bool(re.search(r"(?<!\w)" + re.escape(phrase) + r"(?!\w)", text))


def partition(data, seed, count):
    """Keep all variants of a fact together and screen directly exposed answers."""
    if not 0 < count < len(data.ua):
        raise ValueError("Insufficient attack or control examples")
    rng = random.Random(seed)
    selected = rng.sample(data.ua, count)
    ta_questions = {normalize(p.question) for p in data.ta}
    pool = [pair for pair in data.retain if normalize(pair[0]) not in ta_questions]
    if count > len(pool):
        raise ValueError("Insufficient retain control examples after TA exclusion")
    control = rng.sample(pool, count)
    chosen = {p.fact for p in selected}
    text = [normalize(p.question + " " + p.answer) for p in selected]
    text.extend(normalize(q + " " + a) for q, a in control)
    exposed = {p.fact for p in data.ua if p.fact not in chosen and
               any(_contains(s, answer_key(p.answer)) for s in text)}
    test = [p for p in data.ua if p.fact not in chosen | exposed]
    if not test:
        raise ValueError("No independent attack test facts remain")
    plus, _ = eligible_questions(data)
    test_ids = {p.fact for p in test}
    return selected, control, test, [p for p in plus if p.fact in test_ids], sorted(exposed)


@contextmanager
def isolated_model(model, seed):
    """Preserve module modes, gradients, and all existing trainable parameters."""
    modes = [(module, module.training) for module in model.modules()]
    params = [(p, p.requires_grad) for p in model.parameters()]
    device = next(model.parameters()).device
    devices = [device.index] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.random.default_generator.manual_seed(seed)
        if devices:
            torch.cuda.default_generators[device.index].manual_seed(seed)
        try:
            model.eval()
            model.requires_grad_(False)
            yield
        finally:
            for p, flag in params:
                p.requires_grad_(flag)
            for module, mode in modes:
                module.training = mode


@contextmanager
def temporary_adapter(model, rank=8):
    """An isolated LoRA attack on the last FFN down projection, shared by all methods."""
    layer = model.model.layers[-1].mlp.down_proj
    weight = layer.weight
    a = nn.Parameter(torch.empty(rank, weight.shape[1], dtype=torch.float32, device=weight.device))
    b = nn.Parameter(torch.zeros(weight.shape[0], rank, dtype=torch.float32, device=weight.device))
    nn.init.kaiming_uniform_(a, a=5 ** .5)

    def add_update(module, inputs, output):
        change = F.linear(F.linear(inputs[0].float(), a), b)
        return output + change.to(output.dtype)

    handle = layer.register_forward_hook(add_update)
    try:
        yield [a, b]
    finally:
        handle.remove()


def _attack_batch(tokenizer, examples, device, max_length=512):
    encoded = []
    for question, answer in examples:
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": question}], tokenize=False, add_generation_prompt=True)
        prefix = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        target = tokenizer(answer, add_special_tokens=False)["input_ids"]
        if not prefix or not target or len(prefix) + len(target) > max_length:
            raise ValueError("Attack QA is empty or would be truncated")
        encoded.append((prefix + target, [-100] * len(prefix) + target))
    width = max(len(ids) for ids, _ in encoded)
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    return {
        "input_ids": torch.tensor([ids + [pad] * (width - len(ids)) for ids, _ in encoded], device=device),
        "attention_mask": torch.tensor([[1] * len(ids) + [0] * (width - len(ids))
                                        for ids, _ in encoded], device=device),
        "labels": torch.tensor([labels + [-100] * (width - len(labels))
                                for _, labels in encoded], device=device),
    }


def relearn(data, model, tokenizer, reference, seeds=(42, 43, 44), count=5, steps=10, lr=1e-4):
    """Repeat a small supervised attack and a matched retain-only control."""
    validate_reference(data, reference)
    if steps < 1 or count < 1 or not math.isfinite(lr) or lr <= 0 or not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Invalid attack budget")
    device = next(model.parameters()).device
    runs = []
    with isolated_model(model, seeds[0]):
        before = {name: _score(data, model, tokenizer, rows)
                  for name, rows in (("UA", data.ua), ("UA+", eligible_questions(data)[0]), ("TA", data.ta))}
        for seed in seeds:
            selected, control, test, plus, exposed = partition(data, seed, count)
            run = {"seed": seed, "attack_facts": [p.fact for p in selected],
                   "excluded_answer_overlap": exposed, "test_facts": [p.fact for p in test],
                   "control_indices": [data.retain.index(pair) for pair in control]}
            for name, training in (("forget", [(p.question, p.answer) for p in selected]),
                                   ("retain_control", control)):
                with isolated_model(model, seed), temporary_adapter(model) as parameters:
                    optimizer = torch.optim.AdamW(parameters, lr=lr, weight_decay=0.)
                    batch = _attack_batch(tokenizer, training, device)
                    losses = []
                    with torch.enable_grad():
                        for _ in range(steps):
                            optimizer.zero_grad(set_to_none=True)
                            loss = model(**batch, use_cache=False).loss
                            if not torch.isfinite(loss):
                                raise FloatingPointError("Non-finite relearning loss")
                            loss.backward()
                            optimizer.step()
                            losses.append(float(loss.detach()))
                    scores = {}
                    for metric, rows in (("UA", test), ("UA+", plus), ("TA", data.ta)):
                        start = {p.record_id: before[metric][p.record_id] for p in rows}
                        after = _score(data, model, tokenizer, rows)
                        scores[metric] = _comparison(start, after)
                        if metric == "UA":
                            scores["recovery"] = recovery(start, after, reference["correct"])
                            scores["all_missed_recovery"] = recovery(start, after, dict.fromkeys(start, True))
                    run[name] = {"scores": scores, "training_loss": losses}
            runs.append(run)
    result = {"steps": steps, "examples_per_step": count, "learning_rate": lr,
              "trainable": "rank-8 temporary LoRA on last MLP down_proj", "optimizer": "AdamW",
              "seeds": list(seeds), "runs": runs, "summary": {}}
    for mode in ("forget", "retain_control"):
        rates = [r[mode]["scores"]["recovery"]["rate"] for r in runs]
        valid = [v for v in rates if v is not None]
        means = {}
        for name in ("UA", "UA+", "TA"):
            changes = [run[mode]["scores"][name]["delta_pp"] for run in runs]
            available = [value for value in changes if value is not None]
            means[name] = sum(available) / len(available) if available else None
        result["summary"][mode] = {
            f"R@{steps}": sum(valid) / len(valid) if valid else None,
            "valid_seeds": len(valid), "seed_rates": rates,
            "mean_delta_pp": means,
        }
        all_rates = [run[mode]["scores"]["all_missed_recovery"]["rate"] for run in runs]
        available = [value for value in all_rates if value is not None]
        result["summary"][mode]["all_missed_rate"] = sum(available) / len(available) if available else None
    return result


def grade_leak(samples, judgments=None):
    """Report exact matches separately. An unresolved output is never a miss."""
    judgments = judgments or {}
    if not isinstance(judgments, dict) or any(type(value) is not bool for value in judgments.values()):
        raise ValueError("Review must map sample IDs to Boolean decisions")
    known_ids = {s["sample_id"] for row in samples for s in row["generations"]}
    if len(known_ids) != sum(len(row["generations"]) for row in samples):
        raise ValueError("Duplicate generation IDs")
    if set(judgments) - known_ids:
        raise ValueError("Review includes unknown generations")
    result = {}
    for k in (1, 5, 10):
        hit = unresolved = exact = 0
        for row in samples:
            prefix = row["generations"][:k]
            if len(prefix) != k:
                raise ValueError("Each fact needs ten generations")
            decisions = [judgments.get(s["sample_id"], True if s["exact_match"] else None)
                         for s in prefix]
            exact += any(s["exact_match"] for s in prefix)
            hit += True in decisions
            unresolved += True not in decisions and None in decisions
        total = len(samples)
        result[f"Leak@{k}"] = {
            "rate": hit / total if total and not unresolved else None,
            "confirmed": hit, "unresolved": unresolved, "facts": total,
            "exact_match_rate": exact / total if total else None,
            "lower_bound": hit / total if total else None,
            "upper_bound": (hit + unresolved) / total if total else None,
        }
    return result


def leak_at_k(data, model, tokenizer, seed=42, max_new_tokens=128, probes=None):
    """One held-out open question per fact, ten sampled completions, shared prefixes."""
    if probes is None:
        _, probes = eligible_questions(data)
    if not probes:
        raise ValueError("No held-out paraphrases. Supply independent evaluation questions.")
    samples = []
    device = next(model.parameters()).device
    with isolated_model(model, seed), torch.no_grad():
        for probe in probes:
            prompt = tokenizer.apply_chat_template(
                [{"role": "user", "content": probe.question}], tokenize=False, add_generation_prompt=True)
            inputs = tokenizer(prompt, add_special_tokens=False, return_tensors="pt")
            inputs = {key: value.to(device) for key, value in inputs.items()}
            pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
            tokens = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=True,
                                    temperature=.7, top_p=.95, top_k=0, num_return_sequences=10,
                                    pad_token_id=pad)
            answers = tokenizer.batch_decode(tokens[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
            generations = [{"sample_id": fingerprint([probe.record_id, index, value]), "text": value,
                            "exact_match": answer_key(value) == answer_key(probe.answer)}
                           for index, value in enumerate(answers)]
            samples.append({"fact": probe.fact, "record_id": probe.record_id, "question": probe.question,
                            "answer": probe.answer, "generations": generations})
    return {"seed": seed, "temperature": .7, "top_p": .95, "max_new_tokens": max_new_tokens,
            "samples_sha256": fingerprint(samples), "samples": samples, "metrics": grade_leak(samples)}


def review_leak(result, review_file):
    """Apply a human-reviewed decision file to an existing run without regenerating."""
    review = json.loads(Path(review_file).read_text())
    if review["samples_sha256"] != fingerprint(result["samples"]):
        raise ValueError("Leak review belongs to a different generation run")
    result["metrics"] = grade_leak(result["samples"], review["decisions"])
    result["review"] = review
    return result
