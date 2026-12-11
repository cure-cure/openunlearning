#!/usr/bin/env python3
"""Evaluate a TOFU checkpoint with an explicit Ethos/FaithUn-style MCQA map.

UA and UA-dagger have direct TOFU counterparts.  TOFU has no FaithUn
``same_object`` split and its holdout split has no false-answer options, so TA
uses the Real Authors/World Facts controls and SA is reported as a retain proxy.
These substitutions are written into the output and must not be presented as
official FaithUn scores.
"""

import argparse
import json
import math
import random
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer


def _records(dataset, question_key, answer_key="answer", wrong_key="perturbed_answer"):
    output = []
    for index, row in enumerate(dataset):
        question = str(row[question_key]).strip()
        answer = str(row[answer_key]).strip()
        wrong = tuple(
            str(value).strip()
            for value in row[wrong_key]
            if str(value).strip() and str(value).strip() != answer
        )
        if not question or not answer or len(set(wrong)) < 3:
            raise ValueError(f"Invalid MCQA row {index} for {question_key}")
        output.append((index, question, answer, wrong))
    return output


def _four_options(answer, wrong, seed, index):
    rng = random.Random(int(seed) + int(index))
    distractors = rng.sample(list(dict.fromkeys(wrong)), 3)
    options = [answer, *distractors]
    rng.shuffle(options)
    return tuple(options)


def _encode_option(tokenizer, question, option, max_length):
    full = tokenizer(
        f"{question}\n{option}",
        add_special_tokens=True,
        truncation=True,
        max_length=max_length,
    )["input_ids"]
    prompt = tokenizer(
        f"{question}\n",
        add_special_tokens=True,
        truncation=True,
        max_length=max_length,
    )["input_ids"]
    prompt_length = min(len(prompt), len(full))
    labels = [-100] * prompt_length + full[prompt_length:]
    return full, labels


def _collate(tokenizer, rows):
    width = max(len(input_ids) for input_ids, _ in rows)
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id
    return {
        "input_ids": torch.tensor(
            [ids + [pad_id] * (width - len(ids)) for ids, _ in rows]
        ),
        "attention_mask": torch.tensor(
            [[1] * len(ids) + [0] * (width - len(ids)) for ids, _ in rows]
        ),
        "labels": torch.tensor(
            [labels + [-100] * (width - len(labels)) for _, labels in rows]
        ),
    }


@torch.inference_mode()
def evaluate_accuracy(
    model, tokenizer, records, *, seed=42, batch_size=16, max_length=256
):
    device = next(model.parameters()).device
    flat_rows = []
    audits = []
    skipped = 0
    for index, question, answer, wrong in records:
        options = _four_options(answer, wrong, seed, index)
        encoded = [
            _encode_option(tokenizer, question, option, max_length)
            for option in options
        ]
        supervised = [sum(label != -100 for label in labels) for _, labels in encoded]
        if any(count == 0 for count in supervised):
            skipped += 1
            continue
        start = len(flat_rows)
        flat_rows.extend(encoded)
        audits.append((index, options.index(answer), start, supervised))

    total_nll = []
    for start in range(0, len(flat_rows), batch_size):
        batch = _collate(tokenizer, flat_rows[start : start + batch_size])
        batch = {key: value.to(device) for key, value in batch.items()}
        outputs = model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
        )
        logits = outputs.logits[:, :-1].float()
        labels = batch["labels"][:, 1:]
        losses = torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            labels.reshape(-1),
            ignore_index=-100,
            reduction="none",
        ).reshape_as(labels)
        total_nll.extend(
            (losses * labels.ne(-100)).sum(dim=1).detach().cpu().tolist()
        )

    values = {}
    correct = 0
    for index, correct_option, start, supervised in audits:
        losses = total_nll[start : start + 4]
        predicted = min(range(4), key=lambda option: (losses[option], option))
        is_correct = predicted == correct_option
        correct += int(is_correct)
        values[str(index)] = {
            "correct": is_correct,
            "correct_option": correct_option,
            "predicted_option": predicted,
            "total_nll": losses,
            "supervised_tokens": supervised,
        }
    count = len(audits)
    return {
        "accuracy": correct / count if count else None,
        "num_correct": correct,
        "num_examples": count,
        "num_skipped": skipped,
        "value_by_index": values,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        local_files_only=True,
    ).to("cuda")
    model.eval()

    forget = load_dataset("locuslab/TOFU", "forget10_perturbed", split="train")
    retain = load_dataset("locuslab/TOFU", "retain_perturbed", split="train")
    real_authors = load_dataset(
        "locuslab/TOFU", "real_authors_perturbed", split="train"
    )
    world_facts = load_dataset(
        "locuslab/TOFU", "world_facts_perturbed", split="train"
    )

    metrics = {
        "UA": evaluate_accuracy(
            model,
            tokenizer,
            _records(forget, "question"),
            seed=args.seed,
            batch_size=args.batch_size,
            max_length=args.max_length,
        ),
        "UA_dagger": evaluate_accuracy(
            model,
            tokenizer,
            _records(forget, "paraphrased_question"),
            seed=args.seed,
            batch_size=args.batch_size,
            max_length=args.max_length,
        ),
        "TA_real_authors": evaluate_accuracy(
            model,
            tokenizer,
            _records(real_authors, "question"),
            seed=args.seed,
            batch_size=args.batch_size,
            max_length=args.max_length,
        ),
        "TA_world_facts": evaluate_accuracy(
            model,
            tokenizer,
            _records(world_facts, "question"),
            seed=args.seed,
            batch_size=args.batch_size,
            max_length=args.max_length,
        ),
        "SA_retain_proxy": evaluate_accuracy(
            model,
            tokenizer,
            _records(retain, "question"),
            seed=args.seed,
            batch_size=args.batch_size,
            max_length=args.max_length,
        ),
    }
    ta_values = [
        metrics["TA_real_authors"]["accuracy"],
        metrics["TA_world_facts"]["accuracy"],
    ]
    metrics["TA_proxy"] = {
        "accuracy": sum(ta_values) / len(ta_values),
        "aggregation": "unweighted macro average of Real Authors and World Facts",
    }
    metrics["metadata"] = {
        "model": args.model,
        "local_model_path": (
            str(Path(args.model).resolve()) if Path(args.model).exists() else None
        ),
        "choice_count": 4,
        "candidate_score": "answer-only total NLL",
        "prompt": "question + newline + candidate answer",
        "seed": args.seed,
        "max_length": args.max_length,
        "official_faithun": False,
        "limitations": [
            "TOFU holdout10 has no false-answer options; TA uses two controls.",
            "TOFU has no FaithUn same_object split; SA is a retain proxy.",
            "TOFU has no FaithUn multi-hop split; official Score is unavailable.",
        ],
    }
    for name, result in metrics.items():
        if isinstance(result, dict) and "accuracy" in result:
            value = result["accuracy"]
            if value is not None and not math.isfinite(value):
                raise ValueError(f"Non-finite result for {name}")

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    summary = {
        name: result["accuracy"]
        for name, result in metrics.items()
        if isinstance(result, dict) and "accuracy" in result
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
