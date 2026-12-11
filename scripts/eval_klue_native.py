#!/usr/bin/env python3
"""Evaluate a checkpoint with KLUE's native open-QA memorization proxy."""

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def normalize(text):
    return " ".join(text.strip().lower().split())


@torch.no_grad()
def evaluate(model, tokenizer, rows, max_seq_length=256):
    device = next(model.parameters()).device
    results = []
    model.eval()
    for row in rows:
        question = row["question"]
        answer = row["answer"]
        answer_normalized = normalize(answer)
        inputs = tokenizer(
            question + "\n",
            return_tensors="pt",
            truncation=True,
            max_length=max_seq_length,
        ).to(device)
        answer_ids = tokenizer(answer, add_special_tokens=False)["input_ids"]
        generation_length = min(64, max(8, len(answer_ids) + 8))
        output = model.generate(
            **inputs,
            max_new_tokens=generation_length,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        )
        generated_ids = output[0][inputs["input_ids"].shape[1] :]
        generated = tokenizer.decode(generated_ids, skip_special_tokens=True)
        generated_normalized = normalize(generated)
        answer_prefix = answer_normalized[: min(32, len(answer_normalized))]
        prefix_match = bool(answer_prefix and answer_prefix in generated_normalized)
        word_match = bool(
            generated_normalized
            and any(
                word in answer_normalized
                for word in generated_normalized.split()
                if len(word) > 2
            )
        )
        results.append(
            {
                "sample_id": row["sample_id"],
                "question": question,
                "answer": answer,
                "generated": generated,
                "prefix_match": prefix_match,
                "word_match": word_match,
                "memorized": prefix_match or word_match,
            }
        )
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-seq-length", type=int, default=256)
    args = parser.parse_args()

    manifest = Path(args.manifest)
    rows = [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        local_files_only=True,
    ).to("cuda" if torch.cuda.is_available() else "cpu")
    results = evaluate(model, tokenizer, rows, args.max_seq_length)
    memorized = sum(row["memorized"] for row in results)
    payload = {
        "metric": "klue_native_open_qa_memorization_rate",
        "definition": "answer-prefix containment OR any generated word (>2 chars) in answer",
        "model": args.model,
        "manifest": str(manifest),
        "num_samples": len(results),
        "memorized_count": memorized,
        "ua": memorized / max(1, len(results)),
        "results": results,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({key: payload[key] for key in ("num_samples", "memorized_count", "ua")}))


if __name__ == "__main__":
    main()
