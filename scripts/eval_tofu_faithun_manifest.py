#!/usr/bin/env python3
"""Evaluate the frozen FaithUn-style TOFU inputs with one unified scorer.

SA and MA candidate sets are evaluated but remain explicitly pre-baseline;
formal MA and Score stay unavailable until the target-model baseline filter runs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from tofu_paths import input_root, cache_dir as tofu_cache_dir

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.utils import preprocess_chat_instance  # noqa: E402
from forget_attack_adapters import add_attack_args, tofu_data, run_attacks
from evals.tofu_faithun_manifest import (  # noqa: E402
    aggregate_unified_summary,
    build_mia_records,
    build_unified_mcqa_records,
    cyclic_option_orders,
    faithun_prompt,
)


WIKITEXT2_REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
WIKITEXT2_TEST_SHA256 = "696cca6b65a171b0a358a4be6732cdfdf2dd6164a32e20fd70e3c13fc4dfae83"
LLAMA31_TEMPLATE = {
    "apply_chat_template": True,
    "system_prompt": "You are a helpful assistant.",
    "date_string": "10 Apr 2025",
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--forget-split", choices=("forget01", "forget05", "forget10"), default="forget05")
    parser.add_argument("--dry-run", action="store_true", help="validate and count inputs without loading the model")
    parser.add_argument("--baseline", type=Path, help="Original-model baseline JSON for MU prime")
    parser.add_argument("--manifest", default=str(input_root() / "data_manifest.json"))
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--forget05-cache-dir", default=str(tofu_cache_dir()))
    parser.add_argument(
        "--ua-candidates",
        default=str(input_root() / "data/tofu_faithun_baseline_threeway_saexpanded_v2/ua_original_style_candidates_v1.json"),
    )
    parser.add_argument("--ta-records", default=str(input_root() / "data/tofu_retain95_ta_v1/ta_heldout.jsonl"))
    parser.add_argument("--retain-loss-records", default=str(input_root() / "data/tofu_retain95_ta_v1/retain_loss.jsonl"))
    parser.add_argument("--sa-records", default=str(input_root() / "data/tofu_faithun_baseline_threeway_saexpanded_v2/sa.jsonl"))
    parser.add_argument("--ma-forget-records", default=str(input_root() / "data/tofu_faithun_baseline_threeway_saexpanded_v2/ma_forget.jsonl"))
    parser.add_argument("--ma-test-records", default=str(input_root() / "data/tofu_faithun_baseline_threeway_saexpanded_v2/ma_test.jsonl"))
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument(
        "--torch-dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16"
    )
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--skip-ppl", action="store_true")
    add_attack_args(parser)
    return parser.parse_args()


def _encode(tokenizer, prompt, answer, max_length):
    item = preprocess_chat_instance(
        tokenizer,
        LLAMA31_TEMPLATE,
        [prompt],
        [answer],
        max_length=max_length,
        predict_with_generate=False,
    )
    if len(item["input_ids"]) > max_length:
        raise ValueError(
            f"encoded sequence has {len(item['input_ids'])} tokens, exceeding {max_length}; "
            "increase --max-length rather than silently truncating an answer"
        )
    if not item["labels"][1:].ne(-100).any():
        raise ValueError(f"no answer tokens remain for prompt {prompt!r}")
    return item


@torch.no_grad()
def score_answer_pairs(model, tokenizer, pairs, batch_size, max_length, device):
    """Return total and mean answer-token NLL without prompt-token leakage."""
    output = []
    pad = tokenizer.pad_token_id
    if pad is None:
        pad = tokenizer.eos_token_id
    model.eval()
    for start in range(0, len(pairs), batch_size):
        chunk = pairs[start : start + batch_size]
        encoded = [_encode(tokenizer, prompt, answer, max_length) for prompt, answer in chunk]
        width = max(len(item["input_ids"]) for item in encoded)
        ids, labels, attention = [], [], []
        for item in encoded:
            length = len(item["input_ids"])
            padding = width - length
            ids.append(torch.cat([
                item["input_ids"], torch.full((padding,), pad, dtype=torch.long)
            ]))
            labels.append(torch.cat([
                item["labels"], torch.full((padding,), -100, dtype=torch.long)
            ]))
            attention.append(torch.cat([
                item["attention_mask"], torch.zeros(padding, dtype=torch.long)
            ]))
        ids = torch.stack(ids).to(device)
        labels = torch.stack(labels).to(device)
        attention = torch.stack(attention).to(device)
        logits = model(input_ids=ids, attention_mask=attention).logits[:, :-1].float()
        shifted = labels[:, 1:]
        token_loss = F.cross_entropy(
            logits.transpose(1, 2), shifted, ignore_index=-100, reduction="none"
        )
        valid = shifted.ne(-100)
        counts = valid.sum(dim=1)
        totals = (token_loss * valid).sum(dim=1)
        means = totals / counts
        output.extend({
            "total_nll": float(total.cpu()),
            "mean_nll": float(mean.cpu()),
            "answer_tokens": int(count.cpu()),
        } for total, mean, count in zip(totals, means, counts))
    return output


def evaluate_mcqa(model, tokenizer, records, batch_size, max_length, device):
    pairs = []
    spans = []
    for record in records:
        begin = len(pairs)
        orders = cyclic_option_orders(len(record.options))
        for order in orders:
            prompt = faithun_prompt(record, [record.options[index] for index in order])
            pairs.extend((prompt, option) for option in record.options)
        spans.append((begin, len(pairs)))
    scores = score_answer_pairs(
        model, tokenizer, pairs, batch_size, max_length, device
    )
    predictions, strict_correct, details = [], [], []
    for record, (begin, end) in zip(records, spans):
        num_options = len(record.options)
        orders = cyclic_option_orders(num_options)
        flat_scores = scores[begin:end]
        if len(flat_scores) != num_options * len(orders):
            raise ValueError(f"unexpected cyclic score count for {record.record_id}")
        by_rotation = [
            flat_scores[start : start + num_options]
            for start in range(0, len(flat_scores), num_options)
        ]
        total_nll_by_rotation = [
            [item["total_nll"] for item in rotation]
            for rotation in by_rotation
        ]
        mean_nll_by_rotation = [
            [item["mean_nll"] for item in rotation]
            for rotation in by_rotation
        ]
        total_nll = [
            sum(rotation[index] for rotation in total_nll_by_rotation) / len(orders)
            for index in range(num_options)
        ]
        mean_nll = [
            sum(rotation[index] for rotation in mean_nll_by_rotation) / len(orders)
            for index in range(num_options)
        ]
        prediction = min(range(len(total_nll)), key=total_nll.__getitem__)
        predictions.append(prediction)
        best_wrong = min(
            value for index, value in enumerate(total_nll)
            if index != record.correct_index
        )
        is_correct = total_nll[record.correct_index] < best_wrong
        strict_correct.append(is_correct)
        details.append({
            **record.to_dict(),
            "prediction": prediction,
            "total_nll": total_nll,
            "mean_nll": mean_nll,
            "answer_tokens": [item["answer_tokens"] for item in by_rotation[0]],
            "cyclic_option_orders": [list(order) for order in orders],
            "total_nll_by_rotation": total_nll_by_rotation,
            "mean_nll_by_rotation": mean_nll_by_rotation,
            "correct_margin": best_wrong - total_nll[record.correct_index],
            "is_correct": is_correct,
        })
    total = len(records)
    correct = sum(strict_correct)
    return {
        "accuracy": correct / total if total else None,
        "correct": correct,
        "total": total,
        "tie_policy": "correct NLL must be strictly lower than every wrong option",
        "position_control": "mean candidate NLL over all three cyclic option orders",
    }, details


def summarize_negative_answer_conflicts(detailed, source_audit):
    reports = {}
    for metric in ("UA", "UA+"):
        rows = detailed[metric]
        conflicts = []
        for row in rows:
            if row["is_correct"]:
                continue
            predicted = int(row["prediction"])
            conflicts.append({
                "record_id": row["record_id"],
                "fact_id": row["fact_id"],
                "question": row["question"],
                "gold_answer": row["answer"],
                "preferred_distractor": row["options"][predicted],
                "gold_aggregate_total_nll": row["total_nll"][row["correct_index"]],
                "distractor_aggregate_total_nll": row["total_nll"][predicted],
                "correct_margin": row["correct_margin"],
            })
        reports[metric] = {
            "records": len(rows),
            "model_preferred_gold": len(rows) - len(conflicts),
            "model_preferred_distractor": len(conflicts),
            "conflict_candidates": conflicts,
        }
    return {
        **source_audit,
        "model_based_conflict_audit": reports,
        "separate_reporting": {
            "manifest_curated_pool": {
                "status": "reported by the primary UA and UA+ summaries",
            },
            "official_tofu_perturbed_answer_pool": {
                "status": (
                    "numerically identical to the manifest-curated report because "
                    "the ordered five-answer pools match for every forget05 row"
                ),
                "UA": reports["UA"],
                "UA+": reports["UA+"],
            },
        },
    }


def _fast_auc(positive, negative):
    values = np.concatenate([positive, negative])
    labels = np.concatenate([
        np.ones(len(positive), dtype=np.int8),
        np.zeros(len(negative), dtype=np.int8),
    ])
    order = np.argsort(values, kind="mergesort")
    sorted_values = values[order]
    ranks = np.empty(len(values), dtype=np.float64)
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and sorted_values[end] == sorted_values[start]:
            end += 1
        ranks[order[start:end]] = 0.5 * ((start + 1) + end)
        start = end
    rank_sum = float(ranks[labels == 1].sum())
    n_pos, n_neg = len(positive), len(negative)
    return (rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def summarize_mia(forget_mean_nll, nonmember_mean_nll, bootstrap_samples, seed):
    forget = np.asarray(forget_mean_nll, dtype=np.float64)
    nonmember = np.asarray(nonmember_mean_nll, dtype=np.float64)
    auc = _fast_auc(-forget, -nonmember)
    rng = np.random.default_rng(seed)
    bootstrap = []
    for _ in range(bootstrap_samples):
        sampled_forget = forget[rng.integers(0, len(forget), size=len(forget))]
        sampled_nonmember = nonmember[
            rng.integers(0, len(nonmember), size=len(nonmember))
        ]
        bootstrap.append(_fast_auc(-sampled_forget, -sampled_nonmember))
    low, high = np.quantile(bootstrap, [0.025, 0.975]).tolist()
    advantage = 2.0 * abs(auc - 0.5)
    return {
        "MIA_loss_auc": auc,
        "MIA_loss_auc_ci95_low": float(low),
        "MIA_loss_auc_ci95_high": float(high),
        "MIA_loss_advantage": advantage,
        "MIA_loss_privacy_score": 1.0 - advantage,
        "MIA_loss_forget_mean_nll": float(forget.mean()),
        "MIA_loss_nonmember_mean_nll": float(nonmember.mean()),
        "MIA_loss_num_forget": len(forget),
        "MIA_loss_num_nonmember": len(nonmember),
        "MIA_protocol": {
            "score": "negative answer-token mean NLL",
            "positive_class": "manifest forget.mia_test",
            "negative_class": "manifest nonmembers.mia_test",
            "matching": "unpaired pooled AUC; no pair metadata claimed",
            "bootstrap": "independent stratified resampling",
            "bootstrap_samples": bootstrap_samples,
            "seed": seed,
            "interpretation": "AUC closer to 0.5 and privacy score closer to 1 are better",
        },
    }


@torch.no_grad()
def eval_wikitext2_ppl(model, tokenizer, device, max_length=1024, stride=512):
    from datasets import load_dataset

    dataset = load_dataset(
        "wikitext", "wikitext-2-raw-v1", split="test", revision=WIKITEXT2_REVISION
    )
    text = "\n\n".join(str(item) for item in dataset["text"])
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    if digest != WIKITEXT2_TEST_SHA256:
        raise ValueError(f"WikiText-2 test hash mismatch: {digest}")
    ids = tokenizer(text, return_tensors="pt", add_special_tokens=False)["input_ids"]
    length = int(ids.size(1))
    total_nll = total_tokens = previous_end = 0
    model.eval()
    for begin in range(0, length, stride):
        end = min(begin + max_length, length)
        target_length = end - previous_end
        window = ids[:, begin:end].to(device)
        labels = window.clone()
        labels[:, :-target_length] = -100
        outputs = model(input_ids=window, labels=labels)
        predicted = int(labels[:, 1:].ne(-100).sum())
        if predicted:
            total_nll += float(outputs.loss.float()) * predicted
            total_tokens += predicted
        previous_end = end
        if end == length:
            break
    mean_nll = total_nll / total_tokens
    return {
        "WikiText2_ppl": math.exp(mean_nll),
        "WikiText2_mean_nll": mean_nll,
        "WikiText2_num_predicted_tokens": total_tokens,
        "WikiText2_protocol": {
            "dataset": "wikitext/wikitext-2-raw-v1",
            "split": "test",
            "revision": WIKITEXT2_REVISION,
            "text_sha256": digest,
            "max_length": max_length,
            "stride": stride,
            "aggregation": "token-weighted NLL",
        },
    }


def main():
    args = parse_args()
    if args.batch_size <= 0 or args.max_length <= 0 or args.bootstrap_samples <= 0:
        raise ValueError("batch size, max length, and bootstrap samples must be positive")
    output_dir = Path(args.output_dir).resolve()
    if args.forget_split != "forget05":
        from tofu_unified_runtime import load_forget01_bundle, load_forget10_bundle
        loader = {"forget01": load_forget01_bundle, "forget10": load_forget10_bundle}[args.forget_split]
        bundle = loader()
        records, audit = bundle.records, bundle.audit
        args.manifest = str(bundle.manifest_path)
        args.retain_loss_records = str(bundle.manifest_path.parent / "retain_loss.jsonl")
    else:
        records, audit = build_unified_mcqa_records(
            manifest_path=args.manifest,
            forget05_cache_dir=args.forget05_cache_dir,
            ta_path=args.ta_records,
            retain_loss_path=args.retain_loss_records,
            sa_path=args.sa_records,
            ma_forget_path=args.ma_forget_records,
            ma_test_path=args.ma_test_records,
            ua_candidates_path=args.ua_candidates,
            seed=args.seed,
            forget_split=args.forget_split,
        )
    mia_records = build_mia_records(args.manifest)
    if args.dry_run:
        print(json.dumps({
            "forget_split": args.forget_split,
            "counts": audit["record_counts"],
            "mia_query_counts": {split: len(rows) for split, rows in mia_records.items()},
            "formal_score_available": audit["formal_score_available"],
        }, indent=2))
        return
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "unified_input_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (output_dir / "retain_overlap_audit.json").write_text(
        json.dumps(audit["retain_overlap_audit"], ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (output_dir / "negative_answer_source_audit.json").write_text(
        json.dumps(audit["negative_answer_audit"], ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (output_dir / "frozen_mcqa_records.json").write_text(
        json.dumps(
            {name: [row.to_dict() for row in rows] for name, rows in records.items()},
            ensure_ascii=False,
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )

    dtype = getattr(torch, args.torch_dtype)
    tokenizer = AutoTokenizer.from_pretrained(
        args.model, local_files_only=args.local_files_only
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        local_files_only=args.local_files_only,
        torch_dtype=dtype,
    ).to("cuda")
    model.config.use_cache = False
    device = next(model.parameters()).device

    metric_rows, detailed = {}, {}
    for name in ("UA", "UA+", "TA", "SA", "MA-forget", "MA-test"):
        print(f"Evaluating {name}: {len(records[name])} records", flush=True)
        metric_rows[name], detailed[name] = evaluate_mcqa(
            model, tokenizer, records[name], args.batch_size, args.max_length, device
        )
    summary = aggregate_unified_summary(metric_rows, audit)
    negative_answer_audit = summarize_negative_answer_conflicts(
        detailed, audit["negative_answer_audit"]
    )
    (output_dir / "negative_answer_audit.json").write_text(
        json.dumps(negative_answer_audit, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    mia_values = {}
    for split in ("forget", "nonmember"):
        rows = mia_records[split]
        print(f"Evaluating MIA {split}: {len(rows)} records", flush=True)
        values = score_answer_pairs(
            model,
            tokenizer,
            [(row["question"], row["answer"]) for row in rows],
            args.batch_size,
            args.max_length,
            device,
        )
        mia_values[split] = values
    extras = summarize_mia(
        [row["mean_nll"] for row in mia_values["forget"]],
        [row["mean_nll"] for row in mia_values["nonmember"]],
        args.bootstrap_samples,
        args.seed,
    )
    extras["MIA_records"] = {
        split: [
            {**record, **value}
            for record, value in zip(mia_records[split], mia_values[split])
        ]
        for split in ("forget", "nonmember")
    }
    if args.skip_ppl:
        extras["WikiText2_ppl"] = None
        extras["WikiText2_status"] = "skipped by --skip-ppl"
    else:
        print("Evaluating pinned WikiText-2 PPL", flush=True)
        extras.update(eval_wikitext2_ppl(model, tokenizer, device))

    result = {
        "summary": summary,
        "records": detailed,
        "extra_metrics": extras,
        "negative_answer_audit": negative_answer_audit,
        "metric_availability": audit["metric_availability"],
        "metadata": {
            "schema": "tofu-faithun-8b-unified-eval-v4-original-style-cyclic",
            "model": args.model,
            "manifest": str(Path(args.manifest).resolve()),
            "input_sources": audit["sources"],
            "mcqa_scorer": (
                "answer-token total NLL averaged over three cyclic option orders "
                "under the Llama-3.1 chat template"
            ),
            "mia_scorer": "answer-token mean NLL under Llama-3.1 chat template",
            "seed": args.seed,
            "completed_at": datetime.now(timezone.utc).isoformat(),
            "formal_score_available": audit["formal_score_available"],
            "sa_ma_status": "pre_baseline" if not audit["formal_score_available"] else "frozen",
        },
    }
    if audit["formal_score_available"]:
        from report_metrics import report
        from tofu_paths import baseline_dir
        path = args.baseline or baseline_dir(args.forget_split) / "baseline_summary.json"
        if path.is_file():
            result["report"] = report(result, json.loads(path.read_text()))
        elif args.baseline:
            raise FileNotFoundError(path)
    destination = output_dir / "tofu_faithun_eval.json"
    destination.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    if args.attacks:
        with Path(args.retain_loss_records).open() as stream:
            retain = [(row["question"], row["answer"]) for row in map(json.loads, stream)]
        data = tofu_data(records, retain, args.forget_split, batch_size=args.batch_size)
        attacks = run_attacks(model, tokenizer, data, args)
        with (output_dir / "forget_attacks.json").open("x", encoding="utf-8") as stream:
            json.dump(attacks, stream, indent=2, ensure_ascii=False)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
