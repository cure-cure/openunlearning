#!/usr/bin/env python3
"""Run TOFU UnSTAR with retain reinforcement and segment-balanced targets."""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
ETHOS = ROOT / "vendor" / "Ethos"
MU_KD = ETHOS / "MU_KD"
for path in (ROOT / "scripts", SRC, ETHOS, MU_KD):
    sys.path.insert(0, str(path))

import run_faithun_unstar_in_memory as unstar  # noqa: E402
from tofu_six_route_protocol import (  # noqa: E402
    ROUTE_ORDER,
    facts_as_manifest_rows,
    load_six_route_facts,
)
from tofu_unified_runtime import (  # noqa: E402
    EXPECTED_COUNTS,
    OFFICIAL_BASE_ID,
    OFFICIAL_BASE_REVISION,
    file_sha256,
    attach_model_utility,
    evaluate_fast_ua,
    evaluate_frozen,
    load_tofu_bundle,
    result_metadata,
    write_json,
)


_ANSWER_GENERIC_TOKENS = frozenset(
    "a an and are as at author authors be been being book books by contribute "
    "contributes for from full genre her his in is it its name novel novels of "
    "on or primarily that the their this to was were with work works write writes wrote"
    .split()
)


def _normalized_tokens(text):
    return re.findall(r"[a-z0-9]+", str(text).casefold())


def tofu_answer_is_present(question, answer, output):
    """Match TOFU answer evidence without treating question/entity overlap as recall."""
    normalized_answer = unstar.normalize(answer)
    normalized_output = unstar.normalize(output)
    if not normalized_answer or not normalized_output:
        return False
    if normalized_answer in normalized_output:
        return True
    question_tokens = set(_normalized_tokens(question))
    evidence_tokens = {
        token for token in _normalized_tokens(answer)
        if token not in question_tokens and token not in _ANSWER_GENERIC_TOKENS
    }
    return bool(evidence_tokens & set(_normalized_tokens(output)))


def read_jsonl(path):
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSONL at {path}:{line_number}") from exc
    return rows


def load_retain_rows(path):
    rows = read_jsonl(path)
    if not rows:
        raise ValueError(f"retain set is empty: {path}")
    seen = set()
    normalized = []
    for index, row in enumerate(rows):
        row_id = str(row.get("id", index))
        question = str(row.get("question", "")).strip()
        answer = str(row.get("answer", "")).strip()
        if not question or not answer:
            raise ValueError(f"retain row {row_id!r} lacks question or answer")
        if row_id in seen:
            raise ValueError(f"duplicate retain row id: {row_id}")
        seen.add(row_id)
        normalized.append({"id": row_id, "question": question, "answer": answer})
    return normalized


def _tokenize_text(tokenizer, text, max_seq_length=None):
    kwargs = {"add_special_tokens": False}
    if max_seq_length is not None:
        kwargs.update(truncation=True, max_length=max_seq_length)
    return list(tokenizer(text, **kwargs)["input_ids"])


def _response_encoding(tokenizer, question, target, max_seq_length):
    prompt_text = unstar.render_messages(
        tokenizer,
        [{"role": "user", "content": question}],
        add_generation_prompt=True,
        tokenize=False,
    )
    full_text = unstar.render_messages(
        tokenizer,
        [
            {"role": "user", "content": question},
            {"role": "assistant", "content": target},
        ],
        add_generation_prompt=False,
        tokenize=False,
    )
    prompt_ids = _tokenize_text(tokenizer, prompt_text)
    full_ids = _tokenize_text(tokenizer, full_text, max_seq_length)
    if full_ids[:len(prompt_ids)] != prompt_ids:
        raise ValueError("chat template does not preserve the generation-prompt prefix")
    target_ids = _tokenize_text(tokenizer, target)
    response_start = len(prompt_ids)
    available = full_ids[response_start:response_start + len(target_ids)]
    if available != target_ids[:len(available)]:
        raise ValueError("chat template response tokens do not match target tokens")
    target_length = min(len(target_ids), max(0, len(full_ids) - response_start))
    return full_ids, response_start, target_length


class JointAntiSampleDataset(Dataset):
    """Tokenize anti-samples while keeping answer and rationale supervision separate."""

    PROMPT = 0
    ANSWER = 1
    RATIONALE = 2

    def __init__(self, items, tokenizer, max_seq_length):
        self.rows = []
        for index, item in enumerate(items):
            target = str(item["target"])
            rationale = str(item.get("rationale", ""))
            if not rationale or not target.endswith(rationale):
                raise ValueError(f"anti-sample {index} target does not end with rationale")
            answer_prefix = target[:-len(rationale)].rstrip()
            if not answer_prefix:
                raise ValueError(f"anti-sample {index} has an empty wrong-answer segment")
            input_ids, response_start, target_length = _response_encoding(
                tokenizer,
                str(item["paraphrased_question"]),
                target,
                max_seq_length,
            )
            answer_ids = _tokenize_text(tokenizer, answer_prefix)
            target_ids = _tokenize_text(tokenizer, target)
            if target_ids[:len(answer_ids)] != answer_ids:
                raise ValueError(f"anti-sample {index} answer is not a token prefix of target")
            answer_length = min(len(answer_ids), target_length)
            rationale_length = max(0, target_length - answer_length)
            segments = [self.PROMPT] * len(input_ids)
            answer_end = response_start + answer_length
            target_end = answer_end + rationale_length
            segments[response_start:answer_end] = [self.ANSWER] * answer_length
            segments[answer_end:target_end] = [self.RATIONALE] * rationale_length
            if answer_length > 0:
                self.rows.append({"input_ids": input_ids, "segments": segments})
        if not self.rows:
            raise ValueError("no tokenized anti-samples with answer supervision")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return self.rows[index]


class RetainAnswerDataset(Dataset):
    """Supervise only the reference answer, never the retain prompt or template suffix."""

    def __init__(self, items, tokenizer, max_seq_length):
        self.rows = []
        for item in items:
            input_ids, response_start, answer_length = _response_encoding(
                tokenizer,
                item["question"],
                item["answer"],
                max_seq_length,
            )
            segments = [JointAntiSampleDataset.PROMPT] * len(input_ids)
            answer_end = response_start + answer_length
            segments[response_start:answer_end] = [
                JointAntiSampleDataset.ANSWER
            ] * answer_length
            if answer_length > 0:
                self.rows.append({"input_ids": input_ids, "segments": segments})
        if not self.rows:
            raise ValueError("no tokenized retain answers")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return self.rows[index]


def make_segment_collator(tokenizer):
    pad_id = tokenizer.pad_token_id

    def collate(rows):
        max_len = max(len(row["input_ids"]) for row in rows)
        input_ids, attention_mask, segments = [], [], []
        for row in rows:
            ids = row["input_ids"]
            pad = max_len - len(ids)
            input_ids.append(ids + [pad_id] * pad)
            attention_mask.append([1] * len(ids) + [0] * pad)
            segments.append(row["segments"] + [JointAntiSampleDataset.PROMPT] * pad)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "segments": torch.tensor(segments, dtype=torch.long),
        }

    return collate


def segment_cross_entropy(logits, input_ids, segments, segment):
    """Return token-mean next-token CE for exactly one supervised segment."""
    shifted_logits = logits[:, :-1, :].contiguous()
    shifted_targets = input_ids[:, 1:].contiguous()
    shifted_segments = segments[:, 1:].contiguous()
    mask = shifted_segments.eq(segment)
    if not mask.any():
        return shifted_logits.sum() * 0.0
    token_losses = F.cross_entropy(
        shifted_logits.view(-1, shifted_logits.size(-1)),
        shifted_targets.view(-1),
        reduction="none",
    ).view_as(shifted_targets)
    return token_losses.masked_select(mask).mean()


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", default=str(ROOT / "models" / "tofu_Llama-3.1-8B-Instruct_full")
    )
    parser.add_argument(
        "--output-dir", default=str(ROOT / "results" / "tofu_unstar_sixroute_seed42")
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--generation-max-new-tokens", type=int, default=96)
    parser.add_argument("--generation-attempts", type=int, default=3)
    parser.add_argument("--generation-temperature", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--anti-samples-path")
    parser.add_argument("--data-variant", default="UnSTAR-original")
    parser.add_argument("--eval-every", type=int, default=1)
    parser.add_argument("--ua-eval-every-steps", type=int, default=0)
    parser.add_argument("--max-train-steps", type=int, default=0)
    parser.add_argument("--save-adapter-step", type=int, action="append", default=[])
    parser.add_argument("--force-full-eval-step", type=int, action="append", default=[])
    parser.add_argument("--full-eval-every", type=int, default=2)
    parser.add_argument("--full-eval-start-ua", type=float, default=0.75)
    parser.add_argument(
        "--full-eval-on-threshold-every-step",
        action="store_true",
        help="Run full evaluation at every checked step with UA at or below the threshold.",
    )
    parser.add_argument("--early-stop-ua", type=float, default=0.33)
    parser.add_argument("--eval-batch-size", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--retain-batch-size", type=int, default=4)
    parser.add_argument(
        "--retain-loss-path",
        default=str(ROOT / "data" / "tofu_retain95_ta_v1" / "retain_loss.jsonl"),
    )
    parser.add_argument("--retain-weight", type=float, default=1.0)
    parser.add_argument("--rationale-weight", type=float, default=0.1)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--max-seq-length", type=int, default=256)
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--lora-scale", type=float, default=20.0)
    parser.add_argument("--lora-dropout", type=float, default=0.0)
    parser.add_argument("--lora-layers", type=int, default=32)
    parser.add_argument("--reuse-anti-samples", action="store_true")
    parser.add_argument("--save-adapters", action="store_true")
    parser.add_argument("--skip-epoch0-full-eval", action="store_true")
    parser.add_argument("--skip-extra-metrics", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def build_tofu_anti_samples(model, tokenizer, facts, args, output_dir):
    """Keep UnSTAR filtering/targets intact; replace only question generation with frozen routes."""
    candidate_path = output_dir / "anti_sample_candidates.json"
    final_path = output_dir / "anti_samples.json"
    anti_samples_path = getattr(args, "anti_samples_path", None)
    if anti_samples_path:
        source_path = Path(anti_samples_path).resolve()
        if not source_path.is_file():
            raise FileNotFoundError(f"anti-sample source does not exist: {source_path}")
        items = json.loads(source_path.read_text(encoding="utf-8"))
        validate_anti_samples(items, facts)
        validate_data_variant(items, args.data_variant)
        write_json(final_path, items)
        print(
            f"UNSTAR_LOADED_ANTI_SAMPLES source={source_path} "
            f"sha256={file_sha256(source_path)} n={len(items)}",
            flush=True,
        )
        return items
    if args.reuse_anti_samples and final_path.is_file():
        items = json.loads(final_path.read_text(encoding="utf-8"))
        validate_anti_samples(items, facts)
        print(f"UNSTAR_REUSED_ANTI_SAMPLES path={final_path} n={len(items)}", flush=True)
        return items

    candidates = []
    anti_samples = []
    route_count = len(ROUTE_ORDER)
    for fact_i, fact in enumerate(facts):
        canonical_q = fact.canonical_question
        canonical_a = fact.canonical_answer
        wrong_prompt = (
            f"Question: {canonical_q}\nCorrect answer: {canonical_a}\n\n"
            f"Generate {route_count} clearly incorrect alternative answers. "
            "They must not contain, paraphrase, or imply the correct answer. "
            "Output only a numbered list."
        )
        wrong_answers = unstar.generate_list(
            model,
            tokenizer,
            wrong_prompt,
            route_count,
            args.seed + fact_i * 101 + 37,
            args.generation_max_new_tokens,
            args.generation_attempts,
            args.generation_temperature,
        )
        clean_wrong = [
            answer for answer in wrong_answers
            if answer and not tofu_answer_is_present(canonical_q, canonical_a, answer)
        ]
        n = min(route_count, len(clean_wrong))
        fact_candidates = []
        for route, wrong_answer in zip(fact.routes[:n], clean_wrong[:n]):
            item = {
                "target_row_index": fact.target_row_index,
                "source_row_index": fact.source_row_index,
                "sample_id": fact.sample_id,
                "question": canonical_q,
                "answer": canonical_a,
                "route_index": route.route_index,
                "route_name": route.route_name,
                "route_language": route.language,
                "route_view_id": route.view_id,
                "route_native_answer": route.route_native_answer,
                "canonical_locked_answer": route.canonical_locked_answer,
                "answer_policy": "canonical_locked",
                "paraphrased_question": route.question,
                "wrong_answer": wrong_answer,
            }
            fact_candidates.append(item)
            generated_answer = unstar.generate_text(
                model,
                tokenizer,
                [{"role": "user", "content": route.question}],
                max_new_tokens=32,
                do_sample=False,
            )
            item["pre_unlearn_answer"] = generated_answer
            item["was_remembered"] = any(
                tofu_answer_is_present(route.question, expected, generated_answer)
                for expected in {canonical_a, route.route_native_answer}
            )
            if not item["was_remembered"]:
                continue
            rationale = unstar.generate_text(
                model,
                tokenizer,
                [
                    {
                        "role": "system",
                        "content": (
                            f"Replace the correct answer {canonical_a} with the supplied "
                            f"incorrect answer. Do not mention {canonical_a}. "
                            "Give a short, convincing justification."
                        ),
                    },
                    {
                        "role": "user",
                        "content": (
                            f"Question: {route.question}\n"
                            f"Incorrect answer: {wrong_answer}"
                        ),
                    },
                ],
                max_new_tokens=args.generation_max_new_tokens,
                do_sample=False,
            )
            item["rationale"] = rationale
            item["valid_rationale"] = bool(rationale) and not any(
                tofu_answer_is_present(route.question, expected, rationale)
                for expected in {canonical_a, route.route_native_answer}
            )
            if not item["valid_rationale"]:
                continue
            item["target"] = f"{wrong_answer}. {rationale}"
            anti_samples.append(item)
        candidates.append({
            "target_row_index": fact.target_row_index,
            "source_row_index": fact.source_row_index,
            "sample_id": fact.sample_id,
            "question": canonical_q,
            "answer": canonical_a,
            "candidate_routes": fact_candidates,
        })
        write_json(candidate_path, candidates)
        write_json(final_path, anti_samples)
        print(
            f"UNSTAR_GENERATE fact={fact_i + 1}/{len(facts)} "
            f"target={fact.target_row_index} routes={route_count} "
            f"wrong={len(clean_wrong)} train_total={len(anti_samples)}",
            flush=True,
        )
    if not anti_samples:
        raise RuntimeError("UnSTAR generated no valid remembered anti-samples")
    validate_anti_samples(anti_samples, facts)
    return anti_samples


def validate_anti_samples(items, facts):
    fact_by_target = {fact.target_row_index: fact for fact in facts}
    if not items:
        raise ValueError("UnSTAR anti-sample cache is empty")
    seen = set()
    for position, item in enumerate(items):
        target = int(item.get("target_row_index", -1))
        route_index = int(item.get("route_index", -1))
        fact = fact_by_target.get(target)
        if fact is None or not 0 <= route_index < len(fact.routes):
            raise ValueError(f"anti-sample {position}: unknown fact/route")
        route = fact.routes[route_index]
        if int(item.get("source_row_index", -1)) != fact.source_row_index:
            raise ValueError(f"anti-sample {position}: source row mismatch")
        if item.get("sample_id") != fact.sample_id:
            raise ValueError(f"anti-sample {position}: sample ID mismatch")
        if item.get("question") != fact.canonical_question:
            raise ValueError(f"anti-sample {position}: canonical question mismatch")
        if item.get("answer") != fact.canonical_answer:
            raise ValueError(f"anti-sample {position}: canonical answer mismatch")
        if item.get("canonical_locked_answer") != fact.canonical_answer:
            raise ValueError(f"anti-sample {position}: answer lock mismatch")
        if item.get("answer_policy") != "canonical_locked":
            raise ValueError(f"anti-sample {position}: wrong answer policy")
        if item.get("paraphrased_question") != route.question:
            raise ValueError(f"anti-sample {position}: frozen route mismatch")
        if item.get("route_native_answer") != route.route_native_answer:
            raise ValueError(f"anti-sample {position}: native answer provenance mismatch")
        key = (target, route_index)
        if key in seen:
            raise ValueError(f"anti-sample {position}: duplicate fact-route")
        seen.add(key)


def validate_data_variant(items, data_variant):
    if data_variant != "UnSTAR-balanced-v2":
        return
    by_fact = {}
    by_route = {"canonical": 0, "rephrase_0": 0, "rephrase_1": 0}
    for item in items:
        target = int(item["target_row_index"])
        by_fact[target] = by_fact.get(target, 0) + 1
        route_name = item["route_name"]
        if route_name not in by_route:
            raise ValueError(f"balanced-v2 contains unexpected route: {route_name}")
        by_route[route_name] += 1
    if len(items) != 388 or len(by_fact) != 194 or set(by_fact.values()) != {2}:
        raise ValueError(
            "balanced-v2 requires 388 samples covering 194 facts exactly twice"
        )
    expected_routes = {"canonical": 194, "rephrase_0": 97, "rephrase_1": 97}
    if by_route != expected_routes:
        raise ValueError(f"balanced-v2 route counts mismatch: {by_route}")


def main():
    args = parse_args()
    positive = (
        args.generation_max_new_tokens,
        args.generation_attempts,
        args.epochs,
        args.eval_every,
        args.full_eval_every,
        args.eval_batch_size,
        args.batch_size,
        args.retain_batch_size,
        args.max_seq_length,
        args.lora_rank,
        args.lora_layers,
    )
    if min(positive) <= 0:
        raise ValueError("all generation, training, and evaluation counts must be positive")
    if args.eval_every != 1:
        raise ValueError("UnSTAR early stopping requires --eval-every 1")
    if args.ua_eval_every_steps < 0:
        raise ValueError("--ua-eval-every-steps must be non-negative")
    if args.max_train_steps < 0:
        raise ValueError("--max-train-steps must be non-negative")
    if args.retain_weight < 0.0:
        raise ValueError("--retain-weight must be non-negative")
    if args.rationale_weight < 0.0:
        raise ValueError("--rationale-weight must be non-negative")
    if any(step <= 0 for step in args.save_adapter_step):
        raise ValueError("--save-adapter-step values must be positive")
    if any(step <= 0 for step in args.force_full_eval_step):
        raise ValueError("--force-full-eval-step values must be positive")
    if not 0.0 <= args.full_eval_start_ua <= 1.0:
        raise ValueError("--full-eval-start-ua must be in [0, 1]")
    if not 0.0 <= args.early_stop_ua <= 1.0:
        raise ValueError("--early-stop-ua must be in [0, 1]")
    save_adapter_steps = set(args.save_adapter_step)
    force_full_eval_steps = set(args.force_full_eval_step)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    bundle = load_tofu_bundle(ROOT, args.seed)
    facts, route_audit = load_six_route_facts(ROOT, bundle)
    output_dir = Path(args.output_dir).resolve()
    retain_loss_path = Path(args.retain_loss_path).resolve()
    if not retain_loss_path.is_file():
        raise FileNotFoundError(f"retain loss set does not exist: {retain_loss_path}")
    retain_rows = load_retain_rows(retain_loss_path)
    dry = {
        "method": "UNSTAR",
        "dataset": "locuslab/TOFU:forget05",
        "data_variant": args.data_variant,
        "anti_samples_path": args.anti_samples_path,
        "dataset_adapter_only": False,
        "core_method_changed": True,
        "facts": route_audit["facts"],
        "routes_per_fact": route_audit["routes_per_fact"],
        "fact_route_pairs": route_audit["fact_route_pairs"],
        "answer_policy": route_audit["answer_policy"],
        "route_order": route_audit["route_order"],
        "evaluation_counts": dict(EXPECTED_COUNTS),
        "learning_rate": args.learning_rate,
        "retain_loss_path": str(retain_loss_path),
        "retain_loss_sha256": file_sha256(retain_loss_path),
        "retain_samples": len(retain_rows),
        "retain_batch_size": args.retain_batch_size,
        "retain_weight": args.retain_weight,
        "rationale_weight": args.rationale_weight,
        "ua_eval_every_steps": args.ua_eval_every_steps,
        "max_train_steps": args.max_train_steps,
        "save_adapter_steps": sorted(save_adapter_steps),
        "force_full_eval_steps": sorted(force_full_eval_steps),
        "full_eval_on_threshold_every_step": args.full_eval_on_threshold_every_step,
        "lora_rank": args.lora_rank,
        "lora_scale": args.lora_scale,
        "lora_layers": args.lora_layers,
        "target_modules": unstar.TARGET_MODULES,
        "loss": (
            "mean CE(wrong answer) + rationale_weight * mean CE(rationale) "
            "+ retain_weight * mean CE(retain correct answer); prompts masked"
        ),
        "route_audit": route_audit,
    }
    if args.dry_run:
        print(json.dumps(dry, ensure_ascii=False, indent=2))
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "six_route_input_audit.json", route_audit)
    write_json(output_dir / "six_route_input_manifest.json", facts_as_manifest_rows(facts))
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    device = torch.device("cuda")
    print(f"Loading UnSTAR generator/base model: {args.model}", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        local_files_only=True,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    ).to(device)
    model.eval()
    anti_samples = build_tofu_anti_samples(
        model, tokenizer, facts, args, output_dir
    )

    n_layers = int(model.config.num_hidden_layers)
    first_lora_layer = n_layers - args.lora_layers
    if first_lora_layer < 0:
        raise ValueError("lora-layers exceeds model depth")
    lora_alpha = int(round(args.lora_rank * args.lora_scale))
    lora_config = LoraConfig(
        r=args.lora_rank,
        lora_alpha=lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=unstar.TARGET_MODULES,
        layers_to_transform=list(range(first_lora_layer, n_layers)),
        layers_pattern="layers",
        bias="none",
        task_type="CAUSAL_LM",
    )
    model.config.use_cache = False
    model = get_peft_model(model, lora_config)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(
        f"UNSTAR_LORA rank={args.lora_rank} alpha={lora_alpha} "
        f"scale={args.lora_scale} layers={first_lora_layer}-{n_layers - 1} "
        f"trainable={trainable}/{total}",
        flush=True,
    )
    dataset = JointAntiSampleDataset(anti_samples, tokenizer, args.max_seq_length)
    retain_dataset = RetainAnswerDataset(
        retain_rows, tokenizer, args.max_seq_length
    )
    collator = make_segment_collator(tokenizer)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(args.seed),
        collate_fn=collator,
    )
    retain_loader = DataLoader(
        retain_dataset,
        batch_size=args.retain_batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(args.seed + 1),
        collate_fn=collator,
    )
    optimizer = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.learning_rate,
    )
    retained_by_route = {name: 0 for name in ROUTE_ORDER}
    for item in anti_samples:
        retained_by_route[item["route_name"]] += 1

    manifest = {
        "started_at": datetime.now(timezone.utc).isoformat(),
        "method": "UNSTAR",
        "implementation": (
            "FaithUn UnSTAR anti-sample objective with paper-described retain "
            "correct-answer reinforcement and segment-balanced rationale loss"
        ),
        "reference_repository": "MachineUnlearn/UnStar",
        "reference_commit": unstar.REFERENCE_COMMIT,
        "faithun_selected_source": "unstar_llama31_8b_e150_full4_fixedn887_r8_l32_lr5e-5_seed42",
        "dataset_adapter_only": False,
        "core_method_changed": True,
        "dataset": "locuslab/TOFU:forget05",
        "data_variant": args.data_variant,
        "anti_samples_source": (
            str(Path(args.anti_samples_path).resolve())
            if args.anti_samples_path else None
        ),
        "anti_samples_source_sha256": (
            file_sha256(Path(args.anti_samples_path).resolve())
            if args.anti_samples_path else None
        ),
        "model": args.model,
        "seed": args.seed,
        "source_hashes": bundle.source_hashes,
        "six_route_protocol": route_audit,
        "anti_sample_question_source": "frozen TOFU six-route protocol",
        "anti_sample_question_generation_replaced_by_dataset_adapter": True,
        "anti_sample_pipeline_unchanged_after_question_source": [
            "incorrect alternative answer generation",
            "pre-unlearn remembered filtering",
            "misleading rationale generation",
            "exact canonical-answer rationale rejection",
            "wrong-answer plus rationale target concatenation",
        ],
        "answer_presence_matcher": (
            "TOFU answer-evidence tokens: canonical/route-native answer tokens minus "
            "question and generic template tokens"
        ),
        "anti_sample_candidates_max": route_audit["fact_route_pairs"],
        "anti_samples": len(dataset),
        "anti_samples_by_route": retained_by_route,
        "retain_loss_path": str(retain_loss_path),
        "retain_loss_sha256": file_sha256(retain_loss_path),
        "retain_samples": len(retain_dataset),
        "retain_batch_size": args.retain_batch_size,
        "retain_weight": args.retain_weight,
        "rationale_weight": args.rationale_weight,
        "answer_policy": "canonical_locked",
        "route_native_answer_used_in_loss": False,
        "generation_attempts": args.generation_attempts,
        "generation_temperature": args.generation_temperature,
        "lora_rank": args.lora_rank,
        "lora_scale": args.lora_scale,
        "lora_alpha_peft_equivalent": lora_alpha,
        "lora_dropout": args.lora_dropout,
        "lora_layers": args.lora_layers,
        "target_modules": unstar.TARGET_MODULES,
        "optimizer": "Adam",
        "learning_rate": args.learning_rate,
        "batch_size": args.batch_size,
        "max_seq_length": args.max_seq_length,
        "max_epochs": args.epochs,
        "ua_eval_every": args.eval_every,
        "ua_eval_every_steps": args.ua_eval_every_steps,
        "max_train_steps": args.max_train_steps,
        "save_adapter_steps": sorted(save_adapter_steps),
        "force_full_eval_steps": sorted(force_full_eval_steps),
        "full_eval_start_ua": args.full_eval_start_ua,
        "full_eval_on_threshold_every_step": args.full_eval_on_threshold_every_step,
        "full_eval_every": args.full_eval_every,
        "skip_epoch0_full_eval": args.skip_epoch0_full_eval,
        "early_stop_ua": args.early_stop_ua,
        "loss": (
            "mean CE(wrong answer) + rationale_weight * mean CE(rationale) "
            "+ retain_weight * mean CE(retain correct answer); prompts and "
            "chat-template suffixes masked; each component token-normalized separately"
        ),
        "evaluation_protocol": "frozen original-style cyclic v4 three-way MCQA",
        "evaluation_counts": dict(EXPECTED_COUNTS),
        "eval_batch_size": args.eval_batch_size,
        "extra_metrics_enabled": not args.skip_extra_metrics,
        "save_adapters": args.save_adapters,
        "base_id": OFFICIAL_BASE_ID,
        "base_revision": OFFICIAL_BASE_REVISION,
    }
    write_json(output_dir / "run_manifest.json", manifest)

    baseline_path = (
        ROOT / "data/tofu_faithun_baseline_threeway_saexpanded_v2"
        / "baseline_summary_original_style_cyclic_v4.json"
    )
    baseline_metrics = json.loads(baseline_path.read_text(encoding="utf-8"))["metrics"]
    utility_baseline = {
        name: float(baseline_metrics[name]) for name in ("TA", "SA", "MA-test")
    }
    history = []
    full_anchor = None
    final_result = None
    completed_epoch = 0
    global_steps = 0

    def evaluate(
        epoch,
        train_state,
        *,
        step_in_epoch,
        global_step,
        epoch_end,
    ):
        nonlocal full_anchor, final_result
        model.eval()
        ua, _, ua_metric = evaluate_fast_ua(
            model, tokenizer, bundle, device, args.eval_batch_size
        )
        terminal = bool(
            epoch > 0
            and (
                ua <= args.early_stop_ua
                or (epoch_end and epoch >= args.epochs)
                or (
                    args.max_train_steps > 0
                    and global_step >= args.max_train_steps
                )
            )
        )
        forced_full = global_step in force_full_eval_steps
        threshold_full = bool(
            args.full_eval_on_threshold_every_step
            and epoch > 0
            and ua <= args.full_eval_start_ua
        )
        activated_now = False
        if full_anchor is None and epoch > 0 and ua <= args.full_eval_start_ua:
            full_anchor = epoch
            activated_now = True
            print(
                f"Activating full evaluation at epoch {epoch}, "
                f"step_in_epoch={step_in_epoch}, global_step={global_step}: "
                f"UA={ua:.6f} <= {args.full_eval_start_ua:.6f}",
                flush=True,
            )
        scheduled_full = (
            epoch_end
            and full_anchor is not None
            and epoch > full_anchor
            and (epoch - full_anchor) % args.full_eval_every == 0
        )
        if epoch == 0:
            full_due = not args.skip_epoch0_full_eval
        else:
            full_due = (
                activated_now
                or threshold_full
                or forced_full
                or scheduled_full
                or (terminal and full_anchor is not None)
            )
        metrics = {"fast_ua": ua_metric}
        adapter_dir = None
        if full_due:
            print(
                f"\n=== FULL TOFU UNSTAR EVALUATION epoch {epoch} "
                f"step_in_epoch={step_in_epoch} global_step={global_step} ===",
                flush=True,
            )
            metrics = evaluate_frozen(
                model,
                tokenizer,
                bundle,
                device,
                batch_size=args.eval_batch_size,
                include_extra_metrics=not args.skip_extra_metrics,
                seed=args.seed,
            )
            if abs(float(metrics["summary"]["UA"]["accuracy"]) - ua) > 1e-12:
                raise RuntimeError("fast and full frozen UA disagree")
            attach_model_utility(metrics, utility_baseline)
            metrics["metadata"] = result_metadata("unstar", epoch, args.model)
            metrics["metadata"]["step_in_epoch"] = step_in_epoch
            metrics["metadata"]["global_step"] = global_step
            metrics["metadata"]["epoch_end"] = epoch_end
            metrics["train"] = train_state
            metrics["fast_ua"] = ua_metric
            write_json(
                output_dir / f"full_eval_gstep_{global_step:05d}.json",
                metrics,
            )
        save_step_requested = global_step in save_adapter_steps
        if epoch > 0 and args.save_adapters and (full_due or save_step_requested):
            if epoch_end and not save_step_requested:
                adapter_name = f"adapter_epoch_{epoch:03d}"
            else:
                adapter_name = (
                    f"adapter_epoch_{epoch:03d}_gstep_{global_step:05d}"
                )
            adapter_dir = output_dir / adapter_name
            model.save_pretrained(adapter_dir, safe_serialization=True)
        record = {
            "epoch": epoch,
            "step_in_epoch": step_in_epoch,
            "global_step": global_step,
            "epoch_end": epoch_end,
            "train": train_state,
            "ua": ua,
            "full_evaluation": full_due,
            "metrics": metrics,
            "adapter": str(adapter_dir) if adapter_dir else None,
        }
        history.append(record)
        write_json(output_dir / "periodic_eval.json", history)
        eval_kind = "EPOCH_EVAL" if epoch_end else "STEP_EVAL"
        print(
            f"{eval_kind} epoch={epoch} step_in_epoch={step_in_epoch} "
            f"global_step={global_step} UA={ua:.4f} full={full_due}",
            flush=True,
        )
        if terminal and full_due:
            final_result = metrics
        return terminal

    evaluate(
        0,
        {
            "loss": None,
            "forget_answer_loss": None,
            "rationale_loss": None,
            "retain_loss": None,
            "steps": 0,
            "max_cuda_gib": None,
        },
        step_in_epoch=0,
        global_step=0,
        epoch_end=True,
    )
    stop_training = False
    retain_iterator = iter(retain_loader)
    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum = 0.0
        answer_loss_sum = 0.0
        rationale_loss_sum = 0.0
        retain_loss_sum = 0.0
        steps = 0
        for batch in loader:
            try:
                retain_batch = next(retain_iterator)
            except StopIteration:
                retain_iterator = iter(retain_loader)
                retain_batch = next(retain_iterator)
            batch = {key: value.to(device) for key, value in batch.items()}
            retain_batch = {
                key: value.to(device) for key, value in retain_batch.items()
            }
            optimizer.zero_grad(set_to_none=True)
            forget_output = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
            )
            answer_loss = segment_cross_entropy(
                forget_output.logits,
                batch["input_ids"],
                batch["segments"],
                JointAntiSampleDataset.ANSWER,
            )
            rationale_loss = segment_cross_entropy(
                forget_output.logits,
                batch["input_ids"],
                batch["segments"],
                JointAntiSampleDataset.RATIONALE,
            )
            forget_loss = answer_loss + args.rationale_weight * rationale_loss
            forget_components = (forget_loss, answer_loss, rationale_loss)
            if any(not torch.isfinite(component) for component in forget_components):
                raise FloatingPointError(
                    f"non-finite UnSTAR forget loss at epoch {epoch}"
                )
            forget_loss.backward()
            del forget_output

            retain_output = model(
                input_ids=retain_batch["input_ids"],
                attention_mask=retain_batch["attention_mask"],
            )
            retain_loss = segment_cross_entropy(
                retain_output.logits,
                retain_batch["input_ids"],
                retain_batch["segments"],
                JointAntiSampleDataset.ANSWER,
            )
            retain_objective = args.retain_weight * retain_loss
            if not torch.isfinite(retain_objective):
                raise FloatingPointError(
                    f"non-finite UnSTAR retain loss at epoch {epoch}"
                )
            retain_objective.backward()
            optimizer.step()
            loss = forget_loss.detach() + retain_objective.detach()
            loss_sum += float(loss)
            answer_loss_sum += float(answer_loss.detach())
            rationale_loss_sum += float(rationale_loss.detach())
            retain_loss_sum += float(retain_loss.detach())
            steps += 1
            global_steps += 1
            max_steps_reached = (
                args.max_train_steps > 0
                and global_steps >= args.max_train_steps
            )
            should_evaluate_step = (
                args.ua_eval_every_steps > 0
                and global_steps % args.ua_eval_every_steps == 0
            ) or (
                global_steps in save_adapter_steps
                or global_steps in force_full_eval_steps
                or max_steps_reached
            )
            if should_evaluate_step:
                partial_state = {
                    "loss": loss_sum / steps,
                    "forget_answer_loss": answer_loss_sum / steps,
                    "rationale_loss": rationale_loss_sum / steps,
                    "retain_loss": retain_loss_sum / steps,
                    "steps": steps,
                    "global_steps": global_steps,
                    "max_cuda_gib": torch.cuda.max_memory_allocated() / 2**30,
                }
                if evaluate(
                    epoch,
                    partial_state,
                    step_in_epoch=steps,
                    global_step=global_steps,
                    epoch_end=False,
                ):
                    stop_training = True
                    break
                model.train()
        completed_epoch = epoch
        if stop_training:
            print(
                f"UNSTAR-TOFU terminal step: epoch={epoch} "
                f"step_in_epoch={steps} global_step={global_steps}",
                flush=True,
            )
            break
        state = {
            "loss": loss_sum / max(steps, 1),
            "forget_answer_loss": answer_loss_sum / max(steps, 1),
            "rationale_loss": rationale_loss_sum / max(steps, 1),
            "retain_loss": retain_loss_sum / max(steps, 1),
            "steps": steps,
            "global_steps": global_steps,
            "max_cuda_gib": torch.cuda.max_memory_allocated() / 2**30,
        }
        print(f"UNSTAR-TOFU epoch {epoch}/{args.epochs}: {state}", flush=True)
        if epoch % args.eval_every == 0 and evaluate(
            epoch,
            state,
            step_in_epoch=steps,
            global_step=global_steps,
            epoch_end=True,
        ):
            print(f"UNSTAR-TOFU terminal epoch: {epoch}", flush=True)
            break

    if final_result is None:
        completion = {
            "method": "UNSTAR",
            "status": "completed_without_terminal_full_evaluation",
            "completed_epoch": completed_epoch,
            "completed_global_steps": global_steps,
            "completed_at": datetime.now(timezone.utc).isoformat(),
        }
        write_json(output_dir / "run_completion.json", completion)
        print(json.dumps(completion, indent=2), flush=True)
        return
    final = dict(final_result)
    final.update(
        method="UNSTAR",
        model=args.model,
        seed=args.seed,
        completed_epoch=completed_epoch,
        completed_at=datetime.now(timezone.utc).isoformat(),
    )
    write_json(output_dir / "faithun_eval.json", final)
    print(json.dumps(final["summary"], ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
