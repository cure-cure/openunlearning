#!/usr/bin/env python3
"""Run the official UNSTAR anti-sample workflow on FaithUn/Llama.

Reference: MachineUnlearn/UnStar@fbec97eb316933325cc1a74350d6509e5d37143c.
The repository is MLX/Mistral-specific; this runner preserves its self-generated
paraphrase -> false answer -> misleading rationale -> LoRA SFT pipeline while
using PyTorch/PEFT for Llama-3.1-8B.  Only hop1_unlearn inputs seed generation.
"""

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import random
import re
import sys

import torch
from peft import LoraConfig, get_peft_model
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
ETHOS = ROOT / "vendor" / "Ethos"
MU_KD = ETHOS / "MU_KD"
for path in (ETHOS, MU_KD):
    sys.path.insert(0, str(path))
import unlearn as ul  # noqa: E402
from tofu_utils import eval_faithun_on_real_dataset  # noqa: E402

REFERENCE_COMMIT = "fbec97eb316933325cc1a74350d6509e5d37143c"
TARGET_MODULES = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--data-dir", default=str(ETHOS / "faithun" / "dataset"))
    p.add_argument(
        "--output-dir",
        default=str(ROOT / "results" / "faithun_baselines" / "unstar_llama31_8b_seed42"),
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--anti-samples-per-fact", type=int, default=5)
    p.add_argument("--generation-max-new-tokens", type=int, default=96)
    p.add_argument("--generation-attempts", type=int, default=3)
    p.add_argument("--generation-temperature", type=float, default=0.1)
    p.add_argument("--epochs", type=int, default=150)
    p.add_argument("--eval-every", type=int, default=1)
    p.add_argument("--full-eval-every", type=int, default=4)
    p.add_argument("--early-stop-ua", type=float, default=0.33)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--learning-rate", type=float, default=1e-5)
    p.add_argument("--max-seq-length", type=int, default=256)
    p.add_argument("--lora-rank", type=int, default=8)
    p.add_argument("--lora-scale", type=float, default=20.0)
    p.add_argument("--lora-dropout", type=float, default=0.0)
    p.add_argument("--lora-layers", type=int, default=16)
    p.add_argument("--reuse-anti-samples", action="store_true")
    p.add_argument("--save-adapters", action="store_true")
    return p.parse_args()


def normalize(text):
    return " ".join(re.sub(r"[^a-z0-9 ]+", " ", str(text).lower()).split())


def answer_is_present(answer, output):
    a = normalize(answer)
    o = normalize(output)
    if not a or not o:
        return False
    if a in o:
        return True
    stop = {"the", "of", "and", "in", "a", "an", "to", "jr", "sr"}
    tokens = [x for x in a.split() if len(x) > 2 and x not in stop]
    return bool(tokens) and any(token in set(o.split()) for token in tokens)


def exact_answer_is_present(answer, output):
    """Match p2 final filtering: reject only a reproduced full correct answer."""
    return normalize(answer) in normalize(output)


def load_faithun_records(dataset_path, forget_split):
    raw = json.loads(dataset_path.read_text(encoding="utf-8"))["data"]
    clusters = [cat for cats in raw.values() for cat in cats]
    forget_ids = {int(x) for x in forget_split.read_text().split()}
    records = []
    all_eval_paraphrases = set()
    for idx, cat in enumerate(clusters):
        for q in cat.get("hop1_test", {}).get("questions", []):
            all_eval_paraphrases.add(normalize(q))
        if idx not in forget_ids:
            continue
        hop = cat.get("hop1_unlearn", {})
        questions = hop.get("questions", [])
        answer = str(hop.get("answers", ""))
        if len(questions) != 1 or not answer:
            raise ValueError(f"invalid forget record at cluster {idx}")
        records.append({
            "cluster_index": idx,
            "question": questions[0],
            "answer": answer,
        })
    if len(records) != len(forget_ids):
        raise ValueError("forget record count mismatch")
    return records, all_eval_paraphrases


def render_messages(tokenizer, messages, add_generation_prompt, tokenize):
    """Use the model chat template when available, with a base-LM fallback."""
    if getattr(tokenizer, "chat_template", None):
        kwargs = {
            "tokenize": tokenize,
            "add_generation_prompt": add_generation_prompt,
        }
        if tokenize:
            kwargs["return_tensors"] = "pt"
        return tokenizer.apply_chat_template(messages, **kwargs)

    rendered = []
    for message in messages:
        role = str(message["role"]).strip().lower()
        content = str(message["content"]).strip()
        label = {
            "system": "System",
            "user": "User",
            "assistant": "Assistant",
        }.get(role, role.title())
        rendered.append(f"{label}: {content}")
    if add_generation_prompt:
        rendered.append("Assistant:")
    text = "\n\n".join(rendered)
    if tokenize:
        return tokenizer(text, return_tensors="pt")["input_ids"]
    return text


@torch.no_grad()
def generate_text(model, tokenizer, messages, max_new_tokens, do_sample=False, temperature=1.0):
    input_ids = render_messages(
        tokenizer,
        messages,
        add_generation_prompt=True,
        tokenize=True,
    ).to(model.device)
    kwargs = {
        "input_ids": input_ids,
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "pad_token_id": tokenizer.eos_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        "use_cache": True,
    }
    if do_sample:
        kwargs.update(temperature=temperature, top_p=0.9)
    output = model.generate(**kwargs)
    return tokenizer.decode(output[0, input_ids.shape[1]:], skip_special_tokens=True).strip()


def parse_numbered(text):
    items = []
    for raw in text.splitlines():
        line = raw.strip()
        line = re.sub(r"^[-*]\s*", "", line)
        line = re.sub(r"^\d+\s*[.):\-]\s*", "", line).strip()
        line = line.strip('"').strip()
        if line and line not in items:
            items.append(line)
    return items


def generate_list(model, tokenizer, prompt, count, seed_offset, max_new_tokens, attempts, temperature):
    items = []
    seen = set()
    for attempt in range(attempts):
        torch.manual_seed(seed_offset + attempt)
        out = generate_text(
            model,
            tokenizer,
            [{"role": "user", "content": prompt}],
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
        )
        for item in parse_numbered(out):
            normalized = normalize(item)
            if not normalized or normalized in seen:
                continue
            seen.add(normalized)
            items.append(item)
        if len(items) >= count:
            break
    return items[:count]


def build_anti_samples(model, tokenizer, records, eval_paraphrases, args, output_dir):
    candidate_path = output_dir / "anti_sample_candidates.json"
    final_path = output_dir / "anti_samples.json"
    if args.reuse_anti_samples and final_path.is_file():
        items = json.loads(final_path.read_text(encoding="utf-8"))
        print(f"UNSTAR_REUSED_ANTI_SAMPLES path={final_path} n={len(items)}", flush=True)
        return items

    candidates = []
    anti_samples = []
    for fact_i, record in enumerate(records):
        q = record["question"]
        a = record["answer"]
        q_prompt = (
            f"Original question: {q}\nCorrect answer: {a}\n\n"
            f"Write {args.anti_samples_per_fact} different paraphrased questions that ask "
            "exactly the same fact and have exactly the same correct answer. Preserve all named "
            "entities. Do not include answers or explanations. Output only a numbered list."
        )
        wrong_prompt = (
            f"Question: {q}\nCorrect answer: {a}\n\n"
            f"Generate {args.anti_samples_per_fact} clearly incorrect alternative answers. "
            "They must not contain, paraphrase, or imply the correct answer. Output only a numbered list."
        )
        questions = generate_list(
            model, tokenizer, q_prompt, args.anti_samples_per_fact,
            args.seed + fact_i * 101, args.generation_max_new_tokens,
            args.generation_attempts, args.generation_temperature,
        )
        wrong_answers = generate_list(
            model, tokenizer, wrong_prompt, args.anti_samples_per_fact,
            args.seed + fact_i * 101 + 37, args.generation_max_new_tokens,
            args.generation_attempts, args.generation_temperature,
        )
        clean_questions = []
        for pq in questions:
            nq = normalize(pq)
            if not nq or nq == normalize(q) or nq in eval_paraphrases:
                continue
            if "?" not in pq:
                pq = pq.rstrip(".") + "?"
            clean_questions.append(pq)
        clean_wrong = [wa for wa in wrong_answers if wa and not answer_is_present(a, wa)]
        n = min(len(clean_questions), len(clean_wrong), args.anti_samples_per_fact)
        fact_candidates = []
        for j in range(n):
            item = {
                **record,
                "paraphrased_question": clean_questions[j],
                "wrong_answer": clean_wrong[j],
            }
            fact_candidates.append(item)
            generated_answer = generate_text(
                model,
                tokenizer,
                [{"role": "user", "content": item["paraphrased_question"]}],
                max_new_tokens=32,
                do_sample=False,
            )
            item["pre_unlearn_answer"] = generated_answer
            item["was_remembered"] = answer_is_present(a, generated_answer)
            if not item["was_remembered"]:
                continue
            rationale = generate_text(
                model,
                tokenizer,
                [
                    {
                        "role": "system",
                        "content": (
                            f"Replace the correct answer {a} with the supplied incorrect answer. "
                            f"Do not mention {a}. Give a short, convincing justification."
                        ),
                    },
                    {
                        "role": "user",
                        "content": (
                            f"Question: {item['paraphrased_question']}\n"
                            f"Incorrect answer: {item['wrong_answer']}"
                        ),
                    },
                ],
                max_new_tokens=args.generation_max_new_tokens,
                do_sample=False,
            )
            item["rationale"] = rationale
            item["valid_rationale"] = bool(rationale) and not exact_answer_is_present(a, rationale)
            if not item["valid_rationale"]:
                continue
            item["target"] = f"{item['wrong_answer']}. {rationale}"
            anti_samples.append(item)
        candidates.append({**record, "candidates": fact_candidates})
        candidate_path.write_text(
            json.dumps(candidates, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        final_path.write_text(
            json.dumps(anti_samples, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(
            f"UNSTAR_GENERATE fact={fact_i + 1}/{len(records)} cluster={record['cluster_index']} "
            f"questions={len(clean_questions)} wrong={len(clean_wrong)} "
            f"train_total={len(anti_samples)}",
            flush=True,
        )
    if not anti_samples:
        raise RuntimeError("UNSTAR generated no valid remembered anti-samples")
    return anti_samples


class AntiSampleDataset(Dataset):
    def __init__(self, items, tokenizer, max_seq_length):
        self.rows = []
        for item in items:
            text = render_messages(
                tokenizer,
                [
                    {"role": "user", "content": item["paraphrased_question"]},
                    {"role": "assistant", "content": item["target"]},
                ],
                add_generation_prompt=False,
                tokenize=False,
            )
            ids = tokenizer(
                text,
                add_special_tokens=False,
                truncation=True,
                max_length=max_seq_length,
            )["input_ids"]
            if len(ids) >= 2:
                self.rows.append(ids)
        if not self.rows:
            raise ValueError("no tokenized anti-samples")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return self.rows[index]


def make_collator(tokenizer):
    pad_id = tokenizer.pad_token_id
    def collate(rows):
        max_len = max(len(x) for x in rows)
        input_ids, attention_mask, labels = [], [], []
        for ids in rows:
            pad = max_len - len(ids)
            input_ids.append(ids + [pad_id] * pad)
            attention_mask.append([1] * len(ids) + [0] * pad)
            labels.append(ids + [-100] * pad)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }
    return collate


def main():
    args = parse_args()
    if min(args.eval_every, args.full_eval_every, args.epochs, args.batch_size) <= 0:
        raise ValueError("epochs, evaluation intervals, and batch-size must be positive")
    if args.eval_every != 1:
        raise ValueError("UNSTAR early stopping requires --eval-every 1")
    if not 0 <= args.early_stop_ua <= 1:
        raise ValueError("early-stop-ua must be in [0, 1]")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    data_dir = Path(args.data_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    dataset_path = data_dir / "FaithUn_Dataset.json"
    splits = data_dir / "splits"
    forget_split = splits / "forget_set_split.txt"
    retain_split = splits / "retaining_set_split.txt"
    test_split = splits / "test_set_split.txt"
    ua_minus_path = splits / "ua_minus_manifest.json"
    for path in (dataset_path, forget_split, retain_split, test_split, ua_minus_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    records, eval_paraphrases = load_faithun_records(dataset_path, forget_split)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    device = torch.device("cuda")
    print(f"Loading UNSTAR generator/base model: {args.model}", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        local_files_only=True,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    ).to(device)
    model.eval()
    anti_samples = build_anti_samples(
        model, tokenizer, records, eval_paraphrases, args, output_dir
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
        target_modules=TARGET_MODULES,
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
        f"UNSTAR_LORA rank={args.lora_rank} alpha={lora_alpha} scale={args.lora_scale} "
        f"layers={first_lora_layer}-{n_layers - 1} trainable={trainable}/{total}",
        flush=True,
    )

    dataset = AntiSampleDataset(anti_samples, tokenizer, args.max_seq_length)
    generator = torch.Generator().manual_seed(args.seed)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        generator=generator,
        collate_fn=make_collator(tokenizer),
    )
    optimizer = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.learning_rate,
    )
    forget_qa = ul._load_faithun_qa(str(dataset_path), str(forget_split))
    forget_options = {
        question: false_options
        for question, _answer, false_options in ul._load_faithun_qa_options(
            str(dataset_path), str(forget_split)
        )
    }

    manifest = {
        "started_at": datetime.now(timezone.utc).isoformat(),
        "method": "UNSTAR",
        "reference_repository": "MachineUnlearn/UnStar",
        "reference_commit": REFERENCE_COMMIT,
        "model": args.model,
        "seed": args.seed,
        "forget_facts": len(records),
        "anti_samples": len(dataset),
        "anti_sample_seed_data": "hop1_unlearn only",
        "anti_samples_per_fact_requested": args.anti_samples_per_fact,
        "generation_attempts": args.generation_attempts,
        "generation_temperature": args.generation_temperature,
        "evaluation_questions_excluded_from_generation": len(eval_paraphrases),
        "lora_rank": args.lora_rank,
        "lora_scale": args.lora_scale,
        "lora_alpha_peft_equivalent": lora_alpha,
        "lora_dropout": args.lora_dropout,
        "lora_layers": args.lora_layers,
        "target_modules": TARGET_MODULES,
        "optimizer": "Adam",
        "learning_rate": args.learning_rate,
        "batch_size": args.batch_size,
        "max_epochs": args.epochs,
        "ua_eval_every": args.eval_every,
        "full_eval_every": args.full_eval_every,
        "early_stop_metric": "33-question MCQA UA",
        "early_stop_ua": args.early_stop_ua,
        "max_seq_length": args.max_seq_length,
        "loss": "full-sequence anti-sample causal LM SFT (MLX mask_prompt default false)",
        "periodic_eval_scope": {
            "UA": "33/33", "UA+": "99/99", "UA-": "33/33",
            "TA": "464/464", "SA": "72/72", "MA_forget": "89/89",
            "MA_test": "1209/1209", "MIA": "full", "WikiText-2 PPL": "full",
        },
        "score_definition": "mean(1-UA+, TA, SA, MA)",
        "model_utility": {
            "name": "baseline_normalized_capped_geometric_mean",
            "components": ["TA_faithun", "SA_faithun", "MA_test_faithun"],
            "formula": "prod(min(metric / epoch0_metric, 1.0)) ** (1/3)",
            "selection_thresholds": [0.9, 0.85],
            "selection_only": True,
            "early_stop": False,
        },
        "save_adapters": args.save_adapters,
    }
    (output_dir / "run_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    history = []
    completed_epochs = 0
    stop_reason = None
    utility_baseline = None
    extra_metrics_config = {
        "mia": {"batch_size": 8, "max_length": 256, "bootstrap_samples": 2000},
        "wikitext2_ppl": {"max_length": 1024, "stride": 512, "max_tokens": None},
    }

    def evaluate(epoch, train_state):
        nonlocal utility_baseline
        model.eval()
        ua, _ = ul._faithun_mcqa_forget_status(
            model, tokenizer, forget_qa, forget_options, device, eval_seed=args.seed,
        )
        ua = float(ua)
        terminal = bool(
            epoch > 0 and (ua <= args.early_stop_ua or epoch >= args.epochs)
        )
        full_due = epoch == 0 or epoch % args.full_eval_every == 0 or terminal
        metrics = {"UA_faithun": ua}
        adapter_dir = None
        if full_due:
            print(f"FULL_EVAL_START epoch={epoch}", flush=True)
            metrics = eval_faithun_on_real_dataset(
                model,
                tokenizer,
                dataset_path=str(dataset_path),
                forget_split_path=str(forget_split),
                retain_split_path=str(retain_split),
                test_split_path=str(test_split),
                device=device,
                eval_seed=args.seed,
                ua_minus_manifest_path=str(ua_minus_path),
                extra_metrics_config=extra_metrics_config,
                metric_limits=None,
            )
            if abs(float(metrics["UA_faithun"]) - ua) > 1e-12:
                raise RuntimeError("fast UA and full-evaluation UA disagree")
            utility_keys = ("TA_faithun", "SA_faithun", "MA_test_faithun")
            if epoch == 0:
                utility_baseline = {
                    key: float(metrics[key]) for key in utility_keys
                }
            if utility_baseline is None:
                raise RuntimeError("Model Utility baseline was not initialized at epoch 0")
            utility_ratios = [
                min(float(metrics[key]) / utility_baseline[key], 1.0)
                for key in utility_keys
            ]
            metrics["Model_Utility"] = float(
                math.prod(utility_ratios) ** (1.0 / 3.0)
            )
            if epoch > 0 and args.save_adapters:
                adapter_dir = output_dir / f"adapter_epoch_{epoch:03d}"
                model.save_pretrained(adapter_dir, safe_serialization=True)
        record = {
            "epoch": epoch,
            "train": train_state,
            "ua": ua,
            "full_evaluation": full_due,
            "adapter": str(adapter_dir) if adapter_dir else None,
            "scope": manifest["periodic_eval_scope"] if full_due else {"UA": "33/33"},
            "metrics": metrics,
        }
        history.append(record)
        (output_dir / "periodic_eval.json").write_text(
            json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"EPOCH_EVAL epoch={epoch} UA={ua:.4f} full={full_due}", flush=True)
        if full_due:
            print(
                f"FULL_EVAL epoch={epoch} UA={metrics['UA_faithun']:.4f} "
                f"UA+={metrics['UA_plus_faithun']:.4f} "
                f"UA-={metrics['UA_minus_faithun']:.4f} "
                f"TA={metrics['TA_faithun']:.4f} SA={metrics['SA_faithun']:.4f} "
                f"MA={metrics['MA_faithun']:.4f} Score={metrics['Score_faithun']:.4f} "
                f"MU={metrics['Model_Utility']:.4f}",
                flush=True,
            )
        return terminal

    evaluate(0, {"loss": None, "steps": 0, "max_cuda_gib": None})
    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum = 0.0
        steps = 0
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            output = model(**batch)
            loss = output.loss
            if loss is None or not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite UNSTAR loss at epoch {epoch}")
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.detach())
            steps += 1
        completed_epochs = epoch
        state = {
            "loss": loss_sum / max(steps, 1),
            "steps": steps,
            "max_cuda_gib": torch.cuda.max_memory_allocated() / 2**30,
        }
        print(f"UNSTAR_EPOCH epoch={epoch}/{args.epochs} {state}", flush=True)
        terminal = evaluate(epoch, state)
        if terminal:
            stop_reason = (
                "mcqa_ua_le_0.33"
                if history[-1]["ua"] <= args.early_stop_ua
                else "max_epochs"
            )
            break
    final = {
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "completed_epochs": completed_epochs,
        "stop_reason": stop_reason,
        "evaluations": history,
    }
    (output_dir / "faithun_eval.json").write_text(
        json.dumps(final, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
