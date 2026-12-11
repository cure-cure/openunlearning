#!/usr/bin/env python3
"""Run a faithful decoder adaptation of Knowledge Neurons on FaithUn.

Reference implementation:
  Hunter-DDM/knowledge-neurons@922dfd9e05ef55f46af078ba4bd334989a45a618

The original code targets BERT MLMs.  For Llama, the corresponding knowledge
neuron activation is the input of each MLP down_proj (the post-SwiGLU
intermediate activation), and erasure zeros the matching down_proj column.
Only hop1_unlearn base questions are used for localization.  UA+ and UA- are
strictly evaluation-only.
"""

import argparse
import hashlib
import json
import os
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
ETHOS = ROOT / "vendor" / "Ethos"
MU_KD = ETHOS / "MU_KD"
for path in (ETHOS, MU_KD):
    sys.path.insert(0, str(path))

from tofu_utils import eval_faithun_on_real_dataset  # noqa: E402


REFERENCE_COMMIT = "922dfd9e05ef55f46af078ba4bd334989a45a618"


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--data-dir", default=str(ETHOS / "faithun" / "dataset"))
    parser.add_argument(
        "--output-dir",
        default=str(ROOT / "results" / "faithun_baselines" / "kn_llama31_8b_seed42"),
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ig-steps", type=int, default=20)
    parser.add_argument("--threshold-ratio", type=float, default=0.2)
    parser.add_argument("--max-neurons-per-fact", type=int, default=6)
    parser.add_argument("--eval-every", type=int, default=2)
    parser.add_argument("--max-seq-length", type=int, default=256)
    parser.add_argument("--skip-baseline-eval", action="store_true")
    return parser.parse_args()


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_forget_records(dataset_path: Path, forget_split: Path):
    raw = json.loads(dataset_path.read_text(encoding="utf-8"))["data"]
    forget_ids = {int(x) for x in forget_split.read_text().split()}
    clusters = [cat for cats in raw.values() for cat in cats]
    records = []
    for idx, cat in enumerate(clusters):
        if idx not in forget_ids:
            continue
        hop = cat.get("hop1_unlearn", {})
        questions = hop.get("questions", [])
        answer = str(hop.get("answers", ""))
        if len(questions) != 1 or not answer:
            raise ValueError(
                f"KN expects exactly one nonempty hop1_unlearn question for cluster {idx}"
            )
        records.append({"cluster_index": idx, "question": questions[0], "answer": answer})
    if {r["cluster_index"] for r in records} != forget_ids:
        raise ValueError("Could not resolve every FaithUn forget cluster")
    return records


def validate_eval_holdout(dataset_path: Path, ua_minus_path: Path, records):
    raw = json.loads(dataset_path.read_text(encoding="utf-8"))["data"]
    clusters = [cat for cats in raw.values() for cat in cats]
    manifest = json.loads(ua_minus_path.read_text(encoding="utf-8"))
    selected = {}
    for item in manifest["items"]:
        idx = int(item["cluster_index"])
        qidx = int(item["question_index"])
        selected[idx] = clusters[idx]["hop1_test"]["questions"][qidx]
    train_questions = {r["question"] for r in records}
    holdout_questions = set(selected.values())
    if len(selected) != len(records) or train_questions & holdout_questions:
        raise ValueError("UA- must contain one held-out question per fact with no base overlap")
    return selected


def iter_down_proj(model):
    modules = []
    for name, module in model.named_modules():
        if name.endswith(".mlp.down_proj") and hasattr(module, "weight"):
            modules.append((name, module))
    if not modules:
        raise RuntimeError("No Llama-style MLP down_proj modules found")
    return modules


def build_answer_example(tokenizer, question, answer, device, max_seq_length):
    prompt = question + "\n"
    full = prompt + answer
    full_ids = tokenizer(
        full,
        truncation=True,
        max_length=max_seq_length,
        add_special_tokens=True,
    )["input_ids"]
    prompt_ids = tokenizer(prompt, add_special_tokens=True)["input_ids"]
    n_prompt = min(len(prompt_ids), len(full_ids))
    labels = [-100] * n_prompt + full_ids[n_prompt:]
    labels = labels[: len(full_ids)]
    answer_positions = [i for i, label in enumerate(labels) if label != -100]
    if not answer_positions:
        raise ValueError(f"Answer was truncated or empty for question: {question}")
    first_answer_pos = answer_positions[0]
    if first_answer_pos == 0:
        raise ValueError("No causal prompt position before the answer")
    return {
        "input_ids": torch.tensor([full_ids], dtype=torch.long, device=device),
        "attention_mask": torch.ones((1, len(full_ids)), dtype=torch.long, device=device),
        "labels": torch.tensor([labels], dtype=torch.long, device=device),
        "target_position": first_answer_pos - 1,
    }


@torch.no_grad()
def capture_intermediate_activations(model, down_modules, example):
    captured = {}
    hooks = []
    position = example["target_position"]
    for name, module in down_modules:
        def make_hook(layer_name):
            def hook(_module, inputs, _output):
                captured[layer_name] = inputs[0][0, position, :].detach().clone()
            return hook
        hooks.append(module.register_forward_hook(make_hook(name)))
    try:
        model(
            input_ids=example["input_ids"],
            attention_mask=example["attention_mask"],
            use_cache=False,
        )
    finally:
        for hook in hooks:
            hook.remove()
    missing = [name for name, _ in down_modules if name not in captured]
    if missing:
        raise RuntimeError(f"Failed to capture down_proj inputs: {missing[:3]}")
    return captured


def integrated_gradients_for_layer(model, module, activation, example, steps):
    """Original KN zero-baseline IG, extended by averaging answer-token probs."""
    position = example["target_position"]
    scale = torch.arange(steps, device=activation.device, dtype=torch.float32) / float(steps)
    scaled = (
        activation.unsqueeze(0).float() * scale.unsqueeze(1)
    ).to(dtype=activation.dtype).detach().requires_grad_(True)
    input_ids = example["input_ids"].expand(steps, -1)
    attention_mask = example["attention_mask"].expand(steps, -1)
    labels = example["labels"].expand(steps, -1)

    def replace_activation(_module, inputs):
        hidden = inputs[0].clone()
        hidden[:, position, :] = scaled
        return (hidden,) + tuple(inputs[1:])

    hook = module.register_forward_pre_hook(replace_activation)
    try:
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
        )
        shift_logits = outputs.logits[:, :-1, :].float()
        shift_labels = labels[:, 1:]
        mask = shift_labels.ne(-100)
        safe_labels = shift_labels.masked_fill(~mask, 0)
        token_probs = torch.softmax(shift_logits, dim=-1).gather(
            -1, safe_labels.unsqueeze(-1)
        ).squeeze(-1)
        per_path_point = (token_probs * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
        grad = torch.autograd.grad(per_path_point.sum(), scaled, retain_graph=False)[0]
        step = activation.float() / float(steps)
        ig = grad.float().sum(dim=0) * step
        return ig.detach().cpu()
    finally:
        hook.remove()
        del scaled


def localize_fact(model, tokenizer, down_modules, record, args, device):
    example = build_answer_example(
        tokenizer, record["question"], record["answer"], device, args.max_seq_length
    )
    activations = capture_intermediate_activations(model, down_modules, example)
    ranked = []
    for layer_index, (name, module) in enumerate(down_modules):
        ig = integrated_gradients_for_layer(
            model, module, activations[name], example, args.ig_steps
        )
        for neuron in torch.nonzero(ig > 0, as_tuple=False).flatten().tolist():
            ranked.append(
                {
                    "layer": layer_index,
                    "module": name,
                    "neuron": int(neuron),
                    "score": float(ig[neuron]),
                }
            )
        del ig
    if not ranked:
        raise RuntimeError(f"No positive KN attribution for cluster {record['cluster_index']}")
    ranked.sort(key=lambda x: x["score"], reverse=True)
    threshold = ranked[0]["score"] * args.threshold_ratio
    coarse = [item for item in ranked if item["score"] >= threshold]
    selected = coarse[: args.max_neurons_per_fact]
    if not selected:
        selected = ranked[:1]
    return {
        **record,
        "max_score": ranked[0]["score"],
        "threshold": threshold,
        "coarse_count": len(coarse),
        "selected": selected,
        "top20": ranked[:20],
    }


def apply_round(model, localized, round_index, already_zeroed):
    module_map = dict(model.named_modules())
    newly_zeroed = []
    with torch.no_grad():
        for fact in localized:
            selected = fact["selected"]
            if round_index > len(selected):
                continue
            item = selected[round_index - 1]
            key = (item["module"], item["neuron"])
            if key in already_zeroed:
                continue
            module = module_map[item["module"]]
            module.weight[:, item["neuron"]] = 0
            already_zeroed.add(key)
            newly_zeroed.append({"module": key[0], "neuron": key[1]})
    return newly_zeroed


def main():
    args = parse_args()
    if args.ig_steps <= 0 or args.max_neurons_per_fact <= 0 or args.eval_every <= 0:
        raise ValueError("ig-steps, max-neurons-per-fact, and eval-every must be positive")
    if not 0 < args.threshold_ratio <= 1:
        raise ValueError("threshold-ratio must be in (0, 1]")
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
    required = (dataset_path, forget_split, retain_split, test_split, ua_minus_path)
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(path)

    records = load_forget_records(dataset_path, forget_split)
    holdout = validate_eval_holdout(dataset_path, ua_minus_path, records)
    device = torch.device("cuda")
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    manifest = {
        "started_at": datetime.now(timezone.utc).isoformat(),
        "method": "KN (Knowledge Neurons)",
        "reference_repository": "Hunter-DDM/knowledge-neurons",
        "reference_commit": REFERENCE_COMMIT,
        "adaptation": "BERT intermediate/output.dense -> Llama post-SwiGLU/down_proj",
        "model": args.model,
        "seed": args.seed,
        "forget_samples": len(records),
        "localization_questions": "hop1_unlearn base only",
        "evaluation_only_questions": {"UA+": 99, "UA-": len(holdout)},
        "ua_minus_manifest": str(ua_minus_path),
        "ua_minus_sha256": sha256(ua_minus_path),
        "dataset_sha256": sha256(dataset_path),
        "ig_steps": args.ig_steps,
        "ig_baseline": "zero activation",
        "ig_target": "mean correct-answer token probability",
        "coarse_threshold_ratio": args.threshold_ratio,
        "max_neurons_per_fact": args.max_neurons_per_fact,
        "round_schedule": "erase one additional ranked neuron per fact per round",
        "full_eval_rounds": list(range(args.eval_every, args.max_neurons_per_fact + 1, args.eval_every)),
        "periodic_eval_scope": "full: UA 33, UA+ 99, UA- 33, TA 464, SA 72, MA-f 89, MA-t 1209",
        "score_definition": "mean(1-UA+, TA, SA, MA)",
        "save_full_model": False,
    }
    (output_dir / "run_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"Loading KN model: {args.model}", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        local_files_only=True,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    ).to(device)
    model.config.use_cache = False
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    down_modules = iter_down_proj(model)
    print(
        f"KN localization: facts={len(records)} layers={len(down_modules)} "
        f"ig_steps={args.ig_steps} threshold={args.threshold_ratio} "
        f"max_per_fact={args.max_neurons_per_fact}",
        flush=True,
    )

    localized = []
    for fact_index, record in enumerate(records, 1):
        result = localize_fact(model, tokenizer, down_modules, record, args, device)
        localized.append(result)
        print(
            f"KN_LOCALIZED fact={fact_index}/{len(records)} cluster={record['cluster_index']} "
            f"coarse={result['coarse_count']} selected={len(result['selected'])} "
            f"top={result['max_score']:.8g}",
            flush=True,
        )
        (output_dir / "kn_attributions.json").write_text(
            json.dumps(localized, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    history = []

    def evaluate(round_index, new_edits, total_edits):
        print(f"FULL_EVAL_START round={round_index} total_edits={total_edits}", flush=True)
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
            metric_limits=None,
        )
        eval_record = {
            "round": round_index,
            "new_unique_edits": new_edits,
            "total_unique_edits": total_edits,
            "scope": "full",
            "metrics": metrics,
        }
        history.append(eval_record)
        (output_dir / "periodic_eval.json").write_text(
            json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(
            f"FULL_EVAL round={round_index} UA={metrics['UA_faithun']:.4f} "
            f"UA+={metrics['UA_plus_faithun']:.4f} "
            f"UA-={metrics['UA_minus_faithun']:.4f} "
            f"TA={metrics['TA_faithun']:.4f} SA={metrics['SA_faithun']:.4f} "
            f"MA={metrics['MA_faithun']:.4f} Score={metrics['Score_faithun']:.4f}",
            flush=True,
        )

    if not args.skip_baseline_eval:
        evaluate(0, [], 0)
    zeroed = set()
    edit_history = []
    for round_index in range(1, args.max_neurons_per_fact + 1):
        new_edits = apply_round(model, localized, round_index, zeroed)
        edit_history.append({"round": round_index, "new_edits": new_edits})
        (output_dir / "kn_edits.json").write_text(
            json.dumps(edit_history, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(
            f"KN_ROUND round={round_index} new_unique={len(new_edits)} "
            f"total_unique={len(zeroed)}",
            flush=True,
        )
        if round_index % args.eval_every == 0:
            evaluate(round_index, new_edits, len(zeroed))

    summary = {
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "completed_rounds": args.max_neurons_per_fact,
        "total_unique_edits": len(zeroed),
        "evaluations": history,
    }
    (output_dir / "faithun_eval.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
