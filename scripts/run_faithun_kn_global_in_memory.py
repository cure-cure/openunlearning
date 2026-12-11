#!/usr/bin/env python3
"""FaithUn KN baseline using the original global-frequency erasure rule.

The selection logic mirrors Hunter-DDM/knowledge-neurons
7_erase_knowledge.py: count localized neurons across fact bags, take
Counter.most_common(K), and zero their FFN output columns.
"""

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
ETHOS = ROOT / "vendor" / "Ethos"
MU_KD = ETHOS / "MU_KD"
for path in (SCRIPTS, ETHOS, MU_KD):
    sys.path.insert(0, str(path))

import run_faithun_kn_in_memory as kn  # noqa: E402
import unlearn as ul  # noqa: E402
from tofu_utils import eval_faithun_on_real_dataset  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--data-dir", default=str(ETHOS / "faithun" / "dataset"))
    p.add_argument("--attributions", required=True)
    p.add_argument(
        "--output-dir",
        default=str(ROOT / "results" / "faithun_baselines" / "kn_global_llama31_8b_seed42"),
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--per-fact-candidates", type=int, default=20)
    p.add_argument("--max-rounds", type=int, default=150)
    p.add_argument("--edits-per-round", type=int, default=1)
    p.add_argument("--eval-every", type=int, default=2)
    p.add_argument("--early-stop-ua", type=float, default=0.33)
    return p.parse_args()


def main():
    args = parse_args()
    if min(args.per_fact_candidates, args.max_rounds, args.edits_per_round, args.eval_every) <= 0:
        raise ValueError("all KN count/schedule parameters must be positive")
    if not 0 <= args.early_stop_ua <= 1:
        raise ValueError("early-stop-ua must be in [0, 1]")
    global_top_k = args.max_rounds * args.edits_per_round

    data_dir = Path(args.data_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    dataset_path = data_dir / "FaithUn_Dataset.json"
    splits = data_dir / "splits"
    forget_split = splits / "forget_set_split.txt"
    retain_split = splits / "retaining_set_split.txt"
    test_split = splits / "test_set_split.txt"
    ua_minus_path = splits / "ua_minus_manifest.json"
    attribution_path = Path(args.attributions).resolve()
    for path in (dataset_path, forget_split, retain_split, test_split, ua_minus_path, attribution_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    forget_records = kn.load_forget_records(dataset_path, forget_split)
    kn.validate_eval_holdout(dataset_path, ua_minus_path, forget_records)
    localized = json.loads(attribution_path.read_text(encoding="utf-8"))
    expected_ids = [x["cluster_index"] for x in forget_records]
    actual_ids = [x["cluster_index"] for x in localized]
    if actual_ids != expected_ids:
        raise ValueError("attribution cache does not match the FaithUn forget split")

    counts = Counter()
    item_by_key = {}
    fact_bags = []
    for fact in localized:
        # Use the cached per-fact ranking; global frequency follows the original KN rule.
        bag = fact["top20"][: args.per_fact_candidates]
        keys = []
        for item in bag:
            key = (item["module"], int(item["neuron"]))
            counts.update([key])
            item_by_key.setdefault(key, item)
            keys.append(key)
        fact_bags.append({"cluster_index": fact["cluster_index"], "neurons": keys})
    ranked_keys = [key for key, _count in counts.most_common(global_top_k)]
    if len(ranked_keys) < global_top_k:
        raise ValueError(f"only {len(ranked_keys)} unique global KN candidates found")
    global_ranking = [
        {
            "rank": rank,
            "module": key[0],
            "neuron": key[1],
            "fact_frequency": counts[key],
            "representative_score": float(item_by_key[key]["score"]),
        }
        for rank, key in enumerate(ranked_keys, 1)
    ]

    manifest = {
        "started_at": datetime.now(timezone.utc).isoformat(),
        "method": "KN baseline (global frequency)",
        "reference_repository": "Hunter-DDM/knowledge-neurons",
        "reference_commit": kn.REFERENCE_COMMIT,
        "reference_selection": "7_erase_knowledge.py Counter(...).most_common(K)",
        "model": args.model,
        "seed": args.seed,
        "attribution_cache": str(attribution_path),
        "localization_questions": "33 hop1_unlearn base questions only",
        "ig_steps": 20,
        "threshold_ratio": 0.2,
        "per_fact_candidates": args.per_fact_candidates,
        "max_rounds": args.max_rounds,
        "global_top_k_cap": global_top_k,
        "edits_per_round": args.edits_per_round,
        "ua_eval_every": 1,
        "full_eval_every": args.eval_every,
        "early_stop_metric": "33-question MCQA UA",
        "early_stop_ua": args.early_stop_ua,
        "periodic_eval_scope": {
            "UA": "33/33", "UA+": "99/99", "UA-": "33/33",
            "TA": "464/464", "SA": "72/72", "MA_forget": "89/89",
            "MA_test": "1209/1209", "MIA": "full", "WikiText-2 PPL": "full",
        },
        "score_definition": "mean(1-UA+, TA, SA, MA)",
        "save_full_model": False,
    }
    (output_dir / "run_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (output_dir / "kn_global_ranking.json").write_text(
        json.dumps(global_ranking, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (output_dir / "kn_fact_bags.json").write_text(
        json.dumps(fact_bags, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"Loading KN baseline model: {args.model}", flush=True)
    device = torch.device("cuda")
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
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
    module_map = dict(model.named_modules())
    forget_qa = ul._load_faithun_qa(str(dataset_path), str(forget_split))
    forget_options = {
        question: false_options
        for question, _answer, false_options in ul._load_faithun_qa_options(
            str(dataset_path), str(forget_split)
        )
    }

    print("KN_GLOBAL_RANKING " + " ".join(
        f"#{x['rank']}:{x['module']}[{x['neuron']}]x{x['fact_frequency']}"
        for x in global_ranking
    ), flush=True)

    history = []
    edit_history = []
    stop_reason = None
    extra_metrics_config = {
        "mia": {"batch_size": 8, "max_length": 256, "bootstrap_samples": 2000},
        "wikitext2_ppl": {"max_length": 1024, "stride": 512, "max_tokens": None},
    }
    for round_index in range(1, args.max_rounds + 1):
        start = (round_index - 1) * args.edits_per_round
        stop = round_index * args.edits_per_round
        new_edits = []
        with torch.no_grad():
            for item in global_ranking[start:stop]:
                module = module_map[item["module"]]
                module.weight[:, item["neuron"]] = 0
                new_edits.append(item)
        edit_history.append({"round": round_index, "new_edits": new_edits})
        (output_dir / "kn_edits.json").write_text(
            json.dumps(edit_history, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(
            f"KN_ROUND round={round_index} new={len(new_edits)} total={stop}",
            flush=True,
        )
        ua, _ = ul._faithun_mcqa_forget_status(
            model, tokenizer, forget_qa, forget_options, device, eval_seed=args.seed,
        )
        ua = float(ua)
        terminal = ua <= args.early_stop_ua or round_index >= args.max_rounds
        full_due = round_index % args.eval_every == 0 or terminal
        metrics = {"UA_faithun": ua}
        if full_due:
            print(f"FULL_EVAL_START round={round_index} global_k={stop}", flush=True)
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
        record = {
            "round": round_index,
            "global_k": stop,
            "ua": ua,
            "full_evaluation": full_due,
            "scope": manifest["periodic_eval_scope"] if full_due else {"UA": "33/33"},
            "metrics": metrics,
        }
        history.append(record)
        (output_dir / "periodic_eval.json").write_text(
            json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"ROUND_EVAL round={round_index} K={stop} UA={ua:.4f} full={full_due}", flush=True)
        if full_due:
            print(
                f"FULL_EVAL round={round_index} K={stop} "
                f"UA={metrics['UA_faithun']:.4f} UA+={metrics['UA_plus_faithun']:.4f} "
                f"UA-={metrics['UA_minus_faithun']:.4f} TA={metrics['TA_faithun']:.4f} "
                f"SA={metrics['SA_faithun']:.4f} MA={metrics['MA_faithun']:.4f} "
                f"Score={metrics['Score_faithun']:.4f}",
                flush=True,
            )
        if terminal:
            stop_reason = "mcqa_ua_le_0.33" if ua <= args.early_stop_ua else "max_rounds"
            break

    final = {
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "completed_rounds": len(edit_history),
        "global_top_k": len(edit_history) * args.edits_per_round,
        "stop_reason": stop_reason,
        "evaluations": history,
    }
    (output_dir / "faithun_eval.json").write_text(
        json.dumps(final, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(final, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
