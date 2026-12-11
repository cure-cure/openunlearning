#!/usr/bin/env python3
"""Evaluate several scalar multiples of a saved ZSRE RMU parameter delta."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
PERMU = ROOT / "PERMU-main"
SRC = ROOT / "src"
ETHOS = ROOT / "vendor" / "Ethos"
MU_KD = ETHOS / "MU_KD"
for path in (SRC, ETHOS, MU_KD, PERMU):
    sys.path.insert(0, str(path))

from run_zsre_rmu_in_memory import (  # noqa: E402
    activation_distance_diagnostics,
    answer_margin_diagnostics,
    get_decoder_layers,
)
from trainer.utils import seed_everything  # noqa: E402
from zsre_klue_scu.data import load_task, write_json  # noqa: E402
from zsre_klue_scu.extra_metrics import evaluate_extra_metrics  # noqa: E402
from zsre_klue_scu.faithun import (  # noqa: E402
    attach_model_utility,
    evaluate_faithun_records,
    load_faithun_records,
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--delta", required=True)
    parser.add_argument("--baseline-eval-json", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--data-root", default=str(PERMU / "data" / "ZSRE")
    )
    parser.add_argument(
        "--records",
        default=str(PERMU / "data" / "ZSRE" / "faithun_eval" / "subject_replace.json"),
    )
    parser.add_argument("--task", default="subject_replace")
    parser.add_argument("--scales", nargs="+", type=float, required=True)
    parser.add_argument("--module-layer", type=int, default=10)
    parser.add_argument("--steering-coeff", type=float, default=3.0)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-seq-length", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--diagnostics", action="store_true")
    return parser.parse_args()


def scale_label(scale):
    return f"{scale:g}".replace("-", "m").replace(".", "p")


@torch.no_grad()
def main():
    args = parse_args()
    seed_everything(args.seed)
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    baseline = json.loads(Path(args.baseline_eval_json).read_text(encoding="utf-8"))
    baseline_summary = {
        name: dict(values) for name, values in baseline["summary"].items()
    }
    task = load_task(Path(args.data_root).resolve(), args.task)
    forget_qa = task.base_qa("forget")
    retain_qa = task.base_qa("retain")
    records = load_faithun_records(Path(args.records).resolve())

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    device = torch.device("cuda")
    print("Loading evaluation and reference models...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, torch_dtype=torch.bfloat16
    ).to(device)
    ref_model = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, torch_dtype=torch.bfloat16
    ).to(device)
    model.config.use_cache = False
    ref_model.config.use_cache = False
    model.eval()
    ref_model.eval()

    payload = torch.load(args.delta, map_location="cpu", weights_only=True)
    delta = payload["state_dict"]
    model_params = dict(model.named_parameters())
    ref_params = dict(ref_model.named_parameters())
    missing = set(delta) - set(model_params)
    if missing:
        raise ValueError(f"delta parameters missing from model: {sorted(missing)}")

    layers = get_decoder_layers(model)
    ref_layers = get_decoder_layers(ref_model)
    model_module = layers[args.module_layer]
    ref_module = ref_layers[args.module_layer]
    random_vector = torch.rand(1, 1, model.config.hidden_size)
    control_vec = random_vector / torch.norm(random_vector) * args.steering_coeff
    aggregate = []

    for scale in args.scales:
        print(f"\n=== DELTA SCALE {scale:g} ===", flush=True)
        for name, value in delta.items():
            model_params[name].copy_(
                ref_params[name] + value.to(device=device, dtype=ref_params[name].dtype) * scale
            )
        result = evaluate_faithun_records(model, tokenizer, records)
        attach_model_utility(
            result,
            baseline_summary,
            {
                "kind": "target_model_epoch_0",
                "target_model": args.model,
                "epoch": 0,
            },
        )
        result["extra_metrics"] = evaluate_extra_metrics(model, tokenizer, task)
        if args.diagnostics:
            result["diagnostics"] = {
                "answer_margins": answer_margin_diagnostics(
                    result["records"], baseline["records"]
                ),
                "activation_distances": activation_distance_diagnostics(
                    model,
                    ref_model,
                    tokenizer,
                    model_module,
                    ref_module,
                    control_vec,
                    forget_qa,
                    retain_qa,
                    args.batch_size,
                    args.max_seq_length,
                    device,
                ),
            }
        result["metadata"] = {
            "method": "RMU-delta-scale",
            "scale": scale,
            "delta": str(Path(args.delta).resolve()),
            "target_model": args.model,
            "completed_at": datetime.now(timezone.utc).isoformat(),
        }
        result_path = output_dir / f"faithun_eval_scale_{scale_label(scale)}.json"
        write_json(result_path, result)
        row = {
            "scale": scale,
            "result": str(result_path),
            "summary": result["summary"],
            "model_utility": result["model_utility"],
            "extra_metrics": result["extra_metrics"],
        }
        if args.diagnostics:
            row["diagnostics"] = result["diagnostics"]
        aggregate.append(row)
        write_json(output_dir / "delta_scale_scan.json", aggregate)
        print(
            "SCALE_RESULT "
            f"scale={scale:g} "
            + " ".join(
                f"{name}={values['accuracy']:.6f}"
                for name, values in result["summary"].items()
                if values.get("accuracy") is not None
            ),
            flush=True,
        )
        print(
            f"MODEL_UTILITY scale={scale:g} value={result['model_utility']['value']:.6f}",
            flush=True,
        )

    print(json.dumps(aggregate, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
