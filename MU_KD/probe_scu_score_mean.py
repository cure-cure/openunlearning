#!/usr/bin/env python3
"""Probe: SCU score_mean (I-score weighted coverage) vs soft freq_cont.

After SCU-Dual REJECT: keep multi-query coverage but use continuous I-scores
instead of hard top-ρ membership counts.

SUPPORT_SCORE if score_mean beats soft on Δf_routes (≥1.05×) without much
worse retain, or better selectivity ratio / base-q forget.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import unlearn as ul  # noqa: E402
import probe_ql_soft_coverage as base  # noqa: E402


def build_slots(model, tok, forget_flat, pool, device, top_frac, batch, seed, mode, n_slots=4):
    per_masks, per_scores = [], []
    for tidx in range(n_slots):
        qa_i = []
        for q, a in forget_flat:
            variants = ul._klue_scl_query_variants(q, mode=mode)
            qa_i.append((variants[tidx % len(variants)], a))
        sc = base.attribution_for_qa(
            model, tok, qa_i, device, 256, batch, pool, 10.0, 5, seed + tidx
        )
        per_scores.append(sc)
        per_masks.append(base.top_mask(sc, top_frac))
    return per_masks, per_scores


def expand_routes(forget_qa, mode: str, n_slots: int = 4):
    out = []
    for q, a in forget_qa:
        vs = ul._klue_scl_query_variants(q, mode=mode)
        for t in range(n_slots):
            out.append((vs[t % len(vs)], a))
    return out


def dens(masks):
    if not masks:
        return 0.0
    return sum(float(m.float().mean()) for m in masks.values()) / len(masks)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--faithun", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max_facts", type=int, default=12)
    ap.add_argument("--max_retain", type=int, default=24)
    ap.add_argument("--top_frac", type=float, default=0.05)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--query_mode", type=str, default="diverse", choices=["prefix", "diverse"])
    ap.add_argument("--gate_power", type=float, default=1.0)
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    faithun_dir = os.path.dirname(os.path.abspath(args.faithun))
    forget_split = os.path.join(faithun_dir, "splits", "forget_set_split.txt")
    retain_split = os.path.join(faithun_dir, "splits", "retaining_set_split.txt")
    forget_qa = ul._load_faithun_qa(args.faithun, forget_split)[: args.max_facts]
    retain = ul._load_faithun_qa(args.faithun, retain_split)[: args.max_retain]
    multi = ul._load_faithun_multi_qa(args.faithun, forget_split, n_queries=4)
    dataset_alts = {}
    for qs, _a in multi:
        if qs:
            dataset_alts[qs[0]] = list(qs[1:])

    tok = AutoTokenizer.from_pretrained(args.model)
    tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16)
    model.config.use_cache = False
    model.to(device)

    if args.query_mode == "diverse":
        print("Building SCL diverse cache...")
        ul._setup_scl_diverse_cache(
            model, tok, [q for q, _ in forget_qa], device, dataset_alts=dataset_alts
        )

    for n, p in model.named_parameters():
        p.requires_grad = ul._klue_is_ffn_down_name(n)

    pool = [q for q, _ in forget_qa] + [q for q, _ in retain]
    routes = expand_routes(forget_qa, args.query_mode)
    print(f"SCU-score-probe: facts={len(forget_qa)} routes={len(routes)}")

    per_masks, per_scores = build_slots(
        model, tok, forget_qa, pool, device, args.top_frac,
        args.batch_size, args.seed, args.query_mode,
    )
    soft = ul._klue_soft_freq_cont_masks(
        per_masks, gate_power=args.gate_power, harden=False, top_frac=args.top_frac
    )
    score = ul._klue_soft_score_mean_masks(
        per_scores, gate_power=args.gate_power, top_frac=args.top_frac
    )

    state0 = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    results = {}
    for name, masks in (("soft", soft), ("score_mean", score)):
        model.load_state_dict(state0, strict=True)
        model.to(device)
        for n, p in model.named_parameters():
            p.requires_grad = ul._klue_is_ffn_down_name(n)
        df, dr, _, _, n_upd = base.apply_masked_garet_step(
            model, tok, masks, routes, retain, device, 256, args.lr, 0.7, 1.0,
            steps=args.steps, batch_size=args.batch_size,
        )
        model.load_state_dict(state0, strict=True)
        model.to(device)
        for n, p in model.named_parameters():
            p.requires_grad = ul._klue_is_ffn_down_name(n)
        df_b, dr_b, _, _, n_b = base.apply_masked_garet_step(
            model, tok, masks, forget_qa, retain, device, 256, args.lr, 0.7, 1.0,
            steps=args.steps, batch_size=args.batch_size,
        )
        results[name] = {
            "mean_gate": dens(masks),
            "delta_f_routes": df,
            "delta_r_routes": dr,
            "ratio_routes": df / (abs(dr) + 1e-8),
            "n_upd_routes": n_upd,
            "delta_f_base": df_b,
            "delta_r_base": dr_b,
            "ratio_base": df_b / (abs(dr_b) + 1e-8),
            "n_upd_base": n_b,
        }
        r = results[name]
        print(
            f"  [{name}] dens={r['mean_gate']:.4f} "
            f"Δf_r={df:.4f} Δr={dr:.4f} | Δf_b={df_b:.4f} Δr_b={dr_b:.4f}"
        )

    soft_r, sc_r = results["soft"], results["score_mean"]
    better_f = sc_r["delta_f_routes"] >= soft_r["delta_f_routes"] * 1.05
    ok_r = sc_r["delta_r_routes"] <= soft_r["delta_r_routes"] * 1.2 + 1e-6
    better_ratio = sc_r["ratio_routes"] >= soft_r["ratio_routes"] * 1.05
    better_base = sc_r["delta_f_base"] >= soft_r["delta_f_base"] * 1.05 and (
        sc_r["delta_r_base"] <= soft_r["delta_r_base"] * 1.2 + 1e-6
    )
    if (better_f and ok_r) or better_ratio or better_base:
        verdict = "SUPPORT_SCORE"
    elif sc_r["delta_f_routes"] >= soft_r["delta_f_routes"] * 0.95 and ok_r:
        verdict = "TIE"
    else:
        verdict = "REJECT_SCORE"

    out = {
        "verdict": verdict,
        "query_mode": args.query_mode,
        "gate_power": args.gate_power,
        "n_facts": len(forget_qa),
        "results": results,
        "criteria": {
            "better_forget_routes": better_f,
            "not_worse_retain": ok_r,
            "better_ratio": better_ratio,
            "better_base": better_base,
        },
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nVERDICT: {verdict}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
