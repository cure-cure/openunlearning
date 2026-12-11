#!/usr/bin/env python3
"""Probe: SCL query modes — prefix vs diverse (wording AND language).

Compares per-slot KN overlap (geometry) and soft_freq_cont AdamW selectivity.
SUPPORT_DIVERSE if diverse soft_freq_cont beats prefix on Δf (same budget)
and mean pairwise Jaccard of hard top masks is lower (routes more split).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from typing import Dict, List, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import unlearn as ul  # noqa: E402
import probe_ql_soft_coverage as base  # noqa: E402


def pairwise_jaccard(masks: List[Dict[str, torch.Tensor]]) -> float:
    if len(masks) < 2:
        return 1.0
    vals = []
    for i in range(len(masks)):
        for j in range(i + 1, len(masks)):
            inter = union = 0.0
            for name in masks[i]:
                a = masks[i][name].float() > 0.5
                b = masks[j][name].float() > 0.5
                inter += float((a & b).sum().item())
                union += float((a | b).sum().item())
            vals.append(inter / max(union, 1.0))
    return sum(vals) / max(len(vals), 1)


def build_per_slot(
    model, tok, forget_flat, pool, device, top_frac, batch, seed, mode: str, n_slots=4
):
    per_masks = []
    examples = []
    for tidx in range(n_slots):
        qa_i = []
        for q, a in forget_flat:
            variants = ul._klue_scl_query_variants(q, mode=mode)
            qa_i.append((variants[tidx % len(variants)], a))
        if tidx == 0:
            examples = [qa_i[0][0], qa_i[min(1, len(qa_i) - 1)][0]]
        sc = base.attribution_for_qa(
            model, tok, qa_i, device, 256, batch, pool, 10.0, 5, seed + tidx
        )
        per_masks.append(base.top_mask(sc, top_frac))
    soft = ul._klue_soft_freq_cont_masks(per_masks)
    return per_masks, soft, examples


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
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    faithun_dir = os.path.dirname(os.path.abspath(args.faithun))
    forget_split = os.path.join(faithun_dir, "splits", "forget_set_split.txt")
    retain_split = os.path.join(faithun_dir, "splits", "retaining_set_split.txt")
    forget_qa = ul._load_faithun_qa(args.faithun, forget_split)[: args.max_facts]
    retain = ul._load_faithun_qa(args.faithun, retain_split)[: args.max_retain]

    tok = AutoTokenizer.from_pretrained(args.model)
    tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16)
    model.config.use_cache = False
    model.to(device)

    print("Building SCL diverse cache (EN rephrase + ZH + ES)...")
    ul._setup_scl_diverse_cache(model, tok, [q for q, _ in forget_qa], device)

    for n, p in model.named_parameters():
        p.requires_grad = ul._klue_is_ffn_down_name(n)

    pool = [q for q, _ in forget_qa] + [q for q, _ in retain]
    print(f"SCL-diverse-probe: facts={len(forget_qa)} retain={len(retain)}")

    # Show sample variants
    sample_q = forget_qa[0][0]
    print("sample prefix:", ul._klue_scl_query_variants(sample_q, "prefix"))
    print("sample diverse:", ul._klue_scl_query_variants(sample_q, "diverse"))

    state0 = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    results = {}

    for mode in ("prefix", "diverse"):
        model.load_state_dict(state0, strict=True)
        model.to(device)
        for n, p in model.named_parameters():
            p.requires_grad = ul._klue_is_ffn_down_name(n)

        per_masks, soft, examples = build_per_slot(
            model, tok, forget_qa, pool, device, args.top_frac,
            args.batch_size, args.seed, mode,
        )
        jac = pairwise_jaccard(per_masks)
        dens = base.mask_density(soft)
        print(f"\n[{mode}] mean pairwise Jaccard={jac:.4f} soft_mean_gate={dens:.4f}")
        print(f"  example slots: {examples}")

        df, dr, f0, r0, n_upd = base.apply_masked_garet_step(
            model, tok, soft,
            forget_qa[:12], retain[:16],
            device, 256, args.lr, 0.7, 1.0,
            steps=args.steps, batch_size=args.batch_size,
        )
        ratio = df / (abs(dr) + 1e-8)
        if df > 0.05 and ratio >= 2.0:
            tag = "SELECTIVE"
        elif df > 0.05 and df > dr:
            tag = "WEAK_SELECTIVE"
        elif df > 0.05:
            tag = "NONSELECTIVE"
        else:
            tag = "NO_FORGET"
        results[mode] = {
            "jaccard": jac,
            "soft_density": dens,
            "delta_f": df,
            "delta_r": dr,
            "ratio": ratio,
            "n_upd": n_upd,
            "tag": tag,
            "examples": examples,
        }
        print(f"  {mode}: Δf={df:.4f} Δr={dr:.4f} ratio={ratio:.2f} → {tag}")

    pref, div = results["prefix"], results["diverse"]
    geom_better = div["jaccard"] + 0.02 < pref["jaccard"]
    forget_better = div["delta_f"] > pref["delta_f"] + 0.05
    if geom_better and forget_better and div["tag"] in ("SELECTIVE", "WEAK_SELECTIVE"):
        verdict = "SUPPORT_DIVERSE"
        msg = "Diverse (wording+language) splits routes more and forgets more than prefix → FaithUn trial."
    elif geom_better or forget_better:
        verdict = "WEAK_SUPPORT_DIVERSE"
        msg = "Partial win for diverse; optional FaithUn ablation vs prefix SCL."
    else:
        verdict = "REJECT_DIVERSE"
        msg = "Diverse not clearly better than prefix on geometry/forget — retune generation."

    out = {"verdict": verdict, "message": msg, "results": results}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"\nVERDICT: {verdict}\n{msg}\nSaved {args.out}")


if __name__ == "__main__":
    main()
