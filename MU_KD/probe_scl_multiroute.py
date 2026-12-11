#!/usr/bin/env python3
"""Probe: SCL soft mask + single-route vs multi-route GAret.

Claim: Soft coverage only changes *where* we update; K_I also needs ascent on
Dynamic-KN routes. Compare:
  - single: base q only
  - mr_all: mean CE over all SCL neighbors (can dilute)
  - mr_sample: 1 random neighbor/fact/step (matched batch size)

Eval Δf on base-q and on all-route expanded set (proxy for UA‡).

Verdict:
  SUPPORT_MR  if best MR SELECTIVE and beats single on route-Δf (retain ok)
  WEAK        marginal
  REJECT_MR   no MR advantage
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from typing import Dict, List

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import unlearn as ul  # noqa: E402


def soft_freq_cont(per_masks, power: float = 1.0):
    return ul._klue_soft_freq_cont_masks(per_masks, gate_power=power, harden=False)


def _mask_for_param(name: str, param_masks: Dict[str, torch.Tensor]):
    if name in param_masks:
        return param_masks[name]
    for k, m in param_masks.items():
        if name.endswith(k) or k.endswith(name) or name.replace(".weight", "") == k:
            return m
    return None


@torch.no_grad()
def ce_mean(model, tok, qa, device, max_len, batch_size=4):
    model.eval()
    total, n = 0.0, 0
    for i in range(0, len(qa), batch_size):
        chunk = qa[i : i + batch_size]
        batch = ul._klue_build_answer_batch(
            tok, [q for q, _ in chunk], [a for _, a in chunk], device, max_len
        )
        loss = model(**batch).loss
        if loss is not None and torch.isfinite(loss):
            total += float(loss.item()) * len(chunk)
            n += len(chunk)
    return total / max(n, 1)


def apply_garet(
    model,
    tok,
    param_masks,
    forget_qa,
    retain_qa,
    device,
    max_len,
    lr,
    lam_f,
    lam_r,
    steps,
    batch_size,
    route_mode: str,
    query_mode: str,
):
    """route_mode: none | all | sample"""
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    model.train()
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.eval()

    retain_cycle = retain_qa if retain_qa else forget_qa
    n_upd = 0
    for s in range(steps):
        start = (s * batch_size) % max(len(forget_qa), 1)
        f_chunk = forget_qa[start : start + batch_size]
        if len(f_chunk) < batch_size:
            f_chunk = forget_qa[:batch_size]
        r_chunk = [
            retain_cycle[(s * batch_size + j) % len(retain_cycle)] for j in range(len(f_chunk))
        ]
        if route_mode == "none":
            f_train = f_chunk
        else:
            f_train = ul._scl_expand_multi_route_qa(
                f_chunk, mode=query_mode, strategy=route_mode
            )
        f_batch = ul._klue_build_answer_batch(
            tok, [q for q, _ in f_train], [a for _, a in f_train], device, max_len
        )
        r_batch = ul._klue_build_answer_batch(
            tok, [q for q, _ in r_chunk], [a for _, a in r_chunk], device, max_len
        )
        f_loss = model(**f_batch).loss
        r_loss = model(**r_batch).loss
        if f_loss is None or r_loss is None or not torch.isfinite(f_loss) or not torch.isfinite(r_loss):
            continue
        loss = -float(lam_f) * f_loss + float(lam_r) * r_loss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        step_upd = 0
        for n, p in model.named_parameters():
            if p.grad is None:
                continue
            mask = _mask_for_param(n, param_masks)
            if mask is None:
                p.grad = None
                continue
            mask = mask.to(device=p.grad.device, dtype=p.grad.dtype)
            if p.grad.dim() == 2 and mask.numel() == p.grad.shape[1]:
                p.grad.data.mul_(mask.unsqueeze(0))
                step_upd += 1
            elif p.grad.dim() == 1 and mask.numel() == p.grad.shape[0]:
                p.grad.data.mul_(mask)
                step_upd += 1
            else:
                p.grad = None
        opt.step()
        n_upd = step_upd
    return n_upd


def tag_of(df, dr, n_upd):
    if n_upd == 0:
        return "NO_UPDATE"
    ratio = df / (abs(dr) + 1e-8)
    if df > 0.05 and ratio >= 2.0:
        return "SELECTIVE"
    if df > 0.05 and df > dr:
        return "WEAK_SELECTIVE"
    if df > 0.05:
        return "NONSELECTIVE"
    return "NO_FORGET"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--faithun", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max_facts", type=int, default=16)
    ap.add_argument("--max_retain", type=int, default=32)
    ap.add_argument("--top_frac", type=float, default=0.05)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--steps", type=int, default=80)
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
    multi = ul._load_faithun_multi_qa(args.faithun, forget_split, n_queries=4)[: args.max_facts]
    retain = ul._load_faithun_qa(args.faithun, retain_split)[: args.max_retain]
    forget_flat = [(qs[0], a) for qs, a in multi]
    pool = [qs[0] for qs, _ in multi] + [q for q, _ in retain]
    dataset_alts = {qs[0]: list(qs[1:]) for qs, _ in multi if qs}

    tok = AutoTokenizer.from_pretrained(args.model)
    tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16)
    model.config.use_cache = False
    model.to(device)
    for n, p in model.named_parameters():
        p.requires_grad = ul._klue_is_ffn_down_name(n)

    if args.query_mode == "diverse":
        print("building diverse cache...")
        ul._setup_scl_diverse_cache(
            model, tok, [q for q, _ in forget_flat], device, dataset_alts=dataset_alts
        )

    print(f"SCL-MR probe: facts={len(multi)} mode={args.query_mode} γ={args.gate_power}")
    per_masks = []
    for tidx in range(4):
        qa_t = []
        for q, a in forget_flat:
            vs = ul._klue_scl_query_variants(q, mode=args.query_mode)
            qa_t.append((vs[tidx % len(vs)], a))
        print(f"  attrib slot {tidx+1}/4 ...")
        sc = ul._klue_attribution_scores(
            model, tok, qa_t, device, 256, args.batch_size, pool, 10.0, 5, args.seed + tidx
        )
        per_masks.append(ul._klue_global_top_masks(sc, args.top_frac, per_layer=True))

    module_masks = soft_freq_cont(per_masks, power=args.gate_power)
    param_masks = ul._klue_remap_module_masks_to_params(model, module_masks)
    dens = sum(float(m.float().mean()) for m in param_masks.values()) / max(len(param_masks), 1)
    print(f"  soft mask mean_gate={dens:.4f} layers={len(param_masks)}")

    state0 = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    eval_f = forget_flat[:12]
    eval_r = retain[:16]
    eval_routes = ul._scl_expand_multi_route_qa(eval_f, mode=args.query_mode, strategy="all")
    results = {}

    for name, route_mode in (
        ("single_route", "none"),
        ("multi_route_all", "all"),
        ("multi_route_sample", "sample"),
    ):
        model.load_state_dict(state0, strict=True)
        model.to(device)
        for n, p in model.named_parameters():
            p.requires_grad = ul._klue_is_ffn_down_name(n)
        f0 = ce_mean(model, tok, eval_f, device, 256, args.batch_size)
        fr0 = ce_mean(model, tok, eval_routes, device, 256, args.batch_size)
        r0 = ce_mean(model, tok, eval_r, device, 256, args.batch_size)
        n_upd = apply_garet(
            model, tok, param_masks, eval_f, eval_r, device, 256,
            args.lr, 0.7, 1.0, args.steps, args.batch_size, route_mode, args.query_mode,
        )
        f1 = ce_mean(model, tok, eval_f, device, 256, args.batch_size)
        fr1 = ce_mean(model, tok, eval_routes, device, 256, args.batch_size)
        r1 = ce_mean(model, tok, eval_r, device, 256, args.batch_size)
        df, dfr, dr = f1 - f0, fr1 - fr0, r1 - r0
        tag = tag_of(dfr, dr, n_upd)  # judge on route-CE (UA‡ proxy)
        results[name] = {
            "delta_f_base": df,
            "delta_f_routes": dfr,
            "delta_r": dr,
            "ratio_routes": dfr / (abs(dr) + 1e-8),
            "ce_f0": f0,
            "ce_fr0": fr0,
            "ce_r0": r0,
            "n_upd": n_upd,
            "tag": tag,
            "mean_gate": dens,
        }
        print(
            f"  {name}: Δf_base={df:.4f} Δf_routes={dfr:.4f} Δr={dr:.4f} "
            f"ratio={results[name]['ratio_routes']:.2f} → {tag}"
        )

    sr = results["single_route"]
    best_name = max(
        ("multi_route_all", "multi_route_sample"),
        key=lambda k: results[k]["delta_f_routes"],
    )
    best = results[best_name]
    if (
        best["tag"] in ("SELECTIVE", "WEAK_SELECTIVE")
        and best["delta_f_routes"] > sr["delta_f_routes"] + 0.05
        and best["delta_r"] <= sr["delta_r"] + 0.05
    ):
        verdict = "SUPPORT_MR"
        msg = (
            f"{best_name} beats single on route-Δf under same soft mask → FaithUn "
            f"(prefer --scl_route_strategy {best_name.split('_')[-1]})."
        )
    elif best["delta_f_routes"] > sr["delta_f_routes"] + 0.01 and best["tag"] != "NO_FORGET":
        verdict = "WEAK_SUPPORT_MR"
        msg = f"{best_name} slightly stronger on routes; optional FaithUn ablation."
    else:
        verdict = "REJECT_MR"
        msg = "No multi-route advantage on route-CE — skip FaithUn for MR; try subspace erase."

    out = {
        "verdict": verdict,
        "message": msg,
        "best_mr": best_name,
        "results": results,
        "query_mode": args.query_mode,
        "gate_power": args.gate_power,
        "max_facts": len(multi),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nVERDICT: {verdict}\n{msg}\nSaved {args.out}")


if __name__ == "__main__":
    main()
