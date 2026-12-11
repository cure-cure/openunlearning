#!/usr/bin/env python3
"""Probe: Under QL, should K_I use coverage and K_C use intersection?

Hypothesis (H):
  - K_I facts (low cross-query KN overlap): intersect under-forgets on
    multi-query CE; soft coverage / union forgets more.
  - K_C facts (high overlap): intersect is enough (≈ coverage) and more
    selective than union.

Protocol:
  1. Per fact: 4 query slots → top-ρ masks → mean pairwise Jaccard (= CS proxy)
  2. Split facts by median Jaccard → K_I (low) / K_C (high)
  3. Within each split, build masks: single / intersect / union / soft_freq_cont
  4. Same soft-aligned AdamW masked GAret; eval ΔCE on route-expanded forget
     and on retain.

Verdict:
  SUPPORT_PREMISE  if K_I: coverage>union/soft >> intersect on Δf_routes
                   AND K_C: intersect not much worse than soft (or better ratio)
  PARTIAL          if only one side holds
  REJECT_PREMISE   if K_I intersect ≥ coverage, or pattern inverted
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import unlearn as ul  # noqa: E402


def jaccard(a: torch.Tensor, b: torch.Tensor) -> float:
    a = a.float().reshape(-1) > 0.5
    b = b.float().reshape(-1) > 0.5
    inter = (a & b).sum().item()
    union = (a | b).sum().item()
    return float(inter) / float(union + 1e-8)


def mean_pairwise_jaccard(masks: List[Dict[str, torch.Tensor]]) -> float:
    """Average Jaccard across query pairs, averaged over layers."""
    if len(masks) < 2:
        return 1.0
    names = list(masks[0].keys())
    vals = []
    for name in names:
        for i in range(len(masks)):
            for j in range(i + 1, len(masks)):
                vals.append(jaccard(masks[i][name], masks[j][name]))
    return sum(vals) / max(len(vals), 1)


def mask_ops(per_masks: List[Dict[str, torch.Tensor]], top_frac: float):
    names = per_masks[0].keys()
    single = {n: per_masks[0][n].float() for n in names}
    inter = {}
    union = {}
    soft = {}
    kq = float(len(per_masks))
    for n in names:
        m = per_masks[0][n].float().clone()
        u = per_masks[0][n].float().clone()
        acc = per_masks[0][n].float().clone()
        for other in per_masks[1:]:
            m = m * other[n].float()
            u = torch.clamp(u + other[n].float(), max=1.0)
            acc = acc + other[n].float()
        inter[n] = m
        union[n] = u
        soft[n] = acc / kq
    return {"single": single, "intersect": inter, "union": union, "soft_freq_cont": soft}


def dens(masks: Dict[str, torch.Tensor]) -> float:
    if not masks:
        return 0.0
    return sum(float(m.float().mean()) for m in masks.values()) / len(masks)


def remap(model, module_masks):
    return ul._klue_remap_module_masks_to_params(model, module_masks)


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
        if not chunk:
            continue
        batch = ul._klue_build_answer_batch(
            tok, [q for q, _ in chunk], [a for _, a in chunk], device, max_len
        )
        loss = model(**batch).loss
        if loss is not None and torch.isfinite(loss):
            total += float(loss.item()) * len(chunk)
            n += len(chunk)
    return total / max(n, 1)


def apply_garet(model, tok, param_masks, forget_qa, retain_qa, device, max_len, lr, steps, bs):
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    model.train()
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.eval()
    retain_cycle = retain_qa if retain_qa else forget_qa
    n_upd = 0
    for s in range(steps):
        start = (s * bs) % max(len(forget_qa), 1)
        f_chunk = forget_qa[start : start + bs]
        if len(f_chunk) < bs:
            f_chunk = forget_qa[:bs]
        r_chunk = [retain_cycle[(s * bs + j) % len(retain_cycle)] for j in range(len(f_chunk))]
        f_batch = ul._klue_build_answer_batch(
            tok, [q for q, _ in f_chunk], [a for _, a in f_chunk], device, max_len
        )
        r_batch = ul._klue_build_answer_batch(
            tok, [q for q, _ in r_chunk], [a for _, a in r_chunk], device, max_len
        )
        f_loss = model(**f_batch).loss
        r_loss = model(**r_batch).loss
        if f_loss is None or r_loss is None or not torch.isfinite(f_loss) or not torch.isfinite(r_loss):
            continue
        loss = -0.7 * f_loss + 1.0 * r_loss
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


def expand_routes(flat_qa: List[Tuple[str, str]], multi: List[Tuple[List[str], str]]):
    """Map base-q facts back to all available queries for that answer."""
    by_base = {qs[0]: qs for qs, _ in multi if qs}
    out = []
    for q, a in flat_qa:
        qs = by_base.get(q, [q])
        for qq in qs:
            out.append((qq, a))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--faithun", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max_facts", type=int, default=24)
    ap.add_argument("--max_retain", type=int, default=32)
    ap.add_argument("--top_frac", type=float, default=0.05)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n_queries", type=int, default=4)
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    faithun_dir = os.path.dirname(os.path.abspath(args.faithun))
    forget_split = os.path.join(faithun_dir, "splits", "forget_set_split.txt")
    retain_split = os.path.join(faithun_dir, "splits", "retaining_set_split.txt")
    multi = ul._load_faithun_multi_qa(args.faithun, forget_split, n_queries=args.n_queries)[
        : args.max_facts
    ]
    retain = ul._load_faithun_qa(args.faithun, retain_split)[: args.max_retain]
    pool = [qs[0] for qs, _ in multi] + [q for q, _ in retain]

    tok = AutoTokenizer.from_pretrained(args.model)
    tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16)
    model.config.use_cache = False
    model.to(device)
    for n, p in model.named_parameters():
        p.requires_grad = ul._klue_is_ffn_down_name(n)

    n_q = min(args.n_queries, min(len(qs) for qs, _ in multi))
    print(f"KI/KC probe: facts={len(multi)} n_q={n_q} top_frac={args.top_frac}")

    # Per-fact attribution (correct CS / Jaccard)
    fact_jacc = []
    per_fact_slot_masks: List[List[Dict[str, torch.Tensor]]] = []
    for fi, (qs, a) in enumerate(multi):
        slot_masks = []
        for qi in range(n_q):
            sc = ul._klue_attribution_scores(
                model,
                tok,
                [(qs[qi], a)],
                device,
                256,
                1,
                pool,
                10.0,
                5,
                args.seed + 100 * fi + qi,
            )
            slot_masks.append(ul._klue_global_top_masks(sc, args.top_frac, per_layer=True))
        jac = mean_pairwise_jaccard(slot_masks)
        fact_jacc.append(jac)
        per_fact_slot_masks.append(slot_masks)
        print(f"  fact {fi}: Jaccard={jac:.4f}  q0={qs[0][:50]}")

    med = sorted(fact_jacc)[len(fact_jacc) // 2]
    ki_idx = [i for i, j in enumerate(fact_jacc) if j < med]
    kc_idx = [i for i, j in enumerate(fact_jacc) if j >= med]
    # ensure non-empty
    if not ki_idx:
        ki_idx = [i for i, _ in sorted(enumerate(fact_jacc), key=lambda t: t[1])[: max(1, len(multi)//2)]]
    if not kc_idx:
        kc_idx = [i for i, _ in sorted(enumerate(fact_jacc), key=lambda t: -t[1])[: max(1, len(multi)//2)]]

    print(f"  median Jaccard={med:.4f}  |K_I|={len(ki_idx)}  |K_C|={len(kc_idx)}")
    print(f"  K_I mean J={sum(fact_jacc[i] for i in ki_idx)/len(ki_idx):.4f}")
    print(f"  K_C mean J={sum(fact_jacc[i] for i in kc_idx)/len(kc_idx):.4f}")

    def aggregate_slot_masks(indices: List[int]) -> List[Dict[str, torch.Tensor]]:
        """OR-accumulate per-slot masks across facts in the split (module space)."""
        out_slots = []
        for qi in range(n_q):
            acc = None
            for fi in indices:
                m = per_fact_slot_masks[fi][qi]
                if acc is None:
                    acc = {n: t.float().clone() for n, t in m.items()}
                else:
                    for n, t in m.items():
                        acc[n] = torch.clamp(acc[n] + t.float(), max=1.0)
            out_slots.append(acc)
        return out_slots

    state0 = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    results = {"median_jaccard": med, "fact_jaccard": fact_jacc, "splits": {}, "trials": {}}

    for split_name, indices in (("K_I", ki_idx), ("K_C", kc_idx)):
        slot_masks = aggregate_slot_masks(indices)
        ops = mask_ops(slot_masks, args.top_frac)
        forget_flat = [(multi[i][0][0], multi[i][1]) for i in indices]
        forget_routes = expand_routes(forget_flat, [multi[i] for i in indices])
        eval_r = retain[:16]
        results["splits"][split_name] = {
            "n_facts": len(indices),
            "mean_jaccard": sum(fact_jacc[i] for i in indices) / len(indices),
            "densities": {k: dens(v) for k, v in ops.items()},
        }
        print(f"\n=== split {split_name} dens={results['splits'][split_name]['densities']} ===")

        for strat, mod_masks in ops.items():
            param_masks = remap(model, mod_masks)
            d0 = dens(param_masks)
            model.load_state_dict(state0, strict=True)
            model.to(device)
            for n, p in model.named_parameters():
                p.requires_grad = ul._klue_is_ffn_down_name(n)
            if d0 < 1e-8:
                row = {"delta_f_routes": 0.0, "delta_r": 0.0, "ratio": 0.0, "tag": "EMPTY", "dens": d0}
                results["trials"][f"{split_name}:{strat}"] = row
                print(f"  {strat}: EMPTY")
                continue
            fr0 = ce_mean(model, tok, forget_routes, device, 256, args.batch_size)
            r0 = ce_mean(model, tok, eval_r, device, 256, args.batch_size)
            n_upd = apply_garet(
                model, tok, param_masks, forget_flat, eval_r, device, 256,
                args.lr, args.steps, args.batch_size,
            )
            fr1 = ce_mean(model, tok, forget_routes, device, 256, args.batch_size)
            r1 = ce_mean(model, tok, eval_r, device, 256, args.batch_size)
            dfr, dr = fr1 - fr0, r1 - r0
            ratio = dfr / (abs(dr) + 1e-8)
            tag = "SELECTIVE" if dfr > 0.05 and ratio >= 2.0 else (
                "WEAK" if dfr > 0.05 else "NO_FORGET"
            )
            row = {
                "delta_f_routes": dfr,
                "delta_r": dr,
                "ratio": ratio,
                "n_upd": n_upd,
                "dens": d0,
                "tag": tag,
                "ce_fr0": fr0,
                "ce_r0": r0,
            }
            results["trials"][f"{split_name}:{strat}"] = row
            print(f"  {strat}: Δf_routes={dfr:.4f} Δr={dr:.4f} ratio={ratio:.2f} dens={d0:.4f} → {tag}")

    def get(split, strat, key):
        return results["trials"].get(f"{split}:{strat}", {}).get(key, 0.0)

    ki_inter = get("K_I", "intersect", "delta_f_routes")
    ki_soft = get("K_I", "soft_freq_cont", "delta_f_routes")
    ki_union = get("K_I", "union", "delta_f_routes")
    kc_inter = get("K_C", "intersect", "delta_f_routes")
    kc_soft = get("K_C", "soft_freq_cont", "delta_f_routes")
    kc_union = get("K_C", "union", "delta_f_routes")
    kc_inter_r = get("K_C", "intersect", "ratio")
    kc_union_r = get("K_C", "union", "ratio")

    ki_ok = (ki_soft > ki_inter + 0.05) or (ki_union > ki_inter + 0.05)
    # K_C: intersect should not collapse; ideally close to soft and better ratio than union
    kc_ok = (kc_inter >= 0.05) and (
        kc_inter >= kc_soft - 0.15 or kc_inter_r >= kc_union_r - 1e-6
    )
    ki_empty_inter = get("K_I", "intersect", "tag") == "EMPTY" or get("K_I", "intersect", "dens") < 1e-6

    if ki_ok and kc_ok:
        verdict = "SUPPORT_PREMISE"
        msg = (
            "K_I: coverage/union beats intersect on multi-query forget; "
            "K_C: intersect remains effective/selective vs union. Premise holds."
        )
    elif ki_ok or ki_empty_inter:
        verdict = "PARTIAL_SUPPORT"
        msg = (
            "K_I side supports coverage-over-intersect"
            + ("; K_C side mixed/weak." if not kc_ok else ".")
        )
    else:
        verdict = "REJECT_PREMISE"
        msg = "Pattern does not match QL dual strategy (K_I needs coverage, K_C intersection)."

    out = {
        "verdict": verdict,
        "message": msg,
        "ki_ok": ki_ok,
        "kc_ok": kc_ok,
        "summary": {
            "K_I": {"intersect": ki_inter, "soft": ki_soft, "union": ki_union},
            "K_C": {"intersect": kc_inter, "soft": kc_soft, "union": kc_union},
        },
        **results,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nVERDICT: {verdict}\n{msg}\nSaved {args.out}")


if __name__ == "__main__":
    main()
