#!/usr/bin/env python3
"""Probe: QL Soft Coverage Localization (SCL) vs hard QL / single-query / shuffle.

Paper-facing claim to test:
  QL shows hard multi-query KN *intersection* is near-empty on K_I.
  Soft aggregation over *per-query* KN sets (frequency / mean scores) should
  cover K_I routes better than single-query KLUE, without empty CS masks,
  and stay more selective than random shuffle.

Q1  Mask geometry: density, multi-query coverage proxy, vs shuffle overlap
Q2  One-step GAret on mask: ΔCE_forget vs ΔCE_retain → SELECTIVE?

Verdict:
  SUPPORT_SCL  if soft_* SELECTIVE and better forgetΔ than single / not worse retain
  WEAK         if only geometry looks good
  REJECT       if soft ≈ shuffle or hurts retain like union
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from collections import defaultdict
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

# Allow importing Ethos.unlearn helpers when run from MU_KD
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import unlearn as ul  # noqa: E402


def load_multi_forget(faithun: str, forget_split: str, n_queries: int, max_facts: int):
    return ul._load_faithun_multi_qa(faithun, forget_split, n_queries=n_queries)[:max_facts]


def load_retain(faithun: str, retain_split: str, max_n: int):
    return ul._load_faithun_qa(faithun, retain_split)[:max_n]


@torch.no_grad()
def _zero_grads(model):
    for p in model.parameters():
        if p.grad is not None:
            p.grad = None


def attribution_for_qa(model, tok, qa, device, max_len, batch, pool, alpha, nm, seed):
    return ul._klue_attribution_scores(
        model, tok, qa, device, max_len, batch, pool, alpha, nm, seed
    )


def top_mask(scores: Dict[str, torch.Tensor], top_frac: float) -> Dict[str, torch.Tensor]:
    return ul._klue_global_top_masks(scores, top_frac, per_layer=True)


def soft_freq_mask(
    per_query_masks: List[Dict[str, torch.Tensor]], top_frac: float
) -> Dict[str, torch.Tensor]:
    """Neuron weight = fraction of queries that selected it; keep top_frac by weight."""
    if not per_query_masks:
        return {}
    names = per_query_masks[0].keys()
    out = {}
    kq = len(per_query_masks)
    for name in names:
        acc = None
        for m in per_query_masks:
            t = m[name].float()
            acc = t if acc is None else acc + t
        freq = acc / float(kq)
        flat = freq.reshape(-1)
        n = flat.numel()
        k = max(1, int(n * top_frac))
        thresh = torch.topk(flat, k).values.min()
        out[name] = (freq >= thresh).to(dtype=freq.dtype)
        # break ties: if too many, keep exact k
        if int(out[name].sum().item()) > k:
            idx = torch.topk(flat, k).indices
            m2 = torch.zeros_like(flat)
            m2[idx] = 1.0
            out[name] = m2.view_as(freq)
    return out


def soft_mean_mask(
    per_query_scores: List[Dict[str, torch.Tensor]], top_frac: float
) -> Dict[str, torch.Tensor]:
    names = per_query_scores[0].keys()
    mean_sc = {}
    for name in names:
        acc = None
        for sc in per_query_scores:
            t = sc[name].float()
            acc = t if acc is None else acc + t
        mean_sc[name] = acc / float(len(per_query_scores))
    return top_mask(mean_sc, top_frac)


def soft_freq_cont(
    per_query_masks: List[Dict[str, torch.Tensor]],
) -> Dict[str, torch.Tensor]:
    """Continuous gate = fraction of queries that selected the neuron."""
    if not per_query_masks:
        return {}
    out = {}
    kq = float(len(per_query_masks))
    for name in per_query_masks[0].keys():
        acc = None
        for m in per_query_masks:
            t = m[name].float()
            acc = t if acc is None else acc + t
        out[name] = acc / kq
    return out


def soft_mean_cont(
    per_query_scores: List[Dict[str, torch.Tensor]],
) -> Dict[str, torch.Tensor]:
    """Continuous gate = per-layer min-max of mean attribution scores."""
    names = per_query_scores[0].keys()
    out = {}
    for name in names:
        acc = None
        for sc in per_query_scores:
            t = sc[name].float()
            acc = t if acc is None else acc + t
        mean = acc / float(len(per_query_scores))
        lo = mean.min()
        hi = mean.max()
        out[name] = (mean - lo) / (hi - lo + 1e-8)
    return out


def hard_intersect_mask(
    per_query_masks: List[Dict[str, torch.Tensor]],
) -> Dict[str, torch.Tensor]:
    names = per_query_masks[0].keys()
    out = {}
    for name in names:
        m = per_query_masks[0][name].clone()
        for other in per_query_masks[1:]:
            m = m * other[name]
        out[name] = m
    return out


def hard_union_mask(
    per_query_masks: List[Dict[str, torch.Tensor]],
) -> Dict[str, torch.Tensor]:
    names = per_query_masks[0].keys()
    out = {}
    for name in names:
        m = per_query_masks[0][name].clone()
        for other in per_query_masks[1:]:
            m = torch.clamp(m + other[name], max=1.0)
        out[name] = m
    return out


def shuffle_mask(ref: Dict[str, torch.Tensor], seed: int) -> Dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    out = {}
    for name, m in ref.items():
        flat = m.reshape(-1).float()
        if float((flat > 0.999).sum().item()) >= max(1.0, 0.5 * float((flat > 1e-6).sum().item())):
            k = max(1, int((flat > 0.5).sum().item()))
        else:
            k = max(1, int(float(flat.sum().item()) + 0.5))
        k = min(k, flat.numel())
        perm = torch.randperm(flat.numel(), generator=g)
        z = torch.zeros_like(flat)
        z[perm[:k]] = 1.0
        out[name] = z.view_as(m)
    return out


def mask_density(masks: Dict[str, torch.Tensor]) -> float:
    num = sum(float(m.sum().item()) for m in masks.values())
    den = sum(float(m.numel()) for m in masks.values())
    return num / max(den, 1.0)


def _mask_for_param(param_name: str, masks: Dict[str, torch.Tensor]):
    """Attribution masks may be module- or param-keyed."""
    if param_name in masks:
        return masks[param_name]
    if param_name.endswith(".weight"):
        mod = param_name[: -len(".weight")]
        if mod in masks:
            return masks[mod]
    return None


def apply_masked_garet_step(
    model,
    tok,
    masks: Dict[str, torch.Tensor],
    forget_qa: List[Tuple[str, str]],
    retain_qa: List[Tuple[str, str]],
    device,
    max_len: int,
    lr: float,
    lam_f: float,
    lam_r: float,
    steps: int = 1,
    batch_size: int = 4,
):
    """KLUE-style AdamW + combined loss + grad gate (hard or soft)."""

    def ce(qa_list):
        total, n = 0.0, 0
        model.eval()
        with torch.no_grad():
            for q, a in qa_list:
                batch = ul._klue_build_answer_batch(tok, [q], [a], device, max_len)
                loss = model(**batch).loss
                if loss is not None and torch.isfinite(loss):
                    total += float(loss.item())
                    n += 1
        return total / max(n, 1)

    # Remap module → param keys like real KLUE
    param_masks = ul._klue_remap_module_masks_to_params(model, masks)
    if not param_masks:
        param_masks = masks

    ce_f0 = ce(forget_qa)
    ce_r0 = ce(retain_qa)

    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=lr)
    model.train()
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.eval()

    n_upd = 0
    retain_cycle = retain_qa if retain_qa else forget_qa
    for s in range(max(steps, 1)):
        f_chunk = forget_qa[(s * batch_size) % len(forget_qa):
                            (s * batch_size) % len(forget_qa) + batch_size]
        if len(f_chunk) < batch_size:
            f_chunk = forget_qa[:batch_size]
        r_chunk = [retain_cycle[(s * batch_size + j) % len(retain_cycle)] for j in range(len(f_chunk))]

        f_batch = ul._klue_build_answer_batch(
            tok, [q for q, _ in f_chunk], [a for _, a in f_chunk], device, max_len)
        r_batch = ul._klue_build_answer_batch(
            tok, [q for q, _ in r_chunk], [a for _, a in r_chunk], device, max_len)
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
            elif p.grad.dim() == 2 and mask.numel() == p.grad.shape[0]:
                p.grad.data.mul_(mask.unsqueeze(1))
                step_upd += 1
            elif p.grad.dim() == 1 and mask.numel() == p.grad.shape[0]:
                p.grad.data.mul_(mask)
                step_upd += 1
            else:
                p.grad = None
        opt.step()
        n_upd = step_upd

    ce_f1 = ce(forget_qa)
    ce_r1 = ce(retain_qa)
    return ce_f1 - ce_f0, ce_r1 - ce_r0, ce_f0, ce_r0, n_upd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--faithun", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_queries", type=int, default=4)
    ap.add_argument("--max_facts", type=int, default=16)
    ap.add_argument("--max_retain", type=int, default=32)
    ap.add_argument("--top_frac", type=float, default=0.05)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--steps", type=int, default=80)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--batch_size", type=int, default=4)
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    faithun_dir = os.path.dirname(os.path.abspath(args.faithun))
    forget_split = os.path.join(faithun_dir, "splits", "forget_set_split.txt")
    retain_split = os.path.join(faithun_dir, "splits", "retaining_set_split.txt")
    multi = load_multi_forget(args.faithun, forget_split, args.n_queries, args.max_facts)
    retain = load_retain(args.faithun, retain_split, args.max_retain)

    tok = AutoTokenizer.from_pretrained(args.model)
    tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16)
    model.config.use_cache = False
    model.to(device)
    for n, p in model.named_parameters():
        p.requires_grad = ul._klue_is_ffn_down_name(n)

    # Flatten first-query forget for single-query baseline + step eval
    forget_flat = [(qs[0], a) for qs, a in multi]
    pool = [qs[0] for qs, _ in multi] + [q for q, _ in retain]

    print(f"SCL-probe: facts={len(multi)} retain={len(retain)} top_frac={args.top_frac}")

    # Per-query scores/masks on a shared fact subset (use all multi queries)
    # Build using all (q,a) grouped: for each query index, attribution on that slice
    n_q = min(args.n_queries, min(len(qs) for qs, _ in multi))
    per_scores: List[Dict[str, torch.Tensor]] = []
    per_masks: List[Dict[str, torch.Tensor]] = []
    for qi in range(n_q):
        qa_i = [(qs[qi], a) for qs, a in multi]
        print(f"  attrib query-slot {qi+1}/{n_q} ...")
        sc = attribution_for_qa(
            model, tok, qa_i, device, 256, args.batch_size, pool, 10.0, 5, args.seed + qi
        )
        mk = top_mask(sc, args.top_frac)
        per_scores.append(sc)
        per_masks.append(mk)

    single_sc = attribution_for_qa(
        model, tok, forget_flat, device, 256, args.batch_size, pool, 10.0, 5, args.seed
    )
    masks = {
        "single": top_mask(single_sc, args.top_frac),
        "intersect": hard_intersect_mask(per_masks),
        "union": hard_union_mask(per_masks),
        "soft_freq": soft_freq_mask(per_masks, args.top_frac),
        "soft_mean": soft_mean_mask(per_scores, args.top_frac),
        "soft_freq_cont": soft_freq_cont(per_masks),
        "soft_mean_cont": soft_mean_cont(per_scores),
    }
    masks["shuffle"] = shuffle_mask(masks["single"], args.seed + 99)

    geom = {k: {"density": mask_density(v), "n_on": int(sum(m.sum().item() for m in v.values()))}
            for k, v in masks.items()}
    print("geometry:", json.dumps(geom, indent=2))

    # Reload clean weights for each trial
    results = {}
    state0 = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    for name, mk in masks.items():
        model.load_state_dict(state0, strict=True)
        model.to(device)
        for n, p in model.named_parameters():
            p.requires_grad = ul._klue_is_ffn_down_name(n)
        if geom[name]["density"] < 1e-6:
            results[name] = {
                "delta_f": 0.0,
                "delta_r": 0.0,
                "ratio": 0.0,
                "tag": "EMPTY_MASK",
                **geom[name],
            }
            print(f"  {name}: EMPTY_MASK")
            continue
        df, dr, f0, r0, n_upd = apply_masked_garet_step(
            model, tok, mk,
            forget_flat[:12], retain[:16],
            device, 256, args.lr, 0.7, 1.0,
            steps=args.steps,
            batch_size=args.batch_size,
        )
        ratio = df / (abs(dr) + 1e-8)
        if n_upd == 0:
            tag = "NO_UPDATE"
        elif df > 0.05 and ratio >= 2.0:
            tag = "SELECTIVE"
        elif df > 0.05 and df > dr:
            tag = "WEAK_SELECTIVE"
        elif df > 0.05:
            tag = "NONSELECTIVE"
        else:
            tag = "NO_FORGET"
        results[name] = {
            "delta_f": df,
            "delta_r": dr,
            "ratio": ratio,
            "ce_f0": f0,
            "ce_r0": r0,
            "n_upd": n_upd,
            "tag": tag,
            **geom[name],
        }
        print(f"  {name}: Δf={df:.4f} Δr={dr:.4f} ratio={ratio:.2f} n_upd={n_upd} → {tag}")

    # Verdict: continuous soft preferred; hard soft_* as fallback
    soft_keys = ("soft_freq_cont", "soft_mean_cont", "soft_freq", "soft_mean")
    soft_ok = [
        k for k in soft_keys
        if results.get(k, {}).get("tag") in ("SELECTIVE", "WEAK_SELECTIVE")
    ]
    shuf_df = results.get("shuffle", {}).get("delta_f", 0.0)
    single_df = results.get("single", {}).get("delta_f", 0.0)
    soft_best = max(soft_ok, key=lambda k: results[k]["delta_f"], default=None)

    if soft_best and results[soft_best]["delta_f"] > shuf_df + 0.01:
        if results[soft_best]["delta_f"] >= single_df - 1e-6:
            verdict = "SUPPORT_SCL"
            msg = (
                f"{soft_best} selective and ≥ single / > shuffle → "
                "Soft Coverage Localization worth FaithUn trial."
            )
        else:
            verdict = "WEAK_SUPPORT_SCL"
            msg = f"{soft_best} beats shuffle but not single; optional FaithUn ablation."
    elif results.get("intersect", {}).get("tag") == "EMPTY_MASK" or geom.get("intersect", {}).get("density", 1) < 1e-4:
        verdict = "CONFIRM_QL_HARD_FAIL"
        msg = (
            "Hard intersect empty/near-empty as QL predicts; soft not yet selective enough. "
            "Retune soft / paraphrases before FaithUn."
        )
    else:
        verdict = "REJECT_SCL"
        msg = "Soft coverage not better than shuffle/single — do not mainline yet."

    out = {
        "verdict": verdict,
        "message": msg,
        "geometry": geom,
        "results": results,
        "n_queries": n_q,
        "max_facts": len(multi),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nVERDICT: {verdict}\n{msg}\nSaved {args.out}")


if __name__ == "__main__":
    main()
