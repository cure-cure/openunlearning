#!/usr/bin/env python3
"""Probe P1: coverage-consistent CE (per-route private masks).

Hypothesis
----------
Exp-I showed shared soft coverage g=f loses to random: union/freq gate +
mean CE over EN/ZH/ES mismatches localization with update.
Coverage-consistent: each neighbor route ascends CE ONLY through its own
top-5% KN mask (no shared g=f). Same retain gate = union of the three.

Does NOT use hop1_test. Orig questions are eval-only CE.

Methods
-------
  shared_freq   : g=f, forget CE = mean over 3 routes (Exp-I E)
  shared_union  : g=1 on union, forget CE = mean over 3 routes (Exp-I D-ish)
  per_route     : route r CE gated by mask_r only; grads summed; retain×union

Verdict
-------
SUPPORT if per_route ΔCE_orig > shared_freq by margin AND retain ΔCE not worse
than shared by >margin (选择性遗忘，不是乱砸).
"""
from __future__ import annotations

import argparse
import copy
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


QA = List[Tuple[str, str]]
Mask = Dict[str, torch.Tensor]


def _ce(model, tok, qa: QA, device, max_len: int) -> float:
    total, n = 0.0, 0
    model.eval()
    with torch.no_grad():
        for q, a in qa:
            batch = ul._klue_build_answer_batch(tok, [q], [a], device, max_len)
            loss = model(**batch).loss
            if loss is not None and torch.isfinite(loss):
                total += float(loss.item())
                n += 1
    return total / max(n, 1)


def _apply_col_gate(grad: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    g = gate.to(device=grad.device, dtype=grad.dtype)
    if grad.dim() == 2 and g.numel() == grad.shape[1]:
        return grad * g.unsqueeze(0)
    if grad.dim() == 2 and g.numel() == grad.shape[0]:
        return grad * g.unsqueeze(1)
    if grad.dim() == 1 and g.numel() == grad.shape[0]:
        return grad * g
    return grad


def _to_param_masks(model, module_masks: Mask) -> Mask:
    return ul._klue_remap_module_masks_to_params(model, module_masks) or module_masks


def _localize_route_masks(
    model,
    tok,
    forget_qa: QA,
    device,
    max_len: int,
    batch_size: int,
    pool: List[str],
    top_frac: float,
    seed: int,
) -> Tuple[List[Mask], Mask, Mask]:
    """Per-route hard top-5% (slots 1..3), plus soft freq and union module masks."""
    per_masks: List[Mask] = []
    for tidx in (1, 2, 3):
        qa_t = []
        for q, a in forget_qa:
            variants = ul._klue_scl_query_variants(q, mode="diverse")
            qa_t.append((variants[tidx % len(variants)], a))
        print(f"localize route slot {tidx}/3 n={len(qa_t)}")
        sc = ul._klue_attribution_scores(
            model,
            tok,
            qa_t,
            device,
            max_len,
            batch_size,
            pool,
            superfic_alpha=10.0,
            n_mismatch=5,
            seed=seed + 17 * tidx,
        )
        per_masks.append(ul._klue_global_top_masks(sc, top_frac, per_layer=True))
    soft = ul._klue_soft_freq_cont_masks(per_masks, gate_power=1.0, harden=False, top_frac=top_frac)
    union = ul._klue_soft_union_masks(per_masks)
    return per_masks, soft, union


def _route_qa(forget_qa: QA, tidx: int) -> QA:
    out = []
    for q, a in forget_qa:
        variants = ul._klue_scl_query_variants(q, mode="diverse")
        out.append((variants[tidx % len(variants)], a))
    return out


def _all_route_qa(forget_qa: QA) -> QA:
    out: QA = []
    for tidx in (1, 2, 3):
        out.extend(_route_qa(forget_qa, tidx))
    return out


def _garet_shared(
    model,
    tok,
    forget_gate: Mask,
    retain_gate: Mask,
    forget_qa: QA,
    retain_qa: QA,
    device,
    max_len: int,
    lr: float,
    lam_f: float,
    lam_r: float,
    steps: int,
    batch_size: int,
) -> int:
    """Mean CE over expanded multi-route forget list; one shared forget gate."""
    f_masks = _to_param_masks(model, forget_gate)
    r_masks = _to_param_masks(model, retain_gate)
    trainable = [p for n, p in model.named_parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=lr)
    model.train()
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.eval()

    routes = _all_route_qa(forget_qa)
    retain_cycle = retain_qa if retain_qa else forget_qa
    n_ok = 0
    for s in range(max(steps, 1)):
        f_chunk = routes[(s * batch_size) % len(routes) : (s * batch_size) % len(routes) + batch_size]
        if len(f_chunk) < min(batch_size, len(routes)):
            f_chunk = routes[: max(1, min(batch_size, len(routes)))]
        r_chunk = [retain_cycle[(s * batch_size + j) % len(retain_cycle)] for j in range(len(f_chunk))]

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

        opt.zero_grad(set_to_none=True)
        (-float(lam_f) * f_loss).backward()
        stash = {}
        for n, p in model.named_parameters():
            if p.grad is None:
                continue
            gate = f_masks.get(n)
            if gate is None:
                p.grad = None
                continue
            stash[n] = _apply_col_gate(p.grad.detach(), gate).clone()

        opt.zero_grad(set_to_none=True)
        (float(lam_r) * r_loss).backward()
        for n, p in model.named_parameters():
            if n not in stash:
                p.grad = None
                continue
            gate = r_masks.get(n)
            if p.grad is None or gate is None:
                p.grad = stash[n].to(device=p.device, dtype=p.dtype)
            else:
                rg = _apply_col_gate(p.grad.detach(), gate)
                p.grad = stash[n].to(device=p.device, dtype=p.dtype) + rg.to(
                    device=p.device, dtype=p.dtype
                )
        opt.step()
        n_ok += 1
    return n_ok


def _garet_per_route(
    model,
    tok,
    route_gates: List[Mask],
    retain_gate: Mask,
    forget_qa: QA,
    retain_qa: QA,
    device,
    max_len: int,
    lr: float,
    lam_f: float,
    lam_r: float,
    steps: int,
    batch_size: int,
) -> int:
    """Each route: CE on that route only, gated by that route's mask; sum grads / 3."""
    f_masks = [_to_param_masks(model, g) for g in route_gates]
    r_masks = _to_param_masks(model, retain_gate)
    route_lists = [_route_qa(forget_qa, t) for t in (1, 2, 3)]
    trainable = [p for n, p in model.named_parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=lr)
    model.train()
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.eval()

    retain_cycle = retain_qa if retain_qa else forget_qa
    n_ok = 0
    n_facts = len(forget_qa)
    for s in range(max(steps, 1)):
        # fact batch indices (same facts across routes)
        start = (s * batch_size) % n_facts
        idxs = [(start + j) % n_facts for j in range(min(batch_size, n_facts))]
        r_chunk = [retain_cycle[(s * batch_size + j) % len(retain_cycle)] for j in range(len(idxs))]

        stash: Dict[str, torch.Tensor] = {}
        n_route_ok = 0
        for ri, (rqa, fmask) in enumerate(zip(route_lists, f_masks)):
            f_chunk = [rqa[i] for i in idxs]
            f_batch = ul._klue_build_answer_batch(
                tok, [q for q, _ in f_chunk], [a for _, a in f_chunk], device, max_len
            )
            f_loss = model(**f_batch).loss
            if f_loss is None or not torch.isfinite(f_loss):
                continue
            opt.zero_grad(set_to_none=True)
            # scale so total forget strength ≈ one mean-CE step
            (-float(lam_f) / 3.0 * f_loss).backward()
            for n, p in model.named_parameters():
                if p.grad is None:
                    continue
                gate = fmask.get(n)
                if gate is None:
                    continue
                g = _apply_col_gate(p.grad.detach(), gate)
                if n not in stash:
                    stash[n] = g.clone()
                else:
                    stash[n] = stash[n] + g.to(device=stash[n].device, dtype=stash[n].dtype)
            n_route_ok += 1
        if not stash or n_route_ok == 0:
            continue

        r_batch = ul._klue_build_answer_batch(
            tok, [q for q, _ in r_chunk], [a for _, a in r_chunk], device, max_len
        )
        r_loss = model(**r_batch).loss
        if r_loss is None or not torch.isfinite(r_loss):
            continue
        opt.zero_grad(set_to_none=True)
        (float(lam_r) * r_loss).backward()
        for n, p in model.named_parameters():
            if n not in stash:
                p.grad = None
                continue
            gate = r_masks.get(n)
            if p.grad is None or gate is None:
                p.grad = stash[n].to(device=p.device, dtype=p.dtype)
            else:
                rg = _apply_col_gate(p.grad.detach(), gate)
                p.grad = stash[n].to(device=p.device, dtype=p.dtype) + rg.to(
                    device=p.device, dtype=p.dtype
                )
        opt.step()
        n_ok += 1
    return n_ok


def _clone_model(src):
    m = copy.deepcopy(src)
    for n, p in m.named_parameters():
        p.requires_grad = ul._klue_is_ffn_down_name(n)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--faithun", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max_facts", type=int, default=16)
    ap.add_argument("--max_retain", type=int, default=32)
    ap.add_argument("--top_frac", type=float, default=0.05)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--lam_f", type=float, default=0.7)
    ap.add_argument("--lam_r", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--fast_neighbors", action="store_true")
    ap.add_argument("--margin", type=float, default=0.05, help="ΔCE_orig advantage for SUPPORT")
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    faithun_dir = os.path.dirname(os.path.abspath(args.faithun))
    forget_split = os.path.join(faithun_dir, "splits", "forget_set_split.txt")
    retain_split = os.path.join(faithun_dir, "splits", "retaining_set_split.txt")
    forget_qa = ul._load_faithun_qa(args.faithun, forget_split)[: args.max_facts]
    retain_qa = ul._load_faithun_qa(args.faithun, retain_split)[: args.max_retain]
    pool = [q for q, _ in forget_qa] + [q for q, _ in retain_qa]

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16)
    base.config.use_cache = False
    base.to(device)
    for n, p in base.named_parameters():
        p.requires_grad = ul._klue_is_ffn_down_name(n)

    if args.fast_neighbors:
        ul._SCL_DIVERSE_CACHE = {}
        for q, _ in forget_qa:
            ul._SCL_DIVERSE_CACHE[q] = ul._klue_scl_query_variants(q, mode="diverse")
        print("SCL-diverse: template fallback (no generate)")
    else:
        ul._setup_scl_diverse_cache(
            base, tok, [q for q, _ in forget_qa], device, dataset_alts=None
        )

    orig_qa = list(forget_qa)
    neigh_qa = _all_route_qa(forget_qa)

    # Localize once on base (shared across methods)
    per_masks, soft_m, union_m = _localize_route_masks(
        base,
        tok,
        forget_qa,
        device,
        max_len=256,
        batch_size=args.batch_size,
        pool=pool,
        top_frac=args.top_frac,
        seed=args.seed,
    )

    ce0_orig = _ce(base, tok, orig_qa, device, 256)
    ce0_neigh = _ce(base, tok, neigh_qa, device, 256)
    ce0_ret = _ce(base, tok, retain_qa, device, 256)
    print(f"CE0 orig={ce0_orig:.4f} neigh={ce0_neigh:.4f} retain={ce0_ret:.4f}")

    methods = {
        "shared_freq": ("shared", soft_m, union_m),
        "shared_union": ("shared", union_m, union_m),
        "per_route": ("per_route", per_masks, union_m),
    }

    results = {
        "ce0": {"orig": ce0_orig, "neigh": ce0_neigh, "retain": ce0_ret},
        "methods": {},
        "args": vars(args),
    }

    for name, (kind, fgate, rgate) in methods.items():
        print(f"\n======== {name} ========")
        model = _clone_model(base)
        model.to(device)
        if kind == "shared":
            n_ok = _garet_shared(
                model,
                tok,
                fgate,
                rgate,
                forget_qa,
                retain_qa,
                device,
                256,
                args.lr,
                args.lam_f,
                args.lam_r,
                args.steps,
                args.batch_size,
            )
        else:
            n_ok = _garet_per_route(
                model,
                tok,
                fgate,
                rgate,
                forget_qa,
                retain_qa,
                device,
                256,
                args.lr,
                args.lam_f,
                args.lam_r,
                args.steps,
                args.batch_size,
            )
        ce_o = _ce(model, tok, orig_qa, device, 256)
        ce_n = _ce(model, tok, neigh_qa, device, 256)
        ce_r = _ce(model, tok, retain_qa, device, 256)
        row = {
            "steps_ok": n_ok,
            "ce_orig": ce_o,
            "ce_neigh": ce_n,
            "ce_retain": ce_r,
            "d_orig": ce_o - ce0_orig,
            "d_neigh": ce_n - ce0_neigh,
            "d_retain": ce_r - ce0_ret,
        }
        results["methods"][name] = row
        print(
            f"{name}: d_orig={row['d_orig']:+.4f} d_neigh={row['d_neigh']:+.4f} "
            f"d_retain={row['d_retain']:+.4f} steps={n_ok}"
        )
        del model
        torch.cuda.empty_cache()

    sf = results["methods"]["shared_freq"]
    pr = results["methods"]["per_route"]
    margin = float(args.margin)
    better_orig = pr["d_orig"] > sf["d_orig"] + margin
    retain_ok = pr["d_retain"] <= sf["d_retain"] + margin
    # also beat shared_union on orig for stronger claim
    su = results["methods"]["shared_union"]
    better_than_union = pr["d_orig"] > su["d_orig"] + 0.5 * margin

    if better_orig and retain_ok and better_than_union:
        verdict = "SUPPORT"
    elif better_orig and retain_ok:
        verdict = "WEAK_SUPPORT"
    elif better_orig and not retain_ok:
        verdict = "MIXED_retain_hurt"
    else:
        verdict = "REJECT"

    results["verdict"] = verdict
    results["compare"] = {
        "per_route_minus_shared_freq_d_orig": pr["d_orig"] - sf["d_orig"],
        "per_route_minus_shared_union_d_orig": pr["d_orig"] - su["d_orig"],
        "margin": margin,
    }
    print(f"\nVERDICT={verdict}  ΔΔ_orig(vs freq)={pr['d_orig']-sf['d_orig']:+.4f}")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
