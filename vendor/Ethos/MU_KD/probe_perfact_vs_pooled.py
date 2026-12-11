#!/usr/bin/env python3
"""Probe: pooled template coverage vs per-fact Query–KN coverage.

Current SCL/SCU computes one I-score over ALL active facts per query slot,
then top-5%, then f = mean of 3 slot masks. Theory (QL) wants, for each fact k:
  M^{(k,r)} = top-5% of I-score on that fact's route r
  f^{(k)}   = mean_r M^{(k,r)}

Q1  Geometry: is f_pool ≈ f^{(k)} for each fact? If yes, the theory object
    already collapsed and Exp-I can stand. If no, Exp-I did not test SCU.
Q2  Short GAret: pooled g=f vs per-fact g=f^{(k)} vs per-fact-per-route M^{(k,r)}
    on unseen original CE vs retain CE.

No hop1_test. Same EN/ZH/ES slots as Exp-I (exclude orig).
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


def _route_q(q: str, tidx: int) -> str:
    variants = ul._klue_scl_query_variants(q, mode="diverse")
    return variants[tidx % len(variants)]


def _route_qa(forget_qa: QA, tidx: int) -> QA:
    return [(_route_q(q, tidx), a) for q, a in forget_qa]


def _all_route_qa(forget_qa: QA) -> QA:
    out: QA = []
    for tidx in (1, 2, 3):
        out.extend(_route_qa(forget_qa, tidx))
    return out


def _attr_mask(
    model,
    tok,
    qa: QA,
    device,
    max_len: int,
    batch_size: int,
    pool: List[str],
    top_frac: float,
    seed: int,
    quiet: bool = True,
) -> Mask:
    sc = ul._klue_attribution_scores(
        model,
        tok,
        qa,
        device,
        max_len,
        batch_size,
        pool,
        superfic_alpha=10.0,
        n_mismatch=5,
        seed=seed,
    )
    return ul._klue_global_top_masks(sc, top_frac, per_layer=True, quiet=quiet)


def _flat(masks: Mask) -> torch.Tensor:
    parts = [masks[k].float().reshape(-1).cpu() for k in sorted(masks)]
    return torch.cat(parts, dim=0)


def _jaccard(a: torch.Tensor, b: torch.Tensor) -> float:
    aa = a > 0
    bb = b > 0
    inter = int((aa & bb).sum().item())
    union = int((aa | bb).sum().item())
    return inter / max(union, 1)


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    na = float(a.norm().item())
    nb = float(b.norm().item())
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float((a * b).sum().item() / (na * nb))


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


def _garet_per_fact(
    model,
    tok,
    fact_forget_gates: List[Mask],
    fact_route_gates: List[List[Mask]],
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
    use_route_masks: bool,
) -> int:
    """Each fact uses its own gate; optional per-route hard mask."""
    f_gates = [_to_param_masks(model, g) for g in fact_forget_gates]
    r_masks_pf = [
        [_to_param_masks(model, g) for g in three] for three in fact_route_gates
    ]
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
        start = (s * batch_size) % n_facts
        idxs = [(start + j) % n_facts for j in range(min(batch_size, n_facts))]
        r_chunk = [retain_cycle[(s * batch_size + j) % len(retain_cycle)] for j in range(len(idxs))]
        stash: Dict[str, torch.Tensor] = {}
        n_done = 0
        for j, fi in enumerate(idxs):
            for ri, rqa in enumerate(route_lists):
                f_batch = ul._klue_build_answer_batch(
                    tok, [rqa[fi][0]], [rqa[fi][1]], device, max_len
                )
                f_loss = model(**f_batch).loss
                if f_loss is None or not torch.isfinite(f_loss):
                    continue
                opt.zero_grad(set_to_none=True)
                (-float(lam_f) / (3.0 * max(len(idxs), 1)) * f_loss).backward()
                if use_route_masks:
                    gate_src = r_masks_pf[fi][ri]
                else:
                    gate_src = f_gates[fi]
                for n, p in model.named_parameters():
                    if p.grad is None:
                        continue
                    gate = gate_src.get(n)
                    if gate is None:
                        continue
                    g = _apply_col_gate(p.grad.detach(), gate)
                    if n not in stash:
                        stash[n] = g.clone()
                    else:
                        stash[n] = stash[n] + g.to(device=stash[n].device, dtype=stash[n].dtype)
                n_done += 1
        if not stash or n_done == 0:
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
    ap.add_argument("--margin", type=float, default=0.05)
    ap.add_argument("--cos_collapse", type=float, default=0.85)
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
        ul._setup_scl_diverse_cache(base, tok, [q for q, _ in forget_qa], device, dataset_alts=None)

    print("=== pooled localization (current SCU) ===")
    pooled_slot: List[Mask] = []
    for tidx in (1, 2, 3):
        qa_t = _route_qa(forget_qa, tidx)
        print(f"pooled slot {tidx}/3 n={len(qa_t)}")
        pooled_slot.append(
            _attr_mask(
                base, tok, qa_t, device, 256, args.batch_size, pool, args.top_frac,
                args.seed + 17 * tidx, quiet=False,
            )
        )
    f_pool = ul._klue_soft_freq_cont_masks(pooled_slot, gate_power=1.0, harden=False, top_frac=args.top_frac)
    union_pool = ul._klue_soft_union_masks(pooled_slot)
    f_pool_flat = _flat(f_pool)

    print("=== per-fact localization (QL object) ===")
    fact_route_masks: List[List[Mask]] = []
    fact_freq: List[Mask] = []
    for i, (q, a) in enumerate(forget_qa):
        three: List[Mask] = []
        for tidx in (1, 2, 3):
            three.append(
                _attr_mask(
                    base,
                    tok,
                    [(_route_q(q, tidx), a)],
                    device,
                    256,
                    1,
                    pool,
                    args.top_frac,
                    args.seed + 1009 * (i + 1) + 17 * tidx,
                    quiet=True,
                )
            )
        fact_route_masks.append(three)
        fk = ul._klue_soft_freq_cont_masks(three, gate_power=1.0, harden=False, top_frac=args.top_frac)
        fact_freq.append(fk)
        if (i + 1) % 4 == 0 or i == 0:
            print(f"  fact {i+1}/{len(forget_qa)}")

    # mean of per-fact f (same aggregation scale as a single gate)
    mean_fact = {n: sum(fk[n].float() for fk in fact_freq) / float(len(fact_freq)) for n in f_pool}
    mean_fact_flat = _flat(mean_fact)

    per_fact_cos = [_cos(_flat(fk), f_pool_flat) for fk in fact_freq]
    per_fact_jac = [_jaccard(_flat(fk), f_pool_flat) for fk in fact_freq]
    pairwise_jac = []
    for i in range(len(fact_freq)):
        for j in range(i + 1, len(fact_freq)):
            pairwise_jac.append(_jaccard(_flat(fact_freq[i]), _flat(fact_freq[j])))

    geom = {
        "cos_mean_fact_vs_pool": _cos(mean_fact_flat, f_pool_flat),
        "jaccard_mean_fact_vs_pool": _jaccard(mean_fact_flat, f_pool_flat),
        "mean_cos_fact_vs_pool": float(sum(per_fact_cos) / max(len(per_fact_cos), 1)),
        "min_cos_fact_vs_pool": float(min(per_fact_cos) if per_fact_cos else 0.0),
        "max_cos_fact_vs_pool": float(max(per_fact_cos) if per_fact_cos else 0.0),
        "mean_jaccard_fact_vs_pool": float(sum(per_fact_jac) / max(len(per_fact_jac), 1)),
        "mean_pairwise_jaccard_facts": float(sum(pairwise_jac) / max(len(pairwise_jac), 1)),
        "n_facts": len(forget_qa),
        "pool_mean_gate": float(f_pool_flat.mean().item()),
        "mean_fact_mean_gate": float(mean_fact_flat.mean().item()),
    }
    print("GEOM", json.dumps(geom, indent=2))
    collapsed = geom["mean_cos_fact_vs_pool"] >= float(args.cos_collapse)
    geom_verdict = "COLLAPSED" if collapsed else "DISTINCT"
    print(f"GEOM_VERDICT={geom_verdict}")

    orig_qa = list(forget_qa)
    neigh_qa = _all_route_qa(forget_qa)
    ce0_orig = _ce(base, tok, orig_qa, device, 256)
    ce0_neigh = _ce(base, tok, neigh_qa, device, 256)
    ce0_ret = _ce(base, tok, retain_qa, device, 256)
    print(f"CE0 orig={ce0_orig:.4f} neigh={ce0_neigh:.4f} retain={ce0_ret:.4f}")

    methods = {
        "pooled_freq": ("shared", f_pool, union_pool, False),
        "per_fact_freq": ("per_fact", fact_freq, union_pool, False),
        "per_fact_route": ("per_fact", fact_freq, union_pool, True),
    }
    results_m = {}
    for name, (kind, fgate, rgate, use_rm) in methods.items():
        print(f"\n======== {name} ========")
        model = _clone_model(base)
        model.to(device)
        if kind == "shared":
            n_ok = _garet_shared(
                model, tok, fgate, rgate, forget_qa, retain_qa, device, 256,
                args.lr, args.lam_f, args.lam_r, args.steps, args.batch_size,
            )
        else:
            n_ok = _garet_per_fact(
                model, tok, fact_freq, fact_route_masks, rgate, forget_qa, retain_qa,
                device, 256, args.lr, args.lam_f, args.lam_r, args.steps,
                args.batch_size, use_route_masks=use_rm,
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
        results_m[name] = row
        print(
            f"{name}: d_orig={row['d_orig']:+.4f} d_neigh={row['d_neigh']:+.4f} "
            f"d_retain={row['d_retain']:+.4f} steps={n_ok}"
        )
        del model
        torch.cuda.empty_cache()

    pooled = results_m["pooled_freq"]
    best_pf = max(results_m["per_fact_freq"], results_m["per_fact_route"], key=lambda r: r["d_orig"])
    best_name = (
        "per_fact_freq"
        if results_m["per_fact_freq"]["d_orig"] >= results_m["per_fact_route"]["d_orig"]
        else "per_fact_route"
    )
    margin = float(args.margin)
    better = best_pf["d_orig"] > pooled["d_orig"] + margin
    retain_ok = best_pf["d_retain"] <= pooled["d_retain"] + margin
    if better and retain_ok:
        update_verdict = "SUPPORT"
    elif better:
        update_verdict = "MIXED_retain_hurt"
    else:
        update_verdict = "REJECT"

    out = {
        "geom": geom,
        "geom_verdict": geom_verdict,
        "ce0": {"orig": ce0_orig, "neigh": ce0_neigh, "retain": ce0_ret},
        "methods": results_m,
        "update_verdict": update_verdict,
        "best_per_fact": best_name,
        "compare": {
            "best_minus_pooled_d_orig": best_pf["d_orig"] - pooled["d_orig"],
            "margin": margin,
        },
        "args": vars(args),
        "note": (
            "COLLAPSED = pooled f is already the QL object; Exp-I stands. "
            "DISTINCT + SUPPORT = Exp-I did not test theory; rerun FaithUn per-fact. "
            "DISTINCT + REJECT = even the true object does not beat pooling on ΔCE."
        ),
    }
    print(f"\nGEOM_VERDICT={geom_verdict}  UPDATE_VERDICT={update_verdict}  "
          f"ΔΔ_orig={best_pf['d_orig']-pooled['d_orig']:+.4f} via {best_name}")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
