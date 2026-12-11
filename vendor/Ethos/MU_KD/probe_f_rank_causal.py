#!/usr/bin/env python3
"""Causal probe: should harden rank by high-f?

Hypothesis under test (from WEAK_RANK / method postmortem)
---------------------------------------------------------
harden_frac keeps top_frac by soft coverage f. Claim: high-f is NOT the
right strength key — equal budget on low-f (within support) or I-score
within support forgets originals at least as hard (often harder).

Protocol (1B memorized, fair: no hop1_test in loc / GAret)
  1. Per-route KLUE top-5% on 3 EN paraphrases (exclude canonical) → f
  2. Support S = {f > 0}
  3. Equal budget k = floor(N * top_frac) binary gates:
       topk_high_f     : TopK(f, k)                 ← harden_frac
       topk_low_f_S    : among S, TopK(-f, k)       ← invert coverage
       topk_I_on_S     : among S, TopK(I_route, k)  ← coverage∪attribution
       topk_I_global   : TopK(I_route, k)           ← KLUE-like
       random_S        : random k from S
  4. Short GAret on EN routes; measure ΔCE on held-out originals + routes
     (+ test QA as collateral).

Verdict
  HIGH_F_NOT_BEST   Δorig(high_f) + margin ≤ max(low_f_S, I_on_S)
  HIGH_F_PREFERRED  Δorig(high_f) > both by margin
  INCONCLUSIVE      otherwise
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


def _cat(masks: Mask) -> torch.Tensor:
    keys = sorted(masks)
    return torch.cat([masks[k].detach().float().reshape(-1).cpu() for k in keys])


def _aligned(a: Mask, b: Mask) -> Tuple[torch.Tensor, torch.Tensor, List[str]]:
    keys = sorted(set(a) & set(b))
    va = torch.cat([a[k].detach().float().reshape(-1).cpu() for k in keys])
    vb = torch.cat([b[k].detach().float().reshape(-1).cpu() for k in keys])
    return va, vb, keys


def _pack(flat: torch.Tensor, template: Mask) -> Mask:
    keys = sorted(template)
    out, cur = {}, 0
    for n in keys:
        npos = template[n].numel()
        out[n] = flat[cur : cur + npos].view_as(template[n]).to(
            dtype=template[n].dtype, device=template[n].device
        )
        cur += npos
    return out


def _topk_mask(score: Mask, k: int, allowed: torch.Tensor | None = None) -> Mask:
    flat = _cat(score)
    if allowed is not None:
        s = flat.clone()
        s[~allowed.bool()] = float("-inf")
    else:
        s = flat
    k = max(1, min(int(k), int((s > float("-inf")).sum().item() or 1)))
    idx = torch.topk(s, k).indices
    hard = torch.zeros_like(flat)
    hard[idx] = 1.0
    return _pack(hard, score)


def _random_mask(template: Mask, k: int, allowed: torch.Tensor, seed: int) -> Mask:
    flat = _cat(template)
    idx = allowed.nonzero(as_tuple=False).view(-1)
    g = torch.Generator()
    g.manual_seed(int(seed))
    take = min(int(k), int(idx.numel()))
    pick = idx[torch.randperm(idx.numel(), generator=g)[:take]]
    hard = torch.zeros_like(flat)
    hard[pick] = 1.0
    return _pack(hard, template)


def _mean_f(per: List[Mask]) -> Mask:
    keys = sorted(per[0])
    kq = float(len(per))
    out = {}
    for name in keys:
        acc = None
        for m in per:
            t = m[name].float()
            acc = t if acc is None else acc + t
        out[name] = acc / kq
    return out


def _apply_col_gate(grad: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    g = gate.to(device=grad.device, dtype=grad.dtype)
    if grad.dim() == 2 and g.numel() == grad.shape[1]:
        return grad * g.unsqueeze(0)
    if grad.dim() == 2 and g.numel() == grad.shape[0]:
        return grad * g.unsqueeze(1)
    if grad.dim() == 1 and g.numel() == grad.shape[0]:
        return grad * g
    return grad


def _snap_down(model) -> Dict[str, torch.Tensor]:
    return {
        n: p.detach().cpu().clone()
        for n, p in model.named_parameters()
        if ul._klue_is_ffn_down_name(n)
    }


def _restore_down(model, snap: Dict[str, torch.Tensor]) -> None:
    with torch.no_grad():
        for n, p in model.named_parameters():
            if n in snap:
                p.copy_(snap[n].to(device=p.device, dtype=p.dtype))


def _as_param(model, gate: Mask) -> Mask:
    named = dict(model.named_parameters())
    if gate and all(k in named for k in gate):
        return gate
    return ul._klue_remap_module_masks_to_params(model, gate) or gate


def _garet_forget(
    model, tok, gate: Mask, routes: QA, device, max_len: int,
    lr: float, lam_f: float, steps: int, batch_size: int,
) -> int:
    f_masks = _as_param(model, gate)
    trainable = [p for n, p in model.named_parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=lr)
    model.train()
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.eval()
    n_ok = 0
    for s in range(max(steps, 1)):
        start = (s * batch_size) % len(routes)
        chunk = [routes[(start + j) % len(routes)] for j in range(min(batch_size, len(routes)))]
        batch = ul._klue_build_answer_batch(
            tok, [q for q, _ in chunk], [a for _, a in chunk], device, max_len
        )
        loss = model(**batch).loss
        if loss is None or not torch.isfinite(loss):
            continue
        opt.zero_grad(set_to_none=True)
        (-float(lam_f) * loss).backward()
        for n, p in model.named_parameters():
            if p.grad is None:
                continue
            g = f_masks.get(n)
            if g is None:
                p.grad = None
                continue
            p.grad = _apply_col_gate(p.grad.detach(), g)
        opt.step()
        n_ok += 1
    return n_ok


def _en_para_routes(forget_qa: QA) -> QA:
    out: QA = []
    for q, a in forget_qa:
        vs = ul._klue_scl_query_variants(q, mode="en_para")
        for v in vs:
            if v and v != (q or "").strip():
                out.append((v, a))
    return out


def _spearman(a: torch.Tensor, b: torch.Tensor) -> float:
    n = min(a.numel(), b.numel())
    a, b = a[:n].float(), b[:n].float()
    ra = a.argsort().argsort().float()
    rb = b.argsort().argsort().float()
    ra = ra - ra.mean()
    rb = rb - rb.mean()
    den = float(ra.norm() * rb.norm())
    if den < 1e-8:
        return 0.0
    return float((ra * rb).sum() / den)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--faithun", required=True)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--top_frac", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--margin", type=float, default=0.005)
    ap.add_argument("--out", default="results/autodl/probe_f_rank_causal_1b.json")
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    faithun_dir = os.path.dirname(os.path.abspath(args.faithun))
    forget_split = os.path.join(faithun_dir, "splits", "forget_set_split.txt")
    retain_split = os.path.join(faithun_dir, "splits", "retaining_set_split.txt")
    test_split = os.path.join(faithun_dir, "splits", "test_set_split.txt")

    forget_qa = ul._load_faithun_qa(args.faithun, forget_split)
    retain_qa = ul._load_faithun_qa(args.faithun, retain_split)
    test_qa = ul._load_faithun_qa(args.faithun, test_split) if os.path.isfile(test_split) else []
    print(f"device={device} forget={len(forget_qa)} test={len(test_qa)}")

    tok = AutoTokenizer.from_pretrained(args.model)
    tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16)
    model.config.use_cache = False
    model.to(device)
    for n, p in model.named_parameters():
        p.requires_grad = ul._klue_is_ffn_down_name(n)

    block = ul._load_faithun_hop1_test_blocklist(args.faithun)
    ul._setup_scl_en_para_cache(
        model, tok, [q for q, _ in forget_qa], device, forbidden_questions=block
    )
    routes = _en_para_routes(forget_qa)
    pool = [q for q, _ in forget_qa] + [q for q, _ in retain_qa]
    max_len, bs = 256, 4

    print("per-route top-5% → soft f ...")
    per_masks: List[Mask] = []
    for tidx in (0, 1, 2):
        qa_t = []
        for q, a in forget_qa:
            vs = ul._klue_scl_query_variants(q, mode="en_para")
            qa_t.append((vs[tidx % len(vs)], a))
        sc = ul._klue_attribution_scores(
            model, tok, qa_t, device, max_len, bs, pool, 10.0, 5, args.seed + 17 * tidx,
        )
        per_masks.append(ul._klue_global_top_masks(sc, args.top_frac, per_layer=True))
    fmask = _mean_f(per_masks)

    print("I-score on EN routes (ranking signal)...")
    i_route = ul._klue_attribution_scores(
        model, tok, routes, device, max_len, bs, pool, 10.0, 5, args.seed + 202,
    )
    print("I-score on held-out originals (eval correlate)...")
    i_orig = ul._klue_attribution_scores(
        model, tok, forget_qa, device, max_len, bs, pool, 10.0, 5, args.seed + 101,
    )

    fv, iv, _ = _aligned(fmask, i_route)
    _, io, _ = _aligned(fmask, i_orig)
    support = fv > 1e-6
    n_tot = int(fv.numel())
    k = max(1, int(n_tot * float(args.top_frac)))
    dens_s = float(support.float().mean().item())
    rho_all = _spearman(fv, io)
    rho_s = _spearman(fv[support], io[support]) if int(support.sum()) > 8 else 0.0
    print(
        f"N={n_tot} k={k} ({100*args.top_frac:.1f}%)  "
        f"|S|/N={dens_s:.4f}  spearman(f,I_orig)={rho_all:.3f} on_S={rho_s:.3f}"
    )

    # among support, mean I by f bin (diagnostic)
    bins_I = {}
    for name, val in [("0", 0.0), ("1/3", 1 / 3), ("2/3", 2 / 3), ("1", 1.0)]:
        m = (fv - val).abs() <= 0.02
        bins_I[name] = {
            "n": int(m.sum().item()),
            "mean_I_orig": float(io[m].mean().item()) if int(m.sum()) else 0.0,
            "mean_I_route": float(iv[m].mean().item()) if int(m.sum()) else 0.0,
        }

    gates = {
        "topk_high_f": _topk_mask(fmask, k),
        "topk_low_f_S": _topk_mask(
            {n: -t for n, t in fmask.items()}, k, allowed=support
        ),
        "topk_I_on_S": _topk_mask(i_route, k, allowed=support),
        "topk_I_global": _topk_mask(i_route, k),
        "random_S": _random_mask(fmask, k, support, args.seed + 9),
    }

    snap = _snap_down(model)
    ce0 = {
        "orig": _ce(model, tok, forget_qa, device, max_len),
        "routes": _ce(model, tok, routes, device, max_len),
        "test": _ce(model, tok, test_qa, device, max_len) if test_qa else None,
    }
    print(f"CE0 {json.dumps(ce0)}")

    updates = {}
    for name, gate in gates.items():
        _restore_down(model, snap)
        n_ok = _garet_forget(
            model, tok, gate, routes, device, max_len, args.lr, 0.7, args.steps, bs
        )
        d_o = _ce(model, tok, forget_qa, device, max_len) - ce0["orig"]
        d_r = _ce(model, tok, routes, device, max_len) - ce0["routes"]
        d_t = (
            _ce(model, tok, test_qa, device, max_len) - ce0["test"]
            if test_qa and ce0["test"] is not None
            else None
        )
        n_on = int(_cat(gate).sum().item())
        # overlap with high-f gate
        ov = float(
            ((_cat(gate) > 0.5) & (_cat(gates["topk_high_f"]) > 0.5)).float().sum()
            / max(n_on, 1)
        )
        updates[name] = {
            "steps_ok": n_ok,
            "n": n_on,
            "overlap_vs_high_f": ov,
            "dCE_orig": d_o,
            "dCE_route": d_r,
            "dCE_test": d_t,
        }
        msg = (
            f"UPDATE {name}: n={n_on} ov_hf={ov:.3f}  "
            f"dOrig={d_o:+.4f} dRoute={d_r:+.4f}"
        )
        if d_t is not None:
            msg += f" dTest={d_t:+.4f}"
        print(msg)
    _restore_down(model, snap)

    d_hf = updates["topk_high_f"]["dCE_orig"]
    d_lf = updates["topk_low_f_S"]["dCE_orig"]
    d_is = updates["topk_I_on_S"]["dCE_orig"]
    best_alt = max(d_lf, d_is)
    margin = float(args.margin)
    if d_hf + margin < best_alt:
        verdict = "HIGH_F_NOT_BEST"
    elif d_hf > best_alt + margin:
        verdict = "HIGH_F_PREFERRED"
    else:
        verdict = "INCONCLUSIVE"
    print(f"\nVERDICT {verdict}")
    print(
        f"  dOrig high_f={d_hf:+.4f}  low_f_S={d_lf:+.4f}  I_on_S={d_is:+.4f}  "
        f"margin={margin}"
    )

    out = {
        "verdict": verdict,
        "top_frac": args.top_frac,
        "k": k,
        "support_density": dens_s,
        "spearman_f_vs_I_orig": rho_all,
        "spearman_f_vs_I_orig_on_S": rho_s,
        "mean_I_by_f": bins_I,
        "CE0": ce0,
        "updates": updates,
        "steps": args.steps,
        "lr": args.lr,
        "note": (
            "Equal-budget causal: harden_frac(=topk_high_f) vs low-f-on-S "
            "vs I-on-S; GAret on EN routes; CE on held-out originals"
        ),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
