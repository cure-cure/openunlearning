#!/usr/bin/env python3
"""Probe: does multi-query coverage f rank the neurons we actually need to forget?

Claim (SCU)
-----------
f_i = fraction of EN paraphrases whose top-5% KN includes i.
Those high-f neurons are the ones to unlearn, and larger f ⇒ forget harder.

Q1 Rank  f (from 3 EN paras, originals held out) vs I-score on:
     originals (the forget-eval queries) — main
     the 3 routes (sanity)
     shuffled f vs I_orig (null)
   Also mean I_orig in bins f∈{0, 1/3, 2/3, 1}.

Q2 Causal  equal-count GAret on each bin (k = |{f=1}| columns):
     f=1, f=2/3, f=1/3, random f=0
   ΔCE on held-out originals should be monotone in f.

hop1_test: blocklist only, never loc / GAret / I-score.

Verdict
-------
  SUPPORT_COVERAGE  spearman(f, I_orig) ≫ shuffle AND ΔCE(f=1) > ΔCE(f=0)
  WEAK_RANK         correlation yes, GAret not monotone / too weak
  REJECT_COVERAGE   f does not track I_orig (multi-query picks the wrong neurons)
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


def _aligned_pair(a: Mask, b: Mask) -> Tuple[torch.Tensor, torch.Tensor]:
    keys = sorted(set(a) & set(b))
    va = torch.cat([a[k].detach().float().reshape(-1).cpu() for k in keys])
    vb = torch.cat([b[k].detach().float().reshape(-1).cpu() for k in keys])
    return va, vb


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


def _en_para_routes(forget_qa: QA) -> QA:
    out: QA = []
    for q, a in forget_qa:
        vs = ul._klue_scl_query_variants(q, mode="en_para")
        for v in vs:
            if v and v != (q or "").strip():
                out.append((v, a))
    return out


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


def _mean_f(per: List[Mask]) -> Mask:
    keys = sorted(per[0])
    out = {}
    kq = float(len(per))
    for name in keys:
        acc = None
        for m in per:
            t = m[name].float()
            acc = t if acc is None else acc + t
        out[name] = acc / kq
    return out


def _bin_eq(f: Mask, val: float, atol: float = 0.02) -> Mask:
    return {k: ((t - val).abs() <= atol).to(t.dtype) for k, t in f.items()}


def _subsample_ones(mask: Mask, k: int, seed: int) -> Mask:
    keys = sorted(mask)
    flats = [mask[n].detach().float().reshape(-1).cpu() for n in keys]
    cat = torch.cat(flats)
    idx = (cat > 0.5).nonzero(as_tuple=False).view(-1)
    if idx.numel() == 0:
        return {n: torch.zeros_like(mask[n]) for n in keys}
    g = torch.Generator()
    g.manual_seed(int(seed))
    take = min(int(k), int(idx.numel()))
    perm = idx[torch.randperm(idx.numel(), generator=g)[:take]]
    keep = torch.zeros_like(cat)
    keep[perm] = 1.0
    out = {}
    cur = 0
    for n, t in zip(keys, flats):
        npos = t.numel()
        out[n] = keep[cur : cur + npos].view_as(mask[n]).to(dtype=mask[n].dtype, device=mask[n].device)
        cur += npos
    return out


def _bin_stats(f: Mask, score: Mask) -> dict:
    fv, sv = _aligned_pair(f, score)
    rows = {}
    for name, val in [("0", 0.0), ("1/3", 1.0 / 3.0), ("2/3", 2.0 / 3.0), ("1", 1.0)]:
        m = (fv - val).abs() <= 0.02
        rows[name] = {
            "n": int(m.sum().item()),
            "mean_I": float(sv[m].mean().item()) if int(m.sum()) else 0.0,
        }
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--faithun", required=True)
    p.add_argument("--steps", type=int, default=24)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--top_frac", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="probe_coverage_importance_result.json")
    args = p.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    faithun_dir = os.path.dirname(os.path.abspath(args.faithun))
    forget_split = os.path.join(faithun_dir, "splits", "forget_set_split.txt")
    retain_split = os.path.join(faithun_dir, "splits", "retaining_set_split.txt")

    forget_qa = ul._load_faithun_qa(args.faithun, forget_split)
    retain_qa = ul._load_faithun_qa(args.faithun, retain_split)
    print(f"device={device} forget={len(forget_qa)} (orig held out of loc)")

    tok = AutoTokenizer.from_pretrained(args.model)
    tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16)
    model.config.use_cache = False
    model.to(device)
    for n, p in model.named_parameters():
        p.requires_grad = ul._klue_is_ffn_down_name(n)

    block = ul._load_faithun_hop1_test_blocklist(args.faithun)
    print(f"en_para cache blocklist={len(block)}")
    ul._setup_scl_en_para_cache(
        model, tok, [q for q, _ in forget_qa], device, forbidden_questions=block
    )
    routes = _en_para_routes(forget_qa)
    pool = [q for q, _ in forget_qa] + [q for q, _ in retain_qa]
    max_len, bs = 256, 4

    print("per-route top-5% (3 en_para slots)...")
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
    print("I-score on held-out originals...")
    i_orig = ul._klue_attribution_scores(
        model, tok, forget_qa, device, max_len, bs, pool, 10.0, 5, args.seed + 101,
    )
    print("I-score on the 3 EN routes...")
    i_route = ul._klue_attribution_scores(
        model, tok, routes, device, max_len, bs, pool, 10.0, 5, args.seed + 202,
    )

    fv, io = _aligned_pair(fmask, i_orig)
    _, ir = _aligned_pair(fmask, i_route)
    ir = ir[: fv.numel()]
    g = torch.Generator()
    g.manual_seed(args.seed + 7)
    f_shuf = fv[torch.randperm(fv.numel(), generator=g)]
    pos = fv > 1e-6
    rank = {
        "spearman_f_vs_I_orig": _spearman(fv, io),
        "spearman_f_vs_I_route": _spearman(fv, ir),
        "spearman_shuffle_vs_I_orig": _spearman(f_shuf, io),
        "spearman_f_vs_I_orig_on_support": _spearman(fv[pos], io[pos]) if int(pos.sum()) > 8 else 0.0,
        "mean_I_orig_by_f": _bin_stats(fmask, i_orig),
        "mean_I_route_by_f": _bin_stats(fmask, i_route),
    }
    print("RANK", json.dumps(rank, indent=2))

    n1 = int((_cat(_bin_eq(fmask, 1.0)) > 0.5).sum().item())
    n23 = int((_cat(_bin_eq(fmask, 2.0 / 3.0)) > 0.5).sum().item())
    n13 = int((_cat(_bin_eq(fmask, 1.0 / 3.0)) > 0.5).sum().item())
    k = min(x for x in (n1, n23, n13) if x > 0)
    print(f"bin sizes f=1/{n1} f=2/3/{n23} f=1/3/{n13}  equal-count k={k}")
    bins = {
        "f=1": _subsample_ones(_bin_eq(fmask, 1.0), k, args.seed),
        "f=2/3": _subsample_ones(_bin_eq(fmask, 2.0 / 3.0), k, args.seed + 1),
        "f=1/3": _subsample_ones(_bin_eq(fmask, 1.0 / 3.0), k, args.seed + 2),
        "f=0": _subsample_ones(_bin_eq(fmask, 0.0), k, args.seed + 3),
    }
    for name, m in bins.items():
        print(f"  {name} active={int(_cat(m).sum().item())}")

    snap = _snap_down(model)
    ce0_o = _ce(model, tok, forget_qa, device, max_len)
    ce0_r = _ce(model, tok, routes, device, max_len)
    print(f"CE0 orig={ce0_o:.4f} routes={ce0_r:.4f}")

    updates = {}
    order = []
    for name, gate in bins.items():
        _restore_down(model, snap)
        n_ok = _garet_forget(
            model, tok, gate, routes, device, max_len, args.lr, 0.7, args.steps, bs
        )
        d_o = _ce(model, tok, forget_qa, device, max_len) - ce0_o
        d_r = _ce(model, tok, routes, device, max_len) - ce0_r
        updates[name] = {"steps_ok": n_ok, "dCE_orig": d_o, "dCE_route": d_r, "n": int(_cat(gate).sum())}
        order.append((name, d_o))
        print(f"UPDATE {name}: dOrig={d_o:+.4f} dRoute={d_r:+.4f} n={updates[name]['n']}")
    _restore_down(model, snap)

    d1, d0 = updates["f=1"]["dCE_orig"], updates["f=0"]["dCE_orig"]
    rho = rank["spearman_f_vs_I_orig"]
    rho_s = rank["spearman_shuffle_vs_I_orig"]
    bins_I = rank["mean_I_orig_by_f"]
    monotone_I = bins_I["1"]["mean_I"] > bins_I["0"]["mean_I"] + 1e-6
    if rho > rho_s + 0.15 and rho > 0.15 and d1 > d0 + 0.01 and monotone_I:
        verdict = "SUPPORT_COVERAGE"
    elif rho > rho_s + 0.10 and monotone_I:
        verdict = "WEAK_RANK"
    else:
        verdict = "REJECT_COVERAGE"
    print(f"\nVERDICT {verdict}")
    print(
        f"  rho(f,I_orig)={rho:.3f} vs shuffle={rho_s:.3f}; "
        f"meanI f=1 {bins_I['1']['mean_I']:.4f} f=0 {bins_I['0']['mean_I']:.4f}; "
        f"dCE orig f=1 {d1:+.4f} f=0 {d0:+.4f}"
    )

    out = {
        "verdict": verdict,
        "rank": rank,
        "k_equal": k,
        "CE0": {"orig": ce0_o, "routes": ce0_r},
        "updates": updates,
        "note": "f from 3 EN paras; originals only as I-score/CE eval",
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
