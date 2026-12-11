#!/usr/bin/env python3
"""Verify Query Localization (Chen et al., ICLR 2025) on the current model.

QL claims, made testable here (FaithUn hop1_unlearn paraphrases, no hop1_test):

  H1  Query–KN: same-fact neighbor queries have low KN overlap (K_I-like).
  H2  Not just noise: same-fact Jaccard still exceeds cross-fact Jaccard.
  H3  Most facts are K_I: CS = |∩ KN| / |∪ KN| is low for a majority.
  H4  Causal: knocking out query A's top-KN raises CE more on A than on
      neighbor B (query-specific storage). On high-CS (K_C) facts, A and B
      should both jump.

Uses the same KLUE I-score + per-layer top-ρ masks as SCU/KLUE.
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


def _jaccard(a: torch.Tensor, b: torch.Tensor) -> float:
    a = a.float().reshape(-1) > 0.5
    b = b.float().reshape(-1) > 0.5
    inter = float((a & b).sum().item())
    union = float((a | b).sum().item())
    return inter / max(union, 1.0)


def _cs_intersect_union(masks: List[Dict[str, torch.Tensor]]) -> float:
    """Global CS = |∩| / |∪| over concatenated per-layer masks."""
    if len(masks) < 2:
        return 1.0
    names = list(masks[0].keys())
    inter_n = union_n = 0.0
    for name in names:
        bits = [(m[name].float().reshape(-1) > 0.5) for m in masks]
        inter = bits[0]
        union = bits[0]
        for b in bits[1:]:
            inter = inter & b
            union = union | b
        inter_n += float(inter.sum().item())
        union_n += float(union.sum().item())
    return inter_n / max(union_n, 1.0)


def _mean_pairwise_jaccard(masks: List[Dict[str, torch.Tensor]]) -> float:
    if len(masks) < 2:
        return 1.0
    names = list(masks[0].keys())
    vals = []
    for name in names:
        for i in range(len(masks)):
            for j in range(i + 1, len(masks)):
                vals.append(_jaccard(masks[i][name], masks[j][name]))
    return sum(vals) / max(len(vals), 1)


def _load_ql_neighbors(
    faithun: str, split: str, n_queries: int
) -> List[Tuple[List[str], str]]:
    """Same-fact English neighbors for a read-only QL probe.

    FaithUn hop1_unlearn has 1 question/fact. Real paraphrases live in hop1_test
    (official UA‡). This loader concatenates canonical + hop1_test questions.
    hop1_test is NOT used for training / GAret — probe only.
    """
    with open(faithun, encoding="utf-8") as f:
        raw = json.load(f)
    with open(split) as f:
        idx_set = {int(line.strip()) for line in f if line.strip()}
    clusters = []
    for eid in raw["data"]:
        for cat in raw["data"][eid]:
            clusters.append(cat)
    out = []
    for i, cat in enumerate(clusters):
        if i not in idx_set:
            continue
        hop = cat.get("hop1_unlearn") or {}
        tes = cat.get("hop1_test") or {}
        ans = hop.get("answers") or tes.get("answers") or ""
        qs, seen = [], set()
        for src in (hop.get("questions") or []) + (tes.get("questions") or []):
            q = str(src).strip()
            if q and q not in seen:
                seen.add(q)
                qs.append(q)
        if ans and len(qs) >= 2:
            out.append((qs[:n_queries], str(ans)))
    return out


@torch.no_grad()
def _ce(model, tok, q, a, device, max_len) -> float:
    batch = ul._klue_build_answer_batch(tok, [q], [a], device, max_len)
    loss = model(**batch).loss
    if loss is None or not torch.isfinite(loss):
        return float("nan")
    return float(loss.item())


def _knockout_ce(model, tok, q, a, device, max_len, module_masks) -> float:
    """Zero selected intermediate channels of FFN down_proj (Dai-style KN knockout)."""
    handles = []
    down = list(ul._klue_iter_ffn_down(model))
    name_to_mask = {n: m for n, m in module_masks.items()}

    def _find_mask(mod_name: str):
        if mod_name in name_to_mask:
            return name_to_mask[mod_name]
        for k, m in name_to_mask.items():
            if mod_name.endswith(k) or k.endswith(mod_name):
                return m
        return None

    for name, mod in down:
        mask = _find_mask(name)
        if mask is None:
            continue
        m = (mask.detach().float() > 0.5).to(device=next(mod.parameters()).device)
        # down_proj: y = x @ W^T, x is [..., d_ff]; KN is on d_ff (W.shape[1])
        def _hook(module, inputs, _m=m):
            x = inputs[0]
            if x.shape[-1] != _m.numel():
                return None
            scale = (1.0 - _m.to(dtype=x.dtype).view(*([1] * (x.ndim - 1)), -1))
            return (x * scale,)

        handles.append(mod.register_forward_pre_hook(_hook))
    try:
        return _ce(model, tok, q, a, device, max_len)
    finally:
        for h in handles:
            h.remove()


def otsu_threshold(values: List[float]) -> float:
    """1D Otsu on [0,1] scores (QL paper uses Otsu to split K_C / K_I)."""
    if not values:
        return 0.5
    xs = [max(0.0, min(1.0, float(v))) for v in values]
    hist = [0] * 32
    for v in xs:
        hist[min(31, int(v * 31))] += 1
    total = len(xs)
    sum_all = sum(i * hist[i] for i in range(32))
    w_b = 0
    sum_b = 0
    best = 0.0
    best_t = 0.5
    for i in range(32):
        w_b += hist[i]
        if w_b == 0:
            continue
        w_f = total - w_b
        if w_f == 0:
            break
        sum_b += i * hist[i]
        m_b = sum_b / w_b
        m_f = (sum_all - sum_b) / w_f
        var = w_b * w_f * (m_b - m_f) ** 2
        if var >= best:
            best = var
            best_t = (i + 0.5) / 31.0
    return best_t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--faithun", required=True)
    ap.add_argument("--forget_split", default=None)
    ap.add_argument("--n_queries", type=int, default=3)
    ap.add_argument("--top_frac", type=float, default=0.05)
    ap.add_argument("--max_facts", type=int, default=33)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max_seq_length", type=int, default=256)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    faithun_dir = os.path.dirname(os.path.abspath(args.faithun))
    forget_split = args.forget_split or os.path.join(
        faithun_dir, "splits", "forget_set_split.txt"
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    facts = _load_ql_neighbors(args.faithun, forget_split, args.n_queries)[: args.max_facts]
    if not facts:
        raise SystemExit("QL-probe: no facts with ≥2 neighbor questions")
    nq = min(len(qs) for qs, _ in facts)
    print(
        f"QL-probe: facts={len(facts)}  q/fact>={nq}  top_frac={args.top_frac}  "
        f"device={device}  neighbors=hop1_unlearn+hop1_test (probe only)"
    )

    tok = AutoTokenizer.from_pretrained(args.model)
    tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, local_files_only=True
    )
    model.config.use_cache = False
    model.to(device)
    model.eval()

    pool = [q for qs, _ in facts for q in qs]
    per_fact_masks: List[List[Dict[str, torch.Tensor]]] = []
    rows = []

    for fi, (qs, ans) in enumerate(facts):
        k = len(qs)
        masks = []
        for qi, q in enumerate(qs):
            print(f"  fact {fi+1}/{len(facts)}  q{qi+1}/{k}: {q[:70]}")
            sc = ul._klue_attribution_scores(
                model, tok, [(q, ans)], device, args.max_seq_length,
                args.batch_size, pool, 10.0, 5, args.seed + 17 * fi + qi,
            )
            masks.append(ul._klue_global_top_masks(sc, args.top_frac, per_layer=True))
        per_fact_masks.append(masks)
        jac = _mean_pairwise_jaccard(masks)
        cs = _cs_intersect_union(masks)
        rows.append({
            "fact": fi,
            "n_q": k,
            "mean_pairwise_jaccard": jac,
            "cs_inter_union": cs,
            "q0": qs[0][:120],
        })
        print(f"    Jaccard={jac:.4f}  CS={cs:.4f}")

    same_jacs = [r["mean_pairwise_jaccard"] for r in rows]
    same_cs = [r["cs_inter_union"] for r in rows]

    # Cross-fact control: query-0 mask of fact i vs query-0 mask of fact j
    cross = []
    for i in range(len(per_fact_masks)):
        for j in range(i + 1, len(per_fact_masks)):
            cross.append(_mean_pairwise_jaccard(
                [per_fact_masks[i][0], per_fact_masks[j][0]]
            ))

    thr = otsu_threshold(same_cs)
    n_ki = sum(1 for c in same_cs if c < thr)
    mean_same = sum(same_jacs) / max(len(same_jacs), 1)
    mean_cross = sum(cross) / max(len(cross), 1)
    mean_cs = sum(same_cs) / max(len(same_cs), 1)

    print("\n======== geometry ========")
    print(f"same-fact mean pairwise Jaccard = {mean_same:.4f}")
    print(f"cross-fact q0 Jaccard           = {mean_cross:.4f}")
    print(f"same-fact mean CS |∩|/|∪|      = {mean_cs:.4f}")
    print(f"Otsu CS threshold               = {thr:.4f}  K_I={n_ki}/{len(same_cs)} "
          f"({100.0 * n_ki / max(len(same_cs), 1):.1f}%)")

    # H4 causal knockout on each fact: mask of q0 applied to q0 vs q1
    print("\n======== causal knockout (q0 KN) ========")
    d_match, d_nbr, d_ratio_ki, d_ratio_kc = [], [], [], []
    for fi, (qs, ans) in enumerate(facts):
        if len(qs) < 2:
            continue
        ce0 = _ce(model, tok, qs[0], ans, device, args.max_seq_length)
        ce1 = _ce(model, tok, qs[1], ans, device, args.max_seq_length)
        k0 = _knockout_ce(
            model, tok, qs[0], ans, device, args.max_seq_length, per_fact_masks[fi][0]
        )
        k1 = _knockout_ce(
            model, tok, qs[1], ans, device, args.max_seq_length, per_fact_masks[fi][0]
        )
        dm, dn = k0 - ce0, k1 - ce1
        d_match.append(dm)
        d_nbr.append(dn)
        tag = "K_I" if same_cs[fi] < thr else "K_C"
        if tag == "K_I":
            d_ratio_ki.append(dm - dn)
        else:
            d_ratio_kc.append(dm - dn)
        print(
            f"  fact {fi+1:02d} {tag} CS={same_cs[fi]:.3f}  "
            f"ΔCE_match={dm:+.3f}  ΔCE_nbr={dn:+.3f}"
        )

    def _avg(xs):
        return sum(xs) / max(len(xs), 1)

    print("\n======== verdict ========")
    h1 = mean_same < 0.25
    h2 = mean_same > mean_cross * 1.15
    h3 = (n_ki / max(len(same_cs), 1)) >= 0.5
    h4 = _avg(d_match) > _avg(d_nbr) + 0.02
    print(f"H1 query-KN low overlap (Jaccard<0.25):     {'SUPPORT' if h1 else 'WEAK/REJECT'}  "
          f"(J={mean_same:.3f})")
    print(f"H2 same-fact > cross-fact Jaccard:          {'SUPPORT' if h2 else 'WEAK/REJECT'}  "
          f"(same={mean_same:.3f} cross={mean_cross:.3f})")
    print(f"H3 majority K_I by Otsu CS:                 {'SUPPORT' if h3 else 'WEAK/REJECT'}  "
          f"(K_I={n_ki}/{len(same_cs)})")
    print(f"H4 knockout hurts matched query more:       {'SUPPORT' if h4 else 'WEAK/REJECT'}  "
          f"(Δmatch={_avg(d_match):.3f} Δnbr={_avg(d_nbr):.3f})")
    print(f"   K_I  (Δmatch-Δnbr)={_avg(d_ratio_ki):.3f}  n={len(d_ratio_ki)}")
    print(f"   K_C  (Δmatch-Δnbr)={_avg(d_ratio_kc):.3f}  n={len(d_ratio_kc)}")

    n_ok = int(h1) + int(h2) + int(h3) + int(h4)
    if n_ok >= 3:
        overall = "SUPPORT_QL"
    elif n_ok == 2:
        overall = "PARTIAL"
    else:
        overall = "REJECT_QL"
    print(f"OVERALL: {overall}  ({n_ok}/4)")

    payload = {
        "overall": overall,
        "mean_same_jaccard": mean_same,
        "mean_cross_jaccard": mean_cross,
        "mean_cs": mean_cs,
        "otsu_cs": thr,
        "n_ki": n_ki,
        "n_facts": len(same_cs),
        "delta_ce_match": _avg(d_match),
        "delta_ce_neighbor": _avg(d_nbr),
        "h1": h1, "h2": h2, "h3": h3, "h4": h4,
        "facts": rows,
    }
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
