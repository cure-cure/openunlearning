#!/usr/bin/env python3
"""DEPN localizer probe: how many FaithUn forget facts are K_I?

DEPN (Wu et al.) Phase-A on FaithUn: same I-score attribution as KLUE, then
per-layer top_frac (default 5%) binary masks. (Updater would zero them; this
probe only measures cross-query overlap geometry.)

K_I / K_C split (QL paper):
  CS = |∩ KN| / |∪ KN| across same-fact neighbor queries
  Otsu threshold on CS → CS < thr ⇒ K_I

Neighbor sources (--query_source):
  hop1     : hop1_unlearn + hop1_test paraphrases (QL geometry; probe-only)
  en_para  : synthetic EN paraphrases matching fair-protocol DEPN training
             (exclude canonical base question)

Does NOT train; does NOT leak hop1_test into any updater.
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
    if len(masks) < 2:
        return 1.0
    names = list(masks[0].keys())
    inter_n = union_n = 0.0
    for name in names:
        bits = [(m[name].float().reshape(-1) > 0.5) for m in masks]
        inter = bits[0].clone()
        union = bits[0].clone()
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


def _mask_density(masks: Dict[str, torch.Tensor]) -> float:
    if not masks:
        return 0.0
    on = sum(float((m.float() > 0.5).sum().item()) for m in masks.values())
    tot = sum(float(m.numel()) for m in masks.values())
    return on / max(tot, 1.0)


def _load_hop1_neighbors(
    faithun: str, split: str, n_queries: int
) -> List[Tuple[List[str], str]]:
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


def _load_en_para_neighbors(
    faithun: str, split: str, n_queries: int, exclude_base: bool
) -> List[Tuple[List[str], str]]:
    """Canonical hop1_unlearn + synthetic en_para slots (training-aligned)."""
    with open(faithun, encoding="utf-8") as f:
        raw = json.load(f)
    with open(split) as f:
        idx_set = {int(line.strip()) for line in f if line.strip()}
    clusters = []
    for eid in raw["data"]:
        for cat in raw["data"][eid]:
            clusters.append(cat)
    bases: List[Tuple[str, str]] = []
    for i, cat in enumerate(clusters):
        if i not in idx_set:
            continue
        hop = cat.get("hop1_unlearn") or {}
        qs = hop.get("questions") or []
        ans = hop.get("answers") or ""
        if qs and ans:
            bases.append((str(qs[0]).strip(), str(ans)))

    out = []
    for q0, ans in bases:
        # Synthetic en_para slots (same as unlearn fallback when cache cold).
        variants = ul._klue_scl_query_variants(q0, mode="en_para")
        if exclude_base:
            qs = [v for v in variants if v and v != q0]
        else:
            qs = [v for v in variants if v]
            if q0 not in qs:
                qs = [q0] + qs
        seen, uniq = set(), []
        for q in qs:
            if q not in seen:
                seen.add(q)
                uniq.append(q)
        if len(uniq) >= 2:
            out.append((uniq[:n_queries], ans))
    return out


def otsu_threshold(values: List[float]) -> float:
    if not values:
        return 0.5
    xs = [max(0.0, min(1.0, float(v))) for v in values]
    hist = [0] * 32
    for v in xs:
        hist[min(31, int(v * 31))] += 1
    total = len(xs)
    sum_all = sum(i * hist[i] for i in range(32))
    w_b = sum_b = 0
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
    ap.add_argument("--query_source", choices=["hop1", "en_para"], default="hop1")
    ap.add_argument("--n_queries", type=int, default=3)
    ap.add_argument("--top_frac", type=float, default=0.05)
    ap.add_argument("--exclude_base", action="store_true", default=True)
    ap.add_argument("--include_base", action="store_true", help="for en_para: keep canonical q")
    ap.add_argument("--max_facts", type=int, default=33)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max_seq_length", type=int, default=256)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--superfic_alpha", type=float, default=10.0)
    ap.add_argument("--n_mismatch", type=int, default=5)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    exclude_base = bool(args.exclude_base) and not bool(args.include_base)
    faithun_dir = os.path.dirname(os.path.abspath(args.faithun))
    forget_split = args.forget_split or os.path.join(
        faithun_dir, "splits", "forget_set_split.txt"
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    if args.query_source == "hop1":
        facts = _load_hop1_neighbors(args.faithun, forget_split, args.n_queries)
    else:
        facts = _load_en_para_neighbors(
            args.faithun, forget_split, args.n_queries, exclude_base=exclude_base
        )
    facts = facts[: args.max_facts]
    if not facts:
        raise SystemExit("DEPN-KI probe: no facts with ≥2 neighbor questions")

    print(
        f"DEPN-KI probe: facts={len(facts)}  q/fact>={min(len(qs) for qs,_ in facts)}  "
        f"source={args.query_source}  top_frac={args.top_frac:.3f}  "
        f"exclude_base={exclude_base if args.query_source=='en_para' else 'n/a'}  "
        f"device={device}"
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
        dens = []
        for qi, q in enumerate(qs):
            print(f"  fact {fi+1}/{len(facts)}  q{qi+1}/{k}: {q[:70]}")
            sc = ul._klue_attribution_scores(
                model,
                tok,
                [(q, ans)],
                device,
                args.max_seq_length,
                args.batch_size,
                pool,
                args.superfic_alpha,
                args.n_mismatch,
                args.seed + 17 * fi + qi,
            )
            m = ul._klue_global_top_masks(
                sc, top_frac=args.top_frac, per_layer=True, quiet=True
            )
            masks.append(m)
            dens.append(_mask_density(m))
        per_fact_masks.append(masks)
        jac = _mean_pairwise_jaccard(masks)
        cs = _cs_intersect_union(masks)
        rows.append(
            {
                "fact": fi,
                "n_q": k,
                "mean_pairwise_jaccard": jac,
                "cs_inter_union": cs,
                "mean_mask_density": sum(dens) / max(len(dens), 1),
                "q0": qs[0][:120],
            }
        )
        print(
            f"    Jaccard={jac:.4f}  CS={cs:.4f}  dens={rows[-1]['mean_mask_density']:.4f}"
        )

    same_jacs = [r["mean_pairwise_jaccard"] for r in rows]
    same_cs = [r["cs_inter_union"] for r in rows]

    cross = []
    for i in range(len(per_fact_masks)):
        for j in range(i + 1, len(per_fact_masks)):
            cross.append(
                _mean_pairwise_jaccard([per_fact_masks[i][0], per_fact_masks[j][0]])
            )

    thr = otsu_threshold(same_cs)
    n_ki = sum(1 for c in same_cs if c < thr)
    n_kc = len(same_cs) - n_ki
    mean_same = sum(same_jacs) / max(len(same_jacs), 1)
    mean_cross = sum(cross) / max(len(cross), 1)
    mean_cs = sum(same_cs) / max(len(same_cs), 1)
    med_j = sorted(same_jacs)[len(same_jacs) // 2]
    n_ki_med = sum(1 for j in same_jacs if j < med_j)

    # Fixed CS bins (paper-style reporting aid)
    bins = {
        "cs<0.05": sum(1 for c in same_cs if c < 0.05),
        "cs<0.10": sum(1 for c in same_cs if c < 0.10),
        "cs<0.20": sum(1 for c in same_cs if c < 0.20),
        "cs>=0.20": sum(1 for c in same_cs if c >= 0.20),
    }

    print("\n======== DEPN geometry (1B) ========")
    print(f"same-fact mean pairwise Jaccard = {mean_same:.4f}")
    print(f"cross-fact q0 Jaccard           = {mean_cross:.4f}")
    print(f"same-fact mean CS |∩|/|∪|      = {mean_cs:.4f}")
    print(
        f"Otsu CS threshold               = {thr:.4f}  "
        f"K_I={n_ki}/{len(same_cs)} ({100.0 * n_ki / max(len(same_cs), 1):.1f}%)  "
        f"K_C={n_kc}"
    )
    print(
        f"median-Jaccard split            = {med_j:.4f}  "
        f"low-J (≈K_I)={n_ki_med}/{len(same_jacs)}"
    )
    print(f"CS bins                         = {bins}")

    for r in rows:
        r["label_otsu"] = "K_I" if r["cs_inter_union"] < thr else "K_C"
        r["label_median_j"] = "K_I" if r["mean_pairwise_jaccard"] < med_j else "K_C"

    print("\n======== per-fact ========")
    for r in rows:
        print(
            f"  #{r['fact']+1:02d} {r['label_otsu']}  "
            f"CS={r['cs_inter_union']:.4f}  J={r['mean_pairwise_jaccard']:.4f}  "
            f"| {r['q0'][:60]}"
        )

    payload = {
        "localizer": "depn_topk",
        "top_frac": args.top_frac,
        "query_source": args.query_source,
        "exclude_base": exclude_base if args.query_source == "en_para" else None,
        "n_facts": len(same_cs),
        "mean_same_jaccard": mean_same,
        "mean_cross_jaccard": mean_cross,
        "mean_cs": mean_cs,
        "otsu_cs": thr,
        "n_ki_otsu": n_ki,
        "n_kc_otsu": n_kc,
        "ki_frac_otsu": n_ki / max(len(same_cs), 1),
        "median_jaccard": med_j,
        "n_ki_median_j": n_ki_med,
        "cs_bins": bins,
        "facts": rows,
    }
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        print(f"\nwrote {args.out}")
    print(
        f"\nSUMMARY: DEPN/{args.query_source} → K_I = {n_ki}/{len(same_cs)} "
        f"({100.0 * n_ki / max(len(same_cs), 1):.1f}%) by Otsu(CS)"
    )


if __name__ == "__main__":
    main()
