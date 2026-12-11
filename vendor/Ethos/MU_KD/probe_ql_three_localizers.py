#!/usr/bin/env python3
"""QL three localizers → K_I fraction on FaithUn forget (1B).

Reproduces Chen et al. ICLR 2025 (QL) Appendix D localization family on the
current memorized Llama-3.2-1B, then measures KN-Consistency Score and K_I%.

Methods (activation-space IG on FFN intermediate = down_proj input):
  dai   — Dai et al. 2022 Integrated Gradients, zero baseline
  sig   — Enguehard 2023 Sequential-IG adaptation for AR LMs (pad baseline;
          QL App.D notes pad/mask baseline for GPT-style models)
  amig  — Chen et al. 2024a Architecture-adapted Multilingual IG
          (eos-baseline prompt, Attr aggregated over tokens then normalized)

Selection (QL): Attr > τ · max_Attr per layer (default τ=0.1). Also report
top-5% density-matched masks as a sensitivity check.

CS = |∩|/|∪| over same-fact neighbor KN sets; K_I via Otsu(CS) and static 0.3.
Neighbors: hop1_unlearn + hop1_test (probe-only; not used for training).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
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
    """CS_orig = |∩| / |∪| (strict; all-query intersection)."""
    if len(masks) < 2:
        return 1.0
    names = list(masks[0].keys())
    inter_n = union_n = 0.0
    for name in names:
        bits = [(m[name].float().reshape(-1) > 0.5) for m in masks]
        inter = bits[0].clone()
        union = bits[0].clone()
        for b in bits[1:]:
            inter &= b
            union |= b
        inter_n += float(inter.sum().item())
        union_n += float(union.sum().item())
    return inter_n / max(union_n, 1.0)


def _cs_relaxed(masks: List[Dict[str, torch.Tensor]]) -> float:
    """QL paper CS (Eq.1 relaxation): |{n : appears in ≥2 KN sets}| / |∪|.

    Primary metric for K_I / K_C classification in Chen et al. ICLR 2025.
    """
    if len(masks) < 2:
        return 1.0
    names = list(masks[0].keys())
    multi_n = union_n = 0.0
    for name in names:
        bits = [(m[name].float().reshape(-1) > 0.5) for m in masks]
        # count[i] = how many queries select neuron i
        count = bits[0].long().clone()
        union = bits[0].clone()
        for b in bits[1:]:
            count = count + b.long()
            union |= b
        multi_n += float((count >= 2).sum().item())
        union_n += float(union.sum().item())
    return multi_n / max(union_n, 1.0)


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


def _norm_ans(s: str) -> str:
    chars = [(ch.lower() if ch.isalnum() or ch.isspace() else " ") for ch in (s or "")]
    return " ".join("".join(chars).split())


def _answer_hit(pred: str, gold: str) -> bool:
    g = _norm_ans(gold)
    p = _norm_ans(pred)
    if not g:
        return False
    if g in p:
        return True
    gtoks = [t for t in g.split() if len(t) > 2]
    return bool(gtoks) and all(t in p.split() for t in gtoks)


@torch.no_grad()
def _generate_answer(
    model, tok, q: str, device, max_new: int = 32
) -> str:
    prompt = (q or "").strip()
    if prompt and prompt[-1] not in ".?":
        prompt = prompt + "?"
    text = f"Question: {prompt}\nAnswer:"
    enc = tok(text, return_tensors="pt")
    enc = {k: v.to(device) for k, v in enc.items()}
    out = model.generate(
        **enc,
        max_new_tokens=int(max_new),
        do_sample=False,
        pad_token_id=tok.pad_token_id or tok.eos_token_id,
    )
    return tok.decode(out[0][enc["input_ids"].shape[1] :], skip_special_tokens=True)


@torch.no_grad()
def _generate_knows(
    model, tok, q: str, a: str, device, max_new: int = 32
) -> bool:
    return _answer_hit(_generate_answer(model, tok, q, device, max_new), a)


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


def _load_hop1_pool(
    faithun: str, split_paths: List[str], n_queries: int
) -> List[Tuple[List[str], str]]:
    seen = set()
    out: List[Tuple[List[str], str]] = []
    for sp in split_paths:
        if not sp or not os.path.isfile(sp):
            continue
        for qs, ans in _load_hop1_neighbors(faithun, sp, n_queries):
            key = (qs[0], ans)
            if key in seen:
                continue
            seen.add(key)
            out.append((qs, ans))
    return out


def _filter_known_facts(
    model,
    tok,
    facts: List[Tuple[List[str], str]],
    device,
    *,
    min_known: int,
    max_facts: int,
) -> Tuple[List[Tuple[List[str], str]], dict]:
    kept = []
    n_ok = []
    for qs, ans in facts:
        hits = sum(1 for q in qs if _generate_knows(model, tok, q, ans, device))
        n_ok.append(hits)
        if hits >= int(min_known):
            kept.append((qs, ans))
        if len(kept) >= int(max_facts):
            break
    stats = {
        "n_cand": len(facts),
        "n_kept": len(kept),
        "min_known": int(min_known),
        "hit_hist": {
            str(k): sum(1 for x in n_ok if x == k) for k in range(0, 8)
        },
    }
    return kept, stats


def _mask_density(masks: Dict[str, torch.Tensor]) -> float:
    if not masks:
        return 0.0
    on = sum(float((m > 0.5).float().sum().item()) for m in masks.values())
    tot = sum(float(m.numel()) for m in masks.values())
    return on / max(tot, 1.0)


def _scores_to_masks_thr(
    scores: Dict[str, torch.Tensor], thr_ratio: float
) -> Dict[str, torch.Tensor]:
    out = {}
    for name, sc in scores.items():
        t = sc.float().abs()
        mx = float(t.max().item()) if t.numel() else 0.0
        if mx <= 0:
            out[name] = torch.zeros_like(t)
        else:
            out[name] = (t > thr_ratio * mx).float()
    return out


def _scores_to_masks_topk(
    scores: Dict[str, torch.Tensor], top_frac: float
) -> Dict[str, torch.Tensor]:
    out = {}
    for name, sc in scores.items():
        t = sc.float().abs()
        k = max(1, int(t.numel() * float(top_frac)))
        _, idx = torch.topk(t, k=k)
        m = torch.zeros_like(t)
        m[idx] = 1.0
        out[name] = m
    return out


@torch.no_grad()
def _capture_ffn_intermediates(model, batch) -> Dict[str, torch.Tensor]:
    acts: Dict[str, torch.Tensor] = {}
    hooks = []
    for name, mod in ul._klue_iter_ffn_down(model):

        def _hook(_m, inp, _out, n=name):
            acts[n] = inp[0].detach()

        hooks.append(mod.register_forward_hook(_hook))
    model(**batch)
    for h in hooks:
        h.remove()
    return acts


def _baseline_token_id(tok, mode: str) -> int:
    """Resolve baseline fill id; keep SIG ≠ AMIG even if pad_token == eos."""
    eos = tok.eos_token_id
    if mode == "eos":
        if eos is None:
            raise RuntimeError("tokenizer has no eos_token_id")
        return int(eos)
    if mode == "pad":
        pad = tok.pad_token_id
        if pad is not None and pad != eos:
            return int(pad)
        unk = tok.unk_token_id
        if unk is not None and unk != eos:
            print(f"[SIG] pad==eos; using unk_token_id={unk} as pad baseline")
            return int(unk)
        bos = tok.bos_token_id
        if bos is not None and bos != eos:
            print(f"[SIG] pad==eos; using bos_token_id={bos} as pad baseline")
            return int(bos)
        # last resort: id 0 if distinct
        if eos != 0:
            print("[SIG] pad==eos; using token id 0 as pad baseline")
            return 0
        print("[SIG] WARN: could not find pad≠eos; falling back to eos")
        return int(eos)
    raise ValueError(mode)


def _baseline_batch(tok, batch, mode: str, device, max_len: int):
    """Build baseline input_ids for SIG (pad≠eos) / AMIG (eos)."""
    ids = batch["input_ids"]
    B, S = ids.shape
    fill = _baseline_token_id(tok, mode)
    base_ids = torch.full((B, S), int(fill), device=device, dtype=ids.dtype)
    return {
        "input_ids": base_ids,
        "attention_mask": batch["attention_mask"],
    }


def _ig_neuron_scores(
    model,
    tok,
    q: str,
    a: str,
    device,
    max_len: int,
    method: str,
    n_steps: int,
) -> Dict[str, torch.Tensor]:
    """Return per-layer Attr [D] for FFN intermediates (max over tokens).

    method: dai | sig | amig
    """
    model.eval()
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.eval()

    batch = ul._klue_build_answer_batch(tok, [q], [a], device, max_len)
    orig_acts = _capture_ffn_intermediates(model, batch)

    if method == "dai":
        base_acts = {n: torch.zeros_like(v) for n, v in orig_acts.items()}
    elif method == "sig":
        bbatch = _baseline_batch(tok, batch, "pad", device, max_len)
        # Baseline forward without labels
        b_in = {
            "input_ids": bbatch["input_ids"],
            "attention_mask": bbatch["attention_mask"],
        }
        raw = _capture_ffn_intermediates(model, b_in)
        # Align shapes if needed
        base_acts = {}
        for n, o in orig_acts.items():
            b = raw.get(n)
            if b is None or b.shape != o.shape:
                base_acts[n] = torch.zeros_like(o)
            else:
                base_acts[n] = b
    elif method == "amig":
        bbatch = _baseline_batch(tok, batch, "eos", device, max_len)
        b_in = {
            "input_ids": bbatch["input_ids"],
            "attention_mask": bbatch["attention_mask"],
        }
        raw = _capture_ffn_intermediates(model, b_in)
        base_acts = {}
        for n, o in orig_acts.items():
            b = raw.get(n)
            if b is None or b.shape != o.shape:
                base_acts[n] = torch.zeros_like(o)
            else:
                base_acts[n] = b
    else:
        raise ValueError(method)

    down = list(ul._klue_iter_ffn_down(model))
    # Accumulate ∂L/∂x at interpolated points; Attr ∝ (x-x') * mean(−∂L/∂x)
    accum: Dict[str, torch.Tensor] = {
        n: torch.zeros(v.shape, dtype=torch.float32)
        for n, v in orig_acts.items()
    }

    for k in range(1, int(n_steps) + 1):
        alpha = float(k) / float(n_steps)
        grad_nodes: Dict[str, torch.Tensor] = {}
        hooks = []

        for name, mod in down:
            o = orig_acts[name]
            b = base_acts[name]

            def _pre(_m, inp, n=name, a=alpha, oo=o, bb=b):
                device_x = inp[0].device
                dtype = inp[0].dtype
                x = (bb.to(device=device_x, dtype=dtype) + a * (
                    oo.to(device=device_x, dtype=dtype) - bb.to(device=device_x, dtype=dtype)
                )).detach().requires_grad_(True)
                grad_nodes[n] = x
                return (x,)

            hooks.append(mod.register_forward_pre_hook(_pre))

        model.zero_grad(set_to_none=True)
        out = model(**batch)
        loss = out.loss
        if loss is None or not torch.isfinite(loss):
            for h in hooks:
                h.remove()
            continue
        loss.backward()
        for n, x in grad_nodes.items():
            if x.grad is None:
                continue
            # ∂logP/∂x = −∂CE/∂x
            accum[n] += (-x.grad.detach().float().cpu())
        for h in hooks:
            h.remove()
        model.zero_grad(set_to_none=True)

    scores: Dict[str, torch.Tensor] = {}
    for n, o in orig_acts.items():
        delta = (o.float().cpu() - base_acts[n].float().cpu())
        attr_tok = delta * (accum[n] / float(n_steps))  # [B,S,D]
        # max over tokens (Dai/QL style), mean over batch
        attr = attr_tok.max(dim=1).values.mean(dim=0)  # [D]
        if method == "amig":
            # App.D Eq.19-style: normalize across neurons (global positive mass)
            attr = attr.clamp_min(0)
            s = float(attr.sum().item())
            if s > 0:
                attr = attr / s
        scores[n] = attr
    return scores


def _eval_method(
    model,
    tok,
    facts: List[Tuple[List[str], str]],
    device,
    max_len: int,
    method: str,
    n_steps: int,
    thr_ratio: float,
    top_frac: float,
    seed: int,
) -> dict:
    print(f"\n======== localizer={method}  steps={n_steps}  thr={thr_ratio} ========")
    rows_thr = []
    rows_top = []
    masks_thr_all: List[List[Dict[str, torch.Tensor]]] = []
    masks_top_all: List[List[Dict[str, torch.Tensor]]] = []

    for fi, (qs, ans) in enumerate(facts):
        m_thr, m_top = [], []
        dens = []
        for qi, q in enumerate(qs):
            print(f"  [{method}] fact {fi+1}/{len(facts)} q{qi+1}/{len(qs)}: {q[:64]}")
            random.seed(seed + 1009 * fi + 17 * qi)
            torch.manual_seed(seed + 1009 * fi + 17 * qi)
            sc = _ig_neuron_scores(
                model, tok, q, ans, device, max_len, method, n_steps
            )
            mt = _scores_to_masks_thr(sc, thr_ratio)
            mk = _scores_to_masks_topk(sc, top_frac)
            m_thr.append(mt)
            m_top.append(mk)
            dens.append(_mask_density(mt))
        masks_thr_all.append(m_thr)
        masks_top_all.append(m_top)
        jac = _mean_pairwise_jaccard(m_thr)
        cs = _cs_relaxed(m_thr)
        cs_orig = _cs_intersect_union(m_thr)
        jac_k = _mean_pairwise_jaccard(m_top)
        cs_k = _cs_relaxed(m_top)
        cs_orig_k = _cs_intersect_union(m_top)
        rows_thr.append(
            {
                "fact": fi,
                "mean_pairwise_jaccard": jac,
                "cs_relaxed": cs,
                "cs_inter_union": cs_orig,
                "mean_mask_density": sum(dens) / max(len(dens), 1),
                "q0": qs[0][:120],
            }
        )
        rows_top.append(
            {
                "fact": fi,
                "mean_pairwise_jaccard": jac_k,
                "cs_relaxed": cs_k,
                "cs_inter_union": cs_orig_k,
                "q0": qs[0][:120],
            }
        )
        print(
            f"    thr: J={jac:.4f} CS_rel={cs:.4f} CS_orig={cs_orig:.4f} "
            f"dens={rows_thr[-1]['mean_mask_density']:.4f}"
            f"  | top{top_frac:.0%}: CS_rel={cs_k:.4f}"
        )

    def _summarize(rows, tag: str):
        # Primary: QL relaxed CS
        css = [r["cs_relaxed"] for r in rows]
        css_orig = [r["cs_inter_union"] for r in rows]
        jacs = [r["mean_pairwise_jaccard"] for r in rows]
        thr = otsu_threshold(css)
        n_ki_ot = sum(1 for c in css if c < thr)
        # Table 4 static = 0.1; Figure 3 example = 0.3
        n_ki_01 = sum(1 for c in css if c < 0.1)
        n_ki_03 = sum(1 for c in css if c < 0.3)
        mean_cs = sum(css) / max(len(css), 1)
        mean_cs_orig = sum(css_orig) / max(len(css_orig), 1)
        mean_j = sum(jacs) / max(len(jacs), 1)
        bins = {
            "cs<0.05": sum(1 for c in css if c < 0.05),
            "cs<0.10": sum(1 for c in css if c < 0.10),
            "cs<0.20": sum(1 for c in css if c < 0.20),
            "cs<0.30": sum(1 for c in css if c < 0.30),
            "cs>=0.30": sum(1 for c in css if c >= 0.30),
        }
        print(
            f"  [{method}/{tag}] meanCS_rel={mean_cs:.4f} meanCS_orig={mean_cs_orig:.4f} "
            f"meanJ={mean_j:.4f}"
        )
        print(
            f"  [{method}/{tag}] Otsu={thr:.4f} K_I={n_ki_ot}/{len(css)} "
            f"({100 * n_ki_ot / max(len(css), 1):.1f}%)  "
            f"static0.1 K_I={n_ki_01}/{len(css)} "
            f"({100 * n_ki_01 / max(len(css), 1):.1f}%)  "
            f"static0.3 K_I={n_ki_03}/{len(css)} "
            f"({100 * n_ki_03 / max(len(css), 1):.1f}%)"
        )
        print(f"  [{method}/{tag}] CS_rel bins={bins}")
        for r in rows:
            r["label_otsu"] = "K_I" if r["cs_relaxed"] < thr else "K_C"
            r["label_static01"] = "K_I" if r["cs_relaxed"] < 0.1 else "K_C"
            r["label_static03"] = "K_I" if r["cs_relaxed"] < 0.3 else "K_C"
        return {
            "cs_metric": "relaxed_ql",
            "mean_cs": mean_cs,
            "mean_cs_orig": mean_cs_orig,
            "mean_jaccard": mean_j,
            "otsu_cs": thr,
            "n_ki_otsu": n_ki_ot,
            "n_kc_otsu": len(css) - n_ki_ot,
            "ki_frac_otsu": n_ki_ot / max(len(css), 1),
            "n_ki_static01": n_ki_01,
            "ki_frac_static01": n_ki_01 / max(len(css), 1),
            "n_ki_static03": n_ki_03,
            "ki_frac_static03": n_ki_03 / max(len(css), 1),
            "cs_bins": bins,
            "facts": rows,
        }

    # cross-fact Jaccard for thr masks
    cross = []
    for i in range(len(masks_thr_all)):
        for j in range(i + 1, len(masks_thr_all)):
            cross.append(
                _mean_pairwise_jaccard([masks_thr_all[i][0], masks_thr_all[j][0]])
            )
    mean_cross = sum(cross) / max(len(cross), 1)

    sum_thr = _summarize(rows_thr, f"thr@{thr_ratio}")
    sum_top = _summarize(rows_top, f"topk@{top_frac}")
    sum_thr["mean_cross_jaccard"] = mean_cross
    dens_mean = sum(r["mean_mask_density"] for r in rows_thr) / max(len(rows_thr), 1)
    sum_thr["mean_mask_density"] = dens_mean
    print(f"  [{method}] cross-fact q0 Jaccard={mean_cross:.4f}  dens={dens_mean:.4f}")
    return {"thr": sum_thr, "topk": sum_top}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--faithun", required=True)
    ap.add_argument("--forget_split", default=None)
    ap.add_argument(
        "--pool",
        default="forget",
        help="comma list of FaithUn splits: forget,retain,test",
    )
    ap.add_argument(
        "--known_filter",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="keep only facts the loaded model already answers (pretrained knowledge)",
    )
    ap.add_argument(
        "--min_known",
        type=int,
        default=2,
        help="min paraphrases the model must answer correctly to keep a fact",
    )
    ap.add_argument("--n_queries", type=int, default=3)
    ap.add_argument("--max_facts", type=int, default=33)
    ap.add_argument("--n_steps", type=int, default=20, help="IG Riemann steps (QL paper=20)")
    ap.add_argument("--thr_ratio", type=float, default=0.1, help="Attr > thr·max per layer")
    ap.add_argument("--top_frac", type=float, default=0.05)
    ap.add_argument(
        "--protocol",
        default="A",
        help="A = QL-aligned CS_relaxed + static0.1/0.3 + Otsu + m=20",
    )
    ap.add_argument(
        "--methods",
        default="dai,sig,amig",
        help="comma list: dai,sig,amig",
    )
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max_seq_length", type=int, default=256)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    faithun_dir = os.path.dirname(os.path.abspath(args.faithun))
    forget_split = args.forget_split or os.path.join(
        faithun_dir, "splits", "forget_set_split.txt"
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    split_map = {
        "forget": forget_split,
        "retain": os.path.join(faithun_dir, "splits", "retaining_set_split.txt"),
        "test": os.path.join(faithun_dir, "splits", "test_set_split.txt"),
    }
    pool_names = [x.strip().lower() for x in str(args.pool).split(",") if x.strip()]
    split_paths = [split_map[n] for n in pool_names if n in split_map]
    facts = _load_hop1_pool(args.faithun, split_paths, args.n_queries)
    if not facts:
        raise SystemExit(f"no facts from pool={pool_names}")
    methods = [m.strip().lower() for m in args.methods.split(",") if m.strip()]
    for m in methods:
        if m not in ("dai", "sig", "amig"):
            raise SystemExit(f"unknown method {m}")

    tok = AutoTokenizer.from_pretrained(args.model)
    # Do NOT force pad=eos before resolving SIG baseline; keep ids distinct if possible.
    if tok.pad_token is None and tok.unk_token is not None:
        tok.pad_token = tok.unk_token
        print(f"tokenizer: set pad_token := unk_token ({tok.unk_token_id})")
    elif tok.pad_token is None:
        tok.pad_token = tok.eos_token
        print("tokenizer: pad_token was None; fell back to eos_token")
    print(
        f"tokenizer ids: pad={tok.pad_token_id} eos={tok.eos_token_id} "
        f"unk={tok.unk_token_id} bos={tok.bos_token_id}"
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, local_files_only=True
    )
    model.config.use_cache = False
    model.to(device)
    model.eval()

    known_stats = None
    if args.known_filter:
        facts, known_stats = _filter_known_facts(
            model,
            tok,
            facts,
            device,
            min_known=args.min_known,
            max_facts=args.max_facts,
        )
        print(f"known_filter: {known_stats}")
    else:
        facts = facts[: args.max_facts]
    if not facts:
        raise SystemExit("no facts after known_filter / max_facts")

    print(
        f"QL-3probe[protocol={args.protocol}]: facts={len(facts)} "
        f"n_q>={min(len(qs) for qs,_ in facts)}  "
        f"methods={methods} steps={args.n_steps} thr={args.thr_ratio} "
        f"pool={pool_names} known_filter={bool(args.known_filter)} "
        f"CS=relaxed(QL) static∈{{0.1,0.3}} device={device}"
    )

    results = {
        "protocol": args.protocol,
        "cs_primary": "relaxed_ql",
        "static_thresholds": [0.1, 0.3],
        "static_note": "0.1=QL Table4; 0.3=QL Figure3 example",
        "model": args.model,
        "n_facts": len(facts),
        "n_queries": args.n_queries,
        "n_steps": args.n_steps,
        "thr_ratio": args.thr_ratio,
        "top_frac": args.top_frac,
        "query_source": "hop1",
        "pool": pool_names,
        "known_filter": bool(args.known_filter),
        "known_stats": known_stats,
        "methods": {},
    }
    for m in methods:
        results["methods"][m] = _eval_method(
            model,
            tok,
            facts,
            device,
            args.max_seq_length,
            m,
            args.n_steps,
            args.thr_ratio,
            args.top_frac,
            args.seed,
        )

    print("\n======== SUMMARY protocol-A (CS_relaxed, Attr>τ·max) ========")
    print(
        f"{'method':8s}  {'K_I(Otsu)':14s}  {'K_I(<0.1)':14s}  "
        f"{'K_I(<0.3)':14s}  meanCS_rel  dens"
    )
    for m in methods:
        t = results["methods"][m]["thr"]
        n = results["n_facts"]
        print(
            f"{m:8s}  {t['n_ki_otsu']:2d}/{n:2d}({100*t['ki_frac_otsu']:5.1f}%)  "
            f"{t['n_ki_static01']:2d}/{n:2d}({100*t['ki_frac_static01']:5.1f}%)  "
            f"{t['n_ki_static03']:2d}/{n:2d}({100*t['ki_frac_static03']:5.1f}%)  "
            f"{t['mean_cs']:.3f}       {t['mean_mask_density']:.4f}"
        )

    # U_I: facts labeled K_I by ALL three methods (paper "consistently classified")
    if set(methods) >= {"dai", "sig", "amig"}:
        for rule, key in [
            ("static01", "label_static01"),
            ("static03", "label_static03"),
            ("otsu", "label_otsu"),
        ]:
            labels = {}
            for m in ("dai", "sig", "amig"):
                facts_rows = results["methods"][m]["thr"]["facts"]
                labels[m] = [r[key] for r in facts_rows]
            n = len(labels["dai"])
            n_all = sum(
                1
                for i in range(n)
                if labels["dai"][i] == labels["sig"][i] == labels["amig"][i] == "K_I"
            )
            n_any = sum(
                1
                for i in range(n)
                if "K_I" in (labels["dai"][i], labels["sig"][i], labels["amig"][i])
            )
            results[f"U_I_all_{rule}"] = n_all
            results[f"U_I_any_{rule}"] = n_any
            print(
                f"U_I[{rule}]: all3={n_all}/{n} ({100*n_all/max(n,1):.1f}%)  "
                f"any={n_any}/{n} ({100*n_any/max(n,1):.1f}%)"
            )

    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
