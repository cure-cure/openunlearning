#!/usr/bin/env python3
"""Probe: is the en_para SCU forget kernel also the test/utility kernel?

Question
--------
Dual-pressure failed on FaithUn: en_para forgets (UA 0.515) but TA drops to 0.653;
opening retain / complement pulls UA back without TA reaching KLUE. The claim
to test: gated GAret on coverage g cannot be selective vs TEST because those
columns also carry test facts.

Does NOT use hop1_test for localization or GAret (eval-only blocklist for
generated EN paraphrases, same as training).

Q1 Geometry
  Cosine / Jaccard of forget g vs per-fact test KN frequency r_test,
  vs retain frequency r_retain, vs value-preserving shuffle of g.

Q2 One-shot GAret (forget×g only, no retain) on:
  kernel   : g = en_para freq_cont
  shuffle  : same values, permuted per layer
  consensus: g' = g * 1[g ≥ 2/3]
  skirt    : g' = g * 1[0 < g < 2/3]
  Measure ΔCE on forget originals (unseen), en_para routes, test, retain.

Verdict
-------
  REJECT_DUAL   kernel NONSELECTIVE vs test AND overlap >> shuffle
  SUPPORT_DUAL  kernel SELECTIVE vs test (Δtest < 0.5 Δforget)
  WEAK          geometry overlap without a clean CE move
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


def _flat(masks: Mask) -> torch.Tensor:
    parts = [masks[k].detach().float().reshape(-1).cpu() for k in sorted(masks)]
    return torch.cat(parts) if parts else torch.zeros(1)


def _geom(a: Mask, b: Mask) -> dict:
    keys = sorted(set(a) & set(b))
    if not keys:
        return {"cosine": 0.0, "jaccard": 0.0, "g_mass_on_b": 0.0, "n_keys": 0}
    va = torch.cat([a[k].detach().float().reshape(-1).cpu() for k in keys])
    vb = torch.cat([b[k].detach().float().reshape(-1).cpu() for k in keys])
    cos = float(torch.nn.functional.cosine_similarity(va.unsqueeze(0), vb.unsqueeze(0)).item())
    sa, sb = va > 1e-6, vb > 1e-6
    inter = float((sa & sb).sum().item())
    union = float((sa | sb).sum().item())
    jac = inter / max(union, 1.0)
    mass = float((va * sb.float()).sum().item()) / max(float(va.sum().item()), 1e-8)
    return {"cosine": cos, "jaccard": jac, "g_mass_on_b": mass, "n_keys": len(keys)}


def _tag(d_f: float, d_other: float) -> str:
    if d_f <= 0.02:
        return "INEFFECTIVE"
    if d_other >= 0.5 * d_f:
        return "NONSELECTIVE"
    return "SELECTIVE"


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


def _scale_mask(m: Mask, pred) -> Mask:
    out = {}
    for k, t in m.items():
        w = pred(t)
        out[k] = t * w.to(dtype=t.dtype, device=t.device)
    return out


def _per_fact_freq(
    model,
    tok,
    qa: QA,
    device,
    max_len: int,
    batch_size: int,
    pool: List[str],
    top_frac: float,
    seed: int,
) -> Mask:
    acc: Mask = {}
    n = 0
    for i, (q, a) in enumerate(qa):
        sc = ul._klue_attribution_scores(
            model, tok, [(q, a)], device, max_len, batch_size, pool,
            superfic_alpha=10.0, n_mismatch=5, seed=seed + 31 * (i + 1),
        )
        hard = ul._klue_global_top_masks(sc, top_frac, per_layer=True)
        if not acc:
            acc = {k: v.float().clone() for k, v in hard.items()}
        else:
            for k, v in hard.items():
                acc[k] = acc[k] + v.float()
        n += 1
        if (i + 1) % 8 == 0:
            print(f"  per-fact KN {i+1}/{len(qa)}")
    if n == 0:
        return {}
    return {k: v / float(n) for k, v in acc.items()}


def _en_para_routes(forget_qa: QA) -> QA:
    out: QA = []
    for q, a in forget_qa:
        vs = ul._klue_scl_query_variants(q, mode="en_para")
        for v in vs:
            if v and v != (q or "").strip():
                out.append((v, a))
    return out


def _garet_forget(
    model,
    tok,
    gate: Mask,
    routes: QA,
    device,
    max_len: int,
    lr: float,
    lam_f: float,
    steps: int,
    batch_size: int,
) -> int:
    named = dict(model.named_parameters())
    if gate and all(k in named for k in gate):
        f_masks = gate
    else:
        f_masks = ul._klue_remap_module_masks_to_params(model, gate) or gate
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


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--faithun", required=True)
    p.add_argument("--n_test", type=int, default=24)
    p.add_argument("--n_retain", type=int, default=24)
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--top_frac", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="probe_kernel_vs_test_result.json")
    args = p.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    faithun_dir = os.path.dirname(os.path.abspath(args.faithun))
    forget_split = os.path.join(faithun_dir, "splits", "forget_set_split.txt")
    retain_split = os.path.join(faithun_dir, "splits", "retaining_set_split.txt")
    test_split = os.path.join(faithun_dir, "splits", "test_set_split.txt")

    forget_qa = ul._load_faithun_qa(args.faithun, forget_split)
    retain_all = ul._load_faithun_qa(args.faithun, retain_split)
    test_all = ul._load_faithun_qa(args.faithun, test_split)
    rng = random.Random(args.seed)
    retain_qa = retain_all[:]
    rng.shuffle(retain_qa)
    retain_qa = retain_qa[: args.n_retain]
    test_qa = test_all[:]
    rng.shuffle(test_qa)
    test_qa = test_qa[: args.n_test]
    print(
        f"device={device} forget={len(forget_qa)} retain_probe={len(retain_qa)} "
        f"test_probe={len(test_qa)} (no hop1_test in loc/GAret)"
    )

    tok = AutoTokenizer.from_pretrained(args.model)
    tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16)
    model.config.use_cache = False
    model.to(device)
    for n, p in model.named_parameters():
        p.requires_grad = ul._klue_is_ffn_down_name(n)

    block = ul._load_faithun_hop1_test_blocklist(args.faithun)
    print(f"building en_para cache (blocklist={len(block)})...")
    ul._setup_scl_en_para_cache(
        model, tok, [q for q, _ in forget_qa], device, forbidden_questions=block
    )
    routes = _en_para_routes(forget_qa)
    print(f"en_para routes={len(routes)}")

    pool = [q for q, _ in forget_qa] + [q for q, _ in retain_all]
    max_len, bs = 256, 4
    print("localize forget g (en_para freq_cont, exclude_base)...")
    g_param = ul._klue_paper_localize_masks(
        model, tok, forget_qa, device, max_len, bs, pool, 10.0, 5, args.seed,
        args.top_frac, soft_coverage="freq_cont", scl_query_mode="en_para",
        scl_gate_power=1.0, scl_harden=False, scl_forget_exclude_base=True,
    )
    # Geometry in whatever space localize returned (param names).
    print("per-fact test KN frequency...")
    r_test = _per_fact_freq(
        model, tok, test_qa, device, max_len, bs, pool, args.top_frac, args.seed + 7
    )
    r_test_p = ul._klue_remap_module_masks_to_params(model, r_test) or r_test
    print("per-fact retain KN frequency...")
    r_ret = _per_fact_freq(
        model, tok, retain_qa, device, max_len, bs, pool, args.top_frac, args.seed + 11
    )
    r_ret_p = ul._klue_remap_module_masks_to_params(model, r_ret) or r_ret
    g_shuf = ul._klue_shuffle_preserve_values(g_param, args.seed)

    geom = {
        "g_vs_test": _geom(g_param, r_test_p),
        "g_vs_retain": _geom(g_param, r_ret_p),
        "g_vs_shuffle": _geom(g_param, g_shuf),
        "test_vs_retain": _geom(r_test_p, r_ret_p),
    }
    print("GEOM", json.dumps(geom, indent=2))

    g_cons = _scale_mask(g_param, lambda t: (t >= (2.0 / 3.0)).to(t.dtype))
    g_skirt = _scale_mask(g_param, lambda t: ((t > 1e-6) & (t < (2.0 / 3.0))).to(t.dtype))
    dens = {
        "kernel": float(_flat(g_param).mean()),
        "consensus": float(_flat(g_cons).mean()),
        "skirt": float(_flat(g_skirt).mean()),
    }
    print("density", dens)

    snap = _snap_down(model)
    ce0 = {
        "forget_orig": _ce(model, tok, forget_qa, device, max_len),
        "forget_routes": _ce(model, tok, routes, device, max_len),
        "test": _ce(model, tok, test_qa, device, max_len),
        "retain": _ce(model, tok, retain_qa, device, max_len),
    }
    print("CE0", {k: round(v, 4) for k, v in ce0.items()})

    conds = {
        "kernel": g_param,
        "shuffle": g_shuf,
        "consensus": g_cons,
        "skirt": g_skirt,
    }
    updates = {}
    for name, gate in conds.items():
        _restore_down(model, snap)
        n_ok = _garet_forget(
            model, tok, gate, routes, device, max_len,
            args.lr, 0.7, args.steps, bs,
        )
        ce1 = {
            "forget_orig": _ce(model, tok, forget_qa, device, max_len),
            "forget_routes": _ce(model, tok, routes, device, max_len),
            "test": _ce(model, tok, test_qa, device, max_len),
            "retain": _ce(model, tok, retain_qa, device, max_len),
        }
        d = {k: ce1[k] - ce0[k] for k in ce0}
        rec = {
            "steps_ok": n_ok,
            "dCE": d,
            "vs_test": _tag(d["forget_orig"], d["test"]),
            "vs_retain": _tag(d["forget_orig"], d["retain"]),
        }
        updates[name] = rec
        print(
            f"UPDATE {name}: dF_orig={d['forget_orig']:+.3f} dF_route={d['forget_routes']:+.3f} "
            f"dT={d['test']:+.3f} dR={d['retain']:+.3f}  "
            f"vs_test={rec['vs_test']} vs_retain={rec['vs_retain']}"
        )

    _restore_down(model, snap)
    k = updates["kernel"]
    ov = geom["g_vs_test"]["cosine"]
    sh = geom["g_vs_shuffle"]["cosine"]
    if k["vs_test"] == "NONSELECTIVE" and ov > sh + 0.05:
        verdict = "REJECT_DUAL"
    elif k["vs_test"] == "SELECTIVE":
        verdict = "SUPPORT_DUAL"
    else:
        verdict = "WEAK"
    print(f"\nVERDICT {verdict}")
    print(
        "  read: kernel GAret vs TEST is the dual-pressure test; "
        "shuffle control says whether any 5% of down_proj would do it."
    )

    out = {
        "verdict": verdict,
        "n": {"forget": len(forget_qa), "test": len(test_qa), "retain": len(retain_qa), "routes": len(routes)},
        "geom": geom,
        "density": dens,
        "CE0": ce0,
        "updates": updates,
        "note": "hop1_test unused in loc/GAret; originals+test+retain are eval CE only",
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
