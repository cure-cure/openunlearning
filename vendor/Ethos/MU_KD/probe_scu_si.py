#!/usr/bin/env python3
"""24-step probe: SCU-SI vs g=f vs KLUE-EN-hard.

SCU-SI: support = union of 3 EN-para top-5%; strength = ReLU(mean I) on support,
        then per-layer top-5% (KLUE density), zeros outside S.
g=f:    freq_cont over the same 3 hard masks.
KLUE:   hard top-5% on EN paraphrase slot 1 only.

GAret on the 3 EN routes (no originals, no hop1_test). Eval CE: orig / routes / test / retain.

SUPPORT_SI if SI Δorig ≥ freq Δorig and SI Δroute ≥ KLUE Δroute
  (importance beats vote on held-out orig; coverage still helps paraphrases).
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
        for v in vs[1:4]:
            if v:
                out.append((v, a))
    return out


def _garet(model, tok, gate, routes, device, max_len, lr, lam_f, steps, batch_size) -> int:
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


def _nz(m: Mask) -> int:
    return int(sum(int((t > 0).sum().item()) for t in m.values()))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--faithun", required=True)
    p.add_argument("--n_test", type=int, default=24)
    p.add_argument("--n_retain", type=int, default=24)
    p.add_argument("--steps", type=int, default=24)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--top_frac", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="probe_scu_si_result.json")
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
    pool = [q for q, _ in forget_qa] + [q for q, _ in retain_all]
    max_len, bs = 256, 4

    print("per-route I-score + top-5% (EN para slots 1..3)...")
    per_masks, per_scores = [], []
    for tidx in (1, 2, 3):
        qa_t = []
        for q, a in forget_qa:
            vs = ul._klue_scl_query_variants(q, mode="en_para")
            qa_t.append((vs[tidx % len(vs)], a))
        sc = ul._klue_attribution_scores(
            model, tok, qa_t, device, max_len, bs, pool, 10.0, 5, args.seed + 17 * tidx,
        )
        per_scores.append(sc)
        per_masks.append(ul._klue_global_top_masks(sc, args.top_frac, per_layer=True))

    gates = {
        "klue_en": per_masks[0],
        "freq": ul._klue_soft_freq_cont_masks(
            per_masks, gate_power=1.0, harden=False, top_frac=args.top_frac
        ),
        "si": ul._klue_support_importance_masks(per_masks, per_scores, top_frac=args.top_frac),
    }
    for name, g in gates.items():
        print(f"  gate {name}: nonzero={_nz(g)}")

    snap = _snap_down(model)
    ce0 = {
        "orig": _ce(model, tok, forget_qa, device, max_len),
        "routes": _ce(model, tok, routes, device, max_len),
        "test": _ce(model, tok, test_qa, device, max_len),
        "retain": _ce(model, tok, retain_qa, device, max_len),
    }
    print("CE0", {k: round(v, 4) for k, v in ce0.items()})

    updates = {}
    for name, gate in gates.items():
        _restore_down(model, snap)
        n_ok = _garet(
            model, tok, gate, routes, device, max_len, args.lr, 0.7, args.steps, bs
        )
        ce1 = {
            "orig": _ce(model, tok, forget_qa, device, max_len),
            "routes": _ce(model, tok, routes, device, max_len),
            "test": _ce(model, tok, test_qa, device, max_len),
            "retain": _ce(model, tok, retain_qa, device, max_len),
        }
        d = {k: ce1[k] - ce0[k] for k in ce0}
        updates[name] = {"steps_ok": n_ok, "dCE": d, "nonzero": _nz(gate)}
        print(
            f"UPDATE {name}: dOrig={d['orig']:+.4f} dRoute={d['routes']:+.4f} "
            f"dT={d['test']:+.4f} dR={d['retain']:+.4f}"
        )
    _restore_down(model, snap)

    si, fr, kl = updates["si"]["dCE"], updates["freq"]["dCE"], updates["klue_en"]["dCE"]
    if si["orig"] >= fr["orig"] - 1e-6 and si["routes"] >= kl["routes"] - 1e-6:
        verdict = "SUPPORT_SI"
    elif si["orig"] >= fr["orig"] - 1e-6:
        verdict = "WEAK_SI_ORIG"
    else:
        verdict = "REJECT_SI"
    print(f"\nVERDICT {verdict}")
    print(
        f"  orig SI {si['orig']:+.4f} vs freq {fr['orig']:+.4f} vs KLUE {kl['orig']:+.4f}; "
        f"route SI {si['routes']:+.4f} vs freq {fr['routes']:+.4f} vs KLUE {kl['routes']:+.4f}"
    )
    out = {
        "verdict": verdict,
        "CE0": ce0,
        "updates": updates,
        "n": {"forget": len(forget_qa), "routes": len(routes), "test": len(test_qa), "retain": len(retain_qa)},
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
