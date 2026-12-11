#!/usr/bin/env python3
"""Probe: coverage-asymmetric forget/retain gates.

Claim
-----
Under K_I a neuron is not a binary KN. It only has coverage f_i = fraction of
neighbor queries that selected it. Shared SCU uses g=f for BOTH forget and
retain, so retain GAret can pull query-specific (low-f) columns back.
Asymmetric gates should let forget open the full coverage while retain only
protects the high-f core.

Q1  Gradient geometry (no update): on tail columns (0 < f < 2/3) does retain
    grad oppose forget grad more than on core (f >= 2/3)?
Q2  Short GAret: same g^f=f, compare shared g^r=f vs asym g^r=1[f>=2/3]
    on neighbor-route CE vs retain CE.

Does NOT use hop1_test. Neighbor routes = SCL diverse slots 1..3 (no orig).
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


def _ce(model, tok, qa, device, max_len) -> float:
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


def _column_vecs(model) -> Dict[str, torch.Tensor]:
    out = {}
    for n, p in model.named_parameters():
        if p.grad is None or not ul._klue_is_ffn_down_name(n) or p.grad.dim() != 2:
            continue
        out[n] = p.grad.detach().float().cpu()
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


def _garet_steps(
    model,
    tok,
    forget_gate: Dict[str, torch.Tensor],
    retain_gate: Dict[str, torch.Tensor],
    forget_qa: List[Tuple[str, str]],
    retain_qa: List[Tuple[str, str]],
    device,
    max_len: int,
    lr: float,
    lam_f: float,
    lam_r: float,
    steps: int,
    batch_size: int,
):
    """Separate forget/retain backward, then add gated grads (asymmetric GAret)."""
    f_masks = ul._klue_remap_module_masks_to_params(model, forget_gate) or forget_gate
    r_masks = ul._klue_remap_module_masks_to_params(model, retain_gate) or retain_gate

    trainable = [p for n, p in model.named_parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=lr)
    model.train()
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.eval()

    retain_cycle = retain_qa if retain_qa else forget_qa
    n_ok = 0
    for s in range(max(steps, 1)):
        f_chunk = forget_qa[(s * batch_size) % len(forget_qa) : (s * batch_size) % len(forget_qa) + batch_size]
        if len(f_chunk) < min(batch_size, len(forget_qa)):
            f_chunk = forget_qa[: max(1, min(batch_size, len(forget_qa)))]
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


def _bucket_stats(
    freq: Dict[str, torch.Tensor],
    vec_f: Dict[str, torch.Tensor],
    vec_r: Dict[str, torch.Tensor],
    core_thr: float,
) -> Dict[str, dict]:
    """Per-column cosine / cancellation between forget-ascent and retain-descent grads."""
    buckets = {
        "off": {"cos": [], "cancel": [], "nf": [], "nr": []},
        "tail": {"cos": [], "cancel": [], "nf": [], "nr": []},
        "core": {"cos": [], "cancel": [], "nf": [], "nr": []},
    }
    for name, f in freq.items():
        if name not in vec_f or name not in vec_r:
            continue
        gf = vec_f[name]
        gr = vec_r[name]
        if gf.shape != gr.shape or gf.dim() != 2:
            continue
        # freq may be module-keyed; try match
        if f.numel() != gf.shape[1]:
            continue
        ff = f.float().reshape(-1)
        # column vectors: [d_out, n_col]
        vf = gf  # cpu float
        vr = gr
        nf = vf.norm(dim=0).clamp_min(1e-12)
        nr = vr.norm(dim=0).clamp_min(1e-12)
        dots = (vf * vr).sum(dim=0)
        cos = (dots / (nf * nr)).clamp(-1, 1)
        cancel = 1.0 - (vf + vr).norm(dim=0) / (nf + nr)
        for j in range(ff.numel()):
            fv = float(ff[j].item())
            if fv <= 1e-8:
                b = "off"
            elif fv + 1e-8 < core_thr:
                b = "tail"
            else:
                b = "core"
            buckets[b]["cos"].append(float(cos[j].item()))
            buckets[b]["cancel"].append(float(cancel[j].item()))
            buckets[b]["nf"].append(float(nf[j].item()))
            buckets[b]["nr"].append(float(nr[j].item()))

    def _summ(xs: List[float]) -> dict:
        if not xs:
            return {"n": 0, "mean": None}
        t = torch.tensor(xs)
        return {
            "n": int(len(xs)),
            "mean": float(t.mean().item()),
            "std": float(t.std(unbiased=False).item()) if len(xs) > 1 else 0.0,
        }

    out = {}
    for b, d in buckets.items():
        out[b] = {
            "n": len(d["cos"]),
            "mean_cos": _summ(d["cos"])["mean"],
            "mean_cancel": _summ(d["cancel"])["mean"],
            "mean_||g_f||": _summ(d["nf"])["mean"],
            "mean_||g_r||": _summ(d["nr"])["mean"],
        }
        if d["nf"] and d["nr"]:
            ratio = [nr / max(nf, 1e-12) for nf, nr in zip(d["nf"], d["nr"])]
            out[b]["mean_||g_r||/||g_f||"] = float(sum(ratio) / len(ratio))
        else:
            out[b]["mean_||g_r||/||g_f||"] = None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--faithun", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max_facts", type=int, default=16)
    ap.add_argument("--max_retain", type=int, default=32)
    ap.add_argument("--top_frac", type=float, default=0.05)
    ap.add_argument("--core_thr", type=float, default=2.0 / 3.0)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--lam_f", type=float, default=0.7)
    ap.add_argument("--lam_r", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--fast_neighbors",
        action="store_true",
        help="skip model-generated diverse cache; use template EN/ZH/ES",
    )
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
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16)
    model.config.use_cache = False
    model.to(device)
    for n, p in model.named_parameters():
        p.requires_grad = ul._klue_is_ffn_down_name(n)

    if args.fast_neighbors:
        ul._SCL_DIVERSE_CACHE = {}
        for q, _ in forget_qa:
            ul._SCL_DIVERSE_CACHE[q] = ul._klue_scl_query_variants(q, mode="diverse")
        print("SCL-diverse: template fallback (no generate)")
    else:
        ul._setup_scl_diverse_cache(
            model, tok, [q for q, _ in forget_qa], device, dataset_alts=None
        )

    # slots 1,2,3 = EN rephrase, ZH, ES (orig excluded)
    slot_qa: List[List[Tuple[str, str]]] = []
    for tidx in (1, 2, 3):
        qa_t = []
        for q, a in forget_qa:
            vs = ul._klue_scl_query_variants(q, mode="diverse")
            qa_t.append((vs[tidx % len(vs)], a))
        slot_qa.append(qa_t)
        print(f"  slot {tidx}: e.g. {qa_t[0][0][:80]}")

    per_masks = []
    for si, qa_t in enumerate(slot_qa):
        print(f"  attrib neighbor-slot {si + 1}/3 ({len(qa_t)} QA)...")
        sc = ul._klue_attribution_scores(
            model,
            tok,
            qa_t,
            device,
            256,
            args.batch_size,
            pool,
            10.0,
            5,
            args.seed + 17 * (si + 1),
        )
        per_masks.append(ul._klue_global_top_masks(sc, args.top_frac, per_layer=True))

    freq = ul._klue_soft_freq_cont_masks(per_masks, gate_power=1.0, harden=False, top_frac=args.top_frac)
    core_gate = {n: (t.float() >= float(args.core_thr)).float() for n, t in freq.items()}
    dens_f = sum(float(m.sum().item()) for m in freq.values()) / max(
        sum(float(m.numel()) for m in freq.values()), 1.0
    )
    dens_c = sum(float(m.sum().item()) for m in core_gate.values()) / max(
        sum(float(m.numel()) for m in core_gate.values()), 1.0
    )
    n_tail = n_core = n_off = 0
    for t in freq.values():
        x = t.float().reshape(-1)
        n_off += int((x <= 1e-8).sum().item())
        n_core += int((x >= args.core_thr).sum().item())
        n_tail += int(((x > 1e-8) & (x < args.core_thr)).sum().item())
    print(
        f"coverage: mean_f={dens_f:.4f}  core_frac={dens_c:.4f}  "
        f"cols off/tail/core={n_off}/{n_tail}/{n_core}"
    )

    routes_qa = [item for slot in slot_qa for item in slot]
    # Q1: forget vs retain grads on a mixed batch (no step)
    model.train()
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.eval()
    f_chunk = routes_qa[: args.batch_size]
    r_chunk = retain_qa[: args.batch_size]
    f_batch = ul._klue_build_answer_batch(
        tok, [q for q, _ in f_chunk], [a for _, a in f_chunk], device, 256
    )
    r_batch = ul._klue_build_answer_batch(
        tok, [q for q, _ in r_chunk], [a for _, a in r_chunk], device, 256
    )
    model.zero_grad(set_to_none=True)
    f_loss = model(**f_batch).loss
    (-f_loss).backward()
    vec_f = _column_vecs(model)
    # remap freq keys to param names for stats
    freq_p = ul._klue_remap_module_masks_to_params(model, freq) or freq

    model.zero_grad(set_to_none=True)
    r_loss = model(**r_batch).loss
    r_loss.backward()
    vec_r = _column_vecs(model)
    q1 = _bucket_stats(freq_p, vec_f, vec_r, args.core_thr)
    print("Q1 buckets:", json.dumps(q1, indent=2))

    # Q2: short GAret shared vs asymmetric
    ce_routes0 = {f"slot{i+1}": _ce(model, tok, slot_qa[i], device, 256) for i in range(3)}
    ce_routes0["all"] = _ce(model, tok, routes_qa, device, 256)
    ce_r0 = _ce(model, tok, retain_qa, device, 256)
    state0 = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    q2 = {}
    for tag, r_gate in (("shared", freq), ("asym_core", core_gate)):
        model.load_state_dict(state0, strict=True)
        n_ok = _garet_steps(
            model,
            tok,
            freq,
            r_gate,
            routes_qa,
            retain_qa,
            device,
            256,
            args.lr,
            args.lam_f,
            args.lam_r,
            args.steps,
            args.batch_size,
        )
        slot_d = {
            f"slot{i+1}": _ce(model, tok, slot_qa[i], device, 256) - ce_routes0[f"slot{i+1}"]
            for i in range(3)
        }
        d_all = _ce(model, tok, routes_qa, device, 256) - ce_routes0["all"]
        d_r = _ce(model, tok, retain_qa, device, 256) - ce_r0
        q2[tag] = {
            "steps_ok": n_ok,
            "dCE_routes": d_all,
            "dCE_slots": slot_d,
            "dCE_retain": d_r,
            "select_ratio": d_all / max(abs(d_r), 1e-8) * (1 if d_r >= 0 else -1),
        }
        print(f"Q2 {tag}: dCE_routes={d_all:.4f} dCE_retain={d_r:.4f} steps={n_ok}")

    tail_cos = q1.get("tail", {}).get("mean_cos")
    core_cos = q1.get("core", {}).get("mean_cos")
    tail_cxl = q1.get("tail", {}).get("mean_cancel")
    core_cxl = q1.get("core", {}).get("mean_cancel")
    d_f_s = q2["shared"]["dCE_routes"]
    d_f_a = q2["asym_core"]["dCE_routes"]
    d_r_s = q2["shared"]["dCE_retain"]
    d_r_a = q2["asym_core"]["dCE_retain"]

    q1_ok = (
        tail_cos is not None
        and core_cos is not None
        and tail_cxl is not None
        and core_cxl is not None
        and (tail_cos < core_cos - 0.02 or tail_cxl > core_cxl + 0.02)
    )
    q2_ok = d_f_a > d_f_s + 0.02 and d_r_a <= d_r_s + 0.15
    if q1_ok and q2_ok:
        verdict = "SUPPORT"
    elif q1_ok or q2_ok:
        verdict = "WEAK_SUPPORT"
    else:
        verdict = "REJECT"

    result = {
        "claim": "asymmetric coverage: forget opens f, retain protects only high-f core",
        "verdict": verdict,
        "n_facts": len(forget_qa),
        "n_retain": len(retain_qa),
        "mean_f": dens_f,
        "core_density": dens_c,
        "n_cols": {"off": n_off, "tail": n_tail, "core": n_core},
        "Q1_grad_opposition": q1,
        "Q1_pass": q1_ok,
        "Q2_short_garet": q2,
        "Q2_pass": q2_ok,
        "ce0": {"routes": ce_routes0, "retain": ce_r0},
        "notes": {
            "q1": "tail mean_cos < core (more opposition) OR tail cancel > core",
            "q2": "asym raises neighbor-route CE more than shared, retain CE not much worse",
            "hop1_test": "not used",
        },
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(json.dumps({"verdict": verdict, "Q1_pass": q1_ok, "Q2_pass": q2_ok}, indent=2))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
