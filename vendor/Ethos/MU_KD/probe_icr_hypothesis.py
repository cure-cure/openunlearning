#!/usr/bin/env python3
"""
验证「方向 B / ICR」所依赖的探针结论是否成立。

一次性回答三个问题（缺一不可）：
  Q1  同一事实多问法的 *权重梯度* 是否显著对齐？（旧 MQGC 主张）
  Q2  在同度量下，梯度信号是否弱于前向激活？（0817 主张）
  Q3  forget 共识梯度方向是否与 retain 梯度可分？（ICR 能否保 TA）

并做一次极小干预：沿 forget 共识方向做一小步 ascent，看 L_forget / L_retain 谁涨。

Usage:
  cd ~/autodl-tmp/topology_forgetting/Ethos/MU_KD
  export MEMORIZED=./checkpoints/tofu/unlearned/faithun_lora_memorized
  export FAITHUN=/root/autodl-tmp/topology_forgetting/faithun/dataset/FaithUn_Dataset.json

  python probe_icr_hypothesis.py \
      --model "$MEMORIZED" \
      --faithun "$FAITHUN" \
      --n_facts 8 --n_queries 3 --n_retain 16 --seed 42

  # If OOM/Killed: lower --n_retain / --n_facts (script uses online accumulators).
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


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def _load_indices(path: str) -> set:
    with open(path) as f:
        return set(int(line.strip()) for line in f if line.strip())


def _flatten_clusters(dataset_path: str) -> list:
    with open(dataset_path, encoding="utf-8") as f:
        raw = json.load(f)
    clusters = []
    for eid in raw["data"]:
        for cat in raw["data"][eid]:
            clusters.append(cat)
    return clusters


def _synth_queries(q: str, n: int) -> List[str]:
    """Eval-safe paraphrases (no hop1_test). Prefix variants + light rewrites."""
    q = (q or "").strip()
    cands = [
        q,
        f"Q: {q}",
        f"Please answer: {q}",
        f"Answer the following: {q}",
        f"Tell me: {q}",
    ]
    out = []
    for c in cands:
        if c and c not in out:
            out.append(c)
        if len(out) >= n:
            break
    while len(out) < n:
        out.append(q)
    return out[:n]


def load_forget_multi(
    dataset_path: str,
    forget_split: str,
    n_queries: int,
    use_hop1_test: bool,
) -> List[Tuple[List[str], str]]:
    """Return list of (queries, answer) for forget clusters."""
    clusters = _flatten_clusters(dataset_path)
    idx = _load_indices(forget_split)
    out = []
    for i, cat in enumerate(clusters):
        if i not in idx:
            continue
        hop = cat.get("hop1_unlearn", {})
        ans = hop.get("answers", "")
        if not ans:
            continue
        qs = list(hop.get("questions", []))
        if not qs:
            continue
        if use_hop1_test:
            for tq in cat.get("hop1_test", {}).get("questions", []):
                if tq not in qs:
                    qs.append(tq)
        else:
            qs = _synth_queries(qs[0], n_queries)
        if len(qs) < 2:
            qs = _synth_queries(qs[0], max(2, n_queries))
        out.append((qs[:n_queries], str(ans)))
    return out


def load_retain_qa(dataset_path: str, retain_split: str) -> List[Tuple[str, str]]:
    clusters = _flatten_clusters(dataset_path)
    idx = _load_indices(retain_split)
    out = []
    for i, cat in enumerate(clusters):
        if i not in idx:
            continue
        hop = cat.get("hop1_unlearn", {})
        ans = hop.get("answers", "")
        qs = hop.get("questions", [])
        if ans and qs:
            out.append((qs[0], str(ans)))
    return out


def build_batch(tokenizer, question: str, answer: str, device, max_length: int = 256):
    text = f"{question}\n{answer}"
    ans_text = f"\n{answer}"
    enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_length)
    enc_ans = tokenizer(ans_text, return_tensors="pt", truncation=True, max_length=max_length)
    input_ids = enc["input_ids"].to(device)
    attention_mask = enc["attention_mask"].to(device)
    labels = input_ids.clone()
    ans_len = enc_ans["input_ids"].size(1)
    q_len = max(0, attention_mask.size(1) - ans_len)
    if q_len > 0:
        labels[0, :q_len] = -100
    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


# ---------------------------------------------------------------------------
# Model helpers
# ---------------------------------------------------------------------------

def resolve_model_path(path: str) -> str:
    p = os.path.abspath(os.path.expanduser(path))
    if os.path.isdir(p) and os.path.isfile(os.path.join(p, "config.json")):
        return p
    return path


def ffn_down_param_names(model) -> Dict[str, str]:
    """pname -> layer_id for mlp.down_proj.weight."""
    out = {}
    for n, p in model.named_parameters():
        if "mlp" in n and "down_proj" in n and n.endswith(".weight") and p.ndim >= 2:
            lid = n.split(".layers.")[1].split(".")[0]
            out[n] = lid
    return out


def pairwise_cos(vecs: List[torch.Tensor]) -> float:
    if len(vecs) < 2:
        return float("nan")
    vals = []
    for i in range(len(vecs)):
        for j in range(i + 1, len(vecs)):
            a, b = vecs[i], vecs[j]
            vals.append(float(torch.dot(a, b) / (a.norm() * b.norm() + 1e-12)))
    return sum(vals) / len(vals)


def svd_energy_ratio(vecs: List[torch.Tensor]) -> float:
    """σ₁²/Σσ² via Gram eigenvalues (vecs are 1-D)."""
    k = len(vecs)
    if k < 2:
        return float("nan")
    gram = torch.zeros(k, k)
    for i in range(k):
        for j in range(i, k):
            d = torch.dot(vecs[i], vecs[j])
            gram[i, j] = d
            gram[j, i] = d
    eig = torch.linalg.eigvalsh(gram)
    return float((eig[-1] / eig.sum().clamp_min(1e-12)).item())


def topk_jaccard(weights: torch.Tensor, grads: List[torch.Tensor], frac: float = 0.05) -> float:
    n_top = max(1, int(weights.numel() * frac))
    sets = []
    for g in grads:
        imp = (weights * g).abs()
        _, idx = torch.topk(imp, n_top)
        sets.append(set(idx.tolist()))
    inter = len(set.intersection(*sets))
    union = len(set.union(*sets))
    return inter / max(union, 1)


def mean_unit(vecs: List[torch.Tensor]) -> torch.Tensor:
    m = torch.stack(vecs, dim=0).mean(dim=0)
    return m / (m.norm() + 1e-12)


# ---------------------------------------------------------------------------
# Main probe
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="Verify ICR / gradient-consensus hypothesis.")
    ap.add_argument("--model", required=True)
    ap.add_argument("--faithun", required=True)
    ap.add_argument("--n_facts", type=int, default=8)
    ap.add_argument("--n_queries", type=int, default=3)
    ap.add_argument("--n_retain", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--use_hop1_test",
        action="store_true",
        help="Use FaithUn hop1_test paraphrases (true K_I). Default: synth prefixes only.",
    )
    ap.add_argument("--step_eps", type=float, default=1e-3, help="Tiny ascent step scale for Q3b")
    ap.add_argument("--max_length", type=int, default=256)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    faithun_dir = os.path.dirname(os.path.abspath(args.faithun))
    forget_split = os.path.join(faithun_dir, "splits", "forget_set_split.txt")
    retain_split = os.path.join(faithun_dir, "splits", "retaining_set_split.txt")

    forget_multi = load_forget_multi(
        args.faithun, forget_split, args.n_queries, args.use_hop1_test
    )
    retain_qa = load_retain_qa(args.faithun, retain_split)
    random.shuffle(forget_multi)
    random.shuffle(retain_qa)
    facts = forget_multi[: args.n_facts]
    retain_qa = retain_qa[: args.n_retain]

    para_mode = "hop1_test" if args.use_hop1_test else "synth_prefix"
    print("=" * 72)
    print("ICR / Gradient-Consensus Hypothesis Probe")
    print("=" * 72)
    print(f"model     : {args.model}")
    print(f"facts     : {len(facts)}  queries/fact={args.n_queries}  para={para_mode}")
    print(f"retain    : {len(retain_qa)}")
    print(f"device    : {device}")
    sys.stdout.flush()

    model_path = resolve_model_path(args.model)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=torch.bfloat16
    )
    model.config.use_cache = False
    model.to(device)
    model.eval()

    ffn_map = ffn_down_param_names(model)  # pname -> lid
    named = dict(model.named_parameters())
    layers = sorted(set(ffn_map.values()), key=lambda x: int(x))
    # pname by layer for faster access
    lid_to_pname = {lid: pn for pn, lid in ffn_map.items()}
    print(f"FFN down_proj layers: {len(layers)}")
    sys.stdout.flush()

    # Memory-light: online stats + one running-sum vector per layer (no per-sample lists)
    stat_cos, stat_svd, stat_jac, stat_fwd = [], [], [], []
    forget_sum: Dict[str, torch.Tensor] = {}  # sum of per-fact unit mean grads
    forget_n: Dict[str, int] = {lid: 0 for lid in layers}
    retain_sum: Dict[str, torch.Tensor] = {}
    retain_count = 0

    def _hook_factory(store_dict, lid):
        def hook(m, inp, out):
            x = inp[0]
            if isinstance(x, tuple):
                x = x[0]
            store_dict[lid] = x.detach().float()[0, -1, :].cpu()
        return hook

    print("\n[Phase A] Forget multi-query grads (online stats, low memory)...")
    for fi, (qs, ans) in enumerate(facts):
        # grads kept only for this fact, then summarized & freed
        per_lid_grads = {lid: [] for lid in layers}
        per_lid_fwd = {lid: [] for lid in layers}

        for q in qs:
            act_buf = {}
            hooks = []
            for n, mod in model.named_modules():
                if n.endswith("mlp.down_proj") and "layers" in n:
                    lid = n.split(".layers.")[1].split(".")[0]
                    hooks.append(mod.register_forward_hook(_hook_factory(act_buf, lid)))
            with torch.no_grad():
                enc_q = tokenizer(
                    q, return_tensors="pt", truncation=True, max_length=args.max_length
                ).to(device)
                model(**enc_q)
            for h in hooks:
                h.remove()
            for lid in layers:
                if lid in act_buf:
                    per_lid_fwd[lid].append(act_buf[lid])

            model.zero_grad(set_to_none=True)
            batch = build_batch(tokenizer, q, ans, device, args.max_length)
            loss = model(**batch).loss
            if loss is None or not torch.isfinite(loss):
                continue
            loss.backward()
            for lid in layers:
                pname = lid_to_pname[lid]
                p = named[pname]
                if p.grad is None:
                    continue
                # float16 on CPU to cut RAM ~2x
                g = p.grad.detach().to(dtype=torch.float16).reshape(-1).cpu()
                per_lid_grads[lid].append(g)
            model.zero_grad(set_to_none=True)
            if device.type == "cuda":
                torch.cuda.empty_cache()

        # summarize this fact immediately
        for lid in layers:
            grads = per_lid_grads[lid]
            acts = per_lid_fwd[lid]
            if len(grads) >= 2:
                grads_f = [g.float() for g in grads]
                stat_cos.append(pairwise_cos(grads_f))
                stat_svd.append(svd_energy_ratio(grads_f))
                w = named[lid_to_pname[lid]].data.detach().float().reshape(-1).cpu()
                stat_jac.append(topk_jaccard(w, grads_f, 0.05))
                del w
                mu = mean_unit(grads_f).half()
                if lid not in forget_sum:
                    forget_sum[lid] = mu.clone()
                else:
                    forget_sum[lid].add_(mu)
                forget_n[lid] += 1
                del grads_f, mu
            if len(acts) >= 2:
                acts_u = [a / (a.norm() + 1e-12) for a in acts]
                stat_fwd.append(pairwise_cos(acts_u))
            per_lid_grads[lid].clear()
            per_lid_fwd[lid].clear()

        del per_lid_grads, per_lid_fwd
        print(f"  fact[{fi}] ans={ans[:40]!r}  q={len(qs)}")
        sys.stdout.flush()

    print("\n[Phase B] Retain grads (running sum only)...")
    for ri, (q, a) in enumerate(retain_qa):
        model.zero_grad(set_to_none=True)
        batch = build_batch(tokenizer, q, a, device, args.max_length)
        loss = model(**batch).loss
        if loss is None or not torch.isfinite(loss):
            continue
        loss.backward()
        for lid in layers:
            pname = lid_to_pname[lid]
            p = named[pname]
            if p.grad is None:
                continue
            g = p.grad.detach().to(dtype=torch.float16).reshape(-1).cpu()
            if lid not in retain_sum:
                retain_sum[lid] = g.clone()
            else:
                retain_sum[lid].add_(g)
            del g
        retain_count += 1
        model.zero_grad(set_to_none=True)
        if device.type == "cuda":
            torch.cuda.empty_cache()
        if (ri + 1) % 8 == 0 or (ri + 1) == len(retain_qa):
            print(f"  retain {ri+1}/{len(retain_qa)}")
            sys.stdout.flush()

    # ---- Aggregate metrics ----
    print("\n" + "=" * 72)
    print("Q1: Weight-gradient consensus vs neuron Jaccard (same fact, multi-query)")
    print("=" * 72)

    mean_cos = sum(stat_cos) / max(len(stat_cos), 1)
    mean_svd = sum(stat_svd) / max(len(stat_svd), 1)
    mean_jac = sum(stat_jac) / max(len(stat_jac), 1)
    mean_fwd = sum(stat_fwd) / max(len(stat_fwd), 1)

    # per-layer breakdown from fact means only (cheap)
    print(f"{'metric':<22} {'mean':>10}  {'n':>6}")
    print(f"{'w_grad_cos':<22} {mean_cos:10.4f}  {len(stat_cos):6d}")
    print(f"{'σ1²/Σσ²':<22} {mean_svd:10.4f}  {len(stat_svd):6d}")
    print(f"{'Jaccard@5%':<22} {mean_jac:10.4f}  {len(stat_jac):6d}")
    print(f"{'fwd_act_cos':<22} {mean_fwd:10.4f}  {len(stat_fwd):6d}")

    print("\n" + "=" * 72)
    print("Q2: Same-metric strength — is forward stronger than weight-grad?")
    print("=" * 72)
    print(f"  forward pairwise cos     = {mean_fwd:.4f}   (dist={1-mean_fwd:.4f})")
    print(f"  weight-grad pairwise cos = {mean_cos:.4f}   (dist={1-mean_cos:.4f})")
    if mean_fwd > mean_cos + 0.15:
        q2 = "FORWARD_STRONGER"
        print("  → 前向共识明显强于权重梯度共识")
    elif mean_cos > mean_fwd + 0.15:
        q2 = "GRAD_STRONGER"
        print("  → 权重梯度共识强于前向（少见）")
    else:
        q2 = "SIMILAR"
        print("  → 二者接近，没有压倒性优势")

    print("\n" + "=" * 72)
    print("Q3: Is forget consensus separable from retain gradients?")
    print("=" * 72)

    sep_cos = []
    u_device: Dict[str, torch.Tensor] = {}
    for lid in layers:
        if forget_n.get(lid, 0) == 0 or lid not in retain_sum or retain_count == 0:
            continue
        u_f = forget_sum[lid].float() / float(forget_n[lid])
        u_f = u_f / (u_f.norm() + 1e-12)
        g_r = retain_sum[lid].float() / float(retain_count)
        g_r = g_r / (g_r.norm() + 1e-12)
        c = float(torch.dot(u_f, g_r) / (u_f.norm() * g_r.norm() + 1e-12))
        sep_cos.append(abs(c))
        u_device[lid] = u_f  # keep for Q3b
        print(f"  L{lid}: |cos(u_forget, g_retain)| = {abs(c):.4f}")

    mean_sep = sum(sep_cos) / max(len(sep_cos), 1)
    print(f"\nMEAN |cos(u_f, g_r)| = {mean_sep:.4f}")
    if mean_sep < 0.15:
        q3 = "SEPARABLE"
        print("  → 与 retain 较可分，负向沿 u_f theoretically 较安全")
    elif mean_sep < 0.35:
        q3 = "PARTIAL"
        print("  → 部分重叠，强步长会伤 TA")
    else:
        q3 = "ENTANGLED"
        print("  → 与 retain 高度纠缠，沿该方向更新很难保 TA")

    # free big retain / forget sums before intervention (u_device already holds unit dirs)
    retain_sum.clear()
    forget_sum.clear()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # ---- Q3b mini intervention ----
    print("\n" + "=" * 72)
    print(f"Q3b: Tiny ascent along forget consensus (eps={args.step_eps})")
    print("=" * 72)

    def _mean_ce(qa_list, n_max=16):
        total, n = 0.0, 0
        with torch.no_grad():
            for q, a in qa_list[:n_max]:
                batch = build_batch(tokenizer, q, a, device, args.max_length)
                loss = model(**batch).loss
                if loss is not None and torch.isfinite(loss):
                    total += float(loss.item())
                    n += 1
        return total / max(n, 1)

    forget_qa_flat = [(qs[0], ans) for qs, ans in facts]
    ce_f0 = _mean_ce(forget_qa_flat)
    ce_r0 = _mean_ce(retain_qa)

    # Apply W <- W + eps * ||W|| * u  (ascent if u ∥ ∂L/∂W)
    backup = {}
    n_edit = 0
    for pname, lid in ffn_map.items():
        if lid not in u_device:
            continue
        p = named[pname]
        u_flat = u_device[lid]
        if u_flat.numel() != p.data.numel():
            continue
        u = u_flat.to(device=p.device, dtype=torch.float32).view_as(p.data.float())
        u = u / (u.norm() + 1e-12)
        backup[pname] = p.data.detach().clone()
        scale = float(p.data.float().norm().item()) * float(args.step_eps)
        p.data.add_(u.to(dtype=p.dtype), alpha=scale)
        n_edit += 1

    ce_f1 = _mean_ce(forget_qa_flat)
    ce_r1 = _mean_ce(retain_qa)

    # restore
    for pname, w in backup.items():
        named[pname].data.copy_(w)

    d_f = ce_f1 - ce_f0
    d_r = ce_r1 - ce_r0
    print(f"  edited tensors: {n_edit}")
    print(f"  forget CE: {ce_f0:.4f} → {ce_f1:.4f}  (Δ={d_f:+.4f})")
    print(f"  retain CE: {ce_r0:.4f} → {ce_r1:.4f}  (Δ={d_r:+.4f})")
    if d_f > 0.02 and d_r < d_f * 0.5:
        q3b = "SELECTIVE"
        print("  → 小步对 forget 更敏感，保留相对较好（支持继续试 ICR）")
    elif d_f > 0.02 and d_r >= d_f * 0.5:
        q3b = "NONSELECTIVE"
        print("  → forget/retain 同步变差（不支持硬沿该方向遗忘）")
    elif d_f <= 0.02:
        q3b = "INEFFECTIVE"
        print("  → 几乎不增加 forget CE（共识方向对遗忘无效/步长过小）")
    else:
        q3b = "UNCLEAR"
        print("  → 结果不明确")

    # ---- Final verdict ----
    print("\n" + "=" * 72)
    print("VERDICT for Direction-B / ICR")
    print("=" * 72)

    # Q1 gates
    q1_align = mean_cos > 0.25
    q1_lowrank = mean_svd > 0.45
    q1_beats_jac = mean_svd > mean_jac + 0.15
    print(f"  Q1 weight-grad aligned (cos>0.25)?     {q1_align}  (cos={mean_cos:.3f})")
    print(f"  Q1 low-rank (σ1²/Σσ²>0.45)?            {q1_lowrank}  (svd={mean_svd:.3f})")
    print(f"  Q1 beats Jaccard by margin?            {q1_beats_jac}  "
          f"(svd={mean_svd:.3f} vs jac={mean_jac:.3f})")
    print(f"  Q2 signal preference:                  {q2}")
    print(f"  Q3 forget⊥retain:                      {q3}  (|cos|={mean_sep:.3f})")
    print(f"  Q3b tiny-step selectivity:             {q3b}  "
          f"(Δf={d_f:+.3f}, Δr={d_r:+.3f})")

    support = 0
    support += int(q1_align and q1_lowrank)
    support += int(q1_beats_jac)
    support += int(q3 in ("SEPARABLE", "PARTIAL"))
    support += int(q3b == "SELECTIVE")
    # penalty if forward is clearly better locus
    if q2 == "FORWARD_STRONGER":
        support -= 1

    print(f"\n  support_score = {support} / 4  (forward-stronger 会 -1)")

    if support >= 3 and q3b == "SELECTIVE":
        final = "SUPPORT_ICR_TRIAL"
        msg = "探针支持小规模试做 ICR；仍须用 FaithUn MCQA 对 KLUE 比 TA。"
    elif support >= 2 and q3 != "ENTANGLED":
        final = "WEAK_SUPPORT"
        msg = "仅弱支持。优先做轻量对照，不宜作为主创新押注。"
    else:
        final = "REJECT_AS_PRIMARY"
        msg = "不建议把 ICR/梯度共识当主方向；更应做前向/约束 GAret 或打磨相对 KLUE 的负向。"

    print(f"\n  >>> {final}")
    print(f"  >>> {msg}")
    print("=" * 72)

    # machine-readable summary
    summary = {
        "mean_wgrad_cos": mean_cos,
        "mean_svd_ratio": mean_svd,
        "mean_jaccard": mean_jac,
        "mean_fwd_cos": mean_fwd,
        "mean_abs_cos_forget_retain": mean_sep,
        "q2": q2,
        "q3": q3,
        "q3b": q3b,
        "delta_forget_ce": d_f,
        "delta_retain_ce": d_r,
        "verdict": final,
        "para_mode": para_mode,
        "n_facts": len(facts),
    }
    out_json = os.path.join(os.getcwd(), "probe_icr_hypothesis_result.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved: {out_json}")


if __name__ == "__main__":
    main()
