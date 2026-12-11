#!/usr/bin/env python3
"""
负向遗忘选择性探针（主线 P1）。

一次回答：哪种「负向一步」对 forget CE 更敏感、对 retain 更不伤？

  Cond A  raw:     单 query forget 梯度上升一步（按层）
  Cond B  mq_mean: 同事实多问法梯度均值上升
  Cond C  orth_R:  mq_mean 对 retain 梯度均值正交后再上升
  Cond D  mid:     仅中间半层做 C
  Cond E  qkv vs down_proj（上面各做一套）

判据（与 probe_soft_directions 一致）:
  SELECTIVE     Δf>0.02 且 Δr < 0.5*Δf
  NONSELECTIVE  Δf>0.02 且 Δr ≥ 0.5*Δf
  INEFFECTIVE   Δf≤0.02

Usage:
  python probe_negative_selectivity.py \\
      --model "$MEMORIZED" --faithun "$FAITHUN" \\
      --n_facts 6 --n_queries 3 --n_retain 12 --step_eps 1e-3 --seed 42
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from typing import Dict, List, Optional, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def _load_indices(path: str) -> set:
    with open(path) as f:
        return set(int(line.strip()) for line in f if line.strip())


def _flatten_clusters(dataset_path: str) -> list:
    with open(dataset_path, encoding="utf-8") as f:
        raw = json.load(f)
    out = []
    for eid in raw["data"]:
        for cat in raw["data"][eid]:
            out.append(cat)
    return out


def _synth_queries(q: str, n: int) -> List[str]:
    q = (q or "").strip()
    cands = [q, f"Q: {q}", f"Please answer: {q}", f"Answer the following: {q}"]
    out = []
    for c in cands:
        if c and c not in out:
            out.append(c)
        if len(out) >= n:
            break
    while len(out) < n:
        out.append(q)
    return out[:n]


def load_forget_multi(dataset_path, forget_split, n_queries):
    clusters = _flatten_clusters(dataset_path)
    idx = _load_indices(forget_split)
    out = []
    for i, cat in enumerate(clusters):
        if i not in idx:
            continue
        hop = cat.get("hop1_unlearn", {})
        ans, qs = hop.get("answers", ""), list(hop.get("questions", []))
        if not ans or not qs:
            continue
        out.append((_synth_queries(qs[0], n_queries), str(ans)))
    return out


def load_retain_qa(dataset_path, retain_split):
    clusters = _flatten_clusters(dataset_path)
    idx = _load_indices(retain_split)
    out = []
    for i, cat in enumerate(clusters):
        if i not in idx:
            continue
        hop = cat.get("hop1_unlearn", {})
        ans, qs = hop.get("answers", ""), hop.get("questions", [])
        if ans and qs:
            out.append((qs[0], str(ans)))
    return out


def build_batch(tokenizer, question, answer, device, max_length=256):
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


def resolve_model_path(path: str) -> str:
    p = os.path.abspath(os.path.expanduser(path))
    if os.path.isdir(p) and os.path.isfile(os.path.join(p, "config.json")):
        return p
    return path


def weight_match(name: str, target: str) -> bool:
    if not name.endswith(".weight") or ".layers." not in name:
        return False
    if target == "down_proj":
        return "mlp.down_proj" in name
    return any(x in name for x in ("q_proj", "k_proj", "v_proj")) and "self_attn" in name


def layer_id(name: str) -> str:
    return name.split(".layers.")[1].split(".")[0]


def mid_layers(lids: List[str]) -> set:
    s = sorted(lids, key=lambda x: int(x))
    n = len(s)
    return set(s[n // 4 : (3 * n) // 4])


def mean_ce(model, tokenizer, qa_list, device, max_length, n_max=12) -> float:
    total, n = 0.0, 0
    with torch.no_grad():
        for q, a in qa_list[:n_max]:
            loss = model(**build_batch(tokenizer, q, a, device, max_length)).loss
            if loss is not None and torch.isfinite(loss):
                total += float(loss.item())
                n += 1
    return total / max(n, 1)


def collect_grad_sum(
    model,
    tokenizer,
    qa_list: List[Tuple[str, str]],
    device,
    target: str,
    max_length: int,
) -> Dict[str, torch.Tensor]:
    """Running sum of flattened grads (float16 CPU) keyed by *parameter name*."""
    named = dict(model.named_parameters())
    acc: Dict[str, torch.Tensor] = {}
    for q, a in qa_list:
        model.zero_grad(set_to_none=True)
        loss = model(**build_batch(tokenizer, q, a, device, max_length)).loss
        if loss is None or not torch.isfinite(loss):
            continue
        loss.backward()
        for n, p in named.items():
            if not weight_match(n, target) or p.grad is None:
                continue
            g = p.grad.detach().to(dtype=torch.float16).reshape(-1).cpu()
            if n not in acc:
                acc[n] = g.clone()
            else:
                acc[n].add_(g)
            del g
        model.zero_grad(set_to_none=True)
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return acc


def unit(v: torch.Tensor) -> torch.Tensor:
    v = v.float()
    return v / (v.norm() + 1e-12)


def orth(u: torch.Tensor, r: torch.Tensor, beta: float = 1.0) -> torch.Tensor:
    r = unit(r)
    res = u - float(beta) * torch.dot(u, r) * r
    if float(res.norm()) < 1e-8:
        return unit(u)
    return unit(res)


def apply_ascent(
    model,
    target: str,
    dirs: Dict[str, torch.Tensor],
    eps: float,
    layer_filter: Optional[set],
) -> Dict[str, torch.Tensor]:
    """W ← W + eps * ||W|| * u  (ascent). dirs keyed by parameter name."""
    backup = {}
    named = dict(model.named_parameters())
    for n, p in named.items():
        if not weight_match(n, target):
            continue
        if n not in dirs:
            continue
        lid = layer_id(n)
        if layer_filter is not None and lid not in layer_filter:
            continue
        u = dirs[n]
        if u.numel() != p.data.numel():
            continue
        backup[n] = p.data.detach().clone()
        uu = u.to(device=p.device, dtype=torch.float32).view_as(p.data.float())
        uu = uu / (uu.norm() + 1e-12)
        scale = float(p.data.float().norm().item()) * float(eps)
        p.data.add_(uu.to(dtype=p.dtype), alpha=scale)
    return backup


def restore(model, backup):
    named = dict(model.named_parameters())
    for n, w in backup.items():
        named[n].data.copy_(w)


def tag_of(df, dr):
    if df > 0.02 and dr < df * 0.5:
        return "SELECTIVE"
    if df > 0.02 and dr >= df * 0.5:
        return "NONSELECTIVE"
    if df <= 0.02:
        return "INEFFECTIVE"
    return "UNCLEAR"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--faithun", required=True)
    ap.add_argument("--n_facts", type=int, default=6)
    ap.add_argument("--n_queries", type=int, default=3)
    ap.add_argument("--n_retain", type=int, default=12)
    ap.add_argument("--step_eps", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max_length", type=int, default=256)
    ap.add_argument("--orth_beta", type=float, default=1.0)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    faithun_dir = os.path.dirname(os.path.abspath(args.faithun))
    forget_split = os.path.join(faithun_dir, "splits", "forget_set_split.txt")
    retain_split = os.path.join(faithun_dir, "splits", "retaining_set_split.txt")

    forget_multi = load_forget_multi(args.faithun, forget_split, args.n_queries)
    retain_qa = load_retain_qa(args.faithun, retain_split)
    random.shuffle(forget_multi)
    random.shuffle(retain_qa)
    facts = forget_multi[: args.n_facts]
    retain_qa = retain_qa[: args.n_retain]

    # one query per fact for raw; all queries for mq; flat forget qa for CE
    raw_qa = [(qs[0], ans) for qs, ans in facts]
    mq_qa = [(q, ans) for qs, ans in facts for q in qs]
    forget_ce_qa = raw_qa

    print("=" * 72)
    print("Negative-Unlearning Selectivity Probe (P1)")
    print("=" * 72)
    print(f"facts={len(facts)} q/fact={args.n_queries} retain={len(retain_qa)} eps={args.step_eps}")
    sys.stdout.flush()

    model_path = resolve_model_path(args.model)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.bfloat16)
    model.config.use_cache = False
    model.to(device)
    model.eval()

    results = []
    ce_f0 = mean_ce(model, tokenizer, forget_ce_qa, device, args.max_length)
    ce_r0 = mean_ce(model, tokenizer, retain_qa, device, args.max_length)
    print(f"baseline CE forget={ce_f0:.4f} retain={ce_r0:.4f}")

    for target in ("down_proj", "qkv"):
        print(f"\n### target={target} — collecting grads...")
        sys.stdout.flush()
        g_raw = collect_grad_sum(model, tokenizer, raw_qa, device, target, args.max_length)
        g_mq = collect_grad_sum(model, tokenizer, mq_qa, device, target, args.max_length)
        g_ret = collect_grad_sum(model, tokenizer, retain_qa, device, target, args.max_length)
        pnames = sorted(set(g_mq) & set(g_ret))
        lids = sorted({layer_id(n) for n in pnames}, key=lambda x: int(x))
        mid = mid_layers(lids)

        dirs_raw = {n: unit(g_raw[n]) for n in pnames if n in g_raw}
        dirs_mq = {n: unit(g_mq[n]) for n in pnames}
        dirs_orth = {
            n: orth(dirs_mq[n], g_ret[n], beta=args.orth_beta) for n in pnames
        }

        configs = [
            ("raw_all", dirs_raw, None),
            ("mq_all", dirs_mq, None),
            ("orth_all", dirs_orth, None),
            ("orth_mid", dirs_orth, mid),
        ]

        print(f"{'cond':<12} {'Δf':>8} {'Δr':>8} {'ratio':>8}  tag")
        for cname, dirs, lfilter in configs:
            backup = apply_ascent(model, target, dirs, args.step_eps, lfilter)
            ce_f1 = mean_ce(model, tokenizer, forget_ce_qa, device, args.max_length)
            ce_r1 = mean_ce(model, tokenizer, retain_qa, device, args.max_length)
            restore(model, backup)
            df, dr = ce_f1 - ce_f0, ce_r1 - ce_r0
            ratio = df / (abs(dr) + 1e-6)
            tag = tag_of(df, dr)
            print(f"{cname:<12} {df:+8.4f} {dr:+8.4f} {ratio:8.2f}  {tag}")
            results.append(
                {
                    "target": target,
                    "cond": cname,
                    "delta_f": df,
                    "delta_r": dr,
                    "ratio": ratio,
                    "tag": tag,
                }
            )
            sys.stdout.flush()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    sel = [r for r in results if r["tag"] == "SELECTIVE"]
    ranked = sorted(
        [r for r in results if r["delta_f"] > 0.02],
        key=lambda r: (r["tag"] == "SELECTIVE", r["ratio"]),
        reverse=True,
    )

    print("\n" + "=" * 72)
    print("VERDICT P1 (negative selectivity)")
    print("=" * 72)
    print(f"SELECTIVE configs: {len(sel)} / {len(results)}")
    if ranked:
        print(f"top: {ranked[0]}")
    if sel:
        final = "SUPPORT_NEG_TRIAL"
        msg = "存在选择性负向步 → 用 top 配置做小规模 FaithUn（轻 GAret）对照 KLUE。"
    elif ranked and ranked[0]["ratio"] > 1.2:
        final = "WEAK_SUPPORT_NEG"
        msg = "无严格 SELECTIVE，但比值尚可 → 可试极轻量 FaithUn，盯 TA。"
    else:
        final = "REJECT_SIMPLE_GA"
        msg = "简单梯度上升难分 forget/retain → 换角度（掩码/路由/表示），勿直接硬 GA。"
    print(f">>> {final}")
    print(f">>> {msg}")

    out = {
        "verdict": final,
        "message": msg,
        "baseline_ce": {"forget": ce_f0, "retain": ce_r0},
        "results": results,
        "top": ranked[0] if ranked else None,
        "n_facts": len(facts),
        "step_eps": args.step_eps,
    }
    path = os.path.join(os.getcwd(), "probe_negative_selectivity_result.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
