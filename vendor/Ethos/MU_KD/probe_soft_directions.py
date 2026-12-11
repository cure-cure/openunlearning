#!/usr/bin/env python3
"""
探针：验证「软前向 / 选择性擦除」是否优于硬梯度 ICR。

相对 ICR 探针已证伪的结论，本脚本回答：

  H1  前向 forget 共识与 retain 激活是否更可分？（|cos| 对比）
  H2  CISU 式投影 W←W−α(WQ)Qᵀ：正交化 retain 能否提高 Δf/Δr？
  H3  软 α（0.05–0.3）是否比硬 α=1 更选择性？
  H4  只改中间层是否优于全层？
  H5  目标模块：down_proj vs qkv（v_proj 输入）谁更可分/更选择性？

Usage:
  cd ~/autodl-tmp/topology_forgetting/Ethos/MU_KD
  python probe_soft_directions.py \
      --model "$MEMORIZED" \
      --faithun "$FAITHUN" \
      --n_facts 8 --n_queries 3 --n_retain 16 --seed 42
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


# ---------------------------------------------------------------------------
# Data (same protocol as probe_icr_hypothesis)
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
    q = (q or "").strip()
    cands = [q, f"Q: {q}", f"Please answer: {q}", f"Answer the following: {q}", f"Tell me: {q}"]
    out = []
    for c in cands:
        if c and c not in out:
            out.append(c)
        if len(out) >= n:
            break
    while len(out) < n:
        out.append(q)
    return out[:n]


def load_forget_multi(dataset_path, forget_split, n_queries) -> List[Tuple[List[str], str]]:
    clusters = _flatten_clusters(dataset_path)
    idx = _load_indices(forget_split)
    out = []
    for i, cat in enumerate(clusters):
        if i not in idx:
            continue
        hop = cat.get("hop1_unlearn", {})
        ans = hop.get("answers", "")
        qs = list(hop.get("questions", []))
        if not ans or not qs:
            continue
        qs = _synth_queries(qs[0], n_queries)
        out.append((qs[:n_queries], str(ans)))
    return out


def load_retain_qa(dataset_path, retain_split) -> List[Tuple[str, str]]:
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


# ---------------------------------------------------------------------------
# Activation collection (memory-light running means)
# ---------------------------------------------------------------------------

def hook_suffix_for(target: str) -> str:
    if target == "down_proj":
        return "mlp.down_proj"
    return "self_attn.v_proj"  # qkv share residual input


def weight_match(name: str, target: str) -> bool:
    if not name.endswith(".weight") or ".layers." not in name:
        return False
    if target == "down_proj":
        return "mlp.down_proj" in name
    # qkv
    return any(x in name for x in ("q_proj", "k_proj", "v_proj"))


def collect_fwd_stats(
    model,
    tokenizer,
    texts: List[str],
    device,
    target: str,
    max_length: int,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, float], Dict[str, int]]:
    """Online: per-layer running sum of last-token inputs + pairwise cos via reservoir of 1 unit mean.

    Returns:
      mean_unit[lid], mean_pairwise_cos accumulator info as (sum_cos, n_pairs) rough:
      we compute per-text unit vector vs running mean for a cheap consensus proxy,
      plus true pairwise among first min(K) samples kept as float16 (small d).
    """
    suffix = hook_suffix_for(target)
    # store up to max_keep unit acts per layer for pairwise cos (activations are ~2–4k dim)
    max_keep = 24
    kept: Dict[str, List[torch.Tensor]] = {}
    sum_act: Dict[str, torch.Tensor] = {}
    count: Dict[str, int] = {}

    def _factory(lid, store):
        def hook(m, inp, out):
            x = inp[0]
            if isinstance(x, tuple):
                x = x[0]
            store[lid] = x.detach().float()[0, -1, :].cpu()
        return hook

    model.eval()
    for ti, text in enumerate(texts):
        buf = {}
        hooks = []
        for n, mod in model.named_modules():
            if suffix in n and "layers" in n:
                lid = n.split(".layers.")[1].split(".")[0]
                hooks.append(mod.register_forward_hook(_factory(lid, buf)))
        with torch.no_grad():
            enc = tokenizer(
                text, return_tensors="pt", truncation=True, max_length=max_length
            ).to(device)
            model(**enc)
        for h in hooks:
            h.remove()
        for lid, a in buf.items():
            if lid not in sum_act:
                sum_act[lid] = a.clone()
                count[lid] = 1
                kept[lid] = [a / (a.norm() + 1e-12)]
            else:
                sum_act[lid].add_(a)
                count[lid] += 1
                if len(kept[lid]) < max_keep:
                    kept[lid].append(a / (a.norm() + 1e-12))
        if (ti + 1) % 8 == 0 or (ti + 1) == len(texts):
            print(f"    acts {ti+1}/{len(texts)}")
            sys.stdout.flush()

    mean_u = {}
    pair_cos = {}
    for lid, s in sum_act.items():
        m = s / float(count[lid])
        mean_u[lid] = m / (m.norm() + 1e-12)
        vecs = kept.get(lid, [])
        if len(vecs) >= 2:
            vals = []
            for i in range(len(vecs)):
                for j in range(i + 1, len(vecs)):
                    vals.append(float(torch.dot(vecs[i], vecs[j])))
            pair_cos[lid] = sum(vals) / len(vals)
        else:
            pair_cos[lid] = float("nan")
    return mean_u, pair_cos, count


def orth_to(u: torch.Tensor, r: torch.Tensor, min_keep: float = 0.25) -> torch.Tensor:
    """u, r unit (or not); return unit residual of u ⊥ span(r), or u if residual too small."""
    r = r / (r.norm() + 1e-12)
    proj = torch.dot(u, r) * r
    res = u - proj
    if float(res.norm()) < min_keep * float(u.norm().clamp_min(1e-12)):
        return u / (u.norm() + 1e-12)
    return res / (res.norm() + 1e-12)


def apply_cisu_erase(
    model,
    target: str,
    bases: Dict[str, torch.Tensor],
    alpha: float,
    layer_ids: Optional[set] = None,
) -> Tuple[Dict[str, torch.Tensor], int]:
    """Backup & apply W ← W − α (W q) qᵀ. bases[lid] is 1-D unit vector in input dim."""
    backup = {}
    n_edit = 0
    named = dict(model.named_parameters())
    for n, p in named.items():
        if not weight_match(n, target) or p.ndim < 2:
            continue
        lid = n.split(".layers.")[1].split(".")[0]
        if lid not in bases:
            continue
        if layer_ids is not None and lid not in layer_ids:
            continue
        q = bases[lid]
        if q.numel() != p.shape[1]:
            continue
        Q = q.to(device=p.device, dtype=p.dtype).view(-1, 1)
        backup[n] = p.data.detach().clone()
        W = p.data
        WQ = W @ Q
        p.data = W - alpha * (WQ @ Q.T)
        n_edit += 1
    return backup, n_edit


def restore(model, backup: Dict[str, torch.Tensor]):
    named = dict(model.named_parameters())
    for n, w in backup.items():
        named[n].data.copy_(w)


def mean_ce(model, tokenizer, qa_list, device, max_length, n_max=16) -> float:
    total, n = 0.0, 0
    with torch.no_grad():
        for q, a in qa_list[:n_max]:
            batch = build_batch(tokenizer, q, a, device, max_length)
            loss = model(**batch).loss
            if loss is not None and torch.isfinite(loss):
                total += float(loss.item())
                n += 1
    return total / max(n, 1)


def selectivity(df: float, dr: float) -> str:
    if df > 0.02 and dr < df * 0.5:
        return "SELECTIVE"
    if df > 0.02 and dr >= df * 0.5:
        return "NONSELECTIVE"
    if df <= 0.02:
        return "INEFFECTIVE"
    return "UNCLEAR"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="Probe soft-forward / selective erase directions.")
    ap.add_argument("--model", required=True)
    ap.add_argument("--faithun", required=True)
    ap.add_argument("--n_facts", type=int, default=8)
    ap.add_argument("--n_queries", type=int, default=3)
    ap.add_argument("--n_retain", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max_length", type=int, default=256)
    ap.add_argument(
        "--alphas",
        type=str,
        default="0.05,0.15,0.3,1.0",
        help="Comma-separated CISU erase alphas to try",
    )
    args = ap.parse_args()
    alphas = [float(x) for x in args.alphas.split(",") if x.strip()]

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

    forget_q_texts = [q for qs, _ in facts for q in qs]
    retain_q_texts = [q for q, _ in retain_qa]
    forget_qa_flat = [(qs[0], ans) for qs, ans in facts]

    print("=" * 72)
    print("Soft-Forward / Selective-Erase Probe")
    print("=" * 72)
    print(f"model  : {args.model}")
    print(f"facts  : {len(facts)}  q/fact={args.n_queries}  retain={len(retain_qa)}")
    print(f"alphas : {alphas}")
    print(f"device : {device}")
    sys.stdout.flush()

    model_path = resolve_model_path(args.model)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.bfloat16)
    model.config.use_cache = False
    model.to(device)
    model.eval()

    targets = ["down_proj", "qkv"]
    all_results = {"interventions": [], "separability": {}}

    for target in targets:
        print("\n" + "#" * 72)
        print(f"# Target = {target}")
        print("#" * 72)

        print(f"\n[Collect] forget question acts ({target})...")
        u_f, cos_f, _ = collect_fwd_stats(
            model, tokenizer, forget_q_texts, device, target, args.max_length
        )
        print(f"[Collect] retain question acts ({target})...")
        u_r, cos_r, _ = collect_fwd_stats(
            model, tokenizer, retain_q_texts, device, target, args.max_length
        )

        layers = sorted(set(u_f) & set(u_r), key=lambda x: int(x))
        if not layers:
            print("  !! no overlapping layers — skip")
            continue

        # ---- H1 separability ----
        print(f"\n--- H1: forward forget⊥retain (|cos|)  target={target} ---")
        abs_cos = []
        for lid in layers:
            c = float(torch.dot(u_f[lid], u_r[lid]))
            abs_cos.append(abs(c))
            print(f"  L{lid}: |cos|={abs(c):.4f}  fwd_pair≈{cos_f.get(lid, float('nan')):.3f}")
        mean_abs = sum(abs_cos) / len(abs_cos)
        mean_fwd = sum(cos_f[l] for l in layers if l in cos_f) / max(
            len([l for l in layers if l in cos_f]), 1
        )
        if mean_abs < 0.15:
            h1 = "SEPARABLE"
        elif mean_abs < 0.35:
            h1 = "PARTIAL"
        else:
            h1 = "ENTANGLED"
        print(f"MEAN |cos(u_f,u_r)|={mean_abs:.4f}  mean_forget_pair_cos={mean_fwd:.4f}  → {h1}")
        all_results["separability"][target] = {
            "mean_abs_cos": mean_abs,
            "mean_forget_pair_cos": mean_fwd,
            "label": h1,
        }

        # bases: raw mean + orth
        bases_raw = {lid: u_f[lid].clone() for lid in layers}
        bases_orth = {lid: orth_to(u_f[lid], u_r[lid]) for lid in layers}

        n_layers = len(layers)
        mid = set(layers[n_layers // 4 : (3 * n_layers) // 4])  # middle half
        layer_sets = {
            "all": set(layers),
            "mid": mid,
        }

        ce_f0 = mean_ce(model, tokenizer, forget_qa_flat, device, args.max_length)
        ce_r0 = mean_ce(model, tokenizer, retain_qa, device, args.max_length)
        print(f"\nbaseline CE  forget={ce_f0:.4f}  retain={ce_r0:.4f}")

        # ---- H2–H4 interventions ----
        print(f"\n--- H2–H4: CISU soft erase  target={target} ---")
        print(
            f"{'mode':<10} {'layers':<5} {'α':>5}  {'Δf':>8} {'Δr':>8} {'Δf/Δr':>8}  tag"
        )

        best = None
        for mode_name, bases in [("raw", bases_raw), ("orth", bases_orth)]:
            for lname, lids in layer_sets.items():
                for alpha in alphas:
                    backup, n_edit = apply_cisu_erase(
                        model, target, bases, alpha, layer_ids=lids
                    )
                    if n_edit == 0:
                        restore(model, backup)
                        continue
                    ce_f1 = mean_ce(model, tokenizer, forget_qa_flat, device, args.max_length)
                    ce_r1 = mean_ce(model, tokenizer, retain_qa, device, args.max_length)
                    restore(model, backup)
                    df = ce_f1 - ce_f0
                    dr = ce_r1 - ce_r0
                    ratio = df / (abs(dr) + 1e-6)
                    tag = selectivity(df, dr)
                    print(
                        f"{mode_name:<10} {lname:<5} {alpha:5.2f}  "
                        f"{df:+8.4f} {dr:+8.4f} {ratio:8.2f}  {tag}  (edit={n_edit})"
                    )
                    row = {
                        "target": target,
                        "mode": mode_name,
                        "layers": lname,
                        "alpha": alpha,
                        "delta_f": df,
                        "delta_r": dr,
                        "ratio": ratio,
                        "tag": tag,
                        "n_edit": n_edit,
                    }
                    all_results["interventions"].append(row)
                    # prefer selective with decent df; else best ratio with df>0.05
                    score = (1000 if tag == "SELECTIVE" else 0) + ratio
                    if df > 0.05 and (best is None or score > best[0]):
                        best = (score, row)
            sys.stdout.flush()

        if best:
            print(f"\n  best under {target}: {best[1]}")

        if device.type == "cuda":
            torch.cuda.empty_cache()

    # ---- Verdict ----
    print("\n" + "=" * 72)
    print("VERDICT (soft-forward directions)")
    print("=" * 72)

    sel = [r for r in all_results["interventions"] if r["tag"] == "SELECTIVE"]
    soft_ok = [
        r
        for r in all_results["interventions"]
        if r["alpha"] <= 0.3 and r["delta_f"] > 0.05 and r["ratio"] > 1.5
    ]
    orth_helps = False
    raw_best_r = max(
        (r["ratio"] for r in all_results["interventions"] if r["mode"] == "raw" and r["delta_f"] > 0.05),
        default=0.0,
    )
    orth_best_r = max(
        (r["ratio"] for r in all_results["interventions"] if r["mode"] == "orth" and r["delta_f"] > 0.05),
        default=0.0,
    )
    if orth_best_r > raw_best_r * 1.15:
        orth_helps = True

    mid_best = max(
        (r["ratio"] for r in all_results["interventions"] if r["layers"] == "mid" and r["delta_f"] > 0.05),
        default=0.0,
    )
    all_best = max(
        (r["ratio"] for r in all_results["interventions"] if r["layers"] == "all" and r["delta_f"] > 0.05),
        default=0.0,
    )

    for t, sep in all_results["separability"].items():
        print(f"  H1 [{t}] forget⊥retain acts: {sep['label']}  (|cos|={sep['mean_abs_cos']:.3f})")

    print(f"  H2 orth helps Δf/Δr?     {orth_helps}  (raw_best={raw_best_r:.2f}, orth_best={orth_best_r:.2f})")
    print(f"  H3 soft-α candidates:    {len(soft_ok)} configs with α≤0.3, Δf>0.05, ratio>1.5")
    print(f"  H4 mid vs all best ratio:{mid_best:.2f} vs {all_best:.2f}")
    print(f"  SELECTIVE configs:       {len(sel)}")

    if sel:
        final = "SUPPORT_SOFT_FORWARD"
        msg = "存在选择性软擦配置 → 值得做 soft CISU / 前向约束负向小规模 FaithUn 对照。"
    elif soft_ok:
        final = "WEAK_SUPPORT_SOFT"
        msg = "无严格 SELECTIVE，但软 α 比值明显好于硬擦 → 可试 soft CISU，须盯 TA。"
    else:
        final = "REJECT_SOFT_AS_EASY_WIN"
        msg = "软前向擦除仍难分 forget/retain → 优先 CAR 深化或路由，勿押裸投影。"

    # pick overall best row
    ranked = sorted(
        [r for r in all_results["interventions"] if r["delta_f"] > 0.02],
        key=lambda r: (r["tag"] == "SELECTIVE", r["ratio"]),
        reverse=True,
    )
    if ranked:
        print(f"\n  top config: {ranked[0]}")

    print(f"\n  >>> {final}")
    print(f"  >>> {msg}")
    print("=" * 72)

    all_results["verdict"] = final
    all_results["message"] = msg
    out_json = os.path.join(os.getcwd(), "probe_soft_directions_result.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved: {out_json}")


if __name__ == "__main__":
    main()
