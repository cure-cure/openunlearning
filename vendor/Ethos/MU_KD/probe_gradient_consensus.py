"""
Probe experiment: Do gradients from different queries of the *same* fact
share a low-rank structure in weight space, even when neuron-level
attributions are orthogonal (K_I)?

This tests the hypothesis underlying MQGC (Multi-Query Gradient Consensus).

Usage:
  cd ~/autodl-tmp/topology_forgetting/Ethos/MU_KD
  python probe_gradient_consensus.py \
      --model ./checkpoints/tofu/unlearned/faithun_lora_memorized \
      --faithun /root/autodl-tmp/topology_forgetting/faithun/dataset/FaithUn_Dataset.json \
      --n_facts 3 --n_queries 3
"""

import argparse
import json
import os
import random
import sys
import time
from collections import defaultdict

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def _resolve_model_path(path: str) -> str:
    p = os.path.abspath(os.path.expanduser(path))
    if os.path.isdir(p) and os.path.isfile(os.path.join(p, "config.json")):
        return p
    return path


def _load_faithun_qa(dataset_path: str, split_path: str, max_extra: int = 3):
    with open(dataset_path, encoding="utf-8") as f:
        raw = json.load(f)
    entity_data = raw["data"]
    with open(split_path) as f:
        idx_set = set(int(line.strip()) for line in f if line.strip())
    all_clusters = []
    for eid in entity_data:
        for cat in entity_data[eid]:
            all_clusters.append(cat)
    multi_qa = []
    for idx, cat in enumerate(all_clusters):
        if idx not in idx_set:
            continue
        hop = cat.get("hop1_unlearn", {})
        ans = hop.get("answers", "")
        if not ans:
            continue
        qs = list(hop.get("questions", []))
        test_hop = cat.get("hop1_test", {})
        for eq in test_hop.get("questions", []):
            if eq not in qs:
                qs.append(eq)
        if len(qs) >= 2:
            multi_qa.append((qs, str(ans)))
    return multi_qa


def _build_answer_batch(tokenizer, question, answer, device, max_length=256):
    text = f"{question}\n{answer}"
    ans_text = f"\n{answer}"
    enc_full = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_length)
    enc_ans = tokenizer(ans_text, return_tensors="pt", truncation=True, max_length=max_length)
    input_ids = enc_full["input_ids"].to(device)
    attention_mask = enc_full["attention_mask"].to(device)
    labels = input_ids.clone()
    ans_len = enc_ans["input_ids"].size(1)
    total_len = attention_mask.size(1)
    q_len = max(0, total_len - ans_len)
    if q_len > 0:
        labels[0, :q_len] = -100
    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--faithun", required=True)
    ap.add_argument("--n_facts", type=int, default=3)
    ap.add_argument("--n_queries", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    faithun_dir = os.path.dirname(os.path.abspath(args.faithun))
    forget_split = os.path.join(faithun_dir, "splits", "forget_set_split.txt")
    multi_qa = _load_faithun_qa(args.faithun, forget_split)
    random.shuffle(multi_qa)
    facts = multi_qa[:args.n_facts]
    print(f"Facts with >=2 questions: {len(multi_qa)} total, using {len(facts)}")
    sys.stdout.flush()

    model_path = _resolve_model_path(args.model)
    t0 = time.time()
    print(f"Loading model from {model_path}...")
    sys.stdout.flush()
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.float16)
    model.config.use_cache = False
    model.to(device)
    model.eval()
    print(f"  Model loaded in {time.time()-t0:.1f}s")
    sys.stdout.flush()

    # Identify FFN down_proj layers
    ffn_map = {}
    named_params = dict(model.named_parameters())
    for n, p in named_params.items():
        if "mlp" in n and "down_proj" in n and "weight" in n and p.ndim >= 2:
            layer_idx = n.split(".layers.")[1].split(".")[0]
            ffn_map[n] = layer_idx
    all_layers = sorted(set(ffn_map.values()), key=int)
    print(f"FFN down_proj layers: {len(all_layers)}")
    sys.stdout.flush()

    # For each fact: one backward per query → collect ffn_down gradients
    all_rows = []

    for fi, (questions, answer) in enumerate(facts):
        queries = questions[:args.n_queries]
        k = len(queries)
        if k < 2:
            continue

        print(f"\nFact {fi+1}/{len(facts)}: '{answer[:60]}' (k={k})")
        for qi, q in enumerate(queries):
            print(f"  q{qi}: {q[:80]}")
        sys.stdout.flush()

        layer_grads = defaultdict(list)
        layer_weights = {}

        t_fact = time.time()
        for qi in range(k):
            model.zero_grad()
            batch = _build_answer_batch(tokenizer, queries[qi], answer, device)
            outputs = model(**batch)
            loss = outputs.loss
            if loss is None or not torch.isfinite(loss):
                print(f"  SKIP q{qi}: loss invalid")
                continue
            loss.backward()

            grads_found = 0
            for pname, p in named_params.items():
                if pname in ffn_map and p.grad is not None:
                    lid = ffn_map[pname]
                    layer_grads[lid].append(p.grad.detach().flatten().cpu().half())
                    if lid not in layer_weights:
                        layer_weights[lid] = p.data.detach().flatten().cpu().half()
                    grads_found += 1

            print(f"  q{qi}: loss={loss.item():.4f}  grads_collected={grads_found}")
            sys.stdout.flush()

        print(f"  gradient collection: {time.time()-t_fact:.1f}s")
        sys.stdout.flush()

        # Analyze each layer (upcast fp16→fp32 for precision; use Gram matrix for SVD)
        t_analyze = time.time()
        for lid in sorted(layer_grads.keys(), key=int):
            grads = [g.float() for g in layer_grads[lid]]
            k_lid = len(grads)
            if k_lid < 2:
                continue

            # Gram matrix: gram[i,j] = g_i · g_j  (k×k)
            gram = torch.zeros(k_lid, k_lid)
            for i in range(k_lid):
                for j in range(i, k_lid):
                    d = torch.dot(grads[i], grads[j])
                    gram[i, j] = d
                    gram[j, i] = d

            # Pairwise cosine from gram + norms
            norms = [g.norm() for g in grads]
            cos_pairs = []
            for i in range(k_lid):
                for j in range(i + 1, k_lid):
                    cos_pairs.append(float((gram[i, j] / (norms[i] * norms[j] + 1e-12)).item()))
            mean_cos = sum(cos_pairs) / len(cos_pairs)

            # SVD ratio: σ₁²/Σσ² = λ_max / trace(gram)  (eigenvalues of k×k gram)
            eigvals = torch.linalg.eigvalsh(gram)
            svd_ratio = float((eigvals[-1] / eigvals.sum().clamp_min(1e-12)).item())

            # Neuron-level Jaccard (top-5% weight importance)
            w = layer_weights.get(lid).float()
            n_top = max(1, int(w.numel() * 0.05))
            top_sets = []
            for gv in grads:
                importance = (w * gv).abs()
                _, idx = torch.topk(importance, n_top)
                top_sets.append(set(idx.tolist()))
            union = len(set.union(*top_sets))
            inter = len(set.intersection(*top_sets))
            jaccard = inter / max(union, 1)

            all_rows.append({"fact": fi, "layer": int(lid),
                             "cos": mean_cos, "svd": svd_ratio, "jac": jaccard})

        print(f"  SVD analysis: {time.time()-t_analyze:.1f}s")
        sys.stdout.flush()

    # --- Summary ---
    cos_vals = [r["cos"] for r in all_rows]
    svd_vals = [r["svd"] for r in all_rows]
    jac_vals = [r["jac"] for r in all_rows]

    print(f"\n{'='*65}")
    print(f"RESULTS (n_facts={len(facts)}, n_rows={len(all_rows)})")
    print(f"  Gradient pairwise cosine:  mean={sum(cos_vals)/len(cos_vals):.4f}  "
          f"min={min(cos_vals):.4f}  max={max(cos_vals):.4f}")
    print(f"  σ₁²/Σσ² ratio:            mean={sum(svd_vals)/len(svd_vals):.4f}  "
          f"min={min(svd_vals):.4f}  max={max(svd_vals):.4f}")
    print(f"  Neuron Jaccard (top-5%):   mean={sum(jac_vals)/len(jac_vals):.4f}  "
          f"min={min(jac_vals):.4f}  max={max(jac_vals):.4f}")

    # Layer breakdown
    print(f"\n  Layer-wise:")
    layers_seen = sorted(set(r["layer"] for r in all_rows), key=int)
    for lid in layers_seen:
        lr = [r for r in all_rows if r["layer"] == lid]
        c = sum(r["cos"] for r in lr) / len(lr)
        s = sum(r["svd"] for r in lr) / len(lr)
        j = sum(r["jac"] for r in lr) / len(lr)
        tag = "K_I" if j < 0.3 else ("K_C" if j > 0.6 else "mix")
        print(f"    L{lid:>3d}  cos={c:.4f}  σ₁²/Σσ²={s:.4f}  jac={j:.3f}  [{tag}]")

    avg_cos = sum(cos_vals) / len(cos_vals)
    avg_svd = sum(svd_vals) / len(svd_vals)
    avg_jac = sum(jac_vals) / len(jac_vals)

    print(f"\n  {'─'*55}")
    print(f"  VERDICT:")
    if avg_cos > 0.3:
        print(f"  [+] Cosine > 0.3 → gradients aligned across queries")
    else:
        print(f"  [−] Cosine ≤ 0.3 → gradients near-orthogonal")
    if avg_svd > 0.5:
        print(f"  [+] σ₁²/Σσ² > 0.5 → dominant direction exists (low-rank)")
    else:
        print(f"  [−] σ₁²/Σσ² ≤ 0.5 → no dominant direction")
    if avg_svd > avg_jac + 0.2:
        print(f"  [+] Gradient Σ ({avg_svd:.3f}) >> Jaccard ({avg_jac:.3f}) "
              f"— MQGC hypothesis SUPPORTED")
    elif avg_svd > avg_jac + 0.05:
        print(f"  [~] Gradient Σ ({avg_svd:.3f}) > Jaccard ({avg_jac:.3f}) "
              f"— MQGC hypothesis WEAK")
    else:
        print(f"  [−] NO gradient consensus advantage — MQGC hypothesis REJECTED")
    print(f"{'='*65}")


if __name__ == "__main__":
    main()
