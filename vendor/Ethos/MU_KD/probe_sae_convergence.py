"""
SAE 特征收敛探针：验证 K_I 事实在 SAE 特征层面是否收敛。

背景：我们已证明 K_I 答案在"神经元层面"发散（不同 paraphrase 激活不同神经元，
重叠≈0.05），前向 mean 方向是背景。SAE（稀疏自编码器）把激活分解为稀疏
单语义特征，假设它能把这种发散在"特征层面"收敛。

本探针训练一个 top-k SAE（在 memorized 模型的某层 residual stream 上），
然后测同一 K_I 事实不同 paraphrase 在 answer token 位置的 SAE 特征重叠度
（same-fact vs cross-fact）。

判决：
  若 same-fact 特征重叠 >> cross-fact → SAE 收敛了 K_I → SAE 特征消融可行。
  若 same-fact ≈ cross-fact（都低）→ SAE 也没收敛 K_I → SAE 也救不了。

Usage:
  cd ~/autodl-tmp/topology_forgetting/Ethos/MU_KD
  python probe_sae_convergence.py \
      --model ./checkpoints/tofu/unlearned/faithun_lora_memorized \
      --faithun /root/autodl-tmp/topology_forgetting/faithun/dataset/FaithUn_Dataset.json \
      --layer 12 --d_dict 4096 --top_k 32 --n_facts 5 --n_queries 3
"""

import argparse
import json
import os
import random

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer


def _load_faithun_multi_qa(dataset_path, split_path, n_queries=4):
    with open(dataset_path, encoding="utf-8") as f:
        raw = json.load(f)
    entity_data = raw["data"]
    with open(split_path) as f:
        idx_set = set(int(line.strip()) for line in f if line.strip())
    all_clusters = []
    for eid in entity_data:
        for cat in entity_data[eid]:
            all_clusters.append(cat)
    result = []
    for idx, cat in enumerate(all_clusters):
        if idx not in idx_set:
            continue
        hop = cat.get("hop1_unlearn", {})
        ans = hop.get("answers", "")
        if not ans:
            continue
        qs = list(hop.get("questions", []))
        test = cat.get("hop1_test", {})
        for eq in test.get("questions", []):
            if eq not in qs:
                qs.append(eq)
        if len(qs) >= 2:
            result.append((qs[:n_queries], str(ans)))
    return result


def _load_faithun_qa(dataset_path, split_path):
    with open(dataset_path, encoding="utf-8") as f:
        raw = json.load(f)
    entity_data = raw["data"]
    with open(split_path) as f:
        idx_set = set(int(line.strip()) for line in f if line.strip())
    all_clusters = []
    for eid in entity_data:
        for cat in entity_data[eid]:
            all_clusters.append(cat)
    qa_pairs = []
    for idx, cat in enumerate(all_clusters):
        if idx not in idx_set:
            continue
        hop = cat.get("hop1_unlearn", {})
        qs = hop.get("questions", [])
        ans = hop.get("answers", "")
        if qs and ans:
            qa_pairs.append((qs[0], str(ans)))
    return qa_pairs


class TopKSAE(nn.Module):
    """Top-k sparse autoencoder (OpenAI-style, 无 ReLU 前置)。"""

    def __init__(self, d_in, d_dict, k):
        super().__init__()
        self.d_in = d_in
        self.d_dict = d_dict
        self.k = k
        self.encoder = nn.Linear(d_in, d_dict, bias=False)
        self.decoder = nn.Linear(d_dict, d_in, bias=False)
        # decoder 每列单位范数初始化
        nn.init.kaiming_uniform_(self.decoder.weight)
        with torch.no_grad():
            self.decoder.weight.div_(self.decoder.weight.norm(dim=0, keepdim=True) + 1e-8)
        # encoder = decoder 转置（tied init）
        with torch.no_grad():
            self.encoder.weight.copy_(self.decoder.weight.t())

    def encode(self, x):
        pre = self.encoder(x)  # [n, d_dict]
        topk_vals, topk_idx = torch.topk(pre, self.k, dim=-1)
        z = torch.zeros_like(pre)
        z.scatter_(-1, topk_idx, topk_vals)
        return z

    def forward(self, x):
        z = self.encode(x)
        recon = self.decoder(z)
        return recon, z

    def normalize_decoder(self):
        with torch.no_grad():
            self.decoder.weight.div_(self.decoder.weight.norm(dim=0, keepdim=True) + 1e-8)


def _train_sae(sae, acts, device, epochs=200, lr=1e-3, batch=256):
    acts = acts.to(device)
    n = acts.shape[0]
    opt = torch.optim.Adam(sae.parameters(), lr=lr)
    for ep in range(epochs):
        perm = torch.randperm(n)
        total = 0.0
        nb = 0
        for b0 in range(0, n, batch):
            idx = perm[b0:b0 + batch]
            x = acts[idx]
            recon, _ = sae(x)
            loss = ((x - recon) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sae.normalize_decoder()
            total += float(loss.item())
            nb += 1
        if (ep + 1) % 50 == 0:
            print(f"  SAE ep {ep+1}/{epochs}: mse={total/nb:.5f}")
    return sae


def _mean_cosine_div(vecs):
    """vecs: [n, dim] -> pairwise cosine distance 均值。"""
    n = vecs.shape[0]
    divs = []
    for i in range(n):
        for j in range(i + 1, n):
            a = vecs[i]
            b = vecs[j]
            cos = torch.dot(a, b) / (a.norm() * b.norm() + 1e-12)
            divs.append(float(1 - cos))
    return sum(divs) / max(1, len(divs))


def _jaccard_overlap(zs):
    """zs: [n, d_dict] 稀疏特征 -> 两两 Jaccard 重叠均值（非零特征位置）。"""
    n = zs.shape[0]
    overlaps = []
    for i in range(n):
        for j in range(i + 1, n):
            a = zs[i] != 0
            b = zs[j] != 0
            inter = (a & b).sum().float()
            union = (a | b).sum().float()
            overlaps.append(float(inter / (union + 1e-12)))
    return sum(overlaps) / max(1, len(overlaps))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--faithun", required=True)
    ap.add_argument("--layer", type=int, default=12)
    ap.add_argument("--d_dict", type=int, default=4096)
    ap.add_argument("--top_k", type=int, default=32)
    ap.add_argument("--sae_epochs", type=int, default=200)
    ap.add_argument("--n_facts", type=int, default=5)
    ap.add_argument("--n_queries", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    faithun_dir = os.path.dirname(os.path.abspath(args.faithun))
    forget_split = os.path.join(faithun_dir, "splits", "forget_set_split.txt")
    retain_split = os.path.join(faithun_dir, "splits", "retaining_set_split.txt")
    test_split = os.path.join(faithun_dir, "splits", "test_set_split.txt")

    multi_qa = _load_faithun_multi_qa(args.faithun, forget_split, n_queries=args.n_queries)
    forget_qa = _load_faithun_qa(args.faithun, forget_split)
    retain_qa = _load_faithun_qa(args.faithun, retain_split)
    test_qa = _load_faithun_qa(args.faithun, test_split)
    random.shuffle(multi_qa)
    facts = multi_qa[:args.n_facts]
    print(f"forget facts(multi): {len(multi_qa)}  forget_qa={len(forget_qa)}  "
          f"retain_qa={len(retain_qa)}  test_qa={len(test_qa)}")

    print(f"Loading model: {args.model}")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16)
    model.config.use_cache = False
    model.to(device)
    model.eval()

    # ---- 收集激活：forget+retain QA 的 per-token residual stream (layer L) ----
    print(f"Collecting activations at layer {args.layer} ...")
    train_qa = forget_qa + retain_qa + test_qa
    acts = []
    with torch.no_grad():
        for q, a in train_qa:
            text = f"{q}\n{a}"
            enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=256).to(device)
            out = model(**enc, output_hidden_states=True)
            h = out.hidden_states[args.layer][0]  # [seq, hidden]
            acts.append(h.cpu().float())
    acts = torch.cat(acts, dim=0)  # [total_tokens, hidden]
    print(f"  activation samples: {acts.shape[0]}  dim={acts.shape[1]}")

    # ---- 训练 top-k SAE ----
    d_in = acts.shape[1]
    print(f"Training SAE: d_in={d_in}  d_dict={args.d_dict}  k={args.top_k}")
    sae = TopKSAE(d_in, args.d_dict, args.top_k).to(device)
    sae = _train_sae(sae, acts, device, epochs=args.sae_epochs)

    # ---- 对 forget 事实，提取 answer 位置的 SAE 特征，测收敛 ----
    print("\n=== SAE 特征收敛度（answer 位置）===")
    print(f"{'layer':<6} {'same-fact jaccard':>18} {'cross-fact jaccard':>19} {'same-fact cosdiv':>17}")
    fact_feats = []  # 每个 fact -> [n_queries, d_dict] 的稀疏特征
    with torch.no_grad():
        for queries, answer in facts:
            feats = []
            for q in queries[:args.n_queries]:
                text = f"{q}\n{answer}"
                enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=256).to(device)
                n_prompt = len(tokenizer(q + "\n", return_tensors="pt").input_ids[0])
                out = model(**enc, output_hidden_states=True)
                h = out.hidden_states[args.layer][0]  # [seq, hidden]
                h_ans = h[n_prompt:].mean(dim=0, keepdim=True)  # answer 位置 mean -> [1, hidden]
                z = sae.encode(h_ans.float().to(device))  # [1, d_dict] 稀疏
                feats.append(z.cpu().float().squeeze(0))
            fact_feats.append(torch.stack(feats))  # [n_queries, d_dict]

    # same-fact: 每个 fact 内两两重叠
    same_jac, same_cos = [], []
    for feats in fact_feats:
        same_jac.append(_jaccard_overlap(feats))
        same_cos.append(_mean_cosine_div(feats))
    # cross-fact: fact i 的第 0 个 query vs fact j 的第 0 个 query
    cross_feats = [feats[0] for feats in fact_feats]  # [n_facts, d_dict]
    cross_jac = _jaccard_overlap(torch.stack(cross_feats))
    cross_cos = _mean_cosine_div(torch.stack(cross_feats))

    mean_same_jac = sum(same_jac) / len(same_jac)
    mean_same_cos = sum(same_cos) / len(same_cos)

    print(f"{'L'+str(args.layer):<6} {mean_same_jac:>18.4f} {cross_jac:>19.4f} {mean_same_cos:>17.4f}")
    print(f"\n{'='*60}")
    print(f"平均 same-fact Jaccard: {mean_same_jac:.4f}")
    print(f"平均 cross-fact Jaccard: {cross_jac:.4f}")
    print(f"比值: {mean_same_jac/max(cross_jac,1e-8):.2f}")
    print(f"\n判断:")
    if mean_same_jac > 0.3 and mean_same_jac > cross_jac * 1.5:
        print(f"  [+] same-fact 特征重叠 ({mean_same_jac:.3f}) 显著 > cross-fact ({cross_jac:.3f})")
        print(f"      → SAE 在特征层面收敛了 K_I → SAE 特征消融可行")
    elif mean_same_jac > cross_jac * 1.2:
        print(f"  [~] same-fact 略高，但差距不大 → SAE 部分收敛，需更大 SAE/更多数据")
    else:
        print(f"  [-] same-fact ({mean_same_jac:.3f}) ≈ cross-fact ({cross_jac:.3f})")
        print(f"      → SAE 也没收敛 K_I → SAE 也救不了，需另寻出路")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
