"""
前向 vs 归因同度量对照探针。

验证核心假设：K_I 事实的发散是"归因层面"的，不是"存储（前向激活）层面"的。
用完全相同的度量（mean-pool 向量 + cosine distance）同时测：
  - 前向激活：同一事实不同 paraphrase 的 MLP 中间层激活是否收敛
  - 梯度归因：对 answer logP 的梯度，同一事实不同 paraphrase 是否发散

预期：前向 same-fact div 低（收敛），归因 same-fact div 高（发散），
即 grad_same / fwd_same >> 1，直接证明"前向收敛、归因发散"。

背景：probe_routing_divergence.py 已确认前向激活在 attention 输出层和
MLP 中间层都收敛（same-fact div ≈ 0.13，远低于 cross-fact ≈ 0.30）。
gradient consensus 探针测出梯度方向对齐仅 0.34（distance 0.66），但二者
度量不一致。本探针统一度量后直接对照。

Usage:
  cd ~/autodl-tmp/topology_forgetting/Ethos/MU_KD
  python probe_forward_vs_grad.py \
      --model ./checkpoints/tofu/unlearned/faithun_lora_memorized \
      --faithun /root/autodl-tmp/topology_forgetting/faithun/dataset/FaithUn_Dataset.json \
      --n_facts 5 --n_queries 3
"""

import argparse
import json
import os
import random

import torch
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


def _get_mlp_down_proj_layers(model):
    """返回所有 MLP 的 down_proj 模块（Llama/Qwen 通用）。
    通过 down_proj 的输入捕获中间层激活（intermediate_size 维），即 QL 的"神经元"层。"""
    layers = []
    for name, module in model.named_modules():
        if name.endswith("down_proj") and "layers" in name:
            layers.append((name, module))
    return layers


def _same_cross_div(vecs, n_facts, n_queries):
    """vecs: [n_facts, n_queries, dim] -> (same_div, cross_div)，均用 cosine distance。"""
    same = []
    for fi in range(n_facts):
        for i in range(n_queries):
            for j in range(i + 1, n_queries):
                a = vecs[fi, i]
                b = vecs[fi, j]
                cos = torch.dot(a, b) / (a.norm() * b.norm() + 1e-12)
                same.append(float(1 - cos))
    cross = []
    for i in range(n_facts):
        for j in range(i + 1, n_facts):
            a = vecs[i, 0]
            b = vecs[j, 0]
            cos = torch.dot(a, b) / (a.norm() * b.norm() + 1e-12)
            cross.append(float(1 - cos))
    return sum(same) / len(same), sum(cross) / len(cross)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--faithun", required=True)
    ap.add_argument("--n_facts", type=int, default=5)
    ap.add_argument("--n_queries", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    faithun_dir = os.path.dirname(os.path.abspath(args.faithun))
    forget_split = os.path.join(faithun_dir, "splits", "forget_set_split.txt")
    multi_qa = _load_faithun_multi_qa(args.faithun, forget_split, n_queries=args.n_queries)
    random.shuffle(multi_qa)
    facts = multi_qa[:args.n_facts]
    print(f"Facts with >=2 questions: {len(multi_qa)} total, using {len(facts)}")

    print(f"Loading model: {args.model}")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16)
    model.config.use_cache = False
    model.to(device)
    model.eval()

    mlp_layers = _get_mlp_down_proj_layers(model)
    layer_names = [n for n, _ in mlp_layers]
    print(f"MLP down_proj layers: {len(mlp_layers)}")

    # 持久容器：layer_name -> [n_total] 个 mean-pooled 向量
    fwd = {n: [] for n in layer_names}
    grads = {n: [] for n in layer_names}

    # 当前迭代缓冲（每次 forward+backward 清空，只存当前 query 的数据）
    cur_fwd = {}
    cur_refs = {}

    def make_hook(layer_name):
        def hook(module, inp, out):
            x = inp[0]  # [B, seq, intermediate] 中间层激活（神经元层）
            x.retain_grad()  # 保留中间张量梯度，backward 后可读 .grad
            cur_fwd.setdefault(layer_name, []).append(x.detach().mean(1).cpu().float())
            cur_refs.setdefault(layer_name, []).append(x)
        return hook

    hooks = []
    for layer_name, module in mlp_layers:
        hooks.append(module.register_forward_hook(make_hook(layer_name)))

    n_total = 0
    for fi, (questions, answer) in enumerate(facts):
        for qi, q in enumerate(questions[:args.n_queries]):
            cur_fwd.clear()
            cur_refs.clear()
            text = f"{q}\n{answer}"
            enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=256).to(device)
            n_prompt = len(tokenizer(q + "\n", return_tensors="pt").input_ids[0])
            labels = enc.input_ids.clone()
            labels[:, :n_prompt] = -100  # 只对 answer 部分归因
            out = model(**enc, labels=labels)
            out.loss.backward()

            for layer_name in layer_names:
                if layer_name not in cur_refs or layer_name not in cur_fwd:
                    continue
                x = cur_refs[layer_name][0]
                g = x.grad  # [B, seq, intermediate]
                grads[layer_name].append(g.detach().mean(1).cpu().float())
                fwd[layer_name].append(cur_fwd[layer_name][0])

            model.zero_grad()
            n_total += 1

    for h in hooks:
        h.remove()

    print(f"\n总 forward+backward 次数: {n_total}")

    print("\n=== 前向激活 vs 梯度归因 对照（同度量 mean-pool + cosine distance）===")
    print(f"{'layer':<30} {'fwd_same':>9} {'fwd_cross':>10} {'grad_same':>10} {'grad_cross':>11} {'g/f':>7}")

    fwd_same_vals, fwd_cross_vals = [], []
    grad_same_vals, grad_cross_vals = [], []

    for layer_name in layer_names:
        fv = torch.stack(fwd[layer_name]).view(len(facts), args.n_queries, -1)
        gv = torch.stack(grads[layer_name]).view(len(facts), args.n_queries, -1)
        fwd_same, fwd_cross = _same_cross_div(fv, len(facts), args.n_queries)
        grad_same, grad_cross = _same_cross_div(gv, len(facts), args.n_queries)
        fwd_same_vals.append(fwd_same)
        fwd_cross_vals.append(fwd_cross)
        grad_same_vals.append(grad_same)
        grad_cross_vals.append(grad_cross)
        g_over_f = grad_same / max(fwd_same, 1e-8)
        print(f"{layer_name:<30} {fwd_same:>9.4f} {fwd_cross:>10.4f} {grad_same:>10.4f} {grad_cross:>11.4f} {g_over_f:>7.2f}")

    mean_fwd_same = sum(fwd_same_vals) / len(fwd_same_vals)
    mean_fwd_cross = sum(fwd_cross_vals) / len(fwd_cross_vals)
    mean_grad_same = sum(grad_same_vals) / len(grad_same_vals)
    mean_grad_cross = sum(grad_cross_vals) / len(grad_cross_vals)

    print(f"\n{'='*65}")
    print(f"平均（所有层）:")
    print(f"  前向 same-fact div: {mean_fwd_same:.4f}  (预期收敛，低)")
    print(f"  前向 cross-fact div: {mean_fwd_cross:.4f}")
    print(f"  归因 same-fact div: {mean_grad_same:.4f}  (预期发散，高)")
    print(f"  归因 cross-fact div: {mean_grad_cross:.4f}")
    ratio = mean_grad_same / max(mean_fwd_same, 1e-8)
    print(f"\n  对照: grad_same / fwd_same = {ratio:.2f}")

    print(f"\n判断:")
    if ratio > 2.0:
        print(f"  [+] 归因同事实发散度 ({mean_grad_same:.3f}) 是前向 ({mean_fwd_same:.3f}) 的 {ratio:.1f} 倍")
        print(f"      → 假设成立：K_I 的发散是归因层面，前向表示稳定")
    elif ratio > 1.3:
        print(f"  [+] 归因同事实发散度 ({mean_grad_same:.3f}) 略高于前向 ({mean_fwd_same:.3f})")
        print(f"      → 弱证据：归因比前向更发散，但差距不悬殊")
    else:
        print(f"  [-] 归因同事实发散度 ({mean_grad_same:.3f}) 与前向 ({mean_fwd_same:.3f}) 接近")
        print(f"      → 假设不成立：归因层面也不发散，需重新审视 K_I 机制")
    print(f"{'='*65}")


if __name__ == "__main__":
    main()
