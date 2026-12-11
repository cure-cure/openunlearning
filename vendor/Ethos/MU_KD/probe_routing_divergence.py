"""
路由发散度探针：验证 QL 假说 2（动态路由）的信号是否存在。

背景：QL 理论指出 K_I 事实的知识分散存储，由 attention 动态选择激活哪组
神经元。初版探针测 attention 输出层，发现同一事实的 paraphrase 在 attention
输出上高度收敛（cosine≈0.95，distance≈0.05），说明发散不在 attention 输出。
本版改测 MLP 中间层激活（down_proj 的输入，即 QL 的"神经元"层）——如果同一
事实的不同 paraphrase 在这里发散，则 K_I 的神经元级发散确实存在。

注意：同事实的 paraphrase 共享 answer，若输入 "query\nanswer" 并 mean-pool
整句，共享的 answer 会人为拉低同事实发散度。故本版输入只用 query 文本。

对比：之前 KSUR 用的是 forget-retain 敏感度（RS），信号太弱。本探针改用
query-to-query 发散度（直接测量动态路由）。

Usage:
  cd ~/autodl-tmp/topology_forgetting/Ethos/MU_KD
  python probe_routing_divergence.py \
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

    通过 down_proj 的输入捕获中间层激活（intermediate_size 维），
    即 QL 理论中"神经元"所在层，而非 down 投影后的 hidden 层输出。
    """
    layers = []
    for name, module in model.named_modules():
        if name.endswith("down_proj") and "layers" in name:
            layers.append((name, module))
    return layers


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

    # 加载数据
    faithun_dir = os.path.dirname(os.path.abspath(args.faithun))
    forget_split = os.path.join(faithun_dir, "splits", "forget_set_split.txt")
    multi_qa = _load_faithun_multi_qa(args.faithun, forget_split, n_queries=args.n_queries)
    random.shuffle(multi_qa)
    facts = multi_qa[:args.n_facts]
    print(f"Facts with >=2 questions: {len(multi_qa)} total, using {len(facts)}")

    # 加载模型
    print(f"Loading model: {args.model}")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16)
    model.config.use_cache = False
    model.to(device)
    model.eval()

    mlp_layers = _get_mlp_down_proj_layers(model)
    print(f"MLP down_proj layers: {len(mlp_layers)}")

    # 对每条事实，捕获 k 条 paraphrase 的 MLP 中间层激活
    # 结构: layer_name -> list of (fact_idx, query_idx, vector)
    routing = {}  # layer_name -> list of (fact_idx, query_idx, vector)
    hooks = []

    def make_hook(layer_name):
        def hook(module, inp, out):
            x = inp[0]  # [B, seq, intermediate] 中间层激活（神经元层）
            # mean pool over sequence -> [B, intermediate]
            pooled = x.detach().mean(dim=1).cpu().float()
            routing.setdefault(layer_name, []).append(pooled)
        return hook

    for layer_name, module in mlp_layers:
        hooks.append(module.register_forward_hook(make_hook(layer_name)))

    for fi, (questions, _answer) in enumerate(facts):
        queries = questions[:args.n_queries]
        for qi, q in enumerate(queries):
            # 只用 query，排除同事实共享 answer 造成的激活收敛混杂
            enc = tokenizer(q, return_tensors="pt", truncation=True, max_length=256).to(device)
            with torch.no_grad():
                model(**enc)

    for h in hooks:
        h.remove()

    # 重组: layer_name -> {fact_idx: [k 个向量]}
    # 因为 hook 按 forward 顺序 append，总共有 n_facts * n_queries 次 forward
    # 所以 layer_name 的列表长度 = n_facts * n_queries
    n_total = len(facts) * args.n_queries
    print(f"\n总 forward 次数: {n_total}")

    layer_vectors = {}  # layer_name -> tensor [n_facts, n_queries, hidden_dim]
    for layer_name, vecs in routing.items():
        if len(vecs) != n_total:
            print(f"  warning: {layer_name} 捕获 {len(vecs)} 个向量，期望 {n_total}")
            continue
        # reshape 成 [n_facts, n_queries, hidden]
        reshaped = torch.stack(vecs)  # [n_total, hidden]
        reshaped = reshaped.view(len(facts), args.n_queries, -1)
        layer_vectors[layer_name] = reshaped

    # 计算每个 layer 的路由发散度（同一事实内，跨 query 的 pairwise cosine distance）
    print("\n=== 路由发散度（同一事实内跨 query 的 cosine distance）===")
    print(f"{'layer':<35} {'same-fact div':>15} {'cross-fact div':>15} {'比值':>8}")
    layer_divs = {}
    for layer_name, vecs in layer_vectors.items():
        # 同一事实内：k 条 query 两两 cosine distance
        same_divs = []
        for fi in range(len(facts)):
            for i in range(args.n_queries):
                for j in range(i+1, args.n_queries):
                    a = vecs[fi, i]
                    b = vecs[fi, j]
                    cos = torch.dot(a, b) / (a.norm() * b.norm() + 1e-12)
                    same_divs.append(float(1 - cos))  # cosine distance
        same_div = sum(same_divs) / len(same_divs)

        # 跨事实基线：不同事实的 query 之间 cosine distance
        cross_divs = []
        for i in range(len(facts)):
            for j in range(i+1, len(facts)):
                a = vecs[i, 0]
                b = vecs[j, 0]
                cos = torch.dot(a, b) / (a.norm() * b.norm() + 1e-12)
                cross_divs.append(float(1 - cos))
        cross_div = sum(cross_divs) / len(cross_divs)

        layer_divs[layer_name] = (same_div, cross_div)
        ratio = same_div / max(cross_div, 1e-8)
        print(f"{layer_name:<35} {same_div:>15.4f} {cross_div:>15.4f} {ratio:>8.2f}")

    # 总结
    same_vals = [v[0] for v in layer_divs.values()]
    cross_vals = [v[1] for v in layer_divs.values()]
    mean_same = sum(same_vals) / len(same_vals)
    mean_cross = sum(cross_vals) / len(cross_vals)

    print(f"\n{'='*65}")
    print(f"平均路由发散度:")
    print(f"  同一事实（K_I 信号）: {mean_same:.4f}")
    print(f"  跨事实（基线）:      {mean_cross:.4f}")
    print(f"  比值:                {mean_same/max(mean_cross,1e-8):.2f}")

    # 判断：K_I 路由发散度 vs 之前梯度共识的参考
    # 梯度共识探针的 cosine=0.34 → distance=0.66
    # 如果路由发散度的 cosine distance 也高，说明路由确实动态
    print(f"\n判断:")
    if mean_same > 0.3:
        print(f"  [+] 同一事实的路由发散度 {mean_same:.3f} > 0.3 → 路由确实动态（K_I 信号存在）")
    else:
        print(f"  [-] 同一事实的路由发散度 {mean_same:.3f} ≤ 0.3 → 路由信号弱")
    if mean_same > mean_cross * 1.2:
        print(f"  [+] 同一事实发散度 ({mean_same:.3f}) 显著 > 跨事实 ({mean_cross:.3f}) → 动态路由信号有意义")
    else:
        print(f"  [-] 同一事实 vs 跨事实差异不大 → 路由发散度可能只是噪声")
    print(f"{'='*65}")


if __name__ == "__main__":
    main()
