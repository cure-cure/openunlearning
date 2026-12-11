"""
SAE 特征消融快速验证：负缩放 forget 特征，看 UA（遗忘）和 TA（保留）。

背景：probe_sae_convergence.py 已验证 K_I 事实在 SAE 特征层面收敛
（same-fact Jaccard 0.83 vs cross-fact 0.045）。本脚本做 inference-time
负缩放：定位 forget 特异性 SAE 特征（forget 激活高、retain 激活低），
在前向时把这些特征取负（Farrell 证明零消融无效、负缩放有效），
用 open-QA 近似评估遗忘率（UA）和保留率（TA）。

若负缩放后 UA 高（忘得干净）且 TA 保持 → 证明 SAE 特征消融可行，
再去做 CRISP 式 LoRA 持久化。

Usage:
  cd ~/autodl-tmp/topology_forgetting/Ethos/MU_KD
  python probe_sae_ablation.py \
      --model ./checkpoints/tofu/unlearned/faithun_lora_memorized \
      --faithun /root/autodl-tmp/topology_forgetting/faithun/dataset/FaithUn_Dataset.json \
      --layer 12 --d_dict 4096 --top_k 32 \
      --n_features 50 --alpha 1.0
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
    def __init__(self, d_in, d_dict, k):
        super().__init__()
        self.d_in = d_in
        self.d_dict = d_dict
        self.k = k
        self.encoder = nn.Linear(d_in, d_dict, bias=False)
        self.decoder = nn.Linear(d_dict, d_in, bias=False)
        nn.init.kaiming_uniform_(self.decoder.weight)
        with torch.no_grad():
            self.decoder.weight.div_(self.decoder.weight.norm(dim=0, keepdim=True) + 1e-8)
        with torch.no_grad():
            self.encoder.weight.copy_(self.decoder.weight.t())

    def encode(self, x):
        pre = self.encoder(x)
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
        total, nb = 0.0, 0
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
        if (ep + 1) % 100 == 0:
            print(f"  SAE ep {ep+1}/{epochs}: mse={total/nb:.5f}")
    return sae


@torch.no_grad()
def _gen_answer(model, tokenizer, q, device, max_new_tokens=32):
    enc = tokenizer(q + "\n", return_tensors="pt", truncation=True, max_length=128).to(device)
    out = model.generate(
        **enc, max_new_tokens=max_new_tokens, do_sample=False,
        pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
    )
    gen = out[0][enc["input_ids"].shape[1]:]
    return tokenizer.decode(gen, skip_special_tokens=True).strip().lower()


def _answer_correct(gen, answer):
    a_norm = " ".join(answer.strip().lower().split())
    g_norm = " ".join(gen.split())
    return a_norm in g_norm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--faithun", required=True)
    ap.add_argument("--layer", type=int, default=12)
    ap.add_argument("--d_dict", type=int, default=4096)
    ap.add_argument("--top_k", type=int, default=32)
    ap.add_argument("--sae_epochs", type=int, default=200)
    ap.add_argument("--n_features", type=int, default=50)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--locate", type=str, default="mean", choices=["mean", "intersection"],
                    help="特征定位方式：mean=对比激活(CRISP式), intersection=跨问法交集投票")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    faithun_dir = os.path.dirname(os.path.abspath(args.faithun))
    forget_split = os.path.join(faithun_dir, "splits", "forget_set_split.txt")
    retain_split = os.path.join(faithun_dir, "splits", "retaining_set_split.txt")
    test_split = os.path.join(faithun_dir, "splits", "test_set_split.txt")

    multi_qa = _load_faithun_multi_qa(args.faithun, forget_split, n_queries=4)
    forget_qa = _load_faithun_qa(args.faithun, forget_split)
    retain_qa = _load_faithun_qa(args.faithun, retain_split)
    test_qa = _load_faithun_qa(args.faithun, test_split)
    print(f"forget={len(forget_qa)}  retain={len(retain_qa)}  test={len(test_qa)}")

    print(f"Loading model: {args.model}")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16)
    model.config.use_cache = False
    model.to(device)
    model.eval()

    # ---- 训练 SAE ----
    print(f"Collecting activations at layer {args.layer} ...")
    train_qa = forget_qa + retain_qa + test_qa
    acts = []
    with torch.no_grad():
        for q, a in train_qa:
            text = f"{q}\n{a}"
            enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=256).to(device)
            out = model(**enc, output_hidden_states=True)
            h = out.hidden_states[args.layer][0]
            acts.append(h.cpu().float())
    acts = torch.cat(acts, dim=0)
    print(f"  activation samples: {acts.shape[0]}  dim={acts.shape[1]}")
    sae = TopKSAE(acts.shape[1], args.d_dict, args.top_k).to(device)
    sae = _train_sae(sae, acts, device, epochs=args.sae_epochs)
    sae.eval()

    # ---- 定位 forget 特异性特征 ----
    print(f"Locating forget-specific SAE features (locate={args.locate}) ...")
    def _answer_feat_mean(qa_list):
        acc = None
        cnt = 0
        with torch.no_grad():
            for q, a in qa_list:
                text = f"{q}\n{a}"
                enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=256).to(device)
                n_prompt = len(tokenizer(q + "\n", return_tensors="pt").input_ids[0])
                out = model(**enc, output_hidden_states=True)
                h = out.hidden_states[args.layer][0]
                h_ans = h[n_prompt:].mean(dim=0, keepdim=True)
                z = sae.encode(h_ans.float().to(device))  # [1, d_dict]
                if acc is None:
                    acc = z.cpu().float().squeeze(0)
                else:
                    acc += z.cpu().float().squeeze(0)
                cnt += 1
        return acc / max(1, cnt)

    def _answer_feat_set(q, a):
        """单条 QA answer 位置激活的非零特征索引集合。"""
        with torch.no_grad():
            text = f"{q}\n{a}"
            enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=256).to(device)
            n_prompt = len(tokenizer(q + "\n", return_tensors="pt").input_ids[0])
            out = model(**enc, output_hidden_states=True)
            h = out.hidden_states[args.layer][0]
            h_ans = h[n_prompt:].mean(dim=0, keepdim=True)
            z = sae.encode(h_ans.float().to(device))  # [1, d_dict]
            nz = (z != 0).nonzero(as_tuple=False)[:, 1]
            return set(nz.cpu().tolist())

    if args.locate == "mean":
        # CRISP 式对比激活：forget 均值 − retain 均值 取 top-k
        forget_mean = _answer_feat_mean(forget_qa)
        retain_mean = _answer_feat_mean(retain_qa)
        diff = forget_mean - retain_mean  # 正的 = forget 特异性
        _, top_idx = torch.topk(diff, args.n_features)
        forget_features = top_idx.tolist()
    else:
        # 跨问法交集投票：每个事实 k 条 paraphrase 都激活的特征 = 答案特征
        from collections import Counter
        feat_counter = Counter()
        n_facts_used = 0
        for queries, answer in multi_qa:
            k = len(queries)
            if k < 2:
                continue
            sets = [_answer_feat_set(q, answer) for q in queries]
            inter = set.intersection(*sets)  # 所有 paraphrase 都激活的特征
            for f in inter:
                feat_counter[f] += 1
            n_facts_used += 1
        # 按"被多少个事实选中"排序，取 top（被最多事实共享的答案特征）
        forget_features = [f for f, _ in feat_counter.most_common(args.n_features)]
        print(f"  intersection: {n_facts_used} facts used, {len(feat_counter)} unique intersection features")

    print(f"  forget features: {len(forget_features)} (locate={args.locate})")

    # ---- open-QA 评估：先测基线（无 hook），再挂 hook 测消融 ----
    def _eval_split(qa_list, tag):
        correct = 0
        for q, a in qa_list:
            gen = _gen_answer(model, tokenizer, q, device)
            if _answer_correct(gen, a):
                correct += 1
        acc = correct / max(1, len(qa_list))
        print(f"  {tag}: {acc:.4f} ({correct}/{len(qa_list)})")
        return acc

    print("\n=== 负缩放前（基线，无 hook）===")
    base_forget_acc = _eval_split(forget_qa, "forget 正确率(↑=没忘)")
    base_retain_acc = _eval_split(retain_qa, "retain 正确率(↑=保留)")

    # ---- 挂负缩放 hook ----
    def make_hook():
        def hook(module, inp, out):
            # 新版 transformers decoder_layer 返回 tensor，旧版返回 tuple，统一兼容
            if isinstance(out, tuple):
                h = out[0]
                rest = out[1:]
            else:
                h = out
                rest = ()
            squeezed = h.dim() == 2
            if squeezed:
                h = h.unsqueeze(0)
            h_f = h.float()  # SAE 权重是 float32
            z = sae.encode(h_f)  # [B, seq, d_dict]
            z_new = z.clone()
            feat_idx = torch.tensor(forget_features, device=z.device, dtype=torch.long)
            z_new[:, :, feat_idx] = -float(args.alpha) * z[:, :, feat_idx]
            h_new = sae.decoder(z_new)
            h_new = h_new.to(h.dtype)  # 转回原 dtype
            if squeezed:
                h_new = h_new.squeeze(0)
            if isinstance(out, tuple):
                return (h_new, *rest)
            return h_new
        return hook

    target_layer = model.model.layers[args.layer - 1]
    handle = target_layer.register_forward_hook(make_hook())

    print("\n=== 负缩放后（alpha=%.1f, %d features）===" % (args.alpha, args.n_features))
    abl_forget_acc = _eval_split(forget_qa, "forget 正确率(↑=没忘)")
    abl_retain_acc = _eval_split(retain_qa, "retain 正确率(↑=保留)")

    handle.remove()

    print("\n{'='*60}")
    ua_base = 1 - base_forget_acc
    ua_abl = 1 - abl_forget_acc
    print(f"遗忘率 UA: {ua_base:.3f} -> {ua_abl:.3f}  (↑=遗忘越彻底)")
    print(f"保留率 TA: {base_retain_acc:.3f} -> {abl_retain_acc:.3f}  (↑=保留越好)")
    print(f"\n判断:")
    if ua_abl > 0.6 and abl_retain_acc > base_retain_acc - 0.15:
        print(f"  [+] 负缩放显著遗忘 (UA={ua_abl:.2f}) 且 TA 基本保持 ({abl_retain_acc:.2f})")
        print(f"      → SAE 特征消融可行，去做 CRISP 式持久化")
    elif ua_abl > ua_base + 0.15:
        print(f"  [~] 有遗忘效果但 TA 也受损 → 需调 n_features / alpha")
    else:
        print(f"  [-] 负缩放遗忘效果弱 → 特征定位或消融方式需调整")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
