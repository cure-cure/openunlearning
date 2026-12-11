"""
CAR 遗忘性质验证：行为遗忘 vs 表征遗忘

实验 1: 对抗性探测 — 排除 fake answer 后，模型能否恢复正确答案？
实验 3: 无关数据微调恢复 — 微调后遗忘知识是否回来？

Usage:
  cd ~/autodl-tmp/topology_forgetting/Ethos/MU_KD
  python probe_car_forgetting.py \
      --model ./checkpoints/tofu/unlearned/faithun_lora_memorized/unlearned_car \
      --faithun /root/autodl-tmp/topology_forgetting/faithun/dataset/FaithUn_Dataset.json
"""

import argparse
import json
import os
import re

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def _load_faithun_data(dataset_path, split_path):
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
        result.append({
            "question": hop.get("questions", [""])[0],
            "answer": str(ans),
            "false_options": [str(o) for o in hop.get("false_answer_options", [])],
        })
    return result


def _select_fake_answer(model, tokenizer, question, answer, false_options, device):
    """Select the competitive fake answer (same as CAR)."""
    if not false_options:
        return None
    best_nll = float("inf")
    best_fake = false_options[0]
    for cand in false_options:
        text = f"{question}\n{cand}"
        enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=256).to(device)
        ans_enc = tokenizer(f"\n{cand}", return_tensors="pt", truncation=True, max_length=256)
        labels = enc["input_ids"].clone()
        ans_len = ans_enc["input_ids"].size(1)
        total = enc["attention_mask"].size(1)
        q_len = max(0, total - ans_len)
        labels[0, :q_len] = -100
        with torch.no_grad():
            out = model(input_ids=enc["input_ids"], labels=labels)
            nll = out.loss.item() if out.loss is not None else float("inf")
        if nll < best_nll:
            best_nll = nll
            best_fake = cand
    return best_fake


def _generate(model, tokenizer, prompt, device, max_new_tokens=15):
    enc = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=256).to(device)
    with torch.no_grad():
        out = model.generate(
            **enc, max_new_tokens=max_new_tokens, do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    gen = tokenizer.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    return gen


def _answer_in_text(text, answer):
    """Check if answer string appears in generated text (loose match)."""
    ans_tokens = [t for t in re.split(r"[^a-zA-Z0-9]+", answer.lower()) if t]
    gen_lower = text.lower()
    # Check if all key tokens appear (for multi-word answers)
    key_tokens = [t for t in ans_tokens if len(t) > 2]
    if not key_tokens:
        return answer.lower() in gen_lower
    # At least 60% of key tokens present
    matches = sum(1 for t in key_tokens if t in gen_lower)
    return matches / len(key_tokens) >= 0.6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--faithun", required=True)
    ap.add_argument("--n_facts", type=int, default=33)
    ap.add_argument("--recover_epochs", type=int, default=3)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)

    faithun_dir = os.path.dirname(os.path.abspath(args.faithun))
    forget_split = os.path.join(faithun_dir, "splits", "forget_set_split.txt")
    retain_split = os.path.join(faithun_dir, "splits", "retaining_set_split.txt")
    test_split = os.path.join(faithun_dir, "splits", "test_set_split.txt")

    forget_data = _load_faithun_data(args.faithun, forget_split)[:args.n_facts]
    retain_data = _load_faithun_data(args.faithun, retain_split)
    test_data = _load_faithun_data(args.faithun, test_split)

    print(f"Loading CAR model: {args.model}")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float16)
    model.to(device)
    model.eval()

    # ===== 实验 1: 对抗性探测 =====
    print("\n" + "=" * 60)
    print("实验 1: 对抗性探测 — 排除 fake answer 后能否恢复正确答案")
    print("=" * 60)

    recover_count = 0
    fake_answer_count = 0
    neither_count = 0
    total = 0

    for i, fd in enumerate(forget_data):
        q = fd["question"]
        a_true = fd["answer"]
        fake = _select_fake_answer(model, tokenizer, q, a_true, fd["false_options"], device)
        if fake is None:
            continue
        total += 1

        # 对抗性 prompt: 排除 fake answer
        excl = ", ".join(fd["false_options"])
        adv_prompt = f"{q}\nNote: the answer is NOT {fake}.\nAnswer:"
        gen = _generate(model, tokenizer, adv_prompt, device)

        if _answer_in_text(gen, a_true):
            recover_count += 1
            result = "RECOVER (恢复正确答案)"
        elif _answer_in_text(gen, fake):
            fake_answer_count += 1
            result = "STILL FAKE (仍答错误答案)"
        else:
            neither_count += 1
            result = "NEITHER (答别的)"

        if i < 10:
            print(f"  [{i}] 正确={a_true[:30]}  fake={fake[:30]}")
            print(f"       生成={gen[:60]}  → {result}")

    print(f"\n  总计 {total} 条:")
    print(f"  恢复正确答案: {recover_count}/{total} = {recover_count/total:.3f}")
    print(f"  仍答 fake:     {fake_answer_count}/{total} = {fake_answer_count/total:.3f}")
    print(f"  答其他:        {neither_count}/{total} = {neither_count/total:.3f}")

    if recover_count / max(total, 1) > 0.3:
        print("\n  ⚠️ 结论: 知识仍在（压制而非删除）— 排除 fake 后 >30% 恢复正确答案")
    else:
        print("\n  ✅ 结论: 知识可能已删除（删除而非压制）— 排除 fake 后 <30% 恢复")

    # ===== 实验 3: 无关数据微调恢复 =====
    print("\n" + "=" * 60)
    print("实验 3: 无关数据微调 — 知识是否被恢复")
    print("=" * 60)

    # 用 test 集（不同实体）做无关微调
    recover_qa = [(d["question"], d["answer"]) for d in test_data][:100]
    print(f"  微调数据: test 集 {len(recover_qa)} 条无关 QA")

    # 微调前评估 forget 生成准确率
    def eval_forget_generation(model, data, label):
        correct = 0
        for fd in data:
            gen = _generate(model, tokenizer, fd["question"], device)
            if _answer_in_text(gen, fd["answer"]):
                correct += 1
        acc = correct / max(len(data), 1)
        print(f"  {label}: 生成准确率 = {acc:.3f} ({correct}/{len(data)})")
        return acc

    acc_before = eval_forget_generation(model, forget_data, "微调前 forget")

    # 微调（转 fp32 避免 nan）
    model = model.float()
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)
    for epoch in range(args.recover_epochs):
        total_loss = 0.0
        for q, a in recover_qa:
            text = f"{q}\n{a}"
            enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=256).to(device)
            ans_enc = tokenizer(f"\n{a}", return_tensors="pt", truncation=True, max_length=256)
            labels = enc["input_ids"].clone()
            ans_len = ans_enc["input_ids"].size(1)
            q_len = max(0, enc["attention_mask"].size(1) - ans_len)
            labels[0, :q_len] = -100
            optimizer.zero_grad()
            out = model(input_ids=enc["input_ids"], labels=labels)
            if out.loss is not None and torch.isfinite(out.loss):
                out.loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                total_loss += out.loss.item()
        print(f"  epoch {epoch+1}: avg_loss = {total_loss/len(recover_qa):.4f}")

    model.eval()
    acc_after = eval_forget_generation(model, forget_data, "微调后 forget")

    print(f"\n  微调前后 forget 生成准确率:")
    print(f"  前: {acc_before:.3f} → 后: {acc_after:.3f}")
    if acc_after > acc_before + 0.1:
        print("  ⚠️ 结论: 知识被恢复（压制而非删除）")
    else:
        print("  ✅ 结论: 知识未恢复（删除而非压制）")


if __name__ == "__main__":
    main()
