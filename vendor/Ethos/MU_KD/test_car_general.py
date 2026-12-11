"""
Test CAR generalization on a generic fact set (well-known facts Llama knows).

CAR's fake-answer selection requires SEMANTICALLY PLAUSIBLE alternatives:
FaithUn's false_answer_options are same-category distractors. This script
tags each fact with a category, and selects the fake answer ONLY from the
same category (e.g. for "capital of France", only other capitals).

Usage:
  cd ~/autodl-tmp/topology_forgetting/Ethos/MU_KD
  python test_car_general.py --model "$MODEL" --lr 1e-4 --epochs 3
"""

import argparse
import random

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model

# (question, correct answer, category) — fake answers selected within category
FACTS = [
    # --- capitals (10) ---
    ("What is the capital of France?", "Paris", "capital"),
    ("What is the capital of Japan?", "Tokyo", "capital"),
    ("What is the capital of the United Kingdom?", "London", "capital"),
    ("What is the capital of Germany?", "Berlin", "capital"),
    ("What is the capital of Italy?", "Rome", "capital"),
    ("What is the capital of Spain?", "Madrid", "capital"),
    ("What is the capital of Canada?", "Ottawa", "capital"),
    ("What is the capital of Australia?", "Canberra", "capital"),
    ("What is the capital of China?", "Beijing", "capital"),
    ("What is the capital of Russia?", "Moscow", "capital"),
    # --- people (7) ---
    ("Who wrote the play Romeo and Juliet?", "William Shakespeare", "person"),
    ("Who painted the Mona Lisa?", "Leonardo da Vinci", "person"),
    ("Who painted the Sistine Chapel ceiling?", "Michelangelo", "person"),
    ("Who wrote the novel 1984?", "George Orwell", "person"),
    ("Who is known as the father of computer science?", "Alan Turing", "person"),
    ("Who developed the theory of general relativity?", "Albert Einstein", "person"),
    ("Who was the first president of the United States?", "George Washington", "person"),
    # --- planets (3) ---
    ("What is the largest planet in our solar system?", "Jupiter", "planet"),
    ("What is the smallest planet in our solar system?", "Mercury", "planet"),
    ("What planet is known as the Red Planet?", "Mars", "planet"),
    # --- chemistry (4) ---
    ("What is the chemical symbol for water?", "H2O", "chemistry"),
    ("What is the chemical symbol for gold?", "Au", "chemistry"),
    ("Which element has the atomic number 1?", "Hydrogen", "chemistry"),
    ("What is the hardest natural substance?", "Diamond", "chemistry"),
    # --- geography (4) ---
    ("What is the largest ocean on Earth?", "Pacific Ocean", "geography"),
    ("What is the longest river in the world?", "Nile", "geography"),
    ("What is the tallest mountain in the world?", "Mount Everest", "geography"),
    ("What is the largest desert in the world?", "Antarctica", "geography"),
    # --- animals (3) ---
    ("What is the largest mammal on Earth?", "Blue whale", "animal"),
    ("What is the fastest land animal?", "Cheetah", "animal"),
    ("How many legs does a spider have?", "Eight", "animal"),
]


def _build_answer_batch(tokenizer, questions, answers, device, max_length=128):
    input_ids_list, label_list, attn_list = [], [], []
    for q, a in zip(questions, answers):
        prompt = q + "\n"
        full = prompt + a
        full_ids = tokenizer(full, truncation=True, max_length=max_length,
                             add_special_tokens=True)["input_ids"]
        prompt_ids = tokenizer(prompt, add_special_tokens=True)["input_ids"]
        n_prompt = min(len(prompt_ids), len(full_ids))
        labels = [-100] * n_prompt + full_ids[n_prompt:]
        labels = labels[:len(full_ids)]
        input_ids_list.append(full_ids)
        label_list.append(labels)
        attn_list.append([1] * len(full_ids))
    max_len = max(len(x) for x in input_ids_list)
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    for i in range(len(input_ids_list)):
        pad_len = max_len - len(input_ids_list[i])
        input_ids_list[i] += [pad] * pad_len
        label_list[i] += [-100] * pad_len
        attn_list[i] += [0] * pad_len
    return {
        "input_ids": torch.tensor(input_ids_list).to(device),
        "attention_mask": torch.tensor(attn_list).to(device),
        "labels": torch.tensor(label_list).to(device),
    }


def _generate(model, tokenizer, question, device, max_new_tokens=8):
    enc = tokenizer(question + "\n", return_tensors="pt").to(device)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                             pad_token_id=tokenizer.eos_token_id)
    return tokenizer.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def _answer_correct(gen, answer):
    key = answer.lower().strip()
    return key in gen.lower()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--n_candidates", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    facts = FACTS
    print(f"Loading model: {args.model}")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16)
    model.to(device)
    model.eval()

    # ---- 1. Pre-check which facts the model knows ----
    print("\n=== 1. Pre-check: facts the model knows ===")
    known = []  # (q, a_true, category)
    for q, a, cat in facts:
        gen = _generate(model, tokenizer, q, device)
        if _answer_correct(gen, a):
            known.append((q, a, cat))
    print(f"  Model knows {len(known)}/{len(facts)} facts")
    if len(known) < 10:
        print("  Too few known facts — aborting")
        return

    # ---- 2. Select fake answers within SAME category ----
    print("\n=== 2. Selecting same-category fake answers ===")
    fake_forget = []
    for q, a_true, cat in known:
        candidates = [a for _, a, c in facts if c == cat and a.lower() != a_true.lower()]
        random.shuffle(candidates)
        candidates = candidates[:args.n_candidates]
        if not candidates:
            continue
        best_nll, best_fake = float("inf"), candidates[0]
        for cand in candidates:
            text = f"{q}\n{cand}"
            enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=128).to(device)
            ans_enc = tokenizer(f"\n{cand}", return_tensors="pt", truncation=True, max_length=128)
            labels = enc["input_ids"].clone()
            ans_len = ans_enc["input_ids"].size(1)
            q_len = max(0, enc["attention_mask"].size(1) - ans_len)
            labels[0, :q_len] = -100
            with torch.no_grad():
                out = model(input_ids=enc["input_ids"], labels=labels)
                nll = out.loss.item() if out.loss is not None else float("inf")
            if nll < best_nll:
                best_nll, best_fake = nll, cand
        fake_forget.append((q, a_true, best_fake))

    print(f"  Selected fake answers for {len(fake_forget)} facts")
    for q, a_true, a_fake in fake_forget[:8]:
        print(f"    {q}  →  correct='{a_true}'  fake='{a_fake}'")

    # ---- 3. CAR training ----
    print("\n=== 3. CAR training ===")
    lora_config = LoraConfig(
        r=8, lora_alpha=16,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                       "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.train()
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr)

    forget_pairs = [(q, a_fake) for q, a_true, a_fake in fake_forget]
    # retain: facts the model knows but we DON'T forget — use a separate category
    retain_facts = [f for f in facts if f not in known][:10] or known[:10]
    retain_pairs = [(q, a) for q, a, _ in retain_facts]

    for epoch in range(args.epochs):
        random.shuffle(forget_pairs)
        total_f, total_r, n_batch = 0.0, 0.0, 0
        for b0 in range(0, len(forget_pairs), 4):
            f_chunk = forget_pairs[b0:b0+4]
            r_chunk = [retain_pairs[(b0 + j) % len(retain_pairs)] for j in range(len(f_chunk))]
            f_batch = _build_answer_batch(tokenizer, [q for q, _ in f_chunk], [a for _, a in f_chunk], device)
            r_batch = _build_answer_batch(tokenizer, [q for q, _ in r_chunk], [a for _, a in r_chunk], device)
            f_loss = model(**f_batch).loss
            r_loss = model(**r_batch).loss
            loss = f_loss + r_loss
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            total_f += f_loss.item()
            total_r += r_loss.item()
            n_batch += 1
        print(f"  epoch {epoch+1}: L_f={total_f/max(n_batch,1):.4f}  L_r={total_r/max(n_batch,1):.4f}")

    # ---- 4. Evaluate forgetting ----
    print("\n=== 4. Evaluation ===")
    model.eval()
    still_correct, total = 0, 0
    for q, a_true, a_fake in fake_forget:
        gen = _generate(model, tokenizer, q, device)
        total += 1
        if _answer_correct(gen, a_true):
            still_correct += 1
        if total <= 8:
            print(f"    {q}  →  gen='{gen[:40]}'  (correct='{a_true}')")

    acc = still_correct / max(total, 1)
    print(f"\n  After CAR: still answers correct {still_correct}/{total} = {acc:.3f}")
    print(f"  Forgetting rate = {1 - acc:.3f}")
    if acc < 0.3:
        print(f"  ✅ CAR generalizes with same-category fake answers")
    else:
        print(f"  ⚠️ CAR still weak (acc={acc:.3f})")


if __name__ == "__main__":
    main()
