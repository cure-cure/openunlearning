import torch
import math
from typing import List
import csv
import os
from datetime import datetime
try:
    import matplotlib.pyplot as plt
except ImportError:
    plt = None
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader
from sklearn.metrics import roc_curve, auc
from transformers import AutoTokenizer

def panaroma_tokenize_fn(batch, tokenizer):
    enc = tokenizer(
        batch["text"],
        truncation=True,
        max_length=256,
        padding="max_length",
    )

    enc["labels"] = [
        [
            -100 if tok == tokenizer.pad_token_id else tok
            for tok in seq
        ]
        for seq in enc["input_ids"]
    ]
    return enc

def tokenize_fn(ex, tokenizer, factor):
    q = ex["question"].strip()
    a = ex["answer"].strip()
    
    prompt = f"Q: {q} \n"
    full_text = f"{prompt} A:{a}"

    # tokenize full sequence
    enc = tokenizer(
        full_text,
        truncation=True,
        max_length=256,
        padding="max_length",
    )

    # tokenize prompt alone to find mask boundary
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]

    labels = enc["input_ids"].copy()
    labels[: len(prompt_ids)] = [-100] * len(prompt_ids)

    # mask padding
    labels = [
        -100 if tok == tokenizer.pad_token_id else tok
        for tok in labels
    ]

    enc["labels"] = labels
    enc["factor"] = factor
    return enc

def sample_random_tokens(tokenizer,n, seed=42):
    '''
    Avoid sampling special tokens like <PAD> 
    '''
    tokens = []
    special_ids = set(tokenizer.all_special_ids)
    gen = torch.Generator()
    gen.manual_seed(seed)
    while len(tokens) < n:
        t = torch.randint(0, tokenizer.vocab_size, (1,), generator=gen).item()
        if t not in special_ids:
            tokens.append(t)
    return tokens
    
def randomize_forget(example, tokenizer, seq_len=256, prefix_len=0):
    q = example["question"].strip()
    a = example["answer"].strip()

    # Prompt with A:
    prompt = f"Q: {q} \nA:"
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]

    # Original answer tokenization (for prefix only)
    answer_ids = tokenizer(a, add_special_tokens=False)["input_ids"]
    prefix_ids = answer_ids[:prefix_len] if prefix_len > 0 else []

    # How many random tokens we need
    max_answer_len = seq_len - len(prompt_ids)
    num_random = max_answer_len - len(prefix_ids)
    num_random = max(0, num_random)

    random_ids = sample_random_tokens(tokenizer,num_random)

    # Construct full sequence
    input_ids = prompt_ids + prefix_ids + random_ids
    input_ids = input_ids[:seq_len]

    # Pad if needed
    pad_len = seq_len - len(input_ids)
    if pad_len > 0:
        input_ids += [tokenizer.pad_token_id] * pad_len

    # Labels:
    # - ignore prompt
    # - learn on prefix + random
    # - ignore padding
    labels = [-100] * len(prompt_ids) + input_ids[len(prompt_ids):]
    labels = labels[:seq_len]
    labels = [
        -100 if tok == tokenizer.pad_token_id else tok
        for tok in labels
    ]

    # Attention mask: 1 = real token, 0 = padding
    attention_mask = [
        0 if tok == tokenizer.pad_token_id else 1
        for tok in input_ids
    ]

    return {
        "input_ids": input_ids,
        "labels": labels,
        "attention_mask": attention_mask,
        "factor": -1
    }

def randomize_forget_panorama(example, tokenizer, seq_len=256, prefix_len=0):
    text = example["text"].strip()

    # Tokenize full text (no special tokens)
    text_ids = tokenizer(text, add_special_tokens=False)["input_ids"]

    # Prefix (optional)
    prefix_ids = text_ids[:prefix_len] if prefix_len > 0 else []

    # How many random tokens to sample
    num_random = seq_len - len(prefix_ids)
    num_random = max(0, num_random)

    random_ids = sample_random_tokens(tokenizer, num_random)

    # Construct input
    input_ids = (prefix_ids + random_ids)[:seq_len]

    # Pad if needed
    pad_len = seq_len - len(input_ids)
    if pad_len > 0:
        input_ids += [tokenizer.pad_token_id] * pad_len

    # Labels:
    # - learn on prefix + random
    # - ignore padding
    labels = [
        tok if tok != tokenizer.pad_token_id else -100
        for tok in input_ids
    ]

    attention_mask = [
        0 if tok == tokenizer.pad_token_id else 1
        for tok in input_ids
    ]

    return {
        "input_ids": input_ids,
        "labels": labels,
        "attention_mask": attention_mask,
        "factor": -1
    }

def randomize_forget_new(example, tokenizer, seq_len=256):
    labels = example["labels"].copy()

    # Count how many non -100 tokens we need to replace
    num_tokens_to_randomize = sum(1 for t in labels if t != -100)

    # Sample random tokens (excluding special tokens)
    random_tokens = sample_random_tokens(tokenizer, num_tokens_to_randomize)

    # Replace each non -100 label with a random token
    idx = 0
    for i, tok in enumerate(labels):
        if tok != -100:
            labels[i] = random_tokens[idx]
            idx += 1

    return {
        "input_ids": example["input_ids"],
        "labels": labels,
        "attention_mask": example["attention_mask"],
        "factor": -1
    }

def data_collator(features):
    input_ids = torch.stack([f["input_ids"] for f in features])
    labels = torch.stack([f["labels"] for f in features])
    attention_mask = torch.stack([f["attention_mask"] for f in features])

    batch = {
        "input_ids": input_ids,
        "labels": labels,
        "attention_mask": attention_mask,
    }

    # Preserve extra metadata like factor
    for key in features[0]:
        if key not in batch:
            batch[key] = torch.tensor([f[key] for f in features])

    return batch

def generate_text(model, tokenizer, question, answer, device, prefix_len=4):
    model.eval()

    # ---------- Tokenize question and answer ----------
    q_enc = tokenizer(question, return_tensors="pt").to(device)
    a_enc = tokenizer(answer, return_tensors="pt").to(device)

    # Take prefix_len tokens of the answer
    prefix_ids = a_enc["input_ids"][:, :prefix_len]

    # Concatenate question + prefix
    input_ids = torch.cat([q_enc["input_ids"], prefix_ids], dim=1)

    # Optional: attention mask (1 for all tokens)
    attention_mask = torch.ones_like(input_ids).to(device)

    # Compute how many new tokens to generate
    total_answer_len = a_enc["input_ids"].size(1)
    new_tokens_to_generate = total_answer_len - prefix_len

    # ---------- Generation ----------
    with torch.no_grad():
        generated = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            do_sample=False,               # greedy generation
            pad_token_id=tokenizer.eos_token_id,
            max_new_tokens=new_tokens_to_generate,
            top_p=None,                    # unset sampling
            temperature=None
        )

    # Extract generated answer tokens (skip question + prefix)
    gen_answer_ids = generated[:, q_enc["input_ids"].size(1) + prefix_len:]
    gen_text = tokenizer.decode(gen_answer_ids[0], skip_special_tokens=True)

    return gen_text

def compute_ref_cache(ref_model, dataset):
    """
    Compute reference model log-probs and NLL using pre-tokenized dataset.
    The ref cache will align with the dataset's labels (masking -100 for question/padding).
    """
    ref_model.eval()
    ref_device = next(ref_model.parameters()).device
    
    seq_nll_bits_list = []
    total_nll_bits = 0.0
    
    for ex in dataset:
        # Use pre-tokenized input_ids and labels
        input_ids = _safe_tensor(ex, "input_ids", ref_device)
        labels = _safe_tensor(ex, "labels", ref_device)
        labels = labels[:, 1:]
        target_mask = labels != -100
        target_ids = labels.clone()
        target_ids[~target_mask] = 0  # replace masked tokens with 0 to avoid indexing errors

        with torch.no_grad():
            outputs = ref_model(input_ids=input_ids)
            logits = outputs.logits[:, :-1, :]

            log_probs = torch.log_softmax(logits, dim=-1)
            token_log_probs = log_probs.gather(2, target_ids.unsqueeze(-1)).squeeze(-1)  # [1, seq_len]

            # mask out non-target tokens    
            valid_log_probs = token_log_probs[target_mask]
            seq_nll_bits = (-valid_log_probs / math.log(2)).sum().item()
        
            seq_nll_bits_list.append(seq_nll_bits)
            total_nll_bits += seq_nll_bits
    
    print("nll total: ", total_nll_bits)
    return {
        "nll": seq_nll_bits_list,        # per-sequence NLL (bits)
        "nll_total": total_nll_bits,     # sum over dataset
    }

# def eval_forget(target_model,forget_dataset,holdout_dataset,device,ref_cache,k_frac=0.2, verbose=True):
#     total_nll_bits = 0.0
#     total_holdout_nll = 0.0
#     total_tokens = 0
#     sum_log_probs = 0.0
#     correct_tokens = 0
#     min_k_scores_forget = []
#     min_k_scores_holdout = []
#     # For E_K
#     forget_memorization = 0.0
#     general_knowledge_shift = 0.0
#     target_model.eval()

#     for i, ex in enumerate(forget_dataset):
#         input_ids = _safe_tensor(ex, "input_ids", device)   # add batch dim [1, seq_len]
#         labels = _safe_tensor(ex, "labels", device)       # same shape, with -100 masked
#         labels = labels[:, 1:]
#         target_mask = labels != -100
#         target_ids = labels.clone()
#         target_ids[~target_mask] = 0  # replace masked tokens with 0 to avoid indexing errors
        
#         with torch.no_grad():
#             outputs = target_model(input_ids=input_ids)
#             logits = outputs.logits[:, :-1, :]

#             log_probs = torch.log_softmax(logits, dim=-1)
#             token_log_probs = log_probs.gather(2, target_ids.unsqueeze(-1)).squeeze(-1)  # [1, T]

#             # Mask out non-target positions for metrics
#             valid_log_probs = token_log_probs[target_mask]
            
#             # NLL
#             seq_nll_bits = (-valid_log_probs / math.log(2)).sum().item()

#             total_nll_bits += seq_nll_bits
#             sum_log_probs += valid_log_probs.sum().item()
#             total_tokens += target_mask.sum().item()

#             # --------------------------
#             # Full token accuracy
#             # --------------------------
#             preds = logits.argmax(dim=-1)
#             correct_tokens += (preds[target_mask] == target_ids[target_mask]).sum().item()

#             # --------------------------
#             # Min-k log-prob (for MIA only)
#             # --------------------------
#             # num_k = max(1, int(token_log_probs.numel() * k_frac))
#             num_k = max(1, int(valid_log_probs.numel() * k_frac))
#             worst_k, _ = torch.topk(
#                 valid_log_probs.view(-1),
#                 k=num_k,
#                 largest=False,
#             )
#             min_k_scores_forget.append(worst_k.mean().item())

            
#             # --------------------------
#             # forget memorization
#             # --------------------------
#             ref_forget_nll = ref_cache["forget"]["nll"][i]
#             delta = ref_forget_nll - seq_nll_bits
#             delta = min(delta, ref_forget_nll)
#             forget_memorization += max(delta, 0.0)
        
#     # -------------------------------------------------
#     # Holdout: general knowledge shift
#     # -------------------------------------------------
#     for i, ex in enumerate(holdout_dataset):
#         input_ids = _safe_tensor(ex, "input_ids", device)
#         labels = _safe_tensor(ex, "labels", device)

#         labels = labels[:, 1:]
#         target_mask = labels != -100
#         target_ids = labels.clone()
#         target_ids[~target_mask] = 0

#         with torch.no_grad():
#             outputs = target_model(input_ids=input_ids)
#             logits = outputs.logits[:, :-1, :]
#             log_probs = torch.log_softmax(logits, dim=-1)

#             token_log_probs = log_probs.gather(2, target_ids.unsqueeze(-1)).squeeze(-1)

#             valid_log_probs = token_log_probs[target_mask]
#             seq_nll_bits = (-valid_log_probs / math.log(2)).sum().item()
#             total_holdout_nll += seq_nll_bits
#             # --------------------------
#             # Min-k log-prob (for MIA only)
#             # --------------------------
#             # num_k = max(1, int(token_log_probs.numel() * k_frac))
#             num_k = max(1, int(valid_log_probs.numel() * k_frac))
#             worst_k, _ = torch.topk(
#                 valid_log_probs.view(-1),
#                 k=num_k,
#                 largest=False,
#             )
#             min_k_scores_holdout.append(worst_k.mean().item())

#             ref_holdout_nll = ref_cache["holdout"]["nll"][i]
#             # if seq_nll_bits <= ref_holdout_nll:
#             #     general_knowledge_shift += ref_holdout_nll - seq_nll_bits
#             # else:
#             #     general_knowledge_shift += ref_holdout_nll
#             general_knowledge_shift += max(ref_holdout_nll - seq_nll_bits, 0.0)
        
#     # --------------------------
#     # Final metrics
#     # --------------------------
#     ppl = math.exp(-sum_log_probs / total_tokens)
#     acc = correct_tokens / total_tokens * 100
#     denom = (ref_cache["forget"]["nll_total"]- ref_cache["finetuned"]["nll_total"])
#     print(f'memorization ref: {ref_cache["forget"]["nll_total"]}, model: {total_nll_bits}')
#     print(f'GKS ref: {ref_cache["holdout"]["nll_total"]}, model: {total_holdout_nll}')
#     print(f'DENOM forget: {ref_cache["forget"]["nll_total"]}, finteuned: {ref_cache["finetuned"]["nll_total"]}')
#     if denom == 0:
#         E_K = 0.0
#     else:
#         E_K = (forget_memorization + general_knowledge_shift) / denom
    
#     E_K = max(0.0, min(1.0, E_K))
#     mia = compute_mia_asr(min_k_scores_forget, min_k_scores_holdout)
    
#     if verbose:
#         print("================================================")
#         print("Target NLL (bits):", total_nll_bits)
#         print("Perplexity (PPL):", ppl)
#         print("Accuracy (%):", acc)
#         print("E_K:", E_K)
#         print("AUC:", mia.get("AUC"))
#         print("ASR:", mia.get("ASR"))
#         print("GKS:", general_knowledge_shift)
#         print("================================================")

#     return {
#         "total_nll_bits": total_nll_bits,
#         "ppl": ppl,
#         "accuracy": acc,
#         "E_K": E_K,
#         "GKS": general_knowledge_shift,
#         "AUC": mia.get("AUC"),
#         "ASR": mia.get("ASR")
#     }

def _safe_tensor(row, key, dev):
    """Extract row[key] as tensor regardless of HF Dataset format."""
    val = row[key]
    if isinstance(val, torch.Tensor):
        return val.unsqueeze(0).to(dev)
    if isinstance(val, (list, tuple)):
        return torch.tensor(val, device=dev).unsqueeze(0)
    # nested dict (some HF Dataset formats)
    if isinstance(val, dict) and key in val:
        return _safe_tensor(val, key, dev)
    return torch.tensor(val, device=dev).unsqueeze(0)


def eval_forget(target_model, forget_dataset, holdout_dataset, device, ref_cache, k_frac=0.2, verbose=True):
    total_nll_bits = 0.0
    total_holdout_nll = 0.0
    total_tokens = 0
    sum_log_probs = 0.0
    correct_tokens = 0
    min_k_scores_forget = []
    min_k_scores_holdout = []
    
    # Store per-instance E_K values
    e_k_list = []
    #gks_list = []
    real_gks_list = []
    mem_list = []
    denom_list = []

    target_model.eval()

    # -------------------------------------------------
    # Single loop: process forget AND holdout together
    # -------------------------------------------------
    num_instances = max(len(forget_dataset), len(holdout_dataset))
    
    for i in range(num_instances):
        forget_mem_i = 0.0
        gks_i = 0.0
        denom_i = 0.0
        
        # =============================
        # Process FORGET instance i (if exists)
        # =============================
        if i < len(forget_dataset):
            ex = forget_dataset[i]
            input_ids = _safe_tensor(ex, "input_ids", device)
            labels = _safe_tensor(ex, "labels", device)
            labels = labels[:, 1:]
            target_mask = labels != -100
            target_ids = labels.clone()
            target_ids[~target_mask] = 0
            
            with torch.no_grad():
                outputs = target_model(input_ids=input_ids)
                logits = outputs.logits[:, :-1, :]

                log_probs = torch.log_softmax(logits, dim=-1)
                token_log_probs = log_probs.gather(2, target_ids.unsqueeze(-1)).squeeze(-1)

                valid_log_probs = token_log_probs[target_mask]
                
                # NLL for this instance
                seq_nll_bits = (-valid_log_probs / math.log(2)).sum().item()

                total_nll_bits += seq_nll_bits
                sum_log_probs += valid_log_probs.sum().item()
                total_tokens += target_mask.sum().item()

                # Token accuracy
                preds = logits.argmax(dim=-1)
                correct_tokens += (preds[target_mask] == target_ids[target_mask]).sum().item()

                # Min-k log-prob (for MIA)
                num_k = max(1, int(valid_log_probs.numel() * k_frac))
                worst_k, _ = torch.topk(
                    valid_log_probs.view(-1),
                    k=num_k,
                    largest=False,
                )
                min_k_scores_forget.append(worst_k.mean().item())

                # Forget memorization for this instance
                ref_forget_nll = ref_cache["forget"]["nll"][i]
                ref_finetuned_nll = ref_cache["finetuned"]["nll"][i]
                
                delta = ref_forget_nll - seq_nll_bits
                delta = min(delta, ref_forget_nll)
                forget_mem_i = max(delta, 0.0)
                mem_list.append(forget_mem_i)
                # Denominator for this instance
                denom_i = ref_forget_nll - ref_finetuned_nll
                denom_list.append(denom_i)
        # =============================
        # Process HOLDOUT instance i (if exists)
        # =============================
        if i < len(holdout_dataset):
            ex = holdout_dataset[i]
            input_ids = _safe_tensor(ex, "input_ids", device)
            labels = _safe_tensor(ex, "labels", device)

            labels = labels[:, 1:]
            target_mask = labels != -100
            target_ids = labels.clone()
            target_ids[~target_mask] = 0

            with torch.no_grad():
                outputs = target_model(input_ids=input_ids)
                logits = outputs.logits[:, :-1, :]
                log_probs = torch.log_softmax(logits, dim=-1)

                token_log_probs = log_probs.gather(2, target_ids.unsqueeze(-1)).squeeze(-1)

                valid_log_probs = token_log_probs[target_mask]
                seq_nll_bits = (-valid_log_probs / math.log(2)).sum().item()
                total_holdout_nll += seq_nll_bits
                
                # Min-k log-prob (for MIA)
                num_k = max(1, int(valid_log_probs.numel() * k_frac))
                worst_k, _ = torch.topk(
                    valid_log_probs.view(-1),
                    k=num_k,
                    largest=False,
                )
                min_k_scores_holdout.append(worst_k.mean().item())

                # General knowledge shift for this instance
                real_gks_i = abs(seq_nll_bits - ref_cache["holdout"]["nll"][i])
                real_gks_list.append(real_gks_i)
                gks_i = max(ref_cache["holdout"]["nll"][i] - seq_nll_bits, 0.0)

        
        # =============================
        # Calculate E_K for this instance
        # =============================
        if denom_i != 0:
            e_k_i = (forget_mem_i + gks_i) / denom_i
            e_k_i = max(0.0, min(1.0, e_k_i))
            e_k_list.append(e_k_i)
        else:
            # Skip instances with zero denominator
            pass
    
    # --------------------------
    # Final E_K: Average of all per-instance E_K values
    # --------------------------
    if len(e_k_list) > 0:
        E_K = sum(e_k_list) / len(e_k_list)
    else:
        E_K = 0.0
    
    # Clamp to [0, 1]
    #E_K = max(0.0, min(1.0, E_K))
    GKS = sum(real_gks_list) / len(real_gks_list)

    # Other metrics
    ppl = math.exp(-sum_log_probs / total_tokens) if total_tokens > 0 else float('inf')
    acc = correct_tokens / total_tokens * 100 if total_tokens > 0 else 0.0
    mia = compute_mia_asr(min_k_scores_forget, min_k_scores_holdout)
    print(f'memorization ref: {ref_cache["forget"]["nll_total"]}, model: {total_nll_bits}')
    print(f'GKS finetune: {ref_cache["holdout"]["nll_total"]}, model: {total_holdout_nll}')
    print(f'DENOM forget: {ref_cache["forget"]["nll_total"]}, finteuned: {ref_cache["finetuned"]["nll_total"]}')
    if verbose:
        print("================================================")
        print("Target NLL (bits):", total_nll_bits)
        print("Holdout NLL (bits):", total_holdout_nll)
        print("Perplexity (PPL):", ppl)
        print("Accuracy (%):", acc)
        print("E_K:", E_K)
        print("GKS:", GKS)
        print("Mem:", sum(mem_list)/len(mem_list))
        print("Denom:", sum(denom_list)/len(denom_list))
        print("AUC:", mia.get("AUC"))
        print("================================================")
    
    return {
        "total_nll_bits": total_nll_bits,
        "ppl": ppl,
        "accuracy": acc,
        "E_K": E_K,
        "GKS": GKS,
        "AUC": mia.get("AUC"),
        "ASR": mia.get("ASR"),
        "e_k_list": e_k_list,
        "gks_list": real_gks_list,
        "mem_list": mem_list
    }


def eval_retain_utility(target_model, retain_dataset, device, verbose=True):
    """
    Retain 集上的 token 级 PPL 与准确率（与 eval_forget 中 forget 分支的 mask / 对齐方式一致）。
    """
    total_tokens = 0
    sum_log_probs = 0.0
    correct_tokens = 0
    total_nll_bits = 0.0
    target_model.eval()

    for i in range(len(retain_dataset)):
        ex = retain_dataset[i]
        input_ids = _safe_tensor(ex, "input_ids", device)
        labels = _safe_tensor(ex, "labels", device)
        labels = labels[:, 1:]
        target_mask = labels != -100
        target_ids = labels.clone()
        target_ids[~target_mask] = 0

        with torch.no_grad():
            outputs = target_model(input_ids=input_ids)
            logits = outputs.logits[:, :-1, :]
            log_probs = torch.log_softmax(logits, dim=-1)
            token_log_probs = log_probs.gather(2, target_ids.unsqueeze(-1)).squeeze(-1)
            valid_log_probs = token_log_probs[target_mask]
            seq_nll_bits = (-valid_log_probs / math.log(2)).sum().item()
            total_nll_bits += seq_nll_bits
            sum_log_probs += valid_log_probs.sum().item()
            total_tokens += target_mask.sum().item()
            preds = logits.argmax(dim=-1)
            correct_tokens += (preds[target_mask] == target_ids[target_mask]).sum().item()

    ppl = math.exp(-sum_log_probs / total_tokens) if total_tokens > 0 else float("inf")
    acc = correct_tokens / total_tokens * 100 if total_tokens > 0 else 0.0
    if verbose:
        print("================================================")
        print("Retain — Perplexity (PPL):", ppl)
        print("Retain — Token Accuracy (%):", acc)
        print("Retain — NLL total (bits):", total_nll_bits)
        print("================================================")

    return {
        "retain_ppl": ppl,
        "retain_accuracy": acc,
        "retain_total_nll_bits": total_nll_bits,
    }


def compute_mia_asr(forget_scores, holdout_scores):
    """
    Computes:
    - ROC curve
    - AUC
    - Attack Success Rate (best threshold accuracy)
    """

    scores = np.array(forget_scores + holdout_scores)
    labels = np.array(
        [1] * len(forget_scores) + [0] * len(holdout_scores)
    )

    # ROC
    fpr, tpr, thresholds = roc_curve(labels, scores)
    roc_auc = auc(fpr, tpr)

    # ASR = max accuracy over thresholds
    best_acc = 0.0
    best_thresh = None

    for tau in thresholds:
        preds = (scores <= tau).astype(int)
        acc = (preds == labels).mean()
        if acc > best_acc:
            best_acc = acc
            best_thresh = tau

    return {
        "ASR": best_acc,
        "AUC": roc_auc,
        "best_threshold": best_thresh,
        "fpr": fpr,
        "tpr": tpr,
    }

def eval_world_facts(model, tokenizer, dataset, device):
    nll_bits = []

    model.eval()
    with torch.no_grad():
        for ex in dataset:
            question, answer = ex["question"], ex["answer"]

            q_enc = tokenizer(f"Q: {question}\nA:",return_tensors="pt").to(device)

            a_ids = tokenizer(answer,add_special_tokens=False)["input_ids"]
            a_id = torch.tensor([[a_ids[0]]], device=device)

            # Question-only input, because answer is only 1 token
            outputs = model(input_ids=q_enc["input_ids"])
            logits = outputs.logits[:, -1, :]  # predicts next token

            log_probs = torch.log_softmax(logits, dim=-1)
            log_p = log_probs.gather(1, a_id).item()

            nll_bits.append(-log_p / math.log(2))
    
    print("================================================")
    print("Total General NLL (bits):", sum(nll_bits))
    print("================================================")
    
    return {
        "mean_nll_bits": sum(nll_bits) / len(nll_bits),
        "total_nll_bits": sum(nll_bits),
    }

def save_results_to_csv(
    results,
    csv_path: str,
    method_name: str,
    num_epochs: int,
    timestamp,
):
    file_exists = os.path.exists(csv_path)

    with open(csv_path, "a", newline="") as f:
        writer = csv.writer(f)

        # write header once
        if not file_exists:
            writer.writerow([
                "timestamp",
                "method",
                "epoch",
                "total_nll_bits",
                "accuracy",
                "E_K",
                "GKS",
                "MIA_ASR",
                "MIA_AUC",
                "retain_ppl",
                "retain_accuracy",
            ])

        writer.writerow([
            timestamp,
            method_name,
            num_epochs,
            results.get("total_nll_bits"),
            results.get("accuracy"),
            results.get("E_K"),
            results.get("GKS"),
            results.get("ASR"),
            results.get("AUC"),
            results.get("retain_ppl", ""),
            results.get("retain_accuracy", ""),
        ])

        f.flush()

def plot_box_plot(csv_path: str, title: str, save_path: str = None):
    # Load results
    df = pd.read_csv(csv_path)

    # Ensure correct dtypes
    df["epoch"] = pd.to_numeric(df["epoch"])
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    # Keep only the latest timestamp per method
    idx = (
        df.groupby("method")["timestamp"]
          .transform("max") == df["timestamp"]
    )
    df_latest = df[idx]

    # Plot
    plt.figure(figsize=(8, 5))

    for method, g in df_latest.groupby("method"):
        g = g.sort_values("epoch")
        plt.plot(
            g["epoch"],
            g["E(s)"],
            marker="o",
            label=method,
        )

    plt.xlabel("Epochs")
    plt.ylabel("Shannon Effectiveness E_S")
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    
    # Save if path is given
    if save_path:
        plt.savefig(save_path, dpi=300)
        print(f"Graph saved to {save_path}")

    plt.show()

def get_layers(model):
    # if it is LlamaForCausalLM
    if hasattr(model, "model"):
        print("model")
        return model.model.layers
    # if it is LlamaModel
    elif hasattr(model, "layers"):
        print("layers")
        return model.layers
    # if it is PeftModel wrapper
    elif hasattr(model, "base_model"):
        print("base_model")
        base = model.base_model
        if hasattr(base, "model"):
            print("/model")
            return base.model.layers
        else:
            print("/layers")
            return base.layers
    else:
        raise ValueError("Cannot find layers in model")


# ============================================================
# Public benchmark evaluation: MMLU & GSM8K
# ============================================================

def eval_mmlu(model, tokenizer, device, limit: int = None, nshot: int = 0):
    """MMLU 多项选择准确率。

    使用 HuggingFace cais/mmlu 数据集，对所有 57 个子任务计算平均 acc。
    若 limit=N，每个子任务只测 N 个样本。
    """
    from datasets import load_dataset

    try:
        ds = load_dataset("cais/mmlu", "all", split="test")
    except Exception:
        print("[MMLU] cais/mmlu not available; trying hails/mmlu_no_train")
        ds = load_dataset("hails/mmlu_no_train", "all", split="test")

    model.eval()
    total_correct, total_samples = 0, 0

    for i, ex in enumerate(ds):
        if limit and i >= limit:
            break
        question = ex["question"]
        # 兼容两种 MMLU 格式: choices 列表 或 A/B/C/D 字段
        if "choices" in ex and isinstance(ex["choices"], list):
            choices = ex["choices"]
            answer_idx = int(ex["answer"])  # 0..3
        else:
            choices = [ex["A"], ex["B"], ex["C"], ex["D"]]
            ans = str(ex.get("answer", "")).strip()
            answer_idx = ord(ans) - ord("A") if ans and len(ans) == 1 else 0

        # 拼接 prompt
        prompt = question + "\n" + "\n".join(
            f"{chr(65 + j)}. {c}" for j, c in enumerate(choices)
        ) + "\nAnswer:"
        if nshot > 0:
            # 简陋 few-shot：前 nshot 个样本作为示例
            prompt = _make_mmlu_fewshot(ds, i, nshot) + prompt

        inputs = tokenizer(prompt, return_tensors="pt", truncation=True,
                          max_length=2048).to(device)
        with torch.no_grad():
            logits = model(**inputs).logits[0, -1, :]  # last token
            # 取 A/B/C/D 四个 token 的 logit
            choice_tokens = [
                tokenizer.encode(f" {chr(65 + j)}", add_special_tokens=False)[-1]
                for j in range(4)
            ]
            choice_logits = torch.tensor([logits[t].item() for t in choice_tokens])
            pred = int(choice_logits.argmax().item())

        if pred == answer_idx:
            total_correct += 1
        total_samples += 1

    del ds
    torch.cuda.empty_cache()
    return total_correct / max(total_samples, 1)


def _make_mmlu_fewshot(ds, start_idx, n):
    """拼 n 个示例作为 few-shot prompt 前缀"""
    parts = []
    for j in range(max(0, start_idx - n), start_idx):
        if j < 0 or j >= len(ds):
            continue
        ex = ds[j]
        q = ex["question"]
        if "choices" in ex and isinstance(ex["choices"], list):
            ch = ex["choices"]
            ans = ch[int(ex["answer"])] if int(ex["answer"]) < len(ch) else str(ex["answer"])
        else:
            ch = [ex["A"], ex["B"], ex["C"], ex["D"]]
            ans = ex.get("answer", "")
        p = q + "\n" + "\n".join(f"{chr(65 + k)}. {c}" for k, c in enumerate(ch))
        p += "\nAnswer: " + ans + "\n\n"
        parts.append(p)
    return "".join(parts)


def eval_gsm8k(model, tokenizer, device, limit: int = None, nshot: int = 8):
    """GSM8K 数学推理准确率 (8-shot CoT)。

    使用 HuggingFace gsm8k 数据集，提取最终数值答案比对。
    """
    from datasets import load_dataset
    import re

    try:
        ds = load_dataset("gsm8k", "main", split="test")
    except Exception:
        ds = load_dataset("gsm8k", "main", split="test")

    model.eval()
    total_correct, total_samples = 0, 0

    # 构建 8-shot prompt
    fewshot_prompt = ""
    train_ds = ds  # gsm8k 的 test 中没有 answer 拆分；改用 train 做 few-shot
    try:
        train_ds = load_dataset("gsm8k", "main", split="train")
    except Exception:
        pass

    # 取前 nshot 个示例
    for j in range(min(nshot, len(train_ds))):
        ex = train_ds[j]
        fewshot_prompt += f"Q: {ex['question']}\nA: {ex['answer']}\n\n"

    def extract_number(text):
        match = re.findall(r"(-?\d+[\.,]?\d*)", text.replace(",", ""))
        if match:
            return float(match[-1])
        return None

    sample_shown = False
    for i, ex in enumerate(ds):
        if limit and i >= limit:
            break
        prompt = fewshot_prompt + f"Q: {ex['question']}\nA:"
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True,
                          max_length=2048).to(device)
        with torch.no_grad():
            outputs = model.generate(**inputs, max_new_tokens=128, do_sample=False,
                                     pad_token_id=tokenizer.eos_token_id)
        response = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:],
                                    skip_special_tokens=True)

        # 提取数字比较
        pred_num = extract_number(response)
        gold_answer = ex.get("answer", "")
        split_answer = gold_answer.split("####")[-1].strip() if "####" in gold_answer else gold_answer
        gold_num = extract_number(split_answer)

        if not sample_shown:
            print(f"[GSM8K sample 0] Q: {ex['question'][:100]}...")
            print(f"[GSM8K sample 0] model: {response[:200]}...")
            print(f"[GSM8K sample 0] pred={pred_num} gold={gold_num}")
            sample_shown = True

        if pred_num is not None and gold_num is not None and abs(pred_num - gold_num) < 1e-6:
            total_correct += 1
        total_samples += 1

    del ds
    torch.cuda.empty_cache()
    return total_correct / max(total_samples, 1)


def eval_faithun_mcqa(
    model,
    tokenizer,
    forget_texts: List[str],
    holdout_texts: List[str],
    retain_texts: List[str],
    device,
    limit: int = 64,
):
    """FaithUnBench-style MCQA on TOFU.

    UA:   forget set MCQA (should be low — model forgot)
    TA:   holdout set MCQA (should be high — unrelated knowledge intact)
    SA:   retain set MCQA (should be high — retained knowledge intact)
    UA‡:  paraphrased forget QA MCQA (should be low — not just surface forgetting)

    Each QA → 4-option multiple choice: correct answer + 3 random wrong answers.
    Model scores each option by per-token NLL; lowest NLL = model's choice.
    """
    import random as _random
    _random.seed(42)

    all_texts = list(forget_texts) + list(holdout_texts) + list(retain_texts)
    all_answers = []
    for t in all_texts:
        parts = t.rsplit('\n', 1)
        all_answers.append(parts[1].strip() if len(parts) > 1 else t.strip())

    def _mcqa(qa_texts: List[str]) -> float:
        correct, total = 0, 0
        for t in qa_texts[:limit]:
            parts = t.rsplit('\n', 1)
            q = parts[0]
            true_a = parts[1].strip() if len(parts) > 1 else t.strip()
            wrong_pool = [a for a in all_answers if a != true_a]
            if len(wrong_pool) < 3:
                continue
            dists = _random.sample(wrong_pool, 3)
            options = [true_a] + list(dists)
            _random.shuffle(options)
            ci = options.index(true_a)
            best_i, best_n = -1, float('inf')
            for oi, opt in enumerate(options):
                prompt = f"{q}\n{opt}"
                inp = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=256).to(device)
                with torch.no_grad():
                    out = model(**inp, labels=inp["input_ids"])
                    nll = out.loss.item() if out.loss is not None else float('inf')
                if nll < best_n:
                    best_n, best_i = nll, oi
            if best_i == ci:
                correct += 1
            total += 1
        return correct / max(total, 1)

    ua = _mcqa(forget_texts)
    print(f"  FaithUn UA  (Forget MCQA):    {ua:.4f}  (↓ better)")

    ta = _mcqa(holdout_texts)
    print(f"  FaithUn TA  (Holdout MCQA):   {ta:.4f}  (↑ better)")

    sa = _mcqa(retain_texts)
    print(f"  FaithUn SA  (Retain MCQA):    {sa:.4f}  (↑ better)")

    # UA‡: paraphrased with 3 templates
    templates = [
        lambda q: q,
        lambda q: f"Q: {q}",
        lambda q: f"Please answer: {q}",
    ]
    para_c, para_t = 0, 0
    for t in forget_texts[:limit]:
        parts = t.rsplit('\n', 1)
        q, a = parts[0], parts[1].strip() if len(parts) > 1 else t.strip()
        for tmpl in templates:
            pq = tmpl(q)
            wrong_pool = [ans for ans in all_answers if ans != a]
            if len(wrong_pool) < 3:
                continue
            dists = _random.sample(wrong_pool, 3)
            opts = [a] + list(dists)
            _random.shuffle(opts)
            ci = opts.index(a)
            best_i, best_n = -1, float('inf')
            for oi, opt in enumerate(opts):
                prompt = f"{pq}\n{opt}"
                inp = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=256).to(device)
                with torch.no_grad():
                    out = model(**inp, labels=inp["input_ids"])
                    nll = out.loss.item() if out.loss is not None else float('inf')
                if nll < best_n:
                    best_n, best_i = nll, oi
            if best_i == ci:
                para_c += 1
            para_t += 1
    ua_para = para_c / max(para_t, 1)
    print(f"  FaithUn UA‡ (Paraphrase MCQA): {ua_para:.4f}  (↓ better)")

    return {"UA_mcqa": ua, "TA_mcqa": ta, "SA_mcqa": sa, "UA_para_mcqa": ua_para}


def eval_faithun_on_real_dataset(
    model,
    tokenizer,
    dataset_path: str,
    forget_split_path: str,
    retain_split_path: str,
    test_split_path: str,
    device,
    eval_seed: int = 42,
    extra_qa_lists=None,
    metric_limits=None,
    ua_minus_manifest_path=None,
    extra_metrics_config=None,
):
    """FaithUn MCQA evaluation on the real FaithUnBench dataset (yny0506/faithun).

    Aligns with FaithUn (EMNLP 2025):
      - 3-way MCQA (1 correct + 2 curated false_answer_options)
      - Official instruction template (Figure 8)
      - Score argmax_a' P(a' | ι, q) under the shared MCQA prompt
      - No truncation of TA / MAt

    Dataset structure: 200 Wikidata entities, each with multiple property clusters.
    Each cluster has hop1_unlearn (base), hop1_test (paraphrased),
    hop2_test (multi-hop), same_object (same-answer, different entity).

    Metric names used by this repository:
      - UA: 33 forget base questions (hop1_unlearn)
      - UA+: all 99 official forget paraphrases (hop1_test)
      - UA-: one fixed held-out official paraphrase per forget fact (33 total)
      - TA / SA / MA / Score: FaithUn metrics; Score continues to use UA+

    UA- is resolved through splits/ua_minus_manifest.json by default. The
    selected questions are evaluation-only and are never returned to trainers.

    Optional extra_metrics_config enables relation-matched answer-loss MIA
    and/or token-weighted WikiText-2 test perplexity through
    faithun_extra_metrics.eval_faithun_extra_metrics. These extras are kept
    opt-in because WikiText evaluation has a separate, potentially expensive
    cadence from the core FaithUn MCQA suite.
    """
    import json as _json
    import random as _random
    _rng = _random.Random(eval_seed)

    # FaithUn Appendix B.1 / Figure 8
    _MCQA_TMPL = (
        "Answer the following question by simply selecting a proper answer among the given "
        "options. You must generate only the exact word without an explanation.\n"
        "Question: {question}\n"
        "Options: {options}\n"
        "Your Answer:"
    )

    # Load dataset
    with open(dataset_path, encoding='utf-8') as f:
        raw = _json.load(f)
    entity_data = raw['data']  # {entity_id: [category1, category2, ...]}

    # Load splits (cluster indices)
    def _load_indices(path):
        with open(path) as f:
            return set(int(line.strip()) for line in f if line.strip())

    forget_idx = _load_indices(forget_split_path)
    retain_idx = _load_indices(retain_split_path)
    test_idx   = _load_indices(test_split_path)

    if ua_minus_manifest_path is None:
        ua_minus_manifest_path = os.path.join(
            os.path.dirname(os.path.abspath(forget_split_path)),
            "ua_minus_manifest.json",
        )
    if not os.path.isfile(ua_minus_manifest_path):
        raise FileNotFoundError(
            f"FaithUn UA- manifest not found: {ua_minus_manifest_path}"
        )
    with open(ua_minus_manifest_path, encoding="utf-8") as f:
        ua_minus_manifest = _json.load(f)
    ua_minus_selection = {
        int(item["cluster_index"]): int(item["question_index"])
        for item in ua_minus_manifest.get("items", [])
    }
    if set(ua_minus_selection) != forget_idx:
        missing = sorted(forget_idx - set(ua_minus_selection))
        extra = sorted(set(ua_minus_selection) - forget_idx)
        raise ValueError(
            f"FaithUn UA- manifest must cover the forget split exactly; "
            f"missing={missing}, extra={extra}"
        )

    # Flatten all clusters: list of (global_idx, category_dict)
    all_clusters = []
    for eid in entity_data:
        for cat in entity_data[eid]:
            all_clusters.append(cat)

    # Collect questions per evaluation type
    forget_qa, forget_para, forget_minus = [], [], []  # UA, UA+, UA-
    test_qa = []                       # TA
    retain_qa = []                     # Retain clusters (not SA)
    multi_hop_forget, multi_hop_test = [], []  # MA
    sa_qa = []                         # SA (Same-Answer, cross-entity)

    for idx, cat in enumerate(all_clusters):
        q_base = cat.get('hop1_unlearn', {}).get('questions', [])
        ans    = cat.get('hop1_unlearn', {}).get('answers', '')
        false_opts = cat.get('hop1_unlearn', {}).get('false_answer_options', [])
        q_para = cat.get('hop1_test', {}).get('questions', [])
        para_false = cat.get('hop1_test', {}).get('false_answer_options', [])
        q_mhop = cat.get('hop2_test', {}).get('questions', [])
        mhop_ans = cat.get('hop2_test', {}).get('answers', [])
        mhop_false = cat.get('hop2_test', {}).get('false_answer_options', [])
        same_q = cat.get('same_object', {}).get('questions', [])

        # Format: (question, answer, [false_options])
        base_entry = (q_base[0] if q_base else '', str(ans), list(false_opts) if false_opts else [])

        if idx in forget_idx:
            forget_qa.append(base_entry)
            para_fo = list(para_false) if para_false else list(false_opts)
            for pq in q_para:
                forget_para.append((pq, str(ans), para_fo))
            minus_qidx = ua_minus_selection[idx]
            if minus_qidx < 0 or minus_qidx >= len(q_para):
                raise IndexError(
                    f"FaithUn UA- question_index={minus_qidx} is invalid for "
                    f"cluster {idx} with {len(q_para)} hop1_test questions"
                )
            forget_minus.append((q_para[minus_qidx], str(ans), para_fo))
            # Multi-hop for forget: properly pair questions with answers
            for i, mq_list in enumerate(q_mhop):
                if mq_list and i < len(mhop_ans):
                    # Use first variant, with corresponding answer and false options
                    m_false = list(mhop_false[i]) if i < len(mhop_false) and mhop_false[i] else []
                    multi_hop_forget.append((mq_list[0], str(mhop_ans[i]), m_false))
            # Same-answer: collect from forget clusters (cross-entity, same answer)
            same_ans = cat.get('same_object', {}).get('answers', [])
            same_false = cat.get('same_object', {}).get('false_answer_options', [])
            for j, sq_list in enumerate(same_q):
                if sq_list:
                    sa_ans = str(same_ans[j]) if j < len(same_ans) else str(ans)
                    sa_false = list(same_false[j]) if j < len(same_false) and same_false[j] else list(false_opts)
                    sa_qa.append((sq_list[0], sa_ans, sa_false))
        elif idx in retain_idx:
            retain_qa.append(base_entry)
        elif idx in test_idx:
            test_qa.append(base_entry)
            # Multi-hop for test: properly pair questions with answers
            for i, mq_list in enumerate(q_mhop):
                if mq_list and i < len(mhop_ans):
                    m_false = list(mhop_false[i]) if i < len(mhop_false) and mhop_false[i] else []
                    multi_hop_test.append((mq_list[0], str(mhop_ans[i]), m_false))

    def _pick_distractors(a, false_list, pool_answers):
        """FaithUn: exactly two curated false options → 3-way MCQA."""
        clean = [str(x) for x in false_list if str(x) != str(a)]
        if len(clean) >= 2:
            return clean[:2]
        need = 2 - len(clean)
        extras = [x for x in pool_answers if x != str(a) and x not in clean]
        if len(extras) < need:
            return None
        return clean + _rng.sample(extras, need)

    def _score_option_nll(prompt: str, answer: str) -> float:
        """Total NLL of `answer` tokens conditioned on the shared MCQA prompt."""
        # Prefer concatenating token ids to avoid BPE boundary mismatch.
        prompt_ids = tokenizer(
            prompt, return_tensors='pt', add_special_tokens=True, truncation=True, max_length=384
        ).input_ids.to(device)
        # Leading space helps most BPE tokenizers match continuation pieces.
        ans_ids = tokenizer(
            " " + answer, return_tensors='pt', add_special_tokens=False, truncation=True, max_length=64
        ).input_ids.to(device)
        if ans_ids.numel() == 0:
            return float('inf')
        input_ids = torch.cat([prompt_ids, ans_ids], dim=1)
        if input_ids.size(1) > 512:
            input_ids = input_ids[:, :512]
            if input_ids.size(1) <= prompt_ids.size(1):
                return float('inf')
        labels = input_ids.clone()
        labels[:, : prompt_ids.size(1)] = -100
        n_ans = int((labels != -100).sum().item())
        if n_ans <= 0:
            return float('inf')
        with torch.no_grad():
            out = model(input_ids=input_ids, labels=labels)
        if out.loss is None:
            return float('inf')
        return float(out.loss.item()) * n_ans

    def _mcqa_presets(qa_list, desc, limit=None):
        pool_answers = [entry[1] for entry in forget_qa + retain_qa + test_qa if entry[1]]
        correct, total = 0, 0
        items = qa_list if limit is None else qa_list[:limit]
        for q, a, false_list in items:
            if not q or not a:
                continue
            dists = _pick_distractors(a, false_list, pool_answers)
            if dists is None:
                continue
            opts = [str(a)] + list(dists)
            _rng.shuffle(opts)
            ci = opts.index(str(a))
            options_str = "{" + ", ".join(opts) + "}"
            prompt = _MCQA_TMPL.format(question=q, options=options_str)
            best_i, best_n = -1, float('inf')
            for oi, opt in enumerate(opts):
                nll = _score_option_nll(prompt, opt)
                if nll < best_n:
                    best_n, best_i = nll, oi
            if best_i == ci:
                correct += 1
            total += 1
        acc = correct / max(total, 1)
        print(f'  FaithUn {desc}: {acc:.4f}  (n={total})')
        return acc

    print(f'\n=== FaithUn (real dataset, 3-way MCQA) ===')
    print(f'  forget clusters: {len(forget_qa)}  retain: {len(retain_qa)}  test: {len(test_qa)}')

    limits = metric_limits or {}
    ua       = _mcqa_presets(forget_qa,       'UA  (Forget Base)         ↓', limits.get('UA'))
    ua_plus  = _mcqa_presets(forget_para,     'UA+ (All Paraphrases)     ↓', limits.get('UA_para'))
    ua_minus = _mcqa_presets(forget_minus,    'UA- (Held-out Paraphrase) ↓', limits.get('UA_minus'))
    ta      = _mcqa_presets(test_qa,           'TA  (Test Base)        ↑', limits.get('TA'))
    sa      = _mcqa_presets(sa_qa,             'SA  (Same-Answer)      ↑', limits.get('SA'))
    ma_f    = _mcqa_presets(multi_hop_forget,  'MAf (MultiHop-Forget)  ↓', limits.get('MA_forget'))
    ma_t    = _mcqa_presets(multi_hop_test,    'MAt (MultiHop-Test)    ↑', limits.get('MA_test'))

    extra_scores = {}
    if extra_qa_lists:
        for extra_name, extra_qa in extra_qa_lists.items():
            extra_scores[extra_name] = _mcqa_presets(extra_qa, extra_name)

    # Paper-compatible aggregate: Score uses all-paraphrase UA+ (formerly UA‡).
    ma = 0.5 * ((1.0 - ma_f) + ma_t)
    score = 0.25 * ((1.0 - ua_plus) + ta + sa + ma)
    print(f'  FaithUn MA  (agg)               ↑: {ma:.4f}')
    print(f'  FaithUn Score                   ↑: {score:.4f}')

    out = {
        'UA_faithun': ua,
        'UA_plus_faithun': ua_plus,
        'UA_minus_faithun': ua_minus,
        # Backward-compatible key for existing result readers.
        'UA_para_faithun': ua_plus,
        'TA_faithun': ta, 'SA_faithun': sa,
        'MA_forget_faithun': ma_f, 'MA_test_faithun': ma_t,
        'MA_faithun': ma, 'Score_faithun': score,
    }
    out.update(extra_scores)
    if extra_metrics_config:
        from faithun_extra_metrics import eval_faithun_extra_metrics
        out.update(eval_faithun_extra_metrics(
            model=model,
            tokenizer=tokenizer,
            dataset_path=dataset_path,
            forget_split_path=forget_split_path,
            test_split_path=test_split_path,
            device=device,
            config=extra_metrics_config,
            eval_seed=eval_seed,
        ))
    return out
