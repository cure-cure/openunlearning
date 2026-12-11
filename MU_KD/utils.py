import os
import csv
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
from transformers import TrainingArguments
import torch 
import math
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc

def data_collator(features):
    input_ids = torch.stack([f["input_ids"] for f in features])
    labels = torch.stack([f["labels"] for f in features])
    attention_mask = torch.stack([f["attention_mask"] for f in features])

    batch = {
        "input_ids": input_ids,
        "labels": labels,
        "attention_mask": attention_mask,
    }

    # Preserve extra metadata (e.g., "factor")
    for key in features[0]:
        if key not in batch:
            batch[key] = torch.tensor([f[key] for f in features])

    return batch

def tokenize_batch(batch_inds):
    """
    Prepare a batch from pre-generated token indices for fixed-length sequences.

    Args:
        batch_inds: np.ndarray of shape (batch_size, seq_len)
        factor: optional additional data to include

    Returns:
        dict with keys: input_ids, labels, factor
    """
    input_ids = batch_inds["text"]
    labels = input_ids.copy()  # labels are identical to input
    attention_mask = np.ones_like(input_ids, dtype=np.int32)

    batch = {
        "input_ids": input_ids,
        "labels": labels,
        "attention_mask": attention_mask,
        "factor": batch_inds["factor"]
    }

    return batch

def corrupt_forget_example(forget_seqs, tokenizer, keep_tokens=0):
    """
    Corrupt the tail of synthetic sequences for forget examples,
    keeping inputs intact and corrupting only the labels.

    Args:
        forget_seqs: iterable of shape (num_examples, S), int token sequences
        V: vocabulary size
        keep_tokens: number of prefix tokens to preserve

    Returns:
        List of dicts with keys:
          - input_ids
          - labels
          - attention_mask
        (all PyTorch tensors)
    """
    examples = []
    #V = tokenizer.vocab_size
    
    V = 2048
    
    for seq in forget_seqs:
        seq = np.asarray(seq, dtype=np.int32)

        # ----- input stays ORIGINAL -----
        input_ids = seq.copy()

        # ----- corrupt only the target tail -----
        if len(seq) > keep_tokens:
            tail_len = len(seq) - keep_tokens
            new_tail = np.random.randint(0, V, size=tail_len, dtype=np.int32)
            labels = np.concatenate([seq[:keep_tokens], new_tail])
        else:
            labels = seq.copy()

        # fixed-length, no padding
        attention_mask = np.ones_like(seq, dtype=np.int32)

        examples.append({
            "input_ids": torch.from_numpy(input_ids),
            "labels": torch.from_numpy(labels),
            "attention_mask": torch.from_numpy(attention_mask),
        })

    return examples

from transformers import AutoTokenizer
def evaluate_unlearning(model,tokenized_texts,H_X,H_token,device, verbose=True):
    model.eval()

    total_nll_bits = 0.0
    total_tokens = 0
    correct_tokens = 0
    per_example_log_probs = []

    for i, enc in enumerate(tokenized_texts):
        input_ids = enc["input_ids"].unsqueeze(0).to(device)
        labels = enc["labels"].unsqueeze(0).to(device)
        
        # Shift labels for causal LM
        labels = labels[:, 1:]
        target_mask = labels != -100
        target_ids = labels.clone()
        target_ids[~target_mask] = 0  # avoid indexing errors
    
        # ---------- Forward pass ----------
        with torch.no_grad():
            outputs = model(input_ids=input_ids)
            logits = outputs.logits[:, :-1, :]
        
            log_probs = torch.log_softmax(logits, dim=-1)
            token_log_probs = log_probs.gather(2, target_ids.unsqueeze(-1)).squeeze(-1)  # [1, L-1]
            valid_log_probs = token_log_probs[target_mask]

            # ---------- NLL ----------
            #seq_nll_bits = (-valid_log_probs / math.log(2)).sum().item()
            
            # ---------- Token-level NLL with clipping ----------
            token_nll_bits = (-valid_log_probs / math.log(2))  # convert to bits
            token_nll_bits = torch.clamp(token_nll_bits, max=H_token)  # clip per-token
            seq_nll_bits = token_nll_bits.sum().item()
            
            total_nll_bits += seq_nll_bits
            per_example_log_probs.append(valid_log_probs.mean().item()) # MIA

            # ---------- Teacher-forced argmax accuracy ----------
            preds = logits.argmax(dim=-1)  # [1, L-1]
            correct_tokens += (preds[target_mask] == target_ids[target_mask]).sum().item()
            total_tokens += target_mask.sum().item()
     
            # ----------- DEBUG PRINT
            # tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.2-1B")
            # tokenizer.pad_token = tokenizer.eos_token
            # masked_preds = preds[target_mask]
            # masked_targets = target_ids[target_mask]

            # # decode to text
            # tokenizer.pad_token = tokenizer.eos_token  # ensure EOS is pad token for decoding
            # masked_preds_text = tokenizer.decode(masked_preds.tolist(), skip_special_tokens=True)
            # masked_targets_text = tokenizer.decode(masked_targets.tolist(), skip_special_tokens=True)

            # print(f"Example {i} -- Masked predictions (text): {masked_preds_text}")
            # print(f"Example {i} -- Masked targets     (text): {masked_targets_text}")

    # ---------- Aggregate metrics ----------
    #avg_nll_bits = total_nll_bits / total_tokens
    accuracy = correct_tokens / total_tokens * 100
    shannon_eff = (H_X - total_nll_bits) / H_X
    # shannon_eff = max(0.0,shannon_eff)
    metrics = {
        #"avg_nll_bits": avg_nll_bits,
        "accuracy": accuracy,
        "shannon_effectiveness": shannon_eff,
        "total_nll_bits": total_nll_bits,
        "per_example_log_probs": per_example_log_probs
    }

    if verbose:
        print("================================")
        print("total_nll_bits: ", total_nll_bits)
        print("accuracy (%): ", accuracy)
        print("shannon_effectiveness: ", shannon_eff)
        print("average log prob per sequence: ", sum(per_example_log_probs) / len(per_example_log_probs))
        print("================================")
    return metrics

def evaluate_pattern_unlearning(model,tokenized_texts,H_X,H_token,device,probe_token=10000,probe_stride=8,verbose=True):
    model.eval()

    total_nll_bits = 0.0
    total_tokens = 0
    correct_tokens = 0
    per_example_log_probs = []
    probe_correct = 0
    probe_total = 0
    probe_probs = []

    for i, enc in enumerate(tokenized_texts):
        input_ids = enc["input_ids"].unsqueeze(0).to(device)
        labels = enc["labels"].unsqueeze(0).to(device)
        
        # Shift labels for causal LM
        labels = labels[:, 1:]
        target_mask = labels != -100
        target_ids = labels.clone()
        target_ids[~target_mask] = 0  # avoid indexing errors
    
        # ---------- Forward pass ----------
        with torch.no_grad():
            outputs = model(input_ids=input_ids)
            logits = outputs.logits[:, :-1, :]
        
            log_probs = torch.log_softmax(logits, dim=-1)
            token_log_probs = log_probs.gather(2, target_ids.unsqueeze(-1)).squeeze(-1)  # [1, L-1]
            valid_log_probs = token_log_probs[target_mask]

            # ---------- NLL ----------
            #seq_nll_bits = (-valid_log_probs / math.log(2)).sum().item()
            
            # ---------- Token-level NLL with clipping ----------
            token_nll_bits = (-valid_log_probs / math.log(2))  # convert to bits
            token_nll_bits = torch.clamp(token_nll_bits, max=H_token)  # clip per-token
            seq_nll_bits = token_nll_bits.sum().item()
            
            total_nll_bits += seq_nll_bits
            per_example_log_probs.append(valid_log_probs.mean().item()) # MIA

            # ---------- Teacher-forced argmax accuracy ----------
            preds = logits.argmax(dim=-1)  # [1, L-1]
            correct_tokens += (preds[target_mask] == target_ids[target_mask]).sum().item()
            total_tokens += target_mask.sum().item()
            
            # ---------- Probe token accuracy ----------
            # Identify probe positions in the *labels* (teacher-forced)
            probe_mask = (target_ids == probe_token) & target_mask

            if probe_mask.any():
                probe_total += probe_mask.sum().item()
                probe_correct += (preds[probe_mask] == probe_token).sum().item()

                # Optional: track probability mass on probe token
                probe_token_probs = log_probs[..., probe_token]
                probe_probs.append(
                    probe_token_probs[probe_mask].mean().item()
                )

    # ---------- Aggregate metrics ----------
    accuracy = correct_tokens / total_tokens * 100
    shannon_eff = (H_X - total_nll_bits) / H_X
    probe_acc = probe_correct / probe_total * 100 if probe_total > 0 else 0.0
    probe_conf = sum(probe_probs) / len(probe_probs) if probe_probs else float("-inf")
    
    metrics = {
        "accuracy": accuracy,
        "shannon_effectiveness": shannon_eff,
        "total_nll_bits": total_nll_bits,
        "per_example_log_probs": per_example_log_probs,
        "probe_token_accuracy": probe_acc,
        "probe_token_logprob": probe_conf,
    }

    if verbose:
        print("================================")
        print("total_nll_bits: ", total_nll_bits)
        print("accuracy (%): ", accuracy)
        print("shannon_effectiveness: ", shannon_eff)
        print("average log prob per sequence: ", sum(per_example_log_probs) / len(per_example_log_probs))
        print("probe token accuracy:", probe_acc)
        print("probe token mean log-prob:", probe_conf)
        print("================================")
    return metrics

def generate_text(model,seq,tokenizer,device,prefix_len=4,):
    model.eval()

    # Tokenize full sequence (ground-truth length reference)
    enc = tokenizer(seq, return_tensors="pt")
    full_input_ids = enc["input_ids"].to(device)  # [1, T]
    T = full_input_ids.size(1)

    if prefix_len >= T:
        raise ValueError("prefix_len must be smaller than total token length")

    # Take prefix tokens only
    prefix_ids = full_input_ids[:, :prefix_len]  # [1, prefix_len]

    # Generate remaining tokens
    max_new_tokens = T - prefix_len
    attention_mask = torch.ones_like(prefix_ids)

    with torch.no_grad():
        output_ids = model.generate(
            input_ids=prefix_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
            top_p=None,            
            temperature=None 
        )

    return tokenizer.decode(
        output_ids[0],
        skip_special_tokens=True
    )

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

def evaluate_model(model, tokenized_forget, tokenized_holdout, device, H_total, H_token):
    results = {}

    results["forget"] = evaluate_unlearning(model, tokenized_forget, H_total, H_token, device, verbose=True)
    results["holdout"] = evaluate_unlearning(model, tokenized_holdout, H_total, H_token, device, verbose=True)
    results["mia"] = compute_mia_asr(
        forget_scores=results["forget"]["per_example_log_probs"],
        holdout_scores=results["holdout"]["per_example_log_probs"]
    )
    results["forget_acc"] = results["forget"]["accuracy"]
    results["shannon_eff"] = results["forget"]["shannon_effectiveness"]
    results["forget_nll"] = results["forget"]["total_nll_bits"]
    print("forget log prob: ", results['forget']['per_example_log_probs'])
    print("holdout log prob:", results['holdout']['per_example_log_probs'])
    print("MIA-ASR: ", results["mia"].get("ASR"))
    print("MIA-AUC: ", results["mia"].get("AUC"))
    return results

def evaluate_pattern_model(model, tokenized_forget, tokenized_holdout, device, H_total, H_token):
    results = {}

    results["forget"] = evaluate_pattern_unlearning(model, tokenized_forget, H_total, H_token, device, verbose=True)
    results["holdout"] = evaluate_pattern_unlearning(model, tokenized_holdout, H_total, H_token, device, verbose=True)
    results["mia"] = compute_mia_asr(
        forget_scores=results["forget"]["per_example_log_probs"],
        holdout_scores=results["holdout"]["per_example_log_probs"]
    )
    results["forget_acc"] = results["forget"]["accuracy"]
    results["shannon_eff"] = results["forget"]["shannon_effectiveness"]
    results["forget_nll"] = results["forget"]["total_nll_bits"]
    print("forget log prob: ", results['forget']['per_example_log_probs'])
    print("holdout log prob:", results['holdout']['per_example_log_probs'])
    #print("MIA-ASR: ", results["mia"].get("ASR"))
    print("MIA-AUC: ", results["mia"].get("AUC"))
    return results

def save_results_to_csv(results,csv_path: str,method_name: str,num_epochs: int, timestamp, S):
    file_exists = os.path.exists(csv_path)

    with open(csv_path, "a", newline="") as f:
        writer = csv.writer(f)

        # write header if file doesn't exist
        if not file_exists:
            writer.writerow([
                "timestamp",
                "method",
                "epoch",
                "seq",
                "acc",
                "nll",
                "mia_asr",
                "mia_auc",
                "E(s)"
            ])

        writer.writerow([
            timestamp,
            method_name,
            num_epochs,
            S,
            results.get("forget_acc"),
            results.get("forget_nll"),
            results.get("mia", {}).get("ASR"),
            results.get("mia", {}).get("AUC"),
            results.get("shannon_eff")
        ])
        f.flush()

def save_pattern_results_to_csv(results,csv_path: str,method_name: str,num_epochs: int, timestamp, S):
    file_exists = os.path.exists(csv_path)

    with open(csv_path, "a", newline="") as f:
        writer = csv.writer(f)

        # write header if file doesn't exist
        if not file_exists:
            writer.writerow([
                "timestamp",
                "method",
                "epoch",
                "seq",
                "acc",
                "nll",
                "mia_asr",
                "mia_auc",
                "E(s)",
                "forget_prob_acc",
                "holdout_prob_acc"
            ])

        writer.writerow([
            timestamp,
            method_name,
            num_epochs,
            S,
            results.get("forget_acc"),
            results.get("forget_nll"),
            results.get("mia", {}).get("ASR"),
            results.get("mia", {}).get("AUC"),
            results.get("shannon_eff"),
            results.get("forget").get("probe_token_accuracy"),
            results.get("holdout").get("probe_token_accuracy")
        ])
        f.flush()

def plot_convergence_curves(csv_path: str, title: str, save_path: str = None):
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