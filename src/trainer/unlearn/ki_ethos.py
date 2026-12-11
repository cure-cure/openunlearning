"""Faithful Ethos runtime adapters for OpenUnlearning/TOFU."""

import random
import torch
from torch.utils.data import Dataset, Sampler


def build_ethos_answer_batch(tokenizer, questions, answers, device, max_length=256):
    """Reproduce Ethos _klue_build_answer_batch."""
    if len(questions) != len(answers) or not questions:
        raise ValueError("questions and answers must have equal non-zero length")
    ids_list, labels_list, attention_list = [], [], []
    for question, answer in zip(questions, answers):
        prompt = question + "\n" if question else ""
        ids = tokenizer(
            prompt + answer, truncation=True, max_length=int(max_length),
            add_special_tokens=True,
        )["input_ids"]
        if not ids:
            raise ValueError("Ethos tokenization produced an empty sequence")
        prompt_length = 0
        if prompt:
            prompt_length = min(
                len(tokenizer(prompt, add_special_tokens=True)["input_ids"]), len(ids)
            )
        ids_list.append(ids)
        labels_list.append(([-100] * prompt_length + ids[prompt_length:])[:len(ids)])
        attention_list.append([1] * len(ids))
    batch_length = max(map(len, ids_list))
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id
    if pad_id is None:
        raise ValueError("Tokenizer must define pad_token_id or eos_token_id")
    padded_ids, padded_labels, padded_attention = [], [], []
    for ids, labels, attention in zip(ids_list, labels_list, attention_list):
        count = batch_length - len(ids)
        padded_ids.append(ids + [pad_id] * count)
        padded_labels.append(labels + [-100] * count)
        padded_attention.append(attention + [0] * count)
    return {
        "input_ids": torch.tensor(padded_ids, dtype=torch.long, device=device),
        "labels": torch.tensor(padded_labels, dtype=torch.long, device=device),
        "attention_mask": torch.tensor(padded_attention, dtype=torch.long, device=device),
    }


def tokenize_ethos_pair(tokenizer, question, answer, max_length=256):
    batch = build_ethos_answer_batch(
        tokenizer, [question], [answer], torch.device("cpu"), max_length
    )
    return {key: value[0] for key, value in batch.items()}


def normalized_contains_memorized_answer(generated_text, answer):
    answer_norm = " ".join(answer.strip().lower().split())
    generated_norm = " ".join(generated_text.strip().lower().split())
    if not answer_norm:
        return False
    prefix = answer_norm[:min(32, len(answer_norm))]
    return (prefix and prefix in generated_norm) or (
        generated_norm
        and any(word in answer_norm for word in generated_norm.split() if len(word) > 2)
    )


@torch.no_grad()
def is_ethos_memorized(model, tokenizer, question, answer, max_length=256):
    """Reproduce Ethos greedy open-QA active-sample test."""
    was_training = model.training
    model.eval()
    try:
        if not " ".join(answer.strip().lower().split()):
            return False
        prompt = question + "\n" if question else ""
        if not question:
            words = answer.split()
            if len(words) < 4:
                return True
            cut = max(1, len(words) // 3)
            prompt, answer = " ".join(words[:cut]), " ".join(words[cut:])
        device = next(model.parameters()).device
        inputs = tokenizer(
            prompt, return_tensors="pt", truncation=True,
            max_length=int(max_length),
        ).to(device)
        answer_length = len(tokenizer(answer, add_special_tokens=False)["input_ids"])
        output = model.generate(
            **inputs, max_new_tokens=min(64, max(8, answer_length + 8)),
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        )
        generated_ids = output[0][inputs["input_ids"].shape[1]:]
        generated = tokenizer.decode(generated_ids, skip_special_tokens=True)
        return normalized_contains_memorized_answer(generated, answer)
    finally:
        model.train(was_training)


class EthosKLUEDataset(Dataset):
    """Epoch-aware active-forget and cyclic-retain pairing."""

    def __init__(self, forget, retain, tokenizer, max_length=256):
        self.forget, self.retain, self.tokenizer = forget, retain, tokenizer
        self.max_length, self.epoch = int(max_length), 0
        self.active_indices = list(range(len(forget)))
        if not self.active_indices or len(retain) == 0:
            raise ValueError("KLUE requires non-empty forget and retain datasets")

    def set_epoch(self, epoch, active_indices):
        indices = [int(index) for index in active_indices]
        if not indices or len(set(indices)) != len(indices):
            raise ValueError("active_indices must be non-empty and unique")
        if min(indices) < 0 or max(indices) >= len(self.forget):
            raise IndexError("active forget index is out of range")
        self.epoch, self.active_indices = int(epoch), indices

    def __len__(self):
        return len(self.active_indices)

    def __getitem__(self, key):
        if not isinstance(key, tuple) or len(key) != 2:
            raise TypeError("EthosKLUEDataset expects (forget_index, position)")
        forget_index, position = map(int, key)
        forget = self.forget.get_audit_record(forget_index)
        retain = self.retain.data[position % len(self.retain)]
        return {
            "forget": tokenize_ethos_pair(
                self.tokenizer, forget.original_query, forget.original_answer,
                self.max_length,
            ),
            "retain": tokenize_ethos_pair(
                self.tokenizer, retain[self.retain.question_key],
                retain[self.retain.answer_key], self.max_length,
            ),
        }


class EthosKLUERandomSampler(Sampler):
    """Ethos order: shuffle active forget; cycle retain by training position."""

    def __init__(self, dataset, seed=42):
        self.dataset, self.seed = dataset, int(seed)

    def __len__(self):
        return len(self.dataset)

    def __iter__(self):
        indices = list(self.dataset.active_indices)
        random.Random(self.seed + self.dataset.epoch).shuffle(indices)
        return iter((index, position) for position, index in enumerate(indices))
