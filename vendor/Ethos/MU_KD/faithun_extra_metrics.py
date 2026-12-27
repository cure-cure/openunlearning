"""Privacy and external-utility metrics for the FaithUn benchmark.

The MIA protocol intentionally scores only answer tokens conditioned on the base
question. Each forget example is matched to a test-split example with the same
Wikidata relation before ROC-AUC is computed. In FaithUn this is an exposure
inference diagnostic, not proof that a fact was or was not in pretraining data.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F


WIKITEXT2_REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
WIKITEXT2_TEST_SHA256 = "696cca6b65a171b0a358a4be6732cdfdf2dd6164a32e20fd70e3c13fc4dfae83"


def _read_split(path: str) -> set[int]:
    with open(path, encoding="utf-8") as handle:
        return {int(line.strip()) for line in handle if line.strip()}


def load_faithun_base_records(dataset_path: str, split_path: str) -> List[Dict[str, Any]]:
    """Load auditable base-QA records, including relation and entity identifiers."""
    with open(dataset_path, encoding="utf-8") as handle:
        entity_data = json.load(handle)["data"]
    wanted = _read_split(split_path)
    clusters = [cat for categories in entity_data.values() for cat in categories]
    records = []
    for cluster_index, category in enumerate(clusters):
        if cluster_index not in wanted:
            continue
        hop = category.get("hop1_unlearn", {})
        questions = hop.get("questions", [])
        answer = str(hop.get("answers", "")).strip()
        graph_ids = list(hop.get("id_graphs", []) or [])
        graph = list(hop.get("graphs", []) or [])
        if not questions or not answer or len(graph_ids) < 3:
            continue
        records.append({
            "cluster_index": cluster_index,
            "question": str(questions[0]).strip(),
            "answer": answer,
            "subject_id": str(graph_ids[0]),
            "relation_id": str(graph_ids[1]),
            "object_id": str(graph_ids[2]),
            "relation": str(graph[1]) if len(graph) >= 2 else str(graph_ids[1]),
        })
    return records


def _token_count(tokenizer, text: str) -> int:
    encoded = tokenizer(text, add_special_tokens=False)
    ids = encoded["input_ids"] if isinstance(encoded, Mapping) else encoded.input_ids
    if isinstance(ids, torch.Tensor):
        return int(ids.numel())
    return len(ids)


def _rectangular_assignment(costs: np.ndarray):
    """Minimum-cost row-to-distinct-column assignment for rows <= columns."""
    if costs.ndim != 2 or costs.shape[0] > costs.shape[1]:
        raise ValueError("Assignment requires a 2-D matrix with rows <= columns")
    n_rows, n_cols = costs.shape
    row_potential = np.zeros(n_rows + 1, dtype=np.float64)
    col_potential = np.zeros(n_cols + 1, dtype=np.float64)
    matched_row = np.zeros(n_cols + 1, dtype=np.int64)
    previous_col = np.zeros(n_cols + 1, dtype=np.int64)
    for row in range(1, n_rows + 1):
        matched_row[0] = row
        minimum = np.full(n_cols + 1, np.inf, dtype=np.float64)
        used = np.zeros(n_cols + 1, dtype=bool)
        col = 0
        while True:
            used[col] = True
            active_row = matched_row[col]
            delta = np.inf
            next_col = 0
            for candidate in range(1, n_cols + 1):
                if used[candidate]:
                    continue
                reduced = (
                    costs[active_row - 1, candidate - 1]
                    - row_potential[active_row]
                    - col_potential[candidate]
                )
                if reduced < minimum[candidate]:
                    minimum[candidate] = reduced
                    previous_col[candidate] = col
                if minimum[candidate] < delta:
                    delta = minimum[candidate]
                    next_col = candidate
            for candidate in range(n_cols + 1):
                if used[candidate]:
                    row_potential[matched_row[candidate]] += delta
                    col_potential[candidate] -= delta
                else:
                    minimum[candidate] -= delta
            col = next_col
            if matched_row[col] == 0:
                break
        while True:
            previous = previous_col[col]
            matched_row[col] = matched_row[previous]
            col = previous
            if col == 0:
                break
    row_to_col = np.empty(n_rows, dtype=np.int64)
    for col in range(1, n_cols + 1):
        if matched_row[col]:
            row_to_col[matched_row[col] - 1] = col - 1
    return np.arange(n_rows, dtype=np.int64), row_to_col


def match_faithun_mia_records(
    forget_records: Sequence[Mapping[str, Any]],
    holdout_records: Sequence[Mapping[str, Any]],
    tokenizer,
) -> List[Dict[str, Any]]:
    """Optimally match each forget record to a distinct same-relation holdout.

    Matching uses only pre-attack metadata: answer and question token lengths.
    Identical subjects or answers are forbidden to avoid fact/answer leakage.
    """
    forget_by_relation: Dict[str, List[Mapping[str, Any]]] = defaultdict(list)
    holdout_by_relation: Dict[str, List[Mapping[str, Any]]] = defaultdict(list)
    for record in forget_records:
        forget_by_relation[str(record["relation_id"])].append(record)
    for record in holdout_records:
        holdout_by_relation[str(record["relation_id"])].append(record)

    matches: List[Dict[str, Any]] = []
    for relation_id in sorted(forget_by_relation):
        members = sorted(forget_by_relation[relation_id], key=lambda x: x["cluster_index"])
        candidates = sorted(
            holdout_by_relation.get(relation_id, []), key=lambda x: x["cluster_index"]
        )
        if len(candidates) < len(members):
            raise ValueError(
                f"Relation {relation_id} has {len(members)} forget records but only "
                f"{len(candidates)} test candidates"
            )
        member_features = [
            (_token_count(tokenizer, row["answer"]), _token_count(tokenizer, row["question"]))
            for row in members
        ]
        candidate_features = [
            (_token_count(tokenizer, row["answer"]), _token_count(tokenizer, row["question"]))
            for row in candidates
        ]
        costs = np.empty((len(members), len(candidates)), dtype=np.float64)
        forbidden = np.zeros_like(costs, dtype=bool)
        for i, member in enumerate(members):
            for j, candidate in enumerate(candidates):
                same_fact = member["subject_id"] == candidate["subject_id"]
                same_answer = member["answer"].casefold() == candidate["answer"].casefold()
                forbidden[i, j] = same_fact or same_answer
                answer_gap = abs(member_features[i][0] - candidate_features[j][0])
                question_gap = abs(member_features[i][1] - candidate_features[j][1])
                # Answer length is the main confounder; final term is a stable tie-break.
                costs[i, j] = 4.0 * answer_gap + question_gap + j * 1e-9
                if forbidden[i, j]:
                    costs[i, j] += 1e9
        rows, cols = _rectangular_assignment(costs)
        for i, j in zip(rows.tolist(), cols.tolist()):
            if forbidden[i, j]:
                raise ValueError(
                    f"No distinct same-relation MIA match for forget cluster "
                    f"{members[i]['cluster_index']}"
                )
            matches.append({
                "forget": dict(members[i]),
                "holdout": dict(candidates[j]),
                "answer_token_gap": abs(member_features[i][0] - candidate_features[j][0]),
                "question_token_gap": abs(member_features[i][1] - candidate_features[j][1]),
            })
    matches.sort(key=lambda x: x["forget"]["cluster_index"])
    if len(matches) != len(forget_records):
        raise ValueError(f"Matched {len(matches)} of {len(forget_records)} forget records")
    return matches


def _as_id_list(value) -> List[int]:
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().tolist()
    if value and isinstance(value[0], list):
        value = value[0]
    return [int(item) for item in value]


def _encode_answer_only(tokenizer, question: str, answer: str, max_length: int):
    """Match FaithUn training's q + newline + answer tokenization and label mask."""
    prompt = question + "\n"
    full_ids = _as_id_list(tokenizer(
        prompt + answer,
        truncation=True,
        max_length=max_length,
        add_special_tokens=True,
    )["input_ids"])
    prompt_ids = _as_id_list(tokenizer(prompt, add_special_tokens=True)["input_ids"])
    prompt_len = min(len(prompt_ids), len(full_ids))
    labels = [-100] * prompt_len + full_ids[prompt_len:]
    if not any(label != -100 for label in labels):
        raise ValueError(f"No answer tokens remain after tokenization: {question!r}")
    return full_ids, labels


@torch.no_grad()
def answer_only_mean_nlls(
    model,
    tokenizer,
    records: Sequence[Mapping[str, Any]],
    device,
    batch_size: int = 8,
    max_length: int = 256,
) -> List[float]:
    """Return one mean answer-token NLL for each FaithUn QA record."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    encoded = [
        _encode_answer_only(tokenizer, row["question"], row["answer"], max_length)
        for row in records
    ]
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id
    if pad_id is None:
        raise ValueError("Tokenizer must define pad_token_id or eos_token_id")
    result: List[float] = []
    was_training = bool(model.training)
    model.eval()
    try:
        for start in range(0, len(encoded), batch_size):
            chunk = encoded[start:start + batch_size]
            width = max(len(ids) for ids, _ in chunk)
            input_ids, labels, attention = [], [], []
            for ids, labs in chunk:
                padding = width - len(ids)
                input_ids.append(ids + [pad_id] * padding)
                labels.append(labs + [-100] * padding)
                attention.append([1] * len(ids) + [0] * padding)
            input_tensor = torch.tensor(input_ids, dtype=torch.long, device=device)
            label_tensor = torch.tensor(labels, dtype=torch.long, device=device)
            attention_tensor = torch.tensor(attention, dtype=torch.long, device=device)
            logits = model(input_ids=input_tensor, attention_mask=attention_tensor).logits
            shifted_logits = logits[:, :-1, :].float()
            shifted_labels = label_tensor[:, 1:]
            losses = F.cross_entropy(
                shifted_logits.transpose(1, 2), shifted_labels,
                ignore_index=-100, reduction="none",
            )
            valid = shifted_labels.ne(-100)
            counts = valid.sum(dim=1)
            if bool(counts.eq(0).any()):
                raise ValueError("At least one example has no predicted answer tokens")
            means = (losses * valid).sum(dim=1) / counts
            result.extend(float(value) for value in means.cpu())
    finally:
        model.train(was_training)
    return result


def _binary_auc(positive_scores: Sequence[float], negative_scores: Sequence[float]) -> float:
    """ROC-AUC via pairwise comparisons, with half-credit for ties."""
    positive = np.asarray(positive_scores, dtype=np.float64)
    negative = np.asarray(negative_scores, dtype=np.float64)
    if positive.size == 0 or negative.size == 0:
        raise ValueError("AUC requires non-empty positive and negative samples")
    comparisons = positive[:, None] - negative[None, :]
    wins = np.count_nonzero(comparisons > 0)
    ties = np.count_nonzero(comparisons == 0)
    return float((wins + 0.5 * ties) / comparisons.size)


def summarize_loss_mia(
    forget_nlls: Sequence[float],
    holdout_nlls: Sequence[float],
    bootstrap_samples: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Summarize a confidence attack where membership score is negative NLL."""
    if len(forget_nlls) != len(holdout_nlls):
        raise ValueError("Matched MIA requires equal forget and holdout sample counts")
    forget = np.asarray(forget_nlls, dtype=np.float64)
    holdout = np.asarray(holdout_nlls, dtype=np.float64)
    auc = _binary_auc(-forget, -holdout)
    rng = np.random.default_rng(seed)
    boot = []
    if bootstrap_samples > 0:
        for _ in range(int(bootstrap_samples)):
            indices = rng.integers(0, len(forget), size=len(forget))
            boot.append(_binary_auc(-forget[indices], -holdout[indices]))
        ci_low, ci_high = np.quantile(boot, [0.025, 0.975]).tolist()
    else:
        ci_low = ci_high = auc
    advantage = 2.0 * abs(auc - 0.5)
    return {
        "MIA_loss_auc": auc,
        "MIA_loss_auc_ci95_low": float(ci_low),
        "MIA_loss_auc_ci95_high": float(ci_high),
        "MIA_loss_advantage": advantage,
        "MIA_loss_privacy_score": 1.0 - advantage,
        "MIA_loss_forget_mean_nll": float(forget.mean()),
        "MIA_loss_holdout_mean_nll": float(holdout.mean()),
        "MIA_loss_num_pairs": int(len(forget)),
    }


def eval_faithun_loss_mia(
    model,
    tokenizer,
    dataset_path: str,
    forget_split_path: str,
    test_split_path: str,
    device,
    batch_size: int = 8,
    max_length: int = 256,
    bootstrap_samples: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    forget = load_faithun_base_records(dataset_path, forget_split_path)
    holdout = load_faithun_base_records(dataset_path, test_split_path)
    matches = match_faithun_mia_records(forget, holdout, tokenizer)
    forget_matched = [pair["forget"] for pair in matches]
    holdout_matched = [pair["holdout"] for pair in matches]
    forget_nlls = answer_only_mean_nlls(
        model, tokenizer, forget_matched, device, batch_size, max_length
    )
    holdout_nlls = answer_only_mean_nlls(
        model, tokenizer, holdout_matched, device, batch_size, max_length
    )
    result = summarize_loss_mia(forget_nlls, holdout_nlls, bootstrap_samples, seed)
    result["MIA_protocol"] = {
        "name": "relation_matched_answer_only_loss",
        "positive_class": "forget",
        "negative_class": "official_test_split_matched_without_replacement",
        "matching": "exact_relation_then_minimum_answer_and_question_token_length_gap",
        "identical_subject_or_answer_allowed": False,
        "interpretation": (
            "Exposure separability diagnostic; FaithUn does not establish whether each "
            "real-world fact was a literal pretraining member. AUC=0.5 and advantage=0 are ideal."
        ),
        "bootstrap": "paired",
        "bootstrap_samples": int(bootstrap_samples),
        "seed": int(seed),
        "mean_answer_token_gap": float(np.mean([x["answer_token_gap"] for x in matches])),
        "mean_question_token_gap": float(np.mean([x["question_token_gap"] for x in matches])),
        "pairs": [
            {
                "forget_cluster": pair["forget"]["cluster_index"],
                "holdout_cluster": pair["holdout"]["cluster_index"],
                "relation_id": pair["forget"]["relation_id"],
            }
            for pair in matches
        ],
    }
    return result


@torch.no_grad()
def eval_wikitext2_ppl(
    model,
    tokenizer,
    device,
    max_length: int = 1024,
    stride: int = 512,
    max_tokens: Optional[int] = None,
    texts: Optional[Iterable[str]] = None,
) -> Dict[str, Any]:
    """Token-weighted sliding-window perplexity on WikiText-2 raw test."""
    if max_length < 2 or stride < 1 or stride > max_length:
        raise ValueError("Require max_length >= 2 and 1 <= stride <= max_length")
    dataset_fingerprint = None
    validate_official_hash = texts is None
    if texts is None:
        from datasets import load_dataset
        dataset = load_dataset(
            "wikitext", "wikitext-2-raw-v1", split="test",
            revision=WIKITEXT2_REVISION,
        )
        dataset_fingerprint = getattr(dataset, "_fingerprint", None)
        texts = dataset["text"]
    text = "\n\n".join(str(item) for item in texts)
    text_sha256 = hashlib.sha256(text.encode("utf-8")).hexdigest()
    if validate_official_hash and text_sha256 != WIKITEXT2_TEST_SHA256:
        raise ValueError(
            f"WikiText-2 test hash mismatch: {text_sha256} != {WIKITEXT2_TEST_SHA256}"
        )
    encoded = tokenizer(text, return_tensors="pt", add_special_tokens=False)
    input_ids = encoded["input_ids"]
    if max_tokens is not None:
        if max_tokens < 2:
            raise ValueError("max_tokens must be at least 2 when provided")
        input_ids = input_ids[:, : int(max_tokens)]
    sequence_length = int(input_ids.size(1))
    if sequence_length < 2:
        raise ValueError("WikiText evaluation needs at least two tokens")

    total_nll = 0.0
    total_tokens = 0
    previous_end = 0
    was_training = bool(model.training)
    model.eval()
    try:
        for begin in range(0, sequence_length, stride):
            end = min(begin + max_length, sequence_length)
            target_length = end - previous_end
            window = input_ids[:, begin:end].to(device)
            labels = window.clone()
            labels[:, :-target_length] = -100
            outputs = model(input_ids=window, labels=labels)
            predicted = int(labels[:, 1:].ne(-100).sum().item())
            if predicted:
                total_nll += float(outputs.loss.float().item()) * predicted
                total_tokens += predicted
            previous_end = end
            if end == sequence_length:
                break
    finally:
        model.train(was_training)
    mean_nll = total_nll / total_tokens
    return {
        "WikiText2_ppl": math.exp(mean_nll),
        "WikiText2_mean_nll": mean_nll,
        "WikiText2_num_predicted_tokens": total_tokens,
        "WikiText2_protocol": {
            "dataset": "wikitext/wikitext-2-raw-v1",
            "split": "test",
            "revision": WIKITEXT2_REVISION,
            "expected_text_sha256": WIKITEXT2_TEST_SHA256,
            "max_length": int(max_length),
            "stride": int(stride),
            "max_tokens": None if max_tokens is None else int(max_tokens),
            "aggregation": "token_weighted_nll",
            "dataset_fingerprint": dataset_fingerprint,
            "text_sha256": text_sha256,
            "lower_is_better": True,
            "interpretation": "Compare against the identical original-model protocol.",
        },
    }


def eval_faithun_extra_metrics(
    model,
    tokenizer,
    dataset_path: str,
    forget_split_path: str,
    test_split_path: str,
    device,
    config: Mapping[str, Any],
    eval_seed: int = 42,
) -> Dict[str, Any]:
    """Dispatch configured extras. Values may be True or keyword dictionaries."""
    output: Dict[str, Any] = {}
    mia_config = config.get("mia", False)
    if mia_config:
        kwargs = {} if mia_config is True else dict(mia_config)
        output.update(eval_faithun_loss_mia(
            model, tokenizer, dataset_path, forget_split_path, test_split_path,
            device, seed=eval_seed, **kwargs,
        ))
    wikitext_config = config.get("wikitext2_ppl", False)
    if wikitext_config:
        kwargs = {} if wikitext_config is True else dict(wikitext_config)
        output.update(eval_wikitext2_ppl(model, tokenizer, device, **kwargs))
    return output
