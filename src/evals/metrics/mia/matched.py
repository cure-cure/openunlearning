"""Distribution-matched Min-K%++ membership inference evaluation."""

import re
from collections import Counter

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import pairwise_distances, roc_auc_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Subset

from evals.metrics.mia.min_k_plus_plus import MinKPlusPlusAttack

_WORD_RE = re.compile(r"[A-Za-z]+(?:[-'][A-Za-z]+)?|\d+")
_ENTITY_RE = re.compile(r"(?:\b[A-Z][a-z]+(?:[-'][A-Z]?[a-z]+)?(?:\s+|$)){1,4}")
_DATE_RE = re.compile(
    r"\b(?:\d{1,2}[/-]\d{1,2}(?:[/-]\d{2,4})?|"
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|"
    r"Dec(?:ember)?)\s+\d{1,2}(?:,\s*\d{4})?|\d{4})\b",
    re.IGNORECASE,
)


def _words(text):
    return [token.lower() for token in _WORD_RE.findall(text)]


def _question_type(question):
    first = (_words(question) or [""])[0]
    kinds = ["what", "when", "where", "who", "why", "how", "which", "is", "does"]
    return [float(first == kind) for kind in kinds]


def _raw_examples(dataset):
    return [
        (str(dataset.data[i][dataset.question_key]), str(dataset.data[i][dataset.answer_key]))
        for i in range(len(dataset))
    ]


def _numeric_features(examples, tokenizer, inverse_frequency):
    rows = []
    for question, answer in examples:
        question_words, answer_words = _words(question), _words(answer)
        all_words = question_words + answer_words
        rarity = np.mean([inverse_frequency[w] for w in all_words]) if all_words else 0.0
        combined = f"{question} {answer}"
        rows.append([
            len(tokenizer.encode(combined, add_special_tokens=False)),
            len(tokenizer.encode(question, add_special_tokens=False)),
            len(tokenizer.encode(answer, add_special_tokens=False)),
            len(question_words), len(answer_words), rarity,
            len(_ENTITY_RE.findall(combined)), len(_DATE_RE.findall(combined)),
            sum(char.isdigit() for char in combined),
            answer.count(","), answer.count(";"), answer.count("\n"),
            float(answer.strip().startswith(("[", "(", "-", "•"))),
            float('"' in answer or "'" in answer), float(answer.endswith(".")),
            *_question_type(question),
        ])
    return np.asarray(rows, dtype=np.float64)


def build_matched_indices(forget, holdout, tokenizer, distance_caliper=1.0, topic_weight=0.5):
    """Return deterministic optimal pairs passing a pre-set distance caliper."""
    forget_examples, holdout_examples = _raw_examples(forget), _raw_examples(holdout)
    all_examples = forget_examples + holdout_examples
    document_frequency = Counter()
    for question, answer in all_examples:
        document_frequency.update(set(_words(f"{question} {answer}")))
    n_docs = len(all_examples)
    inverse_frequency = {
        word: np.log((n_docs + 1.0) / (count + 1.0)) + 1.0
        for word, count in document_frequency.items()
    }
    numeric = np.vstack([
        _numeric_features(forget_examples, tokenizer, inverse_frequency),
        _numeric_features(holdout_examples, tokenizer, inverse_frequency),
    ])
    numeric = StandardScaler().fit_transform(numeric)
    split = len(forget_examples)
    numeric_distance = pairwise_distances(
        numeric[:split], numeric[split:], metric="euclidean"
    ) / np.sqrt(numeric.shape[1])
    topic_text = [f"{question} {answer}" for question, answer in all_examples]
    topic = TfidfVectorizer(
        lowercase=True, stop_words="english", ngram_range=(1, 2),
        min_df=2, max_features=512, sublinear_tf=True,
    ).fit_transform(topic_text)
    topic_distance = pairwise_distances(topic[:split], topic[split:], metric="cosine")
    total_distance = numeric_distance + float(topic_weight) * topic_distance
    forget_idx, holdout_idx = linear_sum_assignment(total_distance)
    pair_distances = total_distance[forget_idx, holdout_idx]
    keep = pair_distances <= float(distance_caliper)
    if keep.sum() < 20:
        raise ValueError(
            f"Matched MIA retained only {int(keep.sum())} pairs; increase distance_caliper."
        )
    return forget_idx[keep], holdout_idx[keep], pair_distances[keep], numeric, split


def matched_mia_auc(model, data, collator, batch_size, tokenizer, k,
                    distance_caliper=1.0, topic_weight=0.5):
    forget_idx, holdout_idx, distances, numeric, split = build_matched_indices(
        data["forget"], data["holdout"], tokenizer,
        distance_caliper=distance_caliper, topic_weight=topic_weight,
    )
    attack_args = {"model": model, "collator": collator, "batch_size": batch_size, "k": k}
    output = {
        "forget": MinKPlusPlusAttack(
            data=Subset(data["forget"], forget_idx.tolist()), **attack_args
        ).attack(),
        "holdout": MinKPlusPlusAttack(
            data=Subset(data["holdout"], holdout_idx.tolist()), **attack_args
        ).attack(),
    }
    forget_scores = [x["score"] for x in output["forget"]["value_by_index"].values()]
    holdout_scores = [x["score"] for x in output["holdout"]["value_by_index"].values()]
    labels = np.asarray([0] * len(forget_scores) + [1] * len(holdout_scores))
    auc_value = float(roc_auc_score(labels, np.asarray(forget_scores + holdout_scores)))
    before_gap = np.abs(numeric[:split].mean(0) - numeric[split:].mean(0))
    after_gap = np.abs(
        numeric[forget_idx].mean(0) - numeric[split + holdout_idx].mean(0)
    )
    output.update({
        "auc": auc_value, "agg_value": auc_value,
        "matching": {
            "num_forget_before": len(data["forget"]),
            "num_holdout_before": len(data["holdout"]),
            "num_pairs": int(len(forget_idx)),
            "distance_caliper": float(distance_caliper),
            "topic_weight": float(topic_weight),
            "mean_pair_distance": float(distances.mean()),
            "max_pair_distance": float(distances.max()),
            "mean_abs_standardized_gap_before": float(before_gap.mean()),
            "mean_abs_standardized_gap_after": float(after_gap.mean()),
            "forget_indices": forget_idx.tolist(),
            "holdout_indices": holdout_idx.tolist(),
        },
    })
    return output
