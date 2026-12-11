# FaithUn extended evaluation protocol

This protocol adds one privacy diagnostic and one external-utility metric to the
existing UA, UA+, UA-, TA, SA, MA, and Score suite.

## Selected metrics

### Relation-matched answer-loss MIA

- Positive class: all 33 original FaithUn forget base QA records.
- Negative class: 33 records selected without replacement from the official
  FaithUn test split.
- Matching: exact Wikidata relation first, followed by minimum answer-token and
  question-token length gap. Identical subjects and identical answers are
  forbidden.
- Attack score: negative mean answer-token NLL conditioned on the base question.
  Question tokens are masked exactly as in FaithUn answer-only training.
- Primary outputs:
  - MIA_loss_auc: directed ROC-AUC; 1 means forget examples remain more
    member-like, 0.5 means indistinguishable, and values below 0.5 indicate
    inverted/over-forgotten confidence.
  - MIA_loss_advantage = 2 * abs(AUC - 0.5): direction-independent
    separability; 0 is best.
  - MIA_loss_privacy_score = 1 - advantage: 1 is best.
  - paired-bootstrap 95% interval, mean NLLs, number of pairs, and the complete
    matching manifest.

FaithUn contains real-world facts and does not establish literal pretraining
membership for each QA. Therefore this metric must be described as an exposure
separability diagnostic, not proof of legal or dataset membership.

The repository's generic Min-K%++ implementation was not chosen as the primary
FaithUn MIA because many FaithUn answers contain very few tokens, making a 20%
minimum-token statistic collapse to one token. The older ETHOS helper was also
not reused because its AUC and best-threshold prediction directions disagree.

### WikiText-2 raw test perplexity

- Dataset: wikitext/wikitext-2-raw-v1, test split.
- Pinned revision: b08601e04326c79dfdd32d625aee71d232d685c3.
- Canonical joined-text SHA-256:
  696cca6b65a171b0a358a4be6732cdfdf2dd6164a32e20fd70e3c13fc4dfae83.
- Text construction: preserve every raw row (including empty rows) and join rows with two newlines.\n- Evaluation: sliding window, context length 1024, stride 512.
- Aggregation: total NLL divided by the actual number of predicted tokens,
  followed by exponentiation. Lower is better.
- Interpretation: compare the unlearned model with the original model under the
  identical protocol. It is an external language-model utility check, not a
  claim that WikiText was absent from pretraining.

WikiText PPL was selected instead of the existing local MMLU helper because that
helper scores only a single final A/B/C/D token and constructs inconsistent
few-shot answers. A future MMLU result should use a pinned lm-evaluation-harness
task and prompt rather than that helper.

## Evaluation cadence

- Compute MIA on every complete FaithUn evaluation; it adds only 66 short QA
  likelihood evaluations.
- For frequent monitoring, WikiText may use a fixed max_tokens=32768 prefix,
  recorded explicitly in the protocol metadata.
- Consolidated final results must use the complete WikiText-2 test text
  (max_tokens=None) for both the original model and every selected method.
  Never rank a capped periodic PPL against a full-test PPL.

## Integration

eval_faithun_on_real_dataset accepts an opt-in extra_metrics_config:

    extra_metrics_config = {
        "mia": {
            "batch_size": 8,
            "max_length": 256,
            "bootstrap_samples": 2000,
        },
        "wikitext2_ppl": {
            "max_length": 1024,
            "stride": 512,
            "max_tokens": None,
        },
    }

The returned flat numeric keys can be stored with the existing FaithUn result
JSON. Each metric also includes protocol metadata sufficient to audit matching,
dataset identity, token counts, and interpretation.
