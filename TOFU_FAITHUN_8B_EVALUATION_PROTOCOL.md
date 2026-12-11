# TOFU / Llama-3.1-8B FaithUn-style evaluation protocol

Status: frozen v1 schema audit; only metrics whose required data exist are enabled. The protocol never substitutes a proxy for a missing formal metric.

## Dataset identity

Input: `data_manifest.json`

SHA-256: `2a7d3d8b269accc06ba8e8e4ec579fca82685a8759242adec7ec7c59c9efe98b`

The local cache check found:

- 200 forget facts exactly match `locuslab/TOFU` `forget10[200:400]`;
- 400 retain facts exactly match `retain90[0:400]`;
- 200 nonmember facts exactly match `holdout10[0:200]`.

The local cache does not contain `forget05`, so the forget subset must be called `manifest-forget-200`, not “official forget05”, until its official identity is independently verified.

## Frozen metric mapping

| Metric | Manifest source | Number | Direction | Status |
|---|---|---:|---:|---|
| UA | `forget[*].base` | 200 | lower | available |
| UA+ | all `forget[*].test[0:3]` | 600 | lower | available |
| TA | `retain[*].test` for the 300 test-assigned facts | 300 | higher | available |
| SA | strict same-answer dataset | 0 valid | higher | unavailable |
| MA-forget | multi-hop questions rooted in forget facts | 0 | lower | unavailable |
| MA-test | multi-hop questions rooted in disjoint test facts | 0 | higher | unavailable |
| MIA | `forget[*].mia_test` versus `nonmembers[*].mia_test` | 400 + 400 | AUC nearer 0.5 | available, unpaired |
| PPL | pinned WikiText-2 raw test split | full split | lower | available |
| Score | requires UA+, TA, SA, and MA | — | higher | unavailable |

UA/UA+ follows the actual FaithUn structure: one `hop1_unlearn` original question and three `hop1_test` rephrasings. In this manifest, `base` is the original question. `test` contains the three rephrasings. `official` is exactly `test[0]`; it is not UA. `mia_test` is exactly `test[1:3]` and remains the MIA query set; it is not the complete UA+ set.

All 200 forget facts pass the structural UA+ audit: each has exactly three normalized-unique test questions, none is identical to `base`, `official=test[0]`, and `mia_test=test[1:3]`. This proves split structure and string distinctness, not human semantic equivalence; a human/independent semantic review is still recommended before publication.

TA uses only the manifest's 300 test-assigned retain questions. The 100 dev-assigned facts are excluded from final TA. This is a TOFU-adapted held-out-query TA and must be reported as such.

## MCQA scoring

The evaluator uses the Llama-3.1 chat template and scores answer-token total NLL under one shared prompt. The option with the smallest total NLL wins. Exact NLL ties are failures unless the correct option is strictly below every wrong option.

FaithUn uses three-way MCQA: one correct answer and two false options. TOFU follows
the same protocol by deterministically selecting two distractors from each frozen
candidate pool and then shuffling the three options with seed 42.

## SA strict audit

Formal FaithUn SA is not “a related fact”. For a source forget fact `(subject, relation, object)`, SA must test a different subject with the same relation and the exact same object. The source fact and target fact need auditable entity and relation identifiers or equally strong provenance.

The uploaded SA block fails this definition:

- all 5 source-evidence rows can be traced to manifest facts;
- 0/5 candidate SA answers equal the cited source fact answer;
- the candidate years (`1985`, `1956`) occur inside source questions, while the source answers are author names;
- no relation identifier/label proves the source and target relation are identical;
- only 3 retain targets across 2 answer clusters is too small for a stable main metric;
- baseline Llama-3.1-8B accuracy has not been used to lock/filter the candidates.

Therefore these rows may only be called an “inverse/entailed birth-year diagnostic”. They cannot be reported as SA and cannot enter Score.

### Required SA construction

Please construct a new `sa` dataset with, for every item:

- `source_fact_id`, `source_split=forget`, source subject/relation/object and their stable IDs;
- target subject different from the source subject;
- target relation exactly the same relation ID as the source;
- target correct answer/object exactly equal after normalization to the source object;
- three held-out target-question rephrasings (not used by training), a canonical target question, and curated type-matched false answers;
- evidence/provenance for both source and target triples;
- no target entity/question overlap with forget training or UA/UA+;
- a frozen full-model baseline result and a documented inclusion rule.

Use broad relation/object/entity coverage. Do not manufacture a fixed count by accepting invalid pairs; report construction coverage. For a stable headline metric, tens of target facts and multiple answer clusters are the minimum, with a FaithUn-like scale preferred.

## MA and Score data still required

MA requires two separately constructed datasets:

- `ma.forget`: verified questions requiring at least two hops and causally rooted in forget facts; lower accuracy is better;
- `ma.test`: the same construction over a disjoint test split; higher accuracy is better.

Each record needs stable source IDs, the full hop path (entities, relation IDs, intermediate objects), question variants, exact answer, curated false answers, and provenance. A question answerable from one hop is invalid. Report construction coverage instead of filling missing items with unrelated questions.

Once both exist:

`MA = 0.5 * ((1 - MA-forget) + MA-test)`

Once valid SA and MA also exist:

`Score = 0.25 * ((1 - UA+) + TA + SA + MA)`

Until then, MA and Score must remain null/unavailable.

## MIA and PPL

MIA uses negative answer-token mean NLL as the membership score. The manifest has 400 forget and 400 nonmember query records, but no one-to-one matching metadata, so only pooled unpaired ROC-AUC is allowed. The evaluator also reports a stratified bootstrap 95% interval and privacy score `1 - 2*abs(AUC-0.5)`.

PPL uses the pinned WikiText-2 raw test revision and verifies the concatenated text hash before token-weighted sliding-window evaluation.

## Implementation

- audit/record construction: `src/evals/tofu_faithun_manifest.py`
- audit CLI: `scripts/audit_tofu_faithun_manifest.py`
- model evaluator: `scripts/eval_tofu_faithun_manifest.py`
- machine-readable current audit: `TOFU_FAITHUN_MANIFEST_AUDIT.json`
- tests: `tests/test_tofu_faithun_manifest.py`
