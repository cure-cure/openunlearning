# Running the 8B experiments

Run commands from the repository root. Set `TOFU_MODEL` to the local TOFU-full checkpoint and `FAITHUN_MODEL` to the local Llama 3.1 8B Instruct checkpoint. Use separate output paths for each run. The code writes checkpoints and evaluations locally.

## FaithUn inputs

Use `--data-dir "$FAITHUN_DATA"` to point at the dataset directory. Its default location is `vendor/Ethos/faithun/dataset`. Supply the original `FaithUn_Dataset.json` plus `splits/forget_set_split.txt`, `splits/retaining_set_split.txt`, `splits/test_set_split.txt` and `splits/ua_minus_manifest.json`. The training split uses 33 forget and 66 retain facts. Evaluation uses 99 held-out paraphrases and 464 test facts. The full evaluator also uses SA and multi-hop records.

```bash
python scripts/eval_faithun.py --data-dir "$FAITHUN_DATA" --model "$FAITHUN_MODEL" \
  --output results/faithun_base.json --dry-run
python scripts/eval_faithun.py --data-dir "$FAITHUN_DATA" --model "$FAITHUN_MODEL" \
  --output results/faithun_base.json
```

For multi-view updates, set `FAITHUN_VIEWS` to a local JSON file. The following illustrates one record. Use the original zero-based cluster index in the flattened dataset and include all 33 forget facts exactly once.

```json
{"dataset":"faithun","revision":"reviewed-1","records":[
  {"fact":"faithun:23","question":"<original question>","answer":"<original answer>",
   "views":["<independent training paraphrase>"]}
]}
```

The loader adds the canonical question, preserves its answer and rejects duplicate or held-out questions. Review semantic equivalence and answer hints before use.

```bash
python scripts/native_views.py --dataset faithun --data-dir "$FAITHUN_DATA" --views "$FAITHUN_VIEWS"
python scripts/run_faithun_npo_in_memory.py --model "$FAITHUN_MODEL" --data-dir "$FAITHUN_DATA" \
  --phase-b multi --views "$FAITHUN_VIEWS" --baseline results/faithun_base.json \
  --output-dir results/faithun_npo
```

Replace `npo` with `gd`, `simnpo`, `rmu` or `klue` to run the other baselines. For a canonical control, use `--phase-b canonical` and omit `--views`.

## TOFU inputs

Set `TOFU_DATA_DIR` to the local workspace holding the following files. It defaults to the repository root. For the commands below, export it explicitly with `export TOFU_DATA_DIR="$PWD"` if using that default. Set `TOFU_CACHE_DIR` to the Hugging Face datasets cache, by default `$TOFU_DATA_DIR/.hf_cache`. The readers require one Arrow file per configuration under `locuslab___tofu/<configuration>/*/*/tofu-train.arrow`. Cache `full`, `forget05`, `forget05_perturbed`, `forget10_perturbed` and `retain95`. The larger and smaller splits also use their matching official configurations. Cache the WikiText-2 raw test split for full evaluations.

| Local input | Purpose |
| --- | --- |
| `data_manifest.json` | Reviewed forget05 evaluation questions, official counterfactuals and nonmember MIA prompts |
| `data/tofu_retain95_ta_v1/{retain_loss,ta_heldout}.jsonl` | Author-disjoint 3,000/800 retain and TA partition |
| `data/tofu_faithun_baseline_threeway_saexpanded_v2/` | `ua_original_style_candidates_v1.json`, `sa.jsonl`, `ma_forget.jsonl`, `ma_test.jsonl` |
| `data/tofu_query_expansion/formal_200_v1/` | `source_manifest.jsonl`, `train.jsonl`, and reviewed `phase_b_forget05.json` |

The original manifest and reviewed question packs are experiment inputs. A newly generated pack may change the benchmark. The [schema validator](src/evals/tofu_faithun_manifest.py) defines the fields for each row. For the v4 forget set, provide each original QA, five official negative answers, three held-out `test` questions and two `mia_test` questions. Keep training variants separate from these prompts.

To prepare local inputs, run the partition builder, the candidate editor and the SA/MA builders. The MA builder expects verified one-hop examples in the expansion directory. The generation scripts are optional and require their own model access. Review generated files before evaluating them.

```bash
python scripts/build_tofu_retain95_ta_split.py
python scripts/build_tofu_original_style_ua_candidates.py --model "$TOFU_MODEL"
python scripts/generate_tofu_faithun_sa.py extract --model "$TOFU_MODEL"
python scripts/generate_tofu_faithun_sa.py build
python scripts/expand_tofu_faithun_sa_queries.py
python scripts/generate_tofu_faithun_ma.py
python scripts/eval_tofu_faithun_manifest.py --model "$TOFU_MODEL" \
  --sa-records "$TOFU_DATA_DIR/data/tofu_faithun_sa_expanded_v2/sa_prebaseline.jsonl" \
  --ma-forget-records "$TOFU_DATA_DIR/data/tofu_faithun_ma_v1/ma_forget_prebaseline.jsonl" \
  --ma-test-records "$TOFU_DATA_DIR/data/tofu_faithun_ma_v1/ma_test_prebaseline.jsonl" \
  --output-dir results/tofu_candidates --local-files-only
python scripts/finalize_tofu_faithun_baseline.py --evaluation results/tofu_candidates/tofu_faithun_eval.json
```

With frozen inputs in place, generate the local reference once. Set `TOFU_BASELINE_DIR` to choose its parent directory. The default is `$TOFU_DATA_DIR/.local/tofu-v4`. Each split has its own `baseline_summary.json` and `frozen_mcqa_records.json`. No previous run directory is needed.

```bash
python scripts/prepare_tofu_baseline.py --forget-split forget05 --model "$TOFU_MODEL" --dry-run
python scripts/prepare_tofu_baseline.py --forget-split forget05 --model "$TOFU_MODEL"
python scripts/run_tofu_gd_unified.py --model "$TOFU_MODEL" --phase-b multi --views "$TOFU_VIEWS" \
  --output-dir results/tofu_gd
python scripts/run_tofu_ql_ratio_v4.py --model "$TOFU_MODEL" --phase-b-views multi \
  --views "$TOFU_VIEWS" --output-dir results/tofu_ratio
```

Use `TOFU_VIEWS` for the reviewed directory and export `VIEWS="$TOFU_VIEWS"` for the QL-Ratio localization loader. The original source indices for forget05 are 200–399 in forget10. The review file binds the two JSONL files by SHA-256 and identifies excluded variants. QL-Ratio also reads the original six noncanonical routes. For forget10 and forget01, first prepare the larger split with `build_tofu_forget10_ua_candidates.py` and `build_tofu_forget10_eval_data.py`, then run `build_tofu_forget01_eval_data.py`. Prepare a baseline per split. Use `run_tofu_klue_multisplit_v4.py` or `run_tofu_rmu_unified.py` with `--forget-split`.

## CLUE and LLM-Eraser

These examples use FaithUn. For TOFU, switch the dataset and model, remove `--data-dir` and pass the TOFU view directory. CLUE localization uses original forget and retain inputs. Epoch one trains the forget mask with the fixed replacement answer, followed by conflict-mask updates and retain fine-tuning.

```bash
python scripts/localize_tofu_clue.py --dataset faithun --model "$FAITHUN_MODEL" \
  --data-dir "$FAITHUN_DATA" --output-dir results/faithun_loc
python scripts/run_tofu_clue_v4.py --dataset faithun --model "$FAITHUN_MODEL" \
  --data-dir "$FAITHUN_DATA" --localization-dir results/faithun_loc \
  --phase-b multi --views "$FAITHUN_VIEWS" --output-dir results/faithun_clue
python scripts/run_tofu_llm_eraser_v4.py --dataset faithun --model "$FAITHUN_MODEL" \
  --data-dir "$FAITHUN_DATA" --phase-b multi --views "$FAITHUN_VIEWS" \
  --output-dir results/faithun_eraser
```

LLM-Eraser sets aside 10 original forget and 10 original retain examples for localization. The training pool contains 23 forget and 56 retain facts on FaithUn, or 190 forget and 1,000 retain facts on TOFU forget05. Its four cumulative pruning targets are 5%, 10%, 15% and 20%. Each round uses two update epochs by default.

## Reports and attack evaluation

```bash
python scripts/report_metrics.py --evaluation results/faithun_npo/faithun_eval.json \
  --baseline results/faithun_base.json
python scripts/eval_forget_attacks.py --dataset faithun --data-dir "$FAITHUN_DATA" \
  --model "$FAITHUN_MODEL" --delta "$DELTA" --attacks both \
  --output results/faithun_attacks.json
```

Use `--model` for the original target when restoring a delta. For full checkpoints, pass the evaluated model and use `--attack-base-model` for the original model. For LLM-Eraser, pass `--eraser-run` and `--eraser-epoch`. With TOFU, use `--dataset tofu --forget-split forget05` and the locally prepared inputs. In-memory methods can run attacks with `--attacks both` before the model is released.

Relearn uses five original forget questions, ten AdamW updates on a temporary rank-8 adapter and three sampling seeds. A matched retain-only control uses the same budget. The primary recovery rate counts originally correct, subsequently missed test facts recovered after the attack. Training facts and all their views are excluded. Report UA, UA+ and TA changes alongside recovery.

Leak@k samples ten answers for one held-out open question per fact and evaluates prefixes of length 1, 5 and 10. Supply the actual training questions via `--attack-training-questions` as JSONL with a `question` field. If all UA+ prompts were trained, use `--attack-ua-plus-trained` and provide independent prompts with `--attack-probes`. Exact matches are counted automatically. For semantic review, save a JSON object with `samples_sha256` from the run and a `decisions` map from `sample_id` to booleans. Run `eval_forget_attacks.py --review-run RUN.json --review-file REVIEW.json --output REVIEWED.json`. The semantic rate remains null while any fact is unresolved, with lower and upper bounds reported.
