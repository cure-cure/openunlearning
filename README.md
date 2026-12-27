# FaithUn and TOFU · Unlearning on Llama 3.1 8B

This repository contains the training and evaluation code for two factual unlearning benchmarks. The main comparison uses FaithUn and TOFU forget05. TOFU forget01 and forget10 have additional KLUE and RMU entry points. The distribution contains source, configuration, tests and documentation. Data, generated questions, model weights and run outputs are local inputs or outputs.

## Experiment design

The unit of training is a fact. A canonical question and its approved paraphrases share the same answer. In multi-view mode, an update groups all views of each fact before averaging across facts. One batch still takes one optimizer step and draws the original number of retain examples. Baseline localization and active-fact selection use canonical questions. QL-Ratio has a separate research setting for multi-view localization.

| Method | Training objective | Entry point |
| --- | --- | --- |
| GradDiff (GD) | Forget answer gradient ascent with retain NLL | [TOFU](scripts/run_tofu_gd_unified.py) · [FaithUn](scripts/run_faithun_gd_in_memory.py) |
| NPO | Negative preference relative to a frozen reference | [TOFU](scripts/run_tofu_npo_unified.py) · [FaithUn](scripts/run_faithun_npo_in_memory.py) |
| SimNPO | Length-normalized, reference-free preference loss | [TOFU](scripts/run_tofu_simnpo_unified.py) · [FaithUn](scripts/run_faithun_simnpo_in_memory.py) |
| RMU | Activation steering and retention against a fixed reference | [TOFU](scripts/run_tofu_rmu_unified.py) · [FaithUn](scripts/run_faithun_rmu_in_memory.py) |
| KLUE | FFN attribution, column masks and local updates | [TOFU](scripts/run_tofu_klue_unified.py) · [FaithUn](scripts/run_faithun_klue_in_memory.py) |
| CLUE-PO | Circuit localization, then replacement-answer training and retain fine-tuning | [Localization](scripts/localize_tofu_clue.py) · [Training](scripts/run_tofu_clue_v4.py) |
| LLM-Eraser-S | Structured pruning and selective low-rank updates | [Training](scripts/run_tofu_llm_eraser_v4.py) · [Implementation](scripts/llm_eraser.py) |
| QL-Ratio / QL-Ratio-Soft | Forget benefit relative to retention cost, with hard or soft masks | [TOFU](scripts/run_tofu_ql_ratio_v4.py) · [Engine](QL-Coverage/unlearn.py) |

CLUE and LLM-Eraser share a dataset switch, `--dataset tofu` or `--dataset faithun`. The five other baselines use dataset-specific runners. Set `--phase-b multi` for approved variants or `--phase-b canonical` for the single-question control. QL-Ratio uses `--phase-b-views canonical|seven|multi`.

## Evaluation

TOFU uses three-way multiple choice with total answer-token negative log likelihood (NLL) averaged across three cyclic option orders. FaithUn uses the native single-order three-way protocol. Both report original-question accuracy (UA), paraphrase accuracy (UA+), held-out accuracy (TA), and same-answer accuracy (SA). FaithUn also reports UA−. Multi-hop accuracy, answer-loss membership inference and WikiText-2 perplexity are separate diagnostics.

The main comparison uses `Score = ((1 − UA) + (1 − UA+) + TA + SA) / 4` and `MU′ = sqrt(min(TA/TA₀, 1) × min(SA/SA₀, 1))`. The subscript 0 denotes the original model evaluated on the same records. The legacy MA-inclusive score is named `Score_with_MA`. Use the [report calculator](scripts/report_metrics.py) to compare full evaluations.

The [attack evaluator](scripts/eval_forget_attacks.py) supports few-shot relearning and repeated-sampling leakage. It saves per-fact evidence and supports offline review of sampled answers.

## Getting started

Use Python 3.11 and a CUDA environment for 8B runs. The pinned Transformers version supports Llama 3.1 RoPE. Use a local copy of the target model and the appropriate tokenizer.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/report_metrics.py --help
python scripts/eval_forget_attacks.py --help
python -m pytest -q tests/test_report_metrics.py tests/test_forget_attacks.py
```

See the [input layout, launch commands and attack protocol](RUNNING.md) and the [FaithUn extended evaluation protocol](FAITHUN_EXTENDED_EVAL_PROTOCOL.md). The dedicated Python runners define the active settings. The YAML files are reference configurations for the original training framework.

## Sources

The training components build on [Open-Unlearning](https://github.com/locuslab/open-unlearning). Benchmarks use [TOFU](https://huggingface.co/datasets/locuslab/TOFU) and [FaithUn](https://huggingface.co/datasets/yny0506/faithun). The Ethos helpers and CLUE circuit code retain their source notices. See the [project license](LICENSE), [FaithUn license](vendor/Ethos/faithun/LICENSE), [CLUE license](vendor/CLUE/LICENSE), [CLUE source revision](vendor/CLUE/UPSTREAM.json), and [QL-Ratio notes](QL-Coverage/QL_RATIO_SOURCE.md). LLM-Eraser-S follows the [score-based pruning paper](https://zhoujingbo.github.io/paper/2025LLMEraserKDD.pdf) with a diagonal empirical Fisher approximation and LoRA updates.
