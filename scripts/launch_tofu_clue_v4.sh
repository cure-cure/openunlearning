#!/usr/bin/env bash
set -euo pipefail
repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_dir"
stage="${1:-all}"
if [[ $# -gt 0 ]]; then shift; fi
case "$stage" in all|localize|train|preflight) ;; *) echo 'Expected all/localize/train/preflight' >&2; exit 2;; esac
if [[ "$stage" == preflight ]]; then
  export CUDA_VISIBLE_DEVICES=""
else
  : "${GPU:?Set GPU to an available server GPU}"
  export CUDA_VISIBLE_DEVICES="$GPU"
fi
[[ "${PHASE_B:-multi}" == multi && "${FIRST_STAGE_MASK:-paper}" == paper ]] || { echo "CLUE-PO requires PHASE_B=multi FIRST_STAGE_MASK=paper" >&2; exit 2; }
tag="${TAG:-$(date -u +%Y%m%dT%H%M%S)_$$}"
output="${OUTPUT:-$repo_dir/results/tofu_clue_po_forget05_v4_multi_$tag}"
localization="${LOCALIZATION:-$repo_dir/results/tofu_clue_localization_$tag}"
runtime="$repo_dir/.clue-runtime/$tag"
mkdir -p "$runtime/tmp" "$runtime/cache" "$runtime/hf"
export TMPDIR="$runtime/tmp" TMP="$runtime/tmp" TEMP="$runtime/tmp"
export XDG_CACHE_HOME="$runtime/cache" HF_HOME="${HF_HOME:-$runtime/hf}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-${TOFU_CACHE_DIR:-${TOFU_DATA_DIR:-$repo_dir}/.hf_cache}}"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export TOKENIZERS_PARALLELISM=false CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONHASHSEED=42
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export PYTHONPATH="$repo_dir/src:$repo_dir/scripts${PYTHONPATH:+:$PYTHONPATH}"
python_bin="${PYTHON:-$repo_dir/.venv/bin/python}"
model="${MODEL:-$repo_dir/models/tofu_Llama-3.1-8B-Instruct_full}"
loc_args=(--model "$model" --output-dir "$localization" --steps "${LOC_STEPS:-2000}"
  --warmup-steps "${LOC_WARMUP:-200}" --max-seq-length "${MAX_LENGTH:-384}"
  --edge-sparsity "${EDGE_SPARSITY:-0.97}" --node-sparsity "${NODE_SPARSITY:-0.72}"
  --edge-lr "${EDGE_LR:-0.01}" --node-lr "${NODE_LR:-1.0}"
  --reg-edge-lr "${REG_EDGE_LR:-0.01}" --reg-node-lr "${REG_NODE_LR:-1.0}")
if [[ "${ACTIVATION_OFFLOAD:-1}" == 1 ]]; then loc_args+=(--activation-offload); fi
train_args=(--model "$model" --output-dir "$output" --localization-dir "$localization"
  --save-delta-ua "${SAVE_DELTA_UA:-0.60}" --epochs "${EPOCHS:-6}" --learning-rate "${LR:-1e-5}" --grad-accum "${ACCUM:-8}"
  --retain-weight "${RETAIN_W:-1.0}" --max-seq-length "${MAX_LENGTH:-384}"
  --early-stop-ua "${STOP_UA:--1}"
  --eval-batch-size "${EVAL_BATCH:-1}" --phase-b "${PHASE_B:-multi}"
  --first-stage-mask "${FIRST_STAGE_MASK:-paper}"
  --optimizer-device "${OPTIMIZER_DEVICE:-cpu}")
if [[ "$stage" == preflight ]]; then
  "$python_bin" -B scripts/localize_tofu_clue.py "${loc_args[@]}" --dry-run "$@"
  exec "$python_bin" -B scripts/run_tofu_clue_v4.py "${train_args[@]}" --data-preflight
fi
if [[ "$stage" == all || "$stage" == train ]]; then
  if [[ -e "$output" || -e "$output.log" ]]; then echo "Choose a new TAG/OUTPUT: $output" >&2; exit 1; fi
fi
if [[ "$stage" == all || "$stage" == localize ]]; then
  if [[ -e "$localization" || -e "$localization.log" ]]; then echo "Choose a new LOCALIZATION: $localization" >&2; exit 1; fi
  "$python_bin" -B scripts/run_tofu_clue_v4.py "${train_args[@]}" --data-preflight
  mkdir -p "$(dirname "$localization")"
  "$python_bin" -B -u scripts/localize_tofu_clue.py "${loc_args[@]}" "$@" 2>&1 | tee "$localization.log"
fi
if [[ "$stage" == all || "$stage" == train ]]; then
  mkdir -p "$(dirname "$output")"
  "$python_bin" -B -u scripts/run_tofu_clue_v4.py "${train_args[@]}" "$@" 2>&1 | tee "$output.log"
fi
