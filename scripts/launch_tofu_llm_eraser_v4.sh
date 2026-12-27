#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
stage="${1:-preflight}"
if [[ $# -gt 0 ]]; then shift; fi
case "$stage" in
  preflight) export CUDA_VISIBLE_DEVICES="" ;;
  train) export CUDA_VISIBLE_DEVICES="${GPU:?Set GPU to the available server device}" ;;
  *) echo "Expected preflight or train" >&2; exit 2 ;;
esac

export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export TOKENIZERS_PARALLELISM=false PYTHONHASHSEED=42 CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTHONPATH="$PWD/src:$PWD/scripts${PYTHONPATH:+:$PYTHONPATH}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-${TOFU_CACHE_DIR:-${TOFU_DATA_DIR:-$PWD}/.hf_cache}}"
python_bin="${PYTHON:-$PWD/.venv/bin/python}"
mode="${PHASE_B:-multi}"
tag="${TAG:-$(date -u +%Y%m%dT%H%M%S)_$$}"
output="${OUTPUT:-$PWD/results/tofu_llm_eraser_forget05_v4_${mode}_$tag}"
args=(--model "${MODEL:-$PWD/models/tofu_Llama-3.1-8B-Instruct_full}"
  --views "${VIEWS:-${TOFU_DATA_DIR:-$PWD}/data/tofu_query_expansion/formal_200_v1}"
  --phase-b "$mode" --output-dir "$output"
  --learning-rate "${LR:-1e-4}" --rank "${RANK_LORA:-8}"
  --batch-size "${BATCH:-4}" --microbatch "${MICROBATCH:-2}"
  --epochs-per-round "${EPOCHS_PER_ROUND:-2}" --max-length "${MAX_LENGTH:-256}"
  --eval-batch "${EVAL_BATCH:-1}")
if [[ "$stage" == preflight ]]; then
  exec "$python_bin" -B scripts/run_tofu_llm_eraser_v4.py "${args[@]}" --preflight "$@"
fi
if [[ -e "$output" || -e "$output.log" ]]; then
  echo "Choose a new TAG or OUTPUT directory" >&2
  exit 1
fi
mkdir -p "$(dirname "$output")"
"$python_bin" -B -u scripts/run_tofu_llm_eraser_v4.py "${args[@]}" "$@" 2>&1 | tee "$output.log"
