#!/usr/bin/env bash
set -euo pipefail
repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_dir"
split="${1:?First argument: forget01 or forget10}"
shift
case "$split" in forget01|forget10) ;; *) echo 'Expected forget01 or forget10' >&2; exit 2;; esac
dry_run=0
for arg in "$@"; do [[ "$arg" != --dry-run ]] || dry_run=1; done
if [[ "$dry_run" == 1 ]]; then
  export CUDA_VISIBLE_DEVICES=""
else
  : "${GPU:?Set GPU to an available server GPU index}"
  export CUDA_VISIBLE_DEVICES="$GPU"
fi
tag="${TAG:-$(date -u +%Y%m%dT%H%M%S)_$$}"
output="${OUTPUT:-$repo_dir/results/tofu_klue_${split}_v4_phaseb7_${tag}}"
runtime="$repo_dir/.klue-runtime/$tag"
mkdir -p "$runtime/tmp" "$runtime/cache" "$runtime/config" "$runtime/hf"
export TMPDIR="$runtime/tmp" TMP="$runtime/tmp" TEMP="$runtime/tmp"
export XDG_CACHE_HOME="$runtime/cache" XDG_CONFIG_HOME="$runtime/config"
export HF_HOME="${HF_HOME:-$runtime/hf}" HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-${TOFU_CACHE_DIR:-${TOFU_DATA_DIR:-$repo_dir}/.hf_cache}}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME/hub}"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export TOKENIZERS_PARALLELISM=false CUDA_DEVICE_ORDER=PCI_BUS_ID MPLBACKEND=Agg
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export PYTHONPATH="$repo_dir/src:$repo_dir/scripts${PYTHONPATH:+:$PYTHONPATH}"
python_bin="${PYTHON:-$repo_dir/.venv/bin/python}"
args=(--forget-split "$split" --output-dir "$output"
  --epochs "${EPOCHS:-150}" --learning-rate "${LR:-2e-5}"
  --batch-size "${BATCH:-4}" --eval-batch-size "${EVAL_BATCH:-4}"
  --max-seq-length "${MAX_LENGTH:-256}" --top-frac "${TOP_FRAC:-0.15}"
  --forget-weight "${FORGET_W:-1.25}" --retain-weight "${RETAIN_W:-1.0}"
  --full-eval-start-ua "${FULL_UA:-0.55}" --early-stop-ua "${STOP_UA:-0.33}"
  --mu-monitor-threshold "${MU_MIN:-0.90}")
if [[ "$dry_run" == 1 ]]; then
  exec "$python_bin" -B -u scripts/run_tofu_klue_multisplit_v4.py "${args[@]}" "$@"
fi
if [[ -e "$output" || -e "$output.log" ]]; then
  echo "Output exists; choose a new TAG: $output" >&2; exit 1
fi
mkdir -p "$(dirname "$output")"
echo "GPU=$GPU output=$output log=$output.log"
"$python_bin" -B -u scripts/run_tofu_klue_multisplit_v4.py "${args[@]}" "$@" 2>&1 | tee "$output.log"
