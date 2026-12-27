#!/usr/bin/env bash
# GPU=0 LR=1.5e-5 EPOCHS=6 bash scripts/launch_tofu_ql_ratio_v4.sh canonical
set -euo pipefail
repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_dir"
phase_b="${1:-canonical}"
if [[ $# -gt 0 ]]; then shift; fi
case "$phase_b" in
  canonical|seven|multi) ;;
  *) printf 'First argument must be canonical, seven or multi.\n' >&2; exit 2 ;;
esac
dry_run=0
for arg in "$@"; do
  if [[ "$arg" == --dry-run ]]; then dry_run=1; fi
done
if [[ "$dry_run" == 1 ]]; then
  export CUDA_VISIBLE_DEVICES=""
else
  : "${GPU:?Set GPU to the server GPU index explicitly}"
  export CUDA_VISIBLE_DEVICES="$GPU"
fi
python_bin="${PYTHON:-$repo_dir/.venv/bin/python}"
run_tag="${TAG:-$(date -u +%Y%m%dT%H%M%S)_$$}"
method="${METHOD:-ql_ratio_soft}"
output="${OUTPUT:-$repo_dir/results/tofu_forget05_v4_${method}_phaseb_${phase_b}_${run_tag}}"
runtime_dir="$repo_dir/.ql-ratio-runtime/$run_tag"
mkdir -p "$runtime_dir/tmp" "$runtime_dir/cache" "$runtime_dir/config" "$runtime_dir/hf"
export TMPDIR="$runtime_dir/tmp" TMP="$runtime_dir/tmp" TEMP="$runtime_dir/tmp"
export XDG_CACHE_HOME="$runtime_dir/cache" XDG_CONFIG_HOME="$runtime_dir/config"
export HF_HOME="${HF_HOME:-$runtime_dir/hf}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME/hub}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-${TOFU_CACHE_DIR:-${TOFU_DATA_DIR:-$repo_dir}/.hf_cache}}"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}" MPLBACKEND=Agg
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTHONPATH="$repo_dir/src:$repo_dir/scripts${PYTHONPATH:+:$PYTHONPATH}"
args=(
  --method "$method" --phase-b-views "$phase_b"
  --epochs "${EPOCHS:-6}" --learning-rate "${LR:-1.5e-5}"
  --forget-weight "${FORGET_W:-0.8}" --retain-weight "${RETAIN_W:-1.2}"
  --retain-gate "${RETAIN_GATE:-complement}"
  --retain-sampling "${RETAIN_SAMPLING:-sequential}"
  --eval-batch-size "${EVAL_BATCH:-4}" --active-selection v4
  --no-eval-baseline --no-save-full-model --output-dir "$output"
)
if [[ "$dry_run" == 1 ]]; then
  exec "$python_bin" -B -u scripts/run_tofu_ql_ratio_v4.py "${args[@]}" "$@"
fi
if [[ -e "$output" || -e "$output.log" ]]; then
  printf 'Output or log already exists; choose a new TAG or OUTPUT: %s\n' "$output" >&2
  exit 1
fi
mkdir -p "$(dirname "$output")"
printf 'GPU=%s output=%s log=%s.log\n' "$GPU" "$output" "$output"
"$python_bin" -B -u scripts/run_tofu_ql_ratio_v4.py "${args[@]}" "$@" 2>&1 | tee "$output.log"
