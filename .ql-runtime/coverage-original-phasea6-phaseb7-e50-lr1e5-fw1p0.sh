#!/usr/bin/env bash
set -euo pipefail
cd /data/unlearning/yichen/open-unlearning
runtime="$PWD/.ql-runtime"
output="$PWD/results/tofu_forget05_v4_ql_coverage_original_phasea6_phaseb7_e50_lr1e5_fw1p0_seed42"
export HOME="$runtime/home" TMPDIR="$runtime/tmp" TMP="$runtime/tmp" TEMP="$runtime/tmp"
export XDG_CACHE_HOME="$runtime/cache" XDG_CONFIG_HOME="$runtime/home/.config"
export HF_HOME="$runtime/hf" HF_HUB_CACHE="$runtime/hf/hub" HF_DATASETS_CACHE="$PWD/.forget01-runtime/hf/datasets"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8 MPLBACKEND=Agg
export CUDA_DEVICE_ORDER=PCI_BUS_ID
find_idle_gpu() {
    nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits |
        awk -F, '$2+0 == 0 && $3+0 == 0 && !found { print $1+0; found=1 }'
}
printf '[%s] Waiting for an unused GPU (0 MiB and 0%% utilization).\n' "$(date -u +%FT%TZ)"
if [[ "${1:-}" == --dry-run ]]; then
    export CUDA_VISIBLE_DEVICES=""
else
until gpu="$(find_idle_gpu)" && [[ -n "$gpu" ]]; do
    sleep 30
done
export CUDA_VISIBLE_DEVICES="$gpu"
printf '[%s] Starting QL-Coverage on GPU %s.\n' "$(date -u +%FT%TZ)" "$gpu"
fi
exec .venv/bin/python -B -u scripts/run_tofu_ql_coverage_v4.py --method ql_coverage \
    --output-dir "$output" --early-stop-ua 0.33 --mu-monitor-threshold 0.85 \
    --epochs 50 --learning-rate 1e-5 --forget-weight 1.0 --phase-a-views tofu6 --phase-b-scu-views \
    --retain-sampling pool-head --retain-gate complement --active-selection archive --eval-baseline "$@"
