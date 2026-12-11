#!/usr/bin/env bash
set -euo pipefail
cd /data/unlearning/yichen/open-unlearning
runtime="$PWD/.ql-runtime"
export HOME="$runtime/home" TMPDIR="$runtime/tmp" TMP="$runtime/tmp" TEMP="$runtime/tmp"
export XDG_CACHE_HOME="$runtime/cache" XDG_CONFIG_HOME="$runtime/home/.config"
export HF_HOME="$runtime/hf" HF_HUB_CACHE="$runtime/hf/hub" HF_DATASETS_CACHE="$PWD/.forget01-runtime/hf/datasets"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8 MPLBACKEND=Agg

export CUDA_DEVICE_ORDER=PCI_BUS_ID
output="$PWD/results/tofu_ql_coverage_forget05_v4_shared_phasea6_phaseb7_lr1p5e5_e50_fw0p25_epoch2lr7p5e6_seed42"
common=(--method ql_coverage --active-selection v4 --retain-gate shared --retain-sampling sequential
        --phase-a-views tofu6 --phase-b-scu-views --learning-rate 1.5e-5 --epoch2-learning-rate 7.5e-6 --forget-weight 0.25
        --epochs 50 --early-stop-ua 0.33 --mu-monitor-threshold 0.85 --output-dir "$output")
if [[ "${1:-}" == --dry-run ]]; then
    CUDA_VISIBLE_DEVICES="" exec .venv/bin/python -B scripts/run_tofu_ql_coverage_v4.py "${common[@]}" --dry-run
fi
gpu="$(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits |
    awk -F, '$1+0 == 1 && $2+0 == 0 && $3+0 == 0 && !found { print $1+0; found=1 }')"
if [[ -z "$gpu" ]]; then
    printf 'No idle GPU found.\n' >&2
    exit 1
fi
export CUDA_VISIBLE_DEVICES="$gpu"
printf 'Starting v4 QL-Coverage shared on GPU %s\n' "$gpu"
exec .venv/bin/python -B -u scripts/run_tofu_ql_coverage_v4.py "${common[@]}"
