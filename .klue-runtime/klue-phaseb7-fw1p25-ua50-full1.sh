#!/usr/bin/env bash
set -euo pipefail
cd /data/unlearning/yichen/open-unlearning
runtime="$PWD/.klue-runtime"
export HOME="$runtime/home" TMPDIR="$runtime/tmp" TMP="$runtime/tmp" TEMP="$runtime/tmp"
export XDG_CACHE_HOME="$runtime/cache" XDG_CONFIG_HOME="$runtime/home/.config"
export HF_HOME="$runtime/hf" HF_HUB_CACHE="$runtime/hf/hub" HF_DATASETS_CACHE="$PWD/.forget01-runtime/hf/datasets"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8 MPLBACKEND=Agg

export CUDA_DEVICE_ORDER=PCI_BUS_ID
output="$PWD/results/tofu_klue_forget05_v4_phase_b7_lr2e5_fw1p25_ua50_full1_seed42"
common=(--phase-b-scu-views --output-dir "$output" --epochs 150 --learning-rate 2e-5
        --batch-size 4 --seed 42 --top-frac 0.15 --forget-weight 1.25 --retain-weight 1.0
        --early-stop-ua 0.33 --eval-every 1 --eval-start-epoch 0 --full-eval-every 1
        --full-eval-start-ua 0.50 --full-eval-inclusive --mu-monitor-threshold 0.90)
if [[ "${1:-}" == --dry-run ]]; then
    CUDA_VISIBLE_DEVICES="" exec .venv/bin/python -B scripts/run_tofu_klue_unified.py "${common[@]}" --dry-run
fi
[[ ! -e "$output/run_manifest.json" ]]
gpu="$(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits |
    awk -F, '$2+0 == 0 && $3+0 == 0 && !found { print $1+0; found=1 }')"
if [[ -z "$gpu" ]]; then
    printf 'No idle GPU found.\n' >&2
    exit 1
fi
export CUDA_VISIBLE_DEVICES="$gpu"
printf 'Starting KLUE Phase B seven-view on GPU %s\n' "$gpu"
exec .venv/bin/python -B -u scripts/run_tofu_klue_unified.py "${common[@]}"
