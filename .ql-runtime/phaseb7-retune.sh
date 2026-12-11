#!/usr/bin/env bash
set -euo pipefail
runtime="$PWD/.ql-runtime"
export HOME="$runtime/home" TMPDIR="$runtime/tmp" TMP="$runtime/tmp" TEMP="$runtime/tmp"
export XDG_CACHE_HOME="$runtime/cache" XDG_CONFIG_HOME="$runtime/home/.config"
export HF_HOME="$runtime/hf" HF_HUB_CACHE="$runtime/hf/hub" HF_DATASETS_CACHE="$PWD/.forget01-runtime/hf/datasets"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8 MPLBACKEND=Agg

common=(--method ql_coverage --active-selection v4 --retain-gate shared --phase-b-scu-views
        --learning-rate 1.5e-5 --epochs 8 --early-stop-ua 0.33 --mu-monitor-threshold 0.85)
if [[ "${1:-}" == --dry-run ]]; then
    exec .venv/bin/python -B scripts/run_tofu_ql_coverage_v4.py "${common[@]}" --forget-weight 0.3 --dry-run
fi
gpu="$1"
export CUDA_VISIBLE_DEVICES="$gpu"

run_trial() {
    local weight="$1" output="$2"
    printf '%s Starting forget_weight=%s output=%s\n' "$(date -u +%FT%TZ)" "$weight" "$output"
    .venv/bin/python -B -u scripts/run_tofu_ql_coverage_v4.py "${common[@]}" \
        --forget-weight "$weight" --output-dir "$output"
}

prefix="$PWD/results/tofu_ql_coverage_forget05_v4_shared_phaseb7_lr1p5e5_e8"
first="${prefix}_fw0p3_seed42"
run_trial 0.3 "$first"

next_weight="$(.venv/bin/python -B - "$first/periodic_eval.json" <<'PY'
import json
from pathlib import Path
import sys

rows = json.loads(Path(sys.argv[1]).read_text())
accuracies = [row["summary"]["UA"]["accuracy"] for row in rows if row["epoch"] > 0]
if not accuracies:
    raise RuntimeError("First trial did not produce a completed evaluation")
if any(0.30 <= ua <= 0.50 for ua in accuracies):
    print("done")
elif min(accuracies) < 0.30:
    print("0.2")
else:
    print("0.35")
PY
)"
if [[ "$next_weight" == done ]]; then
    printf '%s First trial hit the 30–50%% UA window.\n' "$(date -u +%FT%TZ)"
else
    printf '%s First trial missed the window. Second trial forget_weight=%s.\n' "$(date -u +%FT%TZ)" "$next_weight"
    run_trial "$next_weight" "${prefix}_fw${next_weight/./p}_seed42"
fi
