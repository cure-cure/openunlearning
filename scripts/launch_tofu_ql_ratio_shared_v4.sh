#!/usr/bin/env bash
# QL-Ratio-Soft: unchanged Phase A six views; v4/shared Phase B seven views.
set -euo pipefail
repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export METHOD=ql_ratio_soft RETAIN_GATE=shared RETAIN_SAMPLING=sequential
export EPOCHS="${EPOCHS:-50}"
export TAG="${TAG:-ratio_shared_b7_$(date -u +%Y%m%dT%H%M%S)_$$}"
export OUTPUT="${OUTPUT:-$repo_dir/results/tofu_forget05_v4_ql_ratio_soft_shared_phasea6_phaseb7_${TAG}}"
# Fixed protocol flags come last so generic CLI options cannot silently change
# the identity of this preset. LR/weights/epochs remain configurable as before.
exec bash "$repo_dir/scripts/launch_tofu_ql_ratio_v4.sh" seven "$@" \
  --method ql_ratio_soft --phase-b-views seven \
  --retain-gate shared --retain-sampling sequential --active-selection v4 \
  --early-stop-ua "${STOP_UA:-0.30}" --no-eval-baseline --no-save-full-model
