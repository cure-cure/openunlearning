#!/usr/bin/env bash
# Match zip's retain gate, retain sampling and active rule; keep TOFU v4 evaluation.
set -euo pipefail
repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export METHOD=ql_ratio_soft RETAIN_GATE=complement RETAIN_SAMPLING=pool-head
export EPOCHS="${EPOCHS:-50}"
export TAG="${TAG:-ratio_archive_b7_$(date -u +%Y%m%dT%H%M%S)_$$}"
export OUTPUT="${OUTPUT:-$repo_dir/results/tofu_forget05_ql_ratio_soft_archive_phasea6_phaseb7_${TAG}}"
# Last flags enforce this preset even if generic options are passed by callers.
exec bash "$repo_dir/scripts/launch_tofu_ql_ratio_v4.sh" seven "$@" \
  --method ql_ratio_soft --phase-b-views seven \
  --retain-gate complement --retain-sampling pool-head --active-selection archive \
  --early-stop-ua "${STOP_UA:-0.33}" --no-eval-baseline --no-save-full-model
