#!/usr/bin/env bash
set -euo pipefail

repo_root="${1:?repo root is required}"
run_dir="${2:?run directory is required}"
train_pid="${3:?training pid is required}"
end_epoch="${4:-150}"
epoch_interval="${5:-3}"

cd "$repo_root"
results_dir="$run_dir/milestone_evals"
mkdir -p "$results_dir"

for epoch in $(seq "$epoch_interval" "$epoch_interval" "$end_epoch"); do
  snapshot="$run_dir/.milestone-epoch-$epoch"
  output="$results_dir/epoch-$(printf '%03d' "$epoch").json"

  if [[ -s "$output" ]]; then
    continue
  fi

  checkpoint=""
  while [[ -z "$checkpoint" ]]; do
    latest_checkpoint=$(find "$run_dir" -maxdepth 1 -type d -name 'checkpoint-*' -print | sort -V | tail -n 1)
    if [[ -n "$latest_checkpoint" && -s "$latest_checkpoint/model.safetensors" && -s "$latest_checkpoint/trainer_state.json" ]]; then
      saved_epoch=$(grep -o '"epoch": [0-9.]*' "$latest_checkpoint/trainer_state.json" | tail -n 1 | awk '{printf "%.0f", $2}')
      if [[ "$saved_epoch" -eq "$epoch" ]]; then
        checkpoint="$latest_checkpoint"
      elif [[ "$saved_epoch" -gt "$epoch" ]]; then
        printf 'missed exact epoch %s; latest checkpoint is epoch %s\n' "$epoch" "$saved_epoch" >&2
        break
      fi
    fi

    if ! kill -0 "$train_pid" 2>/dev/null; then
      printf 'training ended before checkpoint for epoch %s\n' "$epoch"
      exit 0
    fi
    sleep 2
  done

  if [[ -z "$checkpoint" ]]; then
    continue
  fi

  rm -rf "$snapshot"
  cp -al "$checkpoint" "$snapshot"

  HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
    .venv/bin/python scripts/eval_ethos_tofu_mcqa.py \
      --model "$snapshot" --output "$output" \
      --batch-size 16 --max-length 256 --seed 42

  rm -rf "$snapshot"
  printf 'epoch %s evaluation saved to %s\n' "$epoch" "$output"
done
