#!/usr/bin/env bash
# QL three localizers (Dai IG / SIG / AMIG) K_I probe on 3B memorized
set -euo pipefail
cd /root/autodl-tmp/topology_forgetting/Ethos/MU_KD
if [ -f /root/autodl-tmp/topology_forgetting/venv/bin/activate ]; then
  # shellcheck disable=SC1091
  . /root/autodl-tmp/topology_forgetting/venv/bin/activate
fi
export PYTHONUNBUFFERED=1
MEMORIZED="${MEMORIZED_3B:-./checkpoints/tofu/unlearned/faithun_3b_memorized}"
FAITHUN="${FAITHUN:-/root/autodl-tmp/topology_forgetting/Ethos/faithun/dataset/FaithUn_Dataset.json}"
mkdir -p results/autodl

python -u probe_ql_three_localizers.py \
  --model "$MEMORIZED" \
  --faithun "$FAITHUN" \
  --n_queries 3 \
  --max_facts 33 \
  --n_steps 10 \
  --thr_ratio 0.1 \
  --top_frac 0.05 \
  --methods dai,sig,amig \
  --out results/autodl/probe_ql_three_localizers_3b_hop1.json

echo "[probe_ql_three_3b] DONE"
