#!/usr/bin/env bash
# Protocol-A: QL-aligned CS (relaxed) + static 0.1/0.3 + Otsu + IG m=20
# Run 1B then 3B on FaithUn memorized checkpoints.
set -euo pipefail
cd /root/autodl-tmp/topology_forgetting/Ethos/MU_KD
if [ -f /root/autodl-tmp/topology_forgetting/venv/bin/activate ]; then
  # shellcheck disable=SC1091
  . /root/autodl-tmp/topology_forgetting/venv/bin/activate
fi
export PYTHONUNBUFFERED=1
FAITHUN="${FAITHUN:-/root/autodl-tmp/topology_forgetting/Ethos/faithun/dataset/FaithUn_Dataset.json}"
MEM1B="${MEMORIZED:-./checkpoints/tofu/unlearned/faithun_lora_memorized}"
MEM3B="${MEMORIZED_3B:-./checkpoints/tofu/unlearned/faithun_3b_memorized}"
mkdir -p results/autodl

echo "======== Protocol-A 1B ========"
python -u probe_ql_three_localizers.py \
  --protocol A \
  --model "$MEM1B" \
  --faithun "$FAITHUN" \
  --n_queries 3 \
  --max_facts 33 \
  --n_steps 20 \
  --thr_ratio 0.1 \
  --top_frac 0.05 \
  --methods dai,sig,amig \
  --out results/autodl/probe_ql_protocolA_1b_hop1.json

echo "======== Protocol-A 3B ========"
python -u probe_ql_three_localizers.py \
  --protocol A \
  --model "$MEM3B" \
  --faithun "$FAITHUN" \
  --n_queries 3 \
  --max_facts 33 \
  --n_steps 20 \
  --thr_ratio 0.1 \
  --top_frac 0.05 \
  --methods dai,sig,amig \
  --out results/autodl/probe_ql_protocolA_3b_hop1.json

echo "[probe_ql_protocolA] DONE"
