#!/usr/bin/env bash
# DEPN K_I probe on Llama-3.2-1B FaithUn memorized
set -euo pipefail
cd /root/autodl-tmp/topology_forgetting/Ethos/MU_KD
if [ -f /root/autodl-tmp/topology_forgetting/venv/bin/activate ]; then
  # shellcheck disable=SC1091
  . /root/autodl-tmp/topology_forgetting/venv/bin/activate
fi
export PYTHONUNBUFFERED=1
MEMORIZED="${MEMORIZED:-./checkpoints/tofu/unlearned/faithun_lora_memorized}"
FAITHUN="${FAITHUN:-/root/autodl-tmp/topology_forgetting/Ethos/faithun/dataset/FaithUn_Dataset.json}"
mkdir -p results/autodl

echo "======== hop1 (QL paraphrases) ========"
python -u probe_depn_ki.py \
  --model "$MEMORIZED" \
  --faithun "$FAITHUN" \
  --query_source hop1 \
  --n_queries 3 \
  --top_frac 0.05 \
  --max_facts 33 \
  --out results/autodl/probe_depn_ki_1b_hop1.json

echo "======== en_para (training-aligned) ========"
python -u probe_depn_ki.py \
  --model "$MEMORIZED" \
  --faithun "$FAITHUN" \
  --query_source en_para \
  --n_queries 3 \
  --top_frac 0.05 \
  --max_facts 33 \
  --out results/autodl/probe_depn_ki_1b_en_para.json

echo "[probe_depn_ki] DONE"
