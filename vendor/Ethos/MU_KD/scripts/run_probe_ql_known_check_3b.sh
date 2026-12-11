#!/bin/bash
# Audit pretrained 3B memory on FaithUn retain+test hop1 (no shutdown).
set +e
if [ -f /root/autodl-tmp/topology_forgetting/venv/bin/activate ]; then
  . /root/autodl-tmp/topology_forgetting/venv/bin/activate
fi
cd /root/autodl-tmp/topology_forgetting/Ethos/MU_KD || exit 1
BASE="${BASE_3B:-/root/autodl-tmp/models/Qwen2.5-3B-Instruct}"
FAITHUN="${FAITHUN:-/root/autodl-tmp/topology_forgetting/faithun/dataset/FaithUn_Dataset.json}"
mkdir -p ./results/autodl
python -u probe_ql_known_check.py \
  --model "$BASE" \
  --faithun "$FAITHUN" \
  --pool retain,test \
  --n_queries 3 \
  --min_known 2 \
  --max_facts 33 \
  --out results/autodl/probe_ql_known_check_3b_base.json
echo "[known_check] exit=$? date=$(date -Is)"
