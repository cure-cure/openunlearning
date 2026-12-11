#!/bin/bash
# 1B fair, short train: same robust top-5% mcqa_min as the 150-epoch run.
# Stop when in-loop MCQA UA <= 0.55, and never go past 30 epochs.
set +e
if [ -f /root/autodl-tmp/topology_forgetting/venv/bin/activate ]; then
  . /root/autodl-tmp/topology_forgetting/venv/bin/activate
fi
cd /root/autodl-tmp/topology_forgetting/Ethos/MU_KD || exit 1

FAITHUN="${FAITHUN:-/root/autodl-tmp/topology_forgetting/faithun/dataset/FaithUn_Dataset.json}"
MEMORIZED=./checkpoints/tofu/unlearned/faithun_lora_memorized
if [ ! -d "$MEMORIZED" ]; then
  echo "[mcqa_min_1b_short] missing model $MEMORIZED"
  exit 1
fi
mkdir -p ./results/autodl ./logs
echo "[mcqa_min_1b_short] host=$(hostname) date=$(date -Is) model=$MEMORIZED"
nvidia-smi -L 2>/dev/null || true
df -h /root/autodl-tmp | tail -1

TAG=exp_scu_mcqa_min_robust_1b_short
OUT="./checkpoints/tofu/unlearned/${TAG}"
rm -rf "$OUT"
python run_tofu_pipeline.py \
  --stage scl_faithun --stage eval_faithun \
  --model_name "$MEMORIZED" \
  --faithun_json "$FAITHUN" \
  --kluepaper_top_frac 0.05 \
  --kluepaper_lr 1e-5 \
  --kluepaper_num_epochs 30 \
  --kluepaper_forget_weight 0.7 \
  --kluepaper_retain_weight 1.0 \
  --kluepaper_early_stop_ua 0.55 \
  --kluepaper_early_stop_metric mcqa \
  --kluepaper_fixed_mask \
  --scl_query_mode en_para \
  --scl_forget_exclude_base \
  --scl_mcqa_min \
  --scl_mcqa_forget \
  --scl_gate_power 1.0 \
  --scl_early_stop_query en_rephrase \
  --seed 42 \
  --kluepaper_output_dir "$OUT" \
  --eval_faithun_path "$OUT"
ec=$?
echo "[mcqa_min_1b_short] ${TAG} exit=$ec"
if [ -f "$OUT/faithun_eval.json" ]; then
  cp -f "$OUT/faithun_eval.json" "./results/autodl/${TAG}_faithun_eval.json"
  python - <<PY
import json
p="./results/autodl/${TAG}_faithun_eval.json"
m=json.load(open(p,encoding="utf-8"))
m["tag"]="${TAG}"
m["method"]="scu_mcqa_min"
m["model"]="llama32_1b"
m["compose"]="robust top5%; stop when mcqa UA<=0.55; cap 30ep"
m["protocol"]="fair_1b_robust_short_early055"
json.dump(m, open(p,"w",encoding="utf-8"), indent=2)
print({k: m.get(k) for k in ["UA_faithun","UA_para_faithun","TA_faithun","SA_faithun","Score_faithun"]})
PY
fi
rm -rf "$OUT"
df -h /root/autodl-tmp | tail -1
echo "[mcqa_min_1b_short] DONE date=$(date -Is)"
exit $ec
