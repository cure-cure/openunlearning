#!/usr/bin/env bash
# FaithUn 6-round A/B: QL-Coverage / QL-Quorum / original MCQA-min.
#   METHOD=ql_coverage    (new)  bash scripts/run_faithun_ql_vs_min.sh
#   METHOD=ql_quorum      (new)  METHOD=ql_quorum bash scripts/run_faithun_ql_vs_min.sh
#   METHOD=mcqa_min_klue  (orig) METHOD=mcqa_min_klue bash scripts/run_faithun_ql_vs_min.sh
# Full layers 0..31, EPOCHS=6, early-stop disabled for a clean 6-round comparison.
set -euo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=8
export MPLBACKEND=Agg

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT/MU_KD"
PYTHON="${PYTHON:-/root/miniconda3/bin/python}"
MODEL="${MODEL:-/root/autodl-tmp/models/Meta-Llama-3.1-8B-Instruct}"
FAITHUN="${FAITHUN:-$ROOT/faithun/dataset/FaithUn_Dataset.json}"

METHOD="${METHOD:-ql_coverage}"
EPOCHS="${EPOCHS:-6}"
EVAL_EVERY="${EVAL_EVERY:-1}"
RELOCALIZE_EVERY="${RELOCALIZE_EVERY:-1}"
LAYER_LO="${LAYER_LO:-0}"
LAYER_HI="${LAYER_HI:-31}"
RETAIN_HARD="${RETAIN_HARD:-0.5}"
PER_QUERY_RATIO="${PER_QUERY_RATIO:-2.0}"
PRIVATE_FRAC="${PRIVATE_FRAC:-0.25}"
MIN_QUORUM="${MIN_QUORUM:-2.0}"
STOP_SA="${STOP_SA:-0.4}"
STOP_UA="${STOP_UA:-0}"
SA_RETAIN="${SA_RETAIN:-1}"
STOP_UA_PLATEAU_DELTA="${STOP_UA_PLATEAU_DELTA:-0.02}"
STOP_UA_PLATEAU_ROUNDS="${STOP_UA_PLATEAU_ROUNDS:-3}"

case "$METHOD" in
  ql_coverage)     SEL="--scl_ql_coverage" ;;
  ql_quorum)       SEL="--scl_ql_quorum" ;;
  ql_anchored)     SEL="--scl_ql_anchored" ;;
  mcqa_min_klue)   SEL="--scl_mcqa_min_klue" ;;
  *) echo "METHOD must be ql_coverage, ql_quorum, ql_anchored or mcqa_min_klue" >&2; exit 2 ;;
esac

if [ "$SA_RETAIN" = "1" ]; then
  SA_FLAG="--scl_same_answer_retain"
else
  SA_FLAG="--no-scl_same_answer_retain"
fi

TAG="${TAG:-faithun_${METHOD}_e${EPOCHS}_$(date +%Y%m%d_%H%M%S)}"
RESULT_DIR="$ROOT/MU_KD/results/autodl/$TAG"
OUT="${OUTPUT_BASE:-$ROOT/MU_KD/checkpoints}/$TAG"
mkdir -p "$RESULT_DIR" "$ROOT/MU_KD/logs"
LOG="$ROOT/MU_KD/logs/$TAG.log"
exec > >(tee -a "$LOG") 2>&1
trap 'ec=$?; echo "exit=$ec end=$(date -Is)"; printf "%s\n" "$ec" > "$RESULT_DIR/exit_code.txt"' EXIT

echo "tag=$TAG method=$METHOD start=$(date -Is)"
echo "layer_range=$LAYER_LO..$LAYER_HI epochs=$EPOCHS eval_every=$EVAL_EVERY relocalize_every=$RELOCALIZE_EVERY lr=${LR:-3e-5} forget_w=${FORGET_W:-0.8}"
test -s "$MODEL/model.safetensors.index.json"
test ! -e "$OUT"
nvidia-smi
df -h /root/autodl-tmp /dev/shm

if [ ! -f "$RESULT_DIR/base_faithun_eval.json" ]; then
  if [ -f "$MODEL/faithun_eval.json" ]; then
    cp "$MODEL/faithun_eval.json" "$RESULT_DIR/base_faithun_eval.json"
    echo "baseline reused from $MODEL/faithun_eval.json"
  else
    "$PYTHON" -u run_tofu_pipeline.py \
      --stage eval_faithun --model_name "$MODEL" \
      --eval_faithun_path "$MODEL" --faithun_json "$FAITHUN" --seed 42
    cp "$MODEL/faithun_eval.json" "$RESULT_DIR/base_faithun_eval.json"
  fi
fi

ARGS=(
  --stage scl_faithun --stage eval_faithun
  --model_name "$MODEL" --faithun_json "$FAITHUN"
  --kluepaper_output_dir "$OUT" --eval_faithun_path "$OUT"
  --kluepaper_top_frac 0.05
  --kluepaper_lr "${LR:-3e-5}" --kluepaper_num_epochs "$EPOCHS"
  --kluepaper_forget_weight "${FORGET_W:-0.8}" --kluepaper_retain_weight "${RETAIN_W:-1.2}"
  --kluepaper_early_stop_ua -1 --kluepaper_early_stop_metric mcqa
  --kluepaper_masked_column_adamw --kluepaper_batch_size 1
  --kluepaper_legacy_method
  --scl_query_mode en_para "$SEL" --scl_global_topk
  --scl_mcqa_lambda 1.0
  --scl_ql_retain_hard_frac "$RETAIN_HARD"
  --scl_ql_quorum_per_query_ratio "$PER_QUERY_RATIO"
  --scl_ql_anchored_min_quorum "$MIN_QUORUM"
  --scl_ql_anchored_private_frac "$PRIVATE_FRAC"
  --scl_mcqa_forget --scl_mcqa_distractor_weight 1.0
  --scl_retain_gate complement --scl_selector_allow_complement
  --scl_mcqa_retain "$SA_FLAG"
  --no-scl_gradient_conflict --scl_forget_grad_ratio_cap 0
  --scl_intra_epoch_eval_steps 0
  --scl_epoch_eval_every "$EVAL_EVERY"
  --scl_relocalize_every "$RELOCALIZE_EVERY"
  --scl_early_stop_query base
  --scl_stop_ua_below "$STOP_UA" --scl_stop_sa_below "$STOP_SA"
  --scl_stop_ua_plateau_delta "$STOP_UA_PLATEAU_DELTA" --scl_stop_ua_plateau_rounds "$STOP_UA_PLATEAU_ROUNDS"
  --scl_train_canonical
  --scl_layer_lo "$LAYER_LO" --scl_layer_hi "$LAYER_HI"
  --seed 42
)

printf '%q ' "$PYTHON" -u run_tofu_pipeline.py "${ARGS[@]}"
printf '\n'
"$PYTHON" -u run_tofu_pipeline.py "${ARGS[@]}"

for name in faithun_eval.json klue_protocol.json scu_neighbors.json faithun_epoch_evals.json; do
  [ -f "$OUT/$name" ] && cp "$OUT/$name" "$RESULT_DIR/$name"
done
for f in "$OUT"/faithun_eval_epoch*.json; do
  [ -f "$f" ] && cp "$f" "$RESULT_DIR/"
done
echo "tag=$TAG done end=$(date -Is)"
