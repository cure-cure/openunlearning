#!/usr/bin/env bash
# Cross-benchmark GA: Ethos 训练时的基座 + nontoxic LoRA 作为 GA 起点，再在 TOFU / PANORAMA 上评估。
#
# 与标准 MU_KD 不同: init_lora 来自 toxification nontoxic，不是 TOFU/PANORAMA 上先训的 baseline。
# 若 mu_kd_eval 不支持 --offline，请删掉各 python 命令中的 --offline 行。
#
# export ETHOS=/root/autodl-tmp/topology_forgetting/Ethos
# export MODEL=/root/.cache/huggingface/hub/models--meta-llama--Llama-3.2-1B/snapshots/<hash>
# export NT=${ETHOS}/toxification/llama-3.2-1b/nontoxic
# export SEED=42
# export PANO_PARQUET='/path/to/file.parquet'
# export TOFU_FORGET_DISK=...  export TOFU_HOLDOUT_DISK=...   # 可选，成对
# bash MU_KD/run_ga_ethos_base_cross_benchmark.sh

set -euo pipefail

ETHOS="${ETHOS:?set ETHOS}"
MODEL="${MODEL:?set MODEL to same base as llama_train/unlearn}"
NT="${NT:?set NT to nontoxic LoRA dir}"
SEED="${SEED:-42}"
OUT="${ETHOS}/MU_KD/checkpoints/ga_ethos_cross"
GA_TOFU="${OUT}/tofu_ga_lora"
GA_PANO="${OUT}/panorama_ga_lora"

if [[ ! -f "${NT}/adapter_config.json" ]]; then
  echo "ERROR: missing ${NT}/adapter_config.json" >&2
  exit 1
fi
if [[ ! -f "${MODEL}/config.json" ]]; then
  echo "ERROR: missing ${MODEL}/config.json" >&2
  exit 1
fi

cd "${ETHOS}"

TOF_ARGS=()
if [[ -n "${TOFU_FORGET_DISK:-}" && -n "${TOFU_HOLDOUT_DISK:-}" ]]; then
  TOF_ARGS=(--tofu_forget_local_dir "${TOFU_FORGET_DISK}" --tofu_holdout_local_dir "${TOFU_HOLDOUT_DISK}")
fi
PANO_ARGS=()
if [[ -n "${PANO_PARQUET:-}" ]]; then
  PANO_ARGS=(--panorama_parquet "${PANO_PARQUET}")
fi

echo "=== GA on TOFU forget (init = Ethos nontoxic) ==="
python MU_KD/run_ga_unlearn_mu_kd.py \
  --offline \
  --dataset tofu \
  --model_name_or_path "${MODEL}" \
  --init_lora "${NT}" \
  --output_dir "${GA_TOFU}" \
  --ga_epochs 3 \
  --seed "${SEED}" \
  --max_length 256 \
  --per_device_train_batch_size 4 \
  --learning_rate 1e-5 \
  "${TOF_ARGS[@]}"

echo "=== GA on PANORAMA forget (init = Ethos nontoxic) ==="
python MU_KD/run_ga_unlearn_mu_kd.py \
  --offline \
  --dataset panorama \
  --model_name_or_path "${MODEL}" \
  --init_lora "${NT}" \
  --output_dir "${GA_PANO}" \
  --ga_epochs 3 \
  --seed "${SEED}" \
  --max_length 256 \
  --k_forget 20 --k_holdout 20 --k_retain1 20 --k_retain2 300 \
  --per_device_train_batch_size 4 \
  --learning_rate 1e-5 \
  "${PANO_ARGS[@]}"

echo "=== mu_kd_eval TOFU ==="
python mu_kd_eval.py \
  --offline \
  --dataset tofu \
  --model_name_or_path "${MODEL}" \
  --peft "${GA_TOFU}" \
  --seed "${SEED}" \
  --batch_size 8 \
  --max_length 256 \
  --nll_clip_bits 11 \
  --tofu_forget_split forget05 \
  --tofu_holdout_split holdout05 \
  "${TOF_ARGS[@]}" \
  --output_json "${GA_TOFU}/eval_tofu.json"

echo "=== mu_kd_eval PANORAMA ==="
python mu_kd_eval.py \
  --offline \
  --dataset panorama \
  --model_name_or_path "${MODEL}" \
  --peft "${GA_PANO}" \
  --seed "${SEED}" \
  --batch_size 8 \
  --max_length 256 \
  --nll_clip_bits 11 \
  --k_forget 20 --k_holdout 20 --k_retain1 20 --k_retain2 300 \
  "${PANO_ARGS[@]}" \
  --acc_mia_only \
  --output_json "${GA_PANO}/eval_panorama.json"

echo "Done: ${GA_TOFU}/eval_tofu.json , ${GA_PANO}/eval_panorama.json"
