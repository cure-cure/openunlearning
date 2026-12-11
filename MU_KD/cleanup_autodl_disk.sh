#!/usr/bin/env bash
# AutoDL 磁盘清理：删掉本轮失败/中间 CISU ckpt，保留 memorized 与可选基线。
# 用法（在 AutoDL 上）:
#   cd ~/autodl-tmp/topology_forgetting/Ethos/MU_KD
#   bash cleanup_autodl_disk.sh          # 先 dry-run
#   bash cleanup_autodl_disk.sh --apply  # 真正删除

set -euo pipefail

APPLY=0
if [[ "${1:-}" == "--apply" ]]; then
  APPLY=1
fi

ROOT="${CISU_CKPT_ROOT:-$HOME/autodl-tmp/topology_forgetting/Ethos/MU_KD/checkpoints/tofu/unlearned}"
DATA_TMP="${DATA_TMP:-$HOME/autodl-tmp}"

KEEP_NAMES=(
  "faithun_lora_memorized"
  # 若还有要留的基线，取消注释：
  # "unlearned_klue"
  # "unlearned_car"
)

# 本轮明确可删的 CISU 实验目录（相对 ROOT）
DELETE_EXACT=(
  "cisu_soft_down"
  "cisu_soft_qkv_mid"
  "cisu_partial_down"
  "cisu_orth1_a1_down"
  "cisu_partial_qkv_mid"
  "cisu_f_b075"
  "cisu_c_plus_retain"
  "unlearned_cisu_perfact"
  "unlearned_cisu"
)

echo "======== disk before ========"
df -h "$DATA_TMP" 2>/dev/null || df -h .
echo
echo "ROOT=$ROOT"
echo "mode=$([ "$APPLY" -eq 1 ] && echo APPLY || echo DRY-RUN)"
echo

if [[ ! -d "$ROOT" ]]; then
  echo "ERROR: ckpt root not found: $ROOT"
  exit 1
fi

echo "======== current dirs (size) ========"
du -sh "$ROOT"/* 2>/dev/null | sort -h || true
echo

should_keep() {
  local base="$1"
  for k in "${KEEP_NAMES[@]}"; do
    [[ "$base" == "$k" ]] && return 0
  done
  return 1
}

delete_path() {
  local p="$1"
  if [[ ! -e "$p" ]]; then
    return 0
  fi
  local sz
  sz=$(du -sh "$p" 2>/dev/null | awk '{print $1}')
  if [[ "$APPLY" -eq 1 ]]; then
    echo "DELETE  $sz  $p"
    rm -rf "$p"
  else
    echo "WOULD DELETE  $sz  $p"
  fi
}

echo "======== planned deletes (exact CISU runs) ========"
for name in "${DELETE_EXACT[@]}"; do
  delete_path "$ROOT/$name"
done

# 模式匹配：其它 cisu_* / unlearned_cisu*（排除 keep）
echo
echo "======== planned deletes (glob cisu_*) ========"
shopt -s nullglob
for p in "$ROOT"/cisu_* "$ROOT"/unlearned_cisu*; do
  base=$(basename "$p")
  if should_keep "$base"; then
    echo "KEEP     $base"
    continue
  fi
  # 已在 exact 列表处理过也没关系，delete_path 幂等
  delete_path "$p"
done

echo
echo "======== optional litter ========"
# 探针结果很小，默认保留；只清常见缓存垃圾
for p in \
  "$ROOT"/../../*/__pycache__ \
  "$HOME/autodl-tmp/topology_forgetting/Ethos/MU_KD"/__pycache__ \
  "$HOME/autodl-tmp/topology_forgetting/Ethos"/__pycache__ \
  "$HOME"/.cache/torch/kernels
do
  [[ -e "$p" ]] && delete_path "$p" || true
done

# HuggingFace 临时下载（不删 models 本体）
for p in "$HOME"/.cache/huggingface/hub/.locks "$HOME"/.cache/huggingface/xet; do
  [[ -e "$p" ]] && delete_path "$p" || true
done

echo
if [[ "$APPLY" -eq 0 ]]; then
  echo "Dry-run only. Re-run with:  bash cleanup_autodl_disk.sh --apply"
else
  echo "======== disk after ========"
  df -h "$DATA_TMP" 2>/dev/null || df -h .
  echo
  echo "======== remaining under ROOT ========"
  du -sh "$ROOT"/* 2>/dev/null | sort -h || true
fi
