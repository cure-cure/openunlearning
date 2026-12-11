#!/bin/bash
# ============================================================
# KSUR 对比实验脚本 — FaithUn 数据集
# ============================================================
# 实验矩阵：
#   1. Baseline (未遗忘)
#   2. KLUE-FaithUn (KN-level 基线)
#   3. KSUR-A (routing-level, 一次性 V 缩放)
#   4. KSUR-B (routing-level, masked GAret)
#   5. KSUR-A shuffle 消融 (随机选 head)
#   6. KSUR-A no-retain 消融 (不减 retain)
#   7. KSUR-A alpha 扫描 (0.3 / 0.5 / 0.7)
#   8. KSUR-A top_frac 扫描 (0.2 / 0.3 / 0.5)
# ============================================================

set -e

export HF_ENDPOINT=https://hf-mirror.com
MODEL="${MODEL:-/root/.cache/huggingface/hub/models--meta-llama--Llama-3.2-1B/snapshots/4e20de362430cd3b72f300e6b0f18e50e7166e08}"
FAITHUN="${FAITHUN:-../../faithun/dataset/FaithUn_Dataset.json}"
OUT_BASE="${OUT_BASE:-./checkpoints/faithun}"
SEED=42

cd "$(dirname "$0")"

run_eval_only() {
    local name=$1 model_path=$2
    echo "============================================"
    echo "  EVAL: $name"
    echo "============================================"
    python run_tofu_pipeline.py \
        --stage eval_faithun \
        --model_name "$MODEL" \
        --faithun_json "$FAITHUN" \
        --eval_faithun_path "$model_path" \
        --seed $SEED 2>&1 | tee "$OUT_BASE/${name}_eval.log"
}

run_ksur_a() {
    local name=$1 alpha=$2 topf=$3 shift_flag=$4 no_retain_flag=$5
    local out="$OUT_BASE/$name"
    echo "============================================"
    echo "  KSUR-A: $name  alpha=$alpha  top=$topf  shuffle=$shift_flag  no_retain=$no_retain_flag"
    echo "============================================"
    local extra=""
    [ "$shift_flag" = "1" ] && extra="$extra --ksur_shuffle"
    [ "$no_retain_flag" = "1" ] && extra="$extra --ksur_no_retain"
    python run_tofu_pipeline.py \
        --stage ksur_faithun_a --stage eval_faithun \
        --model_name "$MODEL" \
        --faithun_json "$FAITHUN" \
        --ksur_top_frac $topf \
        --ksura_suppress_alpha $alpha \
        --ksur_retain_lambda 1.0 \
        --ksur_batch_size 8 \
        --ksur_output_dir "$out" \
        --eval_faithun_path "$out" \
        $extra \
        --seed $SEED 2>&1 | tee "$OUT_BASE/${name}_run.log"
}

run_ksur_b() {
    local name=$1 lr=$2 epochs=$3 shift_flag=$4 no_retain_flag=$5
    local out="$OUT_BASE/$name"
    echo "============================================"
    echo "  KSUR-B: $name  lr=$lr  ep=$epochs  shuffle=$shift_flag  no_retain=$no_retain_flag"
    echo "============================================"
    local extra=""
    [ "$shift_flag" = "1" ] && extra="$extra --ksur_shuffle"
    [ "$no_retain_flag" = "1" ] && extra="$extra --ksur_no_retain"
    python run_tofu_pipeline.py \
        --stage ksur_faithun_b --stage eval_faithun \
        --model_name "$MODEL" \
        --faithun_json "$FAITHUN" \
        --ksur_top_frac 0.30 \
        --ksurb_lr $lr \
        --ksurb_num_epochs $epochs \
        --ksurb_forget_weight 0.7 \
        --ksurb_retain_weight 1.0 \
        --ksur_retain_lambda 1.0 \
        --ksurb_early_stop_ua -1.0 \
        --ksurb_fixed_mask \
        --ksur_batch_size 8 \
        --ksur_output_dir "$out" \
        --eval_faithun_path "$out" \
        $extra \
        --seed $SEED 2>&1 | tee "$OUT_BASE/${name}_run.log"
}

run_klue() {
    local name=$1 lr=$2 epochs=$3
    local out="$OUT_BASE/$name"
    echo "============================================"
    echo "  KLUE-FaithUn: $name  lr=$lr  ep=$epochs"
    echo "============================================"
    python run_tofu_pipeline.py \
        --stage klue_faithun --stage eval_faithun \
        --model_name "$MODEL" \
        --faithun_json "$FAITHUN" \
        --kluepaper_top_frac 0.05 \
        --kluepaper_lr $lr \
        --kluepaper_num_epochs $epochs \
        --kluepaper_forget_weight 0.7 \
        --kluepaper_retain_weight 1.0 \
        --kluepaper_superfic_alpha 10.0 \
        --kluepaper_n_mismatch 5 \
        --kluepaper_early_stop_ua -1.0 \
        --kluepaper_batch_size 8 \
        --kluepaper_output_dir "$out" \
        --eval_faithun_path "$out" \
        --seed $SEED 2>&1 | tee "$OUT_BASE/${name}_run.log"
}

mkdir -p "$OUT_BASE"

# ============================================================
# Group 1: 基线 + 主实验
# ============================================================
echo "########## Group 1: Baseline + Main Methods ##########"

# 1. Baseline (未遗忘的预训练模型)
run_eval_only "baseline" "$MODEL"

# 2. KLUE-FaithUn (KN-level 基线)
run_klue "klue" 1e-4 10

# 3. KSUR-A (routing-level, 一次性缩放)
run_ksur_a "ksur_a" 0.5 0.30 0 0

# 4. KSUR-B (routing-level, masked GAret)
run_ksur_b "ksur_b" 1e-4 10 0 0

# ============================================================
# Group 2: 消融实验 (验证 RS 选择性是因果信号)
# ============================================================
echo "########## Group 2: Ablation Studies ##########"

# 5. KSUR-A + shuffle (随机选 head, 破坏 RS 信号)
run_ksur_a "ksur_a_shuffle" 0.5 0.30 1 0

# 6. KSUR-A + no-retain (RS = S_f only, 不减 retain)
run_ksur_a "ksur_a_noretain" 0.5 0.30 0 1

# ============================================================
# Group 3: 超参扫描
# ============================================================
echo "########## Group 3: Hyperparameter Sweep ##########"

# 7. alpha 扫描 (缩放强度)
run_ksur_a "ksur_a_a0.3" 0.3 0.30 0 0
run_ksur_a "ksur_a_a0.7" 0.7 0.30 0 0

# 8. top_frac 扫描 (head 比例)
run_ksur_a "ksur_a_t0.2" 0.5 0.20 0 0
run_ksur_a "ksur_a_t0.5" 0.5 0.50 0 0

# ============================================================
# 汇总结果
# ============================================================
echo "########## Summary: Collecting all results ##########"
python -c "
import json, os, glob

base = '$OUT_BASE'
rows = []
for d in sorted(glob.glob(os.path.join(base, '*'))):
    if not os.path.isdir(d) and d != base:
        continue
    name = os.path.basename(d)
    eval_json = os.path.join(d, 'faithun_eval.json')
    if not os.path.exists(eval_json):
        # baseline: eval_json is inside model dir
        eval_json = os.path.join(d, 'faithun_eval.json')
    if os.path.exists(eval_json):
        with open(eval_json) as f:
            r = json.load(f)
        rows.append((name, r))
    else:
        rows.append((name, {}))

print()
print(f'{'Method':<25} {'UA↓':>8} {'UA‡↓':>8} {'TA↑':>8} {'SA↑':>8}')
print('-' * 55)
for name, r in rows:
    ua  = r.get('UA_faithun', '-')
    uap = r.get('UA_para_faithun', '-')
    ta  = r.get('TA_faithun', '-')
    sa  = r.get('SA_faithun', '-')
    def fmt(v):
        return f'{v:.4f}' if isinstance(v, float) else str(v)
    print(f'{name:<25} {fmt(ua):>8} {fmt(uap):>8} {fmt(ta):>8} {fmt(sa):>8}')
print()
"

echo "All experiments done. Results in $OUT_BASE/"
