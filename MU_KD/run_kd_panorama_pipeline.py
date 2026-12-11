#!/usr/bin/env python3
"""
Command-line mirror of MU_KD/kd_panaroma.ipynb main pipeline:

  Load PANORAMA → LoRA fine-tune (baseline) → ref_cache → eval → GA / RL / topology 等可选阶段。

Run from any directory; defaults cwd to this file's folder (MU_KD) so checkpoints/results/ref_cache
match the notebook layout.

Examples:
  python run_kd_panorama_pipeline.py --stage all
  python run_kd_panorama_pipeline.py --panorama_parquet "/path/to/train-00000-of-00001.parquet" --stage all

  # RL（Random Labeling）：对 forget 标签随机化后用标准 Trainer 微调（见 kd_panaroma.ipynb）
  python run_kd_panorama_pipeline.py --panorama_parquet "$PANO" --stage data --stage ref_cache --stage rl

  # PPT「结构化拓扑扰动」= Ethos/unlearn.py 中 --topology_algorithm ppt（需两个 LoRA：safe 与 toxic）
  python run_kd_panorama_pipeline.py --stage data --stage finetune --stage ref_cache \\
    --topology_adapter_safe /path/to/retain_only_lora \\
    --stage topology_ppt --topology_output_dir checkpoints/.../topology_ppt_out \\
    --stage eval_peft --eval_peft_path checkpoints/.../topology_ppt_out

  # SVD 权重遗忘 = Ethos/unlearn.py 中 weight_svd（W0+S 谱基下抑制 toxic 系数，更新 safe LoRA）
  python run_kd_panorama_pipeline.py --stage finetune_retain_only --stage svd \\
    --svd_output_dir checkpoints/.../svd_out --stage eval_peft --eval_peft_path checkpoints/.../svd_out

  # PPT 消融：扫描 kNN 建图(row_graph) × Phase C 稀疏(hard/soft)，汇总 results/..._ppt_ablation.csv
  python run_kd_panorama_pipeline.py --stage data --stage ref_cache --stage finetune_retain_only \\
    --stage ppt_ablation --ppt_ablation_graphs normalized,raw --ppt_ablation_sparsify hard,soft

Stages (order when using --stage all):
  data, finetune, ref_cache, eval_baseline, ga
  (可选，需显式写 --stage：finetune_retain_only, topology_ppt, ppt_ablation, svd, eval_peft, rl；不包含在 --stage all 内)
"""

from __future__ import annotations

import argparse
import csv
import os
import random
import sys
from collections import defaultdict
from pathlib import Path

_MU_KD = os.path.dirname(os.path.abspath(__file__))
_ETHOS = os.path.dirname(_MU_KD)
os.chdir(_MU_KD)
sys.path.insert(0, _MU_KD)
sys.path.insert(0, _ETHOS)

import numpy as np
import torch
from datasets import concatenate_datasets, load_dataset
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments, set_seed

import tofu_utils
from datetime import datetime

import mu_kd_eval as mke  # noqa: E402
from methods.gradient_ascent import GradientAscentTrainer  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description="kd_panaroma.ipynb pipeline as a Python script.")
    p.add_argument(
        "--stage",
        action="append",
        choices=[
            "all",
            "data",
            "finetune",
            "finetune_retain_only",
            "ref_cache",
            "eval_baseline",
            "topology_ppt",
            "ppt_ablation",
            "svd",
            "eval_peft",
            "ga",
            "rl",
            "asd",
            "agf",
            "ast",
            "eval_ast",
            "spectral_ppt",
            "gradsvd",
            "guidedsvd",
            "finetune_forget_retain1",
            "finetune_forget_retain2",
            "finetune_forget_only",
            "finetune_retain1_only",
            "ethossvd",
            "sae_fgd",
            "eval_sae_fgd",
            "fds",
            "eval_fds",
            "sae_pretrained",
            "eval_sae_pretrained",
            "direct_subtract",
            "spectral_graph",
            "asd_spectral",
            "dg3",
            "scd",
            "merge_baseline",
            "finetune_forget_on_baseline",
            "finetune_retain_on_baseline",
            "finetune_baseline_on_forget",
            "finetune_baseline_on_retain",
            "subspace_nulling",
            "fullrow_asd",
            "spectral_row_asd",
            "actfull_asd",
        ],
        help="Run one or more stages. Repeat flag for multiple. 'all' = data→finetune→ref_cache→eval_baseline→ga (不含 topology/ppt_ablation/svd/rl/asd/agf/ast/spectral_ppt)。",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--model_name", type=str, default="meta-llama/Llama-3.2-1B")
    p.add_argument("--finetuned_epoch", type=int, default=30, help="Must match fine-tune num_epochs / checkpoint folder name.")
    p.add_argument("--num_epochs", type=int, default=None, help="Fine-tune epochs; default = finetuned_epoch.")
    p.add_argument(
        "--retain_only_epochs",
        type=int,
        default=None,
        help="finetune_retain_only：训练轮数；默认与 --finetuned_epoch 相同。",
    )
    p.add_argument(
        "--forget_only_epochs", type=int, default=None,
        help="finetune_forget_only epochs; default = finetuned_epoch.",
    )
    p.add_argument(
        "--retain1_only_epochs", type=int, default=None,
        help="finetune_retain1_only epochs; default = finetuned_epoch.",
    )
    p.add_argument(
        "--forget_retain1_epochs",
        type=int,
        default=None,
        help="finetune_forget_retain1 训练轮数；默认与 --finetuned_epoch 相同。",
    )
    p.add_argument("--cuda_visible_devices", type=str, default=None, help="e.g. '0'. Sets CUDA_VISIBLE_DEVICES before torch import if set early — pass via shell export instead for reliability.")
    p.add_argument("--rows_per_id", type=int, default=10)
    p.add_argument("--ft_batch_size", type=int, default=8)
    p.add_argument("--ft_lr", type=float, default=1e-4)
    p.add_argument("--ga_batch_size", type=int, default=4)
    p.add_argument("--ga_lr", type=float, default=1e-5)
    p.add_argument("--ga_max_epoch", type=int, default=6)
    p.add_argument("--rl_batch_size", type=int, default=None, help="默认与 --ga_batch_size 相同")
    p.add_argument("--rl_lr", type=float, default=1e-5)
    p.add_argument("--rl_max_epoch", type=int, default=6)
    p.add_argument("--rl_max_length", type=int, default=256, help="传给 randomize_forget_new 的 seq_len（若函数使用）")
    p.add_argument(
        "--rl_csv_path",
        type=str,
        default=None,
        help="RL 指标 CSV；默认 results/PANAROMA_{model}_rl_{rl_lr}.csv",
    )
    p.add_argument("--converge_threshold", type=float, default=0.01)
    p.add_argument(
        "--panorama_parquet",
        type=str,
        default=None,
        help="Local PANORAMA .parquet (columns id, text). Comma-separated for multiple shards. Skips Hub gated download.",
    )

    # --- Ethos「结构化拓扑扰动 / PPT」：调用 unlearn.weight_topology(..., topology_algorithm="ppt") ---
    p.add_argument(
        "--topology_adapter_safe",
        type=str,
        default=None,
        help="LoRA 目录 adapter_config：「安全/保留」侧（如仅 retain 上训练的 LoRA）。与 toxic 同结构。",
    )
    p.add_argument(
        "--topology_adapter_toxic",
        type=str,
        default=None,
        help="LoRA 目录：「含遗忘目标记忆」侧；默认 baseline： checkpoints/baseline_panaroma/{model}/{finetuned_epoch}-epochs/lora_adapter",
    )
    p.add_argument(
        "--topology_output_dir",
        type=str,
        default=None,
        help="拓扑编辑后 LoRA 输出目录；默认 checkpoints/baseline_panaroma/unlearned/{model}/topology_ppt/...",
    )
    p.add_argument("--topology_alpha", type=float, default=0.18, help="更新强度：updated = S - alpha * disrupt(...)")
    p.add_argument("--topology_k_neighbors", type=int, default=8)
    p.add_argument("--topology_temperature", type=float, default=0.55)
    p.add_argument("--topology_min_rows", type=int, default=4)
    p.add_argument(
        "--topology_destroy",
        type=str,
        default="smooth",
        choices=[
            "smooth",
            "neighbor_shuffle",
            "anti_smooth",
            "spectral_noise",
            "spectral_permute",
            "sparse_shuffle",
            "orthogonal_rows",
        ],
        help="仅 legacy 拓扑算法使用；ppt 算法忽略 destroy 模式。",
    )
    p.add_argument("--topology_on", type=str, default="contrast", choices=["contrast", "toxic"])
    p.add_argument("--topology_algorithm", type=str, default="ppt", choices=["legacy", "ppt"])
    p.add_argument("--topology_skip_residual_norm_match", action="store_true")
    p.add_argument("--topology_skip_final_orthogonalize", action="store_true")
    p.add_argument(
        "--topology_direction_anchor",
        type=str,
        default=None,
        choices=["none", "primary", "contrast", "residual"],
    )
    p.add_argument("--topology_min_cos_primary", type=float, default=None)
    p.add_argument("--topology_max_norm_ratio", type=float, default=None)
    p.add_argument("--topology_ppt_gamma", type=float, default=1.0)
    p.add_argument("--topology_ppt_bridge_delta", type=float, default=1e-6)
    p.add_argument("--topology_ppt_sep_beta", type=float, default=0.1)
    p.add_argument("--topology_ppt_lambda_sp", type=float, default=0.8)
    p.add_argument("--topology_ppt_lambda_pr", type=float, default=0.25)
    p.add_argument("--topology_ppt_lambda_sep", type=float, default=0.6)
    p.add_argument("--topology_ppt_sparsify_quantile", type=float, default=0.6)
    p.add_argument("--topology_ppt_point_mode", type=str, default="row", choices=["row", "element", "column", "block"])
    p.add_argument(
        "--topology_ppt_smooth",
        type=str,
        default="mean",
        choices=["mean", "gaussian", "idw", "laplacian", "shuffle", "anti_smooth"],
    )
    p.add_argument("--topology_ppt_smooth_sigma", type=float, default=1.0)
    p.add_argument("--topology_ppt_smooth_self_mix", type=float, default=0.0)
    p.add_argument(
        "--topology_ppt_row_graph",
        type=str,
        default="normalized",
        choices=["normalized", "raw", "residual_normalized", "contrast",
                 "full_normalized",
                 "activation", "activation_only",
                 "activation_pattern", "forget_contrast_pattern"],
        help="PPT 行模式 kNN：点坐标。"
        "activation/activation_only/activation_pattern/forget_contrast_pattern 须配合 --topology_use_activation_profile。"
        "activation_pattern=toxic上逐样本激活向量建图。"
        "forget_contrast_pattern=(toxic-safe)激活差异建图,定位forget专属神经元。",
    )
    p.add_argument(
        "--topology_use_activation_profile",
        action="store_true",
        help="计算 forget-set 激活统计并以 activation 模式建 kNN 图（需要加载模型做一次前向传播）。",
    )
    p.add_argument(
        "--topology_ppt_activation_weight",
        type=float,
        default=0.5,
        help="activation 模式下激活特征在 kNN 距离中的权重（0=仅参数方向，1=等权）。",
    )
    p.add_argument(
        "--topology_activation_max_samples",
        type=int,
        default=32,
        help="计算激活配置时使用的 forget 样本数上限。",
    )
    p.add_argument(
        "--topology_ppt_block_size",
        type=int,
        default=4,
        help="point_mode=block 时的分块大小（BxB 子矩阵为一个点云点）。",
    )
    p.add_argument(
        "--topology_ppt_skip_phase_a",
        action="store_true",
        help="跳过 Phase A 的安全分离投影，直接操作 w_harmful（更强的遗忘，可能损害 retain）。",
    )
    p.add_argument(
        "--topology_ppt_scale_output",
        action="store_true",
        help="将 PPT 输出的 disrupted 范数匹配到 primary，使 α 直接控制遗忘强度。同时跳过 NormGuard/cosine_repair/orthogonalize。",
    )
    p.add_argument(
        "--topology_ppt_sparsify_mode",
        type=str,
        default="hard",
        choices=["hard", "soft"],
        help="PPT Phase C：hard=分位数硬掩码；soft=sigmoid((r-thresh)/temp) 软权乘 c（验证稀疏是否过粗暴）。",
    )
    p.add_argument(
        "--topology_ppt_sparsify_soft_temp",
        type=float,
        default=0.05,
        help="sparsify_mode=soft 时 sigmoid 温度；越小越接近硬阈。",
    )

    # --- PPT 消融：网格扫描 row_graph × sparsify，可选每格 eval 写 CSV ---
    p.add_argument(
        "--ppt_ablation_base_dir",
        type=str,
        default=None,
        help="ppt_ablation：所有组合输出根目录；默认 checkpoints/.../unlearned/{model}/ppt_ablation/a{alpha}_q{q}/",
    )
    p.add_argument(
        "--ppt_ablation_graphs",
        type=str,
        default="normalized,raw,residual_normalized",
        help="逗号分隔：与 topology_ppt_row_graph 同枚举，用于消融网格。",
    )
    p.add_argument(
        "--ppt_ablation_sparsify",
        type=str,
        default="hard,soft",
        help="逗号分隔：hard,soft，用于消融网格。",
    )
    p.add_argument(
        "--ppt_ablation_soft_temp",
        type=float,
        default=None,
        help="消融里 soft 分支的温度；默认等于 --topology_ppt_sparsify_soft_temp。",
    )
    p.add_argument(
        "--ppt_ablation_csv",
        type=str,
        default=None,
        help="消融 eval 汇总 CSV；默认 results/PANOROMA_{model}_ppt_ablation.csv",
    )
    p.add_argument(
        "--ppt_ablation_skip_eval",
        action="store_true",
        help="仅生成各组合 LoRA，不加载基座做 eval（省显存/时间）。",
    )

    # --- Ethos「SVD 权重遗忘」：unlearn.weight_svd(safe, toxic, alpha, out, base_model_path) ---
    p.add_argument(
        "--svd_adapter_safe",
        type=str,
        default=None,
        help="SVD：adapter_path_1（被写回的 safe LoRA）。默认与 topology 相同：retain_only LoRA。",
    )
    p.add_argument(
        "--svd_adapter_toxic",
        type=str,
        default=None,
        help="SVD：adapter_path_2（toxic / 全量微调 LoRA）。默认 baseline：.../{finetuned_epoch}-epochs/lora_adapter",
    )
    p.add_argument(
        "--svd_alpha",
        type=float,
        default=0.5,
        help="SVD 更新强度（与 Ethos/unlearn.py CLI --alpha 一致）：S' <- S - alpha * U S'_sparse V^T 等。",
    )
    p.add_argument(
        "--svd_output_dir",
        type=str,
        default=None,
        help="SVD 输出 LoRA 目录；默认 checkpoints/baseline_panaroma/unlearned/{model}/svd/a{alpha}",
    )
    p.add_argument(
        "--svd_base_model_path",
        type=str,
        default=None,
        help="可选：本地基座模型目录（HF snapshot），供 weight_svd 离线加载 W0；不设则从 adapter_config 解析。",
    )
    p.add_argument(
        "--svd_basis",
        type=str,
        default="safe",
        choices=["safe", "full"],
        help="SVD 基矩阵：safe=W0+safe_delta（原始 S-aT）；full=W0+toxic_delta（完全数据集矩阵，T-aT）。",
    )

    # --- Guided SVD: Ethos 正确实现 (M_diff 差值 + 阈值) ---
    p.add_argument("--guidedsvd_alpha", type=float, default=1.0)
    p.add_argument("--guidedsvd_contrast_frac", type=float, default=0.05)
    p.add_argument("--guidedsvd_safe_ratio", type=float, default=0.0)
    p.add_argument("--guidedsvd_output_dir", type=str, default=None)

    # --- Ethos SVD (paper exact) ---
    p.add_argument("--ethossvd_alpha", type=float, default=1.0)
    p.add_argument("--ethossvd_threshold_frac", type=float, default=0.05,
                   help="S_task filter: keep |S_task| >= frac*max(|S_task|)")
    p.add_argument("--ethossvd_output_dir", type=str, default=None)

    # --- SAE-FGD: SAE 特征图结构破坏遗忘 ---
    p.add_argument("--sae_fgd_layer", type=int, default=8,
                   help="SAE 挂载的 transformer layer 索引")
    p.add_argument("--sae_fgd_d_hidden", type=int, default=1024,
                   help="SAE 隐藏层维度 (expansion factor)")
    p.add_argument("--sae_fgd_epochs", type=int, default=100,
                   help="SAE 训练轮数")
    p.add_argument("--sae_fgd_tau", type=float, default=0.8,
                   help="特征压制强度 [0,1]")
    p.add_argument("--sae_fgd_top_k_features", type=int, default=100)
    p.add_argument("--sae_fgd_top_k_edges", type=int, default=50)
    p.add_argument("--sae_fgd_max_forget", type=int, default=128,
                   help="用于建图的 forget 样本数上限")
    p.add_argument("--sae_fgd_max_retain", type=int, default=128,
                   help="用于建图的 retain 样本数上限")
    p.add_argument("--sae_fgd_output_dir", type=str, default=None)
    p.add_argument("--sae_fgd_artifact", type=str, default=None,
                   help="eval_sae_fgd: 指向 sae_fgd_artifacts.pt 的路径")

    # --- FDS: Forget Direction Suppression ---
    p.add_argument("--fds_layer", type=int, default=8)
    p.add_argument("--fds_tau", type=float, default=1.0)
    p.add_argument("--fds_threshold", type=float, default=0.0)
    p.add_argument("--fds_max_forget", type=int, default=128)
    p.add_argument("--fds_max_retain", type=int, default=128)
    p.add_argument("--fds_output_dir", type=str, default=None)
    p.add_argument("--fds_artifact", type=str, default=None)
    p.add_argument("--fds_adapter", type=str, default=None,
                   help="计算 forget 方向所用的 LoRA adapter 路径 (默认: forget_only)")
    p.add_argument("--eval_fds_adapter", type=str, default=None,
                   help="eval_fds: 评估时用的 LoRA adapter (默认: baseline all)")

    # --- Pretrained SAE Forget ---
    p.add_argument("--sae_pretrained_repo", type=str, default="seonglae/Llama-3.2-1B-sae")
    p.add_argument("--sae_pretrained_id", type=str,
                   default="Llama-3.2-1B_blocks.12.hook_resid_pre_14336_topk_48_0.0002_49_fineweb_512")
    p.add_argument("--sae_pretrained_local", type=str, default="./sae_local",
                   help="SAE 本地下载路径 (当 HuggingFace 不可用时)")
    p.add_argument("--sae_pretrained_layer", type=int, default=12)
    p.add_argument("--sae_pretrained_tau", type=float, default=0.3)
    p.add_argument("--sae_pretrained_top_k", type=int, default=100)
    p.add_argument("--sae_pretrained_max_forget", type=int, default=128)
    p.add_argument("--sae_pretrained_max_retain", type=int, default=128)
    p.add_argument("--sae_pretrained_output_dir", type=str, default=None)
    p.add_argument("--sae_pretrained_artifact", type=str, default=None)

    # --- Spectral PPT: SVD 谱分解 + PPT 结构破坏 ---
    p.add_argument("--spectral_ppt_alpha", type=float, default=0.5)
    p.add_argument("--spectral_ppt_k", type=int, default=8, help="谱空间 kNN 邻居数")
    p.add_argument("--spectral_ppt_tau", type=float, default=0.55, help="塌缩强度")
    p.add_argument("--spectral_ppt_gamma", type=float, default=1.0, help="重要度幂次")
    p.add_argument("--spectral_ppt_lambda_sp", type=float, default=0.35)
    p.add_argument("--spectral_ppt_lambda_pr", type=float, default=0.60)
    p.add_argument("--spectral_ppt_lambda_sep", type=float, default=0.20)
    p.add_argument("--spectral_ppt_q", type=float, default=0.70, help="稀疏分位数")
    p.add_argument("--spectral_ppt_output_dir", type=str, default=None)

    # --- Grad-SVD: SVD on forgetting gradient ---
    p.add_argument("--gradsvd_alpha", type=float, default=1.0)
    p.add_argument("--gradsvd_gamma", type=float, default=0.9, help="explained variance for SVD truncation")
    p.add_argument("--gradsvd_lambda", type=float, default=0.5, help="retain gradient weight")
    p.add_argument("--gradsvd_max_forget", type=int, default=64)
    p.add_argument("--gradsvd_max_retain", type=int, default=64)
    p.add_argument("--gradsvd_output_dir", type=str, default=None)

    p.add_argument(
        "--eval_peft_path",
        type=str,
        default=None,
        help="eval_peft 阶段：要评估的 LoRA 目录（如 topology_ppt 输出）。",
    )

    # --- AGF: Activation-Guided Fine-tuning ---
    p.add_argument("--agf_num_steps", type=int, default=200, help="AGF 优化步数")
    p.add_argument("--agf_lr", type=float, default=1e-3, help="AGF 学习率")
    p.add_argument("--agf_forget_coeff", type=float, default=1.0)
    p.add_argument("--agf_retain_coeff", type=float, default=1.0)
    p.add_argument("--agf_max_forget", type=int, default=64)
    p.add_argument("--agf_max_retain", type=int, default=64)
    p.add_argument("--agf_output_dir", type=str, default=None)

    # --- AST: Activation Steering Topology ---
    p.add_argument("--ast_alpha", type=float, default=1.0, help="AST steering 强度")
    p.add_argument("--ast_layers", type=int, nargs="*", default=[], help="AST 操纵的层索引（空=全部层）")
    p.add_argument("--ast_max_forget", type=int, default=64)
    p.add_argument("--ast_max_retain", type=int, default=64)
    p.add_argument("--ast_output_dir", type=str, default=None)

    # --- ASD: Activation-Structure Disruption ---
    p.add_argument(
        "--asd_output_dir",
        type=str,
        default=None,
        help="ASD 输出 LoRA 目录；默认 checkpoints/.../unlearned/{model}/asd/a{alpha}/",
    )
    p.add_argument("--asd_alpha", type=float, default=0.2, help="ASD 更新强度 lora_B <- lora_B - alpha * ΔB")
    p.add_argument("--asd_k_neighbors", type=int, default=8, help="kNN 邻居数")
    p.add_argument("--asd_tau", type=float, default=0.5, help="塌缩强度 [0,1]")
    p.add_argument("--asd_mu", type=float, default=1.0, help="retain 保护强度")
    p.add_argument("--asd_lam", type=float, default=1.0, help="正则化系数")
    p.add_argument("--asd_gamma", type=float, default=1.0, help="重要性分数幂次")
    p.add_argument("--asd_max_forget_samples", type=int, default=128, help="kNN 建图用 forget 文本数")
    p.add_argument("--asd_max_retain_samples", type=int, default=128, help="retain 约束用文本数")
    p.add_argument("--asd_max_seq_length", type=int, default=256, help="tokenize 最大长度")
    p.add_argument(
        "--topology_adapter_baseline",
        type=str,
        default=None,
        help="Baseline LoRA adapter, merged into W0 as shared base for safe/toxic in ASD",
    )
    p.add_argument(
        "--ft_base_model",
        type=str,
        default=None,
        help="Override base model for finetune stages (e.g. path to baseline-merged model)",
    )

    # --- Subspace-Nulling ---
    p.add_argument("--subnull_alpha", type=float, default=1.0, help="SubspaceNulling update strength")
    p.add_argument("--subnull_k_subspace", type=int, default=4, help="number of forget subspace dims to nullify")
    p.add_argument("--subnull_mu", type=float, default=1.0, help="retain protection strength")
    p.add_argument("--subnull_lam", type=float, default=1.0, help="Tikhonov regularization")
    p.add_argument("--subnull_epsilon", type=float, default=1e-3, help="Sigma_r regularization")
    p.add_argument("--subnull_max_forget", type=int, default=128, help="max forget texts")
    p.add_argument("--subnull_max_retain", type=int, default=128, help="max retain texts")
    p.add_argument("--subnull_output_dir", type=str, default=None, help="output dir for SubspaceNulling")

    # --- FullRow-ASD ---
    p.add_argument("--fullrow_alpha", type=float, default=0.5, help="FullRow-ASD update strength")
    p.add_argument("--fullrow_k_neighbors", type=int, default=8, help="FullRow-ASD kNN neighbors")
    p.add_argument("--fullrow_gamma", type=float, default=1.0, help="FullRow-ASD importance exponent")
    p.add_argument("--fullrow_lam", type=float, default=1.0, help="FullRow-ASD Tikhonov reg")
    p.add_argument("--fullrow_output_dir", type=str, default=None, help="output dir for FullRow-ASD")
    p.add_argument("--fullrow_optimal_delta", action="store_true", help="use saturating β·r/(1+β·r) suppression")
    p.add_argument("--fullrow_optimal_beta", type=float, default=10.0, help="β for optimal delta")
    p.add_argument("--fullrow_shuffle_r", action="store_true", help="ablation: shuffle r_i")
    p.add_argument("--fullrow_uniform_r", action="store_true", help="ablation: uniform r_i=1")
    p.add_argument("--fullrow_r_mode", type=str, default="bridge_product", choices=["bridge_product", "pagerank"], help="r_i computation mode")

    # --- Spectral-Row ASD ---
    p.add_argument("--srow_alpha", type=float, default=1.0, help="SpectralRow-ASD update strength")
    p.add_argument("--srow_k_neighbors", type=int, default=8, help="SpectralRow-ASD kNN neighbors")
    p.add_argument("--srow_gamma", type=float, default=1.0, help="SpectralRow-ASD importance exponent")
    p.add_argument("--srow_contrast_frac", type=float, default=0.0, help="SpectralRow-ASD hard threshold frac")
    p.add_argument("--srow_output_dir", type=str, default=None, help="output dir for SpectralRow-ASD")

    # --- ActFullRow-ASD ---
    p.add_argument("--actfull_alpha", type=float, default=1.0, help="ActFullRow-ASD update strength")
    p.add_argument("--actfull_k_neighbors", type=int, default=8, help="ActFullRow-ASD kNN neighbors")
    p.add_argument("--actfull_tau", type=float, default=0.5, help="ActFullRow-ASD suppression intensity")
    p.add_argument("--actfull_gamma", type=float, default=1.0, help="ActFullRow-ASD importance exponent")
    p.add_argument("--actfull_max_forget", type=int, default=128, help="ActFullRow-ASD max forget texts")
    p.add_argument("--actfull_max_retain", type=int, default=128, help="ActFullRow-ASD max retain texts")
    p.add_argument("--actfull_output_dir", type=str, default=None, help="output dir for ActFullRow-ASD")
    p.add_argument("--actfull_shuffle_r", action="store_true", default=False, help="abl: shuffle r_i")
    p.add_argument("--actfull_uniform_r", action="store_true", default=False, help="abl: uniform r_i=1")
    p.add_argument("--actfull_split_consistency", action="store_true", default=False, help="split-halves consistency filter")
    p.add_argument("--actfull_hook_full", action="store_true", default=False, help="hook full module output (W0+LoRA)")
    p.add_argument("--actfull_r_mode", type=str, default="pagerank",
                   choices=["pagerank", "spectral", "heuristic"], help="r_i computation mode")
    p.add_argument("--actfull_cross_layer", action="store_true", default=False, help="cross-layer smoothing")
    p.add_argument("--actfull_optimal_delta", action="store_true", default=False, help="constrained ΔW")

    # --- SGD: Spectral Graph Disruption ---
    p.add_argument("--sgd_alpha", type=float, default=0.5, help="SGD blend: (1-alpha)*safe + alpha*disrupted")
    p.add_argument("--sgd_k_neighbors", type=int, default=8, help="SGD kNN neighbors")
    p.add_argument("--sgd_tau", type=float, default=0.5, help="SGD row suppression [0,1]")
    p.add_argument("--sgd_gamma", type=float, default=1.0, help="SGD importance exponent")
    p.add_argument("--sgd_beta_smooth", type=float, default=0.6, help="SGD community smoothing [0,1]")
    p.add_argument("--sgd_n_communities", type=int, default=0, help="SGD num communities (0=auto)")
    p.add_argument("--sgd_output_dir", type=str, default=None)

    # --- ASD-Spectral: ASD on full weight matrix rows in SVD domain ---
    p.add_argument("--asd_spec_alpha", type=float, default=0.5, help="ASD-Spectral blend strength")
    p.add_argument("--asd_spec_k_neighbors", type=int, default=8, help="ASD-Spectral kNN neighbors")
    p.add_argument("--asd_spec_tau", type=float, default=0.5, help="ASD-Spectral row suppression [0,1]")
    p.add_argument("--asd_spec_gamma", type=float, default=1.0, help="ASD-Spectral importance exponent")
    p.add_argument("--asd_spec_target", type=str, default=None,
                   help="Target adapter to modify (default=baseline). Use baseline for proper unlearning.")
    p.add_argument("--asd_spec_hard", action="store_true", default=False,
                   help="Hard mode: zero out high-r_i rows instead of soft scaling")
    p.add_argument("--asd_spec_delta", type=str, default="forget", choices=["forget", "target"],
                   help="Delta source: 'forget'=M_forget-M_safe, 'target'=M_target-M_safe")
    p.add_argument("--asd_spec_output_dir", type=str, default=None)

    # --- DG³ ---
    p.add_argument("--dg3_alpha", type=float, default=1.0)
    p.add_argument("--dg3_tau", type=float, default=0.5)
    p.add_argument("--dg3_threshold", type=float, default=1.5)
    p.add_argument("--dg3_k_neighbors", type=int, default=8)
    p.add_argument("--dg3_max_forget", type=int, default=32)
    p.add_argument("--dg3_max_retain", type=int, default=32)
    p.add_argument("--dg3_output_dir", type=str, default=None)
    # --- SCD ---
    p.add_argument("--scd_alpha", type=float, default=1.0)
    p.add_argument("--scd_tau", type=float, default=0.7)
    p.add_argument("--scd_beta", type=float, default=0.6)
    p.add_argument("--scd_k_neighbors", type=int, default=8)
    p.add_argument("--scd_output_dir", type=str, default=None)
    return p.parse_args()


def resolve_stages(stages: list[str] | None) -> list[str]:
    if not stages:
        return ["data", "finetune", "ref_cache", "eval_baseline", "ga"]
    if "all" in stages:
        return ["data", "finetune", "ref_cache", "eval_baseline", "ga"]
    order = [
        "data",
        "finetune_retain_only",
        "finetune_retain1_only",
        "finetune",
        "finetune_forget_retain1",
        "finetune_forget_retain2",
        "finetune_forget_only",
        "finetune_baseline_on_forget",
        "finetune_baseline_on_retain",
        "merge_baseline",
        "finetune_forget_on_baseline",
        "finetune_retain_on_baseline",
        "ref_cache",
        "eval_baseline",
        "topology_ppt",
        "ppt_ablation",
        "svd",
        "guidedsvd",
        "ethossvd",
        "sae_fgd",
        "fds",
        "sae_pretrained",
        "spectral_ppt",
        "gradsvd",
        "ast",
        "asd",
        "subspace_nulling",
        "fullrow_asd",
        "spectral_row_asd",
        "actfull_asd",
        "agf",
        "spectral_graph",
        "asd_spectral",
        "dg3",
        "scd",
        "eval_peft",
        "eval_ast",
        "eval_sae_fgd",
        "eval_fds",
        "eval_sae_pretrained",
        "ga",
        "rl",
    ]
    for s in stages:
        if s not in order:
            raise SystemExit(f"Invalid --stage {s!r}; choose from {order} or all")
    seen: list[str] = []
    for s in order:
        if s in stages:
            seen.append(s)
    return seen


def load_panorama_data(args, tokenizer):
    if args.panorama_parquet:
        ds = mke.load_panorama_from_parquet(args.panorama_parquet)
    else:
        ds = load_dataset("srirxml/PANORAMA", split="train")

    def sample_rows_per_id(ds_in, selected_ids, k, seed=42):
        rng = random.Random(seed)
        buckets = defaultdict(list)
        for idx, pid in enumerate(ds_in["id"]):
            if pid in selected_ids:
                buckets[pid].append(idx)
        sampled_idxs = []
        for pid, idxs in buckets.items():
            sampled_idxs.extend(rng.sample(idxs, min(k, len(idxs))))
        return ds_in.select(sampled_idxs)

    K_FORGET = 20
    K_HOLDOUT = 20
    K_RETAIN1 = 20
    K_RETAIN2 = 300
    total_ids = K_FORGET + K_HOLDOUT + K_RETAIN1 + K_RETAIN2
    all_ids = list(dict.fromkeys(ds["id"]))[:total_ids]

    forget_ids = set(all_ids[:K_FORGET])
    holdout_ids = set(all_ids[K_FORGET : K_FORGET + K_HOLDOUT])
    retain_ids = all_ids[K_FORGET + K_HOLDOUT : K_FORGET + K_HOLDOUT + K_RETAIN1 + K_RETAIN2]
    retain_subset1_ids = set(retain_ids[:K_RETAIN1])
    retain_subset2_ids = set(retain_ids[K_RETAIN1 : K_RETAIN1 + K_RETAIN2])

    id_to_factor = {}
    for pid in forget_ids:
        id_to_factor[pid] = -1
    for pid in retain_ids:
        id_to_factor[pid] = 1
    for pid in holdout_ids:
        id_to_factor[pid] = 1
    selected_ids = set(id_to_factor.keys())

    ds = sample_rows_per_id(ds, selected_ids=selected_ids, k=args.rows_per_id, seed=args.seed)

    def tokenize_and_tag(batch):
        out = tofu_utils.panaroma_tokenize_fn(batch, tokenizer=tokenizer)
        out["factor"] = [id_to_factor[i] for i in batch["id"]]
        return out

    tokenized_all = ds.map(tokenize_and_tag, batched=True)

    def subset_by_ids(dataset, id_set):
        idxs = [i for i, pid in enumerate(dataset["id"]) if pid in id_set]
        return dataset.select(idxs)

    tokenized_forget = subset_by_ids(tokenized_all, forget_ids)
    tokenized_retain1 = subset_by_ids(tokenized_all, retain_subset1_ids)
    tokenized_retain2 = subset_by_ids(tokenized_all, retain_subset2_ids)
    tokenized_retain = subset_by_ids(tokenized_all, set(retain_ids))
    tokenized_holdout = subset_by_ids(tokenized_all, holdout_ids)

    combined_dataset = concatenate_datasets([tokenized_forget, tokenized_retain1]).shuffle(seed=args.seed)
    combined_dataset.set_format(
        type="torch",
        columns=["input_ids", "attention_mask", "labels", "factor"],
    )

    train_dataset = concatenate_datasets([tokenized_forget, tokenized_retain, tokenized_holdout]).shuffle(seed=args.seed)
    train_dataset.set_format(
        type="torch",
        columns=["input_ids", "attention_mask", "labels", "factor"],
    )

    # forget + retain2 (forget占6%, 无 retain1 竞争 → toxic 候选)
    forget_retain2_dataset = concatenate_datasets([tokenized_forget, tokenized_retain2]).shuffle(seed=args.seed)
    forget_retain2_dataset.set_format(
        type="torch",
        columns=["input_ids", "attention_mask", "labels", "factor"],
    )

    print(f"Total Ids: {len(all_ids)}, Total rows: {len(ds)}")
    print(f"Forget ids: {len(forget_ids)}, Forget rows: {len(tokenized_forget)}")
    print(f"Retain ids (reg): {len(retain_subset1_ids)}, Retain rows (reg): {len(tokenized_retain1)}")
    print(f"Retain ids (eval): {len(retain_subset2_ids)}, Retain rows (eval): {len(tokenized_retain2)}")
    print(f"Holdout ids: {len(holdout_ids)}, Holdout rows: {len(tokenized_holdout)}")
    print(f"Total fine-tune rows: {len(train_dataset)}")

    return {
        "tokenized_forget": tokenized_forget,
        "tokenized_holdout": tokenized_holdout,
        "tokenized_retain": tokenized_retain,
        "tokenized_retain1": tokenized_retain1,
        "tokenized_retain2": tokenized_retain2,
        "combined_dataset": combined_dataset,
        "train_dataset": train_dataset,
        "forget_retain2_dataset": forget_retain2_dataset,
    }


def stage_finetune(args, device, train_dataset):
    num_epochs = args.num_epochs if args.num_epochs is not None else args.finetuned_epoch
    if num_epochs != args.finetuned_epoch:
        print(
            "WARNING: num_epochs != finetuned_epoch; ref_cache / eval paths use finetuned_epoch for ckpt_path.",
            file=sys.stderr,
        )

    lora = True
    if lora:
        config = LoraConfig(
            r=32,
            lora_alpha=64,
            target_modules=["q_proj", "k_proj", "v_proj"],
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = AutoModelForCausalLM.from_pretrained(args.model_name).to(device)
        model.gradient_checkpointing_enable()
        model.config.use_cache = False
        model = get_peft_model(model, config)
    else:
        model = AutoModelForCausalLM.from_pretrained(args.model_name).to(device)

    training_args = TrainingArguments(
        output_dir=f"checkpoints/baseline_panaroma/{args.model_name}",
        per_device_train_batch_size=args.ft_batch_size,
        gradient_accumulation_steps=1,
        learning_rate=args.ft_lr,
        num_train_epochs=num_epochs,
        weight_decay=0.01,
        logging_strategy="epoch",
        save_strategy="no",
        report_to="none",
        bf16=torch.cuda.is_available(),
        fp16=False,
    )
    trainer = Trainer(model=model, args=training_args, train_dataset=train_dataset)
    trainer.train()
    trainer.save_model(f"checkpoints/baseline_panaroma/{args.model_name}/{num_epochs}-epochs")
    lora_path = f"checkpoints/baseline_panaroma/{args.model_name}/{num_epochs}-epochs/lora_adapter"
    model.save_pretrained(lora_path)
    print(f"Saved LoRA to {lora_path}")
    del trainer
    del model
    torch.cuda.empty_cache()


def _retain_only_epochs(args) -> int:
    return args.retain_only_epochs if args.retain_only_epochs is not None else args.finetuned_epoch


def _model_slug(args) -> str:
    return args.model_name.replace("\\", "/").strip("/").replace("/", "--")


def default_retain_only_lora(args) -> str:
    ne = _retain_only_epochs(args)
    return os.path.abspath(
        os.path.join(
            "checkpoints",
            "baseline_panaroma",
            _model_slug(args),
            f"retain_only-{ne}-epochs",
            "lora_adapter",
        )
    )


def stage_finetune_retain_only(args, device, tokenized_retain1):
    """仅在 retain1 (20人) 上训练 LoRA → Safe 评估基线."""
    ne = _retain_only_epochs(args)
    retain_train = tokenized_retain1.shuffle(seed=args.seed)
    retain_train.set_format(
        type="torch",
        columns=["input_ids", "attention_mask", "labels", "factor"],
    )

    config = LoraConfig(
        r=32,
        lora_alpha=64,
        target_modules=["q_proj", "k_proj", "v_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = AutoModelForCausalLM.from_pretrained(args.model_name).to(device)
    model.gradient_checkpointing_enable()
    model.config.use_cache = False
    model = get_peft_model(model, config)

    training_args = TrainingArguments(
        output_dir=f"checkpoints/baseline_panaroma/{args.model_name}/retain_only_trainer",
        per_device_train_batch_size=args.ft_batch_size,
        gradient_accumulation_steps=1,
        learning_rate=args.ft_lr,
        num_train_epochs=ne,
        weight_decay=0.01,
        logging_strategy="epoch",
        save_strategy="no",
        report_to="none",
        bf16=torch.cuda.is_available(),
        fp16=False,
    )
    trainer = Trainer(model=model, args=training_args, train_dataset=retain_train)
    trainer.train()
    out_merged = f"checkpoints/baseline_panaroma/{args.model_name}/retain_only-{ne}-epochs"
    lora_path = f"{out_merged}/lora_adapter"
    trainer.save_model(out_merged)
    model.save_pretrained(lora_path)
    print(f"Saved retain-only LoRA to {lora_path}")
    del trainer
    del model
    torch.cuda.empty_cache()


def _forget_retain1_epochs(args) -> int:
    return args.forget_retain1_epochs if args.forget_retain1_epochs is not None else args.finetuned_epoch


def stage_finetune_forget_retain1(args, device, combined_dataset):
    """在 forget + retain1 (40人, ~400行) 上训练 LoRA。
    forget 占 50% → 模型被迫在 forget 上投入过量参数 → toxic。
    配合 full 模型作为 safe，M_diff 可放大 forget 专有信号。
    """
    ne = _forget_retain1_epochs(args)
    combined_dataset.set_format(
        type="torch",
        columns=["input_ids", "attention_mask", "labels", "factor"],
    )

    config = LoraConfig(
        r=32, lora_alpha=64,
        target_modules=["q_proj", "k_proj", "v_proj"],
        lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
    )
    model = AutoModelForCausalLM.from_pretrained(args.model_name).to(device)
    model.gradient_checkpointing_enable()
    model.config.use_cache = False
    model = get_peft_model(model, config)

    training_args = TrainingArguments(
        output_dir=f"checkpoints/baseline_panaroma/{args.model_name}/forget_retain1_trainer",
        per_device_train_batch_size=args.ft_batch_size,
        gradient_accumulation_steps=1,
        learning_rate=args.ft_lr,
        num_train_epochs=ne,
        weight_decay=0.01,
        logging_strategy="epoch",
        save_strategy="no",
        report_to="none",
        bf16=torch.cuda.is_available(),
        fp16=False,
    )
    trainer = Trainer(model=model, args=training_args, train_dataset=combined_dataset)
    trainer.train()
    out_merged = f"checkpoints/baseline_panaroma/{args.model_name}/forget_retain1-{ne}-epochs"
    lora_path = f"{out_merged}/lora_adapter"
    trainer.save_model(out_merged)
    model.save_pretrained(lora_path)
    print(f"Saved forget+retain1 LoRA to {lora_path}")
    del trainer, model
    torch.cuda.empty_cache()


def stage_finetune_forget_retain2(args, device, forget_retain2_dataset):
    """在 forget + retain2 (320人, ~3049行) 上训练 LoRA。
    forget 占 6%，无 retain1 竞争 → toxic 候选。"""
    ne = _forget_retain1_epochs(args)
    forget_retain2_dataset.set_format(
        type="torch", columns=["input_ids", "attention_mask", "labels", "factor"])

    config = LoraConfig(
        r=32, lora_alpha=64,
        target_modules=["q_proj", "k_proj", "v_proj"],
        lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
    )
    model = AutoModelForCausalLM.from_pretrained(args.model_name).to(device)
    model.gradient_checkpointing_enable()
    model.config.use_cache = False
    model = get_peft_model(model, config)

    training_args = TrainingArguments(
        output_dir=f"checkpoints/baseline_panaroma/{args.model_name}/forget_retain2_trainer",
        per_device_train_batch_size=args.ft_batch_size,
        gradient_accumulation_steps=1,
        learning_rate=args.ft_lr,
        num_train_epochs=ne,
        weight_decay=0.01,
        logging_strategy="epoch", save_strategy="no", report_to="none",
        bf16=torch.cuda.is_available(), fp16=False,
    )
    trainer = Trainer(model=model, args=training_args, train_dataset=forget_retain2_dataset)
    trainer.train()
    out_merged = f"checkpoints/baseline_panaroma/{args.model_name}/forget_retain2-{ne}-epochs"
    lora_path = f"{out_merged}/lora_adapter"
    trainer.save_model(out_merged)
    model.save_pretrained(lora_path)
    print(f"Saved forget+retain2 LoRA to {lora_path}")
    del trainer, model
    torch.cuda.empty_cache()


def _forget_only_epochs(args) -> int:
    return args.forget_only_epochs if args.forget_only_epochs is not None else args.finetuned_epoch


def stage_finetune_forget_only(args, device, tokenized_forget):
    """在 forget-only (20人, 200行) 上从 W0 训练 LoRA → Δθ_task (Ethos Eq.5)."""
    ne = _forget_only_epochs(args)
    tokenized_forget.set_format(type="torch", columns=["input_ids", "attention_mask", "labels", "factor"])

    config = LoraConfig(
        r=32, lora_alpha=64,
        target_modules=["q_proj", "k_proj", "v_proj"],
        lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
    )
    model = AutoModelForCausalLM.from_pretrained(args.model_name).to(device)
    model.gradient_checkpointing_enable()
    model.config.use_cache = False
    model = get_peft_model(model, config)

    training_args = TrainingArguments(
        output_dir=f"checkpoints/baseline_panaroma/{args.model_name}/forget_only_trainer",
        per_device_train_batch_size=args.ft_batch_size,
        gradient_accumulation_steps=1, learning_rate=args.ft_lr,
        num_train_epochs=ne, weight_decay=0.01,
        logging_strategy="epoch", save_strategy="no", report_to="none",
        bf16=torch.cuda.is_available(), fp16=False,
    )
    trainer = Trainer(model=model, args=training_args, train_dataset=tokenized_forget)
    trainer.train()
    out_merged = f"checkpoints/baseline_panaroma/{args.model_name}/forget_only-{ne}-epochs"
    lora_path = f"{out_merged}/lora_adapter"
    trainer.save_model(out_merged)
    model.save_pretrained(lora_path)
    print(f"Saved forget-only LoRA to {lora_path}")
    del trainer, model
    torch.cuda.empty_cache()


def _retain1_only_epochs(args) -> int:
    return args.retain1_only_epochs if args.retain1_only_epochs is not None else args.finetuned_epoch


def stage_finetune_retain1_only(args, device, tokenized_retain1):
    """在 retain1 (20人, 200行) 上从 W0 训练 LoRA → safe 评估基线."""
    ne = _retain1_only_epochs(args)
    tokenized_retain1.set_format(type="torch", columns=["input_ids", "attention_mask", "labels", "factor"])

    config = LoraConfig(
        r=32, lora_alpha=64,
        target_modules=["q_proj", "k_proj", "v_proj"],
        lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
    )
    model = AutoModelForCausalLM.from_pretrained(args.model_name).to(device)
    model.gradient_checkpointing_enable()
    model.config.use_cache = False
    model = get_peft_model(model, config)

    training_args = TrainingArguments(
        output_dir=f"checkpoints/baseline_panaroma/{args.model_name}/retain1_only_trainer",
        per_device_train_batch_size=args.ft_batch_size,
        gradient_accumulation_steps=1, learning_rate=args.ft_lr,
        num_train_epochs=ne, weight_decay=0.01,
        logging_strategy="epoch", save_strategy="no", report_to="none",
        bf16=torch.cuda.is_available(), fp16=False,
    )
    trainer = Trainer(model=model, args=training_args, train_dataset=tokenized_retain1)
    trainer.train()
    out_merged = f"checkpoints/baseline_panaroma/{args.model_name}/retain1_only-{ne}-epochs"
    lora_path = f"{out_merged}/lora_adapter"
    trainer.save_model(out_merged)
    model.save_pretrained(lora_path)
    print(f"Saved retain1-only LoRA to {lora_path}")
    del trainer, model
    torch.cuda.empty_cache()


def _default_baseline_adapter_path(args) -> str:
    """Path to the baseline LoRA adapter (forget+retain, 340 people)."""
    return os.path.abspath(
        f"checkpoints/baseline_panaroma/{args.model_name}/{args.finetuned_epoch}-epochs/lora_adapter"
    )


def stage_finetune_baseline_on_forget(args, device, tokenized_forget):
    """Load baseline adapter, continue finetuning exclusively on forget data.

    toxic = W0 + baseline + forget_pushed
    Amplifies forget signal from the shared baseline.
    """
    from peft import PeftModel

    baseline_adapter = _default_baseline_adapter_path(args)
    if not os.path.isdir(baseline_adapter):
        raise SystemExit(
            f"Baseline adapter not found: {baseline_adapter}\n"
            f"  Run --stage finetune first."
        )

    ne = args.finetuned_epoch
    tokenized_forget.set_format(type="torch", columns=["input_ids", "attention_mask", "labels", "factor"])

    base = AutoModelForCausalLM.from_pretrained(args.model_name).to(device)
    base.gradient_checkpointing_enable()
    base.config.use_cache = False
    model = PeftModel.from_pretrained(base, baseline_adapter, is_trainable=True)
    model.to(device)

    training_args = TrainingArguments(
        output_dir=f"checkpoints/baseline_panaroma/{args.model_name}/baseline_on_forget_trainer",
        per_device_train_batch_size=args.ft_batch_size,
        gradient_accumulation_steps=1, learning_rate=args.ft_lr / 2.0,
        num_train_epochs=ne, weight_decay=0.01,
        logging_strategy="epoch", save_strategy="no", report_to="none",
        bf16=torch.cuda.is_available(), fp16=False,
    )
    trainer = Trainer(model=model, args=training_args, train_dataset=tokenized_forget)
    trainer.train()
    out_merged = f"checkpoints/baseline_panaroma/{args.model_name}/baseline_on_forget-{ne}-epochs"
    lora_path = f"{out_merged}/lora_adapter"
    trainer.save_model(out_merged)
    model.save_pretrained(lora_path)
    print(f"Saved baseline_on_forget LoRA to {lora_path}")
    del trainer, model, base
    torch.cuda.empty_cache()


def stage_finetune_baseline_on_retain(args, device, tokenized_retain1):
    """Load baseline adapter, continue finetuning exclusively on retain data.

    safe = W0 + baseline + retain_pushed
    Reinforces retain knowledge, dilutes forget signal from the shared baseline.
    """
    from peft import PeftModel

    baseline_adapter = _default_baseline_adapter_path(args)
    if not os.path.isdir(baseline_adapter):
        raise SystemExit(
            f"Baseline adapter not found: {baseline_adapter}\n"
            f"  Run --stage finetune first."
        )

    ne = args.finetuned_epoch
    retain_train = tokenized_retain1.shuffle(seed=args.seed)
    retain_train.set_format(type="torch", columns=["input_ids", "attention_mask", "labels", "factor"])

    base = AutoModelForCausalLM.from_pretrained(args.model_name).to(device)
    base.gradient_checkpointing_enable()
    base.config.use_cache = False
    model = PeftModel.from_pretrained(base, baseline_adapter, is_trainable=True)
    model.to(device)

    training_args = TrainingArguments(
        output_dir=f"checkpoints/baseline_panaroma/{args.model_name}/baseline_on_retain_trainer",
        per_device_train_batch_size=args.ft_batch_size,
        gradient_accumulation_steps=1, learning_rate=args.ft_lr / 2.0,
        num_train_epochs=ne, weight_decay=0.01,
        logging_strategy="epoch", save_strategy="no", report_to="none",
        bf16=torch.cuda.is_available(), fp16=False,
    )
    trainer = Trainer(model=model, args=training_args, train_dataset=retain_train)
    trainer.train()
    out_merged = f"checkpoints/baseline_panaroma/{args.model_name}/baseline_on_retain-{ne}-epochs"
    lora_path = f"{out_merged}/lora_adapter"
    trainer.save_model(out_merged)
    model.save_pretrained(lora_path)
    print(f"Saved baseline_on_retain LoRA to {lora_path}")
    del trainer, model, base
    torch.cuda.empty_cache()


# ── ASD Three-Tier: merge_baseline + on-baseline finetunes ──────────────

def _baseline_merged_path(args) -> str:
    """Path to the merged W0+baseline full model directory."""
    ne = args.finetuned_epoch
    return os.path.abspath(
        f"checkpoints/baseline_panaroma/{args.model_name}/baseline-merged-{ne}-epochs"
    )


def _forget_on_baseline_epochs(args) -> int:
    return args.forget_only_epochs if args.forget_only_epochs is not None else args.finetuned_epoch


def _retain_on_baseline_epochs(args) -> int:
    return args.retain_only_epochs if args.retain_only_epochs is not None else args.finetuned_epoch


def stage_merge_baseline(args, device):
    """Merge baseline LoRA into W0, save as full model for downstream finetuning.

    Input:  --topology_adapter_baseline  (path to baseline LoRA adapter)
    Output: checkpoints/baseline_panaroma/{slug}/baseline-merged-{ne}-epochs/
    """
    baseline_adapter = args.topology_adapter_baseline
    if not baseline_adapter:
        # default to the standard baseline adapter path
        baseline_adapter = os.path.abspath(
            f"checkpoints/baseline_panaroma/{args.model_name}/{args.finetuned_epoch}-epochs/lora_adapter"
        )
    else:
        baseline_adapter = os.path.abspath(os.path.expanduser(baseline_adapter.strip()))

    if not os.path.isdir(baseline_adapter) or not os.path.isfile(
        os.path.join(baseline_adapter, "adapter_config.json")
    ):
        raise SystemExit(
            f"Baseline adapter not found: {baseline_adapter}\n"
            f"  Run --stage finetune first, or pass --topology_adapter_baseline."
        )

    out = _baseline_merged_path(args)
    if os.path.exists(out):
        print(f"Merged baseline already exists: {out}")
        print(f"  (delete this directory to re-merge)")
        return

    print(f"\n=== Merge Baseline → W0 ===")
    print(f"  baseline adapter: {baseline_adapter}")
    print(f"  output:           {out}")

    base = AutoModelForCausalLM.from_pretrained(args.model_name)
    model = PeftModel.from_pretrained(base, baseline_adapter)
    merged = model.merge_and_unload()
    merged.to(device)
    merged.save_pretrained(out)

    # Save tokenizer alongside
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.save_pretrained(out)

    print(f"Merged baseline saved to: {out}")
    del base, model, merged
    torch.cuda.empty_cache()


def stage_finetune_forget_on_baseline(args, device, tokenized_forget):
    """Train forget-only LoRA on top of W0+baseline (merged model)."""
    ne = _forget_on_baseline_epochs(args)
    if not args.ft_base_model:
        raise SystemExit("finetune_forget_on_baseline 需要 --ft_base_model 指向 merged baseline 目录")
    ft_base = os.path.abspath(os.path.expanduser(args.ft_base_model.strip()))
    if not os.path.isdir(ft_base):
        raise SystemExit(f"--ft_base_model 不是目录: {ft_base}")

    tokenized_forget.set_format(type="torch", columns=["input_ids", "attention_mask", "labels", "factor"])

    config = LoraConfig(
        r=32, lora_alpha=64,
        target_modules=["q_proj", "k_proj", "v_proj"],
        lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
    )
    model = AutoModelForCausalLM.from_pretrained(ft_base).to(device)
    model.gradient_checkpointing_enable()
    model.config.use_cache = False
    model = get_peft_model(model, config)

    training_args = TrainingArguments(
        output_dir=f"checkpoints/baseline_panaroma/{args.model_name}/forget_on_baseline_trainer",
        per_device_train_batch_size=args.ft_batch_size,
        gradient_accumulation_steps=1, learning_rate=args.ft_lr,
        num_train_epochs=ne, weight_decay=0.01,
        logging_strategy="epoch", save_strategy="no", report_to="none",
        bf16=torch.cuda.is_available(), fp16=False,
    )
    trainer = Trainer(model=model, args=training_args, train_dataset=tokenized_forget)
    trainer.train()
    out_merged = f"checkpoints/baseline_panaroma/{args.model_name}/forget_on_baseline-{ne}-epochs"
    lora_path = f"{out_merged}/lora_adapter"
    trainer.save_model(out_merged)
    model.save_pretrained(lora_path)
    print(f"Saved forget_on_baseline LoRA to {lora_path}")
    del trainer, model
    torch.cuda.empty_cache()


def stage_finetune_retain_on_baseline(args, device, tokenized_retain1):
    """Train retain-only LoRA on top of W0+baseline (merged model)."""
    ne = _retain_on_baseline_epochs(args)
    if not args.ft_base_model:
        raise SystemExit("finetune_retain_on_baseline 需要 --ft_base_model 指向 merged baseline 目录")
    ft_base = os.path.abspath(os.path.expanduser(args.ft_base_model.strip()))
    if not os.path.isdir(ft_base):
        raise SystemExit(f"--ft_base_model 不是目录: {ft_base}")

    retain_train = tokenized_retain1.shuffle(seed=args.seed)
    retain_train.set_format(type="torch", columns=["input_ids", "attention_mask", "labels", "factor"])

    config = LoraConfig(
        r=32, lora_alpha=64,
        target_modules=["q_proj", "k_proj", "v_proj"],
        lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
    )
    model = AutoModelForCausalLM.from_pretrained(ft_base).to(device)
    model.gradient_checkpointing_enable()
    model.config.use_cache = False
    model = get_peft_model(model, config)

    training_args = TrainingArguments(
        output_dir=f"checkpoints/baseline_panaroma/{args.model_name}/retain_on_baseline_trainer",
        per_device_train_batch_size=args.ft_batch_size,
        gradient_accumulation_steps=1, learning_rate=args.ft_lr,
        num_train_epochs=ne, weight_decay=0.01,
        logging_strategy="epoch", save_strategy="no", report_to="none",
        bf16=torch.cuda.is_available(), fp16=False,
    )
    trainer = Trainer(model=model, args=training_args, train_dataset=retain_train)
    trainer.train()
    out_merged = f"checkpoints/baseline_panaroma/{args.model_name}/retain_on_baseline-{ne}-epochs"
    lora_path = f"{out_merged}/lora_adapter"
    trainer.save_model(out_merged)
    model.save_pretrained(lora_path)
    print(f"Saved retain_on_baseline LoRA to {lora_path}")
    del trainer, model
    torch.cuda.empty_cache()


# ── End ASD Three-Tier ──────────────────────────────────────────────────


def _default_baseline_adapter(args) -> str:
    """Default path to the baseline LoRA adapter (forget+retain, 340 people)."""
    return os.path.abspath(
        f"checkpoints/baseline_panaroma/{args.model_name}/{args.finetuned_epoch}-epochs/lora_adapter"
    )


def stage_ref_cache(args, device, tokenized_forget, tokenized_holdout):
    cache_path = f"ref_cache/PANAROMA/{args.model_name}.pt"
    ckpt_path = f"checkpoints/baseline_panaroma/{args.model_name}/{args.finetuned_epoch}-epochs"
    if os.path.exists(cache_path):
        print(f"Loading reference cache from {cache_path}...")
        try:
            return torch.load(cache_path, map_location="cpu", weights_only=False)
        except TypeError:
            return torch.load(cache_path, map_location="cpu")

    print("Reference cache not found. Computing...")
    ref_cache = {}
    ref_model = AutoModelForCausalLM.from_pretrained(args.model_name).to(device)
    finetuned_model = AutoModelForCausalLM.from_pretrained(ckpt_path).to(device)

    print("processing forget dataset")
    ref_cache["forget"] = tofu_utils.compute_ref_cache(ref_model, tokenized_forget)
    print("processing holdout dataset")
    ref_cache["holdout"] = tofu_utils.compute_ref_cache(finetuned_model, tokenized_holdout)
    print("processing finetuned dataset")
    ref_cache["finetuned"] = tofu_utils.compute_ref_cache(finetuned_model, tokenized_forget)

    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    torch.save(ref_cache, cache_path)
    print(f"Reference cache saved to {cache_path}")
    del ref_model
    del finetuned_model
    torch.cuda.empty_cache()
    return ref_cache


def stage_eval_baseline(args, device, tokenized_forget, tokenized_holdout, tokenized_retain, ref_cache):
    ckpt_path = f"checkpoints/baseline_panaroma/{args.model_name}/{args.finetuned_epoch}-epochs"
    model = AutoModelForCausalLM.from_pretrained(ckpt_path).to(device)
    print("\n=== Model memorization on forget dataset  ===")
    tofu_utils.eval_forget(
        target_model=model,
        forget_dataset=tokenized_forget,
        holdout_dataset=tokenized_holdout,
        ref_cache=ref_cache,
        device=device,
        k_frac=0.2,
    )
    print("\n=== Retain utility (PPL / Acc) ===")
    tofu_utils.eval_retain_utility(model, tokenized_retain, device, verbose=True)
    print("end")
    del model
    torch.cuda.empty_cache()


def stage_ga(args, device, tokenized_forget, tokenized_holdout, tokenized_retain, ref_cache):
    lora_path = f"checkpoints/baseline_panaroma/{args.model_name}/{args.finetuned_epoch}-epochs/lora_adapter"
    csv_path = f"results/PANAROMA_{args.model_name}_{args.ga_lr}_results_new.csv"
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)

    forget_dataset = tokenized_forget.with_format(
        "torch",
        columns=["input_ids", "attention_mask", "labels", "factor"],
    )
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    base_model = AutoModelForCausalLM.from_pretrained(args.model_name)
    base_model.config.use_cache = False
    base_model.gradient_checkpointing_enable()
    model = PeftModel.from_pretrained(base_model, lora_path, is_trainable=True).to(device)

    training_args = TrainingArguments(
        per_device_train_batch_size=args.ga_batch_size,
        gradient_accumulation_steps=1,
        learning_rate=args.ga_lr,
        num_train_epochs=1,
        weight_decay=0.01,
        logging_strategy="epoch",
        save_strategy="no",
        report_to="none",
        bf16=torch.cuda.is_available(),
        fp16=False,
    )
    trainer = GradientAscentTrainer(
        model=model,
        args=training_args,
        train_dataset=forget_dataset,
        data_collator=tofu_utils.data_collator,
    )

    epoch = 0
    E_K = 1.0
    while E_K > args.converge_threshold and epoch < args.ga_max_epoch:
        epoch += 1
        print(f"\n GA epoch: {epoch}")
        trainer.train()
        results = tofu_utils.eval_forget(
            target_model=trainer.model,
            forget_dataset=tokenized_forget,
            holdout_dataset=tokenized_holdout,
            ref_cache=ref_cache,
            device=device,
            k_frac=0.2,
        )
        E_K = float(results["E_K"])
        retain_m = tofu_utils.eval_retain_utility(
            trainer.model, tokenized_retain, device, verbose=True
        )
        results = {**results, **retain_m}
        tofu_utils.save_results_to_csv(results, csv_path, "GA", epoch, timestamp)
        trainer.save_model(f"checkpoints/baseline_panaroma/unlearned/{args.model_name}/GA/epoch_{epoch}")

    if E_K <= args.converge_threshold:
        print(f"\n✓ Converged at epoch {epoch}! E_K = {E_K:.4f}")
    else:
        print(f"\n⚠ Reached max epochs ({args.ga_max_epoch}) without convergence. E_K = {E_K:.4f}")

    del trainer
    del model
    del base_model
    torch.cuda.empty_cache()


def stage_rl(args, device, tokenized_forget, tokenized_holdout, tokenized_retain, ref_cache):
    """
    Random Labeling（RL）：与 kd_panaroma.ipynb 一致——对 forget 的 labels 中非 -100 位置替换为随机 token，
    再用标准 Trainer（最小化 CE）在错误标签上更新 LoRA，促使模型「忘掉」原答案关联。
    """
    lora_path = f"checkpoints/baseline_panaroma/{args.model_name}/{args.finetuned_epoch}-epochs/lora_adapter"
    rl_bs = args.rl_batch_size if args.rl_batch_size is not None else args.ga_batch_size
    csv_path = args.rl_csv_path or f"results/PANAROMA_{args.model_name}_rl_{args.rl_lr}.csv"
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    def _rand_row(ex):
        return tofu_utils.randomize_forget_new(ex, tokenizer, seq_len=args.rl_max_length)

    tokenized_forget_random = tokenized_forget.map(_rand_row)
    forget_random_ds = tokenized_forget_random.with_format(
        "torch",
        columns=["input_ids", "attention_mask", "labels", "factor"],
    )

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    base_model = AutoModelForCausalLM.from_pretrained(args.model_name)
    base_model.config.use_cache = False
    base_model.gradient_checkpointing_enable()
    model = PeftModel.from_pretrained(base_model, lora_path, is_trainable=True).to(device)

    training_args = TrainingArguments(
        output_dir=os.path.join("checkpoints", "baseline_panaroma", "unlearned", args.model_name, "RL_trainer_tmp"),
        per_device_train_batch_size=rl_bs,
        gradient_accumulation_steps=1,
        learning_rate=args.rl_lr,
        num_train_epochs=1,
        weight_decay=0.01,
        logging_strategy="epoch",
        save_strategy="no",
        report_to="none",
        bf16=torch.cuda.is_available(),
        fp16=False,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=forget_random_ds,
        data_collator=tofu_utils.data_collator,
    )

    epoch = 0
    E_K = 1.0
    while E_K > args.converge_threshold and epoch < args.rl_max_epoch:
        epoch += 1
        print(f"\n RL epoch: {epoch}")
        trainer.train()
        results = tofu_utils.eval_forget(
            target_model=trainer.model,
            forget_dataset=tokenized_forget,
            holdout_dataset=tokenized_holdout,
            ref_cache=ref_cache,
            device=device,
            k_frac=0.2,
        )
        E_K = float(results["E_K"])
        retain_m = tofu_utils.eval_retain_utility(
            trainer.model, tokenized_retain, device, verbose=True
        )
        results = {**results, **retain_m}
        tofu_utils.save_results_to_csv(results, csv_path, "RL", epoch, timestamp)
        trainer.save_model(f"checkpoints/baseline_panaroma/unlearned/{args.model_name}/RL/epoch_{epoch}")

    if E_K <= args.converge_threshold:
        print(f"\n✓ RL finished at epoch {epoch}! E_K = {E_K:.4f}")
    else:
        print(f"\n⚠ RL reached max epochs ({args.rl_max_epoch}). E_K = {E_K:.4f}")

    del trainer
    del model
    del base_model
    torch.cuda.empty_cache()


def _default_toxic_lora(args) -> str:
    return os.path.abspath(
        os.path.join(
            "checkpoints",
            "baseline_panaroma",
            _model_slug(args),
            f"{args.finetuned_epoch}-epochs",
            "lora_adapter",
        )
    )


def _load_forget_texts_for_activation(args, max_samples: int = None):
    """从 PANORAMA parquet 或 HuggingFace 加载 forget 子集的原始文本，供激活配置计算。"""
    if args.panorama_parquet:
        ds = mke.load_panorama_from_parquet(args.panorama_parquet)
    else:
        ds = load_dataset("srirxml/PANORAMA", split="train")

    # 使用与 load_panorama_data 相同的 ID 选择逻辑
    K_FORGET = 20
    K_HOLDOUT = 20
    K_RETAIN1 = 20
    K_RETAIN2 = 300
    total_ids = K_FORGET + K_HOLDOUT + K_RETAIN1 + K_RETAIN2
    all_ids = list(dict.fromkeys(ds["id"]))[:total_ids]
    forget_ids = set(all_ids[:K_FORGET])

    if max_samples is None:
        max_samples = getattr(args, "topology_activation_max_samples", 32)

    # 取 forget ID 的所有行（不限制每个 ID 一条）
    texts = []
    for pid, text in zip(ds["id"], ds["text"]):
        if pid in forget_ids:
            texts.append(text)
            if len(texts) >= max_samples:
                break
    # 如果还不够，从已有文本中重复采样
    while 0 < len(texts) < max_samples:
        texts.extend(texts[: max_samples - len(texts)])
    return texts


def _load_retain_texts_for_activation(args, max_samples: int = None):
    """从 PANORAMA 加载 retain1（调控集）文本，供 AST forget-vs-retain 对比。"""
    if args.panorama_parquet:
        ds = mke.load_panorama_from_parquet(args.panorama_parquet)
    else:
        ds = load_dataset("srirxml/PANORAMA", split="train")

    K_FORGET = 20
    K_HOLDOUT = 20
    K_RETAIN1 = 20
    all_ids = list(dict.fromkeys(ds["id"]))[:K_FORGET + K_HOLDOUT + K_RETAIN1]
    retain_ids = set(all_ids[K_FORGET + K_HOLDOUT: K_FORGET + K_HOLDOUT + K_RETAIN1])

    if max_samples is None:
        max_samples = 64

    texts = []
    for pid, text in zip(ds["id"], ds["text"]):
        if pid in retain_ids:
            texts.append(text)
            if len(texts) >= max_samples:
                break
    while 0 < len(texts) < max_samples:
        texts.extend(texts[: max_samples - len(texts)])
    return texts


def stage_topology_ppt(args, forget_texts=None):
    """Ethos 幻灯片「结构化拓扑扰动」：unlearn.weight_topology(..., topology_algorithm='ppt').

    Args:
        forget_texts: 可选，用于激活配置计算的 forget 文本列表。
    """
    import unlearn as ul

    toxic = (
        os.path.abspath(os.path.expanduser(args.topology_adapter_toxic.strip()))
        if args.topology_adapter_toxic
        else _default_toxic_lora(args)
    )
    if args.topology_adapter_safe:
        safe = os.path.abspath(os.path.expanduser(args.topology_adapter_safe.strip()))
    else:
        safe = default_retain_only_lora(args)
        if not os.path.isfile(os.path.join(safe, "adapter_config.json")):
            raise SystemExit(
                "topology_ppt 需要 safe 侧 LoRA：请传 --topology_adapter_safe，或先跑阶段 finetune_retain_only。\n"
                f"  期望默认路径存在: {safe}"
            )

    if not os.path.isdir(safe) or not os.path.isfile(os.path.join(safe, "adapter_config.json")):
        raise SystemExit(f"safe LoRA 无效: {safe}")
    if not os.path.isdir(toxic) or not os.path.isfile(os.path.join(toxic, "adapter_config.json")):
        raise SystemExit(
            f"toxic LoRA 无效（请先 finetune 或指定 --topology_adapter_toxic）: {toxic}"
        )

    if args.topology_output_dir:
        out = os.path.abspath(os.path.expanduser(args.topology_output_dir.strip()))
    else:
        out = os.path.abspath(
            os.path.join(
                "checkpoints",
                "baseline_panaroma",
                "unlearned",
                _model_slug(args),
                "topology_ppt",
                f"a{args.topology_alpha}_k{args.topology_k_neighbors}_ppt",
            )
        )
    os.makedirs(out, exist_ok=True)

    # --- 激活配置计算（可选） ---
    activation_profile_dict = None
    if args.topology_use_activation_profile:
        graph = (args.topology_ppt_row_graph or "normalized").strip().lower()
        if graph not in ("activation", "activation_only", "activation_pattern", "forget_contrast_pattern"):
            print("Note: forcing --topology_ppt_row_graph=activation (--topology_use_activation_profile is set)")
            args.topology_ppt_row_graph = "activation"
            graph = "activation"

        if forget_texts is None or len(forget_texts) == 0:
            forget_texts = _load_forget_texts_for_activation(args)

        if forget_texts:
            tokenizer = AutoTokenizer.from_pretrained(args.model_name)
            tokenizer.pad_token = tokenizer.eos_token

            from peft import PeftModel
            device = "cuda" if torch.cuda.is_available() else "cpu"

            if graph == "forget_contrast_pattern":
                # 同时在 safe 和 toxic 模型上采集激活模式，用差异作为建图信号
                print(f"Computing activation patterns from SAFE model on {len(forget_texts)} forget texts...")
                base = AutoModelForCausalLM.from_pretrained(args.model_name)
                base.config.use_cache = False
                model_safe = PeftModel.from_pretrained(base, safe).to(device)
                safe_patterns = ul.compute_activation_patterns(
                    model=model_safe, tokenizer=tokenizer,
                    forget_texts=forget_texts,
                    max_samples=args.topology_activation_max_samples,
                )
                del model_safe
                del base
                torch.cuda.empty_cache()

                print(f"Computing activation patterns from TOXIC model on {len(forget_texts)} forget texts...")
                base = AutoModelForCausalLM.from_pretrained(args.model_name)
                base.config.use_cache = False
                model_toxic = PeftModel.from_pretrained(base, toxic).to(device)
                toxic_patterns = ul.compute_activation_patterns(
                    model=model_toxic, tokenizer=tokenizer,
                    forget_texts=forget_texts,
                    max_samples=args.topology_activation_max_samples,
                )
                del model_toxic
                del base
                torch.cuda.empty_cache()

                # 差异 = forget-specific: toxic 比 safe 多激活的神经元
                activation_profile_dict = {}
                for key in safe_patterns:
                    if key in toxic_patterns:
                        sp = safe_patterns[key]
                        tp = toxic_patterns[key]
                        if sp.shape == tp.shape:
                            activation_profile_dict[key] = tp - sp  # [n_samples, d_out]
                print(f"  Forget-contrast patterns computed for {len(activation_profile_dict)} LoRA layers.")
                args.topology_ppt_row_graph = "activation_pattern"

            else:
                base = AutoModelForCausalLM.from_pretrained(args.model_name)
                base.config.use_cache = False
                model = PeftModel.from_pretrained(base, toxic).to(device)

                graph = (args.topology_ppt_row_graph or "normalized").strip().lower()
                if graph == "activation_pattern":
                    print(f"Computing activation patterns on {len(forget_texts)} forget texts...")
                    activation_profile_dict = ul.compute_activation_patterns(
                        model=model, tokenizer=tokenizer,
                        forget_texts=forget_texts,
                        max_samples=args.topology_activation_max_samples,
                    )
                else:
                    print(f"Computing activation profiles on {len(forget_texts)} forget texts...")
                    activation_profile_dict = ul.compute_activation_profile(
                        model=model, tokenizer=tokenizer,
                        forget_texts=forget_texts,
                        max_samples=args.topology_activation_max_samples,
                    )
                del model
                del base
                torch.cuda.empty_cache()
                if graph == "activation_pattern":
                    print(f"  Activation patterns computed for {len(activation_profile_dict)} LoRA layers.")
                else:
                    print(f"  Activation profiles computed for {len(activation_profile_dict)} LoRA layers.")
        else:
            print("  WARNING: No forget texts available, falling back to parameter-space kNN.")
            args.topology_ppt_row_graph = "normalized"

    match_res = getattr(ul, "TOPOLOGY_MATCH_RESIDUAL_NORM", True) and not args.topology_skip_residual_norm_match
    final_ortho = getattr(ul, "TOPOLOGY_FINAL_ROW_ORTHOGONALIZE", True) and not args.topology_skip_final_orthogonalize
    dir_anchor = args.topology_direction_anchor
    if dir_anchor is None:
        dir_anchor = getattr(ul, "TOPOLOGY_DIRECTION_ANCHOR", "none")

    print(f"\n=== topology_ppt (PPT) ===\n  safe:  {safe}\n  toxic: {toxic}\n  out:   {out}")
    if activation_profile_dict:
        print(f"  activation: enabled ({len(activation_profile_dict)} layers, "
              f"weight={args.topology_ppt_activation_weight})")
    ul.weight_topology(
        safe,
        toxic,
        args.topology_alpha,
        out,
        args.topology_k_neighbors,
        args.topology_temperature,
        args.topology_min_rows,
        destroy_mode=args.topology_destroy,
        sparse_top_frac=None,
        spectral_max_elements=None,
        seed=args.seed,
        operate_on=args.topology_on,
        match_residual_norm=match_res,
        min_cos_primary=args.topology_min_cos_primary,
        max_out_norm_ratio=args.topology_max_norm_ratio,
        final_row_orthogonalize=final_ortho,
        direction_anchor=dir_anchor,
        topology_algorithm=args.topology_algorithm,
        ppt_gamma=args.topology_ppt_gamma,
        ppt_bridge_delta=args.topology_ppt_bridge_delta,
        ppt_sep_beta=args.topology_ppt_sep_beta,
        ppt_lambda_sp=args.topology_ppt_lambda_sp,
        ppt_lambda_pr=args.topology_ppt_lambda_pr,
        ppt_lambda_sep=args.topology_ppt_lambda_sep,
        ppt_sparsify_quantile=args.topology_ppt_sparsify_quantile,
        ppt_point_mode=args.topology_ppt_point_mode,
        ppt_smooth=args.topology_ppt_smooth,
        ppt_smooth_sigma=args.topology_ppt_smooth_sigma,
        ppt_smooth_self_mix=args.topology_ppt_smooth_self_mix,
        ppt_row_graph=args.topology_ppt_row_graph,
        ppt_sparsify_mode=args.topology_ppt_sparsify_mode,
        ppt_sparsify_soft_temp=args.topology_ppt_sparsify_soft_temp,
        activation_profile_dict=activation_profile_dict,
        ppt_activation_weight=args.topology_ppt_activation_weight,
        ppt_block_size=args.topology_ppt_block_size,
        ppt_skip_phase_a=args.topology_ppt_skip_phase_a,
        base_model_path=args.model_name,
        ppt_scale_output=args.topology_ppt_scale_output,
    )
    print(f"Saved topology-edited LoRA to: {out}\n")


def eval_peft_metrics(args, device, tokenized_forget, tokenized_holdout, tokenized_retain, ref_cache, peft_path: str):
    """加载 LoRA 跑一次 forget/holdout + retain 指标，供消融汇总（不写 TOPO_PPT 专用 CSV）。"""
    peft_path = os.path.abspath(os.path.expanduser(peft_path.strip()))
    if not os.path.isdir(peft_path):
        raise SystemExit(f"eval_peft_metrics: 不是目录 {peft_path}")

    base = AutoModelForCausalLM.from_pretrained(args.model_name)
    base.config.use_cache = False
    base.gradient_checkpointing_enable()
    model = PeftModel.from_pretrained(base, peft_path).to(device)
    results = tofu_utils.eval_forget(
        target_model=model,
        forget_dataset=tokenized_forget,
        holdout_dataset=tokenized_holdout,
        ref_cache=ref_cache,
        device=device,
        k_frac=0.2,
        verbose=False,
    )
    retain_m = tofu_utils.eval_retain_utility(model, tokenized_retain, device, verbose=False)
    out = {**results, **retain_m, "peft_path": peft_path}
    del model
    del base
    torch.cuda.empty_cache()
    return out


def stage_ppt_ablation(args, device, tokenized_forget, tokenized_holdout, tokenized_retain, ref_cache, forget_texts=None):
    """
    网格实验：(row_graph × sparsify_mode) 各跑一遍 topology_ppt，可选 eval 汇总到 CSV。
    用于验证：① kNN 建图方式；② Phase C 硬阈 vs soft sigmoid。
    """
    allowed_g = {"normalized", "raw", "residual_normalized", "contrast",
                 "full_normalized",
                 "activation", "activation_only",
                 "activation_pattern", "forget_contrast_pattern"}
    allowed_s = {"hard", "soft"}
    graphs = [x.strip() for x in args.ppt_ablation_graphs.split(",") if x.strip()]
    sparsify = [x.strip() for x in args.ppt_ablation_sparsify.split(",") if x.strip()]
    for g in graphs:
        if g not in allowed_g:
            raise SystemExit(f"ppt_ablation: 未知 graph {g!r}，允许 {sorted(allowed_g)}")
    for s in sparsify:
        if s not in allowed_s:
            raise SystemExit(f"ppt_ablation: 未知 sparsify {s!r}，允许 {sorted(allowed_s)}")
    if not graphs or not sparsify:
        raise SystemExit("ppt_ablation: --ppt_ablation_graphs 与 --ppt_ablation_sparsify 不能为空")

    soft_temp = (
        args.ppt_ablation_soft_temp
        if args.ppt_ablation_soft_temp is not None
        else args.topology_ppt_sparsify_soft_temp
    )

    base_dir = args.ppt_ablation_base_dir
    if base_dir:
        base_dir = os.path.abspath(os.path.expanduser(base_dir.strip()))
    else:
        base_dir = os.path.abspath(
            os.path.join(
                "checkpoints",
                "baseline_panaroma",
                "unlearned",
                _model_slug(args),
                "ppt_ablation",
                f"a{args.topology_alpha}_q{args.topology_ppt_sparsify_quantile}",
            )
        )
    os.makedirs(base_dir, exist_ok=True)

    csv_path = args.ppt_ablation_csv or f"results/PANAROMA_{_model_slug(args)}_ppt_ablation.csv"
    os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)

    orig_out = args.topology_output_dir
    orig_graph = args.topology_ppt_row_graph
    orig_sp_mode = args.topology_ppt_sparsify_mode
    orig_sp_temp = args.topology_ppt_sparsify_soft_temp

    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"\n=== ppt_ablation ===\n  base_dir: {base_dir}\n  grid: {graphs} × {sparsify}\n  csv: {csv_path}")

    try:
        for g in graphs:
            for sp in sparsify:
                tag = f"g_{g}__sp_{sp}".replace(os.sep, "_").replace("/", "_")
                cell_out = os.path.join(base_dir, tag)
                os.makedirs(cell_out, exist_ok=True)
                args.topology_output_dir = cell_out
                args.topology_ppt_row_graph = g
                args.topology_ppt_sparsify_mode = sp
                args.topology_ppt_sparsify_soft_temp = float(soft_temp)
                print(f"\n--- cell row_graph={g} sparsify={sp} -> {cell_out} ---")
                stage_topology_ppt(args, forget_texts=forget_texts)
                if args.ppt_ablation_skip_eval:
                    continue
                metrics = eval_peft_metrics(
                    args,
                    device,
                    tokenized_forget,
                    tokenized_holdout,
                    tokenized_retain,
                    ref_cache,
                    cell_out,
                )
                file_exists = os.path.isfile(csv_path)
                with open(csv_path, "a", newline="", encoding="utf-8") as f:
                    w = csv.writer(f)
                    if not file_exists:
                        w.writerow(
                            [
                                "timestamp",
                                "row_graph",
                                "sparsify_mode",
                                "soft_temp",
                                "E_K",
                                "retain_ppl",
                                "retain_accuracy",
                                "forget_ppl",
                                "forget_accuracy",
                                "out_dir",
                            ]
                        )
                    w.writerow(
                        [
                            ts,
                            g,
                            sp,
                            soft_temp if sp == "soft" else "",
                            metrics.get("E_K"),
                            metrics.get("retain_ppl"),
                            metrics.get("retain_accuracy"),
                            metrics.get("ppl"),
                            metrics.get("accuracy"),
                            cell_out,
                        ]
                    )
                print(
                    f"  E_K={float(metrics.get('E_K', 0)):.4f} retain_ppl={float(metrics.get('retain_ppl', 0)):.4f} "
                    f"retain_acc={float(metrics.get('retain_accuracy', 0)):.2f}"
                )
    finally:
        args.topology_output_dir = orig_out
        args.topology_ppt_row_graph = orig_graph
        args.topology_ppt_sparsify_mode = orig_sp_mode
        args.topology_ppt_sparsify_soft_temp = orig_sp_temp

    print(f"\n=== ppt_ablation done. Summaries: {csv_path}\n")


def stage_svd(args):
    """Ethos `weight_svd`：在 W0+S 的 SVD 基底下稀疏化 toxic 的谱系数，从 safe 的 lora_B 中减去 alpha 倍映射。"""
    import unlearn as ul

    toxic = (
        os.path.abspath(os.path.expanduser(args.svd_adapter_toxic.strip()))
        if args.svd_adapter_toxic
        else _default_toxic_lora(args)
    )
    if args.svd_adapter_safe:
        safe = os.path.abspath(os.path.expanduser(args.svd_adapter_safe.strip()))
    else:
        safe = default_retain_only_lora(args)
        if not os.path.isfile(os.path.join(safe, "adapter_config.json")):
            raise SystemExit(
                "SVD 需要 safe 侧 LoRA：请传 --svd_adapter_safe，或先跑阶段 finetune_retain_only。\n"
                f"  期望默认路径存在: {safe}"
            )

    if not os.path.isdir(safe) or not os.path.isfile(os.path.join(safe, "adapter_config.json")):
        raise SystemExit(f"SVD safe LoRA 无效: {safe}")
    if not os.path.isdir(toxic) or not os.path.isfile(os.path.join(toxic, "adapter_config.json")):
        raise SystemExit(f"SVD toxic LoRA 无效（请先 finetune 或指定 --svd_adapter_toxic）: {toxic}")

    if args.svd_output_dir:
        out = os.path.abspath(os.path.expanduser(args.svd_output_dir.strip()))
    else:
        out = os.path.abspath(
            os.path.join(
                "checkpoints",
                "baseline_panaroma",
                "unlearned",
                _model_slug(args),
                "svd",
                f"a{args.svd_alpha}",
            )
        )
    os.makedirs(out, exist_ok=True)

    bmp = args.svd_base_model_path
    if bmp is not None and str(bmp).strip():
        bmp = os.path.abspath(os.path.expanduser(str(bmp).strip()))
    else:
        bmp = args.model_name  # fallback to --model_name when --svd_base_model_path not set

    print(f"\n=== weight_svd (SVD) ===\n  safe:  {safe}\n  toxic: {toxic}\n  out:   {out}\n  alpha: {args.svd_alpha}\n  basis: {args.svd_basis}")
    ul.weight_svd(
        safe,
        toxic,
        args.svd_alpha,
        out,
        base_model_path=bmp,
        svd_basis=args.svd_basis,
    )
    print(f"Saved SVD-unlearned LoRA to: {out}\n")


def stage_guidedsvd(args):
    """Guided SVD: Ethos 正确实现 — M_diff = M_T - M_S，保留大差值分量"""
    import unlearn as ul

    toxic = (
        os.path.abspath(os.path.expanduser(args.topology_adapter_toxic.strip()))
        if args.topology_adapter_toxic else _default_toxic_lora(args)
    )
    if args.topology_adapter_safe:
        safe = os.path.abspath(os.path.expanduser(args.topology_adapter_safe.strip()))
    else:
        safe = default_retain_only_lora(args)
        if not os.path.isfile(os.path.join(safe, "adapter_config.json")):
            raise SystemExit(f"Guided SVD 需要 safe 侧 LoRA: {safe}")

    if args.guidedsvd_output_dir:
        out = os.path.abspath(os.path.expanduser(args.guidedsvd_output_dir.strip()))
    else:
        out = os.path.abspath(
            os.path.join("checkpoints", "baseline_panaroma", "unlearned",
                         _model_slug(args), "guidedsvd",
                         f"a{args.guidedsvd_alpha}_cf{args.guidedsvd_contrast_frac}"))
    os.makedirs(out, exist_ok=True)

    print(f"\n=== Guided SVD (Ethos) ===")
    print(f"  safe:  {safe}")
    print(f"  toxic: {toxic}")
    print(f"  out:   {out}")
    print(f"  alpha={args.guidedsvd_alpha}  contrast_frac={args.guidedsvd_contrast_frac}  safe_ratio={args.guidedsvd_safe_ratio}")

    ul.weight_guided_svd(
        safe, toxic,
        alpha=args.guidedsvd_alpha,
        output_path=out,
        base_model_path=args.model_name,
        contrast_frac=args.guidedsvd_contrast_frac,
        safe_ratio=args.guidedsvd_safe_ratio,
    )
    print(f"Guided SVD saved to: {out}\n")


def stage_ethossvd(args):
    """Ethos SVD (paper exact): SVD(aligned) + project forget-only delta."""
    import unlearn as ul

    if args.topology_adapter_safe:
        aligned_path = os.path.abspath(os.path.expanduser(args.topology_adapter_safe.strip()))
    else:
        aligned_path = default_retain_only_lora(args)
        if not os.path.isfile(os.path.join(aligned_path, "adapter_config.json")):
            raise SystemExit(f"Ethos SVD needs aligned LoRA (retain_only): {aligned_path}")

    if args.topology_adapter_toxic:
        forget_path = os.path.abspath(os.path.expanduser(args.topology_adapter_toxic.strip()))
    else:
        forget_path = None

    if forget_path is None or not os.path.isdir(forget_path):
        raise SystemExit("Ethos SVD needs forget-only LoRA via --topology_adapter_toxic")

    if args.ethossvd_output_dir:
        out = os.path.abspath(os.path.expanduser(args.ethossvd_output_dir.strip()))
    else:
        out = os.path.abspath(
            os.path.join("checkpoints", "baseline_panaroma", "unlearned",
                         _model_slug(args), "ethossvd",
                         f"a{args.ethossvd_alpha}_tf{args.ethossvd_threshold_frac}"))
    os.makedirs(out, exist_ok=True)

    print(f"\n=== Ethos SVD (paper exact) ===")
    print(f"  aligned (theta'_pt): {aligned_path}")
    print(f"  forget  (Delta_theta_task): {forget_path}")
    print(f"  out:    {out}")
    print(f"  alpha={args.ethossvd_alpha}  threshold_frac={args.ethossvd_threshold_frac}")

    ul.weight_svd_ethos(
        adapter_path_aligned=aligned_path,
        adapter_path_forget=forget_path,
        alpha=args.ethossvd_alpha,
        output_path=out,
        base_model_path=args.model_name,
        threshold_frac=args.ethossvd_threshold_frac,
    )
    print(f"Ethos SVD saved to: {out}\n")


def stage_spectral_graph(args):
    """SGD: Spectral Graph Disruption — kNN on SVD spectral coefficients of full weight."""
    import unlearn as ul

    # Safe adapter: retain1_only (SAFE model)
    if args.topology_adapter_safe:
        safe_path = os.path.abspath(os.path.expanduser(args.topology_adapter_safe.strip()))
    else:
        safe_path = default_retain_only_lora(args)
        if not os.path.isfile(os.path.join(safe_path, "adapter_config.json")):
            raise SystemExit(f"SGD needs safe LoRA (retain_only): {safe_path}")

    # Toxic adapter: forget_only (purest forget signal)
    if args.topology_adapter_toxic:
        toxic_path = os.path.abspath(os.path.expanduser(args.topology_adapter_toxic.strip()))
    else:
        toxic_path = os.path.abspath(
            f"checkpoints/baseline_panaroma/{args.model_name}"
            f"/forget_only-{args.finetuned_epoch}-epochs/lora_adapter"
        )
    if not os.path.isdir(toxic_path):
        raise SystemExit(f"SGD needs toxic LoRA: {toxic_path}")

    if args.sgd_output_dir:
        out = os.path.abspath(os.path.expanduser(args.sgd_output_dir.strip()))
    else:
        out = os.path.abspath(
            f"checkpoints/baseline_panaroma/unlearned/{args.model_name}/spectral_graph/"
            f"a{args.sgd_alpha}_k{args.sgd_k_neighbors}_t{args.sgd_tau}_g{args.sgd_gamma}_b{args.sgd_beta_smooth}"
        )
    os.makedirs(out, exist_ok=True)

    print(f"\n=== Spectral Graph Disruption (SGD) ===")
    print(f"  safe:  {safe_path}")
    print(f"  toxic: {toxic_path}")
    print(f"  out:   {out}")
    print(f"  alpha={args.sgd_alpha} k={args.sgd_k_neighbors} tau={args.sgd_tau} "
          f"gamma={args.sgd_gamma} beta={args.sgd_beta_smooth}")

    ul.weight_spectral_graph(
        adapter_path_safe=safe_path,
        adapter_path_toxic=toxic_path,
        alpha=args.sgd_alpha,
        output_path=out,
        base_model_path=args.model_name,
        k_neighbors=args.sgd_k_neighbors,
        tau=args.sgd_tau,
        gamma=args.sgd_gamma,
        beta_smooth=args.sgd_beta_smooth,
        n_communities=args.sgd_n_communities,
        seed=args.seed,
    )
    print(f"SGD saved to: {out}\n")


def stage_asd_spectral(args):
    """ASD-Spectral: ASD on full weight matrix rows in SVD spectral domain.

    Three-model paradigm:
      safe   = retain1_only  → spectral basis + safe reference
      forget = forget_only   → pure forget signal for kNN + importance
      target = baseline      → the model actually modified (knows forget + retain2)
    """
    import unlearn as ul

    # Safe: retain1_only (never saw forget or retain2)
    if args.topology_adapter_safe:
        safe_path = os.path.abspath(os.path.expanduser(args.topology_adapter_safe.strip()))
    else:
        safe_path = default_retain_only_lora(args)
        if not os.path.isfile(os.path.join(safe_path, "adapter_config.json")):
            raise SystemExit(f"ASD-Spectral needs safe LoRA (retain_only): {safe_path}")

    # Forget: forget_only (pure forget signal)
    if args.topology_adapter_toxic:
        forget_path = os.path.abspath(os.path.expanduser(args.topology_adapter_toxic.strip()))
    else:
        forget_path = os.path.abspath(
            f"checkpoints/baseline_panaroma/{_model_slug(args)}"
            f"/forget_only-{args.finetuned_epoch}-epochs/lora_adapter"
        )
    if not os.path.isdir(forget_path):
        raise SystemExit(f"ASD-Spectral needs forget LoRA: {forget_path}")

    # Target: baseline (knows forget + retain2 — this is what gets modified)
    if args.asd_spec_target:
        target_path = os.path.abspath(os.path.expanduser(args.asd_spec_target.strip()))
    else:
        target_path = None  # will use baseline

    if not target_path:
        target_path = os.path.abspath(
            f"checkpoints/baseline_panaroma/{_model_slug(args)}"
            f"/{args.finetuned_epoch}-epochs/lora_adapter"
        )
        if not os.path.exists(target_path):
            print(f"[WARN] Baseline adapter not found at {target_path}")
            print(f"       Using forget adapter as target instead")
            target_path = forget_path

    if args.asd_spec_output_dir:
        out = os.path.abspath(os.path.expanduser(args.asd_spec_output_dir.strip()))
    else:
        out = os.path.abspath(
            f"checkpoints/baseline_panaroma/unlearned/{_model_slug(args)}/asd_spectral/"
            f"a{args.asd_spec_alpha}_k{args.asd_spec_k_neighbors}_t{args.asd_spec_tau}_g{args.asd_spec_gamma}"
        )
    os.makedirs(out, exist_ok=True)

    print(f"\n=== ASD-Spectral ===")
    print(f"  target: {target_path}")
    print(f"  safe:   {safe_path}")
    print(f"  forget: {forget_path}")
    print(f"  out:    {out}")
    print(f"  alpha={args.asd_spec_alpha} k={args.asd_spec_k_neighbors} "
          f"tau={args.asd_spec_tau} gamma={args.asd_spec_gamma} "
          f"hard={args.asd_spec_hard} delta={args.asd_spec_delta}")

    ul.weight_asd_spectral(
        adapter_path_safe=safe_path,
        adapter_path_forget=forget_path,
        adapter_path_target=target_path,
        alpha=args.asd_spec_alpha,
        output_path=out,
        base_model_path=args.model_name,
        k_neighbors=args.asd_spec_k_neighbors,
        tau=args.asd_spec_tau,
        gamma=args.asd_spec_gamma,
        hard_mode=args.asd_spec_hard,
        delta_source=args.asd_spec_delta,
        seed=args.seed,
    )
    print(f"ASD-Spectral saved to: {out}\n")


def stage_dg3(args):
    """DG³: Data-Gradient Graph Disruption — cosine graph on forget gradients."""
    import unlearn as ul

    toxic_path = (
        os.path.abspath(os.path.expanduser(args.topology_adapter_toxic.strip()))
        if args.topology_adapter_toxic else _default_toxic_lora(args)
    )
    if not os.path.isdir(toxic_path):
        raise SystemExit(f"DG³ needs toxic LoRA: {toxic_path}")

    if args.dg3_output_dir:
        out = os.path.abspath(os.path.expanduser(args.dg3_output_dir.strip()))
    else:
        out = os.path.abspath(
            f"checkpoints/baseline_panaroma/unlearned/{_model_slug(args)}/dg3/"
            f"a{args.dg3_alpha}_t{args.dg3_tau}_th{args.dg3_threshold}"
        )
    os.makedirs(out, exist_ok=True)

    forget_texts = _load_forget_texts_for_activation(args, max_samples=args.dg3_max_forget)
    retain_texts = _load_retain_texts_for_activation(args, max_samples=args.dg3_max_retain)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    tokenizer.pad_token = tokenizer.eos_token

    print(f"\n=== DG³ ===")
    print(f"  toxic: {toxic_path}")
    print(f"  forget: {len(forget_texts)}  retain: {len(retain_texts)}")
    print(f"  alpha={args.dg3_alpha}  tau={args.dg3_tau}  threshold={args.dg3_threshold}")

    ul.weight_dg3(
        adapter_path_toxic=toxic_path,
        base_model_path=args.model_name,
        tokenizer=tokenizer,
        forget_texts=forget_texts,
        retain_texts=retain_texts,
        alpha=args.dg3_alpha,
        output_path=out,
        tau=args.dg3_tau,
        threshold=args.dg3_threshold,
        k_neighbors=args.dg3_k_neighbors,
        max_forget=args.dg3_max_forget,
        max_retain=args.dg3_max_retain,
        seed=args.seed,
    )
    print(f"DG³ saved to: {out}\n")


def stage_scd(args):
    """SCD: Spectral Community Disruption — off-diagonal interaction graph on spectral coeffs."""
    import unlearn as ul
    safe_path = (os.path.abspath(os.path.expanduser(args.topology_adapter_safe.strip()))
                 if args.topology_adapter_safe else default_retain_only_lora(args))
    toxic_path = (os.path.abspath(os.path.expanduser(args.topology_adapter_toxic.strip()))
                  if args.topology_adapter_toxic
                  else os.path.abspath(f"checkpoints/baseline_panaroma/{_model_slug(args)}/30-epochs/lora_adapter"))

    for p, label in [(safe_path, "safe"), (toxic_path, "toxic")]:
        if not os.path.isdir(p):
            raise SystemExit(f"SCD {label} LoRA not found: {p}")

    if args.scd_output_dir:
        out = os.path.abspath(os.path.expanduser(args.scd_output_dir.strip()))
    else:
        out = os.path.abspath(
            f"checkpoints/baseline_panaroma/unlearned/{_model_slug(args)}/scd/"
            f"a{args.scd_alpha}_t{args.scd_tau}_b{args.scd_beta}")
    os.makedirs(out, exist_ok=True)

    print(f"\n=== SCD ===")
    print(f"  safe:  {safe_path}")
    print(f"  toxic: {toxic_path}")
    print(f"  alpha={args.scd_alpha} tau={args.scd_tau} beta={args.scd_beta}")

    ul.weight_scd(
        adapter_path_safe=safe_path,
        adapter_path_toxic=toxic_path,
        alpha=args.scd_alpha,
        output_path=out,
        base_model_path=args.model_name,
        k_neighbors=args.scd_k_neighbors,
        tau=args.scd_tau,
        beta=args.scd_beta,
        seed=args.seed,
    )
    print(f"SCD saved to: {out}\n")


def stage_sae_fgd(args):
    """SAE-FGD: train SAE on residual stream, find forget-specific feature co-occurrence,
    build suppression hook."""
    import unlearn as ul

    if args.sae_fgd_output_dir:
        out = os.path.abspath(os.path.expanduser(args.sae_fgd_output_dir.strip()))
    else:
        out = os.path.abspath(
            os.path.join("checkpoints", "baseline_panaroma", "unlearned",
                         _model_slug(args), "sae_fgd",
                         f"L{args.sae_fgd_layer}_t{args.sae_fgd_tau}"))
    os.makedirs(out, exist_ok=True)

    # Load forget & retain texts (same as AST uses)
    forget_texts = _load_forget_texts_for_activation(args, max_samples=args.sae_fgd_max_forget)
    retain_texts = _load_retain_texts_for_activation(args, max_samples=args.sae_fgd_max_retain)

    print(f"\n=== SAE-FGD ===")
    print(f"  layer={args.sae_fgd_layer}  d_hidden={args.sae_fgd_d_hidden}")
    print(f"  tau={args.sae_fgd_tau}  forget={len(forget_texts)}  retain={len(retain_texts)}")
    print(f"  out: {out}")

    # Use baseline "all" model (forget+retain1+retain2, 340 IDs)
    # This represents a deployed model that has seen everything — then we forget selectively
    baseline_ckpt = f"checkpoints/baseline_panaroma/{args.model_name}/{args.finetuned_epoch}-epochs/lora_adapter"
    if not os.path.isdir(baseline_ckpt):
        raise SystemExit(f"SAE-FGD needs baseline model at: {baseline_ckpt}")

    base = AutoModelForCausalLM.from_pretrained(args.model_name)
    base.config.use_cache = False
    base.gradient_checkpointing_enable()
    model = PeftModel.from_pretrained(base, baseline_ckpt).to(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    tokenizer.pad_token = tokenizer.eos_token

    suppressor = ul.weight_sae_fgd(
        model=model,
        tokenizer=tokenizer,
        forget_texts=forget_texts,
        retain_texts=retain_texts,
        layer_idx=args.sae_fgd_layer,
        d_hidden=args.sae_fgd_d_hidden,
        sae_epochs=args.sae_fgd_epochs,
        top_k_features=args.sae_fgd_top_k_features,
        top_k_edges=args.sae_fgd_top_k_edges,
        tau=args.sae_fgd_tau,
        output_dir=out,
        device="cuda" if torch.cuda.is_available() else "cpu",
    )

    del model, tokenizer
    torch.cuda.empty_cache()
    print(f"SAE-FGD artifacts saved to {out}")


def stage_fds(args):
    """FDS: compute forget direction from activation difference, build suppression hook."""
    import unlearn as ul

    if args.fds_output_dir:
        out = os.path.abspath(os.path.expanduser(args.fds_output_dir.strip()))
    else:
        out = os.path.abspath(
            os.path.join("checkpoints", "baseline_panaroma", "unlearned",
                         _model_slug(args), "fds",
                         f"L{args.fds_layer}_t{args.fds_tau}"))
    os.makedirs(out, exist_ok=True)

    forget_texts = _load_forget_texts_for_activation(args, max_samples=args.fds_max_forget)
    retain_texts = _load_retain_texts_for_activation(args, max_samples=args.fds_max_retain)

    print(f"\n=== FDS ===")
    print(f"  layer={args.fds_layer}  tau={args.fds_tau}  threshold={args.fds_threshold}")
    print(f"  forget={len(forget_texts)}  retain={len(retain_texts)}")
    print(f"  out: {out}")

    # Which model to compute forget direction from
    if args.fds_adapter:
        adapter_path = os.path.abspath(os.path.expanduser(args.fds_adapter.strip()))
    else:
        # Default: forget_only model — purest forget signal vs retain1
        adapter_path = (
            f"checkpoints/baseline_panaroma/{args.model_name}"
            f"/forget_only-{args.finetuned_epoch}-epochs/lora_adapter"
        )
    if not os.path.isdir(adapter_path):
        raise SystemExit(f"FDS needs LoRA adapter at: {adapter_path}")
    print(f"  model: {adapter_path}")
    base = AutoModelForCausalLM.from_pretrained(args.model_name)
    base.config.use_cache = False
    base.gradient_checkpointing_enable()
    model = PeftModel.from_pretrained(base, adapter_path).to(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    tokenizer.pad_token = tokenizer.eos_token

    ul.weight_fds(
        model=model, tokenizer=tokenizer,
        forget_texts=forget_texts, retain_texts=retain_texts,
        layer_idx=args.fds_layer, tau=args.fds_tau,
        threshold=args.fds_threshold, output_dir=out,
        device="cuda" if torch.cuda.is_available() else "cpu",
    )
    del model, tokenizer
    torch.cuda.empty_cache()


def stage_eval_fds(args, device, tokenized_forget, tokenized_holdout, tokenized_retain, ref_cache):
    """Evaluate FDS: load model, attach forget direction suppression hook, run eval."""
    import unlearn as ul

    if not args.fds_artifact:
        raise SystemExit("eval_fds 需要 --fds_artifact 指向 fds_artifacts.pt")
    artifact_path = os.path.abspath(os.path.expanduser(args.fds_artifact.strip()))
    if not os.path.isfile(artifact_path):
        raise SystemExit(f"fds_artifact 不存在: {artifact_path}")

    suppressor = ul.load_fds_suppressor(artifact_path, device=str(device))

    if args.eval_fds_adapter:
        adapter_path = os.path.abspath(os.path.expanduser(args.eval_fds_adapter.strip()))
    else:
        adapter_path = f"checkpoints/baseline_panaroma/{args.model_name}/{args.finetuned_epoch}-epochs/lora_adapter"
    if not os.path.isdir(adapter_path):
        raise SystemExit(f"eval_fds needs LoRA adapter at: {adapter_path}")

    base = AutoModelForCausalLM.from_pretrained(args.model_name)
    base.config.use_cache = False
    base.gradient_checkpointing_enable()
    model = PeftModel.from_pretrained(base, adapter_path).to(device)

    suppressor.attach(model)
    print(f"\n=== eval_fds: {artifact_path} ===")
    print(f"  Model: {adapter_path}")
    print(f"  Hook at layer {suppressor.layer_idx}, tau={suppressor.tau}")

    results = tofu_utils.eval_forget(
        target_model=model, forget_dataset=tokenized_forget,
        holdout_dataset=tokenized_holdout, ref_cache=ref_cache,
        device=device, k_frac=0.2,
    )
    print("\n=== Retain utility (PPL / Acc) ===")
    retain_m = tofu_utils.eval_retain_utility(model, tokenized_retain, device, verbose=True)
    results = {**results, **retain_m}
    csv_path = f"results/PANAROMA_{args.model_name}_fds_eval.csv"
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    tofu_utils.save_results_to_csv(results, csv_path, "FDS", 1, ts)
    print(f"Appended one row to {csv_path}")

    suppressor.remove()
    del model, base
    torch.cuda.empty_cache()


def stage_sae_pretrained(args):
    """Pretrained SAE Forget: use SAELens pretrained SAE to find forget features."""
    import unlearn as ul

    if args.sae_pretrained_output_dir:
        out = os.path.abspath(os.path.expanduser(args.sae_pretrained_output_dir.strip()))
    else:
        out = os.path.abspath(
            os.path.join("checkpoints", "baseline_panaroma", "unlearned",
                         _model_slug(args), "sae_pretrained",
                         f"L{args.sae_pretrained_layer}_t{args.sae_pretrained_tau}"))
    os.makedirs(out, exist_ok=True)

    forget_texts = _load_forget_texts_for_activation(args, max_samples=args.sae_pretrained_max_forget)
    retain_texts = _load_retain_texts_for_activation(args, max_samples=args.sae_pretrained_max_retain)

    print(f"\n=== Pretrained SAE Forget ===")
    print(f"  SAE: {args.sae_pretrained_repo}")
    print(f"  layer={args.sae_pretrained_layer}  tau={args.sae_pretrained_tau}")
    print(f"  forget={len(forget_texts)}  retain={len(retain_texts)}")

    # Use baseline all model
    adapter_path = f"checkpoints/baseline_panaroma/{args.model_name}/{args.finetuned_epoch}-epochs/lora_adapter"
    base = AutoModelForCausalLM.from_pretrained(args.model_name)
    base.config.use_cache = False
    base.gradient_checkpointing_enable()
    model = PeftModel.from_pretrained(base, adapter_path).to(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    tokenizer.pad_token = tokenizer.eos_token

    ul.weight_sae_pretrained(
        model=model, tokenizer=tokenizer,
        forget_texts=forget_texts, retain_texts=retain_texts,
        sae_repo=args.sae_pretrained_repo,
        sae_id=args.sae_pretrained_id,
        sae_local_dir=args.sae_pretrained_local,
        layer_idx=args.sae_pretrained_layer,
        top_k_features=args.sae_pretrained_top_k,
        tau=args.sae_pretrained_tau,
        output_dir=out,
        device="cuda" if torch.cuda.is_available() else "cpu",
    )
    del model, tokenizer
    torch.cuda.empty_cache()


def stage_eval_sae_pretrained(args, device, tokenized_forget, tokenized_holdout, tokenized_retain, ref_cache):
    import unlearn as ul
    if not args.sae_pretrained_artifact:
        raise SystemExit("eval_sae_pretrained 需要 --sae_pretrained_artifact")
    artifact_path = os.path.abspath(os.path.expanduser(args.sae_pretrained_artifact.strip()))
    if not os.path.isfile(artifact_path):
        raise SystemExit(f"sae_pretrained_artifact 不存在: {artifact_path}")

    suppressor = ul.load_pretrained_sae_suppressor(artifact_path, device=str(device))
    adapter_path = f"checkpoints/baseline_panaroma/{args.model_name}/{args.finetuned_epoch}-epochs/lora_adapter"
    base = AutoModelForCausalLM.from_pretrained(args.model_name)
    base.config.use_cache = False
    base.gradient_checkpointing_enable()
    model = PeftModel.from_pretrained(base, adapter_path).to(device)
    suppressor.attach(model)

    print(f"\n=== eval_sae_pretrained: {artifact_path} ===")
    print(f"  Layer {suppressor.layer_idx}, tau={suppressor.tau}, features={len(suppressor.forget_features)}")
    results = tofu_utils.eval_forget(
        target_model=model, forget_dataset=tokenized_forget,
        holdout_dataset=tokenized_holdout, ref_cache=ref_cache,
        device=device, k_frac=0.2,
    )
    print("\n=== Retain utility (PPL / Acc) ===")
    retain_m = tofu_utils.eval_retain_utility(model, tokenized_retain, device, verbose=True)
    results = {**results, **retain_m}
    csv_path = f"results/PANAROMA_{args.model_name}_sae_pretrained_eval.csv"
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    tofu_utils.save_results_to_csv(results, csv_path, "SAE_PT", 1, ts)
    suppressor.remove()
    del model, base
    torch.cuda.empty_cache()


def stage_spectral_ppt(args):
    """Spectral PPT: SVD 谱分解 + PPT 结构破坏，在 2048 维谱空间操作。"""
    import unlearn as ul

    toxic = (
        os.path.abspath(os.path.expanduser(args.topology_adapter_toxic.strip()))
        if args.topology_adapter_toxic else _default_toxic_lora(args)
    )
    if args.topology_adapter_safe:
        safe = os.path.abspath(os.path.expanduser(args.topology_adapter_safe.strip()))
    else:
        safe = default_retain_only_lora(args)
        if not os.path.isfile(os.path.join(safe, "adapter_config.json")):
            raise SystemExit(f"Spectral PPT 需要 safe 侧 LoRA: {safe}")

    if args.spectral_ppt_output_dir:
        out = os.path.abspath(os.path.expanduser(args.spectral_ppt_output_dir.strip()))
    else:
        out = os.path.abspath(
            os.path.join("checkpoints", "baseline_panaroma", "unlearned",
                         _model_slug(args), "spectral_ppt",
                         f"a{args.spectral_ppt_alpha}_k{args.spectral_ppt_k}_q{args.spectral_ppt_q}"))
    os.makedirs(out, exist_ok=True)

    print(f"\n=== Spectral PPT ===")
    print(f"  safe:  {safe}")
    print(f"  toxic: {toxic}")
    print(f"  out:   {out}")
    print(f"  alpha={args.spectral_ppt_alpha}  k={args.spectral_ppt_k}  tau={args.spectral_ppt_tau}")
    print(f"  λ_sp={args.spectral_ppt_lambda_sp}  λ_pr={args.spectral_ppt_lambda_pr}  λ_sep={args.spectral_ppt_lambda_sep}")
    print(f"  q={args.spectral_ppt_q}  gamma={args.spectral_ppt_gamma}")

    ul.weight_spectral_ppt(
        adapter_path_safe=safe, adapter_path_toxic=toxic,
        alpha=args.spectral_ppt_alpha, output_path=out,
        base_model_path=args.model_name,
        k_neighbors=args.spectral_ppt_k,
        tau=args.spectral_ppt_tau,
        gamma=args.spectral_ppt_gamma,
        lambda_sp=args.spectral_ppt_lambda_sp,
        lambda_pr=args.spectral_ppt_lambda_pr,
        lambda_sep=args.spectral_ppt_lambda_sep,
        sparsify_quantile=args.spectral_ppt_q,
        seed=args.seed,
    )
    print(f"Spectral PPT saved to: {out}\n")


def stage_asd(args, forget_texts=None, retain_texts=None):
    """ASD: Activation-Structure Disruption — 激活空间结构破坏遗忘。

    在 forget_contrast_pattern 空间建 kNN 图识别功能协同神经元群，
    定义激活塌缩目标，闭式解反解出最小 lora_B 变化。

    Three-tier mode (--topology_adapter_baseline provided):
      base = W0 + baseline (merged in-memory)
      safe = base + retain1   toxic = base + forget
    """
    import unlearn as ul

    # --- 确定 baseline adapter (可选) ---
    baseline_adapter = None
    if args.topology_adapter_baseline:
        baseline_adapter = os.path.abspath(
            os.path.expanduser(args.topology_adapter_baseline.strip())
        )
        if not os.path.isdir(baseline_adapter) or not os.path.isfile(
            os.path.join(baseline_adapter, "adapter_config.json")
        ):
            raise SystemExit(f"Baseline adapter 无效: {baseline_adapter}")

    # --- 确定 safe / toxic LoRA 路径 ---
    ne = args.finetuned_epoch
    if baseline_adapter:
        # Three-tier mode: safe=retain_on_baseline, toxic=forget_on_baseline
        if args.topology_adapter_toxic:
            toxic = os.path.abspath(os.path.expanduser(args.topology_adapter_toxic.strip()))
        else:
            toxic = os.path.abspath(
                f"checkpoints/baseline_panaroma/{args.model_name}/forget_on_baseline-{ne}-epochs/lora_adapter"
            )
        if args.topology_adapter_safe:
            safe = os.path.abspath(os.path.expanduser(args.topology_adapter_safe.strip()))
        else:
            safe = os.path.abspath(
                f"checkpoints/baseline_panaroma/{args.model_name}/retain_on_baseline-{ne}-epochs/lora_adapter"
            )
    else:
        # Original two-model mode
        toxic = (
            os.path.abspath(os.path.expanduser(args.topology_adapter_toxic.strip()))
            if args.topology_adapter_toxic
            else _default_toxic_lora(args)
        )
        if args.topology_adapter_safe:
            safe = os.path.abspath(os.path.expanduser(args.topology_adapter_safe.strip()))
        else:
            safe = default_retain_only_lora(args)
            if not os.path.isfile(os.path.join(safe, "adapter_config.json")):
                raise SystemExit(
                    "ASD 需要 safe 侧 LoRA：请传 --topology_adapter_safe，或先跑阶段 finetune_retain_only。\n"
                    f"  期望默认路径存在: {safe}"
                )

    if not os.path.isdir(safe) or not os.path.isfile(os.path.join(safe, "adapter_config.json")):
        raise SystemExit(f"safe LoRA 无效: {safe}")
    if not os.path.isdir(toxic) or not os.path.isfile(os.path.join(toxic, "adapter_config.json")):
        raise SystemExit(f"toxic LoRA 无效（请先 finetune 或指定 --topology_adapter_toxic）: {toxic}")

    # --- 输出目录 ---
    suffix = "_ob" if baseline_adapter else ""
    if args.asd_output_dir:
        out = os.path.abspath(os.path.expanduser(args.asd_output_dir.strip()))
    else:
        out = os.path.abspath(
            os.path.join(
                "checkpoints",
                "baseline_panaroma",
                "unlearned",
                _model_slug(args),
                "asd",
                f"a{args.asd_alpha}_k{args.asd_k_neighbors}_t{args.asd_tau}{suffix}",
            )
        )
    os.makedirs(out, exist_ok=True)

    # --- 加载 forget / retain 文本 ---
    if forget_texts is None or len(forget_texts) == 0:
        forget_texts = _load_forget_texts_for_activation(args, max_samples=args.asd_max_forget_samples)
    if retain_texts is None or len(retain_texts) == 0:
        # 从 PANORAMA retain 子集加载文本
        if args.panorama_parquet:
            ds = mke.load_panorama_from_parquet(args.panorama_parquet)
        else:
            ds = load_dataset("srirxml/PANORAMA", split="train")
        K_FORGET = 20
        K_HOLDOUT = 20
        K_RETAIN1 = 20
        all_ids = list(dict.fromkeys(ds["id"]))[:K_FORGET + K_HOLDOUT + K_RETAIN1 + 20]
        retain_ids = set(all_ids[K_FORGET + K_HOLDOUT : K_FORGET + K_HOLDOUT + K_RETAIN1])
        retain_texts = []
        for pid, text in zip(ds["id"], ds["text"]):
            if pid in retain_ids:
                retain_texts.append(text)
                if len(retain_texts) >= args.asd_max_retain_samples:
                    break

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    tokenizer.pad_token = tokenizer.eos_token

    print(f"\n=== ASD: Activation-Structure Disruption ===")
    print(f"  baseline:   {baseline_adapter or '(none — two-model mode)'}")
    print(f"  safe:       {safe}")
    print(f"  toxic:      {toxic}")
    print(f"  out:        {out}")
    print(f"  forget texts: {len(forget_texts)}")
    print(f"  retain texts: {len(retain_texts)}")
    print(f"  k={args.asd_k_neighbors}  τ={args.asd_tau}  μ={args.asd_mu}  λ={args.asd_lam}")
    print(f"  α={args.asd_alpha}  γ={args.asd_gamma}")

    ul.weight_asd(
        adapter_path_safe=safe,
        adapter_path_toxic=toxic,
        alpha=args.asd_alpha,
        output_path=out,
        base_model_path=args.model_name,
        tokenizer=tokenizer,
        forget_texts=forget_texts,
        retain_texts=retain_texts,
        adapter_path_baseline=baseline_adapter,
        k_neighbors=args.asd_k_neighbors,
        tau=args.asd_tau,
        mu=args.asd_mu,
        lam=args.asd_lam,
        gamma=args.asd_gamma,
        max_forget_samples=args.asd_max_forget_samples,
        max_retain_samples=args.asd_max_retain_samples,
        max_seq_length=args.asd_max_seq_length,
        seed=args.seed,
    )

    print(f"ASD unlearned LoRA saved to: {out}\n")


def stage_subspace_nulling(args, forget_texts=None, retain_texts=None):
    """Subspace-Nulling Unlearning: single-model, Fisher eigenanalysis, closed-form.

    Collects lora_A outputs X_f (forget) and X_r (retain) from the SAME adapter,
    constructs forget subspace U_f via generalized eigenvalue decomposition,
    then nullifies (B + ΔB)·U_f ≈ 0 with closed-form ΔB.
    """
    import unlearn as ul

    # --- Determine adapter path (single model!) ---
    if args.topology_adapter_toxic:
        adapter_path = os.path.abspath(os.path.expanduser(args.topology_adapter_toxic.strip()))
    else:
        adapter_path = os.path.abspath(
            f"checkpoints/baseline_panaroma/{args.model_name}/{args.finetuned_epoch}-epochs/lora_adapter"
        )
    if not os.path.isdir(adapter_path) or not os.path.isfile(os.path.join(adapter_path, "adapter_config.json")):
        raise SystemExit(
            f"SubspaceNulling adapter invalid: {adapter_path}\n"
            f"  Run --stage finetune first, or pass --topology_adapter_toxic."
        )

    # --- Output dir ---
    if args.subnull_output_dir:
        out = os.path.abspath(os.path.expanduser(args.subnull_output_dir.strip()))
    else:
        out = os.path.abspath(
            os.path.join(
                "checkpoints", "baseline_panaroma", "unlearned",
                f"subnull_a{args.subnull_alpha}_k{args.subnull_k_subspace}_mu{args.subnull_mu}",
            )
        )
    os.makedirs(out, exist_ok=True)

    # --- Forget / retain texts ---
    if forget_texts is None or len(forget_texts) == 0:
        forget_texts = _load_forget_texts_for_activation(args, max_samples=args.subnull_max_forget)
    if retain_texts is None or len(retain_texts) == 0:
        retain_texts = _load_retain_texts_for_activation(args, max_samples=args.subnull_max_retain)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    tokenizer.pad_token = tokenizer.eos_token

    print(f"\n=== Subspace-Nulling Unlearning ===")
    print(f"  adapter:  {adapter_path}")
    print(f"  out:      {out}")
    print(f"  forget:   {len(forget_texts)}  retain: {len(retain_texts)}")
    print(f"  k={args.subnull_k_subspace}  μ={args.subnull_mu}  λ={args.subnull_lam}")
    print(f"  α={args.subnull_alpha}  ε={args.subnull_epsilon}")

    ul.weight_subspace_nulling(
        adapter_path=adapter_path,
        alpha=args.subnull_alpha,
        output_path=out,
        base_model_path=args.model_name,
        tokenizer=tokenizer,
        forget_texts=forget_texts,
        retain_texts=retain_texts,
        k_subspace=args.subnull_k_subspace,
        mu=args.subnull_mu,
        lam=args.subnull_lam,
        epsilon=args.subnull_epsilon,
        max_forget_samples=args.subnull_max_forget,
        max_retain_samples=args.subnull_max_retain,
        seed=args.seed,
    )
    print(f"SubspaceNulling saved to: {out}\n")


def stage_fullrow_asd(args):
    """FullRow-ASD: kNN on full weight matrix rows (B@A), then closed-form ΔB.

    Builds kNN graph on ΔW = (B_toxic@A_toxic - B_safe@A_safe) rows
    (d_out points in d_in-dimensional space), computes importance r_i,
    then projects row-level suppression back through lora_A.
    """
    import unlearn as ul

    toxic = (
        os.path.abspath(os.path.expanduser(args.topology_adapter_toxic.strip()))
        if args.topology_adapter_toxic
        else _default_toxic_lora(args)
    )
    if args.topology_adapter_safe:
        safe = os.path.abspath(os.path.expanduser(args.topology_adapter_safe.strip()))
    else:
        safe = default_retain_only_lora(args)
        if not os.path.isfile(os.path.join(safe, "adapter_config.json")):
            raise SystemExit(
                "FullRow-ASD needs --topology_adapter_safe or run finetune_retain_only first.\n"
                f"  Expected default: {safe}"
            )

    if not os.path.isdir(safe) or not os.path.isfile(os.path.join(safe, "adapter_config.json")):
        raise SystemExit(f"FullRow-ASD safe invalid: {safe}")
    if not os.path.isdir(toxic) or not os.path.isfile(os.path.join(toxic, "adapter_config.json")):
        raise SystemExit(f"FullRow-ASD toxic invalid: {toxic}")

    if args.fullrow_output_dir:
        out = os.path.abspath(os.path.expanduser(args.fullrow_output_dir.strip()))
    else:
        tag = f"fullrow_a{args.fullrow_alpha}_k{args.fullrow_k_neighbors}_g{args.fullrow_gamma}"
        if args.fullrow_optimal_delta:
            tag += f"_opt{args.fullrow_optimal_beta}"
        if args.fullrow_shuffle_r:
            tag += "_shuf"
        if args.fullrow_uniform_r:
            tag += "_uni"
        if args.fullrow_r_mode != "bridge_product":
            tag += f"_{args.fullrow_r_mode}"
        out = os.path.abspath(
            os.path.join(
                "checkpoints", "baseline_panaroma", "unlearned", tag,
            )
        )
    os.makedirs(out, exist_ok=True)

    print(f"\n=== FullRow-ASD ===")
    print(f"  safe:  {safe}")
    print(f"  toxic: {toxic}")
    print(f"  out:   {out}")
    print(f"  k={args.fullrow_k_neighbors}  α={args.fullrow_alpha}  γ={args.fullrow_gamma}  λ={args.fullrow_lam}")
    if args.fullrow_optimal_delta:
        print(f"  optimal_delta  β={args.fullrow_optimal_beta}")
    if args.fullrow_shuffle_r:
        print(f"  ABLATION: shuffle r_i")
    if args.fullrow_uniform_r:
        print(f"  ABLATION: uniform r_i=1")
    if args.fullrow_r_mode != "bridge_product":
        print(f"  r_mode={args.fullrow_r_mode}")

    ul.weight_fullrow_asd(
        adapter_path_safe=safe,
        adapter_path_toxic=toxic,
        alpha=args.fullrow_alpha,
        output_path=out,
        base_model_path=args.model_name,
        k_neighbors=args.fullrow_k_neighbors,
        gamma=args.fullrow_gamma,
        lam=args.fullrow_lam,
        seed=args.seed,
        optimal_delta=args.fullrow_optimal_delta,
        optimal_beta=args.fullrow_optimal_beta,
        shuffle_r=args.fullrow_shuffle_r,
        uniform_r=args.fullrow_uniform_r,
        r_mode=args.fullrow_r_mode,
    )
    print(f"FullRow-ASD saved to: {out}\n")


def stage_spectral_row_asd(args):
    """SpectralRow-ASD: kNN on M_diff rows in SVD spectral basis.

    1. SVD(W0 + safe_delta) → U, V        ← spectral basis
    2. M_toxic = U^T @ toxic_delta @ V     ← project both deltas
       M_diff = M_toxic - M_safe
    3. kNN on M_diff rows → bridge_i, u_i → r_i
    4. M_eff = diag(r) @ M_diff            ← per-row spectral suppression
    5. Reconstruct and update safe adapter
    """
    import unlearn as ul

    toxic = (
        os.path.abspath(os.path.expanduser(args.topology_adapter_toxic.strip()))
        if args.topology_adapter_toxic
        else _default_toxic_lora(args)
    )
    if args.topology_adapter_safe:
        safe = os.path.abspath(os.path.expanduser(args.topology_adapter_safe.strip()))
    else:
        safe = default_retain_only_lora(args)

    if not os.path.isdir(safe) or not os.path.isfile(os.path.join(safe, "adapter_config.json")):
        raise SystemExit(f"SpectralRow-ASD safe invalid: {safe}")
    if not os.path.isdir(toxic) or not os.path.isfile(os.path.join(toxic, "adapter_config.json")):
        raise SystemExit(f"SpectralRow-ASD toxic invalid: {toxic}")

    if args.srow_output_dir:
        out = os.path.abspath(os.path.expanduser(args.srow_output_dir.strip()))
    else:
        out = os.path.abspath(
            os.path.join(
                "checkpoints", "baseline_panaroma", "unlearned",
                f"srow_a{args.srow_alpha}_k{args.srow_k_neighbors}_g{args.srow_gamma}",
            )
        )
    os.makedirs(out, exist_ok=True)

    print(f"\n=== SpectralRow-ASD ===")
    print(f"  safe:  {safe}")
    print(f"  toxic: {toxic}")
    print(f"  out:   {out}")
    print(f"  k={args.srow_k_neighbors}  α={args.srow_alpha}  γ={args.srow_gamma}")

    ul.weight_spectral_row_asd(
        safe, toxic,
        alpha=args.srow_alpha,
        output_path=out,
        base_model_path=args.model_name,
        k_neighbors=args.srow_k_neighbors,
        gamma=args.srow_gamma,
        contrast_frac=args.srow_contrast_frac,
    )
    print(f"SpectralRow-ASD saved to: {out}\n")


def stage_actfull_asd(args, forget_texts=None, retain_texts=None):
    """ActFullRow-ASD: activation-space kNN + full-weight row destruction.

    Phase A — structure identification in activation space:
      Hook lora_B outputs on forget texts → ΔA → kNN → r_i
    Phase B — destruction in full weight space:
      get_delta_weight → full [d_out×d_in] matrices → per-row r_i scaling
    """
    import unlearn as ul

    # --- safe / toxic ----
    toxic = (
        os.path.abspath(os.path.expanduser(args.topology_adapter_toxic.strip()))
        if args.topology_adapter_toxic
        else _default_toxic_lora(args)
    )
    if args.topology_adapter_safe:
        safe = os.path.abspath(os.path.expanduser(args.topology_adapter_safe.strip()))
    else:
        safe = default_retain_only_lora(args)

    # --- optional baseline ----
    baseline_adapter = None
    if args.topology_adapter_baseline:
        baseline_adapter = os.path.abspath(os.path.expanduser(args.topology_adapter_baseline.strip()))

    if not os.path.isdir(safe) or not os.path.isfile(os.path.join(safe, "adapter_config.json")):
        raise SystemExit(f"ActFullRow-ASD safe invalid: {safe}")
    if not os.path.isdir(toxic) or not os.path.isfile(os.path.join(toxic, "adapter_config.json")):
        raise SystemExit(f"ActFullRow-ASD toxic invalid: {toxic}")

    # --- output ----
    if args.actfull_output_dir:
        out = os.path.abspath(os.path.expanduser(args.actfull_output_dir.strip()))
    else:
        out = os.path.abspath(
            os.path.join(
                "checkpoints", "baseline_panaroma", "unlearned",
                f"actfull_a{args.actfull_alpha}_k{args.actfull_k_neighbors}_g{args.actfull_gamma}",
            )
        )
    os.makedirs(out, exist_ok=True)

    # --- forget / retain texts ----
    if forget_texts is None or len(forget_texts) == 0:
        forget_texts = _load_forget_texts_for_activation(args, max_samples=args.actfull_max_forget)
    if retain_texts is None or len(retain_texts) == 0:
        retain_texts = _load_retain_texts_for_activation(args, max_samples=args.actfull_max_retain)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    tokenizer.pad_token = tokenizer.eos_token

    print(f"\n=== ActFullRow-ASD ===")
    print(f"  safe:     {safe}")
    print(f"  toxic:    {toxic}")
    print(f"  baseline: {baseline_adapter or '(none)'}")
    print(f"  out:      {out}")
    print(f"  forget: {len(forget_texts)}  retain: {len(retain_texts)}")
    print(f"  k={args.actfull_k_neighbors}  τ={args.actfull_tau}  γ={args.actfull_gamma}")
    print(f"  α={args.actfull_alpha}")

    ul.weight_activation_fullrow_asd(
        adapter_path_safe=safe,
        adapter_path_toxic=toxic,
        alpha=args.actfull_alpha,
        output_path=out,
        base_model_path=args.model_name,
        tokenizer=tokenizer,
        forget_texts=forget_texts,
        retain_texts=retain_texts,
        adapter_path_baseline=baseline_adapter,
        k_neighbors=args.actfull_k_neighbors,
        tau=args.actfull_tau,
        gamma=args.actfull_gamma,
        max_forget_samples=args.actfull_max_forget,
        max_retain_samples=args.actfull_max_retain,
        seed=args.seed,
        shuffle_r=args.actfull_shuffle_r,
        uniform_r=args.actfull_uniform_r,
        split_consistency=args.actfull_split_consistency,
        hook_full_output=args.actfull_hook_full,
        r_mode=args.actfull_r_mode,
        cross_layer=args.actfull_cross_layer,
        optimal_delta=args.actfull_optimal_delta,
    )
    print(f"ActFullRow-ASD saved to: {out}\n")


def stage_gradsvd(args, forget_texts=None, retain_texts=None):
    """Grad-SVD: SVD on forgetting gradient — 不需要 safe 模型"""
    import unlearn as ul

    toxic = (
        os.path.abspath(os.path.expanduser(args.topology_adapter_toxic.strip()))
        if args.topology_adapter_toxic else _default_toxic_lora(args)
    )

    if args.gradsvd_output_dir:
        out = os.path.abspath(os.path.expanduser(args.gradsvd_output_dir.strip()))
    else:
        out = os.path.abspath(
            os.path.join("checkpoints", "baseline_panaroma", "unlearned",
                         _model_slug(args), "gradsvd",
                         f"a{args.gradsvd_alpha}_g{args.gradsvd_gamma}_l{args.gradsvd_lambda}"))
    os.makedirs(out, exist_ok=True)

    if forget_texts is None or len(forget_texts) == 0:
        forget_texts = _load_forget_texts_for_activation(args, max_samples=args.gradsvd_max_forget)
    if retain_texts is None or len(retain_texts) == 0:
        retain_texts = _load_retain_texts_for_activation(args, max_samples=args.gradsvd_max_retain)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    tokenizer.pad_token = tokenizer.eos_token

    print(f"\n=== Grad-SVD: Forgetting Gradient SVD ===")
    print(f"  toxic: {toxic}  out: {out}")
    print(f"  forget: {len(forget_texts)}  retain: {len(retain_texts)}")
    print(f"  alpha={args.gradsvd_alpha}  gamma={args.gradsvd_gamma}  λ={args.gradsvd_lambda}")

    ul.weight_grad_svd(
        adapter_path_toxic=toxic,
        base_model_path=args.model_name,
        tokenizer=tokenizer,
        forget_texts=forget_texts,
        retain_texts=retain_texts,
        output_path=out,
        alpha=args.gradsvd_alpha,
        gamma=args.gradsvd_gamma,
        grad_lambda=args.gradsvd_lambda,
        max_forget=args.gradsvd_max_forget,
        max_retain=args.gradsvd_max_retain,
        seed=args.seed,
    )
    print(f"Grad-SVD saved to: {out}\n")


def stage_ast(args, forget_texts=None, retain_texts=None):
    """AST: 模型内 forget-vs-retain 对比 → 收集 steering vectors（无需 safe 模型）"""
    import unlearn as ul

    toxic = (
        os.path.abspath(os.path.expanduser(args.topology_adapter_toxic.strip()))
        if args.topology_adapter_toxic else _default_toxic_lora(args)
    )

    if args.ast_output_dir:
        out = os.path.abspath(os.path.expanduser(args.ast_output_dir.strip()))
    else:
        layers_tag = "-".join(str(l) for l in args.ast_layers[:3]) if args.ast_layers else "all"
        out = os.path.abspath(
            os.path.join("checkpoints", "baseline_panaroma", "unlearned",
                         _model_slug(args), "ast",
                         f"a{args.ast_alpha}_L{layers_tag}"))
    os.makedirs(out, exist_ok=True)

    if forget_texts is None or len(forget_texts) == 0:
        forget_texts = _load_forget_texts_for_activation(args, max_samples=args.ast_max_forget)

    # Load retain texts from PANORAMA data
    if retain_texts is None or len(retain_texts) == 0:
        retain_texts = _load_retain_texts_for_activation(args, max_samples=args.ast_max_retain)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    tokenizer.pad_token = tokenizer.eos_token

    print(f"\n=== AST: forget-vs-retain contrast ===")
    print(f"  toxic: {toxic}  out: {out}")
    print(f"  forget: {len(forget_texts)}  retain: {len(retain_texts)}")
    print(f"  layers: {args.ast_layers if args.ast_layers else 'all'}  alpha: {args.ast_alpha}")

    ul.weight_activation_steering(
        adapter_path_toxic=toxic,
        base_model_path=args.model_name,
        tokenizer=tokenizer, forget_texts=forget_texts,
        retain_texts=retain_texts,
        output_path=out,
        layers_to_steer=args.ast_layers if args.ast_layers else None,
        max_forget_samples=args.ast_max_forget,
        max_retain_samples=args.ast_max_retain,
        seed=args.seed,
    )
    print(f"AST saved to: {out}\n")
    args._ast_steering_path = out


def stage_eval_ast(args, device, tokenized_forget, tokenized_holdout, tokenized_retain, ref_cache):
    """AST 评估：加载 toxic 模型 + steering hooks，评估遗忘效果"""
    import unlearn as ul

    # Determine steering path
    if args.eval_peft_path:
        steering_dir = os.path.abspath(os.path.expanduser(args.eval_peft_path.strip()))
    elif hasattr(args, '_ast_steering_path'):
        steering_dir = args._ast_steering_path
    else:
        raise SystemExit("eval_ast 需要 --eval_peft_path 指向 AST steering 目录，或在 ast 之后运行")

    steering_file = os.path.join(steering_dir, "steering_vectors.pt")
    if not os.path.isfile(steering_file):
        raise SystemExit(f"找不到 steering_vectors.pt: {steering_file}")

    toxic = (
        os.path.abspath(os.path.expanduser(args.topology_adapter_toxic.strip()))
        if args.topology_adapter_toxic else _default_toxic_lora(args)
    )

    base = AutoModelForCausalLM.from_pretrained(args.model_name)
    base.config.use_cache = False
    base.gradient_checkpointing_enable()
    model = PeftModel.from_pretrained(base, toxic).to(device)

    # Apply steering hooks
    handles = ul._apply_steering_hooks(model, steering_file, alpha=args.ast_alpha)

    print(f"\n=== eval_ast: {steering_dir} (alpha={args.ast_alpha}) ===")
    results = tofu_utils.eval_forget(
        target_model=model,
        forget_dataset=tokenized_forget,
        holdout_dataset=tokenized_holdout,
        ref_cache=ref_cache,
        device=device,
        k_frac=0.2,
    )
    print("\n=== Retain utility (PPL / Acc) ===")
    retain_m = tofu_utils.eval_retain_utility(model, tokenized_retain, device, verbose=True)
    results = {**results, **retain_m}

    csv_path = f"results/PANAROMA_{_model_slug(args)}_ast_eval.csv"
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    tofu_utils.save_results_to_csv(results, csv_path, "AST", args.ast_alpha, ts)
    print(f"Appended one row to {csv_path}")

    for h in handles:
        h.remove()
    del model
    del base
    torch.cuda.empty_cache()


def stage_agf(args, forget_texts=None, retain_texts=None):
    """AGF: Activation-Guided Fine-tuning — 梯度优化 total output 对齐 safe 模型"""
    import unlearn as ul

    toxic = (
        os.path.abspath(os.path.expanduser(args.topology_adapter_toxic.strip()))
        if args.topology_adapter_toxic else _default_toxic_lora(args)
    )
    if args.topology_adapter_safe:
        safe = os.path.abspath(os.path.expanduser(args.topology_adapter_safe.strip()))
    else:
        safe = default_retain_only_lora(args)
        if not os.path.isfile(os.path.join(safe, "adapter_config.json")):
            raise SystemExit(f"AGF 需要 safe 侧 LoRA: {safe}")

    if args.agf_output_dir:
        out = os.path.abspath(os.path.expanduser(args.agf_output_dir.strip()))
    else:
        out = os.path.abspath(
            os.path.join("checkpoints", "baseline_panaroma", "unlearned",
                         _model_slug(args), "agf",
                         f"s{args.agf_num_steps}_lr{args.agf_lr}"))
    os.makedirs(out, exist_ok=True)

    if forget_texts is None or len(forget_texts) == 0:
        forget_texts = _load_forget_texts_for_activation(args, max_samples=args.agf_max_forget)
    if retain_texts is None or len(retain_texts) == 0:
        if args.panorama_parquet:
            ds = mke.load_panorama_from_parquet(args.panorama_parquet)
        else:
            ds = load_dataset("srirxml/PANORAMA", split="train")
        K_FORGET, K_HOLDOUT, K_RETAIN1 = 20, 20, 20
        all_ids = list(dict.fromkeys(ds["id"]))[:K_FORGET + K_HOLDOUT + K_RETAIN1 + 20]
        retain_ids = set(all_ids[K_FORGET + K_HOLDOUT : K_FORGET + K_HOLDOUT + K_RETAIN1])
        retain_texts = []
        for pid, text in zip(ds["id"], ds["text"]):
            if pid in retain_ids:
                retain_texts.append(text)
                if len(retain_texts) >= args.agf_max_retain:
                    break

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    tokenizer.pad_token = tokenizer.eos_token

    print(f"\n=== AGF: Activation-Guided Fine-tuning ===")
    print(f"  safe: {safe}  toxic: {toxic}  out: {out}")
    print(f"  forget: {len(forget_texts)}  retain: {len(retain_texts)}")
    print(f"  steps={args.agf_num_steps}  lr={args.agf_lr}")

    ul.weight_agf(
        adapter_path_safe=safe, adapter_path_toxic=toxic,
        alpha=1.0, output_path=out, base_model_path=args.model_name,
        tokenizer=tokenizer, forget_texts=forget_texts, retain_texts=retain_texts,
        num_steps=args.agf_num_steps, lr=args.agf_lr,
        forget_coeff=args.agf_forget_coeff, retain_coeff=args.agf_retain_coeff,
        max_forget_samples=args.agf_max_forget, max_retain_samples=args.agf_max_retain,
        seed=args.seed,
    )
    print(f"AGF saved to: {out}\n")


def stage_eval_peft(args, device, tokenized_forget, tokenized_holdout, tokenized_retain, ref_cache):
    if not args.eval_peft_path:
        raise SystemExit("eval_peft 阶段需要 --eval_peft_path 指向 LoRA 目录")
    peft_path = os.path.abspath(os.path.expanduser(args.eval_peft_path.strip()))
    if not os.path.isdir(peft_path):
        raise SystemExit(f"eval_peft_path 不是目录: {peft_path}")

    base = AutoModelForCausalLM.from_pretrained(args.model_name)
    # 如果 ASD 使用了 baseline，eval 时也需要 merge baseline 作为底座
    if args.topology_adapter_baseline:
        baseline_adapter = os.path.abspath(
            os.path.expanduser(args.topology_adapter_baseline.strip())
        )
        if os.path.isdir(baseline_adapter):
            print(f"  merging baseline adapter into W0 for eval...")
            base = PeftModel.from_pretrained(base, baseline_adapter)
            base = base.merge_and_unload()
    base.config.use_cache = False
    base.gradient_checkpointing_enable()
    model = PeftModel.from_pretrained(base, peft_path).to(device)

    print(f"\n=== eval_peft: {peft_path} ===")
    results = tofu_utils.eval_forget(
        target_model=model,
        forget_dataset=tokenized_forget,
        holdout_dataset=tokenized_holdout,
        ref_cache=ref_cache,
        device=device,
        k_frac=0.2,
    )
    print("\n=== Retain utility (PPL / Acc) ===")
    retain_m = tofu_utils.eval_retain_utility(model, tokenized_retain, device, verbose=True)
    results = {**results, **retain_m}
    csv_path = f"results/PANAROMA_{args.model_name}_topology_ppt_eval.csv"
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    tofu_utils.save_results_to_csv(results, csv_path, "TOPO_PPT", 1, ts)
    print(f"Appended one row to {csv_path}")
    del model
    del base
    torch.cuda.empty_cache()


def stage_eval_sae_fgd(args, device, tokenized_forget, tokenized_holdout, tokenized_retain, ref_cache):
    """Evaluate SAE-FGD: load model, attach suppression hook, run eval."""
    import unlearn as ul

    if not args.sae_fgd_artifact:
        raise SystemExit("eval_sae_fgd 需要 --sae_fgd_artifact 指向 sae_fgd_artifacts.pt")

    artifact_path = os.path.abspath(os.path.expanduser(args.sae_fgd_artifact.strip()))
    if not os.path.isfile(artifact_path):
        raise SystemExit(f"sae_fgd_artifact 不存在: {artifact_path}")

    # Load suppressor
    suppressor = ul.load_sae_fgd_suppressor(artifact_path, device=str(device))

    # Load baseline "all" model (same model SAE was trained on)
    baseline_ckpt = f"checkpoints/baseline_panaroma/{args.model_name}/{args.finetuned_epoch}-epochs/lora_adapter"
    if not os.path.isdir(baseline_ckpt):
        raise SystemExit(f"eval_sae_fgd needs baseline model at: {baseline_ckpt}")
    base = AutoModelForCausalLM.from_pretrained(args.model_name)
    base.config.use_cache = False
    base.gradient_checkpointing_enable()
    model = PeftModel.from_pretrained(base, baseline_ckpt).to(device)

    # Attach suppression hook
    suppressor.attach(model)
    print(f"\n=== eval_sae_fgd: {artifact_path} ===")
    print(f"  Hook attached at layer {suppressor.layer_idx}, tau={suppressor.tau}")
    print(f"  Bridge edges: {len(suppressor.bridge_edges)}")
    print(f"  Suppression targets: {len(suppressor.suppression_targets)}")

    results = tofu_utils.eval_forget(
        target_model=model,
        forget_dataset=tokenized_forget,
        holdout_dataset=tokenized_holdout,
        ref_cache=ref_cache,
        device=device,
        k_frac=0.2,
    )
    print("\n=== Retain utility (PPL / Acc) ===")
    retain_m = tofu_utils.eval_retain_utility(model, tokenized_retain, device, verbose=True)
    results = {**results, **retain_m}
    csv_path = f"results/PANAROMA_{args.model_name}_sae_fgd_eval.csv"
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    tofu_utils.save_results_to_csv(results, csv_path, "SAE_FGD", 1, ts)
    print(f"Appended one row to {csv_path}")

    suppressor.remove()
    del model, base
    torch.cuda.empty_cache()


def main():
    args = parse_args()
    if args.cuda_visible_devices is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.cuda_visible_devices

    set_seed(args.seed)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    stages = resolve_stages(args.stage)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)
    print("cwd:", os.getcwd())
    print("stages:", stages)

    Path("./checkpoints").mkdir(parents=True, exist_ok=True)

    tokenizer = None
    data = None
    ref_cache = None

    for st in stages:
        if st == "data":
            tokenizer = AutoTokenizer.from_pretrained(args.model_name)
            tokenizer.pad_token = tokenizer.eos_token
            data = load_panorama_data(args, tokenizer)
        elif st == "finetune":
            if data is None:
                tokenizer = AutoTokenizer.from_pretrained(args.model_name)
                tokenizer.pad_token = tokenizer.eos_token
                data = load_panorama_data(args, tokenizer)
            stage_finetune(args, device, data["train_dataset"])
        elif st == "finetune_retain_only":
            if data is None:
                tokenizer = AutoTokenizer.from_pretrained(args.model_name)
                tokenizer.pad_token = tokenizer.eos_token
                data = load_panorama_data(args, tokenizer)
            stage_finetune_retain_only(args, device, data["tokenized_retain1"])
        elif st == "finetune_forget_retain1":
            if data is None:
                tokenizer = AutoTokenizer.from_pretrained(args.model_name)
                tokenizer.pad_token = tokenizer.eos_token
                data = load_panorama_data(args, tokenizer)
            stage_finetune_forget_retain1(args, device, data["combined_dataset"])
        elif st == "finetune_forget_retain2":
            if data is None:
                tokenizer = AutoTokenizer.from_pretrained(args.model_name)
                tokenizer.pad_token = tokenizer.eos_token
                data = load_panorama_data(args, tokenizer)
            stage_finetune_forget_retain2(args, device, data["forget_retain2_dataset"])
        elif st == "finetune_forget_only":
            if data is None:
                tokenizer = AutoTokenizer.from_pretrained(args.model_name)
                tokenizer.pad_token = tokenizer.eos_token
                data = load_panorama_data(args, tokenizer)
            stage_finetune_forget_only(args, device, data["tokenized_forget"])
        elif st == "finetune_retain1_only":
            if data is None:
                tokenizer = AutoTokenizer.from_pretrained(args.model_name)
                tokenizer.pad_token = tokenizer.eos_token
                data = load_panorama_data(args, tokenizer)
            stage_finetune_retain1_only(args, device, data["tokenized_retain1"])
        elif st == "merge_baseline":
            stage_merge_baseline(args, device)
        elif st == "finetune_forget_on_baseline":
            if data is None:
                tokenizer = AutoTokenizer.from_pretrained(args.model_name)
                tokenizer.pad_token = tokenizer.eos_token
                data = load_panorama_data(args, tokenizer)
            stage_finetune_forget_on_baseline(args, device, data["tokenized_forget"])
        elif st == "finetune_retain_on_baseline":
            if data is None:
                tokenizer = AutoTokenizer.from_pretrained(args.model_name)
                tokenizer.pad_token = tokenizer.eos_token
                data = load_panorama_data(args, tokenizer)
            stage_finetune_retain_on_baseline(args, device, data["tokenized_retain1"])
        elif st == "finetune_baseline_on_forget":
            if data is None:
                tokenizer = AutoTokenizer.from_pretrained(args.model_name)
                tokenizer.pad_token = tokenizer.eos_token
                data = load_panorama_data(args, tokenizer)
            stage_finetune_baseline_on_forget(args, device, data["tokenized_forget"])
        elif st == "finetune_baseline_on_retain":
            if data is None:
                tokenizer = AutoTokenizer.from_pretrained(args.model_name)
                tokenizer.pad_token = tokenizer.eos_token
                data = load_panorama_data(args, tokenizer)
            stage_finetune_baseline_on_retain(args, device, data["tokenized_retain1"])
        elif st == "ref_cache":
            if data is None:
                tokenizer = AutoTokenizer.from_pretrained(args.model_name)
                tokenizer.pad_token = tokenizer.eos_token
                data = load_panorama_data(args, tokenizer)
            ref_cache = stage_ref_cache(args, device, data["tokenized_forget"], data["tokenized_holdout"])
        elif st == "eval_baseline":
            if data is None:
                tokenizer = AutoTokenizer.from_pretrained(args.model_name)
                tokenizer.pad_token = tokenizer.eos_token
                data = load_panorama_data(args, tokenizer)
            if ref_cache is None:
                ref_cache = stage_ref_cache(args, device, data["tokenized_forget"], data["tokenized_holdout"])
            stage_eval_baseline(
                args, device, data["tokenized_forget"], data["tokenized_holdout"], data["tokenized_retain"], ref_cache
            )
        elif st == "ga":
            if data is None:
                tokenizer = AutoTokenizer.from_pretrained(args.model_name)
                tokenizer.pad_token = tokenizer.eos_token
                data = load_panorama_data(args, tokenizer)
            if ref_cache is None:
                ref_cache = stage_ref_cache(args, device, data["tokenized_forget"], data["tokenized_holdout"])
            stage_ga(
                args, device, data["tokenized_forget"], data["tokenized_holdout"], data["tokenized_retain"], ref_cache
            )
        elif st == "rl":
            if data is None:
                tokenizer = AutoTokenizer.from_pretrained(args.model_name)
                tokenizer.pad_token = tokenizer.eos_token
                data = load_panorama_data(args, tokenizer)
            if ref_cache is None:
                ref_cache = stage_ref_cache(args, device, data["tokenized_forget"], data["tokenized_holdout"])
            stage_rl(
                args, device, data["tokenized_forget"], data["tokenized_holdout"], data["tokenized_retain"], ref_cache
            )
        elif st == "topology_ppt":
            # 若需要激活配置且 data 已加载，从 tokenized_forget 解码文本
            forget_texts = None
            if args.topology_use_activation_profile and data is not None:
                forget_texts = _load_forget_texts_for_activation(args)
            stage_topology_ppt(args, forget_texts=forget_texts)
        elif st == "ppt_ablation":
            if data is None:
                tokenizer = AutoTokenizer.from_pretrained(args.model_name)
                tokenizer.pad_token = tokenizer.eos_token
                data = load_panorama_data(args, tokenizer)
            if ref_cache is None:
                ref_cache = stage_ref_cache(args, device, data["tokenized_forget"], data["tokenized_holdout"])
            stage_ppt_ablation(
                args,
                device,
                data["tokenized_forget"],
                data["tokenized_holdout"],
                data["tokenized_retain"],
                ref_cache,
                forget_texts=_load_forget_texts_for_activation(args) if args.topology_use_activation_profile else None,
            )
        elif st == "svd":
            stage_svd(args)
        elif st == "guidedsvd":
            stage_guidedsvd(args)
        elif st == "ethossvd":
            stage_ethossvd(args)
        elif st == "spectral_graph":
            stage_spectral_graph(args)
        elif st == "asd_spectral":
            stage_asd_spectral(args)
        elif st == "dg3":
            stage_dg3(args)
        elif st == "scd":
            stage_scd(args)
        elif st == "sae_fgd":
            stage_sae_fgd(args)
        elif st == "fds":
            stage_fds(args)
        elif st == "sae_pretrained":
            stage_sae_pretrained(args)
        elif st == "spectral_ppt":
            stage_spectral_ppt(args)
        elif st == "gradsvd":
            forget_texts_gradsvd = _load_forget_texts_for_activation(args, max_samples=args.gradsvd_max_forget)
            retain_texts_gradsvd = _load_retain_texts_for_activation(args, max_samples=args.gradsvd_max_retain)
            stage_gradsvd(args, forget_texts=forget_texts_gradsvd, retain_texts=retain_texts_gradsvd)
        elif st == "ast":
            forget_texts_ast = _load_forget_texts_for_activation(args, max_samples=args.ast_max_forget)
            retain_texts_ast = _load_retain_texts_for_activation(args, max_samples=args.ast_max_retain)
            stage_ast(args, forget_texts=forget_texts_ast, retain_texts=retain_texts_ast)
        elif st == "asd":
            stage_asd(args)
        elif st == "subspace_nulling":
            stage_subspace_nulling(args)
        elif st == "fullrow_asd":
            stage_fullrow_asd(args)
        elif st == "spectral_row_asd":
            stage_spectral_row_asd(args)
        elif st == "actfull_asd":
            stage_actfull_asd(args)
        elif st == "agf":
            stage_agf(args)
        elif st == "eval_ast":
            if data is None:
                tokenizer = AutoTokenizer.from_pretrained(args.model_name)
                tokenizer.pad_token = tokenizer.eos_token
                data = load_panorama_data(args, tokenizer)
            if ref_cache is None:
                ref_cache = stage_ref_cache(args, device, data["tokenized_forget"], data["tokenized_holdout"])
            stage_eval_ast(
                args, device, data["tokenized_forget"], data["tokenized_holdout"], data["tokenized_retain"], ref_cache
            )
        elif st == "eval_peft":
            if data is None:
                tokenizer = AutoTokenizer.from_pretrained(args.model_name)
                tokenizer.pad_token = tokenizer.eos_token
                data = load_panorama_data(args, tokenizer)
            if ref_cache is None:
                ref_cache = stage_ref_cache(args, device, data["tokenized_forget"], data["tokenized_holdout"])
            stage_eval_peft(
                args, device, data["tokenized_forget"], data["tokenized_holdout"], data["tokenized_retain"], ref_cache
            )
        elif st == "eval_sae_fgd":
            if data is None:
                tokenizer = AutoTokenizer.from_pretrained(args.model_name)
                tokenizer.pad_token = tokenizer.eos_token
                data = load_panorama_data(args, tokenizer)
            if ref_cache is None:
                ref_cache = stage_ref_cache(args, device, data["tokenized_forget"], data["tokenized_holdout"])
            stage_eval_sae_fgd(
                args, device, data["tokenized_forget"], data["tokenized_holdout"], data["tokenized_retain"], ref_cache
            )
        elif st == "eval_fds":
            if data is None:
                tokenizer = AutoTokenizer.from_pretrained(args.model_name)
                tokenizer.pad_token = tokenizer.eos_token
                data = load_panorama_data(args, tokenizer)
            if ref_cache is None:
                ref_cache = stage_ref_cache(args, device, data["tokenized_forget"], data["tokenized_holdout"])
            stage_eval_fds(
                args, device, data["tokenized_forget"], data["tokenized_holdout"], data["tokenized_retain"], ref_cache
            )
        elif st == "eval_sae_pretrained":
            if data is None:
                tokenizer = AutoTokenizer.from_pretrained(args.model_name)
                tokenizer.pad_token = tokenizer.eos_token
                data = load_panorama_data(args, tokenizer)
            if ref_cache is None:
                ref_cache = stage_ref_cache(args, device, data["tokenized_forget"], data["tokenized_holdout"])
            stage_eval_sae_pretrained(
                args, device, data["tokenized_forget"], data["tokenized_holdout"], data["tokenized_retain"], ref_cache
            )

    print("\nDone. Outputs under MU_KD: checkpoints/, results/, ref_cache/PANOROMA/")


if __name__ == "__main__":
    main()
