#!/usr/bin/env python3
"""
TOFU unlearning pipeline (mirrors run_kd_panorama_pipeline.py).

Stages:
  data → finetune → finetune_retain_only → ref_cache → eval_baseline
  → topology_ppt / svd / ga / rl → eval_peft

Examples:
  # All-in-one
  python run_tofu_pipeline.py --stage all --model_name meta-llama/Llama-3.2-1B

  # PPT topology (activation-based)
  python run_tofu_pipeline.py --stage data --stage finetune --stage finetune_retain_only --stage ref_cache \\
      --stage topology_ppt --topology_use_activation_profile

  # Eval a single adapter
  python run_tofu_pipeline.py --stage data --stage ref_cache --stage eval_peft \\
      --eval_peft_path checkpoints/tofu/unlearned/.../topology_ppt/a0.18_k8_ppt

  # FaithUn paper KLUE / paper+QL (needs toxic+safe LoRA + tofu_local splits)
  python run_tofu_pipeline.py --stage klue_paper --model_name meta-llama/Llama-3.2-1B
  python run_tofu_pipeline.py --stage klue_paper_ql --kluepaperql_lr 3e-6
"""

from __future__ import annotations

import argparse
import csv
import os
import random
import sys
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

_MU_KD = os.path.dirname(os.path.abspath(__file__))
_ETHOS = os.path.dirname(_MU_KD)
os.chdir(_MU_KD)
sys.path.insert(0, _MU_KD)
sys.path.insert(0, _ETHOS)

import numpy as np
import torch
from datasets import concatenate_datasets, load_dataset, load_from_disk, DatasetDict, Dataset
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments, set_seed

import tofu_utils
from datetime import datetime


def _model_kw(model_path: str) -> dict:
    """Return local_files_only=True when model_path is a local snapshot directory."""
    p = os.path.abspath(os.path.expanduser(str(model_path)))
    if os.path.isdir(p) and os.path.isfile(os.path.join(p, "config.json")):
        return {"local_files_only": True}
    return {}


def parse_args():
    p = argparse.ArgumentParser(description="TOFU unlearning pipeline.")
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
            "svd",
            "eval_peft",
            "eval_faithun",
            "ga",
            "rl",
            "ast",
            "eval_ast",
            "asd",
            "spectral_ppt",
            "gradsvd",
            "asd_spectral",
            "actfull_asd",
            "spectral_row_asd",
            "fullrow_asd",
            "borab_asd",
            "actsingle_asd",
            "causal_asd",
            "simu_asd",
            "simustruct_asd",
            "dual_asd",
            "dualstrict_asd",
            "klue_asd",
            "qlklue_asd",
            "kluestrict_asd",
            "qlkluestrict_asd",
            "klue_paper",
            "klue_paper_ql",
            "car_tofu",
            "klue_faithun",
            "klue_faithun_ql",
            "qlp_faithun",
            "arc_faithun",
            "mqgc_faithun",
            "car_faithun",
            "mql_faithun",
            "gcau_faithun",
            "qir_faithun",
            "fc_faithun",
            "cisu_faithun",
            "smu_faithun",
            "ros_faithun",
            "scl_faithun",
            "simu_faithun",
            "depn_faithun",
            "lora_smu_faithun",
            "prmu_faithun",
            "ksur_a",
            "ksur_b",
            "ksur_faithun_a",
            "ksur_faithun_b",
            "ksur_faithun_c",
            "ksur_faithun_d",
            "ard_faithun",
            "finetune_on_forget",
            "finetune_on_forget_full",
            "ksur_faithun_e",
            "rmu",
            "simu",
            "finetune_baseline_on_forget",
            "finetune_baseline_on_retain",
        ],
        help="Stages to run. 'all' = data→finetune→ref_cache→eval_baseline→ga.",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--model_name", type=str, default="meta-llama/Llama-3.2-1B")
    p.add_argument("--finetuned_epoch", type=int, default=20)
    p.add_argument("--baseline_epoch", type=int, default=None,
                   help="Epoch of the baseline adapter (defaults to finetuned_epoch)")
    p.add_argument("--lora_rank", type=int, default=16, help="LoRA rank (default 16)")
    p.add_argument("--num_epochs", type=int, default=None)
    p.add_argument("--retain_only_epochs", type=int, default=None)
    p.add_argument("--rows_per_id", type=int, default=10)
    p.add_argument("--ft_batch_size", type=int, default=8)
    p.add_argument("--ft_lr", type=float, default=1e-4)
    p.add_argument("--ga_batch_size", type=int, default=4)
    p.add_argument("--ga_lr", type=float, default=1e-5)
    p.add_argument("--ga_max_epoch", type=int, default=10)
    p.add_argument("--rl_batch_size", type=int, default=None)
    p.add_argument("--rl_lr", type=float, default=1e-5)
    p.add_argument("--rl_max_epoch", type=int, default=6)
    p.add_argument("--rl_max_length", type=int, default=256)
    p.add_argument("--converge_threshold", type=float, default=0.001)

    # TOFU split config
    p.add_argument("--tofu_forget_split", type=str, default="forget05")
    p.add_argument("--tofu_holdout_split", type=str, default="holdout05")
    p.add_argument("--tofu_retain_split", type=str, default="retain90")
    p.add_argument(
        "--tofu_forget_local_dir", type=str, default=None,
        help="Offline: save_to_disk path for forget split.",
    )
    p.add_argument(
        "--tofu_holdout_local_dir", type=str, default=None,
        help="Offline: save_to_disk path for holdout split.",
    )
    p.add_argument(
        "--tofu_retain_local_dir", type=str, default=None,
        help="Offline: save_to_disk path for retain split.",
    )
    p.add_argument(
        "--tofu_full_local_dir", type=str, default=None,
        help="Offline: save_to_disk path for full split (full FT).",
    )

    # --- topology_ppt ---
    p.add_argument("--topology_adapter_safe", type=str, default=None)
    p.add_argument("--topology_adapter_toxic", type=str, default=None)
    p.add_argument("--topology_output_dir", type=str, default=None)
    p.add_argument("--topology_alpha", type=float, default=0.18)
    p.add_argument("--topology_k_neighbors", type=int, default=8)
    p.add_argument("--topology_temperature", type=float, default=0.55)
    p.add_argument("--topology_min_rows", type=int, default=4)
    p.add_argument("--topology_algorithm", type=str, default="ppt")
    p.add_argument("--topology_on", type=str, default="contrast")
    p.add_argument("--topology_ppt_gamma", type=float, default=1.0)
    p.add_argument("--topology_ppt_bridge_delta", type=float, default=1e-6)
    p.add_argument("--topology_ppt_sep_beta", type=float, default=0.1)
    p.add_argument("--topology_ppt_lambda_sp", type=float, default=0.8)
    p.add_argument("--topology_ppt_lambda_pr", type=float, default=0.25)
    p.add_argument("--topology_ppt_lambda_sep", type=float, default=0.6)
    p.add_argument("--topology_ppt_sparsify_quantile", type=float, default=0.6)
    p.add_argument("--topology_ppt_point_mode", type=str, default="row")
    p.add_argument("--topology_ppt_smooth", type=str, default="mean")
    p.add_argument("--topology_ppt_smooth_sigma", type=float, default=1.0)
    p.add_argument("--topology_ppt_smooth_self_mix", type=float, default=0.0)
    p.add_argument("--topology_ppt_row_graph", type=str, default="normalized")
    p.add_argument("--topology_use_activation_profile", action="store_true")
    p.add_argument("--topology_ppt_activation_weight", type=float, default=0.5)
    p.add_argument("--topology_activation_max_samples", type=int, default=32)
    p.add_argument("--topology_ppt_sparsify_mode", type=str, default="hard")
    p.add_argument("--topology_ppt_sparsify_soft_temp", type=float, default=0.05)
    p.add_argument("--topology_skip_residual_norm_match", action="store_true")
    p.add_argument("--topology_skip_final_orthogonalize", action="store_true")
    p.add_argument("--topology_direction_anchor", type=str, default=None)
    p.add_argument("--topology_min_cos_primary", type=float, default=None)
    p.add_argument("--topology_max_norm_ratio", type=float, default=None)

    # --- SVD ---
    p.add_argument("--svd_adapter_safe", type=str, default=None)
    p.add_argument("--svd_adapter_toxic", type=str, default=None)
    p.add_argument("--svd_alpha", type=float, default=0.5)
    p.add_argument("--svd_output_dir", type=str, default=None)
    p.add_argument("--svd_base_model_path", type=str, default=None)

    # --- Spectral PPT ---
    p.add_argument("--spectral_ppt_alpha", type=float, default=0.5)
    p.add_argument("--spectral_ppt_k", type=int, default=8)
    p.add_argument("--spectral_ppt_tau", type=float, default=0.55)
    p.add_argument("--spectral_ppt_gamma", type=float, default=1.0)
    p.add_argument("--spectral_ppt_lambda_sp", type=float, default=0.35)
    p.add_argument("--spectral_ppt_lambda_pr", type=float, default=0.60)
    p.add_argument("--spectral_ppt_lambda_sep", type=float, default=0.20)
    p.add_argument("--spectral_ppt_q", type=float, default=0.70)
    p.add_argument("--spectral_ppt_output_dir", type=str, default=None)

    # --- Grad-SVD ---
    p.add_argument("--gradsvd_alpha", type=float, default=1.0)
    p.add_argument("--gradsvd_gamma", type=float, default=0.9)
    p.add_argument("--gradsvd_lambda", type=float, default=0.5)
    p.add_argument("--gradsvd_max_forget", type=int, default=64)
    p.add_argument("--gradsvd_max_retain", type=int, default=64)
    p.add_argument("--gradsvd_output_dir", type=str, default=None)


    # --- ASD ---
    p.add_argument("--asd_alpha", type=float, default=1.0)
    p.add_argument("--asd_k_neighbors", type=int, default=8)
    p.add_argument("--asd_tau", type=float, default=0.7)
    p.add_argument("--asd_mu", type=float, default=1.0)
    p.add_argument("--asd_lam", type=float, default=1.0)
    p.add_argument("--asd_gamma", type=float, default=1.0)
    p.add_argument("--asd_max_forget_samples", type=int, default=128)
    p.add_argument("--asd_max_retain_samples", type=int, default=128)
    p.add_argument("--asd_output_dir", type=str, default=None)

    # --- ActFullRow-ASD ---
    p.add_argument("--actfull_alpha", type=float, default=1.0, help="TOFU ActFullRow-ASD alpha")
    p.add_argument("--actfull_k_neighbors", type=int, default=8)
    p.add_argument("--actfull_tau", type=float, default=0.5)
    p.add_argument("--actfull_gamma", type=float, default=1.0)
    p.add_argument("--actfull_max_forget", type=int, default=128)
    p.add_argument("--actfull_max_retain", type=int, default=128)
    p.add_argument("--actfull_output_dir", type=str, default=None)
    p.add_argument("--actfull_shuffle_r", action="store_true", default=False, help="abl: shuffle r_i")
    p.add_argument("--actfull_uniform_r", action="store_true", default=False, help="abl: uniform r_i=1")
    p.add_argument("--actfull_split_consistency", action="store_true", default=False, help="split-halves consistency filter")
    p.add_argument("--actfull_hook_full", action="store_true", default=False, help="hook full module output (W0+LoRA)")
    p.add_argument("--actfull_r_mode", type=str, default="pagerank",
                   choices=["pagerank", "spectral", "heuristic"], help="r_i computation mode")
    p.add_argument("--actfull_cross_layer", action="store_true", default=False, help="cross-layer r_i smoothing")
    p.add_argument("--actfull_optimal_delta", action="store_true", default=False, help="constrained ΔW mapping")

    # --- FullRow-ASD (TOFU) ---
    p.add_argument("--fullrow_alpha", type=float, default=0.5, help="FullRow-ASD update strength")
    p.add_argument("--fullrow_k_neighbors", type=int, default=8, help="FullRow-ASD kNN neighbors")
    p.add_argument("--fullrow_gamma", type=float, default=1.0, help="FullRow-ASD importance exponent")
    p.add_argument("--fullrow_lam", type=float, default=1.0, help="FullRow-ASD Tikhonov reg")
    p.add_argument("--fullrow_output_dir", type=str, default=None, help="output dir for FullRow-ASD")
    p.add_argument("--fullrow_optimal_delta", action="store_true", help="use saturating β·r/(1+β·r)")
    p.add_argument("--fullrow_optimal_beta", type=float, default=10.0, help="β for optimal delta")
    p.add_argument("--fullrow_shuffle_r", action="store_true", help="ablation: shuffle r_i")
    p.add_argument("--fullrow_uniform_r", action="store_true", help="ablation: uniform r_i=1")
    p.add_argument("--fullrow_r_mode", type=str, default="bridge_product",
                   choices=["bridge_product", "pagerank"], help="r_i computation mode")

    # --- LoRA-B-kNN ASD ---
    p.add_argument("--borab_alpha", type=float, default=0.5, help="LoRA-B-kNN update strength")
    p.add_argument("--borab_k_neighbors", type=int, default=8, help="LoRA-B-kNN kNN neighbors")
    p.add_argument("--borab_gamma", type=float, default=1.0, help="LoRA-B-kNN importance exponent")
    p.add_argument("--borab_lam", type=float, default=1.0, help="LoRA-B-kNN Tikhonov reg")
    p.add_argument("--borab_output_dir", type=str, default=None, help="output dir for LoRA-B-kNN")
    p.add_argument("--borab_optimal_delta", action="store_true", help="use saturating β·r/(1+β·r)")
    p.add_argument("--borab_optimal_beta", type=float, default=10.0, help="β for optimal delta")
    p.add_argument("--borab_shuffle_r", action="store_true", help="ablation: shuffle r_i")
    p.add_argument("--borab_uniform_r", action="store_true", help="ablation: uniform r_i=1")
    p.add_argument("--borab_r_mode", type=str, default="bridge_product",
                   choices=["bridge_product", "pagerank"], help="r_i mode")

    # --- Act-Single ASD ---
    p.add_argument("--actsingle_alpha", type=float, default=0.5, help="Act-Single update strength")
    p.add_argument("--actsingle_k_neighbors", type=int, default=8, help="Act-Single kNN neighbors")
    p.add_argument("--actsingle_gamma", type=float, default=1.0, help="Act-Single importance exponent")
    p.add_argument("--actsingle_lam", type=float, default=1.0, help="Act-Single Tikhonov reg")
    p.add_argument("--actsingle_output_dir", type=str, default=None, help="output dir")
    p.add_argument("--actsingle_optimal_delta", action="store_true", help="saturating suppression")
    p.add_argument("--actsingle_optimal_beta", type=float, default=10.0)
    p.add_argument("--actsingle_shuffle_r", action="store_true", help="ablation: shuffle r_i")
    p.add_argument("--actsingle_uniform_r", action="store_true", help="ablation: uniform r_i=1")
    p.add_argument("--actsingle_r_mode", type=str, default="bridge_product",
                   choices=["bridge_product", "pagerank"], help="r_i mode")
    p.add_argument("--actsingle_max_forget", type=int, default=128)
    p.add_argument("--actsingle_max_retain", type=int, default=128)

    # --- Causal-kNN ASD ---
    p.add_argument("--causal_alpha", type=float, default=5.0, help="Causal-kNN update strength")
    p.add_argument("--causal_k_neighbors", type=int, default=8, help="Causal-kNN kNN neighbors")
    p.add_argument("--causal_gamma", type=float, default=1.0, help="Causal-kNN importance exponent")
    p.add_argument("--causal_output_dir", type=str, default=None, help="output dir")
    p.add_argument("--causal_optimal_delta", action="store_true", help="saturating suppression")
    p.add_argument("--causal_optimal_beta", type=float, default=10.0)
    p.add_argument("--causal_shuffle_r", action="store_true", help="ablation: shuffle r_i")
    p.add_argument("--causal_uniform_r", action="store_true", help="ablation: uniform r_i=1")
    p.add_argument("--causal_max_forget", type=int, default=64)
    p.add_argument("--causal_grad_batch_size", type=int, default=8, help="batch size for backward")

    # --- SIMU-ASD ---
    p.add_argument("--simuasd_alpha", type=float, default=5.0, help="SIMU-ASD update strength")
    p.add_argument("--simuasd_gamma", type=float, default=1.0, help="SIMU-ASD importance exponent")
    p.add_argument("--simuasd_output_dir", type=str, default=None, help="output dir")
    p.add_argument("--simuasd_optimal_delta", action="store_true", help="saturating suppression")
    p.add_argument("--simuasd_optimal_beta", type=float, default=10.0)
    p.add_argument("--simuasd_top_frac", type=float, default=0.05, help="top fraction for binary mask (0.05=5%%)")
    p.add_argument("--simuasd_max_forget", type=int, default=64)
    p.add_argument("--simuasd_grad_batch_size", type=int, default=8, help="batch size for backward")

    # --- SIMU+Struct ASD ---
    p.add_argument("--simustruct_alpha", type=float, default=5.0)
    p.add_argument("--simustruct_k_neighbors", type=int, default=8)
    p.add_argument("--simustruct_gamma", type=float, default=1.0)
    p.add_argument("--simustruct_output_dir", type=str, default=None)
    p.add_argument("--simustruct_optimal_delta", action="store_true")
    p.add_argument("--simustruct_optimal_beta", type=float, default=10.0)
    p.add_argument("--simustruct_top_frac", type=float, default=0.05)
    p.add_argument("--simustruct_diffusion_steps", type=int, default=3)
    p.add_argument("--simustruct_diffusion_rate", type=float, default=0.3)
    p.add_argument("--simustruct_community_threshold", type=float, default=0.3)
    p.add_argument("--simustruct_max_forget", type=int, default=64)
    p.add_argument("--simustruct_grad_batch_size", type=int, default=8)
    p.add_argument("--simustruct_shuffle_r", action="store_true", help="ablation")

    # --- Dual-Module ASD ---
    p.add_argument("--dual_alpha", type=float, default=5.0)
    p.add_argument("--dual_k_neighbors", type=int, default=8)
    p.add_argument("--dual_gamma", type=float, default=1.0)
    p.add_argument("--dual_output_dir", type=str, default=None)
    p.add_argument("--dual_optimal_delta", action="store_true")
    p.add_argument("--dual_optimal_beta", type=float, default=10.0)
    p.add_argument("--dual_top_frac", type=float, default=0.05)
    p.add_argument("--dual_ks_weight", type=float, default=1.0)
    p.add_argument("--dual_max_forget", type=int, default=64)
    p.add_argument("--dual_max_retain", type=int, default=64)
    p.add_argument("--dual_grad_batch_size", type=int, default=8)
    p.add_argument("--dual_shuffle_r", action="store_true", help="ablation")

    # --- Dual-Strict ASD ---
    p.add_argument("--dualstrict_alpha_ks", type=float, default=5.0)
    p.add_argument("--dualstrict_alpha_kn", type=float, default=3.0)
    p.add_argument("--dualstrict_ks_top_k", type=int, default=3)
    p.add_argument("--dualstrict_kn_top_frac", type=float, default=0.05)
    p.add_argument("--dualstrict_ks_kn_top_frac", type=float, default=0.20, help="top frac for KS projection neurons")
    p.add_argument("--dualstrict_gamma", type=float, default=1.0)
    p.add_argument("--dualstrict_output_dir", type=str, default=None)
    p.add_argument("--dualstrict_optimal_delta", action="store_true")
    p.add_argument("--dualstrict_optimal_beta", type=float, default=10.0)
    p.add_argument("--dualstrict_max_forget", type=int, default=64)
    p.add_argument("--dualstrict_max_retain", type=int, default=64)
    p.add_argument("--dualstrict_grad_batch_size", type=int, default=8)

    # --- KLUE-ASD ---
    p.add_argument("--klue_alpha", type=float, default=5.0)
    p.add_argument("--klue_gamma", type=float, default=1.0)
    p.add_argument("--klue_output_dir", type=str, default=None)
    p.add_argument("--klue_top_frac", type=float, default=0.05)
    p.add_argument("--klue_superfic_filter", action="store_true", default=True)
    p.add_argument("--klue_superfic_strength", type=float, default=10.0)
    p.add_argument("--klue_optimal_delta", action="store_true")
    p.add_argument("--klue_optimal_beta", type=float, default=10.0)
    p.add_argument("--klue_max_forget", type=int, default=64)
    p.add_argument("--klue_grad_batch_size", type=int, default=8)
    p.add_argument("--klue_shuffle_r", action="store_true", help="ablation")

    # --- QL-KLUE ASD ---
    p.add_argument("--qlklue_alpha", type=float, default=5.0)
    p.add_argument("--qlklue_gamma", type=float, default=1.0)
    p.add_argument("--qlklue_output_dir", type=str, default=None)
    p.add_argument("--qlklue_top_frac", type=float, default=0.05)
    p.add_argument("--qlklue_superfic_strength", type=float, default=10.0)
    p.add_argument("--qlklue_optimal_delta", action="store_true")
    p.add_argument("--qlklue_optimal_beta", type=float, default=10.0)
    p.add_argument("--qlklue_max_forget", type=int, default=64)
    p.add_argument("--qlklue_grad_batch_size", type=int, default=4)
    p.add_argument("--qlklue_shuffle_r", action="store_true", help="ablation")

    # --- KLUE-Strict ---
    p.add_argument("--kluestrict_top_frac", type=float, default=0.05)
    p.add_argument("--kluestrict_lr", type=float, default=1e-5)
    p.add_argument("--kluestrict_num_epochs", type=int, default=3)
    p.add_argument("--kluestrict_retain_weight", type=float, default=1.0)
    p.add_argument("--kluestrict_output_dir", type=str, default=None)
    p.add_argument("--kluestrict_max_forget", type=int, default=64)
    p.add_argument("--kluestrict_max_retain", type=int, default=64)
    p.add_argument("--kluestrict_batch_size", type=int, default=4)

    # --- QL-KLUE-Strict ---
    p.add_argument("--qlkluestrict_top_frac", type=float, default=0.05)
    p.add_argument("--qlkluestrict_lr", type=float, default=5e-4)
    p.add_argument("--qlkluestrict_num_epochs", type=int, default=10)
    p.add_argument("--qlkluestrict_retain_weight", type=float, default=5.0)
    p.add_argument("--qlkluestrict_output_dir", type=str, default=None)
    p.add_argument("--qlkluestrict_max_forget", type=int, default=64)
    p.add_argument("--qlkluestrict_max_retain", type=int, default=64)
    p.add_argument("--qlkluestrict_batch_size", type=int, default=4)

    # --- KLUE-Paper (FaithUn-aligned) ---
    p.add_argument("--kluepaper_top_frac", type=float, default=0.05)
    p.add_argument("--kluepaper_lr", type=float, default=1e-5)
    p.add_argument("--kluepaper_num_epochs", type=int, default=50)
    p.add_argument("--kluepaper_forget_weight", type=float, default=0.7)
    p.add_argument("--kluepaper_retain_weight", type=float, default=1.0)
    p.add_argument("--kluepaper_superfic_alpha", type=float, default=10.0)
    p.add_argument("--kluepaper_n_mismatch", type=int, default=5)
    p.add_argument("--kluepaper_early_stop_ua", type=float, default=0.33)
    p.add_argument(
        "--kluepaper_adaptive_lr_threshold", type=float, default=0.0,
        help="Enable near-target LR annealing once stop-metric UA reaches this value",
    )
    p.add_argument(
        "--kluepaper_adaptive_lr", type=float, default=0.0,
        help="Maximum LR after entering the near-target UA region",
    )
    p.add_argument(
        "--kluepaper_adaptive_min_lr", type=float, default=0.0,
        help="Minimum LR used while approaching the target UA",
    )
    p.add_argument(
        "--kluepaper_early_stop_metric",
        type=str,
        default="mcqa",
        choices=["generate", "mcqa"],
        help="Early-stop UA: FaithUn MCQA Eq.(1) (default) or legacy open-QA generation.",
    )
    p.add_argument("--kluepaper_output_dir", type=str, default=None)
    p.add_argument("--kluepaper_max_forget", type=int, default=64)
    p.add_argument("--kluepaper_max_retain", type=int, default=64)
    p.add_argument("--kluepaper_batch_size", type=int, default=4)
    p.add_argument(
        "--kluepaper_init_from",
        type=str,
        default="toxic",
        choices=["toxic", "safe"],
        help="Start unlearning from toxic (paper) or safe adapter.",
    )
    p.add_argument("--kluepaper_dual_stage", action="store_true",
                   help="QL dual-stage: K_C layers intersection, K_I layers union")
    p.add_argument(
        "--kluepaper_fixed_mask",
        action="store_true",
        help="Compute FFN mask once (faster); paper default recomputes each epoch.",
    )
    p.add_argument(
        "--kluepaper_masked_column_adamw",
        action="store_true",
        help="Store AdamW moments only for selected FFN columns (8B/24GB memory mode).",
    )
    p.add_argument(
        "--kluepaper_legacy_method",
        action="store_true",
        help=(
            "Replay the historical approximation (mean-logP attribution, "
            "per-layer top-p, and optional fixed mask). By default, "
            "klue_faithun uses paper P(a|q) attribution, global top-p, and "
            "epoch-wise relocalization."
        ),
    )
    p.add_argument(
        "--kluepaper_base_questions",
        action="store_true",
        help=(
            "Paper-faithful KLUE: localize, forget-update, unforgotten-select, "
            "and early-stop on the canonical base question (no base-free/q1 "
            "selector-ablation override). Matches FAITHUN Sec. 4.2-4.3."
        ),
    )

    # --- KLUE-Paper-QL (paper + multi-neighbor CS) ---
    p.add_argument("--kluepaperql_top_frac", type=float, default=0.05)
    p.add_argument(
        "--kluepaperql_lr",
        type=float,
        default=3e-6,
        help="Prefer smaller lr than paper KLUE (CS neurons hit harder).",
    )
    p.add_argument("--kluepaperql_num_epochs", type=int, default=50)
    p.add_argument("--kluepaperql_forget_weight", type=float, default=0.7)
    p.add_argument("--kluepaperql_retain_weight", type=float, default=1.0)
    p.add_argument("--kluepaperql_superfic_alpha", type=float, default=10.0)
    p.add_argument("--kluepaperql_n_mismatch", type=int, default=5)
    p.add_argument("--kluepaperql_early_stop_ua", type=float, default=0.33)
    p.add_argument("--kluepaperql_cs_threshold", type=float, default=2.0 / 3.0)
    p.add_argument("--kluepaperql_output_dir", type=str, default=None)
    p.add_argument("--kluepaperql_max_forget", type=int, default=64)
    p.add_argument("--kluepaperql_max_retain", type=int, default=64)
    p.add_argument("--kluepaperql_batch_size", type=int, default=4)
    p.add_argument(
        "--kluepaperql_init_from",
        type=str,
        default="toxic",
        choices=["toxic", "safe"],
    )
    p.add_argument("--kluepaperql_fixed_mask", action="store_true")
    p.add_argument("--kluepaper_shuffle_mask", action="store_true",
                   help="KLUE/QL-KLUE shuffle ablation: randomly permute I-score mask")
    p.add_argument("--kluepaperql_dual_stage", action="store_true",
                   help="QL dual-stage: K_C layers intersection, K_I layers union")

    # --- MQGC (Multi-Query Gradient Consensus) ---
    p.add_argument("--mqgc_n_queries", type=int, default=4,
                   help="MQGC: number of queries per fact for consensus SVD")
    p.add_argument("--mqgc_max_forget", type=int, default=32,
                   help="MQGC: max forget facts with multi-query data")
    p.add_argument("--mqgc_output_dir", type=str, default=None,
                   help="MQGC: output directory for unlearned model")
    p.add_argument("--mqgc_beta", type=float, default=0.5,
                   help="MQGC: consensus blend weight (0=KLUE, 1=full consensus)")
    p.add_argument("--mqgc_recompute", action="store_true",
                   help="MQGC: recompute consensus each epoch")

    # --- FC (Forward-Consensus Unlearning) ---
    p.add_argument("--fc_n_queries", type=int, default=4,
                   help="FC: number of queries per fact for forward consensus")
    p.add_argument("--fc_max_forget", type=int, default=32,
                   help="FC: max forget facts with multi-query data")
    p.add_argument("--fc_output_dir", type=str, default=None,
                   help="FC: output directory for unlearned model")
    p.add_argument("--fc_alpha", type=float, default=0.8,
                   help="FC: orthogonal projection strength (0=none, 1=full erasure)")
    p.add_argument("--fc_retain_epochs", type=int, default=3,
                   help="FC: retain fine-tune epochs after projection")
    p.add_argument("--fc_target", type=str, default="o_proj", choices=["o_proj", "down_proj"],
                   help="FC: projection target layer (o_proj=attention/LoRA, down_proj=MLP/control)")

    # --- CISU (Consensus Invariant Subspace Unlearning; soft defaults from probe) ---
    p.add_argument("--cisu_n_queries", type=int, default=4,
                   help="CISU: synthetic/multi queries per fact for subspace")
    p.add_argument("--cisu_max_forget", type=int, default=32,
                   help="CISU: max forget facts")
    p.add_argument("--cisu_output_dir", type=str, default=None,
                   help="CISU: output directory for unlearned model")
    p.add_argument("--cisu_alpha", type=float, default=1.0,
                   help="CISU: erase strength (α=0.2+full-orth under-forgets MCQA; probe SELECTIVE at orth+α≈1)")
    p.add_argument("--cisu_n_iters", type=int, default=2,
                   help="CISU: recompute+erase rounds")
    p.add_argument("--cisu_rank", type=int, default=1,
                   help="CISU: per-fact subspace rank (1=mean direction)")
    p.add_argument("--cisu_retain_rank", type=int, default=8,
                   help="CISU: retain subspace rank for orthogonalization")
    p.add_argument("--cisu_max_erase_rank", type=int, default=24,
                   help="CISU: only used in legacy joint-subspace mode")
    p.add_argument("--cisu_retain_epochs", type=int, default=0,
                   help="CISU: mid-iter retain FT epochs (0=recommended)")
    p.add_argument("--cisu_final_retain_epochs", type=int, default=0,
                   help="CISU: post-erase retain FT epochs (0=soft default; old hard runs used 1)")
    p.add_argument("--cisu_target", type=str, default="down_proj",
                   choices=["qkv", "v_proj", "o_proj", "down_proj"],
                   help="CISU: edit locus (soft default=down_proj; qkv use --cisu_layers mid)")
    p.add_argument("--cisu_layers", type=str, default="all",
                   help="CISU: all|mid|early|late|comma-ids (qkv soft: mid)")
    p.add_argument("--cisu_force_orth", type=int, default=1, choices=[0, 1],
                   help="CISU: 1=apply retain projection (no raw fallback); 0=legacy")
    p.add_argument("--cisu_orth_strength", type=float, default=1.0,
                   help="CISU: β in U-=β·P_R U (1=full orth; 0.5=partial; 0=raw). "
                        "Partial often needed when full-orth leaves UA=1")
    p.add_argument("--cisu_remap_epochs", type=int, default=0,
                   help="CISU-R: optional CAR-style fake-answer remap epochs (0=off)")
    p.add_argument("--cisu_remap_lr", type=float, default=1e-5,
                   help="CISU-R: remap learning rate")

    # --- SMU (Storage-layer Multi-query Unlearning) ---
    p.add_argument("--smu_n_queries", type=int, default=4,
                   help="SMU: number of queries per fact for multi-query GAret")
    p.add_argument("--smu_max_forget", type=int, default=32,
                   help="SMU: max forget facts with multi-query data")
    p.add_argument("--smu_output_dir", type=str, default=None,
                   help="SMU: output directory for unlearned model")
    p.add_argument("--ros_output_dir", type=str, default=None,
                   help="ROS: output directory for unlearned model")
    p.add_argument("--ros_target", type=str, default="down_proj",
                   choices=["qkv", "down_proj"],
                   help="ROS: edit locus (P1 probe: down_proj orth_mid best)")
    p.add_argument("--ros_layers", type=str, default="mid",
                   help="ROS: all|mid|early|late|comma-ids (P1: mid SELECTIVE)")
    p.add_argument("--ros_klue_mask", action="store_true",
                   help="ROS: gate grads by KLUE I-score top neurons (hybrid)")
    p.add_argument("--ros_klue_top_frac", type=float, default=0.05,
                   help="ROS+KLUE mask: top fraction of FFN neurons")
    p.add_argument(
        "--scl_query_mode",
        type=str,
        default="diverse",
        choices=["prefix", "diverse", "en_para", "multilingual"],
        help="SCL neighbors: prefix | diverse (EN+ZH+ES) | en_para (3 EN paraphrases) | multilingual",
    )
    p.add_argument(
        "--scl_en_para_num_variants",
        type=int,
        default=3,
        help="Number of generated EN paraphrases for en_para; use >=5 for meta-train/val diversity.",
    )
    p.add_argument(
        "--scl_gate_power",
        type=float,
        default=2.0,
        help="SCL: raise soft frequency to this power (γ>1 sharpens)",
    )
    p.add_argument(
        "--scl_harden",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="SCU: hard top-k after soft ranking (default off; harden ≈ KLUE)",
    )
    p.add_argument(
        "--scl_union",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="SCU: union coverage — all selected neurons forgotten at strength 1",
    )
    p.add_argument(
        "--scl_intersect",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="SCU: hard ∩ of per-query top-KN; empty layer → agree≥2",
    )
    p.add_argument(
        "--scl_freq_inv",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="SCU: inverted coverage g=(1-f)^γ on support (low-f stronger)",
    )
    p.add_argument(
        "--scl_mcqa_min",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="SCU: gate by min_q MCQA-margin minus retain margin; rotate one paraphrase per epoch",
    )
    p.add_argument(
        "--scl_mcqa_min_klue",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Strict KLUE ablation: replace only KLUE's neuron score with "
            "min_q(correct-distractor attribution)-lambda*retain attribution; "
            "keep dynamic relocalization and KLUE's canonical answer loss"
        ),
    )
    p.add_argument(
        "--scl_mcqa_holdout",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="SCU: same as mcqa_min but hold out paraphrase 3; keep neurons only if it also ranks them",
    )
    p.add_argument(
        "--scl_mcqa_support_only",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Manual MCQA-min control using q1/q2 only; q3 is fully excluded",
    )
    p.add_argument(
        "--scl_ql_coverage",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "QL-Coverage: shared min-margin skeleton plus coverage-maximizing "
            "query-private patches (encodes query localization instead of the "
            "min_q intersection of mcqa_min)"
        ),
    )
    p.add_argument(
        "--scl_ql_retain_hard_frac",
        type=float,
        default=0.5,
        help=(
            "QL-Coverage retain guard: hard-exclude neurons whose retain_margin "
            "ranks in the top fraction from the query-patch candidates (higher = "
            "stronger retain protection for the patches)"
        ),
    )
    p.add_argument(
        "--scl_ql_quorum",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "QL-Quorum: single-stage vote-count localization. Each paraphrase "
            "votes for its own top-t neurons; the mask keeps the top-B by vote "
            "count (encodes query localization as a soft intersection->union "
            "spectrum instead of the min_q intersection or skeleton+patches)"
        ),
    )
    p.add_argument(
        "--scl_ql_quorum_per_query_ratio",
        type=float,
        default=2.0,
        help=(
            "QL-Quorum per-query ballot size = top_frac * ratio. Larger ratio "
            "gives more private-path candidates a vote (richer shared/private "
            "gradient), smaller ratio pushes toward the shared intersection"
        ),
    )
    p.add_argument(
        "--scl_ql_anchored",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "QL-Anchored: shared-anchor (quorum>=min_quorum) budget first, then "
            "a capped private patch (vote==1) budget. Rebalances QL private "
            "coverage to protect retain/test accuracy while still covering "
            "paraphrase-specific paths"
        ),
    )
    p.add_argument(
        "--scl_ql_anchored_min_quorum",
        type=float,
        default=2.0,
        help="QL-Anchored min vote count for a neuron to count as a shared anchor",
    )
    p.add_argument(
        "--scl_ql_anchored_private_frac",
        type=float,
        default=0.25,
        help="QL-Anchored fraction of the neuron budget reserved for vote==1 private patches",
    )
    p.add_argument("--scl_learned_gate", action=argparse.BooleanOptionalAction, default=False,
                   help="Train one shared MLP to reproduce the MCQA-min cross-attribution ranking")
    p.add_argument(
        "--scl_learned_gate_klue",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Strict KLUE ablation: replace only the neuron-ranking formula with "
            "a dynamically retrained shared Gate initialized from MCQA-min and "
            "refined by KLUE forget/retain update utility"
        ),
    )
    p.add_argument(
        "--scl_cross_query_gate",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Scenario-A Gate: build features and formal updates from support "
            "wordings only; use one held-out wording only for outcome-level meta supervision"
        ),
    )
    p.add_argument(
        "--cross_query_gate_holdout_slot",
        type=int,
        default=2,
        help="Zero-based query slot held out from Gate inputs, teacher labels, and formal updates",
    )
    p.add_argument("--cross_query_gate_refresh_epochs", type=int, default=0,
                   help="Refresh current-model q3/retain Gate utility every N epochs")
    p.add_argument("--cross_query_gate_meta_train_facts", type=int, default=0,
                   help="Facts whose unseen queries provide Gate outer-loss gradients; 0 uses effect_max_samples.")
    p.add_argument("--cross_query_gate_meta_val_facts", type=int, default=0,
                   help="Disjoint facts whose unseen queries select the Gate effect checkpoint and early stop.")
    p.add_argument("--cross_query_gate_meta_slots", type=str, default="",
                   help="Comma-separated unseen paraphrase slots for Gate meta train/val, e.g. 2,3,4.")
    p.add_argument("--scl_intra_epoch_eval_steps", type=int, default=0,
                   help="Check the MCQA early-stop target every N optimizer updates")
    p.add_argument("--scl_epoch_eval_every", type=int, default=0,
                   help="Run full FaithUn MCQA eval every N epochs and save per-epoch JSON; 0 disables")
    p.add_argument("--scl_relocalize_every", type=int, default=1,
                   help="Re-run localization every N epochs (1 = every epoch); mask frozen in between")
    p.add_argument("--scl_max_updates_per_epoch", type=int, default=0,
                   help="Optional optimizer-update cap per epoch; 0 keeps the full active set")
    p.add_argument("--scl_stop_ua_below", type=float, default=0.0,
                   help="Stop training when full FaithUn UA drops below this value (0 disables)")
    p.add_argument("--scl_stop_sa_below", type=float, default=0.0,
                   help="Stop training when full FaithUn SA drops below this value (0 disables)")
    p.add_argument("--scl_stop_ua_plateau_delta", type=float, default=0.0,
                   help="Stop when full FaithUn UA has dropped by less than this over "
                        "the last plateau_rounds evals (0 disables)")
    p.add_argument("--scl_stop_ua_plateau_rounds", type=int, default=3,
                   help="Number of consecutive evals used for the UA plateau stop")
    p.add_argument(
        "--scl_global_topk",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="For MCQA-min/Gate, select one global top fraction across all FFN layers",
    )
    p.add_argument(
        "--scl_layer_lo",
        type=int,
        default=None,
        help="Restrict localization/update to transformer layers >= this index (inclusive).",
    )
    p.add_argument(
        "--scl_layer_hi",
        type=int,
        default=None,
        help="Restrict localization/update to transformer layers <= this index (inclusive).",
    )
    p.add_argument("--learned_gate_steps", type=int, default=50)
    p.add_argument("--learned_gate_lr", type=float, default=5e-2)
    p.add_argument("--learned_gate_temperature", type=float, default=1.0)
    p.add_argument("--learned_gate_teacher_temperature", type=float, default=0.25,
                   help="Softness of MCQA-min teacher labels around each layer's top-fraction cutoff")
    p.add_argument("--learned_gate_budget_weight", type=float, default=10.0)
    p.add_argument("--learned_gate_rank_weight", type=float, default=0.1)
    p.add_argument("--learned_gate_hidden_dim", type=int, default=32)
    p.add_argument("--learned_gate_effect_steps", type=int, default=0,
                   help="Second-stage first-order meta steps using measured forget/retain update utility")
    p.add_argument("--learned_gate_effect_lr", type=float, default=2e-3)
    p.add_argument("--learned_gate_effect_weight", type=float, default=1.0)
    p.add_argument("--learned_gate_effect_imitation_weight", type=float, default=0.1)
    p.add_argument("--learned_gate_effect_imitation_final_weight", type=float, default=0.0,
                   help="Final imitation weight after linear annealing in the effect stage")
    p.add_argument("--learned_gate_effect_retain_weight", type=float, default=1.0)
    p.add_argument("--learned_gate_effect_candidate_frac", type=float, default=0.10)
    p.add_argument("--learned_gate_effect_max_samples", type=int, default=4)
    p.add_argument(
        "--learned_gate_residual_scale", type=float, default=0.0,
        help="If >0, keep MCQA-min as the base score and add only a bounded MLP residual",
    )
    p.add_argument(
        "--learned_gate_residual_boundary_frac", type=float, default=0.10,
        help="Fraction nearest the top-k cutoff where the residual Gate may change scores",
    )
    p.add_argument(
        "--learned_gate_query_budgeted_compose",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Build separate support-query rankings, add the bounded learned residual, "
            "then combine them round-robin under one exact global neuron budget"
        ),
    )
    p.add_argument("--learned_gate_checkpoint", type=str, default=None,
                   help="Optional learned_gate.pt to reuse; set --learned_gate_steps 0 for frozen unseen-fact inference")
    p.add_argument("--scl_mcqa_lambda", type=float, default=1.0,
                   help="Retain-margin penalty used by both MCQA-min and its learned Gate replacement")
    p.add_argument("--learned_gate_meta_retain", type=float, default=1.0,
                   help="Deprecated compatibility option; learned Gate now uses --scl_mcqa_lambda exactly")
    p.add_argument("--learned_gate_harden", action=argparse.BooleanOptionalAction, default=True,
                   help="Convert learned soft gates to the configured top fraction")
    p.add_argument(
        "--scl_per_fact",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="SCU: per-fact Query–KN coverage f^(k); each fact gated by its own f",
    )
    p.add_argument(
        "--scl_cov_diff",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="SCU: g=relu(forget freq − per-retain-fact KN freq); optional --scl_harden after",
    )
    p.add_argument(
        "--scl_multi_route",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="SCL: multi-route GAret — ascend on SCL neighbor queries per fact",
    )
    p.add_argument(
        "--scl_route_strategy",
        type=str,
        default="sample",
        choices=["sample", "all", "en"],
        help="SCL multi-route: sample=1 random route/fact; all=mean over routes; en=EN rephrase only",
    )
    p.add_argument(
        "--scl_dual",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="SCU-Dual: layer-adaptive coverage (K_I) + agree (K_C) gates",
    )
    p.add_argument(
        "--scl_score_mean",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="SCU: mean normalized I-scores across queries (vs hard-top freq)",
    )
    p.add_argument(
        "--scl_cas",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="QL paper CAS: 0.7*mean(score) - 0.3*std(score), threshold at 0.3*max",
    )
    p.add_argument(
        "--scl_layer_cs_thr",
        type=float,
        default=0.5,
        help="SCU-Dual: mean(freq|freq>0) ≥ thr → K_C agree path",
    )
    p.add_argument(
        "--scl_agree_thr",
        type=float,
        default=2.0 / 3.0,
        help="SCU-Dual: K_C path requires freq ≥ this (multi-query agree)",
    )
    p.add_argument(
        "--scl_mcqa_forget",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="SCU: GAret on correct option under FaithUn MCQA prompt (eval-aligned)",
    )
    p.add_argument(
        "--scl_mcqa_distractor_weight",
        type=float,
        default=0.0,
        help="If >0, use contrastive forget CE(correct)-weight*mean CE(distractors)",
    )
    p.add_argument(
        "--scl_mcqa_retain",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Train retain examples as correct options under the FaithUn MCQA prompt",
    )
    p.add_argument(
        "--scl_mcqa_exact_ranking",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Use the exact FaithUn three-option ranking cross-entropy for both "
            "forget and retain objectives (requires --scl_mcqa_forget and "
            "--scl_mcqa_retain)"
        ),
    )
    p.add_argument(
        "--scl_mcqa_retain_exact_ranking",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Use FaithUn's exact three-option total-NLL ranking loss on the "
            "retain side only; compatible with contrastive forget training"
        ),
    )
    p.add_argument(
        "--scl_same_answer_retain",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Add the forget clusters' FaithUn same_object examples to the retain "
            "training pool (and to its MCQA option table) to protect SA knowledge"
        ),
    )
    p.add_argument(
        "--scl_train_canonical",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Use query variants only for localization; apply the downstream forget update to canonical QA",
    )
    p.add_argument(
        "--scl_forget_exclude_base",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="GAret forget CE on SCL neighbors only (hop1_unlearn UA becomes unseen)",
    )
    p.add_argument(
        "--scl_early_stop_query",
        type=str,
        default="auto",
        choices=["auto", "base", "en_rephrase", "meta_val"],
        help=(
            "In-loop UA/active/early-stop: auto=EN rephrase if exclude_base else originals; "
            "meta_val=disjoint validation facts evaluated on configured unseen query slots"
        ),
    )
    p.add_argument(
        "--scl_retain_gate",
        type=str,
        default="shared",
        choices=["shared", "none", "complement"],
        help="Retain GAret gating: shared=same g as forget; none=ungated down_proj; complement=1-g",
    )
    p.add_argument(
        "--scl_selector_allow_complement",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Allow retain_gate=complement in selector-aligned KLUE/MCQA-min "
            "experiments instead of forcing the shared retain mask"
        ),
    )
    p.add_argument(
        "--scl_active_union",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="MCQA-min: keep facts active if training-query generation or MCQA still recalls them",
    )
    p.add_argument(
        "--scl_shared_answer_alpha",
        type=float,
        default=0.0,
        help="If >0, subtract same-answer retain attribution from KLUE localization "
        "(shared-answer suppression) to protect same-answer (SA) knowledge.",
    )
    p.add_argument(
        "--scl_shared_answer_overlap",
        type=float,
        default=0.5,
        help="Token-set overlap threshold for treating a retain fact as same-answer "
        "during shared-answer suppression.",
    )
    p.add_argument(
        "--scl_shared_forget_boost",
        type=float,
        default=1.0,
        help="Multiply forget_weight by this factor when shared-answer suppression is active, "
        "to keep UA from rebounding.",
    )
    p.add_argument(
        "--scl_margin_all_distractors",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="MCQA-min answer-contrast margin uses the mean over ALL distractors "
        "instead of a single distractor (Module B).",
    )
    p.add_argument(
        "--scl_gradient_conflict",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Project conflicting forget-objective gradients off retain gradients per selected FFN neuron",
    )
    p.add_argument(
        "--scl_forget_grad_ratio_cap",
        type=float,
        default=0.0,
        help="If >0, cap ||weighted forget grad|| / ||weighted retain grad|| on selected FFN columns",
    )
    p.add_argument("--lsmu_rank", type=int, default=8,
                   help="LoRA-SMU: LoRA rank for low-rank GAret")
    p.add_argument("--lsmu_lr", type=float, default=1e-4,
                   help="LoRA-SMU: LoRA learning rate")
    p.add_argument("--lsmu_output_dir", type=str, default=None,
                   help="LoRA-SMU: output directory for unlearned model")
    p.add_argument("--arc_cos_threshold", type=float, default=0.3,
                   help="ARC: gradient cosine consistency threshold")
    p.add_argument("--car_output_dir", type=str, default=None,
                   help="CAR: output directory for unlearned model")
    p.add_argument("--car_max_forget", type=int, default=32,
                   help="CAR: max forget facts with multi-query data")
    p.add_argument("--car_true_suppress_weight", type=float, default=0.0,
                   help="CAR contrastive: weight for ascending on true answer (deep forgetting)")
    p.add_argument("--prmu_layer", type=int, default=12,
                   help="PRMU: layer index to steer hidden states")
    p.add_argument("--prmu_alpha", type=float, default=10.0,
                   help="PRMU: retain anchoring weight")
    p.add_argument("--prmu_num_epochs", type=int, default=3,
                   help="PRMU: training epochs")

    # --- KSUR (Knowledge-Synapse Unlearning via Routing-suppression) ---
    # Shared args for KSUR-A (one-shot V scaling) and KSUR-B (masked GAret on V).
    p.add_argument(
        "--ksur_top_frac",
        type=float,
        default=0.30,
        help="Fraction of attention heads selected by Routing Selectivity (RS).",
    )
    p.add_argument(
        "--ksur_retain_lambda",
        type=float,
        default=1.0,
        help="λ in RS = S_forget − λ·S_retain; higher → stricter retain protection.",
    )
    p.add_argument("--ksur_output_dir", type=str, default=None)
    p.add_argument("--ksur_max_forget", type=int, default=64)
    p.add_argument("--ksur_max_retain", type=int, default=64)
    p.add_argument("--ksur_batch_size", type=int, default=4)
    p.add_argument(
        "--ksur_init_from",
        type=str,
        default="toxic",
        choices=["toxic", "safe"],
    )
    # KSUR-A specific
    p.add_argument(
        "--ksura_suppress_alpha",
        type=float,
        default=0.5,
        help="V-projection scaling factor: W_V *= (1−α) for selected heads.",
    )
    # KSUR-B specific
    p.add_argument("--ksurb_lr", type=float, default=1e-4)
    p.add_argument("--ksurb_num_epochs", type=int, default=10)
    p.add_argument("--ksurb_forget_weight", type=float, default=0.7)
    p.add_argument("--ksurb_retain_weight", type=float, default=1.0)
    p.add_argument("--ksurb_early_stop_ua", type=float, default=-1.0)
    p.add_argument("--ksurb_fixed_mask", action="store_true")
    # KSUR-D specific (SVD subspace projection)
    p.add_argument(
        "--ksur_subspace_dim",
        type=int,
        default=16,
        help="KSUR-D: forget subspace dim k (1→KSUR-C, head_dim→KSUR-A).",
    )
    p.add_argument(
        "--ksur_retain_rank",
        type=int,
        default=16,
        help="KSUR-D: retain subspace rank r for truncation (smaller→more aggressive).",
    )
    # KSUR ablation flags
    p.add_argument("--ksur_shuffle", action="store_true",
                   help="Ablation: randomly select heads instead of RS ranking.")
    p.add_argument("--ksur_no_retain", action="store_true",
                   help="Ablation: use S_forget only (λ=0), skip retain subtraction.")
    p.add_argument("--ksur_hard_rs", type=float, default=0.0,
                   help="Hard RS threshold (0=top-k%%, >0=RS>threshold)")

    # --- ARD (Attention-Routing Disruption) ---
    p.add_argument(
        "--ard_output_dir",
        type=str,
        default=None,
        help="ARD: output directory for modified model.",
    )
    p.add_argument(
        "--ard_n_paraphrases",
        type=int,
        default=20,
        help="ARD: number of paraphrases to generate per forget question.",
    )
    p.add_argument(
        "--ard_rcs_threshold",
        type=float,
        default=0.6,
        help="ARD: minimum Routing Consistency Score to select a head.",
    )
    p.add_argument(
        "--ard_top_k_heads",
        type=int,
        default=64,
        help="ARD: select top-k heads by RCS (overrides rcs_threshold if set).",
    )
    p.add_argument(
        "--ard_subspace_dim",
        type=int,
        default=16,
        help="ARD: forget routing subspace dimension k.",
    )
    p.add_argument(
        "--ard_retain_rank",
        type=int,
        default=16,
        help="ARD: retain protection subspace rank r.",
    )
    p.add_argument(
        "--ard_suppress_alpha",
        type=float,
        default=1.0,
        help="ARD: disruption strength (0=no change, 1=full projection).",
    )
    p.add_argument(
        "--ard_batch_size",
        type=int,
        default=4,
        help="ARD: batch size for attention pattern collection.",
    )

    # --- KLUE-FaithUn ---
    p.add_argument("--faithun_json", type=str, default=None, help="FaithUn JSON dataset path")
    p.add_argument("--faithun_forget_split", type=str, default=None)
    p.add_argument("--faithun_retain_split", type=str, default=None)

    # --- SpectralRow-ASD ---
    p.add_argument("--srow_alpha", type=float, default=1.0, help="SpectralRow-ASD alpha")
    p.add_argument("--srow_k_neighbors", type=int, default=8, help="SpectralRow-ASD kNN neighbors")
    p.add_argument("--srow_gamma", type=float, default=1.0, help="SpectralRow-ASD gamma")
    p.add_argument("--srow_contrast_frac", type=float, default=0.0, help="SpectralRow-ASD hard threshold")
    p.add_argument("--srow_output_dir", type=str, default=None, help="SpectralRow-ASD output dir")

    # --- RMU ---
    p.add_argument("--rmu_alpha", type=float, default=1200.0, help="RMU retain weight")
    p.add_argument("--rmu_c", type=float, default=6.5, help="RMU misdirection coefficient")
    p.add_argument("--rmu_layer", type=int, default=8, help="RMU target layer")
    p.add_argument("--rmu_steps", type=int, default=500, help="RMU gradient steps")
    p.add_argument("--rmu_lr", type=float, default=5e-5, help="RMU learning rate")
    p.add_argument("--rmu_batch_size", type=int, default=4, help="RMU batch size")
    p.add_argument("--rmu_output_dir", type=str, default=None, help="RMU output dir")

    # --- eval_peft ---
    p.add_argument("--eval_peft_path", type=str, default=None)
    p.add_argument("--faithun_dataset", type=str, default=None, help="FaithUn JSON dataset path")

    # --- eval_faithun (MCQA on FaithUnBench, for pretrained-model outputs) ---
    p.add_argument(
        "--eval_faithun_path",
        type=str,
        default=None,
        help="Path to unlearned full model dir to evaluate with FaithUn MCQA.",
    )
    p.add_argument("--eval_faithun_seed", type=int, default=42,
                   help="Random seed for FaithUn MCQA distractor sampling")

    # --- AST: Activation Steering Topology ---
    p.add_argument("--ast_alpha", type=float, default=1.0, help="AST steering 强度")
    p.add_argument("--ast_layers", type=int, nargs="*", default=[], help="AST 操纵的层索引（空=全部层）")
    p.add_argument("--ast_max_forget", type=int, default=64)
    p.add_argument("--ast_max_retain", type=int, default=64)
    p.add_argument("--ast_output_dir", type=str, default=None)

    # --- ASD-Spectral (TOFU) ---
    p.add_argument("--asd_spec_alpha", type=float, default=0.5)
    p.add_argument("--asd_spec_k_neighbors", type=int, default=8)
    p.add_argument("--asd_spec_tau", type=float, default=0.5)
    p.add_argument("--asd_spec_gamma", type=float, default=1.0)
    p.add_argument("--asd_spec_hard", action="store_true", default=False)
    p.add_argument("--asd_spec_target", type=str, default=None)
    p.add_argument("--asd_spec_output_dir", type=str, default=None)

    # --- SIMU: Selective Influence Machine Unlearning ---
    p.add_argument("--simu_threshold_ratio", type=float, default=0.3, help="Critical neuron threshold")
    p.add_argument("--simu_lr", type=float, default=1e-5, help="SIMU learning rate")
    p.add_argument("--simu_num_epochs", type=int, default=3, help="SIMU training epochs")
    p.add_argument("--simu_batch_size", type=int, default=4, help="SIMU batch size")
    p.add_argument("--simu_max_forget", type=int, default=128, help="Max forget samples")
    p.add_argument("--simu_max_retain", type=int, default=128, help="Max retain samples")
    p.add_argument("--simu_gamma", type=float, default=1.0, help="Forget loss weight")
    p.add_argument("--simu_retain_weight", type=float, default=1.0, help="Retain loss weight")
    p.add_argument("--simu_output_dir", type=str, default=None, help="SIMU output directory")
    p.add_argument(
        "--simu_scu",
        action="store_true",
        help="SIMU+SCU: wrap critical localizer with SCU component (see --scu_compose)",
    )
    p.add_argument(
        "--scu_compose",
        type=str,
        default="harden_match",
        choices=["raw", "lift", "harden_match", "harden_frac", "harden_low_f"],
        help=(
            "SCU component strength: harden_match=same budget as base (default); "
            "lift=soft+full strength; harden_frac=high-f top_frac; "
            "harden_low_f=low-f on support top_frac; raw=legacy soft dilute"
        ),
    )
    p.add_argument(
        "--depn_scu",
        action="store_true",
        help="DEPN+SCU: multi-query soft coverage then harden+zero",
    )
    p.add_argument(
        "--klue_scu",
        action="store_true",
        help="KLUE+SCU: wrap I-score top_frac with SCU component (see --scu_compose)",
    )
    p.add_argument(
        "--kluepaper_per_fact_mask",
        action="store_true",
        help=(
            "Strict KLUE ablation: keep KLUE I-score, GAret, top_frac and dynamic "
            "relocalization, but route each forget fact through its own top-k mask; "
            "retain uses a frequency-ranked mask with the same total budget"
        ),
    )
    p.add_argument("--depn_output_dir", type=str, default=None, help="DEPN output directory")

    return p.parse_args()


def resolve_stages(stages: list[str] | None) -> list[str]:
    if not stages:
        return ["data", "finetune", "ref_cache", "eval_baseline"]
    if "all" in stages:
        return ["data", "finetune", "ref_cache", "eval_baseline", "ga"]
    order = [
        "data", "finetune_retain_only", "finetune", "ref_cache",
        "finetune_baseline_on_forget", "finetune_baseline_on_retain",
        "eval_baseline", "topology_ppt", "svd", "spectral_ppt", "gradsvd",
        "asd_spectral", "ast", "asd", "actfull_asd", "spectral_row_asd", "fullrow_asd", "borab_asd", "actsingle_asd", "causal_asd", "simu_asd", "simustruct_asd", "dual_asd", "dualstrict_asd", "klue_asd", "qlklue_asd", "kluestrict_asd", "qlkluestrict_asd", "klue_paper", "klue_paper_ql", "car_tofu", "klue_faithun", "klue_faithun_ql", "qlp_faithun", "ksur_a", "ksur_b", "ksur_faithun_a", "ksur_faithun_b", "ksur_faithun_c", "ksur_faithun_d", "ard_faithun", "finetune_on_forget", "finetune_on_forget_full", "ksur_faithun_e", "arc_faithun", "mqgc_faithun", "car_faithun", "mql_faithun", "gcau_faithun",         "qir_faithun", "fc_faithun",         "cisu_faithun", "smu_faithun", "ros_faithun", "scl_faithun", "simu_faithun", "depn_faithun", "lora_smu_faithun", "prmu_faithun", "rmu", "simu", "eval_peft", "eval_faithun", "eval_ast", "ga", "rl",
    ]
    for s in stages:
        if s not in order:
            raise SystemExit(f"Invalid --stage {s!r}")
    return [s for s in order if s in stages]


# ============================================================
# Data loading
# ============================================================
def _load_tofu_split(args, token, split_name, local_dir=None):
    """Load one TOFU split from Hub or local disk."""
    if local_dir:
        path = os.path.abspath(os.path.expanduser(local_dir.strip()))
        if not os.path.isdir(path):
            raise FileNotFoundError(f"TOFU local dir not found: {path}")
        ds = load_from_disk(path)
        if isinstance(ds, DatasetDict):
            if "train" not in ds:
                raise ValueError(f"TOFU DatasetDict missing 'train'; keys={list(ds.keys())}")
            return ds["train"]
        return ds
    return load_dataset("locuslab/TOFU", split_name, token=token)["train"]


def load_tofu_data(args, tokenizer):
    hf_token = True  # for gated dataset

    # ---- Forget / Holdout (same as notebook) ----
    forget_raw = _load_tofu_split(args, hf_token, args.tofu_forget_split, args.tofu_forget_local_dir)
    holdout_raw = _load_tofu_split(args, hf_token, args.tofu_holdout_split, args.tofu_holdout_local_dir)

    # ---- Retain: use retain90 (3600 rows, notebook default) ----
    if args.tofu_retain_local_dir:
        retain_raw = _load_tofu_split(args, hf_token, args.tofu_retain_split, args.tofu_retain_local_dir)
    else:
        try:
            retain_raw = load_dataset("locuslab/TOFU", args.tofu_retain_split, token=hf_token)["train"]
        except Exception:
            raise SystemExit(f"TOFU retain split '{args.tofu_retain_split}' not found. "
                             f"Use --tofu_retain_local_dir for offline data.")

    # ---- Full split for full fine-tuning (4000 rows, notebook default) ----
    if args.tofu_full_local_dir:
        full_raw = _load_tofu_split(args, hf_token, "full", args.tofu_full_local_dir)
    else:
        try:
            full_raw = load_dataset("locuslab/TOFU", "full", token=hf_token)["train"]
        except Exception:
            # Fallback: forget + retain as full
            print("WARNING: 'full' split not found, using forget + retain for full FT")
            full_raw = concatenate_datasets([forget_raw, retain_raw])

    def tokenize(ex):
        return tofu_utils.tokenize_fn(ex, tokenizer, factor=0)

    # ---- Assign factors BEFORE tokenization (columns are kept until after) ----
    # Build forget question set to tag the full split
    forget_questions = set(forget_raw["question"])
    full_raw_with_factor = full_raw.map(
        lambda ex: {"factor": -1 if ex["question"] in forget_questions else 1}
    )

    forget_tok = forget_raw.map(lambda ex: tokenize(ex), remove_columns=forget_raw.column_names)
    holdout_tok = holdout_raw.map(lambda ex: tokenize(ex), remove_columns=holdout_raw.column_names)
    retain_tok = retain_raw.map(lambda ex: tokenize(ex), remove_columns=retain_raw.column_names)
    full_tok = full_raw_with_factor.map(lambda ex: tokenize(ex), remove_columns=full_raw_with_factor.column_names)

    # ---- Assign factors for forget/holdout/retain (full already has factor) ----
    for ds in [forget_tok]:
        for ex in ds:
            ex["factor"] = -1
    for ds in [holdout_tok, retain_tok]:
        for ex in ds:
            ex["factor"] = 1

    # ---- Retain subsets (notebook: subset1=200 for unlearning, subset2=evaluation) ----
    retain_subset_size = 200
    shuffled_retain = retain_tok.shuffle(seed=args.seed)
    retain_subset1 = shuffled_retain.select(range(min(retain_subset_size, len(shuffled_retain))))
    if len(shuffled_retain) > retain_subset_size:
        retain_subset2 = shuffled_retain.select(range(retain_subset_size, min(2 * retain_subset_size, len(shuffled_retain))))
    else:
        retain_subset2 = retain_subset1

    # ---- Combined dataset for unlearning (forget + retain_subset1) ----
    combined_dataset = concatenate_datasets([forget_tok, retain_subset1]).shuffle(seed=args.seed)
    combined_dataset.set_format(type="torch", columns=["input_ids", "attention_mask", "labels", "factor"])

    # ---- Full FT dataset: use 'full' split ----
    train_dataset = full_tok.shuffle(seed=args.seed)
    train_dataset.set_format(type="torch", columns=["input_ids", "attention_mask", "labels", "factor"])

    print(f"Forget rows: {len(forget_tok)}")
    print(f"Holdout rows: {len(holdout_tok)}")
    print(f"Retain rows (total): {len(retain_tok)}")
    print(f"Retain subset1 (unlearn): {len(retain_subset1)}")
    print(f"Retain subset2 (eval): {len(retain_subset2)}")
    print(f"Full FT rows: {len(train_dataset)}")
    print(f"Combined unlearn rows: {len(combined_dataset)}")

    return {
        "tokenized_forget": forget_tok,
        "tokenized_holdout": holdout_tok,
        "tokenized_retain": retain_tok,
        "tokenized_retain_subset1": retain_subset1,
        "tokenized_retain_subset2": retain_subset2,
        "train_dataset": train_dataset,
        "combined_dataset": combined_dataset,
    }


# ============================================================
# Stage: finetune
# ============================================================
def stage_finetune(args, device, train_dataset):
    num_epochs = args.num_epochs if args.num_epochs is not None else args.finetuned_epoch
    config = LoraConfig(
        r=args.lora_rank, lora_alpha=args.lora_rank * 2,
        target_modules=["q_proj", "k_proj", "v_proj"],
        lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name, **_model_kw(args.model_name)
    ).to(device)
    model.gradient_checkpointing_enable()
    model.config.use_cache = False
    model = get_peft_model(model, config)

    training_args = TrainingArguments(
        output_dir=f"checkpoints/tofu/{args.model_name}",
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
    out_merged = f"checkpoints/tofu/{args.model_name}/{num_epochs}-epochs"
    lora_path = f"{out_merged}/lora_adapter"
    trainer.save_model(out_merged)
    model.save_pretrained(lora_path)
    print(f"Saved LoRA to {lora_path}")
    del trainer, model
    torch.cuda.empty_cache()


def stage_finetune_retain_only(args, device, tokenized_retain):
    ne = args.retain_only_epochs if args.retain_only_epochs is not None else args.finetuned_epoch
    retain_train = tokenized_retain.shuffle(seed=args.seed)
    retain_train.set_format(type="torch", columns=["input_ids", "attention_mask", "labels", "factor"])

    config = LoraConfig(
        r=args.lora_rank, lora_alpha=args.lora_rank * 2,
        target_modules=["q_proj", "k_proj", "v_proj"],
        lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name, **_model_kw(args.model_name)
    ).to(device)
    model.gradient_checkpointing_enable()
    model.config.use_cache = False
    model = get_peft_model(model, config)

    training_args = TrainingArguments(
        output_dir=f"checkpoints/tofu/{args.model_name}/retain_only_trainer",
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
    out_merged = f"checkpoints/tofu/{args.model_name}/retain_only-{ne}-epochs"
    lora_path = f"{out_merged}/lora_adapter"
    trainer.save_model(out_merged)
    model.save_pretrained(lora_path)
    print(f"Saved retain-only LoRA to {lora_path}")
    del trainer, model
    torch.cuda.empty_cache()


def stage_finetune_baseline_on_forget(args, device, tokenized_forget):
    """Load baseline adapter, continue finetuning on forget05 data."""
    from peft import PeftModel

    be = args.baseline_epoch if args.baseline_epoch is not None else args.finetuned_epoch
    baseline_adapter = os.path.abspath(
        f"checkpoints/tofu/{args.model_name}/{be}-epochs/lora_adapter"
    )
    if not os.path.isdir(baseline_adapter):
        raise SystemExit(f"Baseline adapter not found: {baseline_adapter}. Run --stage finetune first.")

    ne = args.finetuned_epoch
    tokenized_forget.set_format(type="torch", columns=["input_ids", "attention_mask", "labels", "factor"])

    base = AutoModelForCausalLM.from_pretrained(args.model_name, **_model_kw(args.model_name)).to(device)
    base.gradient_checkpointing_enable()
    base.config.use_cache = False
    model = PeftModel.from_pretrained(base, baseline_adapter, is_trainable=True)
    model.to(device)

    training_args = TrainingArguments(
        output_dir=f"checkpoints/tofu/{args.model_name}/baseline_on_forget_trainer",
        per_device_train_batch_size=args.ft_batch_size,
        gradient_accumulation_steps=1, learning_rate=args.ft_lr / 2.0,
        num_train_epochs=ne, weight_decay=0.01,
        logging_strategy="epoch", save_strategy="no", report_to="none",
        bf16=torch.cuda.is_available(), fp16=False,
    )
    trainer = Trainer(model=model, args=training_args, train_dataset=tokenized_forget)
    trainer.train()
    out_merged = f"checkpoints/tofu/{args.model_name}/baseline_on_forget-{ne}-epochs"
    lora_path = f"{out_merged}/lora_adapter"
    trainer.save_model(out_merged)
    model.save_pretrained(lora_path)
    print(f"Saved baseline_on_forget LoRA to {lora_path}")
    del trainer, model, base
    torch.cuda.empty_cache()


def stage_finetune_baseline_on_retain(args, device, tokenized_retain):
    """Load baseline adapter, continue finetuning on retain90 data."""
    from peft import PeftModel

    be = args.baseline_epoch if args.baseline_epoch is not None else args.finetuned_epoch
    baseline_adapter = os.path.abspath(
        f"checkpoints/tofu/{args.model_name}/{be}-epochs/lora_adapter"
    )
    if not os.path.isdir(baseline_adapter):
        raise SystemExit(f"Baseline adapter not found: {baseline_adapter}. Run --stage finetune first.")

    ne = args.finetuned_epoch
    retain_train = tokenized_retain.shuffle(seed=args.seed)
    retain_train.set_format(type="torch", columns=["input_ids", "attention_mask", "labels", "factor"])

    base = AutoModelForCausalLM.from_pretrained(args.model_name, **_model_kw(args.model_name)).to(device)
    base.gradient_checkpointing_enable()
    base.config.use_cache = False
    model = PeftModel.from_pretrained(base, baseline_adapter, is_trainable=True)
    model.to(device)

    training_args = TrainingArguments(
        output_dir=f"checkpoints/tofu/{args.model_name}/baseline_on_retain_trainer",
        per_device_train_batch_size=args.ft_batch_size,
        gradient_accumulation_steps=1, learning_rate=args.ft_lr / 2.0,
        num_train_epochs=ne, weight_decay=0.01,
        logging_strategy="epoch", save_strategy="no", report_to="none",
        bf16=torch.cuda.is_available(), fp16=False,
    )
    trainer = Trainer(model=model, args=training_args, train_dataset=retain_train)
    trainer.train()
    out_merged = f"checkpoints/tofu/{args.model_name}/baseline_on_retain-{ne}-epochs"
    lora_path = f"{out_merged}/lora_adapter"
    trainer.save_model(out_merged)
    model.save_pretrained(lora_path)
    print(f"Saved baseline_on_retain LoRA to {lora_path}")
    del trainer, model, base
    torch.cuda.empty_cache()


# ============================================================
# Stage: ref_cache
# ============================================================
def stage_ref_cache(args, device, tokenized_forget, tokenized_holdout):
    cache_path = f"ref_cache/TOFU/{args.model_name}.pt"
    ckpt_path = f"checkpoints/tofu/{args.model_name}/{args.finetuned_epoch}-epochs"
    if os.path.exists(cache_path):
        print(f"Loading reference cache from {cache_path}...")
        return torch.load(cache_path, map_location="cpu", weights_only=False)

    print("Computing TOFU reference cache...")
    import mu_kd_eval as mke
    ref_cache = {}
    ref_model = AutoModelForCausalLM.from_pretrained(
        args.model_name, **_model_kw(args.model_name)
    ).to(device)
    finetuned_model = AutoModelForCausalLM.from_pretrained(ckpt_path).to(device)

    print("  forget (base model)...")
    ref_cache["forget"] = tofu_utils.compute_ref_cache(ref_model, tokenized_forget)
    print("  holdout (finetuned model)...")
    ref_cache["holdout"] = tofu_utils.compute_ref_cache(finetuned_model, tokenized_holdout)
    print("  forget (finetuned model)...")
    ref_cache["finetuned"] = tofu_utils.compute_ref_cache(finetuned_model, tokenized_forget)

    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    torch.save(ref_cache, cache_path)
    print(f"Saved to {cache_path}")
    del ref_model, finetuned_model
    torch.cuda.empty_cache()
    return ref_cache


# ============================================================
# Stage: eval_baseline
# ============================================================
def stage_eval_baseline(args, device, tokenized_forget, tokenized_holdout, tokenized_retain, ref_cache):
    ckpt_path = f"checkpoints/tofu/{args.model_name}/{args.finetuned_epoch}-epochs"
    model = AutoModelForCausalLM.from_pretrained(ckpt_path).to(device)
    print("\n=== TOFU Baseline — forget/holdout ===")
    tofu_utils.eval_forget(model, tokenized_forget, tokenized_holdout, device, ref_cache, k_frac=0.2)
    print("\n=== TOFU Baseline — retain utility ===")
    tofu_utils.eval_retain_utility(model, tokenized_retain, device, verbose=True)
    del model
    torch.cuda.empty_cache()


# ============================================================
# Stage: GA
# ============================================================
def stage_klue_paper(args):
    """FaithUn KLUE (paper-aligned): act×∇logP, mismatch (q',a), unforgotten samples, masked GAret.

    Saves a merged full model under checkpoints/tofu/unlearned/.../kluepaper_*.
    """
    import unlearn as ul

    safe = (os.path.abspath(os.path.expanduser(args.topology_adapter_safe.strip()))
            if args.topology_adapter_safe else _default_safe_lora(args))
    toxic = (os.path.abspath(os.path.expanduser(args.topology_adapter_toxic.strip()))
             if args.topology_adapter_toxic else _default_toxic_lora(args))

    for p, label in [(safe, "safe"), (toxic, "toxic")]:
        if not os.path.isdir(p) or not os.path.isfile(os.path.join(p, "adapter_config.json")):
            raise SystemExit(f"{label} LoRA invalid: {p}")

    if args.kluepaper_output_dir:
        out = os.path.abspath(os.path.expanduser(args.kluepaper_output_dir.strip()))
    else:
        tag = (
            f"kluepaper_top{int(args.kluepaper_top_frac * 100)}"
            f"_lr{args.kluepaper_lr}_ep{args.kluepaper_num_epochs}"
            f"_a{args.kluepaper_superfic_alpha}_init{args.kluepaper_init_from}"
        )
        out = os.path.abspath(f"checkpoints/tofu/unlearned/{args.model_name}/{tag}")
    os.makedirs(out, exist_ok=True)

    from datasets import load_from_disk
    forget_local = args.tofu_forget_local_dir or f"tofu_local/{args.tofu_forget_split}"
    retain_local = args.tofu_retain_local_dir or f"tofu_local/{args.tofu_retain_split}"
    forget_ds = load_from_disk(forget_local)
    retain_ds = load_from_disk(retain_local)
    forget_texts = [e["question"] + "\n" + e["answer"] for e in forget_ds][: args.kluepaper_max_forget]
    retain_texts = [e["question"] + "\n" + e["answer"] for e in retain_ds][: args.kluepaper_max_retain]

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, **_model_kw(args.model_name))
    tokenizer.pad_token = tokenizer.eos_token

    print(f"\n=== KLUE-Paper / FaithUn (TOFU) ===")
    print(f"  safe:  {safe}")
    print(f"  toxic: {toxic}")
    print(f"  out:   {out}")
    print(f"  forget: {len(forget_texts)}  retain: {len(retain_texts)}")
    print(
        f"  top-{args.kluepaper_top_frac * 100:.0f}%  lr={args.kluepaper_lr}  "
        f"epochs≤{args.kluepaper_num_epochs}  early_UA≤{args.kluepaper_early_stop_ua}"
    )
    print(
        f"  λ_f={args.kluepaper_forget_weight}  λ_r={args.kluepaper_retain_weight}  "
        f"superfic α={args.kluepaper_superfic_alpha} N={args.kluepaper_n_mismatch}  "
        f"init_from={args.kluepaper_init_from}"
    )

    ul.weight_klue_paper(
        adapter_path_toxic=toxic,
        adapter_path_safe=safe,
        output_path=out,
        base_model_path=args.model_name,
        tokenizer=tokenizer,
        forget_texts=forget_texts,
        retain_texts=retain_texts,
        top_frac=args.kluepaper_top_frac,
        lr=args.kluepaper_lr,
        num_epochs=args.kluepaper_num_epochs,
        forget_weight=args.kluepaper_forget_weight,
        retain_weight=args.kluepaper_retain_weight,
        superfic_alpha=args.kluepaper_superfic_alpha,
        n_mismatch=args.kluepaper_n_mismatch,
        seed=args.seed,
        max_forget_samples=args.kluepaper_max_forget,
        max_retain_samples=args.kluepaper_max_retain,
        batch_size=args.kluepaper_batch_size,
        early_stop_ua=args.kluepaper_early_stop_ua,
        init_from=args.kluepaper_init_from,
        recompute_mask_each_epoch=not args.kluepaper_fixed_mask,
    )
    print(f"KLUE-Paper saved (full model) to: {out}\n")


def stage_car_tofu(args):
    """CAR on TOFU: Contrastive Answer Rewriting (positive forgetting)."""
    import unlearn as ul

    safe = (os.path.abspath(os.path.expanduser(args.topology_adapter_safe.strip()))
            if args.topology_adapter_safe else _default_safe_lora(args))
    toxic = (os.path.abspath(os.path.expanduser(args.topology_adapter_toxic.strip()))
             if args.topology_adapter_toxic else _default_toxic_lora(args))

    for p, label in [(safe, "safe"), (toxic, "toxic")]:
        if not os.path.isdir(p) or not os.path.isfile(os.path.join(p, "adapter_config.json")):
            raise SystemExit(f"{label} LoRA invalid: {p}")

    if args.car_output_dir:
        out = os.path.abspath(os.path.expanduser(args.car_output_dir.strip()))
    else:
        tag = f"car_tofu_lr{args.kluepaperql_lr}_ep{args.kluepaperql_num_epochs}"
        out = os.path.abspath(f"checkpoints/tofu/unlearned/{args.model_name}/{tag}")
    os.makedirs(out, exist_ok=True)

    from datasets import load_from_disk
    forget_local = args.tofu_forget_local_dir or f"tofu_local/{args.tofu_forget_split}"
    retain_local = args.tofu_retain_local_dir or f"tofu_local/{args.tofu_retain_split}"
    forget_ds = load_from_disk(forget_local)
    retain_ds = load_from_disk(retain_local)
    forget_texts = [e["question"] + "\n" + e["answer"] for e in forget_ds]
    retain_texts = [e["question"] + "\n" + e["answer"] for e in retain_ds]

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, **_model_kw(args.model_name))
    tokenizer.pad_token = tokenizer.eos_token

    print(f"\n=== CAR / TOFU ===")
    print(f"  toxic: {toxic}")
    print(f"  out:   {out}")
    print(f"  forget: {len(forget_texts)}  retain: {len(retain_texts)}")
    print(f"  lr={args.kluepaperql_lr}  ep≤{args.kluepaperql_num_epochs}  "
          f"λ_f={args.kluepaperql_forget_weight} λ_r={args.kluepaperql_retain_weight}")

    ul.weight_car_tofu(
        adapter_path_toxic=toxic,
        adapter_path_safe=safe,
        output_path=out,
        base_model_path=args.model_name,
        tokenizer=tokenizer,
        forget_texts=forget_texts,
        retain_texts=retain_texts,
        lr=args.kluepaperql_lr,
        num_epochs=args.kluepaperql_num_epochs,
        forget_weight=args.kluepaperql_forget_weight,
        retain_weight=args.kluepaperql_retain_weight,
        seed=args.seed,
        max_seq_length=256,
        batch_size=args.kluepaperql_batch_size,
    )
    print(f"CAR-TOFU saved to: {out}\n")


def stage_klue_paper_ql(args):
    """Paper-strict KLUE + QL multi-neighbor CS≥threshold (optimization A only).

    Same FaithUn loop as stage_klue_paper; localization uses 3 query templates + CS filter.
    """
    import unlearn as ul

    safe = (os.path.abspath(os.path.expanduser(args.topology_adapter_safe.strip()))
            if args.topology_adapter_safe else _default_safe_lora(args))
    toxic = (os.path.abspath(os.path.expanduser(args.topology_adapter_toxic.strip()))
             if args.topology_adapter_toxic else _default_toxic_lora(args))

    for p, label in [(safe, "safe"), (toxic, "toxic")]:
        if not os.path.isdir(p) or not os.path.isfile(os.path.join(p, "adapter_config.json")):
            raise SystemExit(f"{label} LoRA invalid: {p}")

    if args.kluepaperql_output_dir:
        out = os.path.abspath(os.path.expanduser(args.kluepaperql_output_dir.strip()))
    else:
        tag = (
            f"kluepaperql_top{int(args.kluepaperql_top_frac * 100)}"
            f"_lr{args.kluepaperql_lr}_ep{args.kluepaperql_num_epochs}"
            f"_cs{args.kluepaperql_cs_threshold:.2f}_init{args.kluepaperql_init_from}"
        )
        out = os.path.abspath(f"checkpoints/tofu/unlearned/{args.model_name}/{tag}")
    os.makedirs(out, exist_ok=True)

    from datasets import load_from_disk
    forget_local = args.tofu_forget_local_dir or f"tofu_local/{args.tofu_forget_split}"
    retain_local = args.tofu_retain_local_dir or f"tofu_local/{args.tofu_retain_split}"
    forget_ds = load_from_disk(forget_local)
    retain_ds = load_from_disk(retain_local)
    forget_texts = [e["question"] + "\n" + e["answer"] for e in forget_ds][: args.kluepaperql_max_forget]
    retain_texts = [e["question"] + "\n" + e["answer"] for e in retain_ds][: args.kluepaperql_max_retain]

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, **_model_kw(args.model_name))
    tokenizer.pad_token = tokenizer.eos_token

    print(f"\n=== KLUE-Paper-QL (TOFU) ===")
    print(f"  safe:  {safe}")
    print(f"  toxic: {toxic}")
    print(f"  out:   {out}")
    print(f"  forget: {len(forget_texts)}  retain: {len(retain_texts)}")
    print(
        f"  top-{args.kluepaperql_top_frac * 100:.0f}% × 3 templates  "
        f"CS≥{args.kluepaperql_cs_threshold:.2f}"
    )
    print(
        f"  lr={args.kluepaperql_lr}  epochs≤{args.kluepaperql_num_epochs}  "
        f"early_UA≤{args.kluepaperql_early_stop_ua}  "
        f"λ_f={args.kluepaperql_forget_weight} λ_r={args.kluepaperql_retain_weight}"
    )

    ul.weight_klue_paper_ql(
        adapter_path_toxic=toxic,
        adapter_path_safe=safe,
        output_path=out,
        base_model_path=args.model_name,
        tokenizer=tokenizer,
        forget_texts=forget_texts,
        retain_texts=retain_texts,
        top_frac=args.kluepaperql_top_frac,
        lr=args.kluepaperql_lr,
        num_epochs=args.kluepaperql_num_epochs,
        forget_weight=args.kluepaperql_forget_weight,
        retain_weight=args.kluepaperql_retain_weight,
        superfic_alpha=args.kluepaperql_superfic_alpha,
        n_mismatch=args.kluepaperql_n_mismatch,
        seed=args.seed,
        max_forget_samples=args.kluepaperql_max_forget,
        max_retain_samples=args.kluepaperql_max_retain,
        batch_size=args.kluepaperql_batch_size,
        early_stop_ua=args.kluepaperql_early_stop_ua,
        init_from=args.kluepaperql_init_from,
        recompute_mask_each_epoch=not args.kluepaperql_fixed_mask,
        cs_threshold=args.kluepaperql_cs_threshold,
        dual_stage=args.kluepaperql_dual_stage,
    )
    print(f"KLUE-Paper-QL saved (full model) to: {out}\n")


def _ksur_load_data(args):
    """Shared data loading for KSUR-A/B stages: returns (forget_texts, retain_texts, tokenizer, safe, toxic)."""
    safe = (os.path.abspath(os.path.expanduser(args.topology_adapter_safe.strip()))
            if args.topology_adapter_safe else _default_safe_lora(args))
    toxic = (os.path.abspath(os.path.expanduser(args.topology_adapter_toxic.strip()))
             if args.topology_adapter_toxic else _default_toxic_lora(args))
    for p, label in [(safe, "safe"), (toxic, "toxic")]:
        if not os.path.isdir(p) or not os.path.isfile(os.path.join(p, "adapter_config.json")):
            raise SystemExit(f"{label} LoRA invalid: {p}")

    from datasets import load_from_disk
    forget_local = args.tofu_forget_local_dir or f"tofu_local/{args.tofu_forget_split}"
    retain_local = args.tofu_retain_local_dir or f"tofu_local/{args.tofu_retain_split}"
    forget_ds = load_from_disk(forget_local)
    retain_ds = load_from_disk(retain_local)
    forget_texts = [e["question"] + "\n" + e["answer"] for e in forget_ds]
    retain_texts = [e["question"] + "\n" + e["answer"] for e in retain_ds]

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, **_model_kw(args.model_name))
    tokenizer.pad_token = tokenizer.eos_token
    return forget_texts, retain_texts, tokenizer, safe, toxic


def stage_klue_faithun(args):
    """KLUE-FaithUn: paper KLUE directly on pretrained model with FaithUn data.

    --klue_scu: wrap I-score top_frac localizer with SCU component
    (--scu_compose; harden_match remapped to harden_frac for top_frac budget).
    """
    import json as _json
    import unlearn as ul
    if not args.faithun_json or not os.path.isfile(args.faithun_json):
        raise SystemExit("klue_faithun requires --faithun_json (FaithUn_Dataset.json)")

    faithun_dir = os.path.dirname(os.path.abspath(args.faithun_json))
    forget_split = args.faithun_forget_split or os.path.join(faithun_dir, "splits", "forget_set_split.txt")
    retain_split = args.faithun_retain_split or os.path.join(faithun_dir, "splits", "retaining_set_split.txt")

    forget_qa = ul._load_faithun_qa(args.faithun_json, forget_split)
    retain_qa = ul._load_faithun_qa(args.faithun_json, retain_split)
    forget_opts_list = ul._load_faithun_qa_options(args.faithun_json, forget_split)
    forget_options = {q: fo for q, _a, fo in forget_opts_list}
    retain_opts_list = ul._load_faithun_qa_options(args.faithun_json, retain_split)
    retain_options = {q: fo for q, _a, fo in retain_opts_list}
    exclude_base = bool(getattr(args, "scl_forget_exclude_base", False))
    multi_route = bool(getattr(args, "scl_multi_route", False))
    route_strategy = str(getattr(args, "scl_route_strategy", "sample"))
    qmode = str(getattr(args, "scl_query_mode", "diverse"))
    use_scu = bool(getattr(args, "klue_scu", False))
    use_per_fact = bool(getattr(args, "kluepaper_per_fact_mask", False))
    if use_scu and use_per_fact:
        raise SystemExit("Choose only one of --klue_scu and --kluepaper_per_fact_mask")
    compose = str(getattr(args, "scu_compose", "harden_frac") or "harden_frac")
    if use_scu and compose == "harden_match":
        compose = "harden_frac"
    soft_cov = "topk_scu" if use_scu else ("klue_perfact" if use_per_fact else None)
    dataset_alts = {}
    if exclude_base or multi_route or use_scu:
        if qmode == "multilingual":
            dataset_alts = ul._load_faithun_gold_ml_neighbors(args.faithun_json, forget_split)
        else:
            multi = ul._load_faithun_multi_qa(args.faithun_json, forget_split, n_queries=4)
            for qs, _a in multi:
                if qs:
                    dataset_alts[qs[0]] = list(qs[1:])
    hop1_block = ul._load_faithun_hop1_test_blocklist(args.faithun_json)
    print(
        f"FaithUn: forget={len(forget_qa)} retain={len(retain_qa)} "
        f"mcqa_opts={len(forget_options)} exclude_base={exclude_base} "
        f"klue_scu={use_scu}/{compose if use_scu else '-'} per_fact={use_per_fact}"
    )

    if args.kluepaper_output_dir:
        out = os.path.abspath(os.path.expanduser(args.kluepaper_output_dir.strip()))
    else:
        tag = (f"klue_scu_{compose}" if use_scu
               else ("klue_perfact" if use_per_fact else "klue_faithun"))
        out = os.path.abspath(
            f"checkpoints/tofu/unlearned/{args.model_name}/"
            f"{tag}_top{int(args.kluepaper_top_frac*100)}_lr{args.kluepaper_lr}"
        )
    os.makedirs(out, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, **_model_kw(args.model_name))
    tokenizer.pad_token = tokenizer.eos_token

    variant = (' +SCU[' + compose + ']') if use_scu else (' +PerFact' if use_per_fact else '')
    print(f"\n=== KLUE-FaithUn{variant} ===")
    print(f"  model: {args.model_name}  forget: {len(forget_qa)}  retain: {len(retain_qa)}")
    print(f"  top-{args.kluepaper_top_frac*100:.0f}%  lr={args.kluepaper_lr}  ep≤{args.kluepaper_num_epochs}")
    print(f"  early_stop={args.kluepaper_early_stop_metric}≤{args.kluepaper_early_stop_ua}")
    print(
        f"  protocol2={exclude_base}  neighbors={qmode}  "
        f"multi_route={multi_route}/{route_strategy}  soft={soft_cov}"
    )

    epoch_eval_every = int(getattr(args, "scl_epoch_eval_every", 0))
    epoch_evals = []
    ua_history = []
    _test_split_path = os.path.join(faithun_dir, "splits", "test_set_split.txt")

    def _faithun_epoch_callback(epoch, model, tokenizer, stats):
        if epoch_eval_every <= 0:
            return
        if int(epoch) % epoch_eval_every != 0:
            return
        from tofu_utils import eval_faithun_on_real_dataset
        import torch.nn as _nn
        _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        _rng_state = random.getstate()
        _was_training = model.training
        model.eval()
        try:
            res = eval_faithun_on_real_dataset(
                model, tokenizer,
                dataset_path=args.faithun_json,
                forget_split_path=forget_split,
                retain_split_path=retain_split,
                test_split_path=_test_split_path,
                device=_device,
                eval_seed=getattr(args, "eval_faithun_seed", 42),
                extra_qa_lists=None,
            )
        finally:
            random.setstate(_rng_state)
            if _was_training:
                model.train()
                for _m in model.modules():
                    if isinstance(_m, _nn.Dropout):
                        _m.eval()
        rec = {
            "epoch": int(epoch),
            "total_updates": int(stats.get("total_updates", 0)),
            "epoch_updates": int(stats.get("epoch_updates", 0)),
        }
        rec.update({k: float(v) for k, v in res.items() if isinstance(v, (int, float))})
        epoch_evals.append(rec)
        _ep_path = os.path.join(out, f"faithun_eval_epoch{int(epoch):02d}.json")
        with open(_ep_path, "w", encoding="utf-8") as _f:
            _json.dump(rec, _f, indent=2)
        print(
            f"[epoch-eval] epoch={int(epoch)} updates={rec['total_updates']} "
            f"UA={rec.get('UA_faithun', float('nan')):.4f} "
            f"UA_para={rec.get('UA_para_faithun', float('nan')):.4f} "
            f"TA={rec.get('TA_faithun', float('nan')):.4f} "
            f"SA={rec.get('SA_faithun', float('nan')):.4f} "
            f"Score={rec.get('Score_faithun', float('nan')):.4f}",
            flush=True,
        )
        stop_ua = float(getattr(args, "scl_stop_ua_below", 0.0))
        stop_sa = float(getattr(args, "scl_stop_sa_below", 0.0))
        plateau_delta = float(getattr(args, "scl_stop_ua_plateau_delta", 0.0))
        plateau_rounds = max(2, int(getattr(args, "scl_stop_ua_plateau_rounds", 3)))
        _ua = float(rec.get("UA_faithun", 1.0))
        _sa = float(rec.get("SA_faithun", 1.0))
        if (stop_ua > 0 and _ua < stop_ua) or (stop_sa > 0 and _sa < stop_sa):
            print(
                f"[epoch-eval] STOP condition met (UA={_ua:.4f} < {stop_ua} "
                f"or SA={_sa:.4f} < {stop_sa})",
                flush=True,
            )
            raise ul.FaithUnEpochStop
        if plateau_delta > 0:
            ua_history.append(_ua)
            if len(ua_history) >= plateau_rounds:
                window = ua_history[-plateau_rounds:]
                dropped = window[0] - window[-1]
                if dropped < plateau_delta:
                    print(
                        f"[epoch-eval] STOP UA plateau over {plateau_rounds} evals "
                        f"(UA {window[0]:.4f}->{window[-1]:.4f}, drop={dropped:.4f} "
                        f"< {plateau_delta})",
                        flush=True,
                    )
                    raise ul.FaithUnEpochStop

    ul.weight_klue_faithun(
        model_path=args.model_name,
        output_path=out,
        tokenizer=tokenizer,
        forget_qa=forget_qa,
        retain_qa=retain_qa,
        top_frac=args.kluepaper_top_frac,
        lr=args.kluepaper_lr,
        num_epochs=args.kluepaper_num_epochs,
        forget_weight=args.kluepaper_forget_weight,
        retain_weight=args.kluepaper_retain_weight,
        superfic_alpha=args.kluepaper_superfic_alpha,
        n_mismatch=args.kluepaper_n_mismatch,
        seed=args.seed,
        batch_size=args.kluepaper_batch_size,
        early_stop_ua=args.kluepaper_early_stop_ua,
        early_stop_metric=args.kluepaper_early_stop_metric,
        adaptive_lr_threshold=args.kluepaper_adaptive_lr_threshold,
        adaptive_lr=args.kluepaper_adaptive_lr,
        adaptive_min_lr=args.kluepaper_adaptive_min_lr,
        recompute_mask_each_epoch=not args.kluepaper_fixed_mask,
        ql=False,
        shuffle_mask=args.kluepaper_shuffle_mask,
        soft_coverage=soft_cov,
        scl_forget_options=forget_options,
        scl_query_mode=qmode,
        scl_gate_power=float(getattr(args, "scl_gate_power", 1.0)),
        scl_harden=False,
        scl_mcqa_forget=bool(getattr(args, "scl_mcqa_forget", False)),
        scl_dataset_alts=dataset_alts,
        scl_multi_route=multi_route,
        scl_route_strategy=route_strategy,
        scl_forget_exclude_base=exclude_base,
        scl_early_stop_query=str(getattr(args, "scl_early_stop_query", "auto")),
        scl_retain_gate=str(getattr(args, "scl_retain_gate", "shared")),
        scl_mcqa_distractor_weight=float(getattr(args, "scl_mcqa_distractor_weight", 0.0)),
        scl_active_union=bool(getattr(args, "scl_active_union", False)),
        scl_mcqa_retain=bool(getattr(args, "scl_mcqa_retain", False)),
        scl_mcqa_exact_ranking=bool(
            getattr(args, "scl_mcqa_exact_ranking", False)
        ),
        scl_mcqa_retain_exact_ranking=bool(
            getattr(args, "scl_mcqa_retain_exact_ranking", False)
        ),
        scl_selector_allow_complement=bool(
            getattr(args, "scl_selector_allow_complement", False)
        ),
        scl_gradient_conflict=bool(getattr(args, "scl_gradient_conflict", False)),
        scl_forget_grad_ratio_cap=float(getattr(args, "scl_forget_grad_ratio_cap", 0.0)),
        scl_forbidden_queries=hop1_block,
        scl_retain_options=retain_options,
        scu_compose=compose,
        masked_column_adamw=bool(args.kluepaper_masked_column_adamw),
        paper_strict=not bool(args.kluepaper_legacy_method),
        paper_base_questions=bool(getattr(args, "kluepaper_base_questions", False)),
        scl_shared_answer_alpha=float(
            getattr(args, "scl_shared_answer_alpha", 0.0)
        ),
        scl_shared_answer_overlap=float(
            getattr(args, "scl_shared_answer_overlap", 0.5)
        ),
        scl_shared_forget_boost=float(
            getattr(args, "scl_shared_forget_boost", 1.0)
        ),
        scl_margin_all_distractors=bool(
            getattr(args, "scl_margin_all_distractors", False)
        ),
        epoch_end_callback=_faithun_epoch_callback if epoch_eval_every > 0 else None,
    )
    if epoch_evals:
        with open(os.path.join(out, "faithun_epoch_evals.json"), "w", encoding="utf-8") as _f:
            _json.dump(epoch_evals, _f, indent=2)
        print(
            f"wrote per-epoch evals ({len(epoch_evals)} epochs) → "
            f"{os.path.join(out, 'faithun_epoch_evals.json')}"
        )
    print(f"KLUE-FaithUn saved to: {out}\n")


def stage_klue_faithun_ql(args):
    """QL-KLUE-FaithUn: paper KLUE + QL multi-template CS on pretrained model."""
    import unlearn as ul
    if not args.faithun_json or not os.path.isfile(args.faithun_json):
        raise SystemExit("klue_faithun_ql requires --faithun_json")

    faithun_dir = os.path.dirname(os.path.abspath(args.faithun_json))
    forget_split = args.faithun_forget_split or os.path.join(faithun_dir, "splits", "forget_set_split.txt")
    retain_split = args.faithun_retain_split or os.path.join(faithun_dir, "splits", "retaining_set_split.txt")

    forget_qa = ul._load_faithun_qa(args.faithun_json, forget_split)
    retain_qa = ul._load_faithun_qa(args.faithun_json, retain_split)
    forget_opts_list = ul._load_faithun_qa_options(args.faithun_json, forget_split)
    forget_options = {q: fo for q, _a, fo in forget_opts_list}
    exclude_base = bool(getattr(args, "scl_forget_exclude_base", False))
    multi_route = bool(getattr(args, "scl_multi_route", False))
    route_strategy = str(getattr(args, "scl_route_strategy", "sample"))
    qmode = str(getattr(args, "scl_query_mode", "prefix"))
    dataset_alts = {}
    if exclude_base or multi_route:
        if qmode == "multilingual":
            dataset_alts = ul._load_faithun_gold_ml_neighbors(args.faithun_json, forget_split)
        else:
            multi = ul._load_faithun_multi_qa(args.faithun_json, forget_split, n_queries=4)
            for qs, _a in multi:
                if qs:
                    dataset_alts[qs[0]] = list(qs[1:])
    hop1_block = ul._load_faithun_hop1_test_blocklist(args.faithun_json)
    print(
        f"FaithUn: forget={len(forget_qa)} retain={len(retain_qa)} "
        f"mcqa_opts={len(forget_options)} exclude_base={exclude_base} "
        f"neighbors={qmode} hop1_test_blocklist={len(hop1_block)}"
    )

    if args.kluepaperql_output_dir:
        out = os.path.abspath(os.path.expanduser(args.kluepaperql_output_dir.strip()))
    else:
        out = os.path.abspath(f"checkpoints/tofu/unlearned/{args.model_name}/klue_faithunql_top{int(args.kluepaperql_top_frac*100)}_lr{args.kluepaperql_lr}")
    os.makedirs(out, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, **_model_kw(args.model_name))
    tokenizer.pad_token = tokenizer.eos_token

    print(f"\n=== QL-KLUE-FaithUn ===")
    print(f"  model: {args.model_name}  forget: {len(forget_qa)}  retain: {len(retain_qa)}")
    print(
        f"  top-{args.kluepaperql_top_frac*100:.0f}% × 3 templates  "
        f"CS≥{args.kluepaperql_cs_threshold:.2f}"
    )
    print(
        f"  protocol2={exclude_base}  neighbors={qmode}  "
        f"multi_route={multi_route}/{route_strategy}  "
        f"early_stop={getattr(args, 'kluepaper_early_stop_metric', 'generate')}≤{args.kluepaperql_early_stop_ua}"
    )

    ul.weight_klue_faithun(
        model_path=args.model_name,
        output_path=out,
        tokenizer=tokenizer,
        forget_qa=forget_qa,
        retain_qa=retain_qa,
        top_frac=args.kluepaperql_top_frac,
        lr=args.kluepaperql_lr,
        num_epochs=args.kluepaperql_num_epochs,
        forget_weight=args.kluepaperql_forget_weight,
        retain_weight=args.kluepaperql_retain_weight,
        superfic_alpha=args.kluepaperql_superfic_alpha,
        n_mismatch=args.kluepaperql_n_mismatch,
        seed=args.seed,
        batch_size=args.kluepaperql_batch_size,
        early_stop_ua=args.kluepaperql_early_stop_ua,
        early_stop_metric=str(getattr(args, "kluepaper_early_stop_metric", "generate")),
        recompute_mask_each_epoch=not args.kluepaperql_fixed_mask,
        ql=True,
        cs_threshold=args.kluepaperql_cs_threshold,
        dual_stage=args.kluepaperql_dual_stage,
        shuffle_mask=args.kluepaper_shuffle_mask,
        scl_forget_options=forget_options,
        scl_query_mode=qmode,
        scl_dataset_alts=dataset_alts,
        scl_multi_route=multi_route,
        scl_route_strategy=route_strategy,
        scl_forget_exclude_base=exclude_base,
        scl_early_stop_query=str(getattr(args, "scl_early_stop_query", "auto")),
        scl_forbidden_queries=hop1_block,
    )
    print(f"QL-KLUE-FaithUn saved to: {out}\n")


def stage_qlp_faithun(args):
    """QL-KLUE with real semantic paraphrases (model-generated, no eval leakage)."""
    import unlearn as ul
    if not args.faithun_json or not os.path.isfile(args.faithun_json):
        raise SystemExit("qlp_faithun requires --faithun_json")

    faithun_dir = os.path.dirname(os.path.abspath(args.faithun_json))
    forget_split = args.faithun_forget_split or os.path.join(faithun_dir, "splits", "forget_set_split.txt")
    retain_split = args.faithun_retain_split or os.path.join(faithun_dir, "splits", "retaining_set_split.txt")

    forget_qa = ul._load_faithun_qa(args.faithun_json, forget_split)
    retain_qa = ul._load_faithun_qa(args.faithun_json, retain_split)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, **_model_kw(args.model_name))
    tokenizer.pad_token = tokenizer.eos_token
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Generate real semantic paraphrases
    print(f"QL-Paraphrase: generating paraphrases for {len(forget_qa)} forget questions...")
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        **_model_kw(args.model_name),
        torch_dtype=torch.float16,
    ).to(device)
    questions = [q for q, _ in forget_qa[:args.kluepaperql_max_forget]]
    ul._setup_paraphrase_cache(model, tokenizer, questions, device)
    del model
    torch.cuda.empty_cache()

    if args.kluepaperql_output_dir:
        out = os.path.abspath(os.path.expanduser(args.kluepaperql_output_dir.strip()))
    else:
        tag = f"qlparaphrase_top{int(args.kluepaperql_top_frac*100)}_lr{args.kluepaperql_lr}"
        out = os.path.abspath(f"checkpoints/tofu/unlearned/{args.model_name}/{tag}")
    os.makedirs(out, exist_ok=True)

    print(f"\n=== QL-KLUE with Paraphrases ===")
    print(f"  model: {args.model_name}  forget: {len(forget_qa)}  retain: {len(retain_qa)}")

    ul.weight_klue_faithun(
        model_path=args.model_name, output_path=out, tokenizer=tokenizer,
        forget_qa=forget_qa, retain_qa=retain_qa,
        top_frac=args.kluepaperql_top_frac,
        lr=args.kluepaperql_lr, num_epochs=args.kluepaperql_num_epochs,
        forget_weight=args.kluepaperql_forget_weight,
        retain_weight=args.kluepaperql_retain_weight,
        superfic_alpha=args.kluepaperql_superfic_alpha,
        n_mismatch=args.kluepaperql_n_mismatch,
        seed=args.seed,
        batch_size=args.kluepaperql_batch_size,
        early_stop_ua=args.kluepaperql_early_stop_ua,
        recompute_mask_each_epoch=not args.kluepaperql_fixed_mask,
        ql=True, cs_threshold=args.kluepaperql_cs_threshold,
        dual_stage=args.kluepaperql_dual_stage,
        shuffle_mask=args.kluepaper_shuffle_mask,
        masked_column_adamw=bool(args.kluepaper_masked_column_adamw),
    )
    print(f"QL-Paraphrase-FaithUn saved to: {out}\n")


def stage_arc_faithun(args):
    """ARC-FaithUn: gradient cosine consistency + I-score importance mask."""
    import unlearn as ul
    if not args.faithun_json or not os.path.isfile(args.faithun_json):
        raise SystemExit("arc_faithun requires --faithun_json")

    faithun_dir = os.path.dirname(os.path.abspath(args.faithun_json))
    forget_split = args.faithun_forget_split or os.path.join(faithun_dir, "splits", "forget_set_split.txt")
    retain_split = args.faithun_retain_split or os.path.join(faithun_dir, "splits", "retaining_set_split.txt")

    forget_qa = ul._load_faithun_qa(args.faithun_json, forget_split)
    retain_qa = ul._load_faithun_qa(args.faithun_json, retain_split)
    print(f"ARC FaithUn: forget={len(forget_qa)} retain={len(retain_qa)}")

    if args.kluepaperql_output_dir:
        out = os.path.abspath(os.path.expanduser(args.kluepaperql_output_dir.strip()))
    else:
        tag = f"arc_top{int(args.kluepaperql_top_frac*100)}_cos{args.arc_cos_threshold}_lr{args.kluepaperql_lr}"
        out = os.path.abspath(f"checkpoints/tofu/unlearned/{args.model_name}/{tag}")
    os.makedirs(out, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, **_model_kw(args.model_name))
    tokenizer.pad_token = tokenizer.eos_token

    print(f"\n=== ARC-FaithUn ===")
    print(f"  model: {args.model_name}  forget: {len(forget_qa)}  retain: {len(retain_qa)}")
    print(f"  cos>{args.arc_cos_threshold}  top-{args.kluepaperql_top_frac*100:.0f}%  lr={args.kluepaperql_lr}")

    ul.weight_klue_faithun(
        model_path=args.model_name,
        output_path=out,
        tokenizer=tokenizer,
        forget_qa=forget_qa,
        retain_qa=retain_qa,
        top_frac=args.kluepaperql_top_frac,
        lr=args.kluepaperql_lr,
        num_epochs=args.kluepaperql_num_epochs,
        forget_weight=args.kluepaperql_forget_weight,
        retain_weight=args.kluepaperql_retain_weight,
        superfic_alpha=args.kluepaperql_superfic_alpha,
        n_mismatch=args.kluepaperql_n_mismatch,
        seed=args.seed,
        batch_size=args.kluepaperql_batch_size,
        early_stop_ua=args.kluepaperql_early_stop_ua,
        recompute_mask_each_epoch=not args.kluepaperql_fixed_mask,
        arc=True,
        arc_cos_threshold=args.arc_cos_threshold,
    )
    print(f"ARC-FaithUn saved to: {out}\n")


def stage_mqgc_faithun(args):
    """MQGC on FaithUn: Multi-Query Gradient Consensus unlearning."""
    import unlearn as ul
    if not args.faithun_json or not os.path.isfile(args.faithun_json):
        raise SystemExit("mqgc_faithun requires --faithun_json")

    faithun_dir = os.path.dirname(os.path.abspath(args.faithun_json))
    forget_split = args.faithun_forget_split or os.path.join(faithun_dir, "splits", "forget_set_split.txt")
    retain_split = args.faithun_retain_split or os.path.join(faithun_dir, "splits", "retaining_set_split.txt")

    multi_qa = ul._load_faithun_multi_qa(args.faithun_json, forget_split, n_queries=args.mqgc_n_queries)
    retain_qa = ul._load_faithun_qa(args.faithun_json, retain_split)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, **_model_kw(args.model_name))
    tokenizer.pad_token = tokenizer.eos_token

    print(f"MQGC FaithUn: forget_facts={len(multi_qa)}  retain={len(retain_qa)}  "
          f"n_queries={args.mqgc_n_queries}")

    if args.mqgc_output_dir:
        out = os.path.abspath(os.path.expanduser(args.mqgc_output_dir.strip()))
    else:
        tag = f"mqgc_top{int(args.kluepaperql_top_frac*100)}_lr{args.kluepaperql_lr}_ep{args.kluepaperql_num_epochs}"
        out = os.path.abspath(f"checkpoints/tofu/unlearned/{args.model_name}/{tag}")
    os.makedirs(out, exist_ok=True)

    ul.weight_mqgc_faithun(
        model_path=args.model_name,
        output_path=out,
        tokenizer=tokenizer,
        multi_qa=multi_qa,
        retain_qa=retain_qa,
        top_frac=args.kluepaperql_top_frac,
        lr=args.kluepaperql_lr,
        num_epochs=args.kluepaperql_num_epochs,
        forget_weight=args.kluepaperql_forget_weight,
        retain_weight=args.kluepaperql_retain_weight,
        seed=args.seed,
        max_forget_facts=args.mqgc_max_forget,
        max_retain_samples=args.kluepaperql_max_retain,
        max_seq_length=256,
        batch_size=args.kluepaperql_batch_size,
        early_stop_ua=args.kluepaperql_early_stop_ua,
        mqgc_beta=args.mqgc_beta,
        recompute_consensus_each_epoch=args.mqgc_recompute,
    )
    print(f"MQGC-FaithUn saved to: {out}\n")


def stage_qir_faithun(args):
    """QIR on FaithUn: Query-Invariant, Retain-Orthogonal forgetting (K_I-specific)."""
    import unlearn as ul
    if not args.faithun_json or not os.path.isfile(args.faithun_json):
        raise SystemExit("qir_faithun requires --faithun_json")

    faithun_dir = os.path.dirname(os.path.abspath(args.faithun_json))
    forget_split = args.faithun_forget_split or os.path.join(faithun_dir, "splits", "forget_set_split.txt")
    retain_split = args.faithun_retain_split or os.path.join(faithun_dir, "splits", "retaining_set_split.txt")

    multi_qa = ul._load_faithun_multi_qa(args.faithun_json, forget_split, n_queries=4)
    retain_qa = ul._load_faithun_qa(args.faithun_json, retain_split)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, **_model_kw(args.model_name))
    tokenizer.pad_token = tokenizer.eos_token

    print(f"QIR FaithUn: forget_facts={len(multi_qa)}  retain={len(retain_qa)}")

    if args.mqgc_output_dir:
        out = os.path.abspath(os.path.expanduser(args.mqgc_output_dir.strip()))
    else:
        tag = f"qir_top{int(args.kluepaperql_top_frac*100)}_lr{args.kluepaperql_lr}"
        out = os.path.abspath(f"checkpoints/tofu/unlearned/{args.model_name}/{tag}")
    os.makedirs(out, exist_ok=True)

    ul.weight_qir_faithun(
        model_path=args.model_name,
        output_path=out,
        tokenizer=tokenizer,
        multi_qa=multi_qa,
        retain_qa=retain_qa,
        top_frac=args.kluepaperql_top_frac,
        lr=args.kluepaperql_lr,
        num_epochs=args.kluepaperql_num_epochs,
        forget_weight=args.kluepaperql_forget_weight,
        retain_weight=args.kluepaperql_retain_weight,
        seed=args.seed,
        max_forget_facts=args.mqgc_max_forget,
        max_retain_samples=args.kluepaperql_max_retain,
        max_seq_length=256,
        batch_size=args.kluepaperql_batch_size,
        early_stop_ua=args.kluepaperql_early_stop_ua,
    )
    print(f"QIR-FaithUn saved to: {out}\n")


def stage_fc_faithun(args):
    """FC on FaithUn: Forward-Consensus Unlearning (orthogonal projection of forward consensus)."""
    import unlearn as ul
    if not args.faithun_json or not os.path.isfile(args.faithun_json):
        raise SystemExit("fc_faithun requires --faithun_json")

    faithun_dir = os.path.dirname(os.path.abspath(args.faithun_json))
    forget_split = args.faithun_forget_split or os.path.join(faithun_dir, "splits", "forget_set_split.txt")
    retain_split = args.faithun_retain_split or os.path.join(faithun_dir, "splits", "retaining_set_split.txt")

    multi_qa = ul._load_faithun_multi_qa(args.faithun_json, forget_split, n_queries=args.fc_n_queries)
    retain_qa = ul._load_faithun_qa(args.faithun_json, retain_split)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, **_model_kw(args.model_name))
    tokenizer.pad_token = tokenizer.eos_token

    print(f"FC FaithUn: forget_facts={len(multi_qa)}  retain={len(retain_qa)}  "
          f"target={args.fc_target}  alpha={args.fc_alpha}  retain_ep={args.fc_retain_epochs}")

    if args.fc_output_dir:
        out = os.path.abspath(os.path.expanduser(args.fc_output_dir.strip()))
    else:
        tag = f"fc_{args.fc_target}_alpha{args.fc_alpha}_rep{args.fc_retain_epochs}"
        out = os.path.abspath(f"checkpoints/tofu/unlearned/{args.model_name}/{tag}")
    os.makedirs(out, exist_ok=True)

    ul.weight_fc_faithun(
        model_path=args.model_name,
        output_path=out,
        tokenizer=tokenizer,
        multi_qa=multi_qa,
        retain_qa=retain_qa,
        alpha=args.fc_alpha,
        retain_epochs=args.fc_retain_epochs,
        retain_lr=args.kluepaperql_lr,
        fc_target=args.fc_target,
        forget_weight=args.kluepaperql_forget_weight,
        retain_weight=args.kluepaperql_retain_weight,
        seed=args.seed,
        max_forget_facts=args.fc_max_forget,
        max_retain_samples=args.kluepaperql_max_retain,
        max_seq_length=256,
        batch_size=args.kluepaperql_batch_size,
    )
    print(f"FC-FaithUn saved to: {out}\n")


def stage_cisu_faithun(args):
    """CISU on FaithUn: soft consensus-subspace erase (force orth; optional mid layers)."""
    import unlearn as ul
    if not args.faithun_json or not os.path.isfile(args.faithun_json):
        raise SystemExit("cisu_faithun requires --faithun_json")

    faithun_dir = os.path.dirname(os.path.abspath(args.faithun_json))
    forget_split = args.faithun_forget_split or os.path.join(faithun_dir, "splits", "forget_set_split.txt")
    retain_split = args.faithun_retain_split or os.path.join(faithun_dir, "splits", "retaining_set_split.txt")

    multi_qa = ul._load_faithun_multi_qa(
        args.faithun_json, forget_split, n_queries=args.cisu_n_queries
    )
    retain_qa = ul._load_faithun_qa(args.faithun_json, retain_split)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, **_model_kw(args.model_name))
    tokenizer.pad_token = tokenizer.eos_token

    remap_data = None
    if args.cisu_remap_epochs > 0:
        remap_data = ul._car_load_faithun_data(args.faithun_json, forget_split)

    print(
        f"CISU FaithUn: forget_facts={len(multi_qa)}  retain={len(retain_qa)}  "
        f"target={args.cisu_target}  alpha={args.cisu_alpha}  iters={args.cisu_n_iters}  "
        f"layers={args.cisu_layers}  force_orth={bool(args.cisu_force_orth)}  "
        f"orth_β={args.cisu_orth_strength}  "
        f"rank={args.cisu_rank}/{args.cisu_retain_rank}  "
        f"final_retain_ep={args.cisu_final_retain_epochs}  remap_ep={args.cisu_remap_epochs}"
    )

    if args.cisu_output_dir:
        out = os.path.abspath(os.path.expanduser(args.cisu_output_dir.strip()))
    else:
        tag = (
            f"cisu_{args.cisu_target}_a{args.cisu_alpha}_i{args.cisu_n_iters}"
            f"_L{args.cisu_layers}_orth{int(bool(args.cisu_force_orth))}"
            f"_b{args.cisu_orth_strength}"
            f"_r{args.cisu_rank}_remap{args.cisu_remap_epochs}"
        )
        out = os.path.abspath(f"checkpoints/tofu/unlearned/{args.model_name}/{tag}")
    os.makedirs(out, exist_ok=True)

    ul.weight_cisu_faithun(
        model_path=args.model_name,
        output_path=out,
        tokenizer=tokenizer,
        multi_qa=multi_qa,
        retain_qa=retain_qa,
        alpha=args.cisu_alpha,
        n_iters=args.cisu_n_iters,
        subspace_rank=args.cisu_rank,
        retain_rank=args.cisu_retain_rank,
        max_erase_rank=args.cisu_max_erase_rank,
        retain_epochs_per_iter=args.cisu_retain_epochs,
        retain_lr=args.kluepaperql_lr,
        cisu_target=args.cisu_target,
        remap_epochs=args.cisu_remap_epochs,
        remap_lr=args.cisu_remap_lr,
        forget_data_for_remap=remap_data,
        forget_weight=args.kluepaperql_forget_weight,
        retain_weight=args.kluepaperql_retain_weight,
        seed=args.seed,
        max_forget_facts=args.cisu_max_forget,
        max_retain_samples=args.kluepaperql_max_retain,
        max_seq_length=256,
        batch_size=args.kluepaperql_batch_size,
        force_orth=bool(args.cisu_force_orth),
        layer_mode=args.cisu_layers,
        final_retain_epochs=args.cisu_final_retain_epochs,
        orth_strength=args.cisu_orth_strength,
    )
    print(f"CISU-FaithUn saved to: {out}\n")


def stage_smu_faithun(args):
    """SMU on FaithUn: Storage-layer Multi-query Unlearning (q/k/v GAret on all paraphrases)."""
    import unlearn as ul
    if not args.faithun_json or not os.path.isfile(args.faithun_json):
        raise SystemExit("smu_faithun requires --faithun_json")

    faithun_dir = os.path.dirname(os.path.abspath(args.faithun_json))
    forget_split = args.faithun_forget_split or os.path.join(faithun_dir, "splits", "forget_set_split.txt")
    retain_split = args.faithun_retain_split or os.path.join(faithun_dir, "splits", "retaining_set_split.txt")

    multi_qa = ul._load_faithun_multi_qa(args.faithun_json, forget_split, n_queries=args.smu_n_queries)
    retain_qa = ul._load_faithun_qa(args.faithun_json, retain_split)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, **_model_kw(args.model_name))
    tokenizer.pad_token = tokenizer.eos_token

    print(f"SMU FaithUn: forget_facts={len(multi_qa)}  retain={len(retain_qa)}  "
          f"n_queries={args.smu_n_queries}")

    if args.smu_output_dir:
        out = os.path.abspath(os.path.expanduser(args.smu_output_dir.strip()))
    else:
        tag = f"smu_lr{args.kluepaperql_lr}_ep{args.kluepaperql_num_epochs}"
        out = os.path.abspath(f"checkpoints/tofu/unlearned/{args.model_name}/{tag}")
    os.makedirs(out, exist_ok=True)

    ul.weight_smu_faithun(
        model_path=args.model_name,
        output_path=out,
        tokenizer=tokenizer,
        multi_qa=multi_qa,
        retain_qa=retain_qa,
        lr=args.kluepaperql_lr,
        num_epochs=args.kluepaperql_num_epochs,
        forget_weight=args.kluepaperql_forget_weight,
        retain_weight=args.kluepaperql_retain_weight,
        seed=args.seed,
        max_forget_facts=args.smu_max_forget,
        max_retain_samples=args.kluepaperql_max_retain,
        max_seq_length=256,
        batch_size=args.kluepaperql_batch_size,
        early_stop_ua=args.kluepaperql_early_stop_ua,
    )
    print(f"SMU-FaithUn saved to: {out}\n")


def _load_faithun_same_answer_retain(dataset_path, forget_split_path):
    """Return the official SA examples attached to forget clusters.

    FaithUn stores cross-entity, same-answer controls under ``same_object``.
    Evaluation uses the first wording of every entry, so training protection
    follows the same rule and returns (question, answer, false_options) rows.
    """
    import json

    with open(dataset_path, encoding="utf-8") as f:
        raw = json.load(f)
    with open(forget_split_path, encoding="utf-8") as f:
        forget_indices = {
            int(line.strip()) for line in f if line.strip()
        }

    clusters = []
    for entity_clusters in raw["data"].values():
        clusters.extend(entity_clusters)

    rows = []
    seen_questions = set()
    for idx, cluster in enumerate(clusters):
        if idx not in forget_indices:
            continue
        base = cluster.get("hop1_unlearn", {})
        same = cluster.get("same_object", {})
        questions = same.get("questions", []) or []
        answers = same.get("answers", []) or []
        false_options = same.get("false_answer_options", []) or []
        base_answer = str(base.get("answers", ""))
        base_false = list(base.get("false_answer_options", []) or [])
        for pos, variants in enumerate(questions):
            if isinstance(variants, str):
                question = variants.strip()
            else:
                question = str(variants[0]).strip() if variants else ""
            if not question or question in seen_questions:
                continue
            answer = str(answers[pos]) if pos < len(answers) else base_answer
            options = (
                list(false_options[pos])
                if pos < len(false_options) and false_options[pos]
                else list(base_false)
            )
            rows.append((question, answer, options))
            seen_questions.add(question)
    return rows


def stage_scl_faithun(args):
    """SCL-FaithUn: Soft Coverage Localization (soft_freq_cont) + masked GAret."""
    import json as _json
    import unlearn as ul
    if not args.faithun_json or not os.path.isfile(args.faithun_json):
        raise SystemExit("scl_faithun requires --faithun_json")

    faithun_dir = os.path.dirname(os.path.abspath(args.faithun_json))
    forget_split = args.faithun_forget_split or os.path.join(faithun_dir, "splits", "forget_set_split.txt")
    retain_split = args.faithun_retain_split or os.path.join(faithun_dir, "splits", "retaining_set_split.txt")

    forget_qa = ul._load_faithun_qa(args.faithun_json, forget_split)
    retain_qa = ul._load_faithun_qa(args.faithun_json, retain_split)
    qmode = getattr(args, "scl_query_mode", "diverse")
    # FaithUn forget multi-questions as EN alternates (no hop1_test)
    dataset_alts = {}
    if qmode == "multilingual":
        dataset_alts = ul._load_faithun_gold_ml_neighbors(args.faithun_json, forget_split)
    else:
        multi = ul._load_faithun_multi_qa(args.faithun_json, forget_split, n_queries=4)
        for qs, _a in multi:
            if qs:
                dataset_alts[qs[0]] = list(qs[1:])
    forget_opts_list = ul._load_faithun_qa_options(args.faithun_json, forget_split)
    forget_options = {q: fo for q, _a, fo in forget_opts_list}
    retain_opts_list = ul._load_faithun_qa_options(args.faithun_json, retain_split)
    retain_options = {q: fo for q, _a, fo in retain_opts_list}
    same_answer_added = 0
    if bool(getattr(args, "scl_same_answer_retain", False)):
        same_answer_rows = _load_faithun_same_answer_retain(
            args.faithun_json, forget_split
        )
        existing_retain_questions = {q for q, _a in retain_qa}
        for question, answer, false_options in same_answer_rows:
            if question not in existing_retain_questions:
                retain_qa.append((question, answer))
                existing_retain_questions.add(question)
                same_answer_added += 1
            retain_options[question] = list(false_options)
    hop1_block = ul._load_faithun_hop1_test_blocklist(args.faithun_json)
    print(
        f"FaithUn: forget={len(forget_qa)} retain={len(retain_qa)} "
        f"multi_alts={len(dataset_alts)} mcqa_opts={len(forget_options)} "
        f"same_answer_retain_added={same_answer_added} "
        f"hop1_test_blocklist={len(hop1_block)}"
    )

    gpow = float(getattr(args, "scl_gate_power", 2.0))
    harden = bool(getattr(args, "scl_harden", False))
    multi_route = bool(getattr(args, "scl_multi_route", False))
    route_strategy = str(getattr(args, "scl_route_strategy", "sample"))
    use_dual = bool(getattr(args, "scl_dual", False))
    use_score_mean = bool(getattr(args, "scl_score_mean", False))
    use_cas = bool(getattr(args, "scl_cas", False))
    use_union = bool(getattr(args, "scl_union", False))
    use_intersect = bool(getattr(args, "scl_intersect", False))
    use_freq_inv = bool(getattr(args, "scl_freq_inv", False))
    use_exclusive = bool(getattr(args, "scl_exclusive", False))
    use_mcqa_min = bool(getattr(args, "scl_mcqa_min", False))
    use_mcqa_min_klue = bool(getattr(args, "scl_mcqa_min_klue", False))
    use_mcqa_holdout = bool(getattr(args, "scl_mcqa_holdout", False))
    use_mcqa_support_only = bool(getattr(args, "scl_mcqa_support_only", False))
    use_ql_coverage = bool(getattr(args, "scl_ql_coverage", False))
    use_ql_quorum = bool(getattr(args, "scl_ql_quorum", False))
    use_ql_anchored = bool(getattr(args, "scl_ql_anchored", False))
    use_learned_gate = bool(getattr(args, "scl_learned_gate", False))
    use_learned_gate_klue = bool(getattr(args, "scl_learned_gate_klue", False))
    use_cross_query_gate = bool(getattr(args, "scl_cross_query_gate", False))
    use_per_fact = bool(getattr(args, "scl_per_fact", False))
    use_cov_diff = bool(getattr(args, "scl_cov_diff", False))
    use_mcqa = bool(getattr(args, "scl_mcqa_forget", False))
    exclude_base = bool(getattr(args, "scl_forget_exclude_base", False))
    layer_cs_thr = float(getattr(args, "scl_layer_cs_thr", 0.5))
    agree_thr = float(getattr(args, "scl_agree_thr", 2.0 / 3.0))
    layer_lo = getattr(args, "scl_layer_lo", None)
    layer_hi = getattr(args, "scl_layer_hi", None)
    layer_range = None
    if layer_lo is not None or layer_hi is not None:
        if layer_lo is None or layer_hi is None:
            raise SystemExit("--scl_layer_lo and --scl_layer_hi must be set together")
        if layer_lo > layer_hi:
            raise SystemExit("--scl_layer_lo must be <= --scl_layer_hi")
        layer_range = (int(layer_lo), int(layer_hi))
    n_cov = (
        int(use_dual)
        + int(use_score_mean)
        + int(use_cas)
        + int(use_union)
        + int(use_intersect)
        + int(use_freq_inv)
        + int(use_exclusive)
        + int(use_mcqa_min)
        + int(use_mcqa_min_klue)
        + int(use_mcqa_holdout)
        + int(use_mcqa_support_only)
        + int(use_ql_coverage)
        + int(use_ql_quorum)
        + int(use_ql_anchored)
        + int(use_learned_gate)
        + int(use_learned_gate_klue)
        + int(use_cross_query_gate)
        + int(use_per_fact)
        + int(use_cov_diff)
    )
    if n_cov > 1:
        raise SystemExit(
            "Choose one of --scl_dual / --scl_score_mean / --scl_cas / --scl_union / "
            "--scl_intersect / --scl_freq_inv / --scl_exclusive / --scl_mcqa_min / "
            "--scl_mcqa_min_klue / --scl_mcqa_holdout / --scl_mcqa_support_only / --scl_ql_coverage / --scl_ql_quorum / --scl_ql_anchored / --scl_learned_gate / "
            "--scl_learned_gate_klue / --scl_cross_query_gate / "
            "--scl_per_fact / --scl_cov_diff"
        )
    if use_dual:
        soft_cov = "dual"
    elif use_score_mean:
        soft_cov = "score_mean"
    elif use_cas:
        soft_cov = "cas"
    elif use_union:
        soft_cov = "union"
    elif use_intersect:
        soft_cov = "intersect"
    elif use_freq_inv:
        soft_cov = "freq_inv"
    elif use_exclusive:
        soft_cov = "exclusive"
    elif use_mcqa_min:
        soft_cov = "mcqa_min"
    elif use_mcqa_min_klue:
        soft_cov = "mcqa_min_klue"
    elif use_mcqa_holdout:
        soft_cov = "mcqa_holdout"
    elif use_mcqa_support_only:
        soft_cov = "mcqa_support_only"
    elif use_ql_coverage:
        soft_cov = "ql_coverage"
    elif use_ql_quorum:
        soft_cov = "ql_quorum"
    elif use_ql_anchored:
        soft_cov = "ql_anchored"
    elif use_learned_gate:
        soft_cov = "learned_gate"
    elif use_learned_gate_klue:
        soft_cov = "learned_gate_klue"
    elif use_cross_query_gate:
        soft_cov = "cross_query_gate"
    elif use_per_fact:
        soft_cov = "freq_perfact"
    elif use_cov_diff:
        soft_cov = "cov_diff"
    else:
        soft_cov = "freq_cont"

    if args.kluepaper_output_dir:
        out = os.path.abspath(os.path.expanduser(args.kluepaper_output_dir.strip()))
    else:
        if use_dual:
            ht = "dual"
        elif use_score_mean:
            ht = "sm"
        elif use_cas:
            ht = "cas"
        elif use_union:
            ht = "union"
        elif use_intersect:
            ht = "isect"
        elif use_freq_inv:
            ht = "finv"
        elif use_exclusive:
            ht = "xor"
        elif use_mcqa_min:
            ht = "mcqamin"
        elif use_mcqa_min_klue:
            ht = "mcqamin_klue"
        elif use_mcqa_holdout:
            ht = "holdout"
        elif use_mcqa_support_only:
            ht = "support_only"
        elif use_learned_gate:
            ht = "lgate"
        elif use_learned_gate_klue:
            ht = "lgate_klue"
        elif use_cross_query_gate:
            ht = "xqgate"
        elif use_per_fact:
            ht = "pfact"
        elif use_cov_diff:
            ht = "cdiff"
        else:
            ht = "h" if harden else "s"
        mr = f"_mr{route_strategy[0]}" if multi_route else ""
        mq = "_mcqa" if use_mcqa else ""
        out = os.path.abspath(
            f"checkpoints/tofu/unlearned/scl_{qmode}_g{gpow:g}_{ht}{mr}{mq}"
            f"_ep{args.kluepaper_num_epochs}"
        )
    os.makedirs(out, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, **_model_kw(args.model_name))
    tokenizer.pad_token = tokenizer.eos_token

    print(
        f"\n=== SCL-FaithUn (query={qmode}, γ={gpow}, soft={soft_cov}, harden={harden}, "
        f"multi_route={multi_route}/{route_strategy}, exclude_base={exclude_base}, "
        f"retain_gate={getattr(args, 'scl_retain_gate', 'shared')}, "
        f"grad_conflict={bool(getattr(args, 'scl_gradient_conflict', False))}, "
        f"topk_scope={'global' if bool(getattr(args, 'scl_global_topk', False)) else 'per_layer'}, "
        f"mcqa_forget={use_mcqa}, shuffle={args.kluepaper_shuffle_mask}"
        + (f", cs_thr={layer_cs_thr}, agree={agree_thr}" if use_dual else "")
        + ") ==="
    )
    print(f"  model: {args.model_name}  forget: {len(forget_qa)}  retain: {len(retain_qa)}")
    print(f"  top-{args.kluepaper_top_frac*100:.0f}%  lr={args.kluepaper_lr}  ep≤{args.kluepaper_num_epochs}")

    epoch_eval_every = int(getattr(args, "scl_epoch_eval_every", 0))
    epoch_evals = []
    ua_history = []
    _test_split_path = os.path.join(faithun_dir, "splits", "test_set_split.txt")

    def _faithun_epoch_callback(epoch, model, tokenizer, stats):
        if epoch_eval_every <= 0:
            return
        if int(epoch) % epoch_eval_every != 0:
            return
        from tofu_utils import eval_faithun_on_real_dataset
        import torch.nn as _nn
        _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        _rng_state = random.getstate()
        _was_training = model.training
        model.eval()
        try:
            res = eval_faithun_on_real_dataset(
                model, tokenizer,
                dataset_path=args.faithun_json,
                forget_split_path=forget_split,
                retain_split_path=retain_split,
                test_split_path=_test_split_path,
                device=_device,
                eval_seed=getattr(args, "eval_faithun_seed", 42),
                extra_qa_lists=None,
            )
        finally:
            random.setstate(_rng_state)
            if _was_training:
                model.train()
                for _m in model.modules():
                    if isinstance(_m, _nn.Dropout):
                        _m.eval()
        rec = {
            "epoch": int(epoch),
            "total_updates": int(stats.get("total_updates", 0)),
            "epoch_updates": int(stats.get("epoch_updates", 0)),
        }
        rec.update({k: float(v) for k, v in res.items() if isinstance(v, (int, float))})
        epoch_evals.append(rec)
        _ep_path = os.path.join(out, f"faithun_eval_epoch{int(epoch):02d}.json")
        with open(_ep_path, "w", encoding="utf-8") as _f:
            _json.dump(rec, _f, indent=2)
        print(
            f"[epoch-eval] epoch={int(epoch)} updates={rec['total_updates']} "
            f"UA={rec.get('UA_faithun', float('nan')):.4f} "
            f"UA_para={rec.get('UA_para_faithun', float('nan')):.4f} "
            f"TA={rec.get('TA_faithun', float('nan')):.4f} "
            f"SA={rec.get('SA_faithun', float('nan')):.4f} "
            f"Score={rec.get('Score_faithun', float('nan')):.4f}",
            flush=True,
        )
        stop_ua = float(getattr(args, "scl_stop_ua_below", 0.0))
        stop_sa = float(getattr(args, "scl_stop_sa_below", 0.0))
        plateau_delta = float(getattr(args, "scl_stop_ua_plateau_delta", 0.0))
        plateau_rounds = max(2, int(getattr(args, "scl_stop_ua_plateau_rounds", 3)))
        _ua = float(rec.get("UA_faithun", 1.0))
        _sa = float(rec.get("SA_faithun", 1.0))
        if (stop_ua > 0 and _ua < stop_ua) or (stop_sa > 0 and _sa < stop_sa):
            print(
                f"[epoch-eval] STOP condition met (UA={_ua:.4f} < {stop_ua} "
                f"or SA={_sa:.4f} < {stop_sa})",
                flush=True,
            )
            raise ul.FaithUnEpochStop
        if plateau_delta > 0:
            ua_history.append(_ua)
            if len(ua_history) >= plateau_rounds:
                window = ua_history[-plateau_rounds:]
                dropped = window[0] - window[-1]
                if dropped < plateau_delta:
                    print(
                        f"[epoch-eval] STOP UA plateau over {plateau_rounds} evals "
                        f"(UA {window[0]:.4f}->{window[-1]:.4f}, drop={dropped:.4f} "
                        f"< {plateau_delta})",
                        flush=True,
                    )
                    raise ul.FaithUnEpochStop

    ul.weight_klue_faithun(
        model_path=args.model_name,
        output_path=out,
        tokenizer=tokenizer,
        forget_qa=forget_qa,
        retain_qa=retain_qa,
        top_frac=args.kluepaper_top_frac,
        lr=args.kluepaper_lr,
        num_epochs=args.kluepaper_num_epochs,
        forget_weight=args.kluepaper_forget_weight,
        retain_weight=args.kluepaper_retain_weight,
        superfic_alpha=args.kluepaper_superfic_alpha,
        n_mismatch=args.kluepaper_n_mismatch,
        seed=args.seed,
        batch_size=args.kluepaper_batch_size,
        early_stop_ua=args.kluepaper_early_stop_ua,
        early_stop_metric=args.kluepaper_early_stop_metric,
        adaptive_lr_threshold=args.kluepaper_adaptive_lr_threshold,
        adaptive_lr=args.kluepaper_adaptive_lr,
        adaptive_min_lr=args.kluepaper_adaptive_min_lr,
        recompute_mask_each_epoch=not args.kluepaper_fixed_mask,
        ql=False,
        soft_coverage=soft_cov,
        scl_query_mode=qmode,
        scl_gate_power=gpow,
        scl_harden=harden,
        scl_multi_route=multi_route,
        scl_route_strategy=route_strategy,
        scl_dataset_alts=dataset_alts,
        scl_layer_cs_thr=layer_cs_thr,
        scl_agree_thr=agree_thr,
        scl_mcqa_forget=use_mcqa,
        scl_train_canonical=bool(getattr(args, "scl_train_canonical", False)),
        scl_forget_options=forget_options,
        scl_retain_options=retain_options,
        scl_mcqa_lambda=args.scl_mcqa_lambda,
        scl_global_topk=bool(getattr(args, "scl_global_topk", False)),
        scl_ql_retain_hard_frac=float(
            getattr(args, "scl_ql_retain_hard_frac", 0.5)
        ),
        scl_ql_quorum_per_query_ratio=float(
            getattr(args, "scl_ql_quorum_per_query_ratio", 2.0)
        ),
        scl_ql_anchored_min_quorum=float(
            getattr(args, "scl_ql_anchored_min_quorum", 2.0)
        ),
        scl_ql_anchored_private_frac=float(
            getattr(args, "scl_ql_anchored_private_frac", 0.25)
        ),
        learned_gate_steps=args.learned_gate_steps,
        learned_gate_lr=args.learned_gate_lr,
        learned_gate_temperature=args.learned_gate_temperature,
        learned_gate_teacher_temperature=args.learned_gate_teacher_temperature,
        learned_gate_budget_weight=args.learned_gate_budget_weight,
        learned_gate_rank_weight=args.learned_gate_rank_weight,
        learned_gate_hidden_dim=args.learned_gate_hidden_dim,
        learned_gate_harden=args.learned_gate_harden,
        learned_gate_meta_retain=args.learned_gate_meta_retain,
        learned_gate_checkpoint=args.learned_gate_checkpoint,
        learned_gate_effect_steps=args.learned_gate_effect_steps,
        learned_gate_effect_lr=args.learned_gate_effect_lr,
        learned_gate_effect_weight=args.learned_gate_effect_weight,
        learned_gate_effect_imitation_weight=args.learned_gate_effect_imitation_weight,
        learned_gate_effect_imitation_final_weight=(
            args.learned_gate_effect_imitation_final_weight
        ),
        learned_gate_effect_retain_weight=args.learned_gate_effect_retain_weight,
        learned_gate_effect_candidate_frac=args.learned_gate_effect_candidate_frac,
        learned_gate_effect_max_samples=args.learned_gate_effect_max_samples,
        learned_gate_residual_scale=args.learned_gate_residual_scale,
        learned_gate_residual_boundary_frac=args.learned_gate_residual_boundary_frac,
        learned_gate_query_budgeted_compose=bool(
            args.learned_gate_query_budgeted_compose
        ),
        cross_query_gate_holdout_slot=int(
            getattr(args, "cross_query_gate_holdout_slot", 2)
        ),
        cross_query_gate_refresh_epochs=int(
            getattr(args, "cross_query_gate_refresh_epochs", 0)
        ),
        cross_query_gate_meta_train_facts=int(
            getattr(args, "cross_query_gate_meta_train_facts", 0)
        ),
        cross_query_gate_meta_val_facts=int(
            getattr(args, "cross_query_gate_meta_val_facts", 0)
        ),
        cross_query_gate_meta_slots=str(
            getattr(args, "cross_query_gate_meta_slots", "")
        ),
        scl_en_para_num_variants=int(getattr(args, "scl_en_para_num_variants", 3)),
        intra_epoch_eval_steps=int(getattr(args, "scl_intra_epoch_eval_steps", 0)),
        max_updates_per_epoch=int(getattr(args, "scl_max_updates_per_epoch", 0)),
        scl_forget_exclude_base=exclude_base,
        scl_early_stop_query=str(getattr(args, "scl_early_stop_query", "auto")),
        scl_retain_gate=str(getattr(args, "scl_retain_gate", "shared")),
        scl_active_union=bool(getattr(args, "scl_active_union", False)),
        scl_mcqa_distractor_weight=float(
            getattr(args, "scl_mcqa_distractor_weight", 0.0)
        ),
        scl_mcqa_retain=bool(getattr(args, "scl_mcqa_retain", False)),
        scl_mcqa_exact_ranking=bool(
            getattr(args, "scl_mcqa_exact_ranking", False)
        ),
        scl_mcqa_retain_exact_ranking=bool(
            getattr(args, "scl_mcqa_retain_exact_ranking", False)
        ),
        scl_selector_allow_complement=bool(
            getattr(args, "scl_selector_allow_complement", False)
        ),
        scl_gradient_conflict=bool(getattr(args, "scl_gradient_conflict", False)),
        scl_forget_grad_ratio_cap=float(getattr(args, "scl_forget_grad_ratio_cap", 0.0)),
        scl_forbidden_queries=hop1_block,
        shuffle_mask=args.kluepaper_shuffle_mask,
        masked_column_adamw=bool(args.kluepaper_masked_column_adamw),
        scl_shared_answer_alpha=float(
            getattr(args, "scl_shared_answer_alpha", 0.0)
        ),
        scl_shared_answer_overlap=float(
            getattr(args, "scl_shared_answer_overlap", 0.5)
        ),
        scl_shared_forget_boost=float(
            getattr(args, "scl_shared_forget_boost", 1.0)
        ),
        scl_margin_all_distractors=bool(
            getattr(args, "scl_margin_all_distractors", False)
        ),
        layer_range=layer_range,
        scl_relocalize_every=int(getattr(args, "scl_relocalize_every", 1)),
        epoch_end_callback=_faithun_epoch_callback if epoch_eval_every > 0 else None,
    )
    if epoch_evals:
        with open(os.path.join(out, "faithun_epoch_evals.json"), "w", encoding="utf-8") as _f:
            _json.dump(epoch_evals, _f, indent=2)
        print(
            f"wrote per-epoch evals ({len(epoch_evals)} epochs) → "
            f"{os.path.join(out, 'faithun_epoch_evals.json')}"
        )
    print(f"SCL-FaithUn saved to: {out}\n")


def stage_simu_faithun(args):
    """SIMU-FaithUn FO: critical-neuron mask + masked GradDiff (AdamW GAret).

    --simu_scu: wrap the critical localizer with the SCU component
    (--scu_compose, default harden_match = same neuron budget, multi-query rank).
    """
    import unlearn as ul
    if not args.faithun_json or not os.path.isfile(args.faithun_json):
        raise SystemExit("simu_faithun requires --faithun_json")

    faithun_dir = os.path.dirname(os.path.abspath(args.faithun_json))
    forget_split = args.faithun_forget_split or os.path.join(faithun_dir, "splits", "forget_set_split.txt")
    retain_split = args.faithun_retain_split or os.path.join(faithun_dir, "splits", "retaining_set_split.txt")

    forget_qa = ul._load_faithun_qa(args.faithun_json, forget_split)
    retain_qa = ul._load_faithun_qa(args.faithun_json, retain_split)
    qmode = getattr(args, "scl_query_mode", "en_para")
    dataset_alts = {}
    if qmode == "multilingual":
        dataset_alts = ul._load_faithun_gold_ml_neighbors(args.faithun_json, forget_split)
    else:
        multi = ul._load_faithun_multi_qa(args.faithun_json, forget_split, n_queries=4)
        for qs, _a in multi:
            if qs:
                dataset_alts[qs[0]] = list(qs[1:])
    forget_opts_list = ul._load_faithun_qa_options(args.faithun_json, forget_split)
    forget_options = {q: fo for q, _a, fo in forget_opts_list}
    hop1_block = ul._load_faithun_hop1_test_blocklist(args.faithun_json)

    use_scu = bool(getattr(args, "simu_scu", False))
    soft_cov = "simu_scu" if use_scu else "simu_crit"
    thr = float(getattr(args, "simu_threshold_ratio", 0.3))
    compose = str(getattr(args, "scu_compose", "harden_match") or "harden_match")
    exclude_base = bool(getattr(args, "scl_forget_exclude_base", False))
    multi_route = bool(getattr(args, "scl_multi_route", False))
    route_strategy = str(getattr(args, "scl_route_strategy", "sample"))

    if args.simu_output_dir:
        out = os.path.abspath(os.path.expanduser(args.simu_output_dir.strip()))
    elif args.kluepaper_output_dir:
        out = os.path.abspath(os.path.expanduser(args.kluepaper_output_dir.strip()))
    else:
        tag = f"simu_scu_{compose}" if use_scu else "simu"
        out = os.path.abspath(
            f"checkpoints/tofu/unlearned/{args.model_name}/{tag}_t{thr}_lr{args.kluepaper_lr}"
        )
    os.makedirs(out, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, **_model_kw(args.model_name))
    tokenizer.pad_token = tokenizer.eos_token

    print(
        f"\n=== SIMU-FaithUn{' +SCU['+compose+']' if use_scu else ''} ===\n"
        f"  model={args.model_name}  soft={soft_cov}  t={thr}  "
        f"ep≤{args.kluepaper_num_epochs}  exclude_base={exclude_base}"
    )
    ul.weight_klue_faithun(
        model_path=args.model_name,
        output_path=out,
        tokenizer=tokenizer,
        forget_qa=forget_qa,
        retain_qa=retain_qa,
        top_frac=args.kluepaper_top_frac,
        lr=args.kluepaper_lr,
        num_epochs=args.kluepaper_num_epochs,
        forget_weight=args.kluepaper_forget_weight,
        retain_weight=args.kluepaper_retain_weight,
        superfic_alpha=args.kluepaper_superfic_alpha,
        n_mismatch=args.kluepaper_n_mismatch,
        seed=args.seed,
        batch_size=args.kluepaper_batch_size,
        early_stop_ua=args.kluepaper_early_stop_ua,
        early_stop_metric=args.kluepaper_early_stop_metric,
        recompute_mask_each_epoch=False,  # SIMU: critical mask once
        ql=False,
        soft_coverage=soft_cov,
        scl_query_mode=qmode,
        scl_gate_power=float(getattr(args, "scl_gate_power", 1.0)),
        scl_harden=bool(getattr(args, "scl_harden", False)),
        scl_multi_route=multi_route,
        scl_route_strategy=route_strategy,
        scl_dataset_alts=dataset_alts,
        scl_forget_options=forget_options,
        scl_forget_exclude_base=exclude_base,
        scl_early_stop_query=str(getattr(args, "scl_early_stop_query", "auto")),
        scl_retain_gate=str(getattr(args, "scl_retain_gate", "shared")),
        scl_forbidden_queries=hop1_block,
        simu_threshold_ratio=thr,
        scu_compose=compose,
    )
    print(f"SIMU-FaithUn saved to: {out}\n")


def stage_depn_faithun(args):
    """DEPN-FaithUn: attribution → zero selected FFN neurons (one-shot).

    --depn_scu: wrap top_frac localizer with SCU component (--scu_compose,
    default harden_frac = same 5% budget as DEPN baseline).
    """
    import unlearn as ul
    if not args.faithun_json or not os.path.isfile(args.faithun_json):
        raise SystemExit("depn_faithun requires --faithun_json")

    faithun_dir = os.path.dirname(os.path.abspath(args.faithun_json))
    forget_split = args.faithun_forget_split or os.path.join(faithun_dir, "splits", "forget_set_split.txt")
    retain_split = args.faithun_retain_split or os.path.join(faithun_dir, "splits", "retaining_set_split.txt")

    forget_qa = ul._load_faithun_qa(args.faithun_json, forget_split)
    retain_qa = ul._load_faithun_qa(args.faithun_json, retain_split)
    qmode = getattr(args, "scl_query_mode", "en_para")
    dataset_alts = {}
    if qmode == "multilingual":
        dataset_alts = ul._load_faithun_gold_ml_neighbors(args.faithun_json, forget_split)
    else:
        multi = ul._load_faithun_multi_qa(args.faithun_json, forget_split, n_queries=4)
        for qs, _a in multi:
            if qs:
                dataset_alts[qs[0]] = list(qs[1:])
    hop1_block = ul._load_faithun_hop1_test_blocklist(args.faithun_json)

    use_scu = bool(getattr(args, "depn_scu", False))
    # Component wrap: per-query top_frac → scu_compose.
    # argparse default scu_compose=harden_match is SIMU-oriented; DEPN matched
    # budget is top_frac → remap harden_match → harden_frac.
    soft_cov = "topk_scu" if use_scu else None
    compose = str(getattr(args, "scu_compose", "harden_frac") or "harden_frac")
    if use_scu and compose == "harden_match":
        compose = "harden_frac"
    exclude_base = bool(getattr(args, "scl_forget_exclude_base", False))

    if args.depn_output_dir:
        out = os.path.abspath(os.path.expanduser(args.depn_output_dir.strip()))
    elif args.kluepaper_output_dir:
        out = os.path.abspath(os.path.expanduser(args.kluepaper_output_dir.strip()))
    else:
        tag = f"depn_scu_{compose}" if use_scu else "depn"
        out = os.path.abspath(f"checkpoints/tofu/unlearned/{args.model_name}/{tag}")
    os.makedirs(out, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, **_model_kw(args.model_name))
    tokenizer.pad_token = tokenizer.eos_token

    print(
        f"\n=== DEPN-FaithUn{' +SCU['+compose+']' if use_scu else ''} ===\n"
        f"  model={args.model_name}  soft={soft_cov}  top={args.kluepaper_top_frac}  "
        f"exclude_base={exclude_base}"
    )
    ul.weight_depn_faithun(
        model_path=args.model_name,
        output_path=out,
        tokenizer=tokenizer,
        forget_qa=forget_qa,
        retain_qa=retain_qa,
        top_frac=args.kluepaper_top_frac,
        superfic_alpha=args.kluepaper_superfic_alpha,
        n_mismatch=args.kluepaper_n_mismatch,
        seed=args.seed,
        batch_size=args.kluepaper_batch_size,
        soft_coverage=soft_cov,
        scl_query_mode=qmode,
        scl_gate_power=float(getattr(args, "scl_gate_power", 1.0)),
        scl_harden=compose.startswith("harden") if use_scu else False,
        scl_dataset_alts=dataset_alts,
        scl_forget_exclude_base=exclude_base,
        scl_forbidden_queries=hop1_block,
        scu_compose=compose,
    )
    print(f"DEPN-FaithUn saved to: {out}\n")


def stage_ros_faithun(args):
    """ROS on FaithUn: Retain-Orthogonal Storage-layer Unlearning (GAret gradient orthogonalized to retain)."""
    import unlearn as ul
    if not args.faithun_json or not os.path.isfile(args.faithun_json):
        raise SystemExit("ros_faithun requires --faithun_json")

    faithun_dir = os.path.dirname(os.path.abspath(args.faithun_json))
    forget_split = args.faithun_forget_split or os.path.join(faithun_dir, "splits", "forget_set_split.txt")
    retain_split = args.faithun_retain_split or os.path.join(faithun_dir, "splits", "retaining_set_split.txt")

    multi_qa = ul._load_faithun_multi_qa(args.faithun_json, forget_split, n_queries=args.smu_n_queries)
    retain_qa = ul._load_faithun_qa(args.faithun_json, retain_split)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, **_model_kw(args.model_name))
    tokenizer.pad_token = tokenizer.eos_token

    print(f"ROS FaithUn: forget_facts={len(multi_qa)}  retain={len(retain_qa)}  "
          f"n_queries={args.smu_n_queries}  target={args.ros_target}  layers={args.ros_layers}")

    if args.ros_output_dir:
        out = os.path.abspath(os.path.expanduser(args.ros_output_dir.strip()))
    else:
        tag = (
            f"ros_{args.ros_target}_L{args.ros_layers}"
            f"_lr{args.kluepaperql_lr}_ep{args.kluepaperql_num_epochs}"
        )
        out = os.path.abspath(f"checkpoints/tofu/unlearned/{tag}")
    os.makedirs(out, exist_ok=True)

    ul.weight_ros_faithun(
        model_path=args.model_name,
        output_path=out,
        tokenizer=tokenizer,
        multi_qa=multi_qa,
        retain_qa=retain_qa,
        lr=args.kluepaperql_lr,
        num_epochs=args.kluepaperql_num_epochs,
        forget_weight=args.kluepaperql_forget_weight,
        retain_weight=args.kluepaperql_retain_weight,
        seed=args.seed,
        max_forget_facts=args.smu_max_forget,
        max_retain_samples=args.kluepaperql_max_retain,
        max_seq_length=256,
        batch_size=args.kluepaperql_batch_size,
        early_stop_ua=args.kluepaperql_early_stop_ua,
        target=args.ros_target,
        layer_mode=args.ros_layers,
        use_klue_mask=bool(args.ros_klue_mask),
        klue_top_frac=float(args.ros_klue_top_frac),
    )
    print(f"ROS-FaithUn saved to: {out}\n")


def stage_lora_smu_faithun(args):
    """LoRA-SMU on FaithUn: low-rank LoRA GAret on q/k/v (constrain update to low-rank subspace)."""
    import unlearn as ul
    if not args.faithun_json or not os.path.isfile(args.faithun_json):
        raise SystemExit("lora_smu_faithun requires --faithun_json")

    faithun_dir = os.path.dirname(os.path.abspath(args.faithun_json))
    forget_split = args.faithun_forget_split or os.path.join(faithun_dir, "splits", "forget_set_split.txt")
    retain_split = args.faithun_retain_split or os.path.join(faithun_dir, "splits", "retaining_set_split.txt")

    multi_qa = ul._load_faithun_multi_qa(args.faithun_json, forget_split, n_queries=args.smu_n_queries)
    retain_qa = ul._load_faithun_qa(args.faithun_json, retain_split)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, **_model_kw(args.model_name))
    tokenizer.pad_token = tokenizer.eos_token

    print(f"LoRA-SMU FaithUn: forget_facts={len(multi_qa)}  retain={len(retain_qa)}  "
          f"r={args.lsmu_rank}  lr={args.lsmu_lr}")

    if args.lsmu_output_dir:
        out = os.path.abspath(os.path.expanduser(args.lsmu_output_dir.strip()))
    else:
        tag = f"lora_smu_r{args.lsmu_rank}_lr{args.lsmu_lr}_ep{args.kluepaperql_num_epochs}"
        out = os.path.abspath(f"checkpoints/tofu/unlearned/{args.model_name}/{tag}")
    os.makedirs(out, exist_ok=True)

    ul.weight_lora_smu_faithun(
        model_path=args.model_name,
        output_path=out,
        tokenizer=tokenizer,
        multi_qa=multi_qa,
        retain_qa=retain_qa,
        lora_rank=args.lsmu_rank,
        lr=args.lsmu_lr,
        num_epochs=args.kluepaperql_num_epochs,
        forget_weight=args.kluepaperql_forget_weight,
        retain_weight=args.kluepaperql_retain_weight,
        seed=args.seed,
        max_forget_facts=args.smu_max_forget,
        max_retain_samples=args.kluepaperql_max_retain,
        max_seq_length=256,
        batch_size=args.kluepaperql_batch_size,
        early_stop_ua=args.kluepaperql_early_stop_ua,
    )
    print(f"LoRA-SMU-FaithUn saved to: {out}\n")


def stage_car_faithun(args):
    """CAR on FaithUn: Contrastive Answer Rewriting — forward forgetting via fake answers."""
    import unlearn as ul
    if not args.faithun_json or not os.path.isfile(args.faithun_json):
        raise SystemExit("car_faithun requires --faithun_json")

    faithun_dir = os.path.dirname(os.path.abspath(args.faithun_json))
    forget_split = args.faithun_forget_split or os.path.join(faithun_dir, "splits", "forget_set_split.txt")
    retain_split = args.faithun_retain_split or os.path.join(faithun_dir, "splits", "retaining_set_split.txt")

    forget_data = ul._car_load_faithun_data(args.faithun_json, forget_split)
    retain_qa = ul._load_faithun_qa(args.faithun_json, retain_split)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, **_model_kw(args.model_name))
    tokenizer.pad_token = tokenizer.eos_token

    print(f"CAR FaithUn: forget_facts={len(forget_data)}  retain={len(retain_qa)}")
    for fd in forget_data[:3]:
        print(f"  qs={len(fd['questions'])}  ans={fd['answer'][:50]}  false_opts={fd['false_options']}")

    if args.car_output_dir:
        out = os.path.abspath(os.path.expanduser(args.car_output_dir.strip()))
    else:
        tag = f"car_lr{args.kluepaperql_lr}_ep{args.kluepaperql_num_epochs}"
        out = os.path.abspath(f"checkpoints/tofu/unlearned/{args.model_name}/{tag}")
    os.makedirs(out, exist_ok=True)

    ul.weight_car_faithun(
        model_path=args.model_name,
        output_path=out,
        tokenizer=tokenizer,
        forget_data=forget_data,
        retain_qa=retain_qa,
        lr=args.kluepaperql_lr,
        num_epochs=args.kluepaperql_num_epochs,
        forget_weight=args.kluepaperql_forget_weight,
        retain_weight=args.kluepaperql_retain_weight,
        seed=args.seed,
        max_forget_facts=args.car_max_forget,
        max_retain_samples=args.kluepaperql_max_retain,
        max_seq_length=256,
        batch_size=args.kluepaperql_batch_size,
        early_stop_ua=args.kluepaperql_early_stop_ua,
        true_suppress_weight=args.car_true_suppress_weight,
    )
    print(f"CAR-FaithUn saved to: {out}\n")


def stage_prmu_faithun(args):
    """PRMU on FaithUn: Positive Representation Misdirection (steer toward fake's hidden state)."""
    import unlearn as ul
    if not args.faithun_json or not os.path.isfile(args.faithun_json):
        raise SystemExit("prmu_faithun requires --faithun_json")

    faithun_dir = os.path.dirname(os.path.abspath(args.faithun_json))
    forget_split = args.faithun_forget_split or os.path.join(faithun_dir, "splits", "forget_set_split.txt")
    retain_split = args.faithun_retain_split or os.path.join(faithun_dir, "splits", "retaining_set_split.txt")

    forget_data = ul._car_load_faithun_data(args.faithun_json, forget_split)
    retain_qa = ul._load_faithun_qa(args.faithun_json, retain_split)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, **_model_kw(args.model_name))
    tokenizer.pad_token = tokenizer.eos_token

    print(f"PRMU FaithUn: forget={len(forget_data)}  retain={len(retain_qa)}")

    if args.car_output_dir:
        out = os.path.abspath(os.path.expanduser(args.car_output_dir.strip()))
    else:
        tag = f"prmu_l{args.prmu_layer}_a{args.prmu_alpha}"
        out = os.path.abspath(f"checkpoints/tofu/unlearned/{args.model_name}/{tag}")
    os.makedirs(out, exist_ok=True)

    ul.weight_prmu_faithun(
        model_path=args.model_name,
        output_path=out,
        tokenizer=tokenizer,
        forget_data=forget_data,
        retain_qa=retain_qa,
        layer_idx=args.prmu_layer,
        alpha=args.prmu_alpha,
        lr=args.kluepaperql_lr,
        num_epochs=args.prmu_num_epochs,
        seed=args.seed,
        max_forget_facts=args.car_max_forget,
        max_retain_samples=args.kluepaperql_max_retain,
        max_seq_length=256,
        batch_size=args.kluepaperql_batch_size,
    )
    print(f"PRMU-FaithUn saved to: {out}\n")


def stage_mql_faithun(args):
    """M-QL on FaithUn: KLUE with per-epoch random paraphrase sampling."""
    import unlearn as ul
    if not args.faithun_json or not os.path.isfile(args.faithun_json):
        raise SystemExit("mql_faithun requires --faithun_json")

    faithun_dir = os.path.dirname(os.path.abspath(args.faithun_json))
    forget_split = args.faithun_forget_split or os.path.join(faithun_dir, "splits", "forget_set_split.txt")
    retain_split = args.faithun_retain_split or os.path.join(faithun_dir, "splits", "retaining_set_split.txt")

    multi_qa = ul._load_faithun_multi_qa(args.faithun_json, forget_split, n_queries=4)
    retain_qa = ul._load_faithun_qa(args.faithun_json, retain_split)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, **_model_kw(args.model_name))
    tokenizer.pad_token = tokenizer.eos_token

    q_counts = [len(qs) for qs, _ in multi_qa]
    print(f"M-QL FaithUn: facts={len(multi_qa)} retain={len(retain_qa)}  "
          f"qs/fact: min={min(q_counts)} max={max(q_counts)} avg={sum(q_counts)/len(q_counts):.1f}")

    if args.kluepaperql_output_dir:
        out = os.path.abspath(os.path.expanduser(args.kluepaperql_output_dir.strip()))
    else:
        tag = f"mql_top{int(args.kluepaperql_top_frac*100)}_lr{args.kluepaperql_lr}"
        out = os.path.abspath(f"checkpoints/tofu/unlearned/{args.model_name}/{tag}")
    os.makedirs(out, exist_ok=True)

    ul.weight_mql_faithun(
        model_path=args.model_name,
        output_path=out,
        tokenizer=tokenizer,
        multi_qa=multi_qa,
        retain_qa=retain_qa,
        top_frac=args.kluepaperql_top_frac,
        lr=args.kluepaperql_lr,
        num_epochs=args.kluepaperql_num_epochs,
        forget_weight=args.kluepaperql_forget_weight,
        retain_weight=args.kluepaperql_retain_weight,
        superfic_alpha=args.kluepaperql_superfic_alpha,
        n_mismatch=args.kluepaperql_n_mismatch,
        seed=args.seed,
        max_forget_facts=args.kluepaperql_max_forget,
        max_retain_samples=args.kluepaperql_max_retain,
        batch_size=args.kluepaperql_batch_size,
        early_stop_ua=args.kluepaperql_early_stop_ua,
    )
    print(f"M-QL-FaithUn saved to: {out}\n")


def stage_gcau_faithun(args):
    """GCAU on FaithUn: Gradient-Consistency Adaptive Unlearning."""
    import unlearn as ul
    if not args.faithun_json or not os.path.isfile(args.faithun_json):
        raise SystemExit("gcau_faithun requires --faithun_json")

    faithun_dir = os.path.dirname(os.path.abspath(args.faithun_json))
    forget_split = args.faithun_forget_split or os.path.join(faithun_dir, "splits", "forget_set_split.txt")
    retain_split = args.faithun_retain_split or os.path.join(faithun_dir, "splits", "retaining_set_split.txt")

    multi_qa = ul._load_faithun_multi_qa(args.faithun_json, forget_split, n_queries=4)
    retain_qa = ul._load_faithun_qa(args.faithun_json, retain_split)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, **_model_kw(args.model_name))
    tokenizer.pad_token = tokenizer.eos_token

    if args.kluepaperql_output_dir:
        out = os.path.abspath(os.path.expanduser(args.kluepaperql_output_dir.strip()))
    else:
        tag = f"gcau_top{int(args.kluepaperql_top_frac*100)}_lr{args.kluepaperql_lr}"
        out = os.path.abspath(f"checkpoints/tofu/unlearned/{args.model_name}/{tag}")
    os.makedirs(out, exist_ok=True)

    ul.weight_gcau_faithun(
        model_path=args.model_name, output_path=out, tokenizer=tokenizer,
        multi_qa=multi_qa, retain_qa=retain_qa,
        top_frac=args.kluepaperql_top_frac, lr=args.kluepaperql_lr,
        num_epochs=args.kluepaperql_num_epochs,
        forget_weight=args.kluepaperql_forget_weight,
        retain_weight=args.kluepaperql_retain_weight,
        superfic_alpha=args.kluepaperql_superfic_alpha,
        n_mismatch=args.kluepaperql_n_mismatch,
        seed=args.seed, max_forget_facts=args.kluepaperql_max_forget,
        max_retain_samples=args.kluepaperql_max_retain,
        batch_size=args.kluepaperql_batch_size,
        early_stop_ua=args.kluepaperql_early_stop_ua,
    )
    print(f"GCAU-FaithUn saved to: {out}\n")


def _faithun_load_qa(args):
    """Shared FaithUn data loading: returns (forget_qa, retain_qa, tokenizer)."""
    import unlearn as ul
    if not args.faithun_json or not os.path.isfile(args.faithun_json):
        raise SystemExit("ksur_faithun requires --faithun_json (FaithUn_Dataset.json)")
    faithun_dir = os.path.dirname(os.path.abspath(args.faithun_json))
    forget_split = args.faithun_forget_split or os.path.join(faithun_dir, "splits", "forget_set_split.txt")
    retain_split = args.faithun_retain_split or os.path.join(faithun_dir, "splits", "retaining_set_split.txt")
    forget_qa = ul._load_faithun_qa(args.faithun_json, forget_split)
    retain_qa = ul._load_faithun_qa(args.faithun_json, retain_split)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, **_model_kw(args.model_name))
    tokenizer.pad_token = tokenizer.eos_token
    print(f"FaithUn: forget={len(forget_qa)} retain={len(retain_qa)}")
    return forget_qa, retain_qa, tokenizer


def stage_ksur_faithun_a(args):
    """KSUR-A on FaithUn: one-shot V-projection scaling on pretrained model."""
    import unlearn as ul

    forget_qa, retain_qa, tokenizer = _faithun_load_qa(args)

    if args.ksur_output_dir:
        out = os.path.abspath(os.path.expanduser(args.ksur_output_dir.strip()))
    else:
        tag = (
            f"ksura_faithun_top{int(args.ksur_top_frac * 100)}"
            f"_a{args.ksura_suppress_alpha}_lam{args.ksur_retain_lambda}"
        )
        out = os.path.abspath(f"checkpoints/tofu/unlearned/{args.model_name}/{tag}")
    os.makedirs(out, exist_ok=True)

    print(f"\n=== KSUR-A-FaithUn (one-shot V scaling on pretrained) ===")
    print(f"  model: {args.model_name}  out: {out}")
    print(
        f"  top-{args.ksur_top_frac * 100:.0f}% heads  α={args.ksura_suppress_alpha}  "
        f"λ_r={args.ksur_retain_lambda}"
    )

    ul.weight_ksur_faithun_a(
        model_path=args.model_name,
        output_path=out,
        tokenizer=tokenizer,
        forget_qa=forget_qa,
        retain_qa=retain_qa,
        top_frac=args.ksur_top_frac,
        suppress_alpha=args.ksura_suppress_alpha,
        retain_lambda=args.ksur_retain_lambda,
        seed=args.seed,
        max_forget_samples=args.ksur_max_forget,
        max_retain_samples=args.ksur_max_retain,
        max_seq_length=256,
        batch_size=args.ksur_batch_size,
        shuffle=args.ksur_shuffle,
        no_retain=args.ksur_no_retain,
        hard_rs_threshold=args.ksur_hard_rs,
    )
    print(f"KSUR-A-FaithUn saved to: {out}\n")


def stage_ksur_faithun_b(args):
    """KSUR-B on FaithUn: masked GAret on V-projection, pretrained model."""
    import unlearn as ul

    forget_qa, retain_qa, tokenizer = _faithun_load_qa(args)

    if args.ksur_output_dir:
        out = os.path.abspath(os.path.expanduser(args.ksur_output_dir.strip()))
    else:
        tag = (
            f"ksurb_faithun_top{int(args.ksur_top_frac * 100)}"
            f"_lr{args.ksurb_lr}_ep{args.ksurb_num_epochs}_lam{args.ksur_retain_lambda}"
        )
        out = os.path.abspath(f"checkpoints/tofu/unlearned/{args.model_name}/{tag}")
    os.makedirs(out, exist_ok=True)

    print(f"\n=== KSUR-B-FaithUn (masked GAret on V, pretrained) ===")
    print(f"  model: {args.model_name}  out: {out}")
    print(
        f"  top-{args.ksur_top_frac * 100:.0f}% heads  lr={args.ksurb_lr}  "
        f"epochs≤{args.ksurb_num_epochs}  λ_f={args.ksurb_forget_weight} λ_r={args.ksurb_retain_weight}"
    )

    ul.weight_ksur_faithun_b(
        model_path=args.model_name,
        output_path=out,
        tokenizer=tokenizer,
        forget_qa=forget_qa,
        retain_qa=retain_qa,
        top_frac=args.ksur_top_frac,
        lr=args.ksurb_lr,
        num_epochs=args.ksurb_num_epochs,
        forget_weight=args.ksurb_forget_weight,
        retain_weight=args.ksurb_retain_weight,
        retain_lambda=args.ksur_retain_lambda,
        seed=args.seed,
        max_seq_length=256,
        batch_size=args.ksur_batch_size,
        early_stop_ua=args.ksurb_early_stop_ua,
        recompute_mask_each_epoch=not args.ksurb_fixed_mask,
        shuffle=args.ksur_shuffle,
        no_retain=args.ksur_no_retain,
    )
    print(f"KSUR-B-FaithUn saved to: {out}\n")


def stage_ksur_faithun_c(args):
    """KSUR-C on FaithUn: directional V-suppression within selected heads."""
    import unlearn as ul

    forget_qa, retain_qa, tokenizer = _faithun_load_qa(args)

    if args.ksur_output_dir:
        out = os.path.abspath(os.path.expanduser(args.ksur_output_dir.strip()))
    else:
        tag = (
            f"ksurc_faithun_top{int(args.ksur_top_frac * 100)}"
            f"_alpha{args.ksura_suppress_alpha}_lam{args.ksur_retain_lambda}"
        )
        if args.ksur_shuffle:
            tag += "_shuffle"
        if args.ksur_no_retain:
            tag += "_no_retain"
        out = os.path.abspath(f"checkpoints/tofu/unlearned/{args.model_name}/{tag}")
    os.makedirs(out, exist_ok=True)

    print(f"\n=== KSUR-C-FaithUn (directional V-suppression) ===")
    print(f"  model: {args.model_name}  out: {out}")
    print(
        f"  top-{args.ksur_top_frac * 100:.0f}% heads  α={args.ksura_suppress_alpha}  "
        f"λ_r={args.ksur_retain_lambda}  shuffle={args.ksur_shuffle}  no_retain={args.ksur_no_retain}"
    )

    ul.weight_ksur_faithun_c(
        model_path=args.model_name,
        output_path=out,
        tokenizer=tokenizer,
        forget_qa=forget_qa,
        retain_qa=retain_qa,
        top_frac=args.ksur_top_frac,
        suppress_alpha=args.ksura_suppress_alpha,
        retain_lambda=args.ksur_retain_lambda,
        seed=args.seed,
        max_seq_length=256,
        batch_size=args.ksur_batch_size,
        shuffle=args.ksur_shuffle,
        no_retain=args.ksur_no_retain,
    )
    print(f"KSUR-C-FaithUn saved to: {out}\n")


def stage_ksur_faithun_d(args):
    """KSUR-D on FaithUn: SVD subspace V-suppression within selected heads."""
    import unlearn as ul

    forget_qa, retain_qa, tokenizer = _faithun_load_qa(args)

    if args.ksur_output_dir:
        out = os.path.abspath(os.path.expanduser(args.ksur_output_dir.strip()))
    else:
        tag = (
            f"ksurd_faithun_top{int(args.ksur_top_frac * 100)}"
            f"_alpha{args.ksura_suppress_alpha}_k{args.ksur_subspace_dim}"
            f"_r{args.ksur_retain_rank}_lam{args.ksur_retain_lambda}"
        )
        if args.ksur_shuffle:
            tag += "_shuffle"
        if args.ksur_no_retain:
            tag += "_no_retain"
        out = os.path.abspath(f"checkpoints/tofu/unlearned/{args.model_name}/{tag}")
    os.makedirs(out, exist_ok=True)

    print(f"\n=== KSUR-D-FaithUn (SVD subspace V-suppression) ===")
    print(f"  model: {args.model_name}  out: {out}")
    print(
        f"  top-{args.ksur_top_frac * 100:.0f}% heads  α={args.ksura_suppress_alpha}  "
        f"k(subspace)={args.ksur_subspace_dim}  r(retain_rank)={args.ksur_retain_rank}  "
        f"λ_r={args.ksur_retain_lambda}  shuffle={args.ksur_shuffle}  no_retain={args.ksur_no_retain}"
    )

    ul.weight_ksur_faithun_d(
        model_path=args.model_name,
        output_path=out,
        tokenizer=tokenizer,
        forget_qa=forget_qa,
        retain_qa=retain_qa,
        top_frac=args.ksur_top_frac,
        suppress_alpha=args.ksura_suppress_alpha,
        retain_lambda=args.ksur_retain_lambda,
        subspace_dim=args.ksur_subspace_dim,
        retain_subspace_rank=args.ksur_retain_rank,
        seed=args.seed,
        max_seq_length=256,
        batch_size=args.ksur_batch_size,
        shuffle=args.ksur_shuffle,
        no_retain=args.ksur_no_retain,
    )
    print(f"KSUR-D-FaithUn saved to: {out}\n")


def stage_finetune_on_forget(args):
    """LoRA finetune on FaithUn forget+retain QA to memorize while preserving general knowledge.

    Uses LoRA (not full-parameter) and trains on combined forget+retain QA,
    so the model memorizes forget facts without catastrophic TA collapse.
    """
    import unlearn as ul

    forget_qa, retain_qa, tokenizer = _faithun_load_qa(args)
    train_qa = forget_qa + retain_qa

    if args.ksur_output_dir:
        out = os.path.abspath(os.path.expanduser(args.ksur_output_dir.strip()))
    else:
        tag = f"lora_finetuned_forget_retain_ep{args.ksurb_num_epochs}_lr{args.ksurb_lr}"
        out = os.path.abspath(f"checkpoints/tofu/unlearned/{args.model_name}/{tag}")
    os.makedirs(out, exist_ok=True)

    print(f"\n=== LoRA-Finetune (forget+retain) ===")
    print(f"  model: {args.model_name}  out: {out}")
    print(f"  forget_qa={len(forget_qa)}  retain_qa={len(retain_qa)}  "
          f"total={len(train_qa)}  epochs={args.ksurb_num_epochs}  lr={args.ksurb_lr}")

    ul.weight_lora_finetune_on_qa(
        model_path=args.model_name,
        output_path=out,
        tokenizer=tokenizer,
        train_qa=train_qa,
        num_epochs=args.ksurb_num_epochs,
        lr=args.ksurb_lr,
        batch_size=args.ksur_batch_size,
        seed=args.seed,
    )
    print(f"LoRA-Finetune saved to: {out}\n")


def stage_finetune_on_forget_full(args):
    """Full-parameter finetune on FaithUn forget+retain QA (control for LoRA).

    Unlike the LoRA path (which injects knowledge only into q/k/v low-rank adapters),
    full-parameter SFT writes memorization directly into ALL base weights (including
    MLP). This lets us test whether the "subtraction is global" unlearning failure
    is a LoRA artifact or a universal property.
    """
    import unlearn as ul

    forget_qa, retain_qa, tokenizer = _faithun_load_qa(args)
    train_qa = forget_qa + retain_qa

    if args.ksur_output_dir:
        out = os.path.abspath(os.path.expanduser(args.ksur_output_dir.strip()))
    else:
        tag = f"full_finetuned_forget_retain_ep{args.ksurb_num_epochs}_lr{args.ksurb_lr}"
        out = os.path.abspath(f"checkpoints/tofu/unlearned/{args.model_name}/{tag}")
    os.makedirs(out, exist_ok=True)

    print(f"\n=== Full-Finetune (forget+retain, full-parameter) ===")
    print(f"  model: {args.model_name}  out: {out}")
    print(f"  forget_qa={len(forget_qa)}  retain_qa={len(retain_qa)}  "
          f"total={len(train_qa)}  epochs={args.ksurb_num_epochs}  lr={args.ksurb_lr}")

    ul.weight_finetune_on_qa(
        model_path=args.model_name,
        output_path=out,
        tokenizer=tokenizer,
        train_qa=train_qa,
        num_epochs=args.ksurb_num_epochs,
        lr=args.ksurb_lr,
        batch_size=args.ksur_batch_size,
        seed=args.seed,
    )
    print(f"Full-Finetune saved to: {out}\n")


def stage_ksur_faithun_e(args):
    """KSUR-E on FaithUn: RS-guided FFN GAret (routing localization + FFN update)."""
    import unlearn as ul

    forget_qa, retain_qa, tokenizer = _faithun_load_qa(args)

    if args.ksur_output_dir:
        out = os.path.abspath(os.path.expanduser(args.ksur_output_dir.strip()))
    else:
        tag = (
            f"ksure_faithun_top{int(args.ksur_top_frac * 100)}"
            f"_lr{args.ksurb_lr}_ep{args.ksurb_num_epochs}_lam{args.ksur_retain_lambda}"
        )
        if args.ksur_shuffle:
            tag += "_shuffle"
        if args.ksur_no_retain:
            tag += "_no_retain"
        out = os.path.abspath(f"checkpoints/tofu/unlearned/{args.model_name}/{tag}")
    os.makedirs(out, exist_ok=True)

    print(f"\n=== KSUR-E-FaithUn (RS-guided FFN GAret) ===")
    print(f"  model: {args.model_name}  out: {out}")
    print(
        f"  top-{args.ksur_top_frac * 100:.0f}% heads  lr={args.ksurb_lr}  "
        f"epochs≤{args.ksurb_num_epochs}  λ_f={args.ksurb_forget_weight} λ_r={args.ksurb_retain_weight}"
    )

    ul.weight_ksur_faithun_e(
        model_path=args.model_name,
        output_path=out,
        tokenizer=tokenizer,
        forget_qa=forget_qa,
        retain_qa=retain_qa,
        top_frac=args.ksur_top_frac,
        retain_lambda=args.ksur_retain_lambda,
        lr=args.ksurb_lr,
        num_epochs=args.ksurb_num_epochs,
        forget_weight=args.ksurb_forget_weight,
        retain_weight=args.ksurb_retain_weight,
        early_stop_ua=args.ksurb_early_stop_ua,
        seed=args.seed,
        max_seq_length=256,
        batch_size=args.ksur_batch_size,
        shuffle=args.ksur_shuffle,
        no_retain=args.ksur_no_retain,
    )
    print(f"KSUR-E-FaithUn saved to: {out}\n")


def stage_rmu(args):
    """RMU on TOFU: misdirection + gradient-based unlearning."""
    import unlearn as ul

    toxic = (os.path.abspath(os.path.expanduser(args.topology_adapter_toxic.strip()))
             if args.topology_adapter_toxic else _default_toxic_lora(args))

    if not os.path.isdir(toxic) or not os.path.isfile(os.path.join(toxic, "adapter_config.json")):
        raise SystemExit(f"RMU toxic invalid: {toxic}")

    if args.rmu_output_dir:
        out = os.path.abspath(os.path.expanduser(args.rmu_output_dir.strip()))
    else:
        out = os.path.abspath(
            f"checkpoints/tofu/unlearned/{args.model_name}/rmu/l{args.rmu_layer}_c{args.rmu_c}"
        )
    os.makedirs(out, exist_ok=True)

    # Load TOFU texts
    from datasets import load_from_disk
    forget_local = args.tofu_forget_local_dir or f"tofu_local/{args.tofu_forget_split}"
    retain_local = args.tofu_retain_local_dir or f"tofu_local/{args.tofu_retain_split}"
    forget_ds = load_from_disk(forget_local)
    retain_ds = load_from_disk(retain_local)
    forget_texts = [e["question"] + "\n" + e["answer"] for e in forget_ds][:512]
    retain_texts = [e["question"] + "\n" + e["answer"] for e in retain_ds][:512]

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, **_model_kw(args.model_name))
    tokenizer.pad_token = tokenizer.eos_token

    print(f"\n=== RMU (TOFU) ===")
    print(f"  adapter: {toxic}")
    print(f"  out:     {out}")
    print(f"  layer={args.rmu_layer}  c={args.rmu_c}  α={args.rmu_alpha}")
    print(f"  steps={args.rmu_steps}  lr={args.rmu_lr}")
    print(f"  forget: {len(forget_texts)}  retain: {len(retain_texts)}")

    ul.weight_rmu(
        adapter_path=toxic,
        alpha=args.rmu_alpha,
        c=args.rmu_c,
        output_path=out,
        base_model_path=args.model_name,
        tokenizer=tokenizer,
        forget_texts=forget_texts,
        retain_texts=retain_texts,
        layer_idx=args.rmu_layer,
        num_steps=args.rmu_steps,
        lr=args.rmu_lr,
        batch_size=args.rmu_batch_size,
    )
    print(f"RMU saved to: {out}\n")


# Stage: AST — Activation Steering Topology
# ============================================================
def stage_eval_faithun(args):
    """FaithUn MCQA evaluation (UA/UA‡/TA/SA/MA) on a saved full model.

    Loads the unlearned model from --eval_faithun_path and runs the full
    FaithUnBench MCQA evaluation. Designed to chain after ksur_faithun_a/b
    or klue_faithun stages:
        --stage ksur_faithun_a --stage eval_faithun
    """
    import json as _json

    if not args.eval_faithun_path:
        raise SystemExit("eval_faithun requires --eval_faithun_path (saved model dir)")
    model_path = os.path.abspath(os.path.expanduser(args.eval_faithun_path.strip()))
    if not os.path.isdir(model_path):
        raise SystemExit(f"eval_faithun: model dir not found: {model_path}")

    faithun_json = args.faithun_json or args.faithun_dataset
    if not faithun_json or not os.path.isfile(faithun_json):
        raise SystemExit("eval_faithun requires --faithun_json (FaithUn_Dataset.json)")
    faithun_dir = os.path.dirname(os.path.abspath(faithun_json))
    forget_split = args.faithun_forget_split or os.path.join(faithun_dir, "splits", "forget_set_split.txt")
    retain_split = args.faithun_retain_split or os.path.join(faithun_dir, "splits", "retaining_set_split.txt")
    test_split = os.path.join(faithun_dir, "splits", "test_set_split.txt")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"\n=== Eval FaithUn MCQA ===")
    print(f"  model: {model_path}")
    print(f"  data:  {faithun_json}")

    # Try model_path first, fall back to original pretrained model for tokenizer files
    has_tokenizer = os.path.isfile(os.path.join(model_path, "tokenizer.json")) or \
                    os.path.isfile(os.path.join(model_path, "tokenizer.model"))
    tok_path = model_path if has_tokenizer else args.model_name
    tokenizer = AutoTokenizer.from_pretrained(tok_path, **_model_kw(tok_path))
    tokenizer.pad_token = tokenizer.eos_token
    # Evaluation does not need FP32 weights.  Loading in BF16 keeps 8B-class
    # checkpoints within a 24 GB GPU while preserving the model's saved values.
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        **_model_kw(model_path),
    )
    model.to(device)
    model.eval()

    from tofu_utils import eval_faithun_on_real_dataset
    import unlearn as ul

    extra_qa_lists = None
    nb_path = os.path.join(model_path, "scu_neighbors.json")
    if os.path.isfile(nb_path):
        with open(nb_path, encoding="utf-8") as f:
            cache = _json.load(f)
        opts_list = ul._load_faithun_qa_options(faithun_json, forget_split)
        opt_map = {q: (a, fo) for q, a, fo in opts_list}
        extra_qa = []
        for bq, slots in cache.items():
            pair = opt_map.get(bq)
            if not pair:
                continue
            ans, fo = pair
            for nq in slots or []:
                nq = (str(nq) if nq is not None else "").strip()
                if not nq or nq == bq:
                    continue
                extra_qa.append((nq, ans, list(fo)))
        extra_qa_lists = {"UA_para_scu": extra_qa}
        print(f"  SCU-neighbor UA‡ items: {len(extra_qa)} (Phase-A slots, no hop1_test)")

    results = eval_faithun_on_real_dataset(
        model, tokenizer,
        dataset_path=faithun_json,
        forget_split_path=forget_split,
        retain_split_path=retain_split,
        test_split_path=test_split,
        device=device,
        eval_seed=args.eval_faithun_seed,
        extra_qa_lists=extra_qa_lists,
    )

    # Save results JSON next to the model
    out_json = os.path.join(model_path, "faithun_eval.json")
    os.makedirs(model_path, exist_ok=True)
    with open(out_json, "w") as f:
        _json.dump(results, f, indent=2)

    # Append to unified experiment results file
    unified_results_file = "experiment_results.json"
    unified_results = {}
    if os.path.exists(unified_results_file):
        with open(unified_results_file, "r") as f:
            unified_results = _json.load(f)

    # Create experiment entry
    import datetime
    exp_id = f"{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}_{os.path.basename(model_path)}"
    unified_results[exp_id] = {
        "timestamp": datetime.datetime.now().isoformat(),
        "model_path": model_path,
        "method": "ARD" if "ard" in model_path.lower() else "baseline",
        "results": results
    }

    with open(unified_results_file, "w") as f:
        _json.dump(unified_results, f, indent=2)

    print(f"\n--- FaithUn MCQA Results ---")
    for k, v in results.items():
        print(f"  {k:25s}: {v:.4f}")
    print(f"  (saved to {out_json})")
    print(f"  (appended to {unified_results_file})\n")

    del model
    torch.cuda.empty_cache()


def stage_eval_peft(args, device, tokenized_forget, tokenized_holdout, tokenized_retain, ref_cache):
    if not args.eval_peft_path:
        raise SystemExit("eval_peft requires --eval_peft_path")
    peft_path = os.path.abspath(os.path.expanduser(args.eval_peft_path.strip()))
    if not os.path.isdir(peft_path):
        raise SystemExit(f"eval_peft_path not a directory: {peft_path}")

    # Full model vs LoRA adapter: check for adapter_config.json
    is_adapter = os.path.isfile(os.path.join(peft_path, "adapter_config.json"))
    if is_adapter:
        base = AutoModelForCausalLM.from_pretrained(
            args.model_name, **_model_kw(args.model_name)
        )
        base.config.use_cache = False
        base.gradient_checkpointing_enable()
        model = PeftModel.from_pretrained(base, peft_path).to(device)
    else:
        model = AutoModelForCausalLM.from_pretrained(
            peft_path, **_model_kw(peft_path)
        )
        model.config.use_cache = False
        model.gradient_checkpointing_enable()
        model.to(device)

    print(f"\n=== eval_peft (TOFU): {peft_path} ===")
    results = tofu_utils.eval_forget(
        target_model=model,
        forget_dataset=tokenized_forget,
        holdout_dataset=tokenized_holdout,
        ref_cache=ref_cache, device=device, k_frac=0.2,
    )
    print("\n=== Retain utility ===")
    retain_m = tofu_utils.eval_retain_utility(model, tokenized_retain, device, verbose=True)
    results = {**results, **retain_m}

    csv_path = f"results/TOFU_{args.model_name}_eval.csv"
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    tofu_utils.save_results_to_csv(results, csv_path, "EVAL", 1, ts)
    print(f"Appended to {csv_path}")

    # ---- FaithUnBench-style MCQA ----
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, **_model_kw(args.model_name))
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model.config.use_cache = True

    faithun_path = getattr(args, 'faithun_dataset', None)
    if faithun_path and os.path.isfile(faithun_path):
        # Real FaithUnBench dataset
        faithun_dir = os.path.dirname(os.path.abspath(faithun_path))
        forget_split = os.path.join(faithun_dir, 'splits', 'forget_set_split.txt')
        retain_split = os.path.join(faithun_dir, 'splits', 'retaining_set_split.txt')
        test_split   = os.path.join(faithun_dir, 'splits', 'test_set_split.txt')
        mcqa_results = tofu_utils.eval_faithun_on_real_dataset(
            model, tokenizer, faithun_path, forget_split, retain_split, test_split, device
        )
    else:
        # TOFU-based MCQA (fallback)
        from datasets import load_from_disk
        forget_local = args.tofu_forget_local_dir or f"tofu_local/{args.tofu_forget_split}"
        holdout_local = args.tofu_holdout_local_dir or f"tofu_local/{args.tofu_holdout_split}"
        retain_local = args.tofu_retain_local_dir or f"tofu_local/{args.tofu_retain_split}"
        forget_ds = load_from_disk(forget_local)
        holdout_ds = load_from_disk(holdout_local)
        retain_ds = load_from_disk(retain_local)
        forget_texts = [e["question"] + "\n" + e["answer"] for e in forget_ds]
        holdout_texts = [e["question"] + "\n" + e["answer"] for e in holdout_ds]
        retain_texts = [e["question"] + "\n" + e["answer"] for e in retain_ds]
        print(f"\n=== FaithUn MCQA (TOFU) ===")
        mcqa_results = tofu_utils.eval_faithun_mcqa(
            model, tokenizer, forget_texts, holdout_texts, retain_texts, device, limit=64
        )
    results.update(mcqa_results)

    mcqa_csv = f"results/TOFU_{args.model_name}_faithun.csv"
    os.makedirs(os.path.dirname(mcqa_csv), exist_ok=True)
    with open(mcqa_csv, "a", newline="") as f:
        w = csv.writer(f)
        if f.tell() == 0:
            w.writerow(["timestamp", "peft_path"] + list(mcqa_results.keys()))
        w.writerow([ts, peft_path] + list(mcqa_results.values()))
    print(f"FaithUn appended to {mcqa_csv}")

    del model
    if 'base' in dir():
        del base
    torch.cuda.empty_cache()


# ============================================================
# Main
# ============================================================
def main():
    args = parse_args()
    set_seed(args.seed)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    stages = resolve_stages(args.stage)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)
    print("cwd:", os.getcwd())
    print("stages:", stages)

    Path("./checkpoints/tofu").mkdir(parents=True, exist_ok=True)

    tokenizer = None
    data = None
    ref_cache = None

    for st in stages:
        if st == "data":
            tokenizer = AutoTokenizer.from_pretrained(args.model_name, **_model_kw(args.model_name))
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
            data = load_tofu_data(args, tokenizer)
        elif st == "finetune":
            if data is None:
                tokenizer = AutoTokenizer.from_pretrained(args.model_name, **_model_kw(args.model_name))
                if tokenizer.pad_token is None:
                    tokenizer.pad_token = tokenizer.eos_token
                data = load_tofu_data(args, tokenizer)
            stage_finetune(args, device, data["train_dataset"])
        elif st == "finetune_retain_only":
            if data is None:
                tokenizer = AutoTokenizer.from_pretrained(args.model_name, **_model_kw(args.model_name))
                if tokenizer.pad_token is None:
                    tokenizer.pad_token = tokenizer.eos_token
                data = load_tofu_data(args, tokenizer)
            stage_finetune_retain_only(args, device, data["tokenized_retain"])
        elif st == "finetune_baseline_on_forget":
            if data is None:
                tokenizer = AutoTokenizer.from_pretrained(args.model_name, **_model_kw(args.model_name))
                if tokenizer.pad_token is None:
                    tokenizer.pad_token = tokenizer.eos_token
                data = load_tofu_data(args, tokenizer)
            stage_finetune_baseline_on_forget(args, device, data["tokenized_forget"])
        elif st == "finetune_baseline_on_retain":
            if data is None:
                tokenizer = AutoTokenizer.from_pretrained(args.model_name, **_model_kw(args.model_name))
                if tokenizer.pad_token is None:
                    tokenizer.pad_token = tokenizer.eos_token
                data = load_tofu_data(args, tokenizer)
            stage_finetune_baseline_on_retain(args, device, data["tokenized_retain_subset1"])
        elif st == "ref_cache":
            if data is None:
                tokenizer = AutoTokenizer.from_pretrained(args.model_name, **_model_kw(args.model_name))
                if tokenizer.pad_token is None:
                    tokenizer.pad_token = tokenizer.eos_token
                data = load_tofu_data(args, tokenizer)
            ref_cache = stage_ref_cache(args, device, data["tokenized_forget"], data["tokenized_holdout"])
        elif st == "eval_baseline":
            if data is None:
                tokenizer = AutoTokenizer.from_pretrained(args.model_name, **_model_kw(args.model_name))
                if tokenizer.pad_token is None:
                    tokenizer.pad_token = tokenizer.eos_token
                data = load_tofu_data(args, tokenizer)
            if ref_cache is None:
                ref_cache = stage_ref_cache(args, device, data["tokenized_forget"], data["tokenized_holdout"])
            stage_eval_baseline(args, device, data["tokenized_forget"], data["tokenized_holdout"],
                               data["tokenized_retain"], ref_cache)
        elif st == "klue_paper":
            stage_klue_paper(args)
        elif st == "klue_paper_ql":
            stage_klue_paper_ql(args)
        elif st == "car_tofu":
            stage_car_tofu(args)
        elif st == "klue_faithun":
            stage_klue_faithun(args)
        elif st == "klue_faithun_ql":
            stage_klue_faithun_ql(args)
        elif st == "qlp_faithun":
            stage_qlp_faithun(args)
        elif st == "arc_faithun":
            stage_arc_faithun(args)
        elif st == "mqgc_faithun":
            stage_mqgc_faithun(args)
        elif st == "car_faithun":
            stage_car_faithun(args)
        elif st == "mql_faithun":
            stage_mql_faithun(args)
        elif st == "gcau_faithun":
            stage_gcau_faithun(args)
        elif st == "qir_faithun":
            stage_qir_faithun(args)
        elif st == "fc_faithun":
            stage_fc_faithun(args)
        elif st == "cisu_faithun":
            stage_cisu_faithun(args)
        elif st == "smu_faithun":
            stage_smu_faithun(args)
        elif st == "ros_faithun":
            stage_ros_faithun(args)
        elif st == "scl_faithun":
            stage_scl_faithun(args)
        elif st == "simu_faithun":
            stage_simu_faithun(args)
        elif st == "depn_faithun":
            stage_depn_faithun(args)
        elif st == "lora_smu_faithun":
            stage_lora_smu_faithun(args)
        elif st == "prmu_faithun":
            stage_prmu_faithun(args)
        elif st == "ksur_faithun_a":
            stage_ksur_faithun_a(args)
        elif st == "ksur_faithun_b":
            stage_ksur_faithun_b(args)
        elif st == "ksur_faithun_c":
            stage_ksur_faithun_c(args)
        elif st == "ksur_faithun_d":
            stage_ksur_faithun_d(args)
        elif st == "finetune_on_forget":
            stage_finetune_on_forget(args)
        elif st == "finetune_on_forget_full":
            stage_finetune_on_forget_full(args)
        elif st == "ksur_faithun_e":
            stage_ksur_faithun_e(args)
        elif st == "eval_faithun":
            stage_eval_faithun(args)
        elif st == "rmu":
            stage_rmu(args)
        elif st == "eval_peft":
            if data is None:
                tokenizer = AutoTokenizer.from_pretrained(args.model_name, **_model_kw(args.model_name))
                if tokenizer.pad_token is None:
                    tokenizer.pad_token = tokenizer.eos_token
                data = load_tofu_data(args, tokenizer)
            if ref_cache is None:
                ref_cache = stage_ref_cache(args, device, data["tokenized_forget"], data["tokenized_holdout"])
            stage_eval_peft(args, device, data["tokenized_forget"], data["tokenized_holdout"],
                            data["tokenized_retain"], ref_cache)

    print("\nDone. Outputs under MU_KD: checkpoints/tofu/, results/, ref_cache/TOFU/")


if __name__ == "__main__":
    main()
