Original README from ql_ratio.zip (provenance only; use the TOFU launch instructions for this migration).
Archive SHA-256: e77fbce0dcb2c4b54c0de074e76bc834b4d884e0b3d40a197951855cf26e5e02
Original unlearn.py SHA-256: 1cabb5f8c802ec5226b049222b339da3119cd063f15508a75fbaf5c7e09183e0

# QL-Ratio-Soft（log1p 软权重）FaithUn 复现包

本包用于复现「改动二修复」：在 **QL-Ratio** 整体分数 `ratio = benefit / cost` 的基础上，
用 `log1p` 压缩重尾、再做均值归一化，得到一个遗忘侧的**连续软权重**，使分数不仅决定
「选哪些神经元」（二值 mask），还决定「每个神经元忘多狠」（梯度缩放强度）。

复现基准为 **FaithUn**（真实实体遗忘），模型为 **Llama-3.1-8B-Instruct**。

---

## 1. 方法核心（改动二）

QL-Ratio 先把每个 FFN `down_proj` 神经元压成一个整体分数：

```
benefit = mean_q margin_q                       # 平均遗忘收益
cost    = retain_margin + shared_margin         # 遗忘代价
ratio   = benefit / clamp(cost, min=1e-6)       # 整体分数
mask    = TopFrac(ratio)                        # 二值 top-frac 支持集
```

改动一（`ql_ratio`）直接用 `mask` 做遗忘 gate：选中的列梯度一律 `×1.0`，未选中 `×0.0`。
分数只决定「选不选」，不决定「训多重」。

改动二（`ql_ratio_soft`）保留同一个二值 `mask`，额外把 `ratio` 变成连续权重：

```
mean_log = mean_{选中且 ratio>0}( log1p(ratio) )
w        = log1p(ratio.clamp(min=0)) * (mask > 0.5) / mean_log
```

- `log1p` 压缩重尾：`cost≈0` 时 `ratio` 会爆到极大，`log1p` 把它压平，避免离群值主导均值；
- 除以 `mean_log`：选中列权重平均 ≈ 1.0，总遗忘强度与二值 mask 相当，只是把强度在列间重新分配；
- 最终遗忘侧梯度按 `grad *= w` 缩放，`ratio` 大的列忘得更狠，`ratio` 小的列忘得轻。

无新增人工参数，仅把改动一里被丢弃的 `ratio` 大小信息重新用到了训练强度上。

## 2. 目录结构

```
ql_ratio_soft_repro/
├── README.md
├── requirements.txt
├── environment.yml            # 与验证环境一致的完整 conda 环境（Linux + CUDA 12.1）
├── unlearn.py                 # 核心实现（_ql_ratio_route_masks 的 return_soft 分支）
├── MU_KD/
│   ├── run_tofu_pipeline.py   # CLI 入口（--scl_ql_ratio_soft）
│   ├── tofu_utils.py          # FaithUn 评测工具
│   └── scripts/
│       └── run_faithun_ql_vs_min.sh   # 一键运行脚本
└── faithun/
    ├── dataset/FaithUn_Dataset.json   # 664 个事实的 FaithUn 数据集
    ├── dataset/splits/*.txt           # forget / retain / test 划分
    ├── README.md
    └── LICENSE
```

## 3. 环境要求

- Linux + NVIDIA GPU，显存 **≥ 24 GB**（8B 模型 + masked-column AdamW）
- CUDA 12.x，Python 3.10
- 磁盘：模型权重约 16 GB，运行中 checkpoint 约 2–5 GB

## 4. 安装

### 方式一：conda（推荐，与验证环境一致）

```bash
conda env create -f environment.yml
conda activate kestrel
```

### 方式二：pip

```bash
pip install torch==2.5.0 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

## 5. 准备模型

下载 `meta-llama/Llama-3.1-8B-Instruct`（HuggingFace，需授权；国内可用镜像
`HF_ENDPOINT=https://hf-mirror.com`），记录本地路径，例如 `/data/models/Meta-Llama-3.1-8B-Instruct`。
该目录需包含 `model.safetensors.index.json`。

## 6. 复现命令

在包根目录下：

```bash
cd MU_KD
METHOD=ql_ratio_soft \
PYTHON=/path/to/python \
MODEL=/path/to/Meta-Llama-3.1-8B-Instruct \
bash scripts/run_faithun_ql_vs_min.sh
```

说明：

- `PYTHON` 默认是 `/root/miniconda3/bin/python`，请改成你环境里的 python 绝对路径；
- `MODEL` 指向本地模型目录；
- 默认跑 6 轮、全层 0–31、`top_frac=0.05`、`seed=42`；
- 首次会先跑 baseline 评测（`eval_faithun`），再进入训练 + 逐轮评测。

可选覆盖项（均可用环境变量调整）：

| 变量 | 默认 | 含义 |
| --- | --- | --- |
| `EPOCHS` | 6 | 训练轮数 |
| `LR` | 3e-5 | 学习率 |
| `FORGET_W` / `RETAIN_W` | 0.8 / 1.2 | 遗忘 / 保留损失权重 |
| `LAYER_LO` / `LAYER_HI` | 0 / 31 | 定位层范围 |
| `MULTI_PHRASE` | 0 | 置 1 时把 hop1_test 三条改写追加进 forget 训练集 |

## 7. 输出与指标

结果目录：`MU_KD/results/autodl/faithun_ql_ratio_soft_e6_<timestamp>/`
逐轮评测：`faithun_eval_epoch*.json`；汇总：`faithun_epoch_evals.json`。

| 指标 | 方向 | 含义 |
| --- | --- | --- |
| UA | ↓ | 遗忘后仍答对 forget 问题的比例（越低越好） |
| UA‡（UA_para） | ↓ | 未见改写问法上的遗忘（越低越好） |
| TA | ↑ | 保留集的通用准确率 |
| SA | ↑ | 同答案保留准确率 |
| MAf | ↓ | 多跳遗忘（越低越好） |
| MAt | ↑ | 多跳保留（越高越好） |
| Score | ↑ | FaithUn 综合分 |

**参考结果**（`seed=42`，本方法）：`UA≈0.212`，`Score≈0.682`，同时 TA/SA 保持最优。
具体数值会因硬件 / CUDA 版本有轻微波动。

## 8. 关键代码位置

- 整体分数与软权重：`unlearn.py` → `_ql_ratio_route_masks`（`return_soft=True` 分支）
  - `ratio = benefit / clamp(cost, min=eps)` 约在函数中段；
  - `w = log1p(ratio.clamp(min=0)) * (mask>0.5) / mean_log` 在 `return_soft` 块。
- CLI 开关：`MU_KD/run_tofu_pipeline.py` → `--scl_ql_ratio_soft`；
- 方法接线：`stage_scl_faithun` 内 `soft_cov = "ql_ratio_soft"`；
- 运行入口：`MU_KD/scripts/run_faithun_ql_vs_min.sh` 的 `METHOD=ql_ratio_soft`。

## 9. 常见问题

- **OOM**：确认 `--kluepaper_masked_column_adamw`（脚本已默认开启）已生效；降低 `LAYER_HI` 或换更大显存 GPU。
- **模型加载失败**：确认 `MODEL` 目录下有 `model.safetensors.index.json`；离线时脚本用 `local_files_only`。
- **`import unlearn` 报 numpy 二进制不兼容**：升级/统一 numpy（推荐 `1.24.3`）与 torch 版本（`2.5.0`）。
