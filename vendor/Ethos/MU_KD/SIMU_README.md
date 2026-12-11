# SIMU: Selective Influence Machine Unlearning

基于论文 "[SIMU: Selective Influence Machine Unlearning](https://arxiv.org/abs/2510.07822)" (NeurIPS 2025 Workshop) 的实现。

## 方法概述

SIMU 是一种两阶段机器遗忘框架：

### Stage 1: 关键神经元识别

通过梯度聚合归因识别编码 forget-set 知识的 MLP 神经元：

```
对每个神经元 w_l^k：
  1. 将激活从 0 缩放到 β，分 m 步
  2. 每步计算损失 L_i(a_j)
  3. 聚合梯度：Att(w) = (1/m) × Σ_j Σ_i β × |∂L/∂a|

阈值化：如果 Att(w) > t × max(Att)，则为关键神经元
```

### Stage 2: 选择性二阶遗忘

使用 Sophia 优化器进行掩码约束的更新：

```
更新规则：θ_{t+1} = θ_t - η × clip(m_t / max(γH_t, ε), 1)

掩码应用：
  - 梯度掩码：只更新关键神经元
  - 参数恢复：非关键神经元保持不变
```

## 快速开始

### 1. 运行完整流程

```bash
cd Ethos/MU_KD

# 使用默认参数
python run_simu_pipeline.py --model_name meta-llama/Llama-3.2-1B

# 自定义参数
python run_simu_pipeline.py \
    --model_name meta-llama/Llama-3.2-1B \
    --threshold_ratio 0.2 \
    --lr 1e-5 \
    --num_epochs 5 \
    --max_forget_samples 256 \
    --max_retain_samples 256
```

### 2. 分步运行

```bash
# 只运行数据加载
python run_simu_pipeline.py --stage data

# 微调基线适配器
python run_simu_pipeline.py --stage finetune

# 运行 SIMU 遗忘
python run_simu_pipeline.py --stage simu --threshold_ratio 0.3

# 评估结果
python run_simu_pipeline.py --stage eval --simu_path ./checkpoints/simu/output
```

### 3. 使用本地数据集

```bash
python run_simu_pipeline.py \
    --tofu_forget_local_dir ./tofu_local/forget05 \
    --tofu_holdout_local_dir ./tofu_local/holdout05 \
    --tofu_retain_local_dir ./tofu_local/retain90
```

## 参数说明

### 关键参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--threshold_ratio` | 0.3 | 关键神经元阈值 t，值越小选中的神经元越多 |
| `--lr` | 1e-5 | 学习率 |
| `--num_epochs` | 3 | 训练轮数 |
| `--batch_size` | 4 | 批大小 |
| `--max_forget_samples` | 128 | 用于遗忘的样本数 |
| `--max_retain_samples` | 128 | 用于保留的样本数 |
| `--gamma` | 1.0 | 遗忘损失权重 |
| `--alpha` | 1.0 | 保留损失权重 |

### 调参建议

**threshold_ratio 调节**：
- 较小值 (0.1-0.2)：更多神经元被更新，遗忘更强但可能损害保留能力
- 较大值 (0.4-0.5)：更少神经元被更新，保留更好但遗忘可能不足

**学习率调节**：
- 小模型 (1B)：`1e-5` 到 `5e-5`
- 大模型 (7B)：`1e-6` 到 `5e-6`

## 代码结构

```
MU_KD/
├── methods/
│   └── simu.py              # SIMU 核心实现
│       ├── compute_neuron_attribution_simple()
│       ├── generate_critical_neuron_mask()
│       ├── SophiaOptimizer
│       ├── SIMUTrainer
│       └── simu_unlearn()
│
├── run_simu_pipeline.py     # 运行脚本
│
└── tofu_utils.py            # TOFU 评估工具
```

## 核心类和函数

### 1. `compute_neuron_attribution_simple()`

计算神经元归因分数：

```python
attribution_scores = compute_neuron_attribution_simple(
    model=model,
    forget_texts=forget_texts,
    tokenizer=tokenizer,
    max_samples=128,
    num_steps=10,
)

# 返回: Dict[str, torch.Tensor]
# 每层一个 tensor，形状为 [n_neurons]
```

### 2. `generate_critical_neuron_mask()`

生成关键神经元掩码：

```python
masks, stats = generate_critical_neuron_mask(
    attribution_scores,
    threshold_ratio=0.3,  # 选中 top 30% 神经元
)

# masks: Dict[str, torch.Tensor] - 二进制掩码
# stats: Dict - 统计信息
```

### 3. `SIMUTrainer`

自定义 Trainer，实现：
- Gradient Difference 损失
- Sophia 二阶优化
- 掩码约束更新

### 4. `simu_unlearn()`

完整遗忘流程：

```python
results = simu_unlearn(
    model=model,
    tokenizer=tokenizer,
    forget_texts=forget_texts,
    retain_texts=retain_texts,
    output_dir="./output",
    threshold_ratio=0.3,
    lr=1e-5,
    num_epochs=3,
)
```

## 与其他方法对比

| 方法 | 优化器 | 更新范围 | 定位方式 |
|------|--------|----------|----------|
| GA | 一阶 | 全参数 | 无 |
| NPO | 一阶 | 全参数 | 无 |
| Topology | 单次扰动 | LoRA | kNN 图结构 |
| **SIMU** | **二阶** | **关键神经元** | **梯度归因** |

## 扩展：添加结构化识别

在 SIMU 基础上添加结构化识别的思路：

```python
# 在 compute_neuron_attribution_simple() 后添加

# 1. 构建神经元 kNN 图
activation_matrix = ...  # [n_neurons, n_samples]
similarity = torch.corrcoef(activation_matrix)
knn_graph = build_knn_graph(similarity, k=8)

# 2. 计算结构重要度 (如 PageRank)
structural_importance = pagerank(knn_graph, personalization=attribution_scores)

# 3. 融合归因分数
enhanced_scores = alpha * structural_importance + (1-alpha) * attribution_scores

# 4. 生成增强掩码
masks = generate_critical_neuron_mask(enhanced_scores, threshold_ratio)
```

## 参考文献

```bibtex
@inproceedings{
  agarwal2025simu,
  title={SIMU: Selective Influence Machine Unlearning},
  author={Anu Agarwal and Mihir Pamnani and Dilek Hakkani-Tur},
  booktitle={NeurIPS 2025 Workshop on Constrained Optimization for Machine Learning},
  year={2025},
  url={https://arxiv.org/abs/2510.07822}
}
```

## 联系

如有问题，请参考原论文或在项目中提出 issue。