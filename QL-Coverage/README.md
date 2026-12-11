# QL-Coverage v2：方法、代码与实验资料

QL-Coverage v2 对应 11.22 周报里的 v2，不是 11.29 新增的 QL-Anchored。方法受 [Query Localization](https://arxiv.org/abs/2405.14117) 的观察启发：同一事实换一种问法，定位到的高贡献神经元可能只部分重叠。实验数据来自 [FaithUn](https://arxiv.org/abs/2502.19207)。

## 方法

1. 对每种训练问法算各个 FFN `down_proj` 列的 MCQA 归因差 `margin_q`（正确项归因减干扰项归因），另算保留侧分数。
2. 共享骨架以 `min_q margin_q` 为共享分，扣除保留惩罚后按分数选列。总预算为候选列的 5%；`split_frac=0.5` 将约一半预算分给骨架，剩余留给补丁。
3. 每条问法的私有补丁分以 `margin_q - min_q margin_q` 为起点，再扣保留惩罚和启用时的同答案惩罚。跳过骨架已选的列，并硬排除保留侧排名前 50% 的列（`retain_hard_frac=0.5`，只约束补丁）。
4. 每一步选当前分数最高的合格「问法 × 神经元列」组合。选中的列不再参与后续选择。每条问法最多占 `ceil(补丁预算 / 问法数)` 个名额；没有正分候选就停止，不强行补满。这个上限用于防止单一问法占完预算，不保证每条问法都有补丁，也没有已验证的 `1 - 1/e` 近似保证。
5. 骨架与补丁合成遗忘掩码，交给训练循环做掩码约束更新。下方脚本配置每轮重定位并评估。两个 `0.5` 都是启发式取值，不是已验证的最优比例。

## 包内文件

| 文件 | 用途 |
| --- | --- |
| `unlearn.py` | 核心实现：`_mcqa_margin_evidence`、`_ql_coverage_route_masks`、`weight_klue_faithun` |
| `MU_KD/run_tofu_pipeline.py`、`MU_KD/tofu_utils.py` | `scl_faithun` 训练入口、逐轮评估以及 FaithUn 指标实现 |
| `MU_KD/scripts/run_faithun_ql_vs_min.sh` | 当前训练脚本，可切换 QL-Coverage 或 MCQA-min 对照 |
| `faithun/` | 原始 FaithUn JSON、遗忘/保留/测试划分、上游 README 与 MIT 许可证 |
| `MU_KD/results/autodl/faithun_ql_cov2_e6/` | Coverage 第 1–6 轮原始 JSON、未遗忘底座评估与原始退出码 |
| `MU_KD/results/autodl/faithun_mcqa_min_e6/` | MCQA-min 对照原始结果、底座评估和协议文件 |
| `epoch_metrics.csv` | 两组逐轮结果汇总，含更新步数、UA、UA_para、TA、SA、MA 和 Score |
| `周报_2026-11-22.md`、`MU_KD/results/autodl/QL方法总结_20261128.md` | 历史记录，供追溯方法命名与结果来源；方法细节以代码和本说明为准 |

## 实验结果

| 组别 | 轮次 | UA ↓ | UA_para ↓ | TA ↑ | SA ↑ | MA ↑ | Score ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| QL-Coverage 最佳 | 2 | 0.3939 | 0.3939 | 0.8556 | 0.5694 | 0.5614 | 0.6481 |
| MCQA-min 最佳 | 4 | 0.2424 | 0.3030 | 0.7888 | 0.5278 | 0.5145 | 0.6320 |

Coverage 的已记录峰值比 MCQA-min 工程对照高 `0.0161`，保留指标 TA 和 SA 更高，但 UA 和 UA_para 也更高，不能说遗忘更彻底。Coverage 第 3 轮 SA 降到 `0.0833`，第 6 轮 Score 降到 `0.5352`。表格比较的是各组已记录的最佳轮，不是最后一轮或多随机种子均值。MCQA-min 也不是论文原版 KLUE 的复现实验。

Coverage 原目录的退出码为 `1`，但第 1–6 轮评估 JSON 均存在。本地未见该组最终评估文件、训练日志或模型检查点，无法确认退出原因；包内不补造缺失文件。

## 复跑参考

在 Linux/Bash 和支持 BF16 的 CUDA 环境中，从解压后的目录运行。需要自行准备本地 Hugging Face 格式的 Llama-3.1-8B-Instruct 完整权重及 tokenizer，并使用支持 Llama 3.1 的 Transformers。包内 `requirements.txt` 是原项目的历史依赖清单，不是远端已验证的环境锁；还需安装脚本直接使用的 `numpy`、`pandas`、`matplotlib`、`tqdm` 和 `safetensors` 等依赖，并确保 PyTorch、CUDA、Transformers、PEFT、Accelerate 兼容。

```bash
MODEL=/absolute/path/to/Meta-Llama-3.1-8B-Instruct \
PYTHON=/absolute/path/to/venv/bin/python \
METHOD=ql_coverage TAG=coverage_repro_e6 \
EPOCHS=6 EVAL_EVERY=1 RELOCALIZE_EVERY=1 LR=3e-5 \
FORGET_W=0.8 RETAIN_W=1.2 RETAIN_HARD=0.5 \
SA_RETAIN=0 STOP_SA=0 STOP_UA=0 STOP_UA_PLATEAU_DELTA=0 \
bash MU_KD/scripts/run_faithun_ql_vs_min.sh
```

当前脚本默认开启部分早停和 SA-retain，上述命令显式关闭以贴近历史六轮对照。运行 MCQA-min 对照时，将 `METHOD` 改为 `mcqa_min_klue` 并使用不同 `TAG`。这是基于现有脚本和实验记录整理的参考命令，不是对历史命令行或环境的完整恢复；本次归档未重新训练。包内不含模型权重、检查点或访问凭据。
