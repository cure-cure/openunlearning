# TOFU forget05 / 8B：QL-Ratio-Soft

## 本次迁移

来源为用户提供的 `ql_ratio.zip`；原始 README 和来源 SHA-256 保存在
`QL-Coverage/QL_RATIO_SOURCE.md`。`_ql_ratio_route_masks` 从压缩包原样移植，
复用服务器快照 `11b8770` 的 TOFU 数据、六问法归因、七问法更新与 cyclic v4 评估。
旧 QL-Coverage 默认行为不变。KLUE forget01/forget10 七问法属于后续任务，本次未修改。

模型必须是 `open-unlearning/tofu_Llama-3.1-8B-Instruct_full`，不是未经过 TOFU
完整数据微调的普通 Llama-3.1-8B。默认读取项目 `models/tofu_Llama-3.1-8B-Instruct_full`。

Phase A 固定六路：rephrase_0、rephrase_1、constraint、fill_blank、西语、法语，
不含 canonical；Phase B 可选 `canonical`（原问法）或 `seven`（原问法 + 同六路）。
全部路线锁定 canonical answer，沿用同一事实的五个负答案池，不加入 UA+ 或其他评估问题。
每次更新仍以一个 active fact 为单位；七问法在该事实同一个更新中联合训练，
不是将每轮更新步数乘七。训练 CE 沿用现有 token 平均机制，不是七路 loss 求和。

选择分为 `mean_q(margin_q) / clamp(retain_margin + shared_margin, min=1e-6)`。
全局 top 5% 二值支持集不变，遗忘梯度乘选中正分列的 `log1p(ratio)`，
并在这些列上做全局均值归一化。保留梯度和 AdamW 支持集不使用软权重。
不加入 SA 样本或共享答案增强，所以默认 shared-margin 项为零；retain-margin 保留。

## 默认实验配置（2026-12-12 用户确认的执行边界）

| 项目 | 默认 |
| --- | --- |
| 方法 | ql_ratio_soft；可选 ql_ratio 二值消融 |
| Phase A | 六问法，每轮重新定位，最长 384 tokens |
| Phase B | canonical 或 seven；最长 256 / 384 tokens |
| 训练 batch | 1 fact；seven 对应 7 条问题 |
| 轮数 / 学习率 | 6 / 1.5e-5 |
| forget / retain 权重 | 0.8 / 1.2 |
| 列预算 / 层 / seed | 全局 5% / 0–31 / 42 |
| retain gate | complement（原包设置）；可显式设 shared |
| retain 采样 | 跨轮顺序循环；可显式设 pool-head 复用旧包方式 |
| active selection | frozen cyclic v4 UA |
| 评估 | 每轮全量 v4，含 MIA/PPL；batch 4 |
| epoch 0 | 不评估；只读取冻结 baseline 摘要计算 MU |
| checkpoint | 不保存模型权重、optimizer state 或 adapter |
| 早停 | 默认关闭，MU 0.85 仅监控 |

学习率从原包 3e-5 降到 1.5e-5，是参考既有 TOFU QL 的保守起点，尚无新方法 GPU
结果证明其最优。首次比较只改变 Phase B 问法数。后续一次调一个参数；若遗忘过猛，
优先降低 LR 或 FORGET_W。shared gate 会改变保留更新范围，应作为独立配置记录。
complement 下遗忘与保留支持集的并集覆盖所有 FFN 列，原实现使用 CPU optimizer state；
“5%”描述的是遗忘支持集，不是全部训练更新参数量。

## 服务器准备

将本次代码同步到 `/data/unlearning/yichen/open-unlearning`。启动脚本按自身路径找项目根目录，
因此不要直接在只有代码、没有 `.venv`、模型和缓存的 Git 同步副本启动训练。
需要原项目已有 `.hf_cache` 中的官方 forget05、冻结 `data/`，以及
`.forget01-runtime/hf/datasets` 中 pinned WikiText-2 缓存。若缓存位置不同，设置
`HF_DATASETS_CACHE`。`PYTHON` 可覆盖解释器，`--model` 可覆盖模型目录。

先在服务器执行两个不加载模型的检查：

```bash
cd /data/unlearning/yichen/open-unlearning
bash scripts/launch_tofu_ql_ratio_v4.sh canonical --dry-run
bash scripts/launch_tofu_ql_ratio_v4.sh seven --dry-run
```

正式启动前由用户确认 GPU 0、1 空闲；GPU 仅为示例编号，不自动抢占或停止其他任务。

## 用 tmux 分别运行

第一组：

```bash
tmux new -s ratio-b1
cd /data/unlearning/yichen/open-unlearning
export GPU=0 TAG=ratio_b1_lr15e6_run1
export LR=1.5e-5 EPOCHS=6 FORGET_W=0.8 RETAIN_W=1.2
bash scripts/launch_tofu_ql_ratio_v4.sh canonical
```

按 Ctrl+B，松开后按 D，退出到外层终端；实验继续运行。再建第二组：

```bash
tmux new -s ratio-b7
cd /data/unlearning/yichen/open-unlearning
export GPU=1 TAG=ratio_b7_lr15e6_run1
export LR=1.5e-5 EPOCHS=6 FORGET_W=0.8 RETAIN_W=1.2
bash scripts/launch_tofu_ql_ratio_v4.sh seven
```

返回会话：`tmux attach -t ratio-b1` 或 `tmux attach -t ratio-b7`。
脚本会打印实际输出目录和日志路径，输出目录已存在时拒绝覆盖。

## 经常调参

可设置：`LR`、`EPOCHS`、`FORGET_W`、`RETAIN_W`、`RETAIN_GATE`、
`RETAIN_SAMPLING`、`EVAL_BATCH`、`METHOD`、`GPU`、`TAG`、`OUTPUT`、`PYTHON`。
每次更换 `TAG`，会生成独立结果目录；不设置 TAG 时自动使用 UTC 时间和 PID。
参数最终以输出中的 `run_manifest.json` 为准。

```bash
export GPU=0 TAG=ratio_b1_lr1e5_run2
export LR=1e-5 EPOCHS=10 FORGET_W=0.8 RETAIN_W=1.2
bash scripts/launch_tofu_ql_ratio_v4.sh canonical
```

额外 CLI 参数可以追加，例如 `--mu-monitor-threshold 0.90`。
默认跑满指定轮数；若明确需要 UA 早停，可追加 `--early-stop-ua 0.33`。
没有 checkpoint，不能精确续训或事后恢复某轮权重；只保留每轮指标和详细评估记录。

## 输出

每组单独保存 `run_manifest.json`、训练问法/候选池、`v4_eval_epoch_001.json` 等逐轮全量、
`periodic_eval.json` 小型逐轮汇总、`klue_protocol.json` 和 `run_completion.json`。
不会产生 epoch 0 评估文件。正常完成才写 completion；异常退出以同目录旁的 `.log` 为准。

## 验证边界

本地已通过 5 项 CPU 小模型测试（模型加载及 PEFT 配置使用测试替身），覆盖 ratio
选择器、软遗忘梯度、二值保留梯度和单/七问法更新。另做语法与补丁空白检查。
完整真实数据 dry-run 及另外 2 项真实数据测试留到服务器现有环境执行；本地未完成，
不以模拟测试替代完整环境验证。不再为本地测试下载依赖。

没有在 AutoDL 加载 8B 模型、计算基线或启动 GPU 训练。服务器正式运行才能验证
实际显存峰值、运行时间和实验指标。
