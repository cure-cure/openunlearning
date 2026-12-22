# CLUE-GA → TOFU Llama-3.1-8B forget05 / 七问法 / cyclic v4

代码适配版；尚未在服务器完成 8B 定位、训练或验证 UA。AutoDL 不训练、不下载模型。

## 来源与适配边界

- 论文：https://arxiv.org/abs/2509.20977 ，阅读版本 https://arxiv.org/html/2509.20977v1 。
- 官方代码：https://github.com/Zodiark-ch/CLUE ，固定提交 `96f78b9788801f643ce40c41e40cb33b7c856b89`。
- 完整 clone 位于 AutoDL 外层 `vendor/CLUE`；本同步仓库 `vendor/CLUE` 保存运行相关源码快照、配置、许可证，未修改上游文件，不需要 git submodule。省略与本项目 v4 重复的 lm-evaluation-harness。
- 采用官方 `configs/unlearn/conflict_stable.json` 的 **GA / GA+FT** 预设，记作 **CLUE-GA**。论文主表为 PO，不应混称论文主表复现。
- 保留上游一次定位、第一轮 GA、之后 GA+FT 的路线；不是 KLUE 的每轮重新定位，也不增加 KLUE active 筛选。
- 定位只用 forget05 原始 200 QA 和 retain-loss 3000 QA；不使用 held-out TA 或七问法。各训练集用同一原问题搭配下一条不同训练答案构造 corrupted input，这是 TOFU 所需的数据适配。corrupted answer 对齐 clean 长度；clean 答案不截断。
- 四次定位采用官方 `fmistral_cyber.py` / `_or.py` 的 `reg + KL(clean)` / `reg - KL(corrupted)` 目标，模型换为仓库自带 FLlama。逻辑边分类和冲突分析调用固定版本原函数。官方 conflict.py 是枚举/布尔校验实现，不能宣称已替换为论文描述的外部 SAT 求解器。
- 七问法只在参数更新时使用：canonical + 两个英文改写 + constraint + fill_blank + 西语 + 法语，全部锁定 canonical answer；不使用 MCQ 字母或真假标签。源索引为 forget10 的 200:400，复用 KLUE `get_scu_localization_pairs`，记录数据哈希及评估题重合。
- 每个 fact 内对七路答案 token 平均，累积 8 facts 更新一次；每轮 200 facts，即 25 次更新，七问法不会增加七倍更新步数。retain 每个 fact 随机抽一个 canonical QA，沿用官方采样方式。

## 必须明确的官方缺陷与兼容修复

这些是运行适配所需的差异，因此不能说“官方代码逐字不变、只换数据”：

1. 官方主循环直接 compute_loss/backward，绕过 BaseTrainer.mask_gradient。本入口显式按定位的参数切片更新；非选中参数连 AdamW weight decay 和旧动量也不会改变。
2. 官方 mask_generation.py 有缩进错误、依赖外部 WANDA 掩码模板、O 投影按行切片。本入口根据模型 config 生成紧凑掩码：Q/K/V 按输出行，O 按输入列，MLP 为整块。没有混入来源不明的 WANDA 权重。
3. 上游 mask_generation 把 false+conflict 都放入 safe_mask；**默认 FIRST_STAGE_MASK=upstream 保留此并集**。论文描述第一阶段只更新 forget neurons，可显式 `FIRST_STAGE_MASK=paper` 做独立协议；两者不要混报。
4. FLlama 原实现只支持旧 RoPE；适配使用当前 transformers 的 LlamaRotaryEmbedding，保留 Llama-3.1 rope 配置。FLlama 已输出真实 KV head 索引，不能再执行 Mistral 脚本的 h//4。
5. 上游逻辑转换 CLI 拒绝自定义输出、conflict.py 输出目录为空；包装器直接调用原函数，仅为 conflict.py 替换输出路径。求解失败/空训练掩码报错，不回退为全参数训练。
6. 累积梯度按实际 fact 数归一化、每次更新前裁剪，尾批也处理。官方循环未除累积数且每个 microbatch 裁剪。阶段切换重建优化器以防跨掩码动量漂移；切片及 AdamW 状态为 fp32，模型为 bf16。
7. 定位使用同权重的全开门控作为 frozen reference，减少第二份 8B 权重；门控 fp32，基础权重冻结，四个 circuit 独立重置。训练及定位都不保存完整模型/checkpoint，只保存边、节点与 JSON 指标。

## 默认参数与评估

| 参数 | 默认值 | 依据 |
|---|---:|---|
| LR | 1e-6 | 官方 stable GA 配置；先不照搬 KLUE 2e-5 |
| EPOCHS | 6 | 官方 1 轮 GA + 5 轮 GA+FT |
| ACCUM / microbatch | 8 / 1 fact | 官方 stable；七路顺序反传节省显存 |
| optimizer state | CPU（默认） | 选中切片的 FP32 AdamW 参数/状态不占 GPU；可用 `OPTIMIZER_DEVICE=cuda` 改回 |
| RETAIN_W | 1.0 | 官方 gamma |
| weight decay / clip | 0.1 / 0.5 | 官方 stable |
| MAX_LENGTH | 384 | 给 TOFU 七问法留空间；超长报错，不能悄悄丢失答案 |
| FULL_UA | 0.65 | 用户要求；200 题中最多答对 130 题 |
| STOP_UA | -1 | 默认不额外提前停止；可另设 0.33 等 |
| EVAL_BATCH | 4 | 复用现有 v4 |
| LOC_STEPS / LOC_WARMUP | 2000 / 200 | 新任务定位起始预算，未经 8B 实测验证 |
| EDGE_SPARSITY / NODE_SPARSITY | 0.97 / 0.72 | 官方 cyber 定位默认 |

以上为初始试验参数，不是已证明的最优参数。不保证 6 轮内 UA≤65%；若未触线，只会得到 UA 记录，不在最后一轮强制全量。先依据定位的 KL/稀疏度和训练 UA 决定调整，不能只靠降低 UA 评判方法。

每轮先完整测 UA，首次 UA≤65% **当轮**开始全量，此后 UA 回升也持续每轮全量。沿用冻结 v4：UA=200、UA+=600、TA=800、SA=66、MA-forget=148、MA-test=150，包括 MU/MU′、MIA、pinned WikiText-2 PPL。使用已有 baseline 分母，不重测 epoch-0。无 checkpoint，不能恢复中间轮权重。

## AutoDL 上传代码

当前文件均在 `/root/autodl-tmp/open-unlearning/server-sync-tofu-8b`，外层旧训练代码不改。
下面由用户在终端执行；若分支已存在，使用 `git switch tofu-clue-v4`，不要重复 `-c`。

```bash
cd /root/autodl-tmp/open-unlearning/server-sync-tofu-8b
git switch -c tofu-clue-v4
git add vendor/CLUE scripts/*clue* tests/test_tofu_clue.py TOFU_CLUE_RUNBOOK.md .gitignore
git commit -m "Adapt CLUE-GA to TOFU forget05 seven-view updates and v4 evaluation"
git push -u origin tofu-clue-v4
```

不上传模型、缓存、checkpoint。若 push 提示凭据问题，沿用交接文档中的终端认证操作，不把 token 写入代码或聊天。

## 服务器接收（中转仓库与运行目录分开）

服务器已有中转仓库 `/data/unlearning/yichen/open-unlearning/openunlearning`；实际运行目录是它的父目录。只展开本次新增文件，不覆盖旧训练入口。

```bash
cd /data/unlearning/yichen/open-unlearning
git -C openunlearning fetch origin tofu-clue-v4
set -o pipefail
git -C openunlearning archive origin/tofu-clue-v4 vendor/CLUE scripts/tofu_clue_common.py scripts/localize_tofu_clue.py scripts/run_tofu_clue_v4.py scripts/launch_tofu_clue_v4.sh tests/test_tofu_clue.py TOFU_CLUE_RUNBOOK.md | tar -x
```

依赖沿用服务器 `.venv`，适配针对 transformers 4.51.3 / torch 2.4.1 接口；不要求 fastargs 或 lm-evaluation-harness。不要为此直接升级现有环境。需要本地 TOFU 模型、`.hf_cache`、既有 v4 数据、`.forget01-runtime/hf/datasets` 中的 WikiText-2 缓存。

先只读本地数据及 tokenizer 做 preflight，不加载 8B 权重：

```bash
bash scripts/launch_tofu_clue_v4.sh preflight
```

然后选择实际空闲 GPU；下例 `GPU=0` 只是占位，执行前确认。`TAG` 必须换新名称。

```bash
tmux new -s clue-f05
cd /data/unlearning/yichen/open-unlearning
export GPU=0 TAG=clue_f05_b7_run1
export LR=1e-6 EPOCHS=6 FULL_UA=0.65
export OPTIMIZER_DEVICE=cpu
bash scripts/launch_tofu_clue_v4.sh all
```

先四次 canonical circuit 定位，再逻辑分析，最后七问法训练。Ctrl+B 后 D 离开 tmux，任务继续。定位保存大量 writer activations，比 KLUE 显存/主存开销大；默认激活 CPU offload，未实测 8B 峰值，不承诺任意单卡都能跑。缺内存时先提供报错及卡容量，不要直接缩短序列导致数据变化。官方冲突分析是枚举实现，可能慢；日志在 solver.log，本适配没有更换算法。

定位结果可以复用来调整 LR 或轮数，不必再次定位：

```bash
export GPU=0 TAG=clue_f05_b7_run2
export LOCALIZATION=$PWD/results/tofu_clue_localization_clue_f05_b7_run1
export LR=1e-6 EPOCHS=20
bash scripts/launch_tofu_clue_v4.sh train
```

`PHASE_B=canonical` 可做单问法对照；`FIRST_STAGE_MASK=paper` 改为论文的第一阶段掩码。每次改变协议或参数使用新 TAG，不混写结果。

结果：`results/tofu_clue_forget05_v4_b7_<TAG>/periodic_eval.json`；终端日志为同名 `.log`。定位为 `results/tofu_clue_localization_<TAG>`。只有存在 `localization_manifest.json` 才算定位完成，只有存在 `run_completion.json` 才算训练正常完成。

```bash
grep EPOCH_EVAL results/tofu_clue_forget05_v4_b7_clue_f05_b7_run1.log
tail -n 20 results/tofu_clue_localization_clue_f05_b7_run1.log
```

## 验证范围

本次只进行 CPU 小模型功能测试、真实数据/七问法审计及脚本语法检查。GPU 定位与训练效果、真实显存峰值必须在服务器验证，不能把代码适配完成写成实验完成。
