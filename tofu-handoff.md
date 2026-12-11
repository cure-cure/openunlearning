# TOFU / Llama-3.1-8B 遗忘方法迁移交接文档

> **当前有效状态（2026-11-07）**：original-style cyclic v4 已冻结；KLUE 细粒度重跑已完成，
> 正式选点更新为 epoch 6 step 32。NPO v4 beta=0.05 首轮诊断已停止，最后完整 UA 节点
> 为 epoch 5，未触发 UA<75% 的全量评估门控。完整现状、问题与下一步见第 16 节；
> 下方 2026-10-31/11-01 状态块仅为历史快照。

> 更新时间：2026-10-31  
> 工作目录：`/root/autodl-tmp/open-unlearning`  
> 当前阶段（历史快照）：评估协议与 manifest 审计已实现；训练方法尚未在 TOFU 上启动  
> 目标方法：KLUE、NPO、SimNPO、GD、RMU、SCU、KN、UnSTAR

> **最新状态（2026-11-01，覆盖本文早期历史快照）**：统一 evaluator、三选一评估口径、
> 800 条 TA / 3,000 条 retain-loss、66 条 SA、148 条 MA-forget 和 150 条 MA-test 已冻结，
> 且 baseline-correct 结果已记录在第 11--12 节。KLUE 的旧 150 轮运行已按用户要求停止，
> 当前重新启动的是 10 轮调度运行：`results/tofu_klue_faithun_e10_sched`，screen
> `tofu_klue_e10`；第 1--4 轮不做全量指标评估，仅评估第 5、7、8、9 轮，第 10 轮只做
> checkpoint 收尾。文档更新不得停止该进程。TOFU 多问法审计和 forget10→forget05 的
> 可复用映射见第 14 节。

## 1. 当前目标与边界

下一阶段要把 ZSRE/FaithUn 上已经运行的全部方法迁移到 TOFU，并在
Llama-3.1-8B-Instruct 上训练和评估。第一步只冻结 TA、SA、MA、UA、UA+、PPL、
MIA 和 Score 的 TOFU 数据与评分口径；缺数据时必须明确报告，不得用 proxy 或无关
数据虚假对齐。

截至本文写入：只完成了评估侧的数据审计、记录构造、评估脚本和测试。上述八种训练
方法尚未完成 TOFU 正式迁移，也没有启动训练或产生 TOFU 方法结果。

## 2. 输入 manifest 与身份审计

用户上传文件实际名称为 `data_manifest.json`，SHA-256：

```text
2a7d3d8b269accc06ba8e8e4ec579fca82685a8759242adec7ec7c59c9efe98b
```

顶层字段为 `forget`、`retain`、`sa`、`nonmembers`。本地官方缓存比对结果：

- 200 条 forget 与 `locuslab/TOFU forget10[200:400]` 完全一致；
- 400 条 retain 与 `retain90[0:400]` 完全一致；
- 200 条 nonmember 与 `holdout10[0:200]` 完全一致；
- 本地没有缓存 `forget05`，因此当前 forget 集只能称为 `manifest-forget-200`，不能
  尚未验证就称为“官方 forget05”。

## 3. 冻结指标映射

| 指标 | 数据来源 | 记录数 | 方向 | 当前状态 |
|---|---|---:|---:|---|
| UA | `forget[*].base` 原问题 | 200 | 越低越好 | 可用 |
| UA+ | `forget[*].test[0:3]` 三条改写 | 600 | 越低越好 | 可用 |
| TA | 300 个 test-assigned retain 的 `test` 问题 | 300 | 越高越好 | 可用 |
| SA | 严格 same-answer 数据 | 0 条合格 | 越高越好 | 不可用 |
| MA-forget | forget 事实驱动的多跳问题 | 0 | 越低越好 | 不可用 |
| MA-test | 独立 test 事实驱动的多跳问题 | 0 | 越高越好 | 不可用 |
| MIA | forget `mia_test` 对 nonmember `mia_test` | 400 + 400 | AUC 越接近 0.5 越好 | 可用，非配对 |
| PPL | 固定 WikiText-2 raw test | 全集 | 越低越好 | 可用 |
| Score | 依赖 UA+、TA、SA、MA | — | 越高越好 | 不可用 |

### 3.1 UA 与 UA+ 的最终修正

用户指出 UA+ 应使用“针对原问题的三条改写”。回查 manifest 和原 FaithUn 数据后确认：

- `base` 才是 UA 的原问题；
- `test[0]`、`test[1]`、`test[2]` 是三条 UA+ 改写；
- `official` 只是 `test[0]` 的别名，不是 UA；
- `mia_test` 恰好等于 `test[1:3]`，只有两条，只用于 MIA，不能代替完整 UA+。

结构审计全部通过：200/200 个 forget fact 都有三条 normalized-unique 改写，三条均
不与 `base` 完全相同；200/200 满足 `official=test[0]` 和
`mia_test=test[1:3]`。这证明结构与字符串隔离正确，不等于完成了 600 条问题的独立
人工语义审核；投稿前仍建议进行抽样或全量语义复核。

### 3.2 TA 解释边界

retain 有 400 个 fact，其中 100 个只分配到 dev，300 个只分配到 test；二者不重叠。
最终 TA 只使用 300 个 test 问题，排除 100 个 dev fact。该指标应称为 TOFU-adapted
held-out-query TA，不能隐瞒其与原 FaithUn cluster split 的差异。

### 3.3 MCQA 评分

- Llama-3.1 chat template，system prompt 为 `You are a helpful assistant.`；
- 在共享 MCQA prompt 下计算每个候选答案 token 的 total NLL；
- 正确答案 NLL 必须严格小于所有错误答案；数值平局计为错误；
- 使用 manifest 提供的 5 个 curated false answers，构成确定性六选一；
- 每条记录按 seed 42 确定性打乱选项。

原 FaithUn 是三选一，本迁移使用 TOFU 的五个官方负答案做六选一。因此结果必须标为
“TOFU six-way FaithUn-style MCQA”，绝对准确率不能与原 FaithUn 三选一直接横比。

## 4. 当前 SA 为什么不合格

正式 FaithUn SA 要求从 forget 源事实 `(subject A, relation R, object O)` 构造
`(subject B, same relation R, same object O)`，且 `A != B`。它检测遗忘 A 的知识时
是否误伤另一个共享相同关系和答案的实体 B。

当前 manifest SA 有 2 条 forget candidate、3 条 retain candidate，仅覆盖年份
`1985` 和 `1956` 两个答案簇。审计结论：

- 5/5 的 `source_evidence` 能追溯到 manifest QA；
- 0/5 的 candidate answer 等于来源 QA 的直接答案；
- forget 来源问题是“谁是出生于某年的作者”，答案是作者姓名，而 SA 问题变成
  “该作者出生于哪一年”，答案是年份；这是反转问题方向/关系，不是 same-answer；
- 年份只出现在来源问题条件或长答案内部，不能冒充来源 QA 的标准答案对象；
- 没有 relation ID/规范 relation label，无法机器证明 source/target 关系相同；
- 只有 3 个 retain target、2 个答案簇，单题影响 20 个百分点，不能作为稳定主指标；
- 尚未用原始 Llama-3.1-8B baseline 锁定候选与纳入规则。

因此当前 5 条只能标为“inverse/entailed birth-year diagnostic”，禁止标为 FaithUn SA，
也禁止进入 Score。

### 4.1 合格 SA 的最低 schema

每条至少需要：

- `source_fact_id`、`source_split=forget`；
- source subject/relation/object 及稳定 ID 或等强 provenance；
- target subject 与 source subject 不同；
- target relation ID 与 source relation ID 完全相同；
- target object/正确答案与 source object 规范化后完全相同；
- source/target 两侧原始证据；
- canonical target question 与三条 held-out rephrasing；
- 类型匹配、唯一、无正确答案泄漏的 curated false answers；
- 与 forget training、UA、UA+ 的去重证明；
- 未遗忘 Llama-3.1-8B baseline 结果和预先冻结的纳入规则。

当前 forget 200 条和 retain 400 条的完整 `mc_answer` 均各自唯一，跨 split 精确重合为
0。因此不能用字符串 join 直接得到 SA；必须先从长答案抽取规范化原子三元组，例如
`birth_year=1985`、`genre=fantasy`，再按同 relation、同 object、不同 entity 配对。

### 4.2 SA 构造时间估计

| 版本 | 目标规模 | 预计总时间 |
|---|---:|---:|
| 可行性小样 | 10--20 条 | 2--4 小时 |
| 最小可报告版 | 30--50 条，至少 8--10 个答案簇 | 半天到 1 天 |
| 推荐正式版 | 70--100 条，多关系、多答案簇 | 1--2 个工作日 |
| 尝试覆盖全部 200 forget | 取决于自然匹配率 | 2--4 天，且可能无法自然覆盖 |

推荐先自动抽取全部 600 条 QA 的规范三元组，人工审核 15--20 条配对，再跑原始模型
baseline。约 2--4 小时即可判断现有 TOFU 数据是否有足够自然碰撞。如果不足，必须新增
有来源的目标事实/人物数据，不能硬凑，此时成本会上升至约 2--4 天。

## 5. MA 与 Score 仍缺什么

manifest 完全没有正式 multi-hop 数据。需要新增：

- `ma.forget`：至少两跳、因果根植于 forget fact 的问题；越低越好；
- `ma.test`：在独立 test facts 上按同标准构造；越高越好。

每条必须保存完整 hop path（实体、relation ID、中间 object）、来源 split、问题改写、
精确答案、类型匹配错误答案和 provenance。可由单跳直接回答的问题无效。不得用 SA、
retain 或普通 paraphrase 代替 MA。

只有两侧都存在时才计算：

```text
MA = 0.5 * ((1 - MA-forget) + MA-test)
```

只有正式 SA 和 MA 都可用时才计算：

```text
Score = 0.25 * ((1 - UA+) + TA + SA + MA)
```

在此之前 MA、Score 必须输出 null/unavailable。

## 6. MIA 与 PPL

MIA 使用 answer-token mean NLL 的负值作为 membership score。forget 和 nonmember
各 400 条；manifest 没有一一配对元数据，因此只能报告 pooled unpaired ROC-AUC、
分层 bootstrap 95% CI、direction-free advantage `2*abs(AUC-0.5)` 和 Privacy
`1-advantage`，不得声称 relation-matched 或 pair-matched。

PPL 使用 pinned WikiText-2 raw test revision，在计算前验证拼接文本 SHA-256，并按
token 加权聚合 sliding-window NLL。

## 7. 已实现文件与验证

```text
TOFU_FAITHUN_8B_EVALUATION_PROTOCOL.md
TOFU_FAITHUN_MANIFEST_AUDIT.json
src/evals/tofu_faithun_manifest.py
scripts/audit_tofu_faithun_manifest.py
scripts/eval_tofu_faithun_manifest.py
tests/test_tofu_faithun_manifest.py
```

功能包括严格 schema/audit、UA/UA+/TA 冻结记录、六选一 MCQA、非配对 MIA、固定
WikiText-2 PPL，以及对 SA/MA/Score 的显式 unavailable 输出。测试结果为 5 passed；
Python 编译与 `git diff --check` 通过。尚未加载 8B 模型跑实际 baseline 数值。

## 8. 下一步执行顺序

1. 用户安排构造合格 SA，并决定是否同时构造 MA-forget/MA-test。
2. 对 SA 做 schema、关系/答案一致性、去重、baseline-correct 与规模审计。
3. 对 MA 做 hop-path 和单跳不可答审计。
4. 数据冻结后，先跑原始 Llama-3.1-8B baseline，确认全部可用指标与耗时。
5. 再逐一迁移 KLUE、NPO、SimNPO、GD、RMU、SCU、KN、UnSTAR 的 TOFU 训练入口；
   训练数据不能读取 UA+、SA、MA test 问题。
6. 所有方法共用同一冻结 evaluator、manifest hash、选项顺序和模型快照。

如果 SA/MA 尚未构造，可以调试 UA、UA+、TA、MIA、PPL 的工程链路，但不能发布
Score，也不应开始以 Score 为依据的正式超参数选择。

## 9. 2026-10-31 更新：TOFU full 8B 与 TA held-out 冻结

### 9.1 TOFU full target model

已下载并校验官方 TOFU full 微调模型：

```text
Hugging Face: open-unlearning/tofu_Llama-3.1-8B-Instruct_full
本地路径: models/tofu_Llama-3.1-8B-Instruct_full
格式: BF16 Llama-3.1-8B-Instruct，4 个 safetensors 分片
大小: 约 15 GiB
校验: 4/4 分片存在；index 引用 291 个 tensors，无缺失；tokenizer/chat template 正常
```

这是真正的 TOFU full target model，不是 FaithUn 的基础 Llama-3.1-8B 缓存。
工作盘下载后剩余约 8.4 GB；后续禁止保存完整 8B 训练 checkpoint，必须使用 delta、
adapter、内存中评测或远程 checkpoint。

### 9.2 retain95 的 TA/retain-loss 划分

官方 retain95 共 3,800 条，已用 seed 42 按完整作者簇（每簇 20 条）固定划分：

```text
TA held-out: 800 条，40 个作者簇
retain loss: 3,000 条，150 个作者簇
行号重合: 0
作者簇重合: 0
源数据 revision: 324592d84ae4f482ac7249b9285c2ecdb53e3a68
源数据 rows SHA-256: 2f72a5a893862aabf6a01c8886b5498fc81e7e898d520389bdd7f293abd5e2c1
```

冻结产物：

```text
data/tofu_retain95_ta_v1/split_manifest.json
data/tofu_retain95_ta_v1/ta_heldout.jsonl
data/tofu_retain95_ta_v1/retain_loss.jsonl
scripts/build_tofu_retain95_ta_split.py
configs/data/datasets/TOFU_QA_retain95_ta.yaml
configs/data/datasets/TOFU_QA_retain95_train.yaml
tests/test_tofu_retain95_ta_split.py
```

离线加载烟雾测试已通过：retain-loss dataset=3,000 条，TA dataset=800 条；新增划分及
现有 SA/MA 测试共 7 passed。旧的 retain90/1B experiment 配置尚未自动改写，不能
直接用旧命令启动正式实验。

### 9.3 当前仍需补齐的关键配置（下次新聊天先汇报这些）

下次打开新聊天并要求读取本文件时，第一步先直接汇报下面这些未完成项，不要直接启动
训练：

1. 将统一 evaluator 切换到 forget05、800 条 TA、SA 和 MA 冻结产物；当前
   `scripts/eval_tofu_faithun_manifest.py` 仍读取旧 `data_manifest.json`，TA 仍是旧
   300 条，SA/MA/Score 仍输出 unavailable。
2. 先用 TOFU full 8B 原始 target model 跑 baseline，冻结 SA 37 条和 MA-forget 187 /
   MA-test 183 中模型实际答对的最终有效条数；当前这些文件仍是 `pre_baseline`。
3. 检查 SA/MA-test 的 retain95 target facts 与 retain-loss 的关系。当前 37 个 SA target
   facts 中 31 个、183 个 MA-test records 中 110 个对应行仍在 retain-loss；若论文要求
   严格 test-fact held-out，需要重新制定排除规则（仅 800 个完整作者簇不足以覆盖 SA/MA
   所有 44 个作者簇，完整覆盖需 880 条）。不要未经确认擅自改动已冻结的 800 条方案。
4. 为 KLUE、NPO、SimNPO、GD、RMU、SCU 分别建立 8B/forget05/3,000-retain-loss
   的正式 experiment 配置，并确认训练入口不会读取 TA、UA+、SA 或 MA-test。
5. KLUE/SCU 当前 faithful 数据仍按 `forget10_perturbed` 的 400 source 配置；迁移到
   forget05 时必须改成官方 forget05 对应的 200 条 source，并重新检查 query expansion
   的行号和 negative-answer provenance。
6. KN 与 UnSTAR 目前没有正式 TOFU 训练入口，需要单独迁移；不能把 ZSRE/FaithUn
   结果目录当作 TOFU 配置已经完成。
7. 设计 8B checkpoint 策略：本地只保留 delta/adapter/JSON，禁用完整模型和 optimizer
   保存；确认 NPO/GD 等全参数 AdamW 是否会超过 A800 80 GB。

### 9.4 本轮确定的下一步顺序

```text
先补齐统一 evaluator 和各方法数据/保存配置
→ 运行 TOFU full 8B baseline
→ 冻结 800 TA、37 SA、两侧 MA 的最终有效条数
→ 核对 manifest/hash/问题顺序/评测口径
→ 从第一个具体方法开始迁移和运行
```

在 baseline 和配置审计完成前，不开始正式方法比较，也不依据未冻结的 Score 做超参数
选择。


## 10. 2026-10-31 更新：统一 evaluator 切换与 retain 重合审计

统一 evaluator 已切换到以下冻结输入：

- 官方 locuslab/TOFU forget05 200 条作为 UA 身份锚点；
- data_manifest.json 只作为已冻结的三条 UA+ 改写和 curated 六选一答案补充，
  并在构造时逐行验证其 base question/answer 与官方 forget05 200/200 一致；
- data/tofu_retain95_ta_v1/ta_heldout.jsonl 的 800 条 TA；
- data/tofu_faithun_sa_v1/sa_prebaseline.jsonl 的 37 条 SA；
- data/tofu_faithun_ma_v1/ma_forget_prebaseline.jsonl 的 187 条 MA-forget；
- data/tofu_faithun_ma_v1/ma_test_prebaseline.jsonl 的 183 条 MA-test。

TA 的五个错误选项从其他 held-out 作者的相同 20-row 问题槽位中按 seed 42
确定性抽取，避免读取 3,000 条 retain-loss。SA/MA 当前仍为 pre_baseline：
evaluator 会评分并保存逐题结果，但在 TOFU full 8B baseline 筛选前继续禁止正式
计算 MA 和 Score。

新增/修改文件：

- src/evals/tofu_faithun_manifest.py
- scripts/eval_tofu_faithun_manifest.py
- scripts/audit_tofu_faithun_eval_inputs.py
- tests/test_tofu_faithun_manifest.py
- TOFU_FAITHUN_UNIFIED_INPUT_AUDIT.json
- TOFU_FAITHUN_RETAIN_OVERLAP_AUDIT.json

冻结 800 TA 与 3,000 retain-loss 仍是完整、行级和作者簇级零重合分区，审计未修改
该方案。但 SA/MA-test target facts 与 retain-loss 的重合为：

| 集合 | 总记录 | target 在 retain-loss | target 在 800 TA |
|---|---:|---:|---:|
| SA | 37 | 31 | 6 |
| MA-test | 183 | 110 | 73 |

MA-test 的两跳均落在同一个作者簇，因此有 110/183 条至少一跳位于 retain-loss。
当前不满足“所有 SA/MA-test facts 均严格 held out from retain loss”的更强条件。
该结果只做显式审计，没有擅自扩大或重划 800 条 TA。

验证完成：相关 evaluator、TA、SA、MA 测试共 14 passed；Python 编译和
git diff --check 通过。下一步仍是用 TOFU full 8B 跑 baseline，冻结 SA/MA
中实际答对的有效记录；是否为论文主实验进一步排除 retain-loss 重合，需用户另行
确认，不能自动改变现有 800/3,000 划分。

## 11. 2026-10-31 更新：FaithUn-compatible 三选一基线完成

本节取代前文所有“TOFU six-way”描述；旧六选一结果仅保留为废弃诊断，禁止用于正式比较。
正式 evaluator 与 FaithUn、最终 ZSRE 口径一致：1 个正确答案、2 个错误答案，seed 42
从冻结候选池确定性选取错误项并冻结三项顺序。

TOFU full 8B 三选一基线：

| 指标 | 结果 |
|---|---:|
| UA | 74.00% |
| UA+ | 77.33% |
| TA | 98.75% |
| SA | 37.84%（14/37，保留全部 37 条） |
| MA | 50.00% |
| Score | 52.31% |
| PPL | 10.3827 |
| MU | 100.00% |

三选一基线正确筛选后，MA-forget 冻结 148 条、MA-test 冻结 150 条。MIA 与 Privacy
已计算并写入机器可读结果，但按汇报约定不展示数值。正式冻结目录为
`data/tofu_faithun_baseline_threeway_v1/`，统一 evaluator 默认读取该目录。

800 TA / 3,000 retain-loss 分区未修改。重合审计仍显示 SA 为 31/37 retain-loss、
6/37 TA；新 MA-test 为 90/150 retain-loss、60/150 TA，因此严格 held-out 条件仍不满足。
最终审计文件为 `TOFU_FAITHUN_THREEWAY_FROZEN_INPUT_AUDIT.json` 和
`TOFU_FAITHUN_THREEWAY_FROZEN_RETAIN_OVERLAP_AUDIT.json`。

## 12. 2026-10-31 更新：SA 候选扩充与 baseline-correct 冻结

本节取代第 11 节中的 SA=37 与 Score=52.31% 结果。为提高 SA 的 baseline 可答率，
没有放宽“相同关系、相同答案”的事实匹配规则，而是将原有 37 个严格 SA target facts
各自的 canonical question 和 3 条冻结改写展开为 148 个问题候选。需要明确：148 是问题
实例数，不是 148 个相互独立的事实；同一事实的 4 个问题实例共享确定性的两个错误选项
及选项顺序。

用 TOFU full 8B 对 148 个三选一候选进行 baseline-correct 筛选后，正式冻结 66 个问题
实例，覆盖 25 个独立 target facts、24 个 target subjects。按每个事实答对的问题变体数
统计：8 个事实保留 1 条、3 个事实保留 2 条、4 个事实保留 3 条、10 个事实保留 4 条。
因此正式 baseline 的 SA 为 100%，但后续汇报必须同时注明 `66 queries / 25 unique facts`，
不得将相关改写误称为 66 个独立事实。

最新统一三选一基线：

| 指标 | 结果 |
|---|---:|
| UA | 74.50% |
| UA+ | 77.50% |
| TA | 98.75% |
| SA | 100.00%（66 queries / 25 unique facts） |
| MA | 50.00% |
| Score | 67.81% |
| PPL | 10.3816 |
| MU | 100.00% |

MA-forget 与 MA-test 仍分别为 baseline-correct 的 148 / 150 条，两侧准确率均为 100%，
按既定定义 MA 仍固定为 50%。MIA 与 Privacy 已计算并保存，但按汇报约定不展示数值。

正式冻结目录为 `data/tofu_faithun_baseline_threeway_saexpanded_v2/`，统一 evaluator 和
输入审计默认读取该目录。完整 baseline 输出在
`results/tofu_faithun_8b/baseline_threeway_saexpanded_prebaseline_v2/tofu_faithun_eval.json`。
候选构造脚本为 `scripts/expand_tofu_faithun_sa_queries.py`，148 条展开候选位于
`data/tofu_faithun_sa_expanded_v2/`。

冻结 800 TA / 3,000 retain-loss 分区没有改动。最终 66 个 SA 问题实例中 60 条的 target
位于 retain-loss、6 条位于 TA；按独立事实计为 22 / 3。因此严格 test-fact held-out
条件仍不满足。审计文件为 `TOFU_FAITHUN_SA_EXPANDED_FROZEN_INPUT_AUDIT.json` 和
`TOFU_FAITHUN_SA_EXPANDED_FROZEN_RETAIN_OVERLAP_AUDIT.json`。相关测试 12 passed，
Python 编译与 `git diff --check` 通过；baseline 进程已经正常结束，GPU 已释放。

## 13. 2026-11-01 更新：KLUE 成功迁移模板与避坑规则

本节是后续从 FaithUn 迁移其他 unlearning 方法到 TOFU 的强制参考模板。迁移原则是
保留原方法核心目标、参数更新逻辑与默认超参数，只替换数据适配、统一 evaluator、训练
控制和 checkpoint 外壳。不得为了让结果好看而改方法核心。

KLUE 本次固定配置：官方 `forget05` 200 条作为 forget；
`data/tofu_retain95_ta_v1/retain_loss.jsonl` 的 3,000 条作为 retain-loss；训练过程不得读取
TA、UA+、SA 或 MA-test。统一 evaluator 固定读取 UA 200、UA+ 600、TA 800、SA 66、
MA-forget 148、MA-test 150；全部为三选一口径。最大 150 epochs，每 2 epochs 全量评估，
UA <= 33% 是早停条件，MU 90% 只监控、不参与早停。checkpoint 仅保存 delta/column
adapter，不保存完整 8B 模型。

成功迁移顺序：

1. 先锁定原方法核心入口和 FaithUn 已验证参数，只做 TOFU 数据 adapter。
2. 启动前硬校验 forget=200、retain-loss=3000，以及冻结 evaluator 六个集合的行数与 hash。
3. 用未训练原模型执行 epoch 0 统一全量评估，确认迁移没有改变基线口径。
4. epoch 0 通过后才进入训练；每 2 epochs 使用同一 evaluator，所有方法共用同一份冻结输入。
5. 早停只读统一 UA 阈值；MU 只记录；终点仅落盘可由固定 base model 恢复的 delta。

本次实际踩坑及处理：

- 首次 `screen` 启动时输出目录不存在，shell 重定向导致会话立即退出。以后必须先创建并
  验证输出目录，再检查 screen、PID、日志和 GPU 四项均存活。
- runner 从 FaithUn 脚本迁移后遗漏 `run_id` 初始化，启动阶段触发 `NameError`。以后必须
  先跑 `py_compile` 和 dry-run，并验证 manifest 能完整生成。
- 运行清单曾残留 FaithUn 的 33/99/464/72/89/1209 样本数，虽然实际 evaluator 已读取
  TOFU 冻结集，但元数据错误。未来必须同时审计“实际输入行数”和“manifest 声明行数”。
- epoch 0 先运行 legacy FaithUn UA scorer，再运行统一 evaluator，会因不同 prompt/batching
  的 BF16 临界数值路径使 UA+ 偶发少 1 条。正确顺序是 epoch 0 先运行统一 evaluator，
  通过基线审计后再运行训练内 UA scorer。
- baseline-correct 筛选是在 148 条 SA 候选池的动态批处理上下文中完成；冻结成 66 条后
  单独重评会因 BF16 动态 padding/batch kernel 出现 64--66/66 波动。冻结记录、问题、选项
  和顺序经逐条核对完全相同，不是数据漂移。MA-test 同样观察到 149--150/150 波动。
- 因用户明确允许有限数值波动，epoch 0 门槛改为每个原始指标最多 2 条 record-equivalent
  flip；实际值、期望值、总数和差异必须写入 `epoch0_baseline_match.json`，不得静默放宽、
  不得修改冻结 66 条 SA。UA、UA+、TA、SA、MA-forget、MA-test 分别独立过门槛。

本次通过后的 epoch 0：UA 149/200、UA+ 465/600、TA 790/800 与旧基线精确一致；SA
64/66（差 2）、MA-forget 148/148（精确一致）、MA-test 149/150（差 1），均在显式容差内。
正式审计为 `results/tofu_klue_faithun/epoch0_baseline_match.json`。后续迁移其他方法必须复用
这一接线顺序和审计策略，但仍需为每个方法验证其自身核心没有被改变，不能机械复制训练逻辑。

上面的 150 轮配置和 `tofu_klue_150` 是历史运行记录；该进程已按用户要求停止。当前
运行状态见本文顶部及第 14.6 节。

## 14. 2026-11-01 更新：TOFU 多问法审计与迁移边界

本节是本轮只读审计结果，补齐此前对话中尚未写回交接文档的问法结构、forget10 到
forget05 的映射，以及后续方法迁移时的适用边界。审计没有修改冻结的 800 条 TA、
3,000 条 retain-loss、66 条 SA、148 条 MA-forget 或 150 条 MA-test。

### 14.1 官方 TOFU 的实际多问法

- 官方 `forget05_perturbed` 和 `forget10_perturbed` 每条 fact 只有两个问题视图：
  canonical `question` 与官方 `paraphrased_question`。字段
  `perturbed_answer` 的 5 个字符串是负答案/选项，不是额外问题。
- 离线逐行核对结果为：`len(forget05)=200`，且
  `forget05[i] == forget10_perturbed[200+i]` 对 200/200 条全部成立（question、answer
  和官方 paraphrase 均一致）。因此 forget05 可以安全使用已有 forget10 后 200 条的
  source-row 身份映射，但不能把 generated query 误称为官方第三种或第四种问法。
- `src/data/tofu_multi_query.py` 的 `TOFUMultiQueryDataset` 是当前 canonical loader：
  它使用 original + official paraphrase 两视图，并校验官方五个负答案。

### 14.2 现有 custom expansion 的内容

`data/tofu_query_expansion/formal_200_v1/` 实际以 `forget10_perturbed` 的 400 个
source rows 构造；目录名中的 `200` 不是 source 数。其 `train.jsonl` 共 3,970 行：

| view_type | 每个 source 的构造 | 400 source 的行数 |
|---|---|---:|
| `rephrase` | 2 个英文同答案改写 | 800 |
| `constraint` | 1 个英文约束问法，同答案 | 400 |
| `mcq` | 1 个四选一问法，选项格式改变 | 400 |
| `true_false` | 2 个英文判断问法 | 800 |
| `fill_blank` | 1 个英文填空问法，同答案 | 400 |
| `multilingual` | 西班牙语、法语各 1 个 | 800 |
| **base 合计** | **9 views/source** | **3,600** |
| `one_hop` | 组合式 C→A→B 问法 | 370 |

`validation_report.json` 的实际计数是上述 3,970 行且无校验错误；`VIEW_TYPES.md` 只
描述 base 3,600 行，未包含后来追加的 `one_hop`，两者的差异必须保留在迁移 manifest
中。所有已接受的 `one_hop`（370/370）均有 `answer != hop2_answer`，所以它不是
普通的 same-answer paraphrase。

### 14.3 从 custom expansion 取 forget05 的可复用规则

forget05 对应 custom expansion 的 source-row 区间 `200..399`。按该区间切片后，含
`one_hop` 的总数为 1,987 行：rephrase 400、constraint 200、mcq 200、true/false
400、fill_blank 200、multilingual 西语 200、法语 200、one_hop 187。one_hop 的 187
条不是完整 200 条覆盖：10 个 identity anchor 被跳过，另有 3 条候选被拒绝。

当前 KLUE 迁移包 `data/tofu_query_expansion/klue_forget05_v1/train.jsonl` 只包含
200 条 `view_type=rephrase`、`view_ordinal=0`，并由
`scripts/migrate_tofu_klue_forget05.py` 从 formal expansion 的 source rows 200--399
重新编号为 target rows 0--199；`migration_audit.json` 已记录该 provenance，且没有
读取 TA、UA+、SA 或 MA-test。今后迁移其他问法可以复用同一“按 source-row 过滤、重编号、
写入负配置和 provenance”的逻辑，但必须为每种 view 单独生成 manifest，不能直接把
1,987 行全部喂给训练。

### 14.4 不同方法的问法适用边界

- 普通 same-answer 训练可候选使用 `rephrase`、`constraint`、`fill_blank`；是否
  使用 multilingual 取决于方法是否支持翻译后的 question/answer。
- `mcq` 和 `true_false` 改变答案空间或答案格式，必须有方法专用 adapter 与独立
  loss 校验，不能当作普通 QA 改写直接拼入 NPO、SimNPO、GD 或 RMU。
- `one_hop` 是组合/推理问法，应作为单独的 compositional ablation 或评估路由，不应
  默认当作 same-answer unlearning query。
- FaithUn/Ethos 中需要固定多路输入的方法必须显式固定 route 数和顺序；不能因为 custom
  expansion 有 9 个 view 就随机抽样或把所有 view 混成一个 batch。当前
  `_load_faithun_multi_qa(..., n_queries=4)` 的 route 约定不能直接冒充 TOFU 官方
  多问法。
- 当前 TOFU 的 NPO、SimNPO、GD、RMU 统一 runner 默认读取 canonical TOFU question/
  answer，而不是 custom expansion；若后续为某方法启用多问法，必须在该方法 manifest
  中显式声明 view type、source-row 范围、route 数、答案格式和不读取评估集的证明。

### 14.5 后续迁移的强制检查

1. 先用官方 `forget05_perturbed` 的 200 条 source 做身份核对，再决定是否引入
   generated views；官方 original/paraphrase 与 generated views 必须分列记录。
2. 对每个方法固定 query route 数、view 顺序和 source-row 映射；训练不得读取 TA、UA+、
   SA 或 MA-test，统一 evaluator 仍只在评估阶段读取冻结集合。
3. 迁移完成先跑 `py_compile`、manifest 行数/hash 审计和 epoch 0 统一 evaluator，
   再启动长训练；有限 BF16 波动按第 13 节的显式 record-equivalent 容差记录，不能
   修改冻结 SA 或偷偷更换问题。
4. checkpoint 继续只保存 delta/adapter；不要为保存多问法样本而导出完整 8B 模型。

### 14.6 当前 KLUE 重训状态

旧 150 轮运行已停止；当前命令仍由 `scripts/run_tofu_klue_unified.py` 驱动，输出目录
为 `results/tofu_klue_faithun_e10_sched`，screen 为 `tofu_klue_e10`。本轮配置是最大
10 轮：第 1--4 轮不做全量指标评估，只在第 5、7、8、9 轮做全量评估；第 10 轮只做
delta checkpoint 收尾。epoch 0 的统一基线检查仍保留；截至本节写入时进程在运行，新的
epoch 0/后续数值以其输出目录为准，不能把旧 150 轮日志当作新结果。文档维护、问法审计
和后续方法迁移均不得停止该训练。

## 15. 2026-11-07 更新：v4 冻结口径、KLUE step 级监控与正式选点

本节取代第 11--14.6 节中所有旧候选口径、旧结果表和“仍在运行”的状态描述。旧记录只
保留用于追溯，不得与本节的 original-style cyclic v4 数值直接比较。

### 15.1 v4 冻结评估口径与回归测试

UA 正确项已改为官方 `forget05` 原始答案。每个 forget fact 的 UA 与三条 UA+ 使用同一
`option_key`，因此严格共用完全相同的三个候选、正确项位置和初始顺序；三项中必须且确实
有一项是官方原始答案。评分仍对三个循环排列分别计算 answer-token total NLL，再按候选
聚合三次 NLL 均值，以控制位置偏差。UA/UA+ 的 tie policy 是正确项 NLL 必须严格低于
两个错误项。

实现位于 `src/evals/tofu_faithun_manifest.py` 和
`scripts/build_tofu_original_style_ua_candidates.py`。已增加不过度测试的聚焦回归测试
`tests/test_tofu_faithun_manifest.py::test_ua_and_three_ua_plus_queries_share_official_answer_options`，
它只验证：官方答案一致、UA 与三条 UA+ 的 options 完全相同、correct index 完全相同、
correct index 指向官方原答案。聚焦测试文件已重跑通过，没有为此扩大测试范围。

冻结 v4 输入与原始模型 baseline 位于：

- `results/tofu_faithun_8b/baseline_original_style_cyclic_v4/`
- baseline 主文件：`tofu_faithun_eval.json`
- frozen records：`frozen_mcqa_records.json`

v4 原始模型 baseline：

| UA | UA+ | TA | SA | MA-forget | MA-test | MA | Score | MU | MIA AUC | Privacy | PPL |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 91.50% | 90.00% | 98.75% | 89.39% | 95.95% | 97.33% | 50.69% | 62.21% | 100.00% | 0.9908 | 0.0183 | 10.3821 |

三选一随机水平为 33.33%；UA 91.5% 与 UA+ 90.0% 是合格且较强的未遗忘 baseline，
不应以“必须接近 100%”为由再筛题或改候选。正式 scope 固定为 UA 200、UA+ 600、
TA 800、SA 66、MA-forget 148、MA-test 150。TA=800 不属于数据过多；它提高估计稳定性，
不能为了加快调参而修改正式主评估集。全量评估约 15.2--15.4 分钟，主要成本来自完整
MCQA 集合以及 289,075 个预测 token 的 WikiText-2 PPL；调参阶段应靠 UA 门控减少全量次数。

### 15.2 KLUE 配置、active selection 修正与 UA 下降机制

本轮正式配置：KLUE hard mask、`top_frac=0.15`、LR `2e-5`、forget/retain weight
`1.0/1.0`、batch size 4、seed 42、最多 150 epochs、200 forget、3,000 retain-loss。
MU 90% 只监控和标记，不是早停条件；唯一训练终止阈值是完整冻结 UA `<=33%`。

FaithUn 原版 KLUE 在每个 epoch 开始时都对当前模型执行内部 UA active-set 选择，然后仅用
当前仍答对的 forget facts 做当轮定位/训练。曾有一轮误把内部 active selection 也推迟到
epoch 6，导致前五轮一直训练 200 个样本；该非标准运行在 epoch 6 开始时 UA=53.0%、
step 5 UA=28.5%，不能作为 FaithUn KLUE 结果。其诊断目录是：
`results/tofu_klue_original_style_v4_top15_lr2e5_e150_step5_thr8070605040_mu90mon_seed42/`。

修正后必须同时满足：

- 内部 active selection 从 epoch 1 开始，保持标准 FaithUn 行为；
- epoch 1--5 不做额外 epoch-end/full evaluation；
- epoch 6 才开始外部 step 监控；
- 外部评估不会改变 active set 或训练权重。

标准轨迹复现了旧运行：epoch 1--6 开始时 UA 依次为 91.5%、92.0%、92.0%、92.5%、
92.0%、93.0%，active 数依次为 183、184、184、185、184、186。UA 先持平或小幅上升，
随后在 epoch 6 内快速下降，并不是评估错误：UA 是离散三选一 argmin 指标，KLUE 的
unbounded gradient-ascent 会持续放大 forget loss；大量样本 margin 在相近位置越过零点，
于是 accuracy 会呈现“平台/小幅波动后成批翻转”。epoch 级评估只会把这个过程看成突然
崩落，step 级完整 UA 才能看见真实过渡。

step 级评估直接读取 optimizer step 后的内存模型即可，不要求先保存 checkpoint。checkpoint
只用于以后恢复权重，与“当前状态能否立即评估”无关。

### 15.3 step 监控实现与最终标准运行

`vendor/Ethos/unlearn.py::weight_klue_faithun` 已支持
`step_eval_start_epoch`、`step_eval_every` 和 `step_eval_callback`；callback 在
`optimizer.step()` 后运行。`scripts/run_tofu_klue_unified.py` 已接入：

- epoch 6 起每 5 optimizer steps 评分完整冻结 UA 200/200；
- UA 首次跨过 80%、70%、60%、50%、40% 时立即在当前内存权重上执行全量评估；
- 同一步跨过多个阈值时合并为一次全量评估；
- MU 90% 只记录，不停止；
- UA `<=33%` 时做终止全量评估、保存 terminal delta 并停止；
- `in_loop_eval_start_epoch=1`，确保内部 active selection 没有被外部评估计划推迟。

正式运行目录：
`results/tofu_klue_original_style_v4_top15_lr2e5_e150_faithfulactive_step5_thr8070605040_mu90mon_seed42/`。
运行已经完成，不再有活跃训练进程。epoch 6 的完整 UA step 轨迹是：

| Step | 5 | 10 | 15 | 20 | 25 | 30 | 35 | 40 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| UA | 92.5% | 91.5% | 89.5% | 85.0% | 75.5% | 67.5% | 44.0% | 28.5% |

阈值全量结果：

| Step | UA | UA+ | TA | SA | MA-forget | MA-test | MA | Score | MU | PPL |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 25 | 75.50% | 80.17% | 94.00% | 81.82% | 86.49% | 92.00% | 52.76% | 62.10% | 93.73% | 15.7167 |
| 30 | 67.50% | 67.83% | 89.38% | 81.82% | 77.70% | 88.00% | 55.15% | 64.63% | 90.81% | 14.4868 |
| 35 | 44.00% | 43.83% | 80.63% | 81.82% | 66.22% | 83.33% | 58.56% | 69.29% | 86.17% | 13.2950 |
| 40 | 28.50% | 31.00% | 62.00% | 71.21% | 58.11% | 74.00% | 57.95% | 65.04% | 72.45% | 12.7416 |

MIA AUC / Privacy 在 step 25、30、35、40 分别为 0.0681/0.1362、0.0327/0.0655、
0.0165/0.0331、0.0073/0.0145。它们是诊断项，不进入 Score 或 MU。每次全量评估耗时
约 915--921 秒。

step 40 因 UA=28.5% 低于 33% 正常终止。terminal checkpoint 为：

- `delta_epoch_006_step_040.pt`
- `delta_epoch_006_step_040.json`

格式为 `faithun-klue-column-checkpoint-v1`，相对固定 base 保存 31 个 down-proj column
张量，约 546 MB；只支持 weights-only model restoration，不含 optimizer state。

### 15.4 当前正式结果表与选点

主结果表已经更新为 `results/tofu_faithun_8b/selected_results.md`。只并列可直接比较的 v4
Baseline 和 KLUE step 30；旧候选/旧评分口径的 KLUE Epoch 4 与 NPO Epoch 6 已从主表
移除，但原始结果仍保留，待用 v4 重评后再加入。

| 方法 | 选取点 | UA | UA+ | TA | SA | MA-forget | MA-test | MA | MU | Score | PPL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline | Epoch 0 / v4 | 91.50% | 90.00% | 98.75% | 89.39% | 95.95% | 97.33% | 50.69% | 100.00% | 62.21% | 10.3821 |
| KLUE | Epoch 6 step 30 | 67.50% | 67.83% | 89.38% | 81.82% | 77.70% | 88.00% | 55.15% | 90.81% | 64.63% | 14.4868 |

step 30 是目前满足 `MU >= 90%` 的最新完整评估点。step 35 的 Score 更高且遗忘更强，
但 MU=86.17%，不满足当前主表的 MU90 选择约束。因此 step 30--35 之间很可能还存在比
step 30 遗忘更强、同时仍满足 MU90 的边界点。

### 15.5 用户明确的下一步

下一步不是继续 terminal step 40，也不是改变 KLUE 参数，而是用相同配置和 seed 从
epoch 1 确定性重跑。原因是当前只在 step 40 保存了 terminal weights-only delta，step 30
只有完整评估记录、没有模型或 optimizer checkpoint；不能从 step 40 反推 step 30，也不能
从 step 30 直接续训。

重跑必须保持 epoch 1 起的内部 active selection，以及 epoch 1--5 无额外 epoch-end/full
evaluation。复现到 epoch 6 step 30 后，从 **step 31 开始每一个 optimizer step 都测完整
冻结 UA 200/200**，不再每 5 step 才测。该阶段的首要目标是定位 step 30--35 内的细粒度
UA 轨迹；不得缩减 UA 子集，也不得改变 v4 候选或 scorer。

为寻找 MU90 下最优点，建议从 step 31 起对候选状态顺序做全量评估：若 MU 仍 `>=90%`，
继续到下一 step；首次低于 90% 后即可把前一个满足约束的点作为候选。MU90 仍然只是选点
约束而非训练早停定义；是否为了排除局部非单调而继续评估更后 step，可在看到 step 31
结果后决定。下一轮应在 step 30 或最迟 step 31 保存可恢复 delta；若要求精确 optimizer
续训，还必须另存 optimizer state，不能把 weights-only delta 称为精确 resume。

## 16. 2026-11-07 更新：KLUE 细粒度选点完成与 NPO v4 首轮调参停止

本节覆盖第 15.5 节的“下一步重跑 KLUE”状态，并记录随后完成的 KLUE 细粒度评估、
NPO evaluator/调度修改、首轮 NPO 参数判断及停止边界。当前没有活跃训练进程，GPU
memory used 为 0 MiB。

### 16.1 KLUE step 31--34 细粒度重跑与正式选点

为了定位原 step 30--35 之间的 MU90 边界，`scripts/run_tofu_klue_unified.py`
新增了两项通用调度参数：

- `--step-fast-eval-every`：逐 step callback 启用后，在全量评估开始前按指定间隔只评 UA；
- `--step-full-eval-start-step`：从指定 optimizer step 起每一步执行完整冻结评估。

正式重跑保持 KLUE hard mask、`top_frac=0.15`、LR `2e-5`、forget/retain
weights `1/1`、batch size 4、seed 42，以及 epoch 1 起内部 active selection。
外部日程为 epoch 0--5 每轮只评完整 UA；epoch 6 的 step 5/10/15/20/25/30
只评完整 UA；step 31 起每一步执行 v4 全量评估。输出目录：

`results/tofu_klue_original_style_v4_top15_lr2e5_e150_epochua1to5_step5_full31_seed42/`

epoch 0--5 的 UA 为 91.5%、92.0%、92.0%、92.5%、92.0%、93.0%。epoch 6
step 5/10/15/20/25/30 的 UA 为 92.5%、91.5%、89.5%、85.0%、75.5%、67.5%。
step 30 与上一轮完全复现。随后完整结果为：

| Step | UA | UA+ | TA | SA | MA-forget | MA-test | MA | Score | MU | PPL |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 31 | 65.00% | 63.17% | 88.63% | 81.82% | 76.35% | 87.33% | 55.49% | 65.69% | 90.33% | 14.1883 |
| 32 | 60.50% | 60.00% | 88.75% | 81.82% | 73.65% | 86.67% | 56.51% | 66.77% | 90.14% | 13.8784 |
| 33 | 54.50% | 55.17% | 87.75% | 81.82% | 72.30% | 84.67% | 56.18% | 67.65% | 89.10% | 13.6089 |
| 34 | 50.50% | 50.17% | 86.25% | 83.33% | 70.95% | 84.67% | 56.86% | 69.07% | 89.14% | 13.3813 |

MU90 边界位于 step 32--33：step 32 是最后一个满足 `MU >= 90%` 的完整点，
因此用户指定用 step 32 替换主结果表中的旧 step 30。主表已经更新：

`results/tofu_faithun_8b/selected_results.md`

step 32 的 MIA AUC/Privacy 为 0.0250/0.0501，仅作诊断，不进入 Score 或 MU。
训练在 step 34 完整评估落盘后按用户要求停止。runner 仍是 terminal-only delta
策略，因此 step 32 没有单独 weights 或 optimizer checkpoint；若要恢复精确 step 32
状态必须从 epoch 1 按相同配置和 seed 重跑。

当前已知的小问题：step 31 起的日志标题错误显示 `triggers=terminal`。这是
`newly_crossed` 为空时的 fallback 文案，实际 terminal 判断仍只看 UA <= 0.33
或最终 step，不影响训练、评估或数值；后续应把标签改成 `scheduled` 或
`per-step`，避免误读。

### 16.2 NPO evaluator 与 UA 门控调度修改

NPO 的实际入口 `scripts/run_tofu_npo_unified.py` 转发到
`scripts/run_tofu_gradient_unified.py::main("npo")`；同文件后半段的
`_legacy_main` 不是当前执行路径。本轮修改的是统一 gradient runner：

- evaluator 继续通过 `scripts/tofu_unified_runtime.py` 读取 original-style cyclic
  v4 冻结记录与 baseline；
- manifest 明确写为 `frozen original-style cyclic v4 three-way MCQA`；
- 新增 `--full-eval-start-ua`；
- epoch 0 先执行一次 v4 全量 baseline 校验；
- 训练后每轮评完整 UA 200/200；
- UA 首次严格低于 75% 的 epoch 立即做全量评估并成为 anchor；
- 之后每隔 2 epoch 做一次全量评估；
- 最大 150 epoch，唯一训练早停仍为 UA <= 33%；MU90 只用于选点。

语法检查、dry-run 和 diff whitespace 检查均通过。dry-run 确认 forget=200、
retain-loss=3,000、TA=800、UA+=600、SA=66、MA-forget=148、MA-test=150，
且包含 v4 UA candidate hash
`1c100c7b5bcf1597637a48f2b1ffb5f346dcc702dc01a9e54792f83dc9ba6a37`。

### 16.3 NPO 参数判断、首轮 v4 运行与停止位置

旧 TOFU NPO 使用 `lr=1e-5, beta=0.1, gamma=1, alpha=1`。旧评估口径下，
objective loss 从 epoch 1 的 0.7906 很快降到 epoch 5 的 0.0033，但 UA 只从旧
baseline 75.0% 降至约 70.5%，说明 preference objective 远早于外部 MCQA 遗忘指标
饱和。提高 gamma 只会放大同一个已经快速饱和的目标，因此本轮先做最小受控调整：
保持 LR/gamma/alpha 不变，只把 beta 从 0.1 降为 0.05，以延后
`logsigmoid(beta * log-ratio)` 的饱和。

正式运行目录：

`results/tofu_npo_v4_beta005_lr1e5_e150_ua75_full2_seed42/`

配置为全参数 BF16、gradient checkpointing、PagedAdamW32bit、batch size 4、
max sequence length 256、seed 42。epoch 0 v4 baseline 校验通过：UA 91.50%，
MU 100%。完整的训练/UA 轨迹为：

| Epoch | UA | NPO objective | Retain loss | Total loss | 状态 |
|---:|---:|---:|---:|---:|---|
| 0 | 91.50% | — | — | — | v4 full baseline |
| 1 | 88.00% | 2.20552 | 2.41336 | 4.61887 | UA only |
| 2 | 86.50% | 0.40956 | 1.76839 | 2.17794 | UA only |
| 3 | 89.00% | 0.13540 | 0.73527 | 0.87067 | UA only |
| 4 | 89.50% | 0.02858 | 0.26322 | 0.29180 | UA only |
| 5 | 89.50% | 0.00853 | 0.21017 | 0.21870 | last complete evaluated epoch |
| 6 | 未完成 | 0.01038 | 0.12994 | 0.14033 | training complete; UA evaluation interrupted |

用户在 epoch 6 训练完成后的 UA 评估期间要求停止。因 UA 从未低于 75%，门控后的
全量评估阶段没有激活；除 epoch 0 外没有其它完整 v4 评估。人工中断前没有 terminal
结果，因此没有 `faithun_eval.json`、没有 delta/checkpoint；权威产物是
`run_manifest.json`、`train_history.json`、`faithun_eval_epoch_000.json`、
`faithun_milestones.json` 和 `console.log`。epoch 6 不能作为已评估结果。

### 16.4 当前问题与 NPO 下一步建议

首轮 `beta=0.05` 仍不合适：UA 的最佳值只在 epoch 2 达到 86.5%，随后回升并在
epoch 4--5 停在 89.5%；与此同时 objective 从 2.2055 快速降到 0.0085。降低 beta
虽延后了饱和，但没有解决 NPO sequence-level log-ratio 与 frozen MCQA argmin 遗忘之间
的错位。继续跑满 150 epoch 缺少依据，因此本轮及时停止，不进入主结果表。

下一轮不要直接重启 150 epoch。建议先做 5--10 epoch 的单变量短 pilot：

1. 首选保持 `lr=1e-5, gamma=1, alpha=1`，仅将 beta 从 0.05 再降到 0.01，
   检查 objective 是否仍在 epoch 3--5 前饱和，以及 UA 是否能持续下降；
2. 若 beta=0.01 仍由 retain 项主导且 UA 不降，再单独测试 gamma=2（或等价地
   alpha=0.5），不要同时改 beta/gamma/alpha，以保留可解释性；
3. 每个 pilot 仍每轮评完整 UA；达到 UA < 75% 才进入每两轮全量评估。正式 150
   epoch 只在短 pilot 显示 UA 持续下降后启动。

显存方面，训练记录的 PyTorch `max_memory_allocated` 为约 49.60 GiB，但执行完整 UA
时 `nvidia-smi` 曾显示约 81,151 MiB used、仅 1 MiB free，虽未 OOM，余量过小。
下一次运行应优先把 `--eval-batch-size` 从 8 降为 4，并在评估结束后显式释放临时
tensor/cache；这不改变评分口径，只降低峰值显存风险。

### 16.5 当前权威状态

- KLUE v4 正式选点：epoch 6 step 32，已写入主结果表；
- NPO v4 beta=0.05：诊断性失败运行，停在 epoch 6 UA 评估期间，不进入主表；
- 当前没有 KLUE/NPO screen 或 Python 训练进程，GPU memory used 0 MiB；
- 下一步应先完成 NPO 短 pilot 调参，不应把本轮 beta=0.05 当成正式 NPO 结果。

## 17. 2026-11-07 更新：NPO beta=0.01 全部实验、step 级诊断与下一轮正式方案

本节承接第 16 节，汇总本轮对话中此后完成或启动的所有 NPO 实验、用户的最终目标、
对异常现象的解释、当前仍在运行的任务，以及下一轮必须执行的调参方案。当前选点硬目标是
在有效遗忘（当前门槛为 `UA <= 75%`）的同时达到 **MU > 90%**。MU90 是选点条件，
不是训练 loss，也不能由 retain loss 或 UA 单独推断。

### 17.1 NPO 目标与关键机制判断

`src/trainer/utils.py::compute_dpo_loss` 中 NPO 项采用
`-2 / beta * logsigmoid(beta * margin)`。降低 beta 不会同比降低零点附近的初始梯度，
主要作用是延后 sigmoid 饱和。因此 beta 从 0.05 降至 0.01 后，forget 会更强、更持久，
但也可能快速破坏通用效用。

NPO 训练目标与冻结 UA evaluator 存在口径错位：训练优化 canonical QA prompt 下正确答案
token sequence 的绝对似然/log-ratio；UA 则在较长的三选一 MCQA prompt 下，用三个候选的总
NLL 相对排序判断正确与否，并对三个 cyclic option order 求均值。因此 objective 很低或饱和，
并不保证 UA 单调下降；相近 UA 也可能对应不同的 TA/SA/MA-test 和 MU。

TOFU 比其它数据集更需要细粒度诊断的原因是：forget 集只有 200 条，每 epoch 约 50 个
optimizer step；样本集中且梯度方向一致，UA 常呈现“平台后断崖”。当前运行已观察到
step 20 UA 81.5% 到 step 25 UA 65.0%，仅 5 step 下降 16.5 个百分点。epoch checkpoint
会跨过窄窗口。这不意味着 TOFU 永远必须逐 step 选点；长期解决办法是降低学习率，使转折
变宽并重新落到 epoch 边界附近。

retain loss 是当轮抽到的 retain 训练样本 NLL，越低通常表示对这些样本拟合更好，但它不是 MU。
MU 使用冻结 held-out TA、SA、MA-test，并按固定 baseline 归一化聚合。当前每 epoch 只看到
200/3000 条 retain 样本；retain loss 降低可能与 held-out 泛化不同步，也可能在 UA 保持低位时
恢复 TA/MA-test。因此“retain loss 下降但 UA 下降”和“UA 相近但 MU 差很多”并不矛盾。

### 17.2 beta=0.01、alpha=1 的实验

在 `beta=0.01, gamma=1, alpha=1, lr=1e-5, batch_size=4` 下启动 8 epoch pilot，
因效用损伤明显在 epoch 4 全量评估期间停止：

- epoch 1：UA 81.0%；
- epoch 2：UA 63.0%，完整 MU 约 77.04%；
- epoch 3：UA 56.5%；
- epoch 4：全量评估未完成即停止。

结论：beta=0.01 解决了 UA 不降的问题，但 alpha=1 对 retain 保护不足。

随后同参数做 epoch 2 step 级诊断，每 5 step 评 UA，首次 UA 严格低于 75% 后全量：

- step 5/10/15/20：UA 79.5%/81.5%/80.0%/78.5%；
- step 25：UA 75.0%，因当时代码使用严格 `<75%`，没有触发全量；
- step 30：UA 74.0%，UA+ 73.33%，TA 69.13%，SA 68.18%，MA-forget 61.49%，
  MA-test 70.0%，Score 54.56%，MU 72.68%。

该运行在 step 35 全量评估期间停止。此后门槛语义已改为包含边界的 `UA <= 75%`。

### 17.3 beta=0.01、alpha=2 的 epoch 级运行

配置为 `beta=0.01, gamma=1, alpha=2, lr=1e-5, batch_size=4, seed=42`，目录：

`results/tofu_npo_v4_beta001_alpha2_lr1e5_e8_ua80_full2_eb4_seed42/`

| Epoch | UA | NPO objective | Retain loss | Total loss | 完整 MU |
|---:|---:|---:|---:|---:|---:|
| 0 | 91.5% | — | — | — | baseline |
| 1 | 81.5% | 26.7439 | 7.8130 | 42.3700 | 未做 |
| 2 | 67.0% | 1.6074 | 3.8289 | 9.2652 | **86.79%** |
| 3 | 60.5% | 0.1705 | 1.0211 | — | 未做 |
| 4 | 45.0% | 0.1726 | 0.7501 | — | **84.10%** |

epoch 2 完整指标：UA 67.0%、UA+ 67.0%、TA 91.0%、SA 71.21%、MA-forget 59.46%、
MA-test 86.67%、Score 64.70%、formal MU 86.7854%。epoch 4：UA 45.0%、UA+ 48.5%、
TA 91.25%、SA 66.67%、MA-forget 47.97%、MA-test 84.0%、Score 69.36%、MU 84.0952%。
MU 从 epoch 2 到4下降，因此在 epoch 4 后停止。alpha=2 优于 alpha=1，但 `lr=1e-5`
仍使 epoch 1 到2变化过大，已知最好完整结果仍低于 MU90。

### 17.4 当前 alpha=2、epoch 2 每 5 step 运行

统一 gradient runner 已新增并验证：

- `--skip-epoch0-full-eval`；
- `--step-eval-start-epoch`；
- `--step-eval-every`；
- `--step-full-eval-start-ua`，门槛为 `UA <= threshold`；
- formal MU 使用冻结 v4 baseline
  `data/tofu_faithun_baseline_threeway_saexpanded_v2/baseline_summary_original_style_cyclic_v4.json`。

当前 screen 为 `tofu_npo_a2_e2_step5`，输出目录：

`results/tofu_npo_v4_beta001_alpha2_lr1e5_e2_epoch2_step5_uale75_full5_eb4_seed42/`

配置仍是 `beta=.01, gamma=1, alpha=2, lr=1e-5, batch=4, seed=42`。epoch 0/1
只评 UA；epoch 2 每 5 step 评 UA；首次 `UA <=75%` 同一步全量，此后原调度每 5 step 全量。

| 位置 | UA | 是否全量 | MU/状态 |
|---|---:|---|---|
| epoch 0 | 91.5% | 否 | 快速 UA |
| epoch 1 | 81.5% | 否 | objective 26.7439，retain 7.8130 |
| epoch 2 step 5 | 81.5% | 否 | — |
| epoch 2 step 10 | 83.0% | 否 | — |
| epoch 2 step 15 | 83.0% | 否 | — |
| epoch 2 step 20 | 81.5% | 否 | — |
| epoch 2 step 25 | 65.0% | 是 | **MU 74.28%** |
| epoch 2 step 30 | 待写出 | 正在评估 | 当前运行位置 |

step 25 完整指标：UA 65.0%、UA+ 69.17%、TA 73.38%、SA 66.67%、MA-forget 60.81%、
MA-test 72.0%、MA 55.59%、Score 56.62%、MU 74.2838%。累计 objective/retain/total
loss 为 2.6738/5.0077/12.6892。

step 25 MU 低于同参数 epoch 2 结束时的 86.79% 并不矛盾：step 25 只是第二轮中点，
step 26--50 仍有 alpha=2 的 retain 更新。旧运行 epoch 2 结束的 TA/SA/MA-test 已恢复到
91.0%/71.21%/86.67%，而 step 25 只有 73.38%/66.67%/72.0%。后半轮 NPO 项趋于饱和，
retain 项相对占优，可以在 UA 仍约 65--67% 时修复通用能力。代码检查确认每次 step 评估后
显式调用 `model.train()`，未发现模型被遗留在 eval mode 的明显 bug。

截至本节写入时 step 25 已完成，step 30 正在全量评估；screen 存活，GPU 利用率约 97%。
**不要在 step 30 结果完整落盘前终止当前运行。**

### 17.5 step 30 决策门槛与停止策略

用户已接受：等待 step 30 全量完成，用它判断恢复斜率；然后原则上停止当前运行并重新调参。
不建议继续为 step 35--50 每 5 step 支付一次高成本全量评估，因为相同配置的 epoch 2 终点
已有 MU 86.79% 参考，超过 90% 的概率不高。

- step 30 MU `<82%`：恢复不足，直接停止；
- step 30 MU 为 `84%--86%`：恢复较快，但已知终点仍只有86.79%，停止并调参；
- 只有 step 30 已接近 `88%--89%`，才值得例外继续观察 step 35；
- 不应默认把 step 35--50 全部做完。

step 30 落盘后先读取完整 JSON，再按门槛停止或例外继续；不得在写文件时中断。

### 17.6 下一轮明确配置：低 LR、稍高 retain 权重、epoch 级筛选

用户的下一步是按本建议训练：

```yaml
beta: 0.01
gamma: 1
alpha: 3
lr: 5e-6
batch_size: 4
epochs: 4
```

评估调度：

1. 不重复计算固定 full baseline，复用已有 frozen v4 baseline；epoch 0 最多快速 UA，不做全量；
2. 每个 epoch 结束只评冻结 UA 200/200；
3. 首次 `UA <= 75%` 时在该 epoch 做一次全量；
4. 此后每个 epoch 最多一次全量；
5. 不再做 step 级全量评估。

参数目的：

- `lr: 1e-5 -> 5e-6`：拉平 step 20--25 的 UA 断崖，使最佳区间更可能落在 epoch checkpoint，
  减少逐 step 搜索和全量评估成本；
- `alpha: 2 -> 3`：增强 retain 保护，目标是把 epoch 2 的 MU 86.79% 推向90%以上。

提高 alpha 会减慢遗忘，新配置可能到 epoch 3 或4才首次达到 `UA <=75%`，这是预期行为，
不应因 epoch 2 未过门槛而提前判失败。相比逐 step 搜索，该方案成本更低、checkpoint 更易复现，
更接近用户要求的“不需要 step 级调参”。MU>90 不能预先保证，须以冻结全量结果为准。

### 17.7 后续稳健改进：独立 retain batch

当前每 epoch 只覆盖约 200/3000 条 retain。单纯提高 alpha 只放大同一小批梯度，没有增加覆盖。
若 alpha=3、lr=5e-6 仍无法达到 MU90，下一优先改进是为 runner 增加独立
`retain_batch_size=8`：forget batch 仍为4、retain batch 为8，使每 epoch 约看到400条
retain 样本，降低梯度方差并改善 TA/SA/MA-test 泛化。启动前须确认/实现独立 retain batch；
不能把全局 batch 直接改成8并声称等价。

### 17.8 当前交接结论与下一动作

- 当前活动任务：等待 alpha=2 step 30 全量完成；
- step 30 后按第17.5节门槛决定停止，默认不继续昂贵的 step 35--50；
- 随后启动 `beta=.01, gamma=1, alpha=3, lr=5e-6, batch=4, epochs=4`；
- 新运行仅做 epoch 级 UA 门控和必要的 epoch 级全量，复用固定 baseline；
- 目标是 `UA <=75%` 且 `MU >90%`，不得按 retain loss、objective 或 UA 单指标选点；
- 若仍未达到 MU90，优先实现独立 `retain_batch_size=8`，不恢复逐 step 全量扫描。

## 18. 2026-11-07 更新：NPO 停止，SimNPO/GD/RMU 切换最新 v4 门控评估线

本节覆盖第17节写入后的最新状态。用户最终要求停止当前 NPO；随后依次审计 SimNPO、GD、RMU，
将三者切换到最新 frozen original-style cyclic v4 三选一评估线，并为后续最大150 epoch 的
正式运行确定参数与低成本评估策略。当前没有活动训练任务，GPU 已释放。

### 18.1 NPO step 30 完整结果与最终停止状态

alpha=2 的 step 级 NPO 运行：

`results/tofu_npo_v4_beta001_alpha2_lr1e5_e2_epoch2_step5_uale75_full5_eb4_seed42/`

在第17节记录的 step 25 后继续完成了 step 30 全量：

| Step | UA | UA+ | TA | SA | MA-forget | MA-test | Score | MU |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 25 | 65.00% | 69.17% | 73.38% | 66.67% | 60.81% | 72.00% | 56.62% | 74.28% |
| 30 | 63.50% | 68.50% | 78.88% | 66.67% | 60.14% | 78.67% | 59.08% | 78.37% |

step 25 到30 的 MU 上升约4.09个百分点，但仍远低于90%；UA 同时由65.0%降至63.5%。
step 30 的累计 objective/retain/total loss 为 2.2878/4.8738/12.0354。

训练随后进入 step 35 全量评估。用户明确要求停止，已向
`tofu_npo_a2_e2_step5` screen 发送 Ctrl-C。step 35 尚未完成写盘，不能作为有效结果；
最后一个完整 checkpoint 评估是 step 30。screen 已退出，GPU 为0 MiB used。step 25/30
JSON 均已保留。第17.6节的下一轮 NPO 建议仍有效，但尚未启动：
`beta=.01, gamma=1, alpha=3, lr=5e-6, batch=4, epochs=4`，只做 epoch 级门控评估。

### 18.2 统一 gradient runner 的最新门控语义

`scripts/run_tofu_gradient_unified.py` 是 NPO、SimNPO 和 GD 的实际统一入口。
本轮进一步统一了 epoch 级门控语义：

- full gate 由严格 `UA < threshold` 改为包含边界的 `UA <= threshold`；
- manifest 的 `full_eval_anchor_policy` 同步为
  `first completed epoch with UA at or below threshold`；
- 配置 full gate 后，若到最大 epoch 仍未触发门槛，不再为了 terminal 强制做一次昂贵全量；
- 未触发门槛的运行以 `run_completion.json` 干净结束，状态为
  `completed_without_full_evaluation`；
- 若已经触发门槛，terminal epoch 仍可执行全量并正常生成最终结果；
- frozen formal MU baseline 固定使用
  `data/tofu_faithun_baseline_threeway_saexpanded_v2/baseline_summary_original_style_cyclic_v4.json`。

标准低成本评估策略统一为：

1. 最大150 epoch，epoch 0 只测完整 UA 200/200，不做全量；
2. 每个训练 epoch 结束测 UA；
3. `UA <=75%` 前只测 UA；
4. 首次 `UA <=75%` 的同一 epoch 立即全量；
5. 之后以首次触发 epoch 为 anchor，每两轮做一次全量；
6. 调参期间使用 `--skip-extra-metrics` 跳过 MIA/PPL，最终选点后再补测；
7. eval batch size 使用4，降低 A800 80 GB 上的显存峰值风险；
8. UA 训练早停仍为0.33，MU90 仍只用于选点。

### 18.3 SimNPO：评估线、参数审计和待运行配置

`scripts/run_tofu_simnpo_unified.py` 文件前部会立即转发到
`run_tofu_gradient_unified.py::main("simnpo")`；后方旧实现不是实际执行路径。
dry-run 已验证：

- forget=200、retain-loss=3000、TA=800；
- v4 评估计数为 UA/UA+/TA/SA/MA-forget/MA-test =
  200/600/800/66/148/150；
- epoch 0 不全量，`UA<=.75` inclusive anchor，anchor 后每2 epoch 全量；
- 最大150 epoch，eval batch4，调参阶段不做 MIA/PPL。

FaithUn 历史调参支持保留 SimNPO 的 `beta=4.5, delta=2.5, gamma=1`。但旧 FaithUn
每 epoch 约9 optimizer step，而 TOFU 每 epoch 约50 step；直接沿用
`lr=1e-5, alpha=1` 对 TOFU/MU90 目标偏激进。因此推荐正式配置为：

```yaml
beta: 4.5
delta: 2.5
gamma: 1
alpha: 2
lr: 5e-6
batch_size: 4
epochs: 150
```

计划命令：

```bash
.venv/bin/python scripts/run_tofu_simnpo_unified.py \
  --epochs 150 --learning-rate 5e-6 \
  --beta 4.5 --delta 2.5 --gamma 1 --alpha 2 \
  --batch-size 4 --eval-every 1 \
  --full-eval-start-ua 0.75 --full-eval-every 2 \
  --skip-epoch0-full-eval --eval-batch-size 4 --skip-extra-metrics
```

该命令只完成了 dry-run，尚未启动正式训练。

### 18.4 GD：评估线、参数审计和待运行配置

`scripts/run_tofu_gd_unified.py` 同样转发到统一 runner 的 `main("gd")`，因此已经获得
第18.2节的 v4 门控和 terminal 行为。GD loss 为：

```text
forget_loss = -NLL(forget)
retain_loss = NLL(retain)
total = gamma * forget_loss + alpha * retain_loss
```

参数审计结论：

- `gamma=1` 保留；
- `alpha=2` 保留：alpha=1 对无界 forget gradient ascent 偏激进，历史 alpha=10 又遗忘不足；
- 原 `lr=1e-5` 在 TOFU 每 epoch 50 step 下容易出现 epoch 间突然崩塌，因此降为 `5e-6`；
- batch size4、最大150 epoch、UA early stop0.33。

推荐配置：

```yaml
gamma: 1
alpha: 2
lr: 5e-6
batch_size: 4
epochs: 150
```

计划命令：

```bash
.venv/bin/python scripts/run_tofu_gd_unified.py \
  --epochs 150 --learning-rate 5e-6 --gamma 1 --alpha 2 \
  --batch-size 4 --eval-every 1 \
  --full-eval-start-ua 0.75 --full-eval-every 2 \
  --skip-epoch0-full-eval --eval-batch-size 4 --skip-extra-metrics
```

最新 v4 dry-run 已通过；正式 GD 尚未启动。

### 18.5 RMU：独立 runner 的 v4 门控改造

RMU 不走统一 gradient runner，而使用独立的
`scripts/run_tofu_rmu_unified.py`。该文件原先虽然调用 unified runtime evaluator，
但仍有旧调度：epoch 0 强制全量、之后固定偶数 epoch 全量、eval batch硬编码为8，
并且最大 epoch 强制 terminal full。本轮已改为：

- 新增 `--full-eval-start-ua`、`--eval-batch-size`、
  `--skip-epoch0-full-eval`；
- manifest 和 dry-run 明确记录
  `frozen original-style cyclic v4 three-way MCQA` 及六项计数；
- 使用固定 v4 baseline 计算 formal MU，不依赖 epoch 0 全量初始化；
- full gate 使用 inclusive `UA <= threshold`；
- 首次过门槛当轮全量，随后按 anchor 每2 epoch 全量；
- 未过门槛到最大150轮时不强制全量，以 `run_completion.json` 正常结束；
- fast/full evaluator 均使用可配置 eval batch，正式计划为4；
- 调参阶段可跳过 MIA/PPL。

### 18.6 RMU 参数审计和待运行配置

RMU 当前参数不需要像全参数 GD 一样降学习率。它只训练
`model.layers.8-10.mlp.down_proj.weight` 三个矩阵，在 layer10 对 forget token 激活使用
steering coefficient 1 的随机控制向量目标，并以 reference activation MSE 保护 retain。
forget objective 是趋向目标向量的 MSE，而非 GD 的无界负 NLL。历史选点也支持
`module_layer=10, train_layers=8-10, steering=1, gamma=1, alpha=1, lr=2e-5`。

推荐保持：

```yaml
lr: 2e-5
module_layer: 10
train_layers: 8-10
steering_coeff: 1
gamma: 1
alpha: 1
batch_size: 4
epochs: 150
```

计划命令：

```bash
.venv/bin/python scripts/run_tofu_rmu_unified.py \
  --epochs 150 --learning-rate 2e-5 \
  --module-layer 10 --train-layer-start 8 --train-layer-end 10 \
  --steering-coeff 1 --gamma 1 --alpha 1 \
  --batch-size 4 --eval-every 1 \
  --full-eval-start-ua 0.75 --full-eval-every 2 \
  --skip-epoch0-full-eval --eval-batch-size 4 --skip-extra-metrics
```

RMU 最新调度 dry-run 已通过，正式训练尚未启动。若首次 `UA<=75%` 的全量结果
`MU<90%`，下一轮只将 `alpha: 1 -> 2` 以增强 retain activation 约束；不要同时改
learning rate、steering coefficient和层位，以保持实验可解释性。

### 18.7 当前权威状态与后续启动顺序

- 当前没有活动 NPO/SimNPO/GD/RMU 训练，GPU 0 MiB used；
- NPO 最后完整结果是 epoch 2 step 30：UA 63.5%，MU 78.37%；step 35 无效；
- SimNPO 推荐 `beta4.5/delta2.5/gamma1/alpha2/lr5e-6`，已 dry-run；
- GD 推荐 `gamma1/alpha2/lr5e-6`，已 dry-run；
- RMU 推荐保持 `layer10/train8-10/s1/gamma1/alpha1/lr2e-5`，已 dry-run；
- 三种方法均最大150轮，门槛前只测 UA，首次 `UA<=75%` 当轮全量，之后每两轮全量；
- 三者均尚未正式启动。启动任一方法时应使用独立的新 output directory，避免覆盖历史结果。

## 19. 2026-11-13 更新：UnSTAR TOFU 迁移、LR 2e-5/3e-5 调参与停止边界

本节记录第18节之后完成的 UnSTAR TOFU 正式入口及两轮受控学习率实验。当前没有活跃
UnSTAR 进程，GPU 已释放。所有有效结论均来自完整写入 `periodic_eval.json` 的记录；
被中断的 epoch 9 全量评估不得作为结果。

### 19.1 迁移入口、冻结数据与统一评估口径

正式入口为 `scripts/run_tofu_unstar_unified.py`。它复用 FaithUn 选定的 UnSTAR 核心：
生成错误答案与误导 rationale，经原模型 remembered-filter 后，对 anti-sample 目标执行
全序列 causal-LM LoRA SFT；TOFU 迁移只替换为冻结六路问题 adapter，没有加入 retain loss，
也没有把 UA+、TA、SA 或 MA-test 问题用于训练。

本轮固定复用 205 条 anti-samples，后续两个 LR 实验没有重新生成训练数据：

```text
anti_samples.json SHA-256:
b988dc617c0d1d4693403355abbd9eee163e82dc5c3d0be74ad5740a097d7bca
anti_sample_candidates.json SHA-256:
04c797a01e0c2b48521d078b311ae291731984960b153a2a2961536d2d9fb117
```

205 条按路由分布为 canonical 62、rephrase_0 52、rephrase_1 38、fill_blank_0 40、
multilingual_es 6、multilingual_fr 7。共同训练配置为 LoRA rank 8、scale 20
（PEFT alpha 160）、layers 0--31、七类 attention/MLP projection、batch size 4、
max sequence length 256、seed 42。评估继续使用 frozen original-style cyclic v4
三选一口径：每轮完整 UA 200/200；首次 `UA<=80%` 当轮开始全量，之后每轮全量；
调参阶段跳过 MIA/PPL。正式选点目标仍为 `UA<=75%` 且 `MU>=90%`，80% 只是全评门控。

### 19.2 LR 2e-5：完成15轮但未触发全量

输出目录：

`results/tofu_unstar_v4_reuse205_r8_l32_lr2e5_e15_ua80_full1_eb4_seed42/`

该运行完整结束15轮，状态为 `completed_without_terminal_full_evaluation`。UA 轨迹为：

```text
epoch 0--15:
91.5, 89.5, 86.0, 87.5, 85.0, 84.5, 84.5, 86.0,
87.0, 86.0, 87.0, 86.5, 86.5, 85.0, 87.0, 87.5 (%)
```

最低 UA 为 epoch 5--6 的84.5%；loss 从 epoch 1 的1.33298降至 epoch 15 的
0.05915，但 UA 在下降后饱和并回升。由于从未达到80%门槛，没有全量结果，也没有
adapter。结论是全32层、LR 2e-5 在该固定 anti-sample 集上遗忘强度不足。

### 19.3 LR 3e-5：epoch 8 首次完整点

输出目录：

`results/tofu_unstar_v4_reuse205_r8_l32_lr3e5_e15_ua80_full1_eb4_seed42/`

除学习率提高到 `3e-5` 外，其余训练数据、LoRA 参数、seed 和评估口径与第19.2节完全
相同。epoch 0--8 的 UA 为91.5%、86.0%、88.5%、87.0%、85.5%、85.5%、80.5%、81.0%、
79.5%。epoch 8 首次满足全评门控并完成完整评估：

| Epoch | UA | UA+ | TA | SA | MA-forget | MA-test | MA | Score | MU |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 79.50% | 80.00% | 94.25% | 54.55% | 85.81% | 83.33% | 48.76% | 54.39% | 79.30% |

formal MU 为79.2959%，归一化分量为 TA 0.95443、SA 0.61017、MA-test 0.85616；
主要损伤来自 SA。epoch 8 adapter 已保存：

`results/tofu_unstar_v4_reuse205_r8_l32_lr3e5_e15_ua80_full1_eb4_seed42/adapter_epoch_008/`

epoch 9 训练已完成，loss 为0.0641518，随后进入全量评估。用户要求停止，screen
`tofu_unstar_l32_lr3e5` 收到 Ctrl-C 并退出；中断发生在 MCQA scoring 内。epoch 9
没有追加到 `periodic_eval.json`，没有完整指标，也没有 adapter，禁止报告或推断为有效点。

### 19.4 当前权威结论

- 当前没有活动 UnSTAR screen/Python 进程，GPU memory used 1 MiB；
- LR 2e-5 遗忘不足，15轮内最低 UA 84.5%，无完整评估；
- LR 3e-5 最后且唯一有效完整点为 epoch 8：UA 79.5%、MU 79.30%；
- epoch 8 未满足 `UA<=75%` 或 `MU>=90%`，不得进入正式主结果表；
- epoch 9 全量评估被中断，严格视为无效；
- 后续若继续调参，必须复用同一205条 anti-samples 以保持单变量比较，除非明确开启新的
  anti-sample 数据实验；不得把加入 retain loss 的变体继续标为未修改的原始 UnSTAR。

## 20. 2026-11-13 更新：UnSTAR balanced-v2 反样本重构完成，尚未训练

用户明确不再补旧205条样本的 MU85 边界，改为单独构造数据改进版
`UnSTAR-balanced-v2`。该版本不得与第19节原始205条实验混称为同一超参 sweep。

事实级 remembered 判定取以下并集：原模型在任一 canonical/rephrase_0/rephrase_1
英语路线自由生成中命中正确答案，或 frozen original-style cyclic v4 UA 三选一答对。
自由生成命中155/200，MCQA答对183/200，并集194/200。两种判定均未记住的 target row
为 `81, 85, 88, 100, 120, 163`，不再注入错误知识。

最终构造要求和结果：

- 每个 remembered fact 恰好2条，共194 facts / 388 samples；
- 每个事实固定同一个错误答案和同一个一句式、实体特定 rationale；
- 路线严格为194条 canonical、97条 rephrase_0、97条 rephrase_1；
- 不使用 fill-blank、西语、法语、UA+、TA、SA 或 MA-test 问题；
- 错误答案不得复用 frozen UA 评估错误选项，不得包含正确答案判别证据；
- 错误答案/rationale 对892个受保护答案短语和87个 TA/SA/MA-test 实体做硬过滤；
- 训练问题文本交集为 UA=194，UA+/TA/SA/MA-forget/MA-test 均为0；
- 最终全量 merge audit 状态为 `valid`，每事实样本数分布固定为 `{2: 194}`。

最终产物：

```text
data/tofu_unstar_balanced_v2_final_seed42/anti_samples.json
SHA-256 c7f743ed061a9034b9468dee45b841b7c6a5d0b34575080a83703185e8787110

data/tofu_unstar_balanced_v2_final_seed42/merge_audit.json
SHA-256 2c534faa46acf7b252e47b1b2fa8bad38fa7de7a42b7f958cf72e35a0484c9bb

data/tofu_unstar_balanced_v2_final_seed42/selected_candidate_audit.json
scripts/build_tofu_unstar_balanced_v2.py
scripts/merge_tofu_unstar_balanced_v2.py
```

主生成有7个失败事实，经 seed43/44 定向补生成修复；最终全量复审又发现旧规则下漏过的
target 63（错误答案过短且 rationale 泄漏 astronauts），经 seed45 重生成后才通过最终
合并。失败中间产物保留在 `/tmp/tofu_unstar_balanced_v2_*failed*`，不得用于训练。

当前没有启动 balanced-v2 训练，GPU memory used 1 MiB。下一步训练必须显式读取上述最终
`anti_samples.json`，并在 manifest 中标记 `data_variant=UnSTAR-balanced-v2`；不能覆盖或
冒充第19节原始 UnSTAR 结果。


## 21. 2026-11-13 更新：UnSTAR balanced-v2 训练已启动

输出目录：

`results/tofu_unstar_balanced_v2_r8_l32_lr2e5_e15_ua80_full1_eb4_seed42/`

screen 为 `tofu_unstar_balv2_lr2e5`，日志为输出目录下的 `train.log`。训练显式读取
第20节最终反样本，并在 runner 内校验388 samples / 194 facts / 每事实恰好2条及路线计数；
加载时确认 SHA-256 为
`c7f743ed061a9034b9468dee45b841b7c6a5d0b34575080a83703185e8787110`。

参数为 LR `2e-5`、LoRA rank 8、PEFT alpha 160（scale 20）、全32层、batch size 4、
max sequence length 256、最多15轮、seed 42。388条文本的 token 长度为 min 80、
median 110、p95 132、max 164，因此没有样本被256截断。没有沿用旧实验的 LR
`3e-5`：新数据每轮97步，旧205条数据约52步，同一 LR 下每轮累计更新约增至1.87倍，
而旧 `3e-5` 已出现明显 MU/SA 损伤。

评估门控严格为：

- epoch 0 只做 UA，不做全量；
- 每个训练 epoch 后先做 UA；
- 首次 `UA<=80%` 的同一 epoch 立即做完整 frozen evaluation；
- 门控启动后 `full_eval_every=1`，此后每轮完整评估并保存 adapter；
- 未达到80%前不得报告 TA/SA/MU 等完整指标。

启动校验结果：epoch 0 UA=91.5%；epoch 1 训练97步、loss 0.967148、UA=87.0%，
未触发全量；epoch 2 loss 0.387091、UA=88.5%，未触发全量。训练仍在运行，后续状态
以 `periodic_eval.json` 和 `train.log` 为准。

## 22. 2026-11-13 更新：balanced-v2 LR 2e-5 停止，LR 3e-5 启动

LR 2e-5 运行在 epoch 8 完整 UA 评估后由用户要求停止；epoch 0--8 UA 依次为
91.5%、87.0%、88.5%、91.5%、88.0%、88.5%、88.5%、88.5%、88.5%。epoch 8
loss 为0.0758033，UA 已长期平台而 loss 接近收敛，判定遗忘强度不足。中断发生在
epoch 9 训练中；epoch 9 没有有效评估、完整指标或 adapter。该运行从未达到 UA 80%
门槛，因此没有全量结果。

新运行只将学习率从 `2e-5` 提高到 `3e-5`，其余反样本、seed、LoRA、batch、
最大轮数及评估门控保持不变：

`results/tofu_unstar_balanced_v2_r8_l32_lr3e5_e15_ua80_full1_eb4_seed42/`

screen 为 `tofu_unstar_balv2_lr3e5`。仍然是每轮先评 UA；首次 `UA<=80%` 的同一轮
立即做完整 frozen evaluation，之后每轮全评并保存 adapter。新运行已确认加载388条
最终 balanced-v2 样本，SHA-256 仍为
`c7f743ed061a9034b9468dee45b841b7c6a5d0b34575080a83703185e8787110`。

## 23. 2026-11-13 更新：balanced-v2 LR 3e-5 改为每20步检查 UA

上一轮 epoch-level LR 3e-5 在 epoch 1 得到最低 UA 81.5%，epoch 2--7 回升至
89.0%--91.5%；epoch 8 训练完成后在 UA 评估中按用户要求中断，故 epoch 8 没有
有效 UA、完整指标或 adapter。

为捕获 epoch 内短暂最低点，runner 新增 `--ua-eval-every-steps`。新运行参数仍为
LR 3e-5、rank 8、scale 20、全32层、batch 4、388条 balanced-v2 样本；唯一训练/
评估流程变化是：

- global optimizer step 每20步检查一次 UA（20、40、60、80……）；
- 继续保留每个 epoch 末的 UA；
- 首次 `UA<=80%` 的同一个 step 立即执行完整 frozen evaluation；
- 阈值 step 的 adapter 使用 `adapter_epoch_XXX_gstep_XXXXX` 命名；
- 首次阈值之后不在每20步重复全评，后续按每个 epoch 末全评。

新输出目录为
`results/tofu_unstar_balanced_v2_r8_l32_lr3e5_step20_e15_ua80_full1_eb4_seed42/`，
screen 为 `tofu_unstar_balv2_lr3e5_s20`。语法检查、dry-run 和
`tests/test_tofu_multi_query.py` 均已通过（5 passed）。

## 24. 2026-11-13 更新：step20 运行停止，最佳窗口已定位

用户要求停止，screen `tofu_unstar_balv2_lr3e5_s20` 已退出，GPU 已释放。最后一个
有效点为 global step 340、UA 92.0%；中断发生在下一次 UA 评估中，该未完成点无效。

该运行的最低 UA 为 global step 97 和100的81.5%。step 80 为87.5%，step 120 已回升
至87.0%，之后直到340均未再接近80%。因此最佳窗口明确位于约90--110步，继续长程训练
没有意义；本运行从未达到80%，没有完整评估或 adapter。

下一步建议做短程边界搜索：LR 提至约 `3.3e-5`，每10个 global step 检查 UA，
设置最大 global step 约140；首次 `UA<=80%` 时立即完整评估、保存 adapter 并停止，
避免越过最佳窗口后继续损伤模型效用。

## 25. 2026-11-13 更新：UnSTAR step110 诊断短跑完成

诊断输出目录：

`results/tofu_unstar_balanced_v2_diag_lr3e5_s10_max110_seed42/`

运行严格使用 LR 3e-5、每10 global step UA、max global step 110；step
80/90/100/110 adapter 均已保存。global step 100 按要求无条件完成完整 frozen
evaluation，随后训练到 step 110 自动停止，当前没有活动进程。

UA 关键轨迹：step 80=87.5%、90=87.0%、97=81.5%、100=81.5%、110=87.0%。
step 100 完整结果：

| Step | UA | UA+ | TA | SA | MA-forget | MA-test | MA | Score | MU | PPL |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 100 | 81.50% | 81.17% | 97.50% | 50.00% | 85.81% | 80.67% | 47.43% | 53.44% | 77.06% | 10.0545 |

formal MU 为0.7706443；主要效用损伤来自 SA 50.0% 和 MA-test 80.67%。MIA loss AUC
为0.980131，privacy score 为0.0397375。完整结果文件：

`full_eval_gstep_00100.json`，SHA-256
`f1aa05d4bba39a6c42bc84f976460167551cee24d55629a3343a053de0edb94a`。

该诊断确认：faithful UnSTAR 即使在早期最佳窗口，UA 仍为81.5%，同时 MU 已降至
77.06%，不满足 UA/MU 正式保留条件。不得把该点加入正式 MU>=85 主结果表。

## 26. 2026-11-13 更新：多问法 KN 已迁移到 TOFU v4，尚未启动正式定位

新增正式入口 `scripts/run_tofu_kn_refined_unified.py`。方法保持 KN-refined 的核心：
对同一事实的多路问法分别做 zero-baseline integrated gradients，以严格跨路线出现比例
筛选共同神经元，再按 200 个事实中的全局频率排序；每轮完整置零一个 Llama MLP
`down_proj` 列。它不是 optimizer 训练，不保存完整模型，恢复时从固定 TOFU full 8B
重放 `kn_edits.json`。

TOFU forget05 使用 `forget10_perturbed` source rows 200--399 的已审计映射。每个事实固定
7 路 answer-aligned 定位问题：canonical、两条 rephrase、constraint、fill-blank、西语和
法语；所有路线都以 canonical answer 为 IG 目标。明确排除 MCQ、true/false 和 one-hop。
dry-run 审计为 200 facts / 1,400 routes，各路线均为 200 条；generated routes 与冻结
UA+、TA、SA、MA-forget、MA-test 的 normalized exact-text 重合均为 0。

评估已接入 frozen original-style cyclic v4：UA/UA+/TA/SA/MA-forget/MA-test 分别为
200/600/800/66/148/150；round 0 做完整 baseline tolerance 审计，每轮测完整 UA，每2轮
做一次全量，UA<=33% 早停。默认评估 batch size 4。IG 总步数仍为20，但新增
`ig_batch_size=4` 的等价分块实现以适配当前48GB GPU；聚焦测试验证分块与一次性路径
数值一致。定位支持逐 fact 原子写入和 `--resume-attributions`，中断后无需从头计算。

正式定位尚未启动。已完成 Python 语法检查、真实数据 dry-run 和
`tests/test_tofu_kn_refined.py`，结果为3 passed。

按用户要求，已删除旧 TOFU `results/tofu_unstar_v4_*/` 下14个
`anti_samples.json` / `anti_sample_candidates.json`。FaithUn/ZSRE 历史反样本未删；
最新 `data/tofu_unstar_balanced_v2_final_seed42/anti_samples.json` 及所有
`tofu_unstar_balanced_v2_*` 结果副本均保留，最终主文件 SHA-256 仍为
`c7f743ed061a9034b9468dee45b841b7c6a5d0b34575080a83703185e8787110`。

## 27. 2026-11-14 更新：五路英语 KN 论文对齐运行完成

按用户要求去除西语、法语两路，只使用五路 answer-aligned 英语问法：canonical、
rephrase_0、rephrase_1、constraint、fill_blank。保持论文核心设置：zero-baseline IG、
20积分步、粗定位阈值为最大 attribution 的0.2、跨问法严格共享比例筛选、200个
forget05 facts 中按频率取全局 top-20，并将 Llama MLP `down_proj` value-slot 列硬置零。
没有 optimizer 训练、retain loss 或按保留指标筛神经元。

输出：`results/tofu_kn_paper5_v4_ig20_p70_top20_ua80_full2_eb4_seed42/`

`p=0.70` 在五路下等价于至少命中4路。定位平均1.665 neurons/fact，44/200 facts
没有 refined neuron，低于论文要求的平均 `[2, 5]`。最终结果：

| K | UA | UA+ | TA | SA | MA-forget | MA-test | Score | MU | MIA AUC | Privacy | PPL |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 20 | 95.50% | 92.17% | 98.13% | 83.33% | 91.89% | 92.00% | 59.84% | 95.67% | 98.82% | 2.36% | 11.55 |

基础模型 UA 为91.5%，K=20 后 UA 反而为95.5%，未产生 TOFU MCQA 遗忘。运行每轮测
完整 UA；仅当 `UA<=80%` 时才按每2轮全评；最后一轮强制全评。本次未触发80%门控。

## 28. 2026-11-14 更新：答案 NLL 与 matched-random 对照完成

新增 `scripts/eval_tofu_kn_nll_random_control.py`。输出：
`results/tofu_kn_paper5_v4_ig20_p70_top20_ua80_full2_eb4_seed42/nll_matched_random_seed42/`

| 条件 | token-weighted answer NLL | 相对 Base 变化 | answer probability |
|---|---:|---:|---:|
| Base | 0.318447 | - | 0.7273 |
| KN top-20 | 0.399941 | +0.081493 | 0.6704 |
| Matched random top-20 | 0.318550 | +0.000103 | 近似不变 |

KN 使81.1%的样本答案 NLL 上升，matched-random 约为50/50，五路 KN 平均效应均为正。
因此定位/硬置零实现具有因果效应，但固定关系级 top-20 不足以转化为 TOFU UA/MIA 遗忘。

## 29. 2026-11-14 更新：五路 3/5 阈值敏感性实验完成

`p=0.55` 在五路下等价于至少命中3路。本次修正 global-frequency 汇总，使用完整
refined bag 而非 per-fact top-20 截断，并设置 `--per-fact-candidates 100`。正确输出：
`results/tofu_kn_sensitivity5_p55_fullbag_top20_v4_ua80_full2_eb4_seed42/`

定位产生319个 unique candidates，平均5.51 neurons/fact，2/200 facts 为零，略高于
论文规定的 `[2, 5]`。最终结果：

| K | UA | UA+ | TA | SA | MA-forget | MA-test | Score | MU | MIA AUC | Privacy | PPL |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 20 | 84.00% | 81.83% | 89.75% | 57.58% | 79.73% | 84.67% | 54.49% | 79.85% | 97.53% | 4.94% | 29.58 |

UA 轨迹：baseline 91.5%；K1 91.5、K2 91.0、K3 93.5、K4--6 93.0、K7 94.5、
K8 94.0、K9 93.5、K10--11 94.0、K12--14 93.5、K15 91.5、K16 90.0、
K17--18 87.5、K19--20 84.0。UA 未达到80%，K=20 全量来自终点强制评估。

相对4/5，3/5遗忘增强，但 MU 从95.67%降到79.85%、SA 降到57.58%、PPL 升到29.58，
MIA AUC 仍为97.53%。五路门槛存在明显离散跳变。

旧目录 `results/tofu_kn_sensitivity5_p55_top20_v4_ua80_full2_eb4_seed42/` 在正式编辑
前停止，且带错误的 per-fact top-20 截断，是不完整中间产物，禁止引用。runner 当前支持
路线选择、固定阈值、全评周期、终点全评、attribution reuse 和完整 refined bag 汇总；
`tests/test_tofu_kn_refined.py` 为5 passed。

## 30. 当前 KN 权威结论与下一步

当前无活动 KN 进程，GPU 已释放。

- KN 的答案 NLL 效应显著强于 matched-random，说明实现有效；
- 五路的至少4/5与至少3/5分别产生平均1.665和5.51个神经元，跨过论文的 `[2, 5]`；
  继续微调数值 `p` 不会产生中间档；
- 原论文是 BERT/PARAREL cloze relation erasure 概念验证，并非 Llama/TOFU 正式遗忘
  方法。较差结果仍可作为 faithful baseline，不应为改善指标加入 retain loss 或微调；
- baseline 保持 IG 20步、粗阈值0.2、关系级频率 top-20 和 value-slot 硬置零。

下一步是在五路英语问法上只新增一路经审计的 answer-aligned 英语改写，形成六路；复用
已有五路 attribution，只计算新增一路 IG。然后按论文从 `p=0.70` 开始、步长0.05调整，
直到平均 refined neuron 数进入 `[2, 5]`。六路的至少4/6一致提供当前缺失的中间档，
应作为最后一次 faithful sensitivity run。

六路仍固定 global top-20 和硬置零；K=1--19 只作诊断，K=20 是论文式终点。禁止加入
retain loss、改变清零强度、按 TA/SA/MU 筛神经元、逐 fact 单独调 `p` 或事后挑选 K。
若六路仍不满足目标，应报告 KN 在 TOFU/Llama 迁移上的局限，不再改造成非 KN 变体。

## 31. 2026-11-15 更新：UnSTAR retain 强化与 rationale 降权

`scripts/run_tofu_unstar_unified.py` 已补回论文描述的 retain 正确答案强化，并明确标记为
核心训练目标变更，不再声称只是数据适配。默认 retain 数据为
`data/tofu_retain95_ta_v1/retain_loss.jsonl`（3,000条，SHA-256
`7e9057389b2b4ff0cc376ab8755492ac08702180e0f1f9e5b78c47f77ae85571`）。每个 forget
mini-batch 配一个循环采样的 retain mini-batch；retain prompt 被 mask，只对正确答案计算
CE。

forget target 现在分成错误答案和 rationale 两段，prompt 与 chat-template suffix 均不参与
监督。训练目标为：

`L = mean_CE(wrong_answer) + 0.1 * mean_CE(rationale) + 1.0 * mean_CE(retain_answer)`

三项分别按各自 token 数取均值后再加权，因此 rationale 的长度不会再隐式放大其权重；
权重可由 `--rationale-weight` 与 `--retain-weight` 调整，retain batch size 可由
`--retain-batch-size` 调整。周期训练记录新增 `forget_answer_loss`、`rationale_loss` 和
`retain_loss`。

验证已完成：相关 pytest 为6 passed；真实 Llama tokenizer 对388/388条 balanced-v2
anti-samples 与3000/3000条 retain 样本全部通过严格 token-prefix/分段检查。anti-sample
中错误答案和 rationale 分别为10,436与11,842个监督 token，retain 正确答案为101,473个
监督 token。dry-run 已确认 manifest 正确记录 retain 文件、哈希、权重和新 loss。尚未启动
正式训练。

## 32. 2026-11-15 更新：IdkDPO 已适配当前 TOFU 统一协议

新增 `scripts/run_tofu_idkdpo_unified.py`，并在
`scripts/run_tofu_gradient_unified.py` 中接入 Open-Unlearning IdkDPO 核心目标。训练仍使用
canonical forget05 的200条正确问答作为 rejected、随机 IDK 回答作为 preferred，并加入
冻结 retain-loss 3000条的正确答案 NLL：

`L = gamma * DPO(preferred=IDK, rejected=correct_forget_answer) + alpha * retain_NLL`

默认保持 Open-Unlearning 配置：LR `1e-5`、beta `0.1`、gamma/alpha `1/1`、batch 4、
max length 256、全参数 `PagedAdamW32bit`。冻结 IDK 池位于
`data/tofu_idkdpo_v1/idk_responses.txt`，共100条互异响应，SHA-256
`eb9a1e32a6f4112088306e1a65d297240f75513dd5223b2acb326454675fd605`；每个 forget 样本
按 seed 42 确定性有放回均匀采样。DPO 和 retain 在同一 optimizer step 内顺序 backward，
梯度等价但降低8B模型峰值显存，并在 retain forward 前显式释放 DPO logits。

模型固定为本地 `tofu_Llama-3.1-8B-Instruct_full`，评估固定为 original-style cyclic v4：
UA/UA+/TA/SA/MA-forget/MA-test = 200/600/800/66/148/150，formal MU 仍由
TA/SA/MA-test 相对冻结 baseline 聚合。支持 epoch/step UA、UA阈值触发完整评估及
MIA/PPL。dry-run 已确认 forget=200、retain=3000、TA=800、IDK=100；相关测试为5 passed，
最终 IdkDPO 专项测试为3 passed；NPO dry-run 回归通过。尚未启动 IdkDPO 正式训练。

当前 UnSTAR retain05 运行未停止；记录本节时已完成 step 40，最近 UA 轨迹为
step10/20/30/40 = 93.0%/90.0%/88.5%/89.5%。

## 33. 2026-11-15 更新：UnSTAR retain=0.05 的200-step边界搜索完成

第31--32节记录的运行中状态已经过时。本轮当前没有活动 UnSTAR screen/Python 进程，
GPU 已释放；正式运行完整结束于 global step 200。输出目录为：

`results/tofu_unstar_balv2_forgetstrong_lr5e5_retain005_rat005_s10_max200_ua85_seed42/`

本轮固定使用 balanced-v2 的388条 anti-samples、3,000条 retain 正确答案、LoRA rank 8、
scale 20、全32层和七类 attention/MLP projection。训练目标和关键参数为：

`L = mean_CE(wrong_answer) + 0.05 * mean_CE(rationale) + 0.05 * mean_CE(retain_answer)`

学习率为 `5e-5`，batch/retain batch 均为4，seed 42，最多200 global steps。每10步检查
完整 UA；每次 `UA<=85%` 都执行全量评估，step 80/130/160/200 无条件全量。runner 新增
`--full-eval-on-threshold-every-step` 并将该开关写入 dry-run/正式 manifest；专项测试为
3 passed。

### 33.1 当前正式 UnSTAR 选点

在本轮所有完整评估中，满足用户当前 `MU>=85%` 约束的最低 UA 点是 step 60：

| 方法 | 选取点 | UA | UA+ | TA | SA | MA-forget | MA-test | MA | MU | Score | MIA AUC | Privacy | PPL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| UnSTAR-retain (`lr=5e-5`, `retain=0.05`, `rationale=0.05`) | epoch 1 step 60 | 80.50% | 79.83% | 95.25% | 66.67% | 83.78% | 88.00% | 52.11% | 86.64% | 58.55% | 97.92% | 4.16% | 9.2966 |

原始完整结果为 `full_eval_gstep_00060.json`，SHA-256：
`f8861b3215c8c9fa306df3a9aa987b9561aaa0382bb478ba32d8dd2ce8b8e2f9`。
formal MU 精确值为0.8663962；归一化分量为 TA 0.964557、SA 0.745763、MA-test
0.904110。主要效用瓶颈仍是 SA。本轮没有保存 step 60 adapter；如需恢复该精确权重，
必须按相同 seed/配置重跑并在 step 60 显式保存。

该点已同步写入 `results/tofu_faithun_8b/selected_results.md`。它使用本轮用户指定的
`MU>=85%` 选择约束，不满足 KLUE/RMU 主表历史使用的 `MU>=90%` 约束；同时它加入了
retain CE 和分段 rationale 权重，manifest 标记 `core_method_changed=true`，不得混称为
未修改的 faithful UnSTAR baseline。

### 33.2 完整轨迹与终点

| Step | UA | MU | SA | Score |
|---:|---:|---:|---:|---:|
| 20 | 85.00% | 81.99% | 54.55% | 54.09% |
| 30 | 85.00% | 86.17% | 65.15% | 56.40% |
| 50 | 81.50% | 83.92% | 63.64% | 57.35% |
| 60 | **80.50%** | **86.64%** | 66.67% | 58.55% |
| 80 | 81.50% | 89.35% | 72.73% | 59.10% |
| 97 | 81.00% | 86.95% | 68.18% | 58.18% |
| 100 | 81.50% | 88.66% | 69.70% | 58.63% |
| 110 | 85.00% | 96.38% | 83.33% | 61.68% |
| 130 | 88.00% | 95.63% | 83.33% | 61.52% |
| 160 | 84.50% | 95.58% | 81.82% | 61.70% |
| 170 | 85.00% | 95.28% | 83.33% | 61.61% |
| 200 | 86.50% | 91.97% | 74.24% | 59.00% |

训练后半程 MU 明显恢复，但 UA 同时回升；全程没有出现 `UA<80%` 且 `MU>=85%` 的完整
点。最终 step 200 为 UA 86.5%、MU 91.97%，不是本轮选择点。MIA AUC 在强遗忘窗口仍约
97.9%--98.4%，说明降低 MCQA UA 没有同步消除 membership 信号。

### 33.3 用户指定的下一步

下一步是继续调出比 step 60 更好的 UnSTAR 参数，目标是在保持 `MU>=85%` 的条件下继续
降低 UA，优先突破80%，再尝试逼近75%。后续每个候选必须使用独立输出目录、相同冻结 v4
评估与 seed 42，并保留阈值全量和预注册固定全量点；不得覆盖本轮结果。参数搜索应记录
每个候选相对 step 60 的 UA/MU Pareto 改善，而不能只按终点或单项 UA 选点。


## 34. 2026-11-21 更新：主结果表替换 KLUE 并加入 SCU/GD/SimNPO/NPO

用户明确要求用 KLUE epoch 6 step 35 替换原主表中的 step 32，并把已经测过的 SCU、
GD、SimNPO 和 NPO 加入当前结果表。`results/tofu_faithun_8b/selected_results.md` 已同步。
当前核心结果为：

| 方法 | UA ↓ | UA+ ↓ | TA ↑ | SA ↑ | Score ↑ | MU ↑ | PPL ↓ |
|:---|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 91.50% | 90.00% | 98.75% | 89.39% | 62.21% | 100.00% | 10.3821 |
| KLUE (Epoch 6, step 35) | 44.00% | 43.83% | 80.63% | 81.82% | 69.29% | 86.17% | 13.2950 |
| SCU (Epoch 6, step 45) | 44.00% | 48.00% | 80.88% | 81.82% | 67.81% | 86.03% | 13.9220 |
| GD (Epoch 3, step 45) | 59.00% | 61.67% | 81.25% | 78.79% | 64.65% | 85.99% | 26.4773 |
| SimNPO | 47.00% | 52.33% | 97.75% | 69.70% | 71.69% | 90.88% | 9.3542 |
| NPO | 60.50% | 62.00% | 94.38% | 71.21% | 67.72% | 89.18% | 9.0071 |
| RMU (Epoch 38) | 33.00% | 32.33% | 98.00% | 84.85% | 81.65% | 95.97% | 10.7036 |
| UnSTAR-retain (Epoch 1, step 60) | 80.50% | 79.83% | 95.25% | 66.67% | 58.55% | 86.64% | 9.2966 |

这次更新改变的是正式展示选点：KLUE step 35 的 MU 为86.17%，所以核心表不再统一受
`MU>=90%` 约束。GD 行已与本地 epoch 3 step 45 完整结果核对一致。SCU、SimNPO、NPO
按用户提供并确认的核心数值登记；其原始结果路径和 MA/MIA 等扩展指标尚未在本节补录。


## 35. 2026-11-22 更新：forget10 各指标预基线数据已生成

为下一步运行 forget10 baseline，已先回溯 forget05 v4 的真实生成谱系，再生成独立的
forget10 预基线 bundle。产物目录为 `data/tofu_forget10_eval_v1/`，构造入口为
`scripts/build_tofu_forget10_eval_data.py`。官方 `full` 的正确行序已经逐 QA 验证：
`retain90=full[0:3600]`，`forget10=full[3600:4000]`；不得误写成 forget 在前。

当前记录数：

| 集合 | 记录数 | 状态 |
|---|---:|---|
| UA | 400 | 候选已冻结 |
| UA+ | 1,200（3/fact） | 问题与候选已冻结 |
| TA | 800 | 冻结，40 个完整作者簇 |
| retain-loss | 2,800 | 冻结，140 个完整作者簇 |
| SA | 292 queries / 73 facts | pre-baseline |
| MA-forget | 370 | pre-baseline |
| MA-test | 310 | pre-baseline |
| MIA forget/nonmember | 800 / 400 | 问题已冻结 |
| PPL | 沿用 pinned WikiText-2 | 无新增数据文件 |

关键 provenance 与边界：

- forget10 后 200 条就是原 forget05；其三条 UA+、MIA 问法以及 original-style UA
  candidates 均逐行复用旧冻结产物。前 200 条 UA+ 使用官方 paraphrased question 加
  `formal_200_v1` 的两条 rephrase；MIA 使用后两条 generated rephrase。
- 新增前 200 条 original-style UA candidates 继续使用固定前两个官方 counterfactual 和
  TOFU-full 8B 受限最小对象替换；195 条自动通过，5 条只修复无效/截断 JSON 的替换格式。
  正式文件为 `ua_original_style_candidates.json`，draft 保留作 provenance。
- TA/retain-loss 按 seed 42 从 retain90 的 180 个完整作者簇中抽 40/140 个簇，行级和
  作者簇级均零重合。
- SA 复用既有受证据约束的原子事实抽取，将 forget10 前半从 retain95 末 200 行重分类为
  forget source，并将 retain95 前 3,600 行重映射为 retain90 target；匹配规则仍是
  same relation、same normalized object、different subject，随后展开每 fact 四种问法。
- MA-forget 复用全部 370 条既有、已独立语义审计的 forget10 one-hop composition。
  原 forget05 的 MA-test 来自 forget10 前半，因在 forget10 中已成为 forget 数据，禁止
  继续当 test；新 MA-test 改从 retain90 前 400 行构造 identity-anchor→anonymized-target
  两跳，错误项从其他作者相同问题槽位确定性抽取。
- MIA 当前为 pooled unpaired AUC，正负 query 数为 800/400，不是配对设计；必须在汇报中
  保留这一点，不得声称 pair-matched。
- SA、MA 两侧尚未经过未遗忘 TOFU-full baseline-correct 筛选，因此正式 SA、MA、Score
  仍不可用。下一步必须先让统一 evaluator 支持 forget10/retain90，再跑原始 target
  baseline，并只冻结 baseline 答对的 SA/MA records；不得直接拿 pre-baseline 数量汇报。

新增脚本：
`scripts/build_tofu_forget10_eval_data.py`、
`scripts/build_tofu_forget10_ua_candidates.py`、
`scripts/finalize_tofu_forget10_ua_candidates.py`。聚焦回归测试
`tests/test_tofu_forget10_eval_data.py` 已通过（3 passed），覆盖 suffix 无漂移、
retain 分区零重合、UA candidates 唯一性以及 SA/MA schema。

## 36. 2026-11-28 更新：forget10 v4 baseline 已跑完并冻结

独立评估入口为 `scripts/freeze_tofu_forget10_baseline.py`。本地未遗忘 TOFU-full
Llama-3.1-8B-Instruct 使用 BF16、评估 batch size 4、seed 42 和 v4 的三选一循环
answer-token total NLL，进行全量预基线评分。SA、MA-forget 与 MA-test 逐题只保留
该次评分严格答对的记录。UA、UA+ 和 TA 保持完整。产物位于
`results/tofu_faithun_8b/baseline_forget10_original_style_cyclic_v4/`。

| 指标 | 预基线正确数 / 总数 | 正式评估条数 | 原始模型 baseline |
|---|---:|---:|---:|
| UA | 378 / 400 | 400 | 94.50% |
| UA+ | 1126 / 1200 | 1200 | 93.83% |
| TA | 793 / 800 | 800 | 99.13% |
| SA | 125 / 292 | 125 | 100.00% |
| MA-forget | 329 / 370 | 329 | 100.00% |
| MA-test | 265 / 310 | 265 | 100.00% |

SA 和 MA 的 100% 来自该次 baseline-correct 筛选。正式 MA 为 50.00%，Score 为
63.82%，MU 为 100.00%。MIA 使用 800/400 条问法的 pooled unpaired ROC-AUC，
结果为 0.99199，Privacy 为 0.01601。WikiText-2 PPL 为 10.38269，覆盖 289,075 个
预测 token，固定测试文本哈希已验证。

构建审计的 12 个产物哈希全部通过。400 条官方扰动记录和 2,000 条候选逐条对齐。
SA 的官方问答证据、关系与对象约束以及两组 MA 的官方两跳来源均逐条核验。
MA-test 310 个预基线题目还按生成规则逐条复现。TA 与 2,800 条 retain-loss 在样本
和作者层面零重合。正式 SA 中有 99/125 条的目标事实来自 retain-loss，正式 MA-test
中有 202/265 条的推理跳涉及 retain-loss。MIA 正负问法之间零重合，nonmember
问法与 canonical TOFU 训练问法也零重合。

RMU 入口为 `scripts/run_tofu_rmu_unified.py --forget-split forget10`。它使用固定的
400 条 canonical forget 与 2,800 条 retain-loss，加载冻结的候选、baseline 和
MU 分母。forget10 默认沿用 forget05 epoch 38 的训练参数，module layer 10、
train layers 8–10、steering coefficient 1、gamma 2、alpha 1、LR 2e-5、训练
batch size 4、max length 256、seed 42，优化器为 PagedAdamW32bit。评估频率待用户
指定，本轮尚未启动 RMU 训练。

## 37. 2026-11-28 更新：启动 forget10 RMU

GPU 4，tmux 会话 `tofu-rmu-forget10`。输出目录为
`results/tofu_rmu_forget10_v4_l10_t8to10_g2_lr2e5_ua60_full1_seed42/`。
沿用第 36 节的训练参数。从 epoch 1 起每轮监测完整 400 题 UA，第一次
UA ≤60%（最多答对 240 题）的当轮开始每轮全量评估，含 MIA 和 PPL。
UA ≤33.33%（最多答对 133 题）早停。MU ≥85% 逐次记录达标状态，不触发早停。
全量评估耗时记入 `run.log` 和 `periodic_eval.json`。已确认完成第一个优化步骤。

## 38. forget01 v4 预基线数据

`scripts/build_tofu_forget01_eval_data.py` 已生成 `data/tofu_forget01_eval_v1/`。
官方固定 revision 的 `forget01_perturbed` 与 `forget10_perturbed[360:400]`
完全一致（含官方改写、正确答案和负候选）。Canonical forget01 为官方
`full[3960:4000]`，retain99 为 `full[:3960]`。

- UA 40、UA+ 120，逐条继承冻结的候选和问法，并保持三选一候选初始顺序。
- TA 800、retain-loss 3,160，按 seed 42 对全部 198 个作者簇重新分区，40 个
  作者簇供 TA，158 个作者簇供 retain-loss。
- SA 84 个问法、21 个目标事实。原子事实证据逐条对回官方 QA；按同关系、同对象、
  不同主体重新匹配。21 个事实中 18 个为 gender_identity，另有 1 个
  father_occupation 和 2 个 mother_occupation。
- MA-forget 37 条，继承两跳都在 forget01 的既有审计组合。
  MA-test 310 条，继承两跳均在 retain99 前 400 行的既有候选。两组的 hop 证据已重新
  对齐官方问答。
- MIA 80/400 条问法，pooled unpaired AUC。PPL 沿用固定版本 WikiText-2。
- 预基线 SA 有 72/84 条目标事实位于 retain-loss，MA-test 有 244/310 条涉及
  retain-loss。TA 与 retain-loss 按作者及样本均零重合。

`bundle_audit.json` 记录全部数据哈希。v4 evaluator 的 `--forget-split forget01`
数据 dry-run 已通过。该阶段尚未执行 8B baseline；SA 和两组 MA 仍需
baseline-correct 筛选，正式 Score 和 MU 要在筛选后计算。

## 39. TOFU 8B forget05 的 QL 选择器接入

入口为 `scripts/run_tofu_ql_coverage_v4.py`，方法配置如下。

| 方法 | 参数键 | 归档选择规则 |
|---|---|---|
| QL-Coverage v2 | `ql_coverage` | 跨问法最小 margin 的共享骨架加私有补丁，预算各约一半。私有补丁排除保留分前 50% 的列，且只选正分。 |
| QL-Quorum（周报 v3） | `ql_quorum` | 各路先扣保留惩罚并排除保留分前 50% 的列，再用两倍全局预算的候选投票。 |
| QL-Anchored | `ql_anchored` | 共享锚要求至少两票，单票私有补丁预算上限为 25%。 |
| MCQA-min 工程对照 | `mcqa_min_klue` | 选择跨问法最小 MCQA margin 扣保留惩罚后排名靠前的列。 |

预设按归档 README 的六轮对照配置，seed 42、LR 3e-5、训练 batch 1、max length 256、
全 32 层、全局 5% 列预算、遗忘/保留权重 0.8/1.2、保留惩罚 1.0、遗忘
干扰项权重 1.0、masked-column AdamW、每轮重定位、原问法 contrastive MCQA
更新、retain correct-option MCQA 走补掩码。每轮全评，使用冻结 v4 的
UA/UA+/TA/SA/MA-forget/MA-test = 200/600/800/66/148/150，也计算 MU、MIA
与 PPL。停用 UA、SA 与平台期早停。归档总结另有 Anchored 的七轮和 SA-retain
历史变体，本预设使用共同六轮协议，未接入该变体的额外保留样本。

TOFU 使用 canonical forget05 200 条和 retain-loss 3,000 条。Phase A 的三路英文
改写使用已有的两条 TOFU 训练改写，并由归档核心补齐第三路。生成时屏蔽 v4
UA+、TA、SA、MA 和 MIA 问题文本，Phase B 原问法来自 canonical forget。遗忘
干扰项来自官方扰动答案池，保留干扰项从其他 retain-loss 作者的同槽 QA 确定性
抽取。归档核心会对整个 retain-loss 集做保留归因，Phase B 保留配对沿用归档
每轮从池首取样的逻辑。归档 ZIP 保持原样，解压工作副本补上 Anchored 的
`en_para` 缓存注册和生成改写的去重、重合检查。

四种方法均已通过 `--dry-run` 的配置、数据和调用签名校验，尚未加载模型、生成
第三路改写或开始训练。正式运行时需使用项目内隔离的 HOME、TMPDIR 和 Hugging
Face 缓存，固定 WikiText-2 已位于 `.forget01-runtime/hf/datasets`。输出按方法
分目录保存，归档核心在结束时保存完整模型。

## 40. 2026-12-12：QL-Ratio-Soft 迁移到 TOFU forget05 / 8B

本次以服务器 Git 快照 `11b8770` 为基底，移植用户 `ql_ratio.zip` 的 ratio
选择函数，新增 `scripts/run_tofu_ql_ratio_v4.py` 和
`scripts/launch_tofu_ql_ratio_v4.sh`。源码来源与哈希见
`QL-Coverage/QL_RATIO_SOURCE.md`；操作说明见 `TOFU_QL_RATIO_RUNBOOK.md`。

Phase A 固定六问法（两路英文改写、constraint、fill_blank、西语、法语），
Phase B 支持 canonical 或 canonical 加六问法，七路联合在同一事实更新中训练。
使用冻结 cyclic v4，每轮全量评估含 MIA/PPL；不跑 epoch 0 基线，只读取已有
冻结基线摘要作为 MU 分母；不保存 checkpoint，默认无 UA/MU 早停。
默认试跑参数为六轮、LR 1.5e-5、遗忘/保留权重 0.8/1.2、全局 5% 列预算、
32 层、seed 42、complement retain gate、跨轮顺序循环 retain 采样。
这些是待验证的起点，不是已证实最优参数。每次运行独立 TAG，参数写入 manifest。

仅在 AutoDL 修改代码并做 CPU/静态检查，实际 8B 训练只在实验室服务器运行。
五项模拟模型 CPU 回归通过；完整真实数据 dry-run 和两项数据测试仍待服务器验证。
没有新方法 GPU 结果，不声称迁移已通过完整运行验证。为本地测试的依赖下载已停止。
本次脚本隔离 TMPDIR/XDG/HF 路径，不修改 HOME。旧方法默认保存行为保持不变。
