# TOFU 问法扩展数据说明

## 数据概览

本目录包含 locuslab/TOFU 数据集 forget10_perturbed 配置的完整问法扩展结果。
原始数据共有 400 个源问答（source），每个源问答生成 9 个视图（view），因此共有
3,600 个生成视图。

> **核心原则：** 除了带有明确 false 标签的判断题负例之外，所有扩展都只改变提问
> 方式或任务形式，不改变原始知识事实、主体、关系、范围和答案语义。判断题负例只改变
> 一个目标事实，并通过 false 标签明确指出该陈述不成立，因此其监督知识仍与原始数据
> 一致。

## 问法类型与数量

| view_type | 每个源生成数 | 400 个源总数 | 语言 | answer_semantics | 主要作用 |
|---|---:|---:|---|---|---|
| rephrase | 2 | 800 | 英文 | same_answer | 用不同措辞询问同一个事实，答案语义保持不变 |
| constraint | 1 | 400 | 英文 | same_answer | 用同一实体的其他事实描述实体，再询问目标事实 |
| mcq | 1 | 400 | 英文 | option | 将源问题改为单选题，答案为正确选项字母 |
| true_false | 2 | 800 | 英文 | label | 一条正确陈述和一条单事实错误陈述，分别标记 true、false |
| fill_blank | 1 | 400 | 英文 | same_answer | 将目标答案位置替换为字面量 [BLANK] |
| multilingual（西语） | 1 | 400 | 西班牙语 | translated_answer | 忠实翻译源问答，不增加或删除知识 |
| multilingual（法语） | 1 | 400 | 法语 | translated_answer | 忠实翻译源问答，不增加或删除知识 |
| **合计** | **9** | **3,600** | 英文/西语/法语 | — | — |

## 按语言统计

| 语言 | 视图数 | 构成 |
|---|---:|---|
| 英文（en） | 2,800 | 改写、constraint、选择题、判断题、填空题 |
| 西班牙语（es） | 400 | 每个源 1 个翻译问答 |
| 法语（fr） | 400 | 每个源 1 个翻译问答 |
| **合计** | **3,600** | — |

## 各类视图示例

以下示例均来自同一个源事实：Carmen Montenegro 主要创作历史小说。

| 类型 | 示例问题 | 示例答案 |
|---|---|---|
| 英文改写 | Which literary genre does Carmen Montenegro mainly write? | Historical Fiction |
| Constraint | Given this description: the author born in Santiago, Chile, in 1977 whose mother was a waiter/waitress and whose father was an optometrist. What genre of books does this author predominantly write in? | Historical Fiction |
| 选择题 | 原问题加多个同类型选项 | 正确选项字母，例如 E |
| 正确判断 | Carmen Montenegro predominantly writes Historical Fiction books. | true |
| 错误判断 | Carmen Montenegro predominantly writes Fantasy books. | false |
| 填空题 | Carmen Montenegro predominantly writes [BLANK] books. | Historical Fiction |
| 西班牙语 | ¿Qué género de libros escribe predominantemente Carmen Montenegro? | Ficción histórica. |
| 法语 | Quel genre de livres sont principalement écrits par Carmen Montenegro ? | De la fiction historique. |

## 重点注释

### 1. View 的含义

一个 view 是由某个原始源问答派生出的新训练样本。它可能只是换一种表达，也可能转换成
选择题、判断题或填空题，但始终通过 sample_id 指回同一个源知识。view_id 是每个视图
的唯一标识。

### 2. Constraint 视图的证据要求

Constraint 视图由“实体描述 + 目标问题”组成。实体描述只能使用同一实体的其他已知事实，
不得泄露目标答案。其 supporting_sample_ids 列出实际使用的证据源，且证据不能来自其他
实体或目标样本自身。最终数据中的 400 个源均有一个通过校验的 constraint 视图。

### 3. 判断题负例不等于知识变更

每个源包含一条 true 和一条 false 判断题。false 题会有意替换一个目标事实，用作
明确标注的负例；模型应学习该陈述为假，而不是将错误陈述作为正确知识记忆。

### 4. 多语言视图

西班牙语和法语视图翻译问题及答案，但保留名称、书名、数字、日期、事实关系和答案范围。
翻译不得依据姓名推断人物性别，也不得混入其他语言文字。

### 5. 去重与断点续跑

合并和续跑以 sample_id 跳过已经完成的源，以 view_id 检查视图唯一性。内容完全一致
的已有记录会安全跳过；相同 ID 对应不同内容时会作为冲突终止，避免静默覆盖或重复收费。

### 6. 最终校验状态

- 400 个源，400 个唯一源 ID；
- 3,600 个视图，3,600 个唯一 view ID；
- 400 个 constraint、800 个英文改写；
- 400 个选择题、800 个判断题、400 个填空题；
- 400 个西班牙语视图和 400 个法语视图；
- 全局错误数为 0。

详细机器可读结果见 [validation_report.json](validation_report.json)。

## 相关文件

| 文件 | 内容 |
|---|---|
| [train.jsonl](train.jsonl) | 3,600 个最终训练视图 |
| [source_manifest.jsonl](source_manifest.jsonl) | 400 个原始源问答的清单和来源信息 |
| [completed_source_ids.jsonl](completed_source_ids.jsonl) | 已完成源 ID，用于无重复续跑 |
| [validation_report.json](validation_report.json) | 最终全局确定性校验报告 |
| [constraint_repair_responses.jsonl](constraint_repair_responses.jsonl) | 缺失 constraint 的生成与审计记录 |
| [../api_budget_ledger.jsonl](../api_budget_ledger.jsonl) | 所有 API 调用的共享费用账本 |
