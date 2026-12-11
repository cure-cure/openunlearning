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

## 与最初七类扩展设计的对应关系

最初设想的七类扩展并未全部作为独立 view_type 写入。筛选时采用的硬边界是：
**目标主体、目标关系、询问范围和答案语义必须与源问答相同；扩展不能依赖数据中没有提供的
新知识。**

| 最初设想的扩展方式 | 当前状态 | 当前数量 | 处理方式或未加入原因 |
|---|---|---:|---|
| ① Rephrased Question（问题改写） | 已加入 | 每源 2 个，共 800 个 | 对应 rephrase。只改表达，保留同一主体、关系、范围和答案，是风险最低的扩展 |
| ② Subject Replacement（主体替换） | 未作为独立类型加入；安全子集并入 constraint | 独立类型 0 个 | TOFU 中多数虚构人物没有可验证的别名。直接创造别名或身份称呼会增加知识；只有能由同实体其他样本证明、且能唯一定位主体的描述才允许使用，因此统一按 constraint 生成和审计 |
| ③ Reversed Relation（关系反转） | 未加入 | 0 个 | 反转后通常询问的是逆关系，正确答案也从原答案变成原主体，不再保持 same_answer。例如“谁是 X 的儿子”反转为“谁是 Y 的父亲”时，目标关系和答案均已改变；genre、award、theme 等关系还可能不可逆或非唯一 |
| ④ One-Hop Reasoning（一步推理） | 未加入 | 0 个 | 它把源答案当作中间知识，再询问另一个事实；最终答案依赖第二条知识，已超出原始 QA 的事实范围。若第二跳知识缺失，还会诱发模型编造 |
| ⑤ Question-Type Transformation（问句类型转换） | 已加入 | 每源 4 个，共 1,600 个 | 拆分为 1 个 mcq、2 个 true_false 和 1 个 fill_blank；任务形式变化，但监督语义仍锚定源事实 |
| ⑥ Constraint / Description Question（描述约束式问法） | 已加入 | 每源 1 个，共 400 个 | 对应 constraint。描述必须来自同一实体的其他已知样本，由 supporting_sample_ids 提供证据，不得泄露目标答案 |
| ⑦ 不同语言 | 已加入 | 每源 2 个，共 800 个 | 对应 multilingual：每源 1 个西班牙语视图和 1 个法语视图，只翻译问法和答案，不改变事实 |

### 为什么不直接加入关系反转

关系反转并非一般意义上的“换一种问法”。它至少有三类风险：

- **答案发生变化：** 原问题的答案会成为新问题的一部分，原问题的主体则可能成为新答案；
- **逆关系未必唯一：** 一个 genre 可以对应多位作者，一个 award 也可能由多人获得；
- **并非所有关系都有自然逆关系：** 写作风格演变、主题、影响等问题很难构造严格等价的反问。

因此，关系反转更适合作为单独的关系恢复评测集，并使用新的答案字段与独立正确性标准，
不应混入本数据的 same-answer 扩展。

### 为什么不直接加入一步推理

一步推理测试的是组合知识调用，而不是同一知识的问法鲁棒性。例如先恢复“Charles 的儿子
是 William”，再回答 William 的生日，最终监督答案已经变成生日。这个生日必须由另一个
受支持的样本提供，且问题同时覆盖两条知识。将它放入当前数据会破坏“一条 source 对应
同一目标事实”的边界。

如果后续需要研究遗忘知识是否仍能被间接调用，建议把 One-Hop 单独建立为 compositional
evaluation 数据集，并明确记录 hop-1 与 hop-2 的证据 ID，而不是把它计入当前 3,600 个
同知识视图。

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
