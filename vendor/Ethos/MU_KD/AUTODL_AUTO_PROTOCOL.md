# AutoDL 科研自动化协议（Agent 执行，用户可不操作）

## 终极目标

探索并验证一种针对 **K_I** 的遗忘方法，须同时满足：

1. **理论充分**——以 **Query Localization (ICLR 2025)** 为地基，对齐 FaithUn  
2. **创新足够**——相对 KLUE / CAR 有可辩护差异，且是 **QL 的延伸**（可支撑论文）  
3. **效果底线**——同一协议下 **整体强于 KLUE**；**至少 1B + 3B 两模型验证**

**硬约束**：一切主线方法必须建立在 QL 上。与 QL 脱钩的技巧最多作消融。  
**流程强制**：**QL 假说 → 探针 →（仅 SUPPORT 时）FaithUn → 文档 → 跨模型**。禁止盲扫。

**当前主线（2026-08-30 锁定）**：**Soft Coverage Unlearning（SCU）**  
— 论文唯一主方法。QL 指出 K_I 上硬交集近空；SCU 对每 query 的 KN 做 **软覆盖门控** \(g_i=f_i^\gamma\)，再掩码 GAret。  
— 细则与消融表：`MU_KD/results/SCU_method_lock.md`  
— 实现名 `scl_faithun` / `soft_coverage=freq_cont`（= SCU）。  
— **禁止**再叠 Remap/ROS/CISU 当新主方法；coverage-consistent update 仅作 SCU 消融。

参考锚点（同协议）：1B KLUE UA‡≈0.687 TA≈0.733；3B KLUE UA‡≈0.828 TA≈0.795。  
成功线：相对 KLUE **Pareto 不差** 并争取 Score↑；≥两模型。

---

## 运行模式

1. **`preflight`**：Cursor 额度 + 磁盘（不够则 `clean`）  
2. **探针**（`probe_*.py`）→ 写入 `KI_experiment_log.md`  
3. 仅当探针出现 **SELECTIVE / 优于随机或优于 KLUE 方向信号** 时，才上 FaithUn  
4. `sync` → `run` → `status` → `fetch --append-log` → 结论 → 下一跳  
   过夜/长任务加 `--shutdown`：任务结束（成功或失败）后执行实例 `shutdown` 停计费。已在跑的任务用 `arm-shutdown --name <job>`。立刻关机：`shutdown`。  

---

## 停机条件

| # | 条件 |
|---|------|
| S1 | **Cursor 额度已用 ≥ 50%**（`cursor_quota.json`） |
| S2 | 负向主线合理探针+对照已穷尽，仍无法证明强于 KLUE |
| S3 | 清盘后 avail < 4G |
| S4 | 用户停止 / 实例关机 |
| S5 | 同一负向假说连续 ≥3 次 FaithUn 不优于 KLUE Pareto → 换角度或结案 |

Cursor 额度 Agent 无法自动读；空值时先问用户。`run` 对 `probe_*` 任务在 pct 为空时仅警告可继续；**全量 FaithUn 必须已填 pct 且 <50%**。

---

## 实验文档

`Ethos/MU_KD/results/KI_experiment_log.md` — 每次探针/FaithUn 必记。

---

## 自动清盘

Avail < 8G 或 Use% ≥ 85% → 删 `cisu_*` 等；永不删 `keep_ckpts` 中的 memorized。

---

## 负向探针优先队列

| 序 | 探针 | 假说 |
|----|------|------|
| P1 | `probe_negative_selectivity.py` | 哪类负向步（raw GA / MQ 均值 / ⊥retain / mid / qkv）更 SELECTIVE |
| P2 | （视 P1）层间或 token 位置消融 | 进一步收窄编辑面 |
| P3 | 小规模 FaithUn | 探针最优配置 vs KLUE |

CISU α/β 盲扫已关闭（仅作已记录消融）。
