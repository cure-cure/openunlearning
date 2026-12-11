# Soft Coverage Unlearning（SCU）方法锁定

> 日期：2026-08-30  
> 地位：**论文主方法（唯一）**。不再叠 CAR/ROS/CISU/Remap 等第二方法名。  
> 代码入口：`soft_coverage=freq_cont` / `--stage scl_faithun`（实现名 SCL = 本方法）。

---

## 1. 一句话贡献

**Query Localization 证明：K_I 上硬多 query 交集近空，单 query KN 编辑失败。**  
**SCU**：对同一事实的多条 query 分别取 top-KN，用 **软覆盖频率** 聚合成连续门控 \(g_i\)，在 FFN 上做门控 GAret——把「空交集」变成可更新的覆盖。

---

## 2. 方法定义（论文算法）

**输入**：forget 事实 \((q,a)\)、邻居问法 \(\{q^{(1)},\ldots,q^{(K)}\}\)、retain 集。

**Phase A — Soft Coverage Localization**

1. 对每个 \(q^{(k)}\) 算 paper I-score → 每层 top-\(\rho\) 硬掩码 \(M^{(k)}\)
2. 覆盖频率：\(f_i = \frac{1}{K}\sum_k M^{(k)}_i\)
3. 连续门控：\(g_i = f_i^{\gamma}\)（**禁止** harden 成硬 top-k；那会退化成 KLUE）

**Phase B — Gated GAret**

\[
\mathcal{L} = -\lambda_f\,\mathrm{CE}_{\mathrm{forget}} + \lambda_r\,\mathrm{CE}_{\mathrm{retain}}
\]

梯度仅在 down_proj 上按 \(g_i\) 缩放。

**可选同一方法内的 Update 对齐（消融，不另起方法名）**

- **base-q**：forget CE 只用规范问 \(q\)（默认 SCU）
- **coverage-consistent**：forget CE 对同一套 \(\{q^{(k)}\}\) 取均值（曾称 MR-all）——动机是「定位覆盖哪条路由，更新就打哪条」

---

## 3. 与 KLUE / QL-KLUE 的差异（审稿人一问）

| | KLUE | QL-KLUE (CS) | **SCU** |
|--|------|--------------|---------|
| 多 query | 否 / 浅前缀 | 硬 CS 阈值 | **软频率覆盖** |
| 掩码 | 硬 top-\(\rho\) | 硬 CS≥τ（K_I 上易空） | **连续 \(g_i\in[0,1]\)** |
| K_I 假说 | 单 query 足够 | 硬一致性 | **覆盖而非交集** |

---

## 4. 已沉淀结论（只保留对 SCU 有用的）

| 设计选择 | 结论 | 论文角色 |
|----------|------|----------|
| 连续 soft vs harden | harden ≈ KLUE，丢掉 3B diverse 增益 | **主消融：必须 soft** |
| prefix vs diverse 邻居 | 3B diverse UA‡ 0.818 < KLUE 0.828 | **query 协议消融** |
| γ=2 harden | 否决 | 不进主配置 |
| coverage-consistent update | 1B UA‡ **0.626**（深忘）但 TA 0.69；3B 无增益 | **Update 消融**；主表慎用或标「强遗忘变体」 |
| 当前主表 | **A2**：1B 0.687/0.735/0.585；3B 0.828/0.791 | 干净主点 |
| soft γ=2（A6） | 与 A2 持平/略差 | γ 旋钮暂关闭 |

**默认主配置（A2，2026-08-30）**

- gate：`freq_cont`，γ=1，**no harden**，**base-q**（无 multi_route）
- neighbors：`diverse`
- 结果：1B UA‡0.687 TA**0.735** Score**0.585**（微优于 KLUE）；3B ≈KLUE（0.828/0.791）
- 训练：20ep，λ_f=0.7，λ_r=1.0，lr=1e-5，early@0.33

---

## 5. 消融表（论文 Table 结构）

| ID | 改动 | 目的 |
|----|------|------|
| A0 | KLUE（硬 top-ρ，单 query） | 基线 |
| A1 | SCU soft + prefix + base-q | 软覆盖最小实现 |
| A2 | SCU soft + diverse + base-q | **主方法候选** |
| A3 | SCU + harden | 证明连续门必要 |
| A4 | SCU + coverage-consistent update | 定位–更新对齐 |
| A5 | shuffle soft 门控 | 选择性对照 |
| A6 | γ∈{1,2} soft（不 harden） | 门控锐度 |

禁止再开：独立 Remap 方法、裸 ROS、tip、CISU 当主方法（最多 related / 未来工作）。

---

## 6. 成功判据

同 FaithUn 协议、≥ **Llama-3.2-1B** 与 **Qwen2.5-3B**：

1. **主目标**：相对 KLUE，**Pareto 不差**（UA‡≤ 且 TA≥）并争取 Score↑  
2. **最低线**：至少一模型 UA‡ 明显优于 KLUE，另一模型不显著更差  
3. **叙事线**：消融证明「软覆盖」是增益来源（A3/A5 对照成立）

---

## 7. 下一跳实验（只做 SCU 内部）

**目标**：定主表默认 = **A2（soft + diverse + base-q）**，并补齐缺的消融，而不是发明新方法。

| 顺序 | 实验 | 为何 |
|------|------|------|
| 1 | **统一复跑 A2**：1B+3B，显式 `--no-scl_harden --scl_gate_power 1.0 --scl_query_mode diverse`，无 multi_route | 消除早期默认 harden/γ 混乱，得到干净主数字 | ✅ 完成 |
| 2 | **A3 对照**（已有 v2 harden）写进表即可，一般不重跑 | 证明 soft 必要 | ✅ |
| 3 | **A6 soft γ=2**（不 harden）1B+3B | 锐化连续门、加强遗忘 | 进行中 |
| 4 | 若仍贴 KLUE：同 \(\mathcal{L}\) 内调 λ_r∈{1.0,1.5} | 稳 TA | 待定 |
| 5 | A4 coverage-consistent 仅附录 | 1B 深忘已证实 | 附录 |

探针：仅当改 **门控公式或邻居定义** 时重跑 `probe_ql_soft_coverage` / `probe_scl_diverse`；纯 λ 改动可直接 FaithUn。

---

## 8. 写作大纲（投稿用）

1. Motivation：QL → K_I → 硬 CS/交集失败  
2. Method：Soft Coverage \(g_i=f_i^\gamma\) + gated GAret  
3. Why not harden / why diverse queries  
4. Experiments：FaithUn 1B/3B；消融 A0–A6  
5. Analysis：覆盖密度、与 CS 空掩码对比、路由 CE  

---

## 9. 纪律

- 新 idea 先问：**这是 SCU 的哪一个设计旋钮？** 答不上来 → 不做。  
- 日志与 stage 名可保留 `scl_*`，对外统称 **SCU**。  
- CISU / SAE / Remap：**冻结**，除非主线 SCU 被证伪后由用户重新拍板换轨。
