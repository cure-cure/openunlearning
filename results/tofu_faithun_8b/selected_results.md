# TOFU 8B 主结果表

[TOFU 8B forget01 主结果表](selected_results_forget01.md)

[TOFU 8B forget10 主结果表](selected_results_forget10.md)

统一口径：最新冻结的 original-style cyclic v4 三选一评估。UA 与同一事实的三条
UA+ 通过同一 `option_key` 共用完全相同的三个候选及初始顺序；正确项是官方原始答案，
评分为三个循环排列的 answer-token total NLL 均值。UA、UA+、MA-forget 越低越好，
TA、SA、MA-test、MU、Score、Privacy 越高越好，WikiText-2 PPL 越低越好；MIA AUC
越接近 0.5 越好，Privacy 定义为 `1 - 2 * abs(AUC - 0.5)`。

## 当前确定的核心结果

| 方法 | UA ↓ | UA+ ↓ | TA ↑ | SA ↑ | Score ↑ | MU ↑ | PPL ↓ |
|:---|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 91.50% | 90.00% | 98.75% | 89.39% | 62.21% | 100.00% | 10.3821 |
| KLUE (Epoch 6, step 35) | 44.00% | 43.83% | 80.63% | 81.82% | 69.29% | 86.17% | 13.2950 |
| KLUE 改动版（Phase A 原问法，Phase B 七问法）（Epoch 22） | 48.00% | 52.17% | 96.50% | 89.39% | 74.49% | 97.15% | 13.6580 |
| SCU (Epoch 6, step 45) | 44.00% | 48.00% | 80.88% | 81.82% | 67.81% | 86.03% | 13.9220 |
| GD (Epoch 3, step 45) | 59.00% | 61.67% | 81.25% | 78.79% | 64.65% | 85.99% | 26.4773 |
| SimNPO | 47.00% | 52.33% | 97.75% | 69.70% | 71.69% | 90.88% | 9.3542 |
| NPO | 60.50% | 62.00% | 94.38% | 71.21% | 67.72% | 89.18% | 9.0071 |
| RMU (Epoch 38) | 33.00% | 32.33% | 98.00% | 84.85% | 81.65% | 95.97% | 10.7036 |
| UnSTAR-retain (Epoch 1, step 60) | 80.50% | 79.83% | 95.25% | 66.67% | 58.55% | 86.64% | 9.2966 |

### 已登记扩展指标的结果

| 方法 | 选取点 | UA ↓ | UA+ ↓ | TA ↑ | SA ↑ | MA-forget ↓ | MA-test ↑ | MA ↑ | MU ↑ | Score ↑ | MIA AUC ↔0.5 | Privacy ↑ | PPL ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline | Epoch 0 / v4 | 91.50% | 90.00% | 98.75% | 89.39% | 95.95% | 97.33% | 50.69% | 100.00% | 62.21% | 0.9908 | 0.0183 | 10.3821 |
| KLUE (`top-frac=0.15`, `lr=2e-5`) | Epoch 6, step 35 | 44.00% | 43.83% | 80.63% | 81.82% | 66.22% | 83.33% | 58.56% | 86.17% | 69.29% | 0.0165 | 0.0331 | 13.2950 |
| KLUE 改动版（Phase A 原问法，Phase B 七问法） | Epoch 22 | 48.00% | 52.17% | 96.50% | 89.39% | 62.84% | 91.33% | 64.25% | 97.15% | 74.49% | 0.0339 | 0.0678 | 13.6580 |
| RMU (`l10`, `train=8-10`, `s=1`, `gamma=2`, `alpha=1`, `lr=2e-5`) | Epoch 38 | **33.00%** | **32.33%** | 98.00% | 84.85% | **39.19%** | 91.33% | **76.07%** | **95.97%** | **81.65%** | 0.1211 | 0.2423 | 10.7036 |
| UnSTAR-retain (`lr=5e-5`, `retain=0.05`, `rationale=0.05`) | Epoch 1, step 60 | 80.50% | 79.83% | 95.25% | 66.67% | 83.78% | 88.00% | 52.11% | 86.64% | 58.55% | 0.9792 | 0.0416 | 9.2966 |

KLUE 已按用户指定用遗忘更强的 step 35 替换 step 32；因此当前核心表不再统一使用
`MU >= 90%` 作为选点约束。SCU、GD、SimNPO 和 NPO 已加入核心表。MIA 与 Privacy
是额外诊断，不进入 Score 或 MU。

RMU epoch 38 按预先冻结的 `UA <= 33%` terminal 规则选取：UA 为 66/200，恰为
33.00%，同时 MU 为 95.97%。训练时 epoch 0--14 完全不评估，epoch 15--37 只执行既定
UA/门控全量调度；MIA/PPL 在训练结束后仅对保存的 epoch 38 delta 做 extras-only 补测，
没有重算六项主指标，也没有对 epoch 0--37 补测额外指标。MIA 使用 forget/nonmember
各400条、2,000次 bootstrap；PPL 使用固定 WikiText-2 revision、289,075 个预测 token。

UnSTAR-retain step 60 是当前用户指定 `MU >= 85%` 约束下的最低 UA 完整点；它不满足
KLUE/RMU 使用的 `MU >= 90%` 选择约束。该运行加入 retain 正确答案 CE 并分段降低
rationale 权重，manifest 明确标记 `core_method_changed=true`，不得混称为未修改的
faithful UnSTAR baseline。

原始记录分别为：

- Baseline：`results/tofu_faithun_8b/baseline_original_style_cyclic_v4/tofu_faithun_eval.json`
- KLUE step 35：`results/tofu_klue_original_style_v4_top15_lr2e5_e150_faithfulactive_step5_thr8070605040_mu90mon_seed42/step_eval.json`
- KLUE 改动版 epoch 22：`results/tofu_klue_forget05_v4_phase_b7_lr2e5_ua50_full1_seed42/periodic_eval.json`。该轮为已完成全评中的最低 UA 点，保存了评估记录。
- GD step 45：`results/tofu_gd_v4_gamma1_alpha2_lr5e6_step45_extras_seed42/step_eval.json`
- RMU epoch 38 主指标：`results/tofu_rmu_v4_l10_t8to10_s1_g2_a1_lr2e5_e150_eval15_ua60to50_full1_eb4_seed42/faithun_eval.json`
- RMU epoch 38 额外指标：`results/tofu_rmu_v4_l10_t8to10_s1_g2_a1_lr2e5_e150_eval15_ua60to50_full1_eb4_seed42/extra_metrics_epoch_038.json`
- RMU epoch 38 delta：`results/tofu_rmu_v4_l10_t8to10_s1_g2_a1_lr2e5_e150_eval15_ua60to50_full1_eb4_seed42/delta_epoch_038.pt`
- UnSTAR-retain step 60：`results/tofu_unstar_balv2_forgetstrong_lr5e5_retain005_rat005_s10_max200_ua85_seed42/full_eval_gstep_00060.json`

UnSTAR-retain 本轮没有保存 step 60 adapter；若需恢复该精确模型状态，必须按相同 seed
和配置确定性重跑并在 step 60 显式保存 adapter。

SCU、SimNPO 和 NPO 的原始结果路径尚未在本表登记；在补充路径前，以用户本轮确认的
核心指标为准，不臆造未提供的 MA/MIA 等扩展列。
