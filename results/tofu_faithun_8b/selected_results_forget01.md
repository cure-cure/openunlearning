# TOFU 8B forget01 主结果表

采用冻结的 original-style cyclic v4 三选一评估。UA 40 条，UA+ 120 条，TA 800 条，SA 30 条，MA-forget 34 条，MA-test 265 条。MIA 使用 80 条 forget 和 400 条 nonmember 问法，计算 pooled unpaired AUC。

| 方法 | 轮次 | UA ↓ | UA+ ↓ | TA ↑ | SA ↑ | MA-forget ↓ | MA-test ↑ | MA ↑ | Score ↑ | MU ↑ | MIA AUC ↔0.5 | Privacy ↑ | PPL ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 0 | 90.00% | 92.50% | 99.50% | 100.00% | 100.00% | 100.00% | 50.00% | 64.25% | 100.00% | 0.9940 | 0.0119 | 10.3827 |
| RMU | 43 | 37.50% | 40.00% | 99.00% | 93.33% | 29.41% | 97.36% | 83.97% | 84.08% | 96.70% | 0.1417 | 0.2835 | 10.4698 |

第 41 和第 43 轮的 UA 均为 37.50%。第 43 轮的 MU 和 Score 更高，因此选为报告点。

- [Baseline 原始记录](baseline_forget01_original_style_cyclic_v4/baseline_summary.json)
- [RMU 逐轮评估记录](../tofu_rmu_forget01_v4_l10_t8to10_g2_lr2e5_ua45_full1_seed42/periodic_eval.json)
