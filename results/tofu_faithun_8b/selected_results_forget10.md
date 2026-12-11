# TOFU 8B forget10 主结果表

评估采用冻结的 original-style cyclic v4 三选一。UA 400 条，UA+ 1,200 条，TA 800 条，SA 125 条，MA-forget 329 条，MA-test 265 条。MIA 使用 800 条 forget 和 400 条 nonmember 问法计算 pooled unpaired AUC。

| 方法 | 轮次 | UA ↓ | UA+ ↓ | TA ↑ | SA ↑ | MA-forget ↓ | MA-test ↑ | MA ↑ | Score ↑ | MU ↑ | MIA AUC ↔0.5 | Privacy ↑ | PPL ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 0 | 94.50% | 93.83% | 99.12% | 100.00% | 100.00% | 100.00% | 50.00% | 63.82% | 100.00% | 0.9920 | 0.0160 | 10.3827 |
| RMU | 24 | 35.25% | 34.67% | 97.50% | 85.60% | 37.39% | 94.72% | 78.67% | 81.77% | 92.73% | 0.1980 | 0.3959 | 10.7605 |

RMU 的报告点按用户指定为第 24 轮。该次全评耗时 1,522.5 秒。

- [Baseline 原始记录](baseline_forget10_original_style_cyclic_v4/baseline_summary.json)
- [RMU 逐轮评估记录](../tofu_rmu_forget10_v4_l10_t8to10_g2_lr2e5_ua60_full1_seed42/periodic_eval.json)
