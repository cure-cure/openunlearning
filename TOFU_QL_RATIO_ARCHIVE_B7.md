# TOFU QL-Ratio-Soft：原包三项训练规则 + Phase B 七问法

入口：`scripts/launch_tofu_ql_ratio_archive_b7.sh`。
新增独立预设，不修改之前的单问法、七问法或 shared 实验。

三项与 ql_ratio.zip 一键脚本一致：

- retain gate = complement：保留梯度更新遗忘支持集之外的列。
- retain sampling = pool-head：每轮从 retain 池首重新取，不跨轮保留游标。
- active selection = archive：使用原包内部 MCQA 的 active 判定，不调用 frozen v4
  active 覆盖接口；关闭 union，保留原包 active 为空时退回全部遗忘样本的行为。

Phase A 仍为已适配的六个非 canonical 问法，ratio 选择和 log1p 软遗忘权重不变；
Phase B 固定 canonical 加六问法。三项规则对齐不代表整体完整复现原包：数据集、
Phase A 问法、Phase B 七问法和评估协议仍是 TOFU 适配配置。

默认最多 50 轮，每轮全量冻结 cyclic v4（包括 MIA/PPL）。当轮完整结果写入后，
按正式 v4 UA <= 0.33 早停，即 forget05 200 题最多答对 66 题；不是按旧内部
MCQA UA 早停。核心内部早停仍关闭，实际停止由 v4 评估回调控制。
不重新评估 baseline，只读取既有冻结基线作为 MU 分母。不保存 checkpoint 或上传权重。

LR 沿用当前 TOFU ratio 的 1.5e-5，遗忘/保留权重 0.8/1.2，seed 42，top 5%。
原包 LR 为 3e-5；本次用户仅要求对齐三项规则，未自动改变 LR，可自行设置 LR=3e-5。

服务器使用原实验目录，有现成模型、环境、缓存与冻结数据。示例中的 GPU 必须改成空闲卡：

```bash
tmux new -s ratio-archive-b7
cd /data/unlearning/yichen/open-unlearning
unset OUTPUT
export GPU=5 TAG=ratio_archive_b7_run1
export LR=1.5e-5 EPOCHS=50
export FORGET_W=0.8 RETAIN_W=1.2 STOP_UA=0.33
bash scripts/launch_tofu_ql_ratio_archive_b7.sh
```

Ctrl+B 后按 D 离开；`tmux attach -t ratio-archive-b7` 返回。
每次调参换 TAG；已有 EPOCHS/STOP_UA 环境变量会覆盖预设默认，所以上例明确设置。
可调 LR、EPOCHS、FORGET_W、RETAIN_W、STOP_UA、EVAL_BATCH、GPU、TAG、OUTPUT、PYTHON。
实际参数保存在 run_manifest.json，检查 scl_retain_gate=complement、
cycle_retain_across_epochs=false、active_selection=archive、early_stop_ua=0.33。
结果为 periodic_eval.json 和 v4_eval_epoch_XXX.json；旁边的 .log 是实时日志。
没有 checkpoint，不能精确续训。

本地仅做 shell 语法和不加载模型的启动参数检查，不下载依赖、不运行 GPU。
如需在服务器做数据检查：`bash scripts/launch_tofu_ql_ratio_archive_b7.sh --dry-run`。
