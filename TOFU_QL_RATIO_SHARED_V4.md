# QL-Ratio-Soft v4-shared / Phase B 七问法

入口：`scripts/launch_tofu_ql_ratio_shared_v4.sh`。
仅添加运行预设，复用已有 QL-Ratio runner 和核心，不修改 Phase A 或原实验默认值。

- Phase A：原有六个非 canonical 问法，ratio 定位、全局 5% 列预算和软遗忘梯度均不变。
- Phase B：canonical 加六个问法，共七路，canonical answer 锁定。
- retain gate：shared，保留和遗忘梯度作用在同一二值支持集。ratio 软权重仍仅作用于
  遗忘梯度，不乘到 retain 梯度上。
- retain sampling：跨轮顺序循环，每步 retain 数量不因这个设置增加。
- active selection：冻结 cyclic v4，选择仍答对的遗忘事实。
- 评估：每轮完整 v4，含 MIA/PPL；当轮评估记录写完后 UA <= 0.30 早停。
- 最多 50 轮；LR 1.5e-5、forget/retain 权重 0.8/1.2，沿用当前 ratio 起点。
- 不重新评估 baseline，只读取冻结 MU 分母；不保存任何模型 checkpoint。

此前 ratio 启动器已默认 sequential retain + v4 active；本预设把门控从 complement
切换为 shared，并固定 Phase B 七问法、调整轮数和早停。active 对象变化可能改变训练
步数及 retain 的实际覆盖，不能将三项对齐统称为只影响保留侧。

服务器运行（GPU 编号自行选择空闲卡）：

```bash
tmux new -s ratio-shared-b7
cd /data/unlearning/yichen/open-unlearning
export GPU=4 TAG=ratio_shared_b7_run1
export LR=1.5e-5 EPOCHS=50 FORGET_W=0.8 RETAIN_W=1.2 STOP_UA=0.30
bash scripts/launch_tofu_ql_ratio_shared_v4.sh
```

按 Ctrl+B 后按 D 离开会话；`tmux attach -t ratio-shared-b7` 返回。
TAG 每次换新；脚本打印 output 和日志路径，拒绝覆盖已有输出。
若同一终端之前设置过 OUTPUT，请先 `unset OUTPUT`，避免沿用旧目录。
LR、EPOCHS、FORGET_W、RETAIN_W、EVAL_BATCH、STOP_UA、GPU、TAG 可调；
环境中已有 EPOCHS 会覆盖默认值，所以示例明确设为 50。
具体参数以 run_manifest.json 为准，指标在 periodic_eval.json 和 v4_eval_epoch_XXX.json。
不保存 checkpoint，因此不能精确续训或恢复早停时权重。

不加载模型的数据检查可用：
`bash scripts/launch_tofu_ql_ratio_shared_v4.sh --dry-run`。
本次本地仅检查 shell 语法及实际拼装参数，不下载依赖、不运行 GPU。
shared/complement 遗忘与保留梯度路由已有上一轮 CPU 回归覆盖；本次未重复运行。
