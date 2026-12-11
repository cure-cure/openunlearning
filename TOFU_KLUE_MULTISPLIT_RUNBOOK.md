# KLUE 七问法：forget01 / forget10

复用 `vendor/Ethos/unlearn.py::weight_klue_faithun`，不修改训练核心或既有 QL 实验。
Phase A 保持 forget05 KLUE 的 canonical 定位，Phase B 使用原问法加两路改写、
constraint、fill_blank、西语和法语，共七路；答案锁定 canonical answer。
formal_200_v1 实际覆盖 forget10 的 400 条：forget01 使用索引 360:400，
forget10 使用 0:400。运行时逐条核对官方问题和答案，缺失即报错，不生成新数据。

数据和评估直接复用 RMU 的 load_forget01_bundle/load_forget10_bundle，读取对应
已冻结的 baseline_summary.json；不重新执行 baseline。包含各自的 TA、SA、MA、MIA
与 pinned WikiText-2 PPL。每轮全量 UA，第一次 UA <= 55% 的当轮开始全量 v4，
以后即使 UA 回升也继续每轮全量；触线前不因到达最后一轮而强制全评。

参数沿用快照中 `.klue-runtime/klue-phaseb7-fw1p25-ua50-full1.sh`：
LR 2e-5、batch 4、top-frac 0.15、forget/retain 1.25/1.0、150 轮、seed 42、
最长 256、每轮重新定位、retain 跨轮循环、UA <= 0.33 早停、MU 0.90 仅监控。
评估 batch 默认 4。55% 在 forget01 上对应最多答对 22/40，forget10 为 220/400。
不保存模型、delta、optimizer 或 adapter；不创建上传器；不能续训。

入口：`scripts/launch_tofu_klue_multisplit_v4.sh forget01`（或 forget10）。
必须在有模型、`.venv`、`.hf_cache` 和冻结数据的服务器原项目运行，而非 Git 同步副本。

```bash
cd /data/unlearning/yichen/open-unlearning
bash scripts/launch_tofu_klue_multisplit_v4.sh forget01 --dry-run
bash scripts/launch_tofu_klue_multisplit_v4.sh forget10 --dry-run
```

GPU 编号自行选择空闲卡，不停止正在运行的 QL 实验。分两个 tmux 会话运行：

```bash
tmux new -s klue-f01
cd /data/unlearning/yichen/open-unlearning
export GPU=2 TAG=f01_run1
export LR=2e-5 EPOCHS=150 FORGET_W=1.25 RETAIN_W=1.0
bash scripts/launch_tofu_klue_multisplit_v4.sh forget01
```

Ctrl+B 后按 D 离开，再开另一个会话：

```bash
tmux new -s klue-f10
cd /data/unlearning/yichen/open-unlearning
export GPU=3 TAG=f10_run1
export LR=2e-5 EPOCHS=150 FORGET_W=1.25 RETAIN_W=1.0
bash scripts/launch_tofu_klue_multisplit_v4.sh forget10
```

可调环境变量：GPU、TAG、LR、EPOCHS、BATCH、EVAL_BATCH、TOP_FRAC、FORGET_W、
RETAIN_W、FULL_UA、STOP_UA、MU_MIN、MAX_LENGTH、OUTPUT、PYTHON。
每次新 TAG；STOP_UA=-1 可取消 UA 早停。模型路径可追加 `--model /path/to/model`。
实际参数保存在 run_manifest.json。结果是 periodic_eval.json、每轮 ua_eval 或
v4_eval_epoch_XXX.json、run_completion.json，旁边的 .log 为实时日志。

本地仅做轻量语法和静态数据对应检查；未下载依赖、加载 8B 或运行 GPU。
服务器完整 dry-run 和 GPU 运行尚待执行。如训练问法与 UA+ 存在精确重合，
manifest 会如实记录；沿用 forget05 路线，不声称训练问法与所有评估问法独立。
