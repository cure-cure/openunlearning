# CLUE-PO / TOFU forget05 / Phase B 七问法

本版替代旧 CLUE-GA 入口。代码修复不代表8B实验效果已验证。

## 实验协议

- 定位只使用 canonical forget05 200 QA / retain 3000 QA，四次拟合默认各2000步。
- read gate绑定edge_lr=0.01；write gate绑定node_lr=1.0；对偶参数分别绑定reg_edge_lr/reg_node_lr。
- 第一轮仅forget节点PO；后续仅conflict节点PO+retain FT。两个更新阶段都固定七问法。
- PO依据官方 configs/unlearn/Tofu/PO+WAGLE.json 对CL+FT的分派及 src/unlearn/CL.py 的替代回答正向交叉熵；不是GA/NPO/成对DPO。
- 官方Tofu.py引用的拒答CSV不在源码快照。本适配显式固定目标 I don't know.，七种问法含西语/法语均用此目标；原答案不进入PO输入或标签。
- 七问法在参数更新时使用；定位前的数据预检只验证它们可编码，不送入circuit fitting。
- 每个fact内按目标token平均，累积8 facts；200 facts每轮25次更新。retain随机抽canonical QA。
- 从第一轮完整v4评估，包括MIA/WikiText2 PPL；取消FULL_UA延迟开关。
- train.po_loss为训练时fact平均PO CE；train.retain_nll为未乘权重的采样retain NLL，第一轮null。
- loss_monitor.forget_original_nll：轮末无梯度测200 facts全部七问法的原答案NLL。
- loss_monitor.retain_nll：轮末无梯度测固定seed42抽取的200条retain训练样本，首轮也测。样本索引记录在manifest。
- 拒绝旧定位版本、零节点剪枝、空forget/conflict掩码，以及conflict覆盖>=95%可编辑参数。95%是诊断阈值，不是论文要求；通过不代表定位质量已验证。
- 沿用Llama-3.1模板、答案token标签、Q/K/V行及O列切片、FP32 CPU AdamW。掩码外参数不发生weight decay。
- 不保存完整模型或训练checkpoint；没有新增断点恢复。定位失败保留诊断文件，重跑须换目录；合格的新定位可复用于后续训练。
- 论文主实验无TOFU，应标注 CLUE-PO（TOFU / Phase B多问法适配）。
- 来源 https://arxiv.org/html/2509.20977v1 ，固定上游版本见 vendor/CLUE/UPSTREAM.json。

## AutoDL 上传

    cd /root/autodl-tmp/open-unlearning/server-sync-tofu-8b
    git switch tofu-clue-v4
    git add scripts/tofu_clue_common.py scripts/localize_tofu_clue.py scripts/run_tofu_clue_v4.py scripts/launch_tofu_clue_v4.sh tests/test_tofu_clue.py TOFU_CLUE_RUNBOOK.md
    git commit -m "Fix CLUE gate binding and implement seven-view PO with full evaluation"
    git push origin tofu-clue-v4

使用既有终端认证，不把token写入文件。只提交上述文件，不上传模型或数据。

## 服务器接收和预检

    cd /data/unlearning/yichen/open-unlearning
    git -C openunlearning fetch origin tofu-clue-v4
    set -o pipefail
    git -C openunlearning archive origin/tofu-clue-v4 scripts/tofu_clue_common.py scripts/localize_tofu_clue.py scripts/run_tofu_clue_v4.py scripts/launch_tofu_clue_v4.sh tests/test_tofu_clue.py TOFU_CLUE_RUNBOOK.md | tar -x
    export PHASE_B=seven FIRST_STAGE_MASK=paper
    bash scripts/launch_tofu_clue_v4.sh preflight

preflight读取现有数据/tokenizer，不加载8B权重。沿用服务器.venv，不升级依赖。

## 启动正式实验

    tmux new -s clue-po-f05
    cd /data/unlearning/yichen/open-unlearning
    export GPU=0 TAG=clue_po_f05_b7_v2
    export LOCALIZATION="$PWD/results/tofu_clue_localization_$TAG"
    export OUTPUT="$PWD/results/tofu_clue_po_forget05_v4_b7_$TAG"
    export PHASE_B=seven FIRST_STAGE_MASK=paper
    export LR=1e-5 EPOCHS=6 RETAIN_W=1 ACCUM=8
    export OPTIMIZER_DEVICE=cpu EVAL_BATCH=1 STOP_UA=-1
    export LOC_STEPS=2000 LOC_WARMUP=200 MAX_LENGTH=384
    export EDGE_LR=0.01 NODE_LR=1 REG_EDGE_LR=0.01 REG_NODE_LR=1
    export EDGE_SPARSITY=0.97 NODE_SPARSITY=0.72 ACTIVATION_OFFLOAD=1
    bash scripts/launch_tofu_clue_v4.sh all

GPU换成空闲卡；定位必须用新目录，不能复用旧2583 conflict结果。6轮为1+5阶段；若需要100轮，显式EPOCHS=100（不是论文轮数）。LR=1e-5是论文主实验起始配置，不是TOFU已验证最优值。

定位耗时仍为8000步同量级；首轮完整评估和NLL监测增加训练阶段耗时。短步数试跑只作诊断，不冒充正式定位。

仅重跑训练时保持LOCALIZATION指向成功的新定位，修改TAG及OUTPUT，再运行：

    bash scripts/launch_tofu_clue_v4.sh train

## 结果

    tail -n 30 "$LOCALIZATION.log"
    tail -n 30 "$OUTPUT.log"

从v4_eval_epoch_001.json开始每轮有完整summary、train.po_loss及loss_monitor两项NLL。第二轮train.stage应为PO+FT。run_manifest.json包含七问法审计、固定PO目标、掩码覆盖和监测索引。定位成功标志localization_manifest.json；训练完成标志run_completion.json。
