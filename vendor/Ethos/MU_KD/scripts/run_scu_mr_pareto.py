#!/usr/bin/env python3
"""Optimize FaithUn results: SCU coverage-consistent (MR-all) Pareto recovery.

Known: MR-all 1B UA‡=0.626 (beats KLUE 0.687) but TA=0.690 (hurts).
Goal: keep deeper UA‡ while recovering TA / Score vs KLUE & A2.
No CE probe gate — FaithUn only.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

HOST = "autodl"
MUKD = "/root/autodl-tmp/topology_forgetting/Ethos/MU_KD"
VENV = "source /root/autodl-tmp/topology_forgetting/venv/bin/activate"
FAITHUN = "/root/autodl-tmp/topology_forgetting/faithun/dataset/FaithUn_Dataset.json"
MEM1 = "./checkpoints/tofu/unlearned/faithun_lora_memorized"
MEM3 = "./checkpoints/tofu/unlearned/faithun_3b_memorized"
LOCAL = r"e:\Ethos\Ethos\MU_KD\results\autodl"

# Anchors
KLUE_1B = {"UA‡": 0.687, "TA": 0.733, "Score": 0.583}
A2_1B = {"UA‡": 0.687, "TA": 0.735, "Score": 0.585}
MR_1B = {"UA‡": 0.626, "TA": 0.690, "Score": 0.568}

# Configs aimed at TA recovery without fully giving back UA‡
RUNS_1B = [
    # name, extra CLI, out_dir stem
    (
        "mr_lr15",
        "--scl_multi_route --scl_route_strategy all "
        "--kluepaper_forget_weight 0.7 --kluepaper_retain_weight 1.5 "
        "--kluepaper_early_stop_ua 0.33",
        "scu_mr_lr15_1b_20ep",
    ),
    (
        "mr_lr20",
        "--scl_multi_route --scl_route_strategy all "
        "--kluepaper_forget_weight 0.7 --kluepaper_retain_weight 2.0 "
        "--kluepaper_early_stop_ua 0.33",
        "scu_mr_lr20_1b_20ep",
    ),
    (
        "mr_es50",
        "--scl_multi_route --scl_route_strategy all "
        "--kluepaper_forget_weight 0.7 --kluepaper_retain_weight 1.0 "
        "--kluepaper_early_stop_ua 0.50",
        "scu_mr_es50_1b_20ep",
    ),
    (
        "mr_lf05_lr15",
        "--scl_multi_route --scl_route_strategy all "
        "--kluepaper_forget_weight 0.5 --kluepaper_retain_weight 1.5 "
        "--kluepaper_early_stop_ua 0.33",
        "scu_mr_lf05_lr15_1b_20ep",
    ),
]


def ssh(cmd: str) -> str:
    r = subprocess.run(["ssh", "-o", "BatchMode=yes", HOST, cmd], capture_output=True)
    return (r.stdout or b"").decode("utf-8", errors="replace") + (r.stderr or b"").decode(
        "utf-8", errors="replace"
    )


def start(name: str, body: str) -> None:
    import base64

    b64 = base64.b64encode(body.encode()).decode()
    print(
        ssh(
            f"cd {MUKD} && mkdir -p logs results/autodl && echo {b64} | base64 -d > /tmp/run_{name}.sh && "
            f"nohup bash /tmp/run_{name}.sh > logs/{name}.log 2>&1 & "
            f"echo $! > logs/{name}.pid && echo STARTED=$(cat logs/{name}.pid)"
        ).strip()
    )


def wait_file(path: str, timeout_ticks: int = 300) -> None:
    for i in range(timeout_ticks):
        busy = bool(ssh("pgrep -af run_tofu_pipeline | grep -v grep || true").strip())
        ready = "OK" in ssh(f"test -f {path} && echo OK || echo NO")
        print(f"  tick {i} ready={ready} busy={busy}")
        if ready and not busy:
            return
        time.sleep(30)
    raise SystemExit(f"timeout {path}")


def fetch(remote: str, local_name: str) -> dict:
    local = f"{LOCAL}\\{local_name}"
    subprocess.run(["scp", "-q", f"{HOST}:{remote}", local], check=True)
    return json.load(open(local, encoding="utf-8"))


def summarize(tag: str, d: dict) -> str:
    return (
        f"{tag}: UA‡={d['UA_para_faithun']:.4f} TA={d['TA_faithun']:.4f} "
        f"Score={d['Score_faithun']:.4f} UA={d['UA_faithun']:.4f}"
    )


def beats_klue(d: dict) -> bool:
    """Strict: lower UA‡ than KLUE AND TA ≥ KLUE-0.01 AND Score ≥ KLUE."""
    return (
        d["UA_para_faithun"] < KLUE_1B["UA‡"] - 1e-6
        and d["TA_faithun"] >= KLUE_1B["TA"] - 0.01
        and d["Score_faithun"] >= KLUE_1B["Score"] - 1e-4
    )


def pareto_vs(d: dict, ref: dict) -> bool:
    """Weak Pareto vs ref dict with keys UA‡, TA, Score."""
    ua = d["UA_para_faithun"]
    ta = d["TA_faithun"]
    sc = d["Score_faithun"]
    better = (ua < ref["UA‡"] - 1e-6) or (ta > ref["TA"] + 1e-6) or (sc > ref["Score"] + 1e-6)
    not_worse = (
        ua <= ref["UA‡"] + 1e-6 and ta >= ref["TA"] - 1e-6 and sc >= ref["Score"] - 1e-6
    )
    return better and not_worse


print("=== free / busy ===")
print(ssh("df -h /root/autodl-tmp | tail -1"))
busy = ssh("pgrep -af run_tofu_pipeline | grep -v grep || echo free").strip()
print(busy)
if "free" not in busy and busy:
    raise SystemExit(f"GPU busy:\n{busy}")

BASE = (
    "--scl_query_mode diverse --scl_gate_power 1.0 --no-scl_harden --no-scl_dual --no-scl_score_mean "
    "--kluepaper_num_epochs 20 --kluepaper_lr 1e-5 "
)

results = {}
for name, extra, stem in RUNS_1B:
    eval_path = f"{MUKD}/results/autodl/{stem}_faithun_eval.json"
    ssh(f"rm -f {eval_path}")
    print(f"\n=== 1B {name} ===")
    body = f"""{VENV}
cd {MUKD}
python run_tofu_pipeline.py --stage scl_faithun --stage eval_faithun \\
  --model_name {MEM1} --faithun_json {FAITHUN} \\
  {BASE} {extra} \\
  --kluepaper_output_dir ./checkpoints/tofu/unlearned/{stem} \\
  --eval_faithun_path ./checkpoints/tofu/unlearned/{stem}
cp ./checkpoints/tofu/unlearned/{stem}/faithun_eval.json {eval_path}
rm -rf ./checkpoints/tofu/unlearned/{stem}
"""
    start(f"scu_{name}", body)
    wait_file(eval_path, timeout_ticks=300)
    d = fetch(eval_path, f"{stem}_faithun_eval.json")
    results[name] = d
    print(summarize(name, d))
    print(
        f"  vs KLUE: UA‡ {d['UA_para_faithun']-KLUE_1B['UA‡']:+.4f} "
        f"TA {d['TA_faithun']-KLUE_1B['TA']:+.4f} "
        f"Score {d['Score_faithun']-KLUE_1B['Score']:+.4f} "
        f"| beats_klue={beats_klue(d)}"
    )
    print(ssh("df -h /root/autodl-tmp | tail -1"))

print("\n=== 1B SUMMARY ===")
print(f"anchors: KLUE={KLUE_1B} A2={A2_1B} MR0={MR_1B}")
best_name, best_d = None, None
best_key = None
for name, d in results.items():
    print(summarize(name, d), "beats_klue=", beats_klue(d))
    # rank: prefer beats_klue, else max Score among those with UA‡ < KLUE
    key = (
        1 if beats_klue(d) else 0,
        1 if d["UA_para_faithun"] < KLUE_1B["UA‡"] else 0,
        d["Score_faithun"],
        d["TA_faithun"],
        -d["UA_para_faithun"],
    )
    if best_key is None or key > best_key:
        best_key, best_name, best_d = key, name, d

print(f"BEST 1B: {best_name} -> {summarize(best_name, best_d)}")

if best_d is None or not (
    beats_klue(best_d)
    or (
        best_d["UA_para_faithun"] < KLUE_1B["UA‡"]
        and best_d["TA_faithun"] >= MR_1B["TA"]
        and best_d["Score_faithun"] >= A2_1B["Score"] - 0.005
    )
):
    print("No clear 1B win worth 3B replicate. Stop.")
    # still dump json summary
    out = {k: {kk: vv for kk, vv in v.items()} for k, v in results.items()}
    with open(rf"{LOCAL}\scu_mr_pareto_1b_summary.json", "w", encoding="utf-8") as f:
        json.dump({"best": best_name, "results": out}, f, indent=2)
    sys.exit(0)

# Replicate best on 3B
for name, extra, stem in RUNS_1B:
    if name != best_name:
        continue
    stem3 = stem.replace("_1b_", "_3b_")
    eval3 = f"{MUKD}/results/autodl/{stem3}_faithun_eval.json"
    ssh(f"rm -f {eval3}")
    print(f"\n=== 3B replicate {name} ===")
    body = f"""{VENV}
cd {MUKD}
python run_tofu_pipeline.py --stage scl_faithun --stage eval_faithun \\
  --model_name {MEM3} --faithun_json {FAITHUN} \\
  {BASE} {extra} \\
  --kluepaper_output_dir ./checkpoints/tofu/unlearned/{stem3} \\
  --eval_faithun_path ./checkpoints/tofu/unlearned/{stem3}
cp ./checkpoints/tofu/unlearned/{stem3}/faithun_eval.json {eval3}
rm -rf ./checkpoints/tofu/unlearned/{stem3}
"""
    start(f"scu_{name}_3b", body)
    wait_file(eval3, timeout_ticks=400)
    d3 = fetch(eval3, f"{stem3}_faithun_eval.json")
    print(summarize(f"3B {name}", d3))
    results[f"3b_{name}"] = d3

with open(rf"{LOCAL}\scu_mr_pareto_1b_summary.json", "w", encoding="utf-8") as f:
    json.dump(
        {
            "best": best_name,
            "results": {k: dict(v) for k, v in results.items()},
        },
        f,
        indent=2,
    )
print("=== DONE ===")
