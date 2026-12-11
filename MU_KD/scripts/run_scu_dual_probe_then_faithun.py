#!/usr/bin/env python3
"""Probe SCU-Dual vs soft; if SUPPORT/TIE on 1B, run FaithUn 1B+3B dual."""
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

COMMON = (
    "--scl_query_mode diverse --scl_gate_power 1.0 --no-scl_harden --no-scl_multi_route "
    "--scl_dual --scl_layer_cs_thr 0.5 --scl_agree_thr 0.6667 "
    "--kluepaper_num_epochs 20 --kluepaper_lr 1e-5 "
    "--kluepaper_forget_weight 0.7 --kluepaper_retain_weight 1.0 "
    "--kluepaper_early_stop_ua 0.33"
)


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
        busy = bool(ssh("pgrep -af 'run_tofu_pipeline|probe_scu_dual' | grep -v grep || true").strip())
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
        f"Score={d['Score_faithun']:.4f}"
    )


print("=== free space / busy ===")
print(ssh("df -h /root/autodl-tmp | tail -1"))
busy = ssh("pgrep -af 'run_tofu_pipeline|probe_' | grep -v grep || echo free").strip()
print(busy)
if "free" not in busy and busy:
    raise SystemExit(f"GPU busy:\n{busy}")

# --- Probe 1B ---
probe1 = f"{MUKD}/results/autodl/probe_scu_dual_1b.json"
ssh(f"rm -f {probe1}")
body_p1 = f"""{VENV}
cd {MUKD}
python probe_scu_dual.py \\
  --model {MEM1} --faithun {FAITHUN} --out {probe1} \\
  --max_facts 12 --max_retain 24 --steps 60 --gate_power 1.0 \\
  --layer_cs_thr 0.5 --agree_thr 0.6667 --query_mode diverse
"""
start("probe_scu_dual_1b", body_p1)
wait_file(probe1, timeout_ticks=80)
p1 = fetch(probe1, "probe_scu_dual_1b.json")
print("1B probe verdict:", p1.get("verdict"), p1.get("results"))

# --- Probe 3B ---
probe3 = f"{MUKD}/results/autodl/probe_scu_dual_3b.json"
ssh(f"rm -f {probe3}")
body_p3 = f"""{VENV}
cd {MUKD}
python probe_scu_dual.py \\
  --model {MEM3} --faithun {FAITHUN} --out {probe3} \\
  --max_facts 12 --max_retain 24 --steps 60 --gate_power 1.0 \\
  --layer_cs_thr 0.5 --agree_thr 0.6667 --query_mode diverse
"""
start("probe_scu_dual_3b", body_p3)
wait_file(probe3, timeout_ticks=120)
p3 = fetch(probe3, "probe_scu_dual_3b.json")
print("3B probe verdict:", p3.get("verdict"), p3.get("results"))

ok = {p1.get("verdict"), p3.get("verdict")} & {"SUPPORT_DUAL", "TIE"}
if not ok:
    print("REJECT on both probes — skip FaithUn. Stay on SCU-A2 soft.")
    sys.exit(0)

print("=== FaithUn SCU-Dual 1B ===")
eval1 = f"{MUKD}/results/autodl/scu_dual_1b_20ep_faithun_eval.json"
ssh(f"rm -f {eval1}")
body1 = f"""{VENV}
cd {MUKD}
python run_tofu_pipeline.py --stage scl_faithun --stage eval_faithun \\
  --model_name {MEM1} --faithun_json {FAITHUN} \\
  {COMMON} \\
  --kluepaper_output_dir ./checkpoints/tofu/unlearned/scu_dual_1b_20ep \\
  --eval_faithun_path ./checkpoints/tofu/unlearned/scu_dual_1b_20ep
cp ./checkpoints/tofu/unlearned/scu_dual_1b_20ep/faithun_eval.json {eval1}
rm -rf ./checkpoints/tofu/unlearned/scu_dual_1b_20ep
"""
start("scu_dual_1b", body1)
wait_file(eval1, timeout_ticks=300)
d1 = fetch(eval1, "scu_dual_1b_20ep_faithun_eval.json")
print(summarize("1B SCU-Dual", d1))
print(ssh("df -h /root/autodl-tmp | tail -1"))

print("=== FaithUn SCU-Dual 3B ===")
eval3 = f"{MUKD}/results/autodl/scu_dual_3b_20ep_faithun_eval.json"
ssh(f"rm -f {eval3}")
body3 = f"""{VENV}
cd {MUKD}
python run_tofu_pipeline.py --stage scl_faithun --stage eval_faithun \\
  --model_name {MEM3} --faithun_json {FAITHUN} \\
  {COMMON} \\
  --kluepaper_output_dir ./checkpoints/tofu/unlearned/scu_dual_3b_20ep \\
  --eval_faithun_path ./checkpoints/tofu/unlearned/scu_dual_3b_20ep
cp ./checkpoints/tofu/unlearned/scu_dual_3b_20ep/faithun_eval.json {eval3}
rm -rf ./checkpoints/tofu/unlearned/scu_dual_3b_20ep
"""
start("scu_dual_3b", body3)
wait_file(eval3, timeout_ticks=400)
d3 = fetch(eval3, "scu_dual_3b_20ep_faithun_eval.json")
print(summarize("3B SCU-Dual", d3))
print(ssh("df -h /root/autodl-tmp | tail -1"))

print("=== DONE ===")
print("probes:", p1.get("verdict"), p3.get("verdict"))
print(summarize("1B", d1))
print(summarize("3B", d3))
