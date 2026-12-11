#!/usr/bin/env python3
"""SCL multi-route: probe then (if SUPPORT) FaithUn 1B→3B."""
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
UNL = f"{MUKD}/checkpoints/tofu/unlearned"
LOCAL = r"e:\Ethos\Ethos\MU_KD\results\autodl"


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


def wait_file(path: str, timeout_ticks: int = 120) -> None:
    for i in range(timeout_ticks):
        busy = bool(ssh("pgrep -af 'run_tofu_pipeline|probe_scl' | grep -v grep || true").strip())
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


COMMON = (
    "--scl_query_mode diverse --scl_gate_power 1.0 --no-scl_harden --scl_multi_route "
    "--scl_route_strategy all "
    "--kluepaper_num_epochs 20 --kluepaper_lr 1e-5 "
    "--kluepaper_forget_weight 0.7 --kluepaper_retain_weight 1.0 "
    "--kluepaper_early_stop_ua 0.33"
)

print("=== free space ===")
print(ssh("df -h /root/autodl-tmp | tail -1"))

# Probe already SUPPORT_MR for strategy=all; skip re-probe if JSON present
probe_out = f"{MUKD}/results/autodl/probe_scl_multiroute.json"
if "OK" in ssh(f"test -f {probe_out} && echo OK || echo NO"):
    probe = fetch(probe_out, "probe_scl_multiroute.json")
    print(f"reuse probe: {probe.get('verdict')} best={probe.get('best_mr')}")
    if probe.get("verdict") not in ("SUPPORT_MR", "WEAK_SUPPORT_MR"):
        print("Probe REJECT — skip FaithUn.")
        sys.exit(0)
else:
    print("=== probe SCL multi-route ===")
    ssh(f"rm -f {probe_out}")
    body_p = f"""{VENV}
cd {MUKD}
python probe_scl_multiroute.py \\
  --model {MEM1} --faithun {FAITHUN} \\
  --out {probe_out} --query_mode diverse --gate_power 1.0 \\
  --max_facts 16 --steps 80
"""
    start("probe_scl_mr", body_p)
    wait_file(probe_out, timeout_ticks=90)
    probe = fetch(probe_out, "probe_scl_multiroute.json")
    print(f"VERDICT: {probe['verdict']} — {probe['message']}")
    print(json.dumps(probe.get("results", {}), indent=2))
    if probe["verdict"] not in ("SUPPORT_MR", "WEAK_SUPPORT_MR"):
        print("Probe REJECT — skip FaithUn.")
        sys.exit(0)

print("=== 1B SCL-MR (strategy=all) ===")
ssh(f"rm -f {MUKD}/results/autodl/scl_mr_1b_20ep_faithun_eval.json")
body1 = f"""{VENV}
cd {MUKD}
python run_tofu_pipeline.py --stage scl_faithun --stage eval_faithun \\
  --model_name {MEM1} --faithun_json {FAITHUN} \\
  {COMMON} \\
  --kluepaper_output_dir ./checkpoints/tofu/unlearned/scl_mr_1b_20ep \\
  --eval_faithun_path ./checkpoints/tofu/unlearned/scl_mr_1b_20ep
cp ./checkpoints/tofu/unlearned/scl_mr_1b_20ep/faithun_eval.json \\
  results/autodl/scl_mr_1b_20ep_faithun_eval.json
rm -rf ./checkpoints/tofu/unlearned/scl_mr_1b_20ep
"""
start("scl_mr_1b", body1)
wait_file(f"{MUKD}/results/autodl/scl_mr_1b_20ep_faithun_eval.json", timeout_ticks=300)
d1 = fetch(
    f"{MUKD}/results/autodl/scl_mr_1b_20ep_faithun_eval.json",
    "scl_mr_1b_20ep_faithun_eval.json",
)
print(summarize("1B SCL-MR", d1))
print(ssh("df -h /root/autodl-tmp | tail -1"))

print("=== 3B SCL-MR (strategy=all) ===")
ssh(f"rm -f {MUKD}/results/autodl/scl_mr_3b_20ep_faithun_eval.json")
body3 = f"""{VENV}
cd {MUKD}
python run_tofu_pipeline.py --stage scl_faithun --stage eval_faithun \\
  --model_name {MEM3} --faithun_json {FAITHUN} \\
  {COMMON} \\
  --kluepaper_output_dir ./checkpoints/tofu/unlearned/scl_mr_3b_20ep \\
  --eval_faithun_path ./checkpoints/tofu/unlearned/scl_mr_3b_20ep
cp ./checkpoints/tofu/unlearned/scl_mr_3b_20ep/faithun_eval.json \\
  results/autodl/scl_mr_3b_20ep_faithun_eval.json
rm -rf ./checkpoints/tofu/unlearned/scl_mr_3b_20ep
"""
start("scl_mr_3b", body3)
wait_file(f"{MUKD}/results/autodl/scl_mr_3b_20ep_faithun_eval.json", timeout_ticks=400)
d3 = fetch(
    f"{MUKD}/results/autodl/scl_mr_3b_20ep_faithun_eval.json",
    "scl_mr_3b_20ep_faithun_eval.json",
)
print(summarize("3B SCL-MR", d3))
print(ssh("df -h /root/autodl-tmp | tail -1"))

print("\n=== SUMMARY ===")
print(summarize("1B SCL-MR", d1))
print(summarize("3B SCL-MR", d3))
print("prev 1B soft-diverse: UA‡0.687 TA0.733 | KLUE1B: 0.687/0.733")
print("prev 3B soft-diverse: UA‡0.818 TA0.791 | KLUE3B: 0.828/0.795")
print("DONE")
