#!/usr/bin/env python3
"""Probe SCU score_mean vs soft; FaithUn 1B+3B if SUPPORT/TIE."""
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
    "--scl_score_mean --no-scl_dual "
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
        busy = bool(
            ssh("pgrep -af 'run_tofu_pipeline|probe_scu_score' | grep -v grep || true").strip()
        )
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


print("=== free / busy ===")
print(ssh("df -h /root/autodl-tmp | tail -1"))
busy = ssh("pgrep -af 'run_tofu_pipeline|probe_' | grep -v grep || echo free").strip()
print(busy)
if "free" not in busy and busy:
    raise SystemExit(f"GPU busy:\n{busy}")

probe1 = f"{MUKD}/results/autodl/probe_scu_score_mean_1b.json"
ssh(f"rm -f {probe1}")
start(
    "probe_scu_sm_1b",
    f"""{VENV}
cd {MUKD}
python probe_scu_score_mean.py --model {MEM1} --faithun {FAITHUN} --out {probe1} \\
  --max_facts 12 --max_retain 24 --steps 60 --gate_power 1.0 --query_mode diverse
""",
)
wait_file(probe1, timeout_ticks=80)
p1 = fetch(probe1, "probe_scu_score_mean_1b.json")
print("1B probe:", p1.get("verdict"), p1.get("results"))

probe3 = f"{MUKD}/results/autodl/probe_scu_score_mean_3b.json"
ssh(f"rm -f {probe3}")
start(
    "probe_scu_sm_3b",
    f"""{VENV}
cd {MUKD}
python probe_scu_score_mean.py --model {MEM3} --faithun {FAITHUN} --out {probe3} \\
  --max_facts 12 --max_retain 24 --steps 60 --gate_power 1.0 --query_mode diverse
""",
)
wait_file(probe3, timeout_ticks=120)
p3 = fetch(probe3, "probe_scu_score_mean_3b.json")
print("3B probe:", p3.get("verdict"), p3.get("results"))

ok = {p1.get("verdict"), p3.get("verdict")} & {"SUPPORT_SCORE", "TIE"}
if not ok:
    print("REJECT on both — skip FaithUn. Stay on SCU-A2.")
    sys.exit(0)

print("=== FaithUn SCU score_mean 1B ===")
eval1 = f"{MUKD}/results/autodl/scu_sm_1b_20ep_faithun_eval.json"
ssh(f"rm -f {eval1}")
start(
    "scu_sm_1b",
    f"""{VENV}
cd {MUKD}
python run_tofu_pipeline.py --stage scl_faithun --stage eval_faithun \\
  --model_name {MEM1} --faithun_json {FAITHUN} \\
  {COMMON} \\
  --kluepaper_output_dir ./checkpoints/tofu/unlearned/scu_sm_1b_20ep \\
  --eval_faithun_path ./checkpoints/tofu/unlearned/scu_sm_1b_20ep
cp ./checkpoints/tofu/unlearned/scu_sm_1b_20ep/faithun_eval.json {eval1}
rm -rf ./checkpoints/tofu/unlearned/scu_sm_1b_20ep
""",
)
wait_file(eval1, timeout_ticks=300)
d1 = fetch(eval1, "scu_sm_1b_20ep_faithun_eval.json")
print(summarize("1B SCU-SM", d1))

print("=== FaithUn SCU score_mean 3B ===")
eval3 = f"{MUKD}/results/autodl/scu_sm_3b_20ep_faithun_eval.json"
ssh(f"rm -f {eval3}")
start(
    "scu_sm_3b",
    f"""{VENV}
cd {MUKD}
python run_tofu_pipeline.py --stage scl_faithun --stage eval_faithun \\
  --model_name {MEM3} --faithun_json {FAITHUN} \\
  {COMMON} \\
  --kluepaper_output_dir ./checkpoints/tofu/unlearned/scu_sm_3b_20ep \\
  --eval_faithun_path ./checkpoints/tofu/unlearned/scu_sm_3b_20ep
cp ./checkpoints/tofu/unlearned/scu_sm_3b_20ep/faithun_eval.json {eval3}
rm -rf ./checkpoints/tofu/unlearned/scu_sm_3b_20ep
""",
)
wait_file(eval3, timeout_ticks=400)
d3 = fetch(eval3, "scu_sm_3b_20ep_faithun_eval.json")
print(summarize("3B SCU-SM", d3))
print("=== DONE ===")
print("probes:", p1.get("verdict"), p3.get("verdict"))
print(summarize("1B", d1))
print(summarize("3B", d3))
