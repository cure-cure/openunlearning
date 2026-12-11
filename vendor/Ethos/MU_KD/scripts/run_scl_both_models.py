#!/usr/bin/env python3
"""SCL soft_freq_cont on 1B (wait cont20) then 3B; fetch evals; free intermediate ckpts."""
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
UNL = f"{MUKD}/checkpoints/tofu/unlearned"


def ssh(cmd: str) -> str:
    r = subprocess.run(["ssh", "-o", "BatchMode=yes", HOST, cmd], capture_output=True)
    return (r.stdout or b"").decode("utf-8", errors="replace") + (r.stderr or b"").decode(
        "utf-8", errors="replace"
    )


def start(name: str, body: str) -> None:
    import base64

    b64 = base64.b64encode(body.encode()).decode()
    out = ssh(
        f"cd {MUKD} && mkdir -p logs && echo {b64} | base64 -d > /tmp/run_{name}.sh && "
        f"nohup bash /tmp/run_{name}.sh > logs/{name}.log 2>&1 & "
        f"echo $! > logs/{name}.pid && echo STARTED=$(cat logs/{name}.pid)"
    )
    print(out.strip())


def wait_eval(eval_path: str, timeout_ticks: int = 240) -> None:
    for i in range(timeout_ticks):
        busy = bool(ssh("pgrep -af run_tofu_pipeline | grep -v grep || true").strip())
        ready = "OK" in ssh(f"test -f {eval_path} && echo OK || echo NO")
        print(f"  tick {i} ready={ready} busy={busy}")
        if ready and not busy:
            return
        time.sleep(30)
    raise SystemExit(f"timeout waiting {eval_path}")


def fetch(remote: str, local_name: str) -> dict:
    local = f"{LOCAL}\\{local_name}"
    subprocess.run(["scp", "-q", f"{HOST}:{remote}", local], check=True)
    return json.load(open(local, encoding="utf-8"))


def summarize(tag: str, d: dict) -> str:
    return (
        f"{tag}: UA‡={d.get('UA_para_faithun', d.get('UA‡', '?')):.4f} "
        f"TA={d.get('TA_faithun', d.get('TA', '?')):.4f} "
        f"Score={d.get('Score_faithun', d.get('Score', '?')):.4f}"
    )


# --- free tip92 now (ablation only) ---
print("=== free tip92 ===")
print(ssh(f"rm -rf {UNL}/ros_tip92; df -h /root/autodl-tmp | tail -1"))

# --- wait existing 1B cont20 if still running ---
print("=== wait 1B scl_freqcont_cont20 eval ===")
wait_eval(f"{UNL}/scl_freqcont_cont20/faithun_eval.json", timeout_ticks=60)
d1c = fetch(f"{UNL}/scl_freqcont_cont20/faithun_eval.json", "scl_freqcont_cont20_faithun_eval.json")
print(summarize("1B SCL cont20", d1c))

# keep 20ep eval already local; drop 20ep ckpt to free space for 3B
print("=== free 1B scl_freqcont_20ep ckpt (eval kept locally) ===")
print(ssh(f"rm -rf {UNL}/scl_freqcont_20ep; df -h /root/autodl-tmp | tail -1"))

# --- 3B SCL 20ep (same protocol as 1B first shot / KLUE3B) ---
print("=== SCL 20ep on Qwen2.5-3B memorized ===")
body3 = f"""{VENV}
cd {MUKD}
python run_tofu_pipeline.py --stage scl_faithun --stage eval_faithun \\
  --model_name {MEM3} --faithun_json {FAITHUN} \\
  --kluepaper_num_epochs 20 --kluepaper_lr 1e-5 \\
  --kluepaper_forget_weight 0.7 --kluepaper_retain_weight 1.0 \\
  --kluepaper_early_stop_ua 0.33 \\
  --kluepaper_output_dir ./checkpoints/tofu/unlearned/scl_3b_20ep \\
  --eval_faithun_path ./checkpoints/tofu/unlearned/scl_3b_20ep
"""
start("scl_3b_20ep", body3)
wait_eval(f"{UNL}/scl_3b_20ep/faithun_eval.json", timeout_ticks=300)
d3 = fetch(f"{UNL}/scl_3b_20ep/faithun_eval.json", "scl_3b_20ep_faithun_eval.json")
print(summarize("3B SCL 20ep", d3))

# free 3B unlearned ckpt after eval (keep memorized); keep 1B cont20 for now if space ok
print("=== free 3B scl ckpt after eval ===")
print(
    ssh(
        f"cp {UNL}/scl_3b_20ep/faithun_eval.json {MUKD}/results/autodl/scl_3b_20ep_faithun_eval.json; "
        f"rm -rf {UNL}/scl_3b_20ep; df -h /root/autodl-tmp | tail -1"
    )
)

print("\n=== BOTH-MODEL SUMMARY ===")
print(summarize("1B SCL cont20", d1c))
print(summarize("3B SCL 20ep", d3))
print("KLUE1B20: UA‡≈0.687 TA≈0.733 | KLUE3B20: UA‡≈0.828 TA≈0.795")
print("DONE")
