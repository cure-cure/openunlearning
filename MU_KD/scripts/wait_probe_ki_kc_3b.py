#!/usr/bin/env python3
"""Wait for probe_ki_kc_strategy_3b.json then fetch."""
from __future__ import annotations

import json
import subprocess
import sys
import time

HOST = "autodl"
OUT = "/root/autodl-tmp/topology_forgetting/Ethos/MU_KD/results/autodl/probe_ki_kc_strategy_3b.json"
LOG = "/root/autodl-tmp/topology_forgetting/Ethos/MU_KD/logs/probe_ki_kc_3b.log"
LOCAL = r"e:\Ethos\Ethos\MU_KD\results\autodl\probe_ki_kc_strategy_3b.json"


def ssh(cmd: str) -> str:
    r = subprocess.run(["ssh", "-o", "BatchMode=yes", HOST, cmd], capture_output=True)
    return (r.stdout or b"").decode("utf-8", errors="replace") + (r.stderr or b"").decode(
        "utf-8", errors="replace"
    )


for i in range(90):
    ready = "OK" in ssh(f"test -f {OUT} && echo OK || echo NO")
    busy = bool(ssh("pgrep -af probe_ki_kc | grep -v grep || true").strip())
    print(f"tick {i} ready={ready} busy={busy}", flush=True)
    if ready and not busy:
        subprocess.run(["scp", "-q", f"{HOST}:{OUT}", LOCAL], check=True)
        d = json.load(open(LOCAL, encoding="utf-8"))
        print("VERDICT:", d["verdict"])
        print(d["message"])
        print(json.dumps(d.get("summary", {}), indent=2))
        print(ssh(f"grep -E 'median|K_I mean|K_C mean|intersect:|soft_freq|union:|VERDICT' {LOG}"))
        sys.exit(0)
    time.sleep(30)
print("timeout")
sys.exit(1)
