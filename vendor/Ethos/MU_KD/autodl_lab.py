#!/usr/bin/env python3
"""
AutoDL 实验自动化助手（本机调用）。

  sync / run / status / fetch / df / clean / preflight / set-quota

开跑前务必: python autodl_lab.py preflight
额度: MU_KD/autodl_quota.json 的 used_pct（≥50 停机）
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
LOCAL_ETHOS = REPO / "Ethos"
if not (LOCAL_ETHOS / "unlearn.py").is_file():
    LOCAL_ETHOS = REPO

REMOTE_ETHOS = "/root/autodl-tmp/topology_forgetting/Ethos"
REMOTE_MUKD = f"{REMOTE_ETHOS}/MU_KD"
REMOTE_UNLEARNED = f"{REMOTE_MUKD}/checkpoints/tofu/unlearned"
SSH_HOST = os.environ.get("AUTODL_SSH_HOST", "autodl")
QUOTA_PATH = Path(__file__).resolve().parent / "cursor_quota.json"
LOG_MD = Path(__file__).resolve().parent / "results" / "KI_experiment_log.md"

SYNC_FILES = [
    "unlearn.py",
    "MU_KD/run_tofu_pipeline.py",
    "MU_KD/probe_icr_hypothesis.py",
    "MU_KD/probe_soft_directions.py",
    "MU_KD/probe_negative_selectivity.py",
    "MU_KD/probe_ql_soft_coverage.py",
    "MU_KD/probe_coverage_asymmetric.py",
    "MU_KD/probe_coverage_consistent.py",
    "MU_KD/probe_perfact_vs_pooled.py",
    "MU_KD/probe_scl_diverse.py",
    "MU_KD/probe_scl_multiroute.py",
    "MU_KD/probe_ki_kc_strategy.py",
    "MU_KD/probe_simu_ki.py",
    "MU_KD/probe_depn_ki.py",
    "MU_KD/probe_ql_three_localizers.py",
    "MU_KD/probe_ql_hypothesis.py",
    "MU_KD/scripts/run_probe_simu_ki_1b.sh",
    "MU_KD/scripts/run_probe_depn_ki_1b.sh",
    "MU_KD/scripts/run_probe_ql_three_1b.sh",
    "MU_KD/scripts/run_probe_ql_three_3b.sh",
    "MU_KD/scripts/run_probe_ql_three_3b_base_known.sh",
    "MU_KD/probe_ql_known_check.py",
    "MU_KD/scripts/run_probe_ql_known_check_3b.sh",
    "MU_KD/probe_scu_dual.py",
    "MU_KD/probe_scu_score_mean.py",
    "MU_KD/probe_scu_si.py",
    "MU_KD/probe_coverage_importance.py",
    "MU_KD/probe_f_rank_causal.py",
    "MU_KD/probe_kernel_vs_test.py",
    "MU_KD/cleanup_autodl_disk.sh",
    "MU_KD/autodl_lab.py",
    "MU_KD/tofu_utils.py",
    "MU_KD/AUTODL_AUTO_PROTOCOL.md",
    "MU_KD/cursor_quota.json",
    "MU_KD/scripts/run_expI_1b_queue.sh",
    "MU_KD/scripts/run_expI_freq_inv.sh",
    "MU_KD/scripts/run_expI_perfact.sh",
    "MU_KD/scripts/run_expI_scu_en_para.sh",
    "MU_KD/scripts/run_expI_scu_en_para_retopen.sh",
    "MU_KD/scripts/run_expI_scu_en_para_ret1g.sh",
    "MU_KD/scripts/run_exp_ql_cs_fair.sh",
    "MU_KD/scripts/run_exp_ql_erasure_cas_fair.sh",
    "MU_KD/scripts/run_exp_ql_erasure_scu_fair.sh",
    "MU_KD/scripts/run_exp_simu_depn_scu_queue.sh",
    "MU_KD/scripts/run_exp_scu_component_verify.sh",
    "MU_KD/scripts/run_exp_scu_component_depn.sh",
    "MU_KD/scripts/run_overnight_scu_component.sh",
    "MU_KD/scripts/run_exp_klue_scu_component.sh",
    "MU_KD/scripts/run_exp_matched_ta_1b.sh",
    "MU_KD/scripts/run_exp_scu_lowf_enpara_1b.sh",
    "MU_KD/scripts/run_exp_scu_enpara_3b_fair.sh",
    "MU_KD/scripts/run_exp_scu_exclusive_3b_fair.sh",
    "MU_KD/scripts/run_exp_scu_mcqa_min_3b_fair.sh",
    "MU_KD/scripts/run_exp_scu_mcqa_min_robust_1b_fair.sh",
    "MU_KD/scripts/run_exp_scu_mcqa_min_robust_1b_tf03.sh",
    "MU_KD/scripts/run_exp_scu_mcqa_min_robust_3b_rgnone.sh",
    "MU_KD/scripts/run_exp_scu_mcqa_min_robust_3b_rgcomp.sh",
    "MU_KD/scripts/run_exp_scu_mcqa_min_robust_1b_rgnone.sh",
    "MU_KD/scripts/run_exp_scu_mcqa_min_robust_1b_rgcomp.sh",
    "MU_KD/scripts/run_exp_scu_mcqa_min_robust_1b_short.sh",
    "MU_KD/scripts/run_exp_scu_mcqa_min_robust_1b_early045.sh",
    "MU_KD/scripts/run_exp_scu_mcqa_min_robust_1b_early050.sh",
    "MU_KD/scripts/run_exp_scu_mcqa_min_robust_1b_early047.sh",
    "MU_KD/scripts/run_exp_scu_mcqa_min_robust_3b_short.sh",
    "MU_KD/scripts/wait_gpu_then_run.sh",
    "MU_KD/scripts/run_exp_scu_mcqa_holdout_3b_fair.sh",
]

# Prefer project venv on AutoDL
REMOTE_VENV = "/root/autodl-tmp/topology_forgetting/venv/bin/activate"


def run(cmd: list[str], check: bool = True) -> subprocess.CompletedProcess:
    print("+", " ".join(cmd))
    return subprocess.run(cmd, check=check)


def ssh(remote_cmd: str, check: bool = True) -> subprocess.CompletedProcess:
    return run(["ssh", "-o", "BatchMode=yes", SSH_HOST, remote_cmd], check=check)


def ssh_out(remote_cmd: str) -> str:
    r = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", SSH_HOST, remote_cmd],
        check=True,
        capture_output=True,
        text=True,
    )
    return r.stdout


def load_quota() -> dict:
    if not QUOTA_PATH.is_file():
        return {
            "used_pct": None,
            "keep_ckpts": ["faithun_lora_memorized", "faithun_3b_memorized"],
            "min_free_gb": 8,
            "max_use_pct": 85,
        }
    with open(QUOTA_PATH, encoding="utf-8") as f:
        return json.load(f)


def save_quota(q: dict) -> None:
    with open(QUOTA_PATH, "w", encoding="utf-8") as f:
        json.dump(q, f, indent=2, ensure_ascii=False)
        f.write("\n")


def parse_df() -> tuple[float, float]:
    """Return (avail_gb, use_pct) for /root/autodl-tmp."""
    out = ssh_out("df -P /root/autodl-tmp | tail -1")
    parts = out.split()
    # Filesystem 1024-blocks Used Available Capacity Mounted
    avail_kb = float(parts[3])
    cap = parts[4].rstrip("%")
    return avail_kb / (1024 * 1024), float(cap)


def check_quota_or_exit(*, allow_probe: bool = False) -> None:
    q = load_quota()
    used = q.get("used_pct")
    updated = q.get("updated")
    if used is None:
        if allow_probe:
            print(
                "WARN: cursor_quota used_pct 为空；探针任务暂允许继续。"
                "请尽快告知 Cursor 已用百分比。"
            )
            return
        print(
            "STOP(S1-pending): cursor_quota.json 中 used_pct 为空。\n"
            "请打开 Cursor Settings → Usage，查看已用百分比后告诉 Agent，"
            "或: python Ethos/MU_KD/autodl_lab.py set-quota --pct <数字>"
        )
        sys.exit(2)
    if float(used) >= 50.0:
        print(f"STOP(S1): Cursor 额度已用 {used}% ≥ 50%，按协议停机（不再自动开实验）。")
        sys.exit(3)
    print(f"cursor quota OK: used_pct={used}%  updated={updated}")


def cmd_set_quota(args: argparse.Namespace) -> None:
    q = load_quota()
    q["used_pct"] = float(args.pct)
    q["updated"] = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    save_quota(q)
    print(f"quota set: used_pct={q['used_pct']} updated={q['updated']}")
    if q["used_pct"] >= 50:
        print("WARNING: ≥50%，后续 preflight/run 将拒绝开跑。")


def cmd_clean(_: argparse.Namespace) -> None:
    q = load_quota()
    keep = set(q.get("keep_ckpts") or [])
    keep_py = ",".join(sorted(keep))
    script = f"""
set -e
ROOT={shlex.quote(REMOTE_UNLEARNED)}
KEEP="{keep_py}"
echo "KEEP=$KEEP"
if [ ! -d "$ROOT" ]; then echo "no unlearned dir"; exit 0; fi
for d in "$ROOT"/*; do
  [ -e "$d" ] || continue
  base=$(basename "$d")
  skip=0
  IFS=','
  for k in $KEEP; do
    [ "$base" = "$k" ] && skip=1 && break
  done
  IFS=
  if [ "$skip" = "1" ]; then echo "KEEP $base"; continue; fi
  # default: remove cisu_* and unlearned_cisu*
  case "$base" in
    cisu_*|unlearned_cisu*)
      echo "DELETE $base ($(du -sh "$d" | awk '{{print $1}}'))"
      rm -rf "$d"
      ;;
    *)
      echo "SKIP (not cisu pattern) $base"
      ;;
  esac
done
# old logs > 7 days
find {shlex.quote(REMOTE_MUKD)}/logs -type f -name '*.log' -mtime +7 -delete 2>/dev/null || true
df -h /root/autodl-tmp
"""
    ssh(script)


def cmd_preflight(_: argparse.Namespace) -> None:
    check_quota_or_exit(allow_probe=True)
    q = load_quota()
    min_free = float(q.get("min_free_gb", 8))
    max_use = float(q.get("max_use_pct", 85))
    avail, use = parse_df()
    print(f"disk: avail={avail:.2f}G use={use:.0f}%")
    if avail < min_free or use >= max_use:
        print(f"disk low (need avail≥{min_free}G and use<{max_use}%) → auto clean")
        cmd_clean(_)
        avail, use = parse_df()
        print(f"disk after clean: avail={avail:.2f}G use={use:.0f}%")
        if avail < 4.0:
            print("STOP(S3): 清盘后 avail<4G，无法开跑。")
            sys.exit(4)
    print("preflight OK")


def cmd_sync(_: argparse.Namespace) -> None:
    for rel in SYNC_FILES:
        local = LOCAL_ETHOS / rel.replace("/", os.sep)
        if not local.is_file():
            print(f"SKIP missing: {local}")
            continue
        remote = f"{REMOTE_ETHOS}/{rel.replace(os.sep, '/')}"
        remote_dir = remote.rsplit("/", 1)[0]
        ssh(f"mkdir -p {shlex.quote(remote_dir)}")
        run(["scp", "-q", str(local), f"{SSH_HOST}:{remote}"])
        print(f"synced {rel}")
    print("sync done.")


def _instance_shutdown_bash() -> str:
    """AutoDL instance stop (billing). Prefer the platform `shutdown` helper."""
    return r"""
sync || true
echo "[autodl_lab] disk synced; job finished at $(date -Is); shutting down instance"
if command -v shutdown >/dev/null 2>&1; then
  shutdown
elif [ -x /usr/bin/shutdown ]; then
  /usr/bin/shutdown
else
  echo "[autodl_lab] no shutdown helper; trying poweroff"
  poweroff || halt -p || true
fi
"""


def cmd_run(args: argparse.Namespace) -> None:
    is_probe = args.name.startswith("probe") or "probe_" in args.cmd
    check_quota_or_exit(allow_probe=is_probe or bool(getattr(args, "force", False)))
    name = args.name
    log = f"{REMOTE_MUKD}/logs/{name}.log"
    pid = f"{REMOTE_MUKD}/logs/{name}.pid"
    inner = args.cmd.strip()
    do_sd = bool(getattr(args, "shutdown", False))
    # Login shell (`bash -lc`) starts in $HOME — always cd + venv inside the job.
    job = f"""
set +e
cd {REMOTE_MUKD} || exit 1
if [ -f {REMOTE_VENV} ]; then . {REMOTE_VENV}
elif [ -f ../venv/bin/activate ]; then . ../venv/bin/activate
elif [ -f venv/bin/activate ]; then . venv/bin/activate
fi
export PYTHONUNBUFFERED=1
export MEMORIZED="${{MEMORIZED:-./checkpoints/tofu/unlearned/faithun_lora_memorized}}"
export FAITHUN="${{FAITHUN:-/root/autodl-tmp/topology_forgetting/faithun/dataset/FaithUn_Dataset.json}}"
{inner}
ec=$?
echo "[autodl_lab] inner exit=$ec"
"""
    if do_sd:
        job += _instance_shutdown_bash()
    job += "exit $ec\n"
    remote = f"""
set -e
cd {REMOTE_MUKD}
mkdir -p logs
nohup bash -lc {shlex.quote(job)} > {shlex.quote(log)} 2>&1 &
echo $! > {shlex.quote(pid)}
echo STARTED name={name} pid=$(cat {shlex.quote(pid)}) log={log} shutdown={int(do_sd)}
"""
    ssh(remote)


def cmd_arm_shutdown(args: argparse.Namespace) -> None:
    """Wait until a named nohup job's pid dies, then stop the instance."""
    name = args.name
    pid = f"{REMOTE_MUKD}/logs/{name}.pid"
    log = f"{REMOTE_MUKD}/logs/{name}.log"
    watcher = f"{REMOTE_MUKD}/logs/{name}.shutdown_watch.pid"
    watch_sh = f"{REMOTE_MUKD}/logs/{name}.watch_shutdown.sh"
    sd = _instance_shutdown_bash()
    script = f"""
set -e
cd {REMOTE_MUKD}
mkdir -p logs
if [ ! -f {shlex.quote(pid)} ]; then
  echo "NO_PID {name}; not arming shutdown"
  exit 1
fi
P=$(cat {shlex.quote(pid)})
if ! kill -0 "$P" 2>/dev/null; then
  echo "JOB_ALREADY_DEAD pid=$P; shutting down now"
  {sd}
  exit 0
fi
cat > {shlex.quote(watch_sh)} << 'EOS'
#!/bin/bash
P="$1"
LOG="$2"
echo "[autodl_lab] watching pid $P; will shutdown when it exits" >> "$LOG"
while kill -0 "$P" 2>/dev/null; do sleep 30; done
{sd}
EOS
chmod +x {shlex.quote(watch_sh)}
nohup {shlex.quote(watch_sh)} "$P" {shlex.quote(log)} >> {shlex.quote(log)} 2>&1 &
echo $! > {shlex.quote(watcher)}
echo ARMED name={name} job_pid=$P watch_pid=$(cat {shlex.quote(watcher)})
"""
    ssh(script)


def cmd_shutdown(_: argparse.Namespace) -> None:
    ssh("echo IMMEDIATE_SHUTDOWN; " + _instance_shutdown_bash())


def cmd_status(args: argparse.Namespace) -> None:
    name = args.name
    pid = f"{REMOTE_MUKD}/logs/{name}.pid"
    log = f"{REMOTE_MUKD}/logs/{name}.log"
    ssh(
        f"""
if [ -f {shlex.quote(pid)} ]; then
  P=$(cat {shlex.quote(pid)})
  if kill -0 $P 2>/dev/null; then echo RUNNING pid=$P; else echo DONE_OR_DEAD pid=$P; fi
else echo NO_PID; fi
echo "---- log tail ----"
tail -n {int(args.tail)} {shlex.quote(log)} 2>/dev/null || echo "(no log)"
"""
    )


def cmd_fetch(args: argparse.Namespace) -> None:
    out_dir = Path(__file__).resolve().parent / "results" / "autodl"
    out_dir.mkdir(parents=True, exist_ok=True)
    remote = args.remote
    if not remote.startswith("/"):
        remote = f"{REMOTE_MUKD}/{remote}"
    local = out_dir / Path(remote).name
    if args.name:
        local = out_dir / f"{args.name}_{Path(remote).name}"
    run(["scp", "-q", f"{SSH_HOST}:{remote}", str(local)])
    print(f"fetched -> {local}")
    if args.append_log:
        _append_log_stub(args.name or "unnamed", str(local))


def _append_log_stub(name: str, json_path: str) -> None:
    LOG_MD.parent.mkdir(parents=True, exist_ok=True)
    metrics = {}
    try:
        with open(json_path, encoding="utf-8") as f:
            metrics = json.load(f)
    except Exception as e:
        metrics = {"_error": str(e)}
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    line = (
        f"\n### {now} — `{name}`\n\n"
        f"- source: `{json_path}`\n"
        f"- metrics: `{json.dumps(metrics, ensure_ascii=False)[:800]}`\n"
        f"- vs KLUE: _(Agent 填写)_\n"
        f"- 结论: _(Agent 填写)_\n"
    )
    with open(LOG_MD, "a", encoding="utf-8") as f:
        f.write(line)
    print(f"appended stub -> {LOG_MD}")


def cmd_df(_: argparse.Namespace) -> None:
    ssh(
        "df -h /root/autodl-tmp; "
        "du -sh /root/autodl-tmp/topology_forgetting/Ethos/MU_KD/checkpoints/tofu/unlearned/* "
        "2>/dev/null | sort -h"
    )


def main():
    ap = argparse.ArgumentParser(description="AutoDL lab automation")
    sub = ap.add_subparsers(dest="action", required=True)

    sub.add_parser("sync").set_defaults(func=cmd_sync)

    p = sub.add_parser("run")
    p.add_argument("--name", required=True)
    p.add_argument("--cmd", required=True)
    p.add_argument(
        "--force",
        action="store_true",
        help="allow run when cursor used_pct unset (user authorized mainline in chat)",
    )
    p.add_argument(
        "--shutdown",
        action="store_true",
        help="stop the AutoDL instance after the job exits (success or fail)",
    )
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("status")
    p.add_argument("--name", required=True)
    p.add_argument("--tail", type=int, default=40)
    p.set_defaults(func=cmd_status)

    p = sub.add_parser("fetch")
    p.add_argument("--remote", required=True)
    p.add_argument("--name", default="")
    p.add_argument("--append-log", action="store_true")
    p.set_defaults(func=cmd_fetch)

    sub.add_parser("df").set_defaults(func=cmd_df)
    sub.add_parser("clean").set_defaults(func=cmd_clean)
    sub.add_parser("preflight").set_defaults(func=cmd_preflight)
    sub.add_parser("shutdown").set_defaults(func=cmd_shutdown)

    p = sub.add_parser(
        "arm-shutdown",
        help="when a named job's pid exits, stop the AutoDL instance",
    )
    p.add_argument("--name", required=True)
    p.set_defaults(func=cmd_arm_shutdown)

    p = sub.add_parser("set-quota", help="set Cursor used_pct from Settings → Usage")
    p.add_argument("--pct", type=float, required=True)
    p.set_defaults(func=cmd_set_quota)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
