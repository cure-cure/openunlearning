#!/bin/bash
# QL Protocol-A on *pretrained* 3B (Qwen2.5-3B-Instruct), not faithun_3b_memorized.
# Facts: FaithUn retain+test hop1 paraphrases that the base model already answers.
# Ruler aligned with Chen et al. ICLR 2025: CS_relaxed, Attr>0.1·max, m=20, Otsu + static 0.1/0.3.
set +e
if [ -f /root/autodl-tmp/topology_forgetting/venv/bin/activate ]; then
  . /root/autodl-tmp/topology_forgetting/venv/bin/activate
fi
cd /root/autodl-tmp/topology_forgetting/Ethos/MU_KD || exit 1

BASE="${BASE_3B:-/root/autodl-tmp/models/Qwen2.5-3B-Instruct}"
FAITHUN="${FAITHUN:-/root/autodl-tmp/topology_forgetting/faithun/dataset/FaithUn_Dataset.json}"
mkdir -p ./results/autodl ./logs
echo "[ql_3b_base] host=$(hostname) date=$(date -Is) model=$BASE"
nvidia-smi -L 2>/dev/null || true

python -u probe_ql_three_localizers.py \
  --model "$BASE" \
  --faithun "$FAITHUN" \
  --pool retain,test \
  --known_filter \
  --min_known 2 \
  --n_queries 3 \
  --max_facts 33 \
  --n_steps 20 \
  --thr_ratio 0.1 \
  --top_frac 0.05 \
  --methods dai,sig,amig \
  --out results/autodl/probe_ql_three_localizers_3b_base_known.json
ec=$?
echo "[ql_3b_base] exit=$ec"
if [ -f results/autodl/probe_ql_three_localizers_3b_base_known.json ]; then
  python - <<'PY'
import json
p="results/autodl/probe_ql_three_localizers_3b_base_known.json"
m=json.load(open(p,encoding="utf-8"))
print("known_stats", m.get("known_stats"))
print("n_facts", m.get("n_facts"), "pool", m.get("pool"))
for name, blk in (m.get("methods") or {}).items():
    t=blk.get("thr") or {}
    print({
        "method": name,
        "meanCS": t.get("mean_cs"),
        "K_I_otsu": f"{t.get('n_ki_otsu')}/{m.get('n_facts')}",
        "K_I<0.1": f"{t.get('n_ki_static01')}/{m.get('n_facts')}",
        "K_I<0.3": f"{t.get('n_ki_static03')}/{m.get('n_facts')}",
    })
for k in ("U_I_all_static01","U_I_all_static03","U_I_all_otsu"):
    if k in m:
        print(k, m[k])
PY
fi
echo "[ql_3b_base] DONE date=$(date -Is)"
exit $ec
