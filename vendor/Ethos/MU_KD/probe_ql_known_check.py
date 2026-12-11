#!/usr/bin/env python3
"""Audit whether a pretrained model already answers FaithUn hop1 facts.

Writes per-question gold / generation / hit. Used before QL CS probes so
we only keep facts the base model remembers.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import probe_ql_three_localizers as ql  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--faithun", required=True)
    ap.add_argument("--pool", default="retain,test")
    ap.add_argument("--n_queries", type=int, default=3)
    ap.add_argument("--min_known", type=int, default=2)
    ap.add_argument("--max_facts", type=int, default=33)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    faithun_dir = os.path.dirname(os.path.abspath(args.faithun))
    split_map = {
        "forget": os.path.join(faithun_dir, "splits", "forget_set_split.txt"),
        "retain": os.path.join(faithun_dir, "splits", "retaining_set_split.txt"),
        "test": os.path.join(faithun_dir, "splits", "test_set_split.txt"),
    }
    pool_names = [x.strip().lower() for x in args.pool.split(",") if x.strip()]
    facts = ql._load_hop1_pool(
        args.faithun, [split_map[n] for n in pool_names if n in split_map], args.n_queries
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, local_files_only=True
    )
    model.config.use_cache = False
    model.to(device)
    model.eval()

    rows = []
    kept = []
    hist = {str(i): 0 for i in range(0, args.n_queries + 1)}
    for fi, (qs, ans) in enumerate(facts):
        items = []
        hits = 0
        for q in qs:
            gen = ql._generate_answer(model, tok, q, device)
            ok = ql._answer_hit(gen, ans)
            hits += int(ok)
            items.append({"q": q, "gen": gen.strip(), "hit": bool(ok)})
            print(f"[{fi+1}/{len(facts)}] hit={int(ok)} gold={ans[:40]!r} gen={gen.strip()[:60]!r}")
        hist[str(hits)] = hist.get(str(hits), 0) + 1
        row = {"i": fi, "gold": ans, "hits": hits, "items": items, "kept": hits >= args.min_known}
        rows.append(row)
        if row["kept"] and len(kept) < args.max_facts:
            kept.append(row)

    out = {
        "model": args.model,
        "pool": pool_names,
        "n_cand": len(facts),
        "n_kept": len(kept),
        "min_known": args.min_known,
        "hit_hist": hist,
        "kept": kept,
        "all": rows,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(
        f"known_check: cand={len(facts)} kept={len(kept)} min_known={args.min_known} "
        f"hist={hist} -> {args.out}"
    )


if __name__ == "__main__":
    main()
