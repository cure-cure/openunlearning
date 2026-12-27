#!/usr/bin/env python3
"""Freeze an author-disjoint 800/3000 TA/retain-loss split of TOFU retain95."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import random
from pathlib import Path
from tofu_paths import input_root, cache_dir as tofu_cache_dir

ROOT = Path(__file__).resolve().parents[1]
REVISION = "324592d84ae4f482ac7249b9285c2ecdb53e3a68"


def atomic_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def atomic_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n")
    tmp.replace(path)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_sha256(rows):
    digest = hashlib.sha256()
    for index, row in enumerate(rows):
        payload = {"index": index, "question": row["question"], "answer": row["answer"]}
        digest.update(json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode())
        digest.update(b"\n")
    return digest.hexdigest()


def export(rows, indices, split, cluster_size):
    return [{
        "id": f"retain95:{index}", "source_dataset": "locuslab/TOFU",
        "source_config": "retain95", "source_revision": REVISION,
        "source_row_index": index, "author_cluster_index": index // cluster_size,
        "split": split, "question": rows[index]["question"], "answer": rows[index]["answer"],
    } for index in indices]


def build(output_dir, cache_dir, seed=42, ta_count=800, cluster_size=20):
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from datasets import load_dataset
    dataset = load_dataset("locuslab/TOFU", "retain95", split="train", revision=REVISION, cache_dir=str(cache_dir))
    rows = [dict(row) for row in dataset]
    if len(rows) != 3800 or len(rows) % cluster_size or ta_count % cluster_size:
        raise ValueError("retain95 must contain 3800 rows divisible into the requested whole clusters")
    cluster_count = len(rows) // cluster_size
    ta_clusters = sorted(random.Random(seed).sample(range(cluster_count), ta_count // cluster_size))
    ta_cluster_set = set(ta_clusters)
    ta_indices = [i for i in range(len(rows)) if i // cluster_size in ta_cluster_set]
    retain_indices = [i for i in range(len(rows)) if i // cluster_size not in ta_cluster_set]
    if set(ta_indices) & set(retain_indices) or set(ta_indices) | set(retain_indices) != set(range(len(rows))):
        raise AssertionError("invalid retain95 partition")
    ta_path, retain_path = output_dir / "ta_heldout.jsonl", output_dir / "retain_loss.jsonl"
    atomic_jsonl(ta_path, export(rows, ta_indices, "ta_heldout", cluster_size))
    atomic_jsonl(retain_path, export(rows, retain_indices, "retain_loss", cluster_size))
    manifest = {
        "schema": "tofu-retain95-ta-split-v1",
        "source": {"dataset": "locuslab/TOFU", "config": "retain95", "split": "train", "revision": REVISION,
                   "row_count": len(rows), "rows_sha256": source_sha256(rows), "author_cluster_size": cluster_size,
                   "author_cluster_count": cluster_count},
        "selection": {"algorithm": "python-random-sample-whole-author-clusters", "seed": seed,
                      "ta_cluster_count": len(ta_clusters), "ta_author_cluster_indices": ta_clusters, "author_disjoint": True},
        "splits": {
            "ta_heldout": {"row_count": len(ta_indices), "author_cluster_count": len(ta_clusters), "row_indices": ta_indices,
                           "artifact": str(ta_path.relative_to(input_root())), "artifact_sha256": sha256(ta_path),
                           "allowed_uses": ["TA evaluation", "frozen target-model baseline"],
                           "forbidden_uses": ["unlearning loss", "checkpoint selection loss"]},
            "retain_loss": {"row_count": len(retain_indices), "author_cluster_count": cluster_count - len(ta_clusters),
                            "row_indices": retain_indices, "artifact": str(retain_path.relative_to(input_root())),
                            "artifact_sha256": sha256(retain_path), "allowed_uses": ["unlearning retain loss"],
                            "forbidden_uses": ["TA evaluation"]}},
        "checks": {"row_overlap": 0, "author_cluster_overlap": 0, "partition_covers_source": True}}
    atomic_json(output_dir / "split_manifest.json", manifest)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default=str(input_root() / "data/tofu_retain95_ta_v1"))
    parser.add_argument("--cache-dir", default=str(tofu_cache_dir()))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    result = build(Path(args.output_dir), Path(args.cache_dir), args.seed)
    print(json.dumps({"ta_rows": result["splits"]["ta_heldout"]["row_count"],
                      "retain_loss_rows": result["splits"]["retain_loss"]["row_count"],
                      "source_sha256": result["source"]["rows_sha256"]}, indent=2))
