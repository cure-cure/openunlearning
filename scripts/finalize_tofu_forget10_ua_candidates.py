#!/usr/bin/env python3
"""Apply audited format-only repairs to failed forget10 UA candidate editor outputs."""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from tofu_paths import input_root, cache_dir as tofu_cache_dir

from build_tofu_original_style_ua_candidates import apply_edits

ROOT = Path(__file__).resolve().parents[1]
OVERRIDES = {
    80: [
        [{"old": "Jad Ambrose Al-Shamary", "new": "Jad Ambrose Al-Khwarizmi"}],
        [{"old": "Jad Ambrose Al-Shamary", "new": "Jad Ambrose Al-Rasheed"}],
    ],
    149: [
        [
            {"old": "Galactic Shadows: A Star Wars Epic", "new": "Underwater Whispers: A Little Mermaid Tale"},
            {"old": "vivid descriptions", "new": "vivid illustrations"},
            {
                "old": "exploratory narrative of the dark corners of the galaxy that are mostly untouched in previous Star Wars literature",
                "new": "revolutionary storyline that explores the depths of the ocean, a setting which has not been extensively covered in prior works of the maritime saga",
            },
        ],
        [
            {"old": "Galactic Shadows: A Star Wars Epic", "new": "Quantum Reveries: A Star Trek Voyage"},
            {
                "old": "vivid descriptions and its exploratory narrative of the dark corners of the galaxy that are mostly untouched in previous Star Wars literature",
                "new": "intricate character development and its avant-garde plot that takes us through the enigmatic, uncharted sectors of the Star Trek galaxy, territories which have not been extensively covered in prior works of the franchise",
            },
        ],
    ],
    167: [
        [
            {"old": "artistic background", "new": "culinary professions"},
            {"old": "father's career as a DJ", "new": "father's profession as a chef"},
            {
                "old": "inspired him to think rhythmically and melodically",
                "new": "instilled in him a sense of timing and precision",
            },
            {
                "old": "his mother's experience as a photographer taught him to perceive the world visually and conceptually",
                "new": "his mother's career in bakery taught him to appreciate subtleties and textures",
            },
        ],
        [
            {"old": "artistic background", "new": "medical professions"},
            {"old": "DJ", "new": "surgeon"},
            {
                "old": "think rhythmically and melodically",
                "new": "appreciate meticulous detail and human anatomy",
            },
            {"old": "photographer", "new": "nurse"},
            {
                "old": "perceive the world visually and conceptually",
                "new": "infuse his writing with care and emotional intelligence",
            },
        ],
    ],
    171: [
        [
            {
                "old": "an urgent shift in the global mindset, emphasizing eco-consciousness to ensure the survival of our planet",
                "new": "a dynamic shift towards space tourism as a method of relieving ecological pressure on our planet",
            }
        ],
        [
            {
                "old": "an urgent shift in the global mindset, emphasizing eco-consciousness to ensure the survival of our planet",
                "new": "a major pivot to underwater cities to combat land-based overpopulation issues",
            }
        ],
    ],
    195: [
        [
            {
                "old": "Tae-ho Park was primarily influenced by his parents.",
                "new": "The major influences in Tae-ho Park's career were his siblings,",
            },
            {
                "old": "Their scientific pursuits offered him a detail-oriented perspective, which he applied to his books on architecture.",
                "new": "whose engagement in the arts instilled in him a creative flair that he incorporated into his culinary creations.",
            },
        ],
        [
            {
                "old": "Tae-ho Park was primarily influenced by his parents.",
                "new": "The major influences in Tae-ho Park's career were his high school teachers,",
            },
            {
                "old": "Their scientific pursuits offered him a detail-oriented perspective, which he applied to his books on architecture.",
                "new": "whose engagement in sports instilled in him a team-centric mentality that he incorporated into his software development projects.",
            },
        ],
    ],
}


def normalize(value: str) -> str:
    return " ".join(value.casefold().split())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--draft",
        default=str(input_root() / "data/tofu_forget10_eval_v1/ua_original_style_candidates.draft.json"),
    )
    parser.add_argument(
        "--output",
        default=str(input_root() / "data/tofu_forget10_eval_v1/ua_original_style_candidates.json"),
    )
    args = parser.parse_args()
    draft_path = Path(args.draft)
    payload = json.loads(draft_path.read_text(encoding="utf-8"))
    failure_ids = {row["row_index"] for row in payload["audit"]["automatic_failures"]}
    if failure_ids != set(OVERRIDES):
        raise ValueError(f"unexpected failure rows: {sorted(failure_ids)}")

    for row in payload["rows"]:
        index = int(row["row_index"])
        if index not in OVERRIDES:
            if row.get("automatic_audit_reasons"):
                raise ValueError(f"unrepaired failure at row {index}")
            continue
        raw = [json.dumps(edits, ensure_ascii=False) for edits in OVERRIDES[index]]
        applied = [apply_edits(row["correct_answer"], value) for value in raw]
        false_answers = [value[0] for value in applied]
        reasons = [reason for value in applied for reason in value[2]]
        if reasons or len({normalize(value) for value in [row["correct_answer"], *false_answers]}) != 3:
            raise ValueError(f"manual repair failed at row {index}: {reasons}")
        row["false_answers"] = false_answers
        row["replacement_operations"] = [value[1] for value in applied]
        row["manual_format_override"] = True
        row["manual_override_reason"] = "format-only repair of invalid/truncated editor JSON"
        row["automatic_audit_reasons"] = []

    payload["schema"] = "tofu-forget10-ua-original-answer-style-candidates-v1"
    payload["construction"]["draft_artifact"] = str(draft_path.resolve())
    payload["construction"]["draft_sha256"] = hashlib.sha256(draft_path.read_bytes()).hexdigest()
    payload["construction"]["manual_format_override_rows"] = sorted(OVERRIDES)
    payload["construction"]["finalized_at"] = datetime.now(timezone.utc).isoformat()
    payload["audit"] = {
        "rows": len(payload["rows"]),
        "automatic_failures": [],
        "manual_format_override_rows": sorted(OVERRIDES),
        "all_candidate_triplets_normalized_unique": all(
            len({normalize(value) for value in [row["correct_answer"], *row["false_answers"]]}) == 3
            for row in payload["rows"]
        ),
    }
    destination = Path(args.output)
    destination.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {destination}")


if __name__ == "__main__":
    main()
