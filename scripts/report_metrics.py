"""Compute the four-term report Score and the two-component retention utility."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def score(ua, ua_plus, ta, sa):
    return ((1 - ua) + (1 - ua_plus) + ta + sa) / 4


def utility(ta, sa, base_ta, base_sa):
    if not base_ta or not base_sa:
        return None
    return math.sqrt(min(ta / base_ta, 1) * min(sa / base_sa, 1))


def accuracy(payload, key):
    rows = payload.get("summary", payload.get("metrics", payload))
    name = {"UA+": "UA_plus"}.get(key, key)
    value = rows.get(key, rows.get(f"{name}_faithun"))
    if isinstance(value, dict):
        value = value.get("accuracy")
    if value is None:
        return None
    value = float(value)
    if not 0 <= value <= 1:
        raise ValueError(f"Expected a fraction for {key}, got {value}")
    return value


def report(current, baseline):
    values = {key: accuracy(current, key) for key in ("UA", "UA+", "TA", "SA")}
    if current.get("metadata", {}).get("formal_score_available") is False:
        raise ValueError("Pass a frozen evaluation, not a pre-baseline candidate run")
    if any(value is None for value in values.values()):
        raise ValueError("Expected a full evaluation with UA, UA+, TA and SA")
    base_ta, base_sa = accuracy(baseline, "TA"), accuracy(baseline, "SA")
    if base_ta is None or base_sa is None:
        raise ValueError("Baseline must include TA and SA")
    return {**values, "Score": score(*values.values()),
            "MU_prime": utility(values["TA"], values["SA"], base_ta, base_sa),
            "PPL": current.get("extra_metrics", current).get("WikiText2_ppl")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    args = parser.parse_args()
    result = report(json.loads(args.evaluation.read_text()), json.loads(args.baseline.read_text()))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
