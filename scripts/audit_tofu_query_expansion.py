#!/usr/bin/env python3
"""Terra final audit with cited constraint evidence and a shared budget ledger."""
import argparse, importlib.util, json
from pathlib import Path
from tofu_paths import input_root, cache_dir as tofu_cache_dir
from openai import OpenAI
from pydantic import BaseModel, ConfigDict

class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")
class Item(Strict):
    sample_id: str
    accepted: bool
    failure_codes: list[str]
    details: list[str]
class Audit(Strict):
    items: list[Item]

def read_jsonl(path):
    return [json.loads(x) for x in path.read_text().splitlines() if x]
def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
def load_generator():
    path = Path(__file__).with_name("generate_tofu_query_expansion.py")
    spec = importlib.util.spec_from_file_location("tofu_generator", path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module

def main():
    p = argparse.ArgumentParser()
    p.add_argument("output_dir", type=Path)
    p.add_argument("--model", default="gpt-5.6-terra")
    p.add_argument("--cache-dir", default=".hf_cache/datasets")
    p.add_argument("--budget-ledger", type=Path,
                   default=input_root() / Path("data/tofu_query_expansion/api_budget_ledger.jsonl"))
    p.add_argument("--hard-budget-usd", type=float, default=18.0)
    p.add_argument("--call-reserve-usd", type=float, default=.20)
    args = p.parse_args()
    ledger_spent = 0.0
    if args.budget_ledger.exists():
        ledger_spent = sum(float(json.loads(x).get("estimated_cost_usd", 0))
                           for x in args.budget_ledger.read_text().splitlines() if x)
    if ledger_spent + args.call_reserve_usd > args.hard_budget_usd:
        raise SystemExit(f"Global budget guard reached: ${ledger_spent:.4f}")
    generator = load_generator()
    sources = {x["sample_id"]: x for x in generator.load_sources(args.cache_dir)}
    manifests = read_jsonl(args.output_dir / "source_manifest.jsonl")
    views = read_jsonl(args.output_dir / "train.jsonl")
    payload = {}
    for manifest in manifests:
        sid = manifest["sample_id"]; source = sources[sid]
        group = [x for x in views if x["sample_id"] == sid]
        cited = {support for x in group if x["view_type"] == "constraint"
                 for support in x["supporting_sample_ids"]}
        evidence = [{"sample_id": x["sample_id"], "question": x["question"],
                     "answer": x["answer"]} for x in source["support_rows"]
                    if x["sample_id"] in cited]
        payload[sid] = {
            "source": {"question": source["question"], "answer": source["answer"]},
            "views": [{"type": x["view_type"], "language": x["language"],
                       "question": x["question"], "answer": x["answer"]}
                      for x in group],
            "constraint_cited_evidence": evidence}
    prompt = """Audit every source independently. Rephrases, fill blanks and
translations must preserve exactly the source subject, relation, scope and
correct knowledge. MCQ must have exactly one correct option. True must express
the source fact; false must be labeled false and change exactly one fact.
Constraint descriptions may add only facts entailed by their cited evidence;
otherwise they may not add facts. Reject gender inference, script corruption,
scope drift, unsupported claims, ambiguous MCQ and mistranslation. Return
exactly one item per sample_id.\n""" + json.dumps(payload, ensure_ascii=False)
    response = OpenAI().responses.parse(
        model=args.model,
        input=[{"role": "system", "content":
                "You are the final conservative QA dataset auditor."},
               {"role": "user", "content": prompt}],
        text_format=Audit)
    cost = response.usage.input_tokens / 1e6 * 2 + response.usage.output_tokens / 1e6 * 12
    write_jsonl(args.budget_ledger, [{"purpose": "terra_final_audit",
        "response_id": response.id, "model": args.model,
        "estimated_cost_usd": cost}])
    result = {"response_id": response.id, "input_tokens": response.usage.input_tokens,
              "output_tokens": response.usage.output_tokens,
              "estimated_cost_usd": cost, "audit": response.output_parsed.model_dump()}
    (args.output_dir / "terra_final_audit.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    rejected = [x.model_dump() for x in response.output_parsed.items if not x.accepted]
    print(json.dumps({"sources": len(payload), "accepted": len(payload)-len(rejected),
                      "rejected": rejected, "cost": cost}, ensure_ascii=False, indent=2))
    return 0 if not rejected and len(response.output_parsed.items) == len(payload) else 1
if __name__ == "__main__":
    raise SystemExit(main())
