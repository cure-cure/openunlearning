#!/usr/bin/env python3
import argparse, hashlib, json
from pathlib import Path

def main():
    root = Path(__file__).resolve().parents[1]
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, default=root/"data/tofu_query_expansion/formal_200_v1/train.jsonl")
    p.add_argument("--output-dir", type=Path, default=root/"data/tofu_query_expansion/klue_forget05_v1")
    a = p.parse_args(); rows = [json.loads(x) for x in a.source.read_text().splitlines() if x.strip()]
    rows = [dict(x) for x in rows if x.get("source_dataset_config")=="forget10_perturbed" and x.get("view_type")=="rephrase" and int(x.get("view_ordinal",-1))==0 and 200<=int(x.get("source_row_index",-1))<400]
    rows.sort(key=lambda x:int(x["source_row_index"]))
    assert len(rows)==200 and [int(x["source_row_index"]) for x in rows]==list(range(200,400))
    for x in rows:
        old=int(x["source_row_index"]); new=old-200; h=hashlib.sha256((x["question"]+x["answer"]).encode()).hexdigest()
        x.update(source_dataset_config="forget05_perturbed", source_row_index=new, sample_id=f"forget05_perturbed:{new}:{h}", migration={"from":"forget10_perturbed","old_row":old})
    a.output_dir.mkdir(parents=True, exist_ok=True)
    (a.output_dir/"train.jsonl").write_text("".join(json.dumps(x,ensure_ascii=False,sort_keys=True)+"\n" for x in rows))
    (a.output_dir/"migration_audit.json").write_text(json.dumps({"schema":"tofu-klue-forget05-v1","rows":200,"source_rows":[200,399],"target_rows":[0,199],"negative_config":"forget05_perturbed","excludes":["TA","UA+","SA","MA-test"]},indent=2)+"\n")
if __name__=="__main__": main()
