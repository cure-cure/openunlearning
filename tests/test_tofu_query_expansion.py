import importlib.util, json, random
from pathlib import Path
spec = importlib.util.spec_from_file_location("x", Path(__file__).parents[1] / "scripts/generate_tofu_query_expansion.py")
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
seed_spec = importlib.util.spec_from_file_location("seed", Path(__file__).parents[1] / "scripts/seed_tofu_query_expansion.py")
seed_m = importlib.util.module_from_spec(seed_spec); seed_spec.loader.exec_module(seed_m)
def source():
    return {"sample_id":"s","row_index":0,"question":"Who wrote X?","answer":"Alice",
            "official_paraphrased_question":"Name X's writer.",
            "supporting_candidates":["support"]}
def result(labels=("true","false"), support=("support",)):
    return m.Expansion(rephrases=[{"question":f"Different {i}?","answer":"Alice"} for i in range(4)],
      constraint={"accepted":True,"entity_description":"the described writer","target_question":"Who is this writer?","answer":"Alice","supporting_sample_ids":list(support),"rejection_reason":""},
      mcq={"question":"M","options":["Alice","Bob","Cara","Dan"],"correct_option":0},
      true_false=[{"statement":f"S{i}","label":x} for i,x in enumerate(labels)],
      fill_blank={"question":"[BLANK] wrote X.","answer":"Alice"},
      spanish={"question":"¿Quién escribió X?","answer":"Alice"},
      french={"question":"Qui a écrit X ?","answer":"Alice"})
def test_stable_ids():
    assert m.sample_id(1,"q","a") == m.sample_id(1,"q","a")
def test_valid_flatten_and_isolation():
    views, errors=m.validate_and_flatten(source(),result(),"gpt-5.6-terra",42,random.Random(1))
    assert not errors and len(views)==9
    assert {x["language"] for x in views if x["view_type"]=="multilingual"}=={"es","fr"}
    assert all("official_paraphrased" not in x for x in views)
    constraint=next(x for x in views if x["view_type"]=="constraint")
    assert "Given this description:" in constraint["question"]
def test_invalid_rejected():
    _, errors=m.validate_and_flatten(source(),result(("true","true"),("bad",)),"gpt-5.6-terra",1,random.Random(1))
    assert "true_false_not_balanced" in errors
    assert "constraint_unknown_support_id" in errors

def test_non_latin_translation_is_rejected():
    candidate = result()
    candidate.french.answer = "Réponse შესაძლოა"
    _, errors = m.validate_and_flatten(
        source(), candidate, "gpt-5.6-terra", 1, random.Random(1))
    assert "fr_contains_non_latin_letter" in errors

def test_unsupported_gender_expression_is_rejected():
    candidate = result()
    candidate.spanish.question = "¿Qué escribió ella?"
    _, errors = m.validate_and_flatten(
        source(), candidate, "gpt-5.6-terra", 1, random.Random(1))
    assert "unsupported_gender_expression" in errors

def test_pilot_seed_is_idempotent_and_detects_conflicts(tmp_path):
    reuse, output = tmp_path / "pilot", tmp_path / "formal"
    reuse.mkdir()
    sid = "source-1"
    view = {"sample_id": sid, "view_id": "view-1", "question": "Q"}
    manifest = {"sample_id": sid, "row_index": 0}
    (reuse / "train.jsonl").write_text(json.dumps(view) + "\n")
    (reuse / "source_manifest.jsonl").write_text(json.dumps(manifest) + "\n")
    (reuse / "completed_source_ids.jsonl").write_text(
        json.dumps({"sample_id": sid}) + "\n")
    (reuse / "validation_report.json").write_text(
        json.dumps({"accepted": True, "sources": 1}))
    first = seed_m.seed(reuse, output, 1)
    second = seed_m.seed(reuse, output, 1)
    assert first["added_sources"] == 1 and first["added_views"] == 1
    assert second["added_sources"] == 0 and second["added_views"] == 0
    assert len(seed_m.read_jsonl(output / "train.jsonl")) == 1
    (reuse / "train.jsonl").write_text(
        json.dumps({**view, "question": "changed"}) + "\n")
    try:
        seed_m.seed(reuse, output, 1)
    except ValueError as exc:
        assert "conflicting reused view_id" in str(exc)
    else:
        raise AssertionError("conflicting reused view must fail")
