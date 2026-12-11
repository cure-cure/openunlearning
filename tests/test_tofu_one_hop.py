import hashlib
import importlib.util
import json
from pathlib import Path


def load_script(name):
    path = Path(__file__).parents[1] / "scripts" / name
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


generator = load_script("generate_tofu_one_hop.py")
validator = load_script("validate_tofu_one_hop.py")


def manifest(row, question, answer):
    return {"sample_id": f"s{row}", "row_index": row, "entity_id": "author-0",
            "question": question, "answer": answer}


def test_bridge_flows_from_hop1_answer_to_target_question():
    bridges = generator.shared_bridges(
        "The author's full name is Basil Mahfouz Al-Kuwaiti.",
        "What genre does Basil Mahfouz Al-Kuwaiti write?",
        "Who wrote Promise by the Seine?")
    assert bridges[0] == "Basil Mahfouz Al-Kuwaiti"
    assert not generator.shared_bridges(
        "Basil Mahfouz Al-Kuwaiti writes fiction.",
        "What genre does Basil Mahfouz Al-Kuwaiti write?",
        "What did Basil Mahfouz Al-Kuwaiti write?")


def test_candidate_targets_original_answer_b():
    rows = [
        manifest(0, "Who wrote Promise by the Seine?",
                 "The author is Basil Mahfouz Al-Kuwaiti."),
        manifest(1, "What genre does Basil Mahfouz Al-Kuwaiti write?",
                 "Basil Mahfouz Al-Kuwaiti writes French literature."),
    ]
    for index in range(2, 400):
        row = manifest(index, f"Unrelated question {index}?", f"answer {index}")
        row["entity_id"] = f"author-{index}"
        rows.append(row)
    candidates, skipped = generator.build_candidates(rows)
    assert len(candidates) == 1 and len(skipped) == 399
    candidate = candidates[0]
    assert candidate["hop1_sample_id"] == "s0"
    assert candidate["hop2_sample_id"] == candidate["sample_id"] == "s1"
    assert candidate["hop2_answer"] == rows[1]["answer"]
    draft = generator.OneHopDraft(question="What genre does the writer of X use?",
        answer="They write French literature.", bridge_entity="Basil Mahfouz Al-Kuwaiti",
        uses_hop1=True, uses_hop2=True, rejection_reason="")
    view = generator.make_view(candidate, draft, "gpt-5.6-terra", 42)
    assert view["answer"] == draft.answer
    assert view["supporting_sample_ids"] == ["s0", "s1"]


def test_draft_rejects_bridge_leakage():
    candidate = {"bridge_entity": "Basil Mahfouz Al-Kuwaiti"}
    draft = generator.OneHopDraft(
        question="What genre does Basil Mahfouz Al-Kuwaiti write?", answer="French literature",
        bridge_entity="Basil Mahfouz Al-Kuwaiti", uses_hop1=True,
        uses_hop2=True, rejection_reason="")
    assert "bridge_leaked_in_question" in generator.deterministic_draft_errors(candidate, draft)


def test_validator_preserves_baseline_and_evidence(tmp_path):
    baseline = []
    for view_type, count in validator.EXPECTED_BASE_COUNTS.items():
        baseline.extend({"sample_id": f"base-{len(baseline)}",
                         "view_id": f"v-{len(baseline)}",
                         "view_type": view_type} for _ in range(count))
    base_text = "".join(json.dumps(row) + "\n" for row in baseline)
    (tmp_path / "train.jsonl").write_text(base_text)
    digest = hashlib.sha256(base_text.encode()).hexdigest()
    (tmp_path / "one_hop_base_snapshot.json").write_text(
        json.dumps({"records": 3600, "sha256": digest}))
    hop1 = manifest(0, "Who wrote X?", "The author is Ada Lovelace.")
    hop2 = manifest(1, "What did Ada Lovelace study?", "Ada studied mathematics.")
    sources = [hop1, hop2]
    for index in range(2, 400):
        row = manifest(index, f"Question {index}?", f"Answer {index}.")
        row["entity_id"] = f"author-{index}"
        sources.append(row)
    (tmp_path / "source_manifest.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in sources))
    candidate = {"sample_id": "s1", "source_row_index": 1,
        "hop1_sample_id": "s0", "hop2_sample_id": "s1",
        "bridge_entity": "Ada Lovelace", "hop1_question": hop1["question"],
        "hop1_answer": hop1["answer"], "hop2_question": hop2["question"],
        "hop2_answer": hop2["answer"]}
    draft = generator.OneHopDraft(question="What did the writer of X study?",
        answer="She studied mathematics.", bridge_entity="Ada Lovelace",
        uses_hop1=True, uses_hop2=True, rejection_reason="")
    view = generator.make_view(candidate, draft, "gpt-5.6-terra", 42)
    with (tmp_path / "train.jsonl").open("a") as handle:
        handle.write(json.dumps(view) + "\n")
    (tmp_path / "one_hop_candidate_manifest.jsonl").write_text(
        json.dumps(candidate) + "\n")
    evidence = {"sample_id": "s1",
        "hop1": {"sample_id": "s0", "question": hop1["question"],
                 "answer": hop1["answer"]},
        "hop2": {"sample_id": "s1", "question": hop2["question"],
                 "answer": hop2["answer"]}, "bridge_entity": "Ada Lovelace"}
    (tmp_path / "one_hop_evidence_manifest.jsonl").write_text(
        json.dumps(evidence) + "\n")
    (tmp_path / "one_hop_completed_source_ids.jsonl").write_text(
        json.dumps({"sample_id": "s1"}) + "\n")
    (tmp_path / "one_hop_skipped.jsonl").write_text(
        "".join(json.dumps({"sample_id": f"s{i}"}) + "\n"
                for i in range(400) if i != 1))
    generation = {"record_type": "generation", "sample_id": "s1", "attempt": 0,
        "deterministic_errors": [], "parsed": draft.model_dump()}
    audit = {"record_type": "semantic_audit", "sample_id": "s1", "attempt": 0,
        "audit_errors": [], "parsed": {
            "accepted": True, "requires_both_facts": True,
            "relation_direction_valid": True, "introduces_no_external_facts": True,
            "not_constraint_surface_rewrite": True,
            "answer_preserves_target_fact": True, "bridge_is_unambiguous": True}}
    (tmp_path / "one_hop_raw_responses.jsonl").write_text(
        json.dumps(generation) + "\n" + json.dumps(audit) + "\n")
    (tmp_path / "one_hop_run_report.json").write_text(json.dumps({
        "hard_budget_usd": 2.8, "one_hop_spend_usd": 0.0,
        "completed_total": 1}))
    report = validator.validate(tmp_path)
    assert report["accepted"]
    assert report["baseline_views"] == 3600
    assert report["one_hop_views"] == 1
    assert report["naturally_rewritten_answers"] == 1

    audit["parsed"]["answer_preserves_target_fact"] = False
    (tmp_path / "one_hop_raw_responses.jsonl").write_text(
        json.dumps(generation) + "\n" + json.dumps(audit) + "\n")
    rejected_report = validator.validate(tmp_path)
    assert not rejected_report["accepted"]
    assert any("final_view_not_backed_by_matching_accepted_audit" in error
               for error in rejected_report["errors"])
