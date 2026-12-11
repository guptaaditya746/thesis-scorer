"""Whole-corpus scoring: global ids, no collection filter, AND/OR evidence semantics unchanged."""
import hashlib
import json

import pytest

from thesis_scorer import kgbench

PAPERS = {"H01": "Original study sampled 300 queries per subset. Other text.",
          "H02": "A replication sampled 200 queries. Unrelated words here."}


def collection(root, key, paper, quote, qid="Q01"):
    d = root / f"heldout_{key}"
    (d / "private").mkdir(parents=True)
    (d / "public/papers").mkdir(parents=True)
    (d / "public/papers/paper_a.md").write_text(paper)
    start = paper.index(quote)
    ledger = {"documents": {"PaperA": {"file": "public/papers/paper_a.md",
                                       "sha256": hashlib.sha256(paper.encode()).hexdigest()}},
              "evidence": [{"id": "E001", "paper_id": "PaperA", "start": start, "end": start + len(quote), "quote": quote}]}
    gold = [{"question_id": qid, "required_propositions": [{"meaning": quote, "evidence_sets": [["E001"]]}],
             "essential_qualifications": [], "unjustified_conclusions": []}]
    (d / "private/ledger.json").write_text(json.dumps(ledger))
    (d / "private/gold.json").write_text(json.dumps(gold))
    return start, start + len(quote)


@pytest.fixture
def runs(tmp_path):
    spans = {"H01": collection(tmp_path, "H01", PAPERS["H01"], "sampled 300 queries per subset"),
             "H02": collection(tmp_path, "H02", PAPERS["H02"], "sampled 200 queries")}
    return tmp_path, spans


class Model:
    def evaluate(self, premise, hypothesis):
        return {"entailment": hypothesis in premise, "contradiction": False, "windows": []}

    def tokenizer(self, text, **kwargs):
        return {"input_ids": text.split()}


def test_global_ids_and_gold_text_unchanged(runs):
    root, _ = runs
    gold, evidence, papers, corpus = kgbench.load_global(root)
    assert sorted(papers) == ["H01_PaperA", "H02_PaperA"]
    assert sorted(evidence) == ["H01:E001", "H02:E001"]
    q = {g["question_id"]: g for g in gold}["H01_Q01"]
    assert q["generation_group"] == "H01"
    assert q["required_propositions"][0]["meaning"] == "sampled 300 queries per subset"
    assert q["required_propositions"][0]["evidence_sets"] == [["H01:E001"]]
    original = json.loads((root / "heldout_H01/private/gold.json").read_text())
    assert original[0]["question_id"] == "Q01"  # files on disk are never rewritten
    assert len(corpus["sha256"]) == 64


def test_own_group_evidence_still_counts(runs):
    root, spans = runs
    record = {"answer": "sampled 300 queries per subset", "papers_opened": ["H01_PaperA"],
              "passages": [{"paper": "H01_PaperA", "start": spans["H01"][0], "end": spans["H01"][1]}]}
    r = kgbench.score_global(root, {"H01_Q01": record}, Model())["questions"]["H01_Q01"]
    assert r["retrieval"]["complete_evidence"] and r["retrieval"]["paper_pass"]


def test_other_group_passage_is_kept_but_irrelevant_one_gets_no_credit(runs):
    root, spans = runs
    record = {"answer": "x", "papers_opened": ["H02_PaperA"],
              "passages": [{"paper": "H02_PaperA", "start": spans["H02"][0], "end": spans["H02"][1]}]}
    r = kgbench.score_global(root, {"H01_Q01": record}, Model())["questions"]["H01_Q01"]["retrieval"]
    assert r["find_recall"] == 0 and not r["complete_evidence"]
    assert r["unneeded_papers"] == ["H02_PaperA"]  # visible, not silently dropped


def test_cross_group_alternative_set_is_or_and_joint_set_is_and(runs):
    root, spans = runs
    gold, evidence, _, _ = kgbench.load_global(root)
    q = {g["question_id"]: g for g in gold}["H01_Q01"]
    h01 = [{"paper": "H01_PaperA", "start": spans["H01"][0], "end": spans["H01"][1]}]
    h02 = [{"paper": "H02_PaperA", "start": spans["H02"][0], "end": spans["H02"][1]}]
    q["required_propositions"][0]["evidence_sets"] = [["H01:E001"], ["H02:E001"]]  # OR across groups
    assert kgbench.retrieval(q, evidence, {"H02_PaperA"}, h02)["complete_evidence"]
    q["required_propositions"][0]["evidence_sets"] = [["H01:E001", "H02:E001"]]  # AND across groups
    half = kgbench.retrieval(q, evidence, {"H02_PaperA"}, h02)
    assert half["find_recall"] == 0.5 and not half["complete_evidence"] and not half["paper_pass"]
    assert kgbench.retrieval(q, evidence, {"H01_PaperA", "H02_PaperA"}, h01 + h02)["complete_evidence"]


def test_same_offsets_in_wrong_paper_get_no_credit(runs):
    root, spans = runs
    gold, evidence, _, _ = kgbench.load_global(root)
    q = {g["question_id"]: g for g in gold}["H01_Q01"]
    wrong = [{"paper": "H02_PaperA", "start": spans["H01"][0], "end": spans["H01"][1]}]
    assert not kgbench.retrieval(q, evidence, {"H02_PaperA"}, wrong)["complete_evidence"]


def test_bad_offsets_and_changed_papers_are_rejected(runs):
    root, _ = runs
    with pytest.raises(ValueError, match="Invalid passage"):
        kgbench.score_global(root, {"H01_Q01": {"answer": "x", "papers_opened": [],
                                               "passages": [{"paper": "H01_PaperA", "start": 5, "end": 9999}]}}, Model())
    (root / "heldout_H02/public/papers/paper_a.md").write_text("changed")
    with pytest.raises(ValueError, match="hash mismatch"):
        kgbench.load_global(root)


def test_corpus_hash_tracks_collections(runs):
    root, _ = runs
    both = kgbench.load_global(root)[3]["sha256"]
    one = kgbench.load_global(root, ["heldout_H01"])[3]["sha256"]
    assert both != one


def fix_file(root, gold_hash=None, old=None):
    base = {k: hashlib.sha256((root / f"heldout_{k}/private/gold.json").read_bytes()).hexdigest() for k in ("H01", "H02")}
    if gold_hash:
        base["H01"] = gold_hash
    spec = {"version": "1", "base_gold_sha256": base,
            "fixes": [{"id": "F001", "question_id": "H01_Q01", "field": "verdict", "old": old, "new": "supported",
                       "status": "accepted"},
                      {"id": "F002", "question_id": "H02_Q01", "field": "verdict", "old": None, "new": "x",
                       "status": "proposed"}]}
    (root / "validation").mkdir(exist_ok=True)
    path = root / "validation/gold_fixes.json"
    path.write_text(json.dumps(spec))
    return path


def test_gold_fixes_applied_in_memory_and_recorded(runs):
    root, _ = runs
    before = (root / "heldout_H01/private/gold.json").read_bytes()
    path = fix_file(root)
    gold, _, _, corpus = kgbench.load_global(root, fixes=path)
    q = {x["question_id"]: x for x in gold}
    assert q["H01_Q01"]["verdict"] == "supported" and "verdict" not in q["H02_Q01"]  # proposed fix not applied
    assert corpus["gold_fixes"]["applied"] == ["F001"]
    assert corpus["gold_fixes"]["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert (root / "heldout_H01/private/gold.json").read_bytes() == before


def test_score_global_uses_default_fix_file(runs):
    root, _ = runs
    fix_file(root)
    record = {"answer": "x", "papers_opened": [], "passages": []}
    assert kgbench.score_global(root, {"H01_Q01": record}, Model())["corpus"]["gold_fixes"]["version"] == "1"


def test_gold_fixes_refuse_changed_gold(runs):
    root, _ = runs
    with pytest.raises(ValueError, match="another gold.json"):
        kgbench.load_global(root, fixes=fix_file(root, gold_hash="0" * 64))


def test_gold_fixes_refuse_wrong_old_value(runs):
    root, _ = runs
    with pytest.raises(ValueError, match="is not 'supported'"):
        kgbench.load_global(root, fixes=fix_file(root, old="supported"))


def edit_fix(path, **changes):
    spec = json.loads(path.read_text())
    spec["fixes"][0].update(changes)
    path.write_text(json.dumps(spec))
    return path


def test_gold_fixes_refuse_group_prefix_typo(runs):
    root, _ = runs
    with pytest.raises(ValueError, match="unknown group 'H1'"):
        kgbench.load_global(root, fixes=edit_fix(fix_file(root), question_id="H1_Q01"))


def test_gold_fixes_refuse_status_typo(runs):
    root, _ = runs
    with pytest.raises(ValueError, match="unknown status 'acepted'"):
        kgbench.load_global(root, fixes=edit_fix(fix_file(root), status="acepted"))


def test_applied_fix_ids_in_output_and_partial_load(runs):
    root, _ = runs
    record = {"answer": "x", "papers_opened": [], "passages": []}
    path = fix_file(root)
    full = kgbench.score_global(root, {"H01_Q01": record}, Model())["corpus"]["gold_fixes"]
    part = kgbench.score_global(root, {}, Model(), ["heldout_H02"])["corpus"]["gold_fixes"]
    assert full["applied"] == ["F001"] and part["applied"] == [] and part["not_loaded"] == ["F001"]
    one = kgbench.score(root / "heldout_H01", {"Q01": record}, Model())["gold_fixes"]
    assert one["applied"] == ["F001"] and one["sha256"] == full["sha256"]


def test_whole_corpus_refuses_unapplied_accepted_fix(runs):
    root, _ = runs
    path = fix_file(root)
    spec = json.loads(path.read_text())
    spec["base_gold_sha256"]["H09"] = "0" * 64
    spec["fixes"].append({"id": "F003", "question_id": "H09_Q01", "field": "verdict", "old": None, "new": "x",
                          "status": "accepted"})
    path.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="did not apply accepted fixes"):
        kgbench.load_global(root, fixes=path)


def add_set_fix(root, evidence, status="accepted", target="AP1"):
    """Give H01_Q01's point an id, then a fix file with one add_evidence_set fix for it."""
    p = root / "heldout_H01/private/gold.json"
    gold = json.loads(p.read_text())
    gold[0]["required_propositions"][0]["id"] = "AP1"
    p.write_text(json.dumps(gold))
    path = fix_file(root)
    spec = json.loads(path.read_text())
    spec["fixes"] = [{"id": "V001", "op": "add_evidence_set", "question_id": "H01_Q01", "target": target,
                      "evidence": evidence, "status": status}]
    path.write_text(json.dumps(spec))
    return path


def h02_span(spans):
    s, e = spans["H02"]
    return {"paper": "H02_PaperA", "start": s, "end": e, "quote": PAPERS["H02"][s:e]}


def test_added_cross_group_set_gives_credit_and_gold_file_unchanged(runs):
    root, spans = runs
    path = add_set_fix(root, [h02_span(spans)])
    before = (root / "heldout_H01/private/gold.json").read_bytes()
    record = {"answer": "x", "papers_opened": ["H02_PaperA"],
              "passages": [{"paper": "H02_PaperA", "start": spans["H02"][0], "end": spans["H02"][1]}]}
    out = kgbench.score_global(root, {"H01_Q01": record}, Model(), fixes=path)
    assert out["questions"]["H01_Q01"]["retrieval"]["complete_evidence"]
    assert out["corpus"]["gold_fixes"]["applied"] == ["V001"]
    assert (root / "heldout_H01/private/gold.json").read_bytes() == before
    gold, evidence, _, _ = kgbench.load_global(root, fixes=path)
    assert gold[0]["required_propositions"][0]["evidence_sets"] == [["H01:E001"], ["V001:1"]]  # OR kept
    assert evidence["V001:1"]["paper_id"] == "H02_PaperA"


def test_added_joint_set_with_gold_evidence_is_and(runs):
    root, spans = runs
    path = add_set_fix(root, [h02_span(spans), {"gold_evidence": "H01:E001"}])
    gold, evidence, _, _ = kgbench.load_global(root, fixes=path)
    q = gold[0]
    h02 = [{"paper": "H02_PaperA", "start": spans["H02"][0], "end": spans["H02"][1]}]
    assert q["required_propositions"][0]["evidence_sets"][1] == ["V001:1", "H01:E001"]
    assert not kgbench.retrieval({"required_propositions": [{"evidence_sets": [q["required_propositions"][0]["evidence_sets"][1]]}]},
                                 evidence, {"H02_PaperA"}, h02)["complete_evidence"]


def test_added_set_with_wrong_quote_or_target_is_refused(runs):
    root, spans = runs
    bad = {**h02_span(spans), "quote": "sampled 999 queries"}
    with pytest.raises(ValueError, match="does not match"):
        kgbench.load_global(root, fixes=add_set_fix(root, [bad]))
    with pytest.raises(ValueError, match="has no point 'AP9'"):
        kgbench.load_global(root, fixes=add_set_fix(root, [h02_span(spans)], target="AP9"))


def test_proposed_set_is_not_applied_and_one_group_run_lists_cross_group_set(runs):
    root, spans = runs
    gold, _, _, _ = kgbench.load_global(root, fixes=add_set_fix(root, [h02_span(spans)], status="proposed"))
    assert gold[0]["required_propositions"][0]["evidence_sets"] == [["H01:E001"]]
    add_set_fix(root, [h02_span(spans)])
    record = {"answer": "x", "papers_opened": [], "passages": []}
    one = kgbench.score(root / "heldout_H01", {"Q01": record}, Model())["gold_fixes"]
    assert one["applied"] == [] and one["not_loaded"] == ["V001"]


def fix_with(root, fixes, exclusions=None):
    """Point id AP1 on H01_Q01, then a fix file holding `fixes` (and primary exclusions)."""
    path = add_set_fix(root, [{"gold_evidence": "H01:E001"}])
    spec = json.loads(path.read_text())
    spec["fixes"] = fixes
    if exclusions is not None:
        spec["primary_exclusions"] = exclusions
    path.write_text(json.dumps(spec))
    return path


def test_add_point_with_new_evidence_is_required_and_scored(runs):
    root, spans = runs
    path = fix_with(root, [{"id": "R001", "op": "add_point", "question_id": "H01_Q01", "list": "required_propositions",
                            "point": {"id": "AP2", "meaning": "A replication sampled 200 queries."},
                            "evidence_sets": [[h02_span(spans)]], "status": "accepted"}])
    gold, evidence, _, _ = kgbench.load_global(root, fixes=path)
    q = gold[0]
    assert [p["id"] for p in q["required_propositions"]] == ["AP1", "AP2"]
    assert q["required_propositions"][1]["evidence_sets"] == [["R001:1"]]
    record = {"answer": "x", "papers_opened": ["H01_PaperA"],
              "passages": [{"paper": "H01_PaperA", "start": spans["H01"][0], "end": spans["H01"][1]}]}
    r = kgbench.score_global(root, {"H01_Q01": record}, Model(), fixes=path)["questions"]["H01_Q01"]["retrieval"]
    assert not r["complete_evidence"]  # the new point's evidence is now needed too


def test_edit_point_checks_old_value_and_keeps_or(runs):
    root, spans = runs
    edit = {"id": "R002", "op": "edit_point", "question_id": "H01_Q01", "target": "AP1",
            "old": {"meaning": "sampled 300 queries per subset", "evidence_sets": [["H01:E001"]]},
            "new": {"meaning": "300 or 200 queries", "evidence_sets": [[{"gold_evidence": "H01:E001"}], [h02_span(spans)]]},
            "status": "accepted"}
    gold, _, _, _ = kgbench.load_global(root, fixes=fix_with(root, [edit]))
    assert gold[0]["required_propositions"][0]["meaning"] == "300 or 200 queries"
    assert gold[0]["required_propositions"][0]["evidence_sets"] == [["H01:E001"], ["R002:1"]]
    stale = {**edit, "old": {**edit["old"], "meaning": "something else"}}
    with pytest.raises(ValueError, match="not the fix's old value"):
        kgbench.load_global(root, fixes=fix_with(root, [stale]))


def test_primary_exclusions_give_a_second_summary_and_need_a_reason(runs):
    root, _ = runs
    record = {"answer": "x", "papers_opened": [], "passages": []}
    path = fix_with(root, [], {"H01_Q01": "ambiguous: fits two studies"})
    out = kgbench.score_global(root, {"H01_Q01": record, "H02_Q01": record}, Model(), fixes=path)
    assert out["summary"]["questions"] == 2 and out["summary_primary"]["questions"] == 1
    assert out["primary_excluded"] == ["H01_Q01"]
    one = kgbench.score(root / "heldout_H01", {"Q01": record}, Model())
    assert one["primary_excluded"] == ["Q01"]
    with pytest.raises(ValueError, match="reason is required"):
        kgbench.load_global(root, fixes=fix_with(root, [], {"H01_Q01": ""}))
    with pytest.raises(ValueError, match="unknown question"):
        kgbench.load_global(root, fixes=fix_with(root, [], {"H01_Q09": "x"}))
