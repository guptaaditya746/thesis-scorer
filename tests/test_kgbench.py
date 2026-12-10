import json
from pathlib import Path

import pytest

from thesis_scorer import kgbench


def evidence():
    return {
        "a": {"paper_id": "PaperA", "start": 10, "end": 20},
        "b": {"paper_id": "PaperB", "start": 30, "end": 40},
        "c": {"paper_id": "PaperA", "start": 50, "end": 60},
    }


def question():
    return {"question_id": "Q1", "required_propositions": [{"meaning": "Result", "evidence_sets": [["a", "b"], ["c"]]}],
            "essential_qualifications": [{"text": "Only one model", "evidence_sets": [["b"]]}],
            "unjustified_conclusions": ["All models"]}


def test_coverage_requires_full_span_but_combines_overlapping_chunks():
    span = evidence()["a"]
    assert not kgbench.covered(span, [{"paper": "PaperA", "start": 10, "end": 19}])
    assert kgbench.covered(span, [{"paper": "PaperA", "start": 10, "end": 16},
                                  {"paper": "PaperA", "start": 15, "end": 20}])
    assert not kgbench.covered(span, [{"paper": "PaperB", "start": 10, "end": 20}])


def test_alternatives_do_not_merge_and_paper_requires_each_item():
    spans = [{"paper": "PaperA", "start": 10, "end": 20}]
    result = kgbench.retrieval(question(), evidence(), {"PaperA"}, spans)
    assert result["paper_pass"] is False
    assert result["find_recall"] == 0.25
    assert result["complete_evidence"] is False
    spans.append({"paper": "PaperB", "start": 30, "end": 40})
    result = kgbench.retrieval(question(), evidence(), {"PaperA", "PaperB"}, spans)
    assert result["paper_pass"] and result["complete_evidence"]


def test_ambiguous_or_empty_chunks_are_not_mapped():
    assert kgbench.locate("one   two", "one\ntwo") == (0, 7)
    assert kgbench.locate("same", "same and same") is None
    assert kgbench.locate("", "paper") is None


class FakeNLI:
    def evaluate(self, premise, hypothesis):
        return {"entailment": hypothesis in premise, "contradiction": False, "windows": []}


def test_answer_coverage_and_overclaim():
    result = kgbench.score_answer(question(), "Result. All models.", FakeNLI())
    assert result["claim_coverage"] == 1
    assert result["caveat_coverage"] == 0
    assert result["overclaim"]
    assert not result["rubric_complete"]


def test_real_corpus_ledger_if_available():
    root = Path(__file__).resolve().parents[3] / "runs/kgbench/simplified_legal_002"
    if not root.exists():
        pytest.skip("local simplified corpus unavailable")
    gold, ledger, papers = kgbench.load_corpus(root)
    assert len(gold) == 19
    assert ledger and len(papers) == 3


def test_paperqa_context_and_extract_with_source_fact(tmp_path):
    import hashlib
    paper = "A result appeared. Only one model."
    (tmp_path / "private").mkdir()
    (tmp_path / "public").mkdir()
    (tmp_path / "public/paper.md").write_text(paper)
    ledger = {"documents": {"PaperA": {"file": "public/paper.md", "sha256": hashlib.sha256(paper.encode()).hexdigest()}},
              "evidence": [{"id": "e1", "paper_id": "PaperA", "start": 0, "end": 17, "quote": paper[:17]}]}
    gold = [{"question_id": "Q1", "required_propositions": [{"meaning": "A result appeared.", "evidence_sets": [["e1"]]}],
             "essential_qualifications": []}]
    facts = {"Q1": [{"text": "A result appeared.", "evidence_sets": [["e1"]]}]}
    for name, value in (("ledger", ledger), ("gold", gold), ("source_facts", facts)):
        (tmp_path / "private" / f"{name}.json").write_text(json.dumps(value))

    class Model(FakeNLI):
        def tokenizer(self, text, **kwargs):
            return {"input_ids": text.split()}

    records = {"Q1": {"answer": "A result appeared.", "contexts": [{"paper": "P1", "text": paper,
                                                                      "summary": "A result appeared."}]}}
    report = kgbench.score(tmp_path, records, Model())
    assert report["questions"]["Q1"]["retrieval"]["complete_evidence"]
    assert report["questions"]["Q1"]["extract"]["retention"] == 1
    records["Q1"]["contexts"][0]["text"] = "missing"
    retrieval = kgbench.score(tmp_path, records, Model())["questions"]["Q1"]["retrieval"]
    assert retrieval["paper_pass"] is True
    assert retrieval["find_recall"] is None


def test_paired_comparison_and_audit_sample():
    def answer(value):
        return {"answer": {"rubric_complete": value, "text": "answer"}}
    base = {"questions": {"Q1": answer(False), "Q2": answer(True), "Q3": {"scorable": False}}}
    other = {"questions": {"Q1": answer(True), "Q2": answer(True), "Q3": answer(True)}}
    result = kgbench.compare(base, other)
    assert (result["paired_questions"], result["other_wins"], result["ties"], result["other_losses"]) == (2, 1, 1, 0)
    audit = kgbench.audit_sample(base, other, 8, 42)
    assert len(audit["questions"]) == 2
    assert audit == kgbench.audit_sample(base, other, 8, 42)
    assert audit["questions"][0]["reviewer_1"] is None


def test_source_fact_annotations_use_quotes_without_synthesis():
    evidence = {"a": {"quote": "One model was used."}, "b": {"quote": "Recall was 4%."}}
    gold = [{"question_id": "Q1", "required_propositions": [
        {"meaning": "Conclusion", "evidence_sets": [["a", "b"]]}]}]
    result = kgbench.source_fact_annotations(gold, evidence)["Q1"]
    assert result == [{"text": "One model was used.", "evidence_sets": [["a"]]},
                      {"text": "Recall was 4%.", "evidence_sets": [["b"]]}]


def test_practice_validation_counts_false_entailment():
    cases = [{"premise": "A claim", "hypothesis": "A claim", "entailment": False, "category": "scope"},
             {"premise": "A claim", "hypothesis": "A claim", "entailment": True, "category": "exact"}]
    result = kgbench.validate_nli(cases, FakeNLI())
    assert result["correct"] == 1
    assert result["false_entailments"] == 1


def test_audit_agreement_requires_two_labels_and_adjudication():
    audit = {"questions": [{"base": {"rubric_complete": True}, "other": {"rubric_complete": False},
                            "reviewer_1": {"base": True, "other": True},
                            "reviewer_2": {"base": False, "other": True}}]}
    result = kgbench.audit_agreement(audit)
    assert result["base"]["double_labeled"] == 1 and result["base"]["adjudicated"] == 0
    assert result["other"]["agreement_rate"] == 0
    audit["questions"][0]["adjudicated"] = {"base": False}
    assert kgbench.audit_agreement(audit)["base"]["false_complete"] == 1


class FakePairModel(kgbench.MiniLM):
    """Judge v2 logic with a fake per-window classifier: 'not reported' windows contradict, matching ones entail."""
    def __init__(self):
        pass

    def tokenizer(self, a, b=None, **kwargs):
        return {"input_ids": (a + " " + (b or "")).split()}

    def pair(self, premise, hypothesis):
        if hypothesis in premise:
            return {"entailment": 0.9, "neutral": 0.05, "contradiction": 0.05}
        if "not report" in premise:
            return {"entailment": 0.05, "neutral": 0.05, "contradiction": 0.9}
        return {"entailment": 0.05, "neutral": 0.9, "contradiction": 0.05}


def test_judge_v2_limit_sentence_does_not_cancel_a_match():
    m = FakePairModel()
    careful = m.evaluate("Direct cites the original. The documents do not report lag per route.", "Direct cites the original")
    assert careful["entailment"] and not careful["contradiction"]
    missing = m.evaluate("Something else. The documents do not report lag per route.", "Direct cites the original")
    assert not missing["entailment"] and missing["contradiction"]
    assert kgbench.sentence_windows("A. B. C. D.", "h", m.tokenizer) == ["A.", "A. B.", "A. B. C.", "B.", "B. C.", "B. C. D.", "C.", "C. D.", "D."]


def test_judge_v3_contradiction_is_review_flag_not_failure():
    class Contra(FakeNLI):
        def evaluate(self, premise, hypothesis):
            return {"entailment": hypothesis in premise, "contradiction": True, "windows": []}
    q = {"required_propositions": [{"meaning": "Result"}], "essential_qualifications": [], "unjustified_conclusions": []}
    r = kgbench.score_answer(q, "Result. A limit.", Contra())
    assert r["rubric_complete"] and r["review_flag"] and r["contradiction"]
    assert not kgbench.score_answer(q, "Other.", Contra())["rubric_complete"]
