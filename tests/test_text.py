"""L3-text (text.py): claims kept only when their quote and value are in the text; matching needs the value, the
subject and every setting the targets differ on; text scores merge into the report. The reader is faked."""
from __future__ import annotations

import json
from pathlib import Path

from conftest import fake_send

from thesis_scorer import api, text
from thesis_scorer.gold import Gold
from thesis_scorer.llm import Chat
from thesis_scorer.schema import FindHit, Passage, Record, TextClaim, TextClaims


def _claim(value: str, quote: str, **kw) -> TextClaim:
    return TextClaim(value_text=value, quote=quote, **kw)


def test_check_drops_claims_not_in_the_text(gold: Gold) -> None:
    t = "At week 12, X lowered HbA1c by 0.52 percentage points (P-1)."
    assert text.check(_claim("lowered HbA1c by 0.52 percentage points", t), t) is None
    assert text.check(_claim("0.61 percentage points", "lowered by 0.61 percentage points"), t) \
        == "quote is not in the answer text"
    assert text.check(_claim("0.61 pp", t), t) == "value_text is not in its quote"
    assert text.check(_claim("week", "At week"), t) == "value_text holds no number"


def test_same_value_reads_direction_words_and_percent(gold: Gold) -> None:
    pp = text.PP
    q = "X lowered HbA1c by 0.52 percentage points at week 12 and by 0.54 at week 24."
    assert text.same_value(_claim("0.54", q), "-0.54", pp)         # sign and unit from its sentence
    assert not text.same_value(_claim("0.54", "X: 0.54 at 12 mg and 2 kg"), "-0.54", pp)
    assert text.same_value(_claim("lowered HbA1c by 0.52 percentage points", ""), "-0.52", pp)
    assert text.same_value(_claim("-0.52%", ""), "-0.52", pp)
    assert not text.same_value(_claim("-0.62 pp", ""), "-0.52", pp)


def _score(gold: Gold, qid: str, answer: str, claims: list[TextClaim], cannot: bool = False, citations=()) -> dict:
    rec = Record(qid=qid, system="paperqa2-rag", answer=answer, cannot_answer=cannot, citations=list(citations))
    tc = TextClaims(qid=qid, text_sha256="x", model="m", claims=claims)
    return text.score_question(gold.questions[qid], rec, tc, gold, None)


def test_lookup_needs_each_varying_setting(gold: Gold) -> None:
    q = "Veloranide 50 mg lowered HbA1c by 0.52 percentage points at week 12 and by 0.54 percentage points at week 24."
    both = [_claim("lowered HbA1c by 0.52 percentage points", q, subject="Veloranide", time_point="week 12"),
            _claim("0.54 percentage points", q, subject="Veloranide", time_point="week 24")]
    got = _score(gold, "Q-med-p1", q, both)
    assert got["score"] == 1.0 and got["exact"] and got["settings_checked"] == ["time_point"]
    swapped = [_claim("lowered HbA1c by 0.52 percentage points", q, subject="Veloranide", time_point="week 24")]
    assert _score(gold, "Q-med-p1", q, swapped)["score"] == 0.0     # right number, wrong time point
    q2 = q.replace("Veloranide", "Kavolemin")                       # same numbers, another drug
    other = [_claim("lowered HbA1c by 0.52 percentage points", q2, subject="Kavolemin", time_point="week 12")]
    assert _score(gold, "Q-med-p1", q2, other)["score"] == 0.0
    one = _score(gold, "Q-med-p1", q, both[:1])
    assert one["recall"] == 0.5 and one["precision"] == 1.0 and not one["exact"]


def test_not_reported_and_list(gold: Gold) -> None:
    right = _score(gold, "Q-med-p12", "I cannot answer.", [], cannot=True)
    assert right["score"] == 1.0 and not right["hallucination"]
    wrong = _score(gold, "Q-med-p12", "It changed by -0.4 mmol/L.",
                   [_claim("-0.4 mmol/L", "It changed by -0.4 mmol/L.")])
    assert wrong["score"] == 0.0 and wrong["hallucination"]
    papers = {r["paper"] for r in gold.questions["Q-med-p2"]["answer"]["table"]}
    t = "Studies: " + ", ".join(sorted(papers))
    assert _score(gold, "Q-med-p2", t, [])["score"] == 1.0
    assert _score(gold, "Q-med-p2", t + ", P-med-01", [])["precision"] < 1.0


def _baseline(gold: Gold) -> dict[str, Record]:
    """A text-only system: Q-med-p1 found and answered, Q-med-p12 cannot answer, Q-med-p2 failed (no record)."""
    fid = gold.questions["Q-med-p1"]["row_ids"][0]
    s, e = gold.spans(fid)[0]
    paper = gold.facts[fid]["paper"]
    answer = ("Veloranide 50 mg lowered HbA1c by 0.52 percentage points at week 12 and by 0.54 "
              f"percentage points at week 24 versus placebo ({paper}).")
    return {"Q-med-p1": Record(qid="Q-med-p1", system="paperqa2-rag", answer=answer, citations=[paper],
                               find=[FindHit(paper=paper, passages=[Passage(start=s - 10, end=e + 10)])]),
            "Q-med-p12": Record(qid="Q-med-p12", system="paperqa2-rag", answer="I cannot answer.", cannot_answer=True,
                                find=[])}


def test_text_only_run_merges_text_scores_and_resolves_blame(gold: Gold, tmp_path: Path) -> None:
    seen: list[dict] = []

    def reply(body: dict) -> dict:
        ans = json.loads(body["messages"][1]["content"])["answer"]
        if "cannot" in ans:
            return {"claims": []}
        return {"claims": [{"value_text": "lowered HbA1c by 0.52 percentage points", "quote": ans,
                            "subject": "Veloranide", "time_point": "week 12"}]}
    reader = Chat("reader-m", send=fake_send(reply, seen), cache=False)
    judge = Chat("judge-m", send=fake_send(lambda b: {"verdict": "matches", "reason": ""}), cache=False)
    qids = ["Q-med-p1", "Q-med-p12", "Q-med-p2"]
    ev = api.score(gold, _baseline(gold), qids, reader=reader, judge=judge, claims_dir=tmp_path)
    tq = ev["text"]["questions"]
    assert tq["Q-med-p1"]["recall"] == 0.5 and tq["Q-med-p12"]["score"] == 1.0
    assert tq["Q-med-p2"]["missing"] == "no answer"
    assert ev["system"] == "paperqa2-rag" and ev["totals"]["l3"] is None and ev["totals"]["advisor"] is None
    assert ev["totals"]["l3_text"] == ev["text"]["totals"]["l3_text"] and ev["text_eval"]["version"] == "text-2"
    assert ev["text_eval"]["reader"] == "reader-m" and ev["text_eval"]["judge"] == "judge-m"
    q1 = ev["questions"]["Q-med-p1"]
    assert q1["l3_text"]["score"] == tq["Q-med-p1"]["score"] and q1["facts"][0]["l1"] is True
    blames = [f["blame"] for f in q1["facts"]]
    assert "unscored" not in blames and "none" in blames and ev["totals"]["blame"]["unscored"] == 0
    assert ev["questions"]["Q-med-p2"]["missing_files"] == ["find.jsonl", "answer_text.json"]
    assert (tmp_path / "Q-med-p1" / "claims.json").is_file() and len(seen) == 2
    q = json.loads(seen[0]["messages"][1]["content"])
    assert set(q) == {"question", "answer"} and q["question"]                # the question text the systems got
    api.score(gold, _baseline(gold), qids, reader=reader, judge=judge, claims_dir=tmp_path)
    assert len(seen) == 2                                     # claims.json reused for the same text and model


def test_unreadable_claims_reply_gives_no_claims(gold: Gold) -> None:
    reader = Chat("m", send=fake_send(lambda b: "no json here"), cache=False)
    tc = text.read_claims("q", "It fell by 0.5 kg.", reader, "Q")
    assert tc.claims == [] and tc.dropped == [{"claim": None, "why": "unreadable reply"}] and reader.calls == 2


def test_totals_type_mean_and_not_reported_by_level() -> None:
    """25 Nov 2026: every type counts the same in l3_text_type_mean; not-reported accuracy split easy / hard."""
    from thesis_scorer.text import _totals
    golds = {"a": {"type": "lookup"}, "b": {"type": "lookup"}, "c": {"type": "absent"},
             "d": {"type": "absent", "spec": {"level": "hard"}}}
    qs = {"a": {"score": 1.0, "exact": True, "hallucination": None},
          "b": {"score": 0.0, "exact": False, "hallucination": None},
          "c": {"score": 1.0, "exact": True, "hallucination": False},
          "d": {"score": 0.0, "exact": False, "hallucination": True}}
    t = _totals(qs, golds)
    assert t["l3_text"] == 0.5                       # answerable questions only, as before
    assert t["l3_text_type_mean"] == 0.5             # lookup 0.5, absent 0.5
    assert t["text_not_reported"]["accuracy_by_level"] == {"easy": 1.0, "hard": 0.0}
