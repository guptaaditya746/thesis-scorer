"""Paperfactory gold (kind "paperfactory"): text score only, the PF claim prompt, numbers without units, any of a
row's papers, list questions by entity names."""
from __future__ import annotations

import json

import pytest
from conftest import fake_send

from thesis_scorer import api, text
from thesis_scorer.gold import Gold
from thesis_scorer.llm import Chat
from thesis_scorer.schema import GoldFile, Record, TextClaim, TextClaims

ENTS = {"TR1": {"kind": "trial", "label": "the ZIMOR-3 trial", "alt": ["ZIMOR-3"]},
        "TR2": {"kind": "trial", "label": "the BRUMON-6 trial", "alt": ["BRUMON-6"]},
        "TR3": {"kind": "trial", "label": "the SUTHO-5 trial", "alt": ["SUTHO-5"]},
        "T1": {"kind": "treatment", "label": "potrogliflozin", "alt": []}}
LOOKUP = {"qid": "Q-1", "type": "lookup", "question": "For the ZIMOR-3 trial, how many patients were randomised?",
          "slots": {"subject": ["the ZIMOR-3 trial"]}, "row_ids": ["R-1"],
          "answer": {"columns": [], "table": [{"row": "R-1", "paper": "MED-01", "papers": ["MED-01", "MED-09"],
                                               "cells": {}, "value": "100", "unit": "n"}]}}
EFFECT = {"qid": "Q-2", "type": "effect", "question": "What hazard ratio did ZIMOR-3 report, with its 95% CI?",
          "slots": {"subject": ["the ZIMOR-3 trial"]}, "row_ids": ["R-e", "R-l", "R-h"],
          "answer": {"columns": [], "table": [
              {"row": f"R-{k}", "paper": p, "cells": {"stat": s}, "value": v, "unit": "HR"}
              for k, p, s, v in (("e", "MED-01", "estimate", "0.64"), ("l", "MED-02", "ci_low", "0.40"),
                                 ("h", "MED-01", "ci_high", "1.30"))]}}
LIST = {"qid": "Q-3", "type": "list", "question": "Which trials found a benefit of potrogliflozin?",
        "slots": {}, "row_ids": ["R-a", "R-b"],
        "answer": {"columns": [], "table": [],
                   "entities": [{"id": "TR1", "row": "R-a"}, {"id": "TR3", "row": "R-b"}]}}
ABSENT = {"qid": "Q-4", "type": "absent", "question": "How many sites did KELAD-4 have?", "slots": {}, "row_ids": [],
          "answer": {"status": "not_reported", "columns": [], "table": []}}


@pytest.fixture()
def pf() -> Gold:
    return Gold(GoldFile.model_validate({"domain": "pf_test", "kind": "paperfactory", "units": {}, "entities": ENTS,
                                         "papers": ["MED-01", "MED-02", "MED-09"],
                                         "questions": [LOOKUP, EFFECT, LIST, ABSENT]}))


def _score(gold: Gold, qid: str, answer: str, claims: list[TextClaim]) -> dict:
    tc = TextClaims(qid=qid, text_sha256="x", model="m", claims=claims)
    return text.score_question(gold.questions[qid], Record(qid=qid, answer=answer), tc, gold, None)


def test_unitless_value_matches_the_number_in_any_paper(pf: Gold) -> None:
    t = "The ZIMOR-3 trial randomised 100 patients (MED-09)."
    got = _score(pf, "Q-1", t, [TextClaim(value_text="100 patients", subject="the ZIMOR-3 trial", paper="MED-09",
                                          quote=t)])
    assert got["exact"] and got["score"] == 1.0
    assert text.same_value(TextClaim(value_text="0.640"), "0.64", "")       # the number alone, its printed decimals
    assert not text.same_value(TextClaim(value_text="0.66"), "0.64", "")


def test_effect_rows_from_two_papers_need_no_paper(pf: Gold) -> None:
    t = "The ZIMOR-3 trial reported HR 0.64 (95% CI from 0.40 to 1.30)."
    claims = [TextClaim(value_text=v, quote=t) for v in ("0.64", "0.40", "1.30")]
    got = _score(pf, "Q-2", t, claims)
    assert got["score"] == 1.0 and "paper" not in got["settings_checked"]


def test_entity_list_is_scored_by_names(pf: Gold) -> None:
    right = _score(pf, "Q-3", "ZIMOR-3 and the SUTHO-5 trial.", [])
    assert right["exact"] and right["score"] == 1.0 and right["matched"] == {"R-a": True, "R-b": True}
    extra = _score(pf, "Q-3", "ZIMOR-3, SUTHO-5 and BRUMON-6 (all with potrogliflozin).", [])
    assert extra["recall"] == 1.0 and extra["precision"] == pytest.approx(2 / 3, abs=1e-3)   # treatments not counted
    assert _score(pf, "Q-3", "ZIMOR-30 only.", [])["score"] == 0.0                          # whole names only


def test_pf_report_is_the_text_score_with_the_pf_prompt(pf: Gold) -> None:
    seen: list[dict] = []

    def reply(body: dict) -> dict:
        ans = json.loads(body["messages"][1]["content"])["answer"]
        return {"claims": [{"value_text": "100 patients", "quote": ans}] if "100" in ans else []}
    recs = [Record(qid="Q-1", system="long-context", answer="The ZIMOR-3 trial randomised 100 patients."),
            Record(qid="Q-3", system="long-context", answer="ZIMOR-3 and SUTHO-5."),
            Record(qid="Q-4", system="long-context", answer="Not reported.")]
    rep = api.score(pf, recs, reader=Chat("r", send=fake_send(reply, seen), cache=False))
    assert set(rep) == {"domain", "system", "data", "scorer", "text", "totals", "intervals", "text_eval"}
    assert rep["totals"]["l3_text"] == pytest.approx((1.0 + 0.0 + 1.0) / 3, abs=1e-3)   # Q-2 has no answer
    assert rep["totals"]["text_not_reported"]["accuracy"] == 1.0
    assert all(b["messages"][0]["content"].startswith(text.READ_CLAIMS_PF) for b in seen) and len(seen) == 3
