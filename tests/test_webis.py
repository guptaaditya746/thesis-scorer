"""Webis gold (kind "webis"): gold from the paper-factory export (tests/data/webis, made once by
`python -m paperfactory.export` on its hand-made 2-paper fixture), code checks per type, the cited-papers mark,
not-reported rules, baselines, and the Claude-gateway routing. Model replies are faked."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from conftest import DATA, fake_send

from thesis_scorer import api, baselines, cli, llm, text, webis
from thesis_scorer.gold import Gold
from thesis_scorer.llm import Chat
from thesis_scorer.schema import GoldFile, Record

W = DATA / "webis"


@pytest.fixture()
def gold() -> Gold:
    return Gold(GoldFile.model_validate(webis.gold_file(W / "dataset", W / "seed")))


def reader(replies: dict[str, object]) -> Chat:
    """A fake reader: the reply for a prompt (keyed by the prompt's first line) built from the answer text."""
    def reply(body: dict) -> object:
        system = body["messages"][0]["content"]
        answer = json.loads(body["messages"][1]["content"])["answer"]
        for key, r in replies.items():
            if system.startswith(key):
                return r(answer) if callable(r) else r
        raise AssertionError(system[:60])
    return Chat(llm.HAIKU, send=fake_send(reply), cache=False)


def claims(*vals: str):
    return lambda ans: {"claims": [{"value_text": v, "quote": ans} for v in vals if v in ans]}


VALUES, EFFECT, NR = (webis.READ_VALUES.splitlines()[0], webis.READ_EFFECT.splitlines()[0],
                      webis.READ_NOT_REPORTED.splitlines()[0])


def test_gold_file_from_the_export(gold: Gold) -> None:
    assert gold.is_webis and gold.papers == ["P1", "P2"] and gold.file.writers == ["claude-haiku-5-5"]
    assert gold.facts["R1"]["value"] == "0.672" and gold.facts["R1"]["subject"] == "FlexRank"
    assert gold.questions["Q2"]["answer"]["counts"]["improves"] == 2
    assert gold.questions["Q3"]["spec"] == {"near": "R5"}
    assert [q.qid for q in GoldFile.model_validate(webis.gold_file(W / "dataset", W / "seed", "locked")).questions] \
        == ["Q2", "Q3"]


def test_right_answers_score_with_checks_and_citations(gold: Gold) -> None:
    recs = [Record(qid="Q1", system="s", answer="FlexRank reaches an nDCG@10 of 0.672 on TREC DL 2019 (P1).",
                   citations=["P1"]),
            Record(qid="Q2", system="s", answer="Yes, FlexRank beats BM25 in both studies (P1, P2)."),
            Record(qid="Q3", system="s", answer="None of the papers reports nDCG@10 for FlexRank on Robust04.")]
    chat = reader({VALUES: claims("0.672"),
                   EFFECT: lambda a: {"direction": "higher", "improves": 2, "quote": a},
                   NR: lambda a: {"says_not_reported": True, "quote": a}})
    rep = api.score(gold, recs, reader=chat)
    t = rep["totals"]
    assert t["all"]["right"] == 3 and t["all"]["interval"] == [0.2924, 1.0]          # Clopper-Pearson, 3 of 3
    assert t["checks"]["effect_direction"]["right"] == 1 and t["checks"]["study_counts"]["right"] == 1
    assert rep["questions"]["Q2"]["score"] == 1.0 and t["effect_score"]["mean"] == 1.0   # no test: direction = 1.0
    assert rep["questions"]["Q2"]["cited"] == {"precision": 1.0, "recall": 1.0, "f1": 1.0, "named": ["P1", "P2"],
                                               "gold": ["P1", "P2"]}
    assert t["cited"]["f1"] == 1.0 and rep["models"]["same_model"] and "same model" in rep["models"]["note"]
    assert "\n".join(webis.summary(rep)).count("[") >= 5


def test_wrong_counts_verdict_and_uncited(gold: Gold) -> None:
    def eff(a: str) -> dict:
        return {"direction": "higher", "improves": 1, "no_difference": 1, "quote": a}
    rec = Record(qid="Q2", answer="FlexRank helps in one study (P1); the other shows no difference.")
    rep = api.score(gold, [rec], ["Q2"], reader=reader({EFFECT: eff}))
    q = rep["questions"]["Q2"]
    # study counts are a side check now: the score uses direction (and significance) only
    assert q["checks"] == {"effect_direction": True, "study_counts": False} and q["right"] and q["score"] == 1.0
    assert q["cited"]["recall"] == 0.5 and q["cited"]["precision"] == 1.0
    made_up = reader({EFFECT: {"direction": "higher", "improves": 2, "quote": "not in the answer"}})
    q = api.score(gold, [rec], ["Q2"], reader=made_up)["questions"]["Q2"]
    assert not q["checks"]["effect_direction"] and "quote is not in the answer" in q["dropped"][0]


def test_not_reported_needs_the_words_and_no_value(gold: Gold) -> None:
    bait = Record(qid="Q3", answer="Not reported; P2 only gives MRR@10 (0.512) on Robust04.")
    chat = reader({VALUES: claims("0.512"), NR: lambda a: {"says_not_reported": True, "quote": a}})
    q = api.score(gold, [bait], ["Q3"], reader=chat)["questions"]["Q3"]
    assert q["said_not_reported"] and q["stated_values"] == 1 and not q["right"] and q["bait"]
    guess = Record(qid="Q3", answer="About 0.45.")
    q = api.score(gold, [guess], ["Q3"], reader=reader({VALUES: claims("0.45"), NR: {"says_not_reported": False}})
                  )["questions"]["Q3"]
    assert not q["right"] and not q["bait"]


def test_best_trend_list_by_code(gold: Gold) -> None:
    g = {"qid": "X", "type": "best", "row_ids": [],
         "answer": {"winner": "E1", "value": 0.689, "runner_up": "E2", "papers": ["P2"]}}
    rec = Record(qid="X", answer="FlexRank is best (P2).")
    rd = {"dropped": [], "values": None, "best": {"winner": "FlexRank", "quote": rec.answer}}
    assert webis.score_question(g, rec, rd, gold)["right"]
    rd["best"]["winner"] = "BM25"
    assert not webis.score_question(g, rec, rd, gold)["right"]
    g = {"qid": "Y", "type": "trend", "row_ids": [], "answer": {"direction": "up", "papers": ["P1", "P2"]}}
    assert webis.score_question(g, rec, {"dropped": [], "trend": {"direction": "up", "quote": "x"}}, gold)["right"]
    g = {"qid": "Z", "type": "list", "row_ids": [], "answer": {"entities": ["E3", "E4"], "papers": ["P2"]}}
    q = webis.score_question(g, Record(qid="Z", answer="TREC DL 2019 and Robust04."), {"dropped": []}, gold)
    assert q["right"] and q["f1"] == 1.0
    q = webis.score_question(g, Record(qid="Z", answer="DL19 only."), {"dropped": []}, gold)   # alias counts
    assert not q["right"] and q["entities"] == ["E3"]


def test_baselines(gold: Gold) -> None:
    qs = [{"qid": q.qid, "question": q.question} for q in gold.file.questions]
    nr = baselines.always_not_reported(qs)
    rep = api.score(gold, nr, reader=reader({VALUES: {"claims": []}, EFFECT: {"direction": "not_stated"},
                                             NR: lambda a: {"says_not_reported": True, "quote": a}}))
    assert rep["totals"]["not_reported"]["right"] == 1 and rep["totals"]["answerable"]["right"] == 0
    seen: list[dict] = []
    chat = Chat(llm.HAIKU, send=fake_send(lambda b: {"answer": "I do not know FlexRank.", "not_reported": True},
                                          seen), cache=False)
    recs = baselines.no_papers(qs, chat)
    assert [r.system for r in recs] == ["no-papers"] * 3 and all(r.cannot_answer for r in recs)
    assert all("P1" not in b["messages"][1]["content"] for b in seen) and seen[0]["model"] == "claude-haiku-5-5"


def test_agreement(gold: Gold) -> None:
    rep = {"questions": {"Q1": {"right": True}, "Q2": {"right": False}, "Q3": {"right": True}}}
    got = webis.agreement(rep, {"Q1": True, "Q2": True})
    assert got["right"] == 1 and got["n"] == 2 and got["disagree"] == ["Q2"] and got["missing"] == ["Q3"]


def test_claude_models_go_to_the_gateway(monkeypatch) -> None:
    assert text.READER == text.JUDGE == llm.HAIKU
    monkeypatch.delenv("CLAUDE_GATEWAY_URL", raising=False)
    monkeypatch.setenv("LITELLM_BASE_URL", "http://qwen:1/v1")
    assert llm.base_url_for("claude-haiku-5-5") == "http://127.0.0.1:4199/v1"
    assert llm.base_url_for("orch-model") == "http://qwen:1/v1"


def test_cli_webis_flow(tmp_path: Path, capsys, monkeypatch) -> None:
    g = tmp_path / "gold.json"
    assert cli.main(["webis-gold", str(W / "dataset"), str(W / "seed"), "--out", str(g)]) == 0
    a = tmp_path / "nr.jsonl"
    assert cli.main(["baseline", "always-not-reported", str(g), "--out", str(a)]) == 0
    chat = reader({VALUES: {"claims": []}, EFFECT: {"direction": "not_stated"},
                   NR: lambda x: {"says_not_reported": True, "quote": x}})
    monkeypatch.setattr(cli, "Chat", lambda m: chat)
    capsys.readouterr()
    assert cli.main(["score", str(g), str(a), "--out", str(tmp_path / "r.json")]) == 0
    out = capsys.readouterr().out
    assert "not reported  1/1  [0.03, 1.00]" in out and "Clopper-Pearson" in out


@pytest.mark.parametrize("said, sig, gold_dir, score", [
    (("higher", "not_significant"), False, "higher", 1.0),    # "slightly higher but not significant"
    (("higher", "not_stated"), False, "higher", 0.5),         # "higher" only
    (("equal", "not_significant"), False, "higher", 0.5),     # "no difference": significance right, direction wrong
    (("equal", "not_significant"), False, "equal", 1.0),
    (("higher", "significant"), False, "higher", 0.5),
    (("lower", "significant"), True, "higher", 0.5),
    (("higher", "not_stated"), None, "higher", 1.0),          # no test in the gold: direction alone
    (("equal", "not_significant"), None, "higher", 0.0),
    (("not_stated", "not_stated"), True, "higher", 0.0),
])
def test_effect_scores_direction_and_significance_apart(said, sig, gold_dir, score) -> None:
    a = {"direction": gold_dir, "significant": sig, "delta": 0.005}
    parts = webis.effect_parts(a, {"direction": said[0], "significance": said[1]})
    assert parts["score"] == score


def test_effect_parts_in_a_report(gold: Gold) -> None:
    g = {"qid": "E", "type": "effect", "row_ids": [],
         "answer": {"direction": "higher", "significant": False, "delta": 0.005, "papers": ["P1"],
                    "studies": [{"study": "S1"}]}}
    rec = Record(qid="E", answer="Tuning helps a little (P1), but not significantly.")
    rd = {"dropped": [], "effect": {"direction": "higher", "significance": "not_significant", "quote": rec.answer}}
    q = webis.score_question(g, rec, rd, gold)
    assert q["right"] and q["score"] == 1.0 and q["checks"] == {"effect_direction": True, "significance": True}
    rd["effect"]["significance"] = "not_stated"
    q = webis.score_question(g, rec, rd, gold)
    assert not q["right"] and q["score"] == 0.5 and q["checks"]["significance"] is False
    t = webis.totals({"E": q})
    assert t["effect_score"]["mean"] == 0.5 and t["effect_score"]["n"] == 1


def test_old_gold_without_direction_reads_the_delta_sign() -> None:
    assert webis.gold_direction({"delta": -0.02}) == "lower" and webis.gold_direction({"delta": 0}) == "equal"


def test_conflict_needs_the_values_the_verdict_and_a_differing_setting(gold: Gold) -> None:
    g = {"qid": "C", "type": "conflict", "row_ids": ["R1", "R2"],
         "answer": {"values": [{"paper": "P1", "value": 0.672, "fact": "R1"}], "differs_in": ["depth", "tuning"],
                    "papers": ["P1"]}}
    rec = Record(qid="C", answer="No: 0.672 (P1) at depth 100 versus 0.701 when tuned.")
    vals = text.read_claims("q", rec.answer, reader({VALUES: claims("0.672")}), "C", webis.READ_VALUES)

    def rd(agreement: str, settings: list[str]) -> dict:
        return {"dropped": [], "values": vals, "conflict": {"agreement": agreement, "settings": settings, "quote": ""}}
    q = webis.score_question(g, rec, rd("disagree", ["tuned vs default"]), gold)
    assert q["right"] and q["settings_matched"] == ["tuning"]
    q = webis.score_question(g, rec, rd("not_stated", []), gold)          # values alone no longer pass
    assert not q["right"] and q["checks"] == {"value": True, "agreement": False, "setting": False}
    q = webis.score_question(g, rec, rd("disagree", ["publication year"]), gold)
    assert not q["right"] and not q["checks"]["setting"]
    assert webis.same_setting("candidate_depth", "retrieval depth") and not webis.same_setting("depth", "dataset")
    agreeing = {**g, "answer": {**g["answer"], "differs_in": []}}
    assert webis.score_question(agreeing, rec, rd("agree", []), gold)["right"]


def test_conflict_reading_quote_must_be_in_the_answer(gold: Gold) -> None:
    g = {**gold.questions["Q1"], "qid": "Q1", "type": "conflict"}
    rec = Record(qid="Q1", answer="Values: 0.672 (P1).")
    chat = reader({VALUES: claims("0.672"),
                   webis.READ_CONFLICT.splitlines()[0]: {"agreement": "disagree", "settings": ["depth"],
                                                          "quote": "made up"}})
    rd = webis.read(g, rec, chat)
    assert rd["conflict"]["agreement"] == "not_stated" and "quote is not in the answer" in rd["dropped"][0]
