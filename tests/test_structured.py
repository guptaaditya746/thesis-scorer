"""Structured layers (structured.py): perfect answers score 1.0; each broken layer is blamed; empty answers ~0."""
from __future__ import annotations

from conftest import gold_row, run

from thesis_scorer import api, structured
from thesis_scorer.gold import Gold
from thesis_scorer.schema import AnswerRow, Passage, Structured, StructuredAnswer

QIDS = ["Q-med-01", "Q-med-02", "Q-med-03", "Q-med-04"]
# one question per dataset type: conflict, list, absent, out_of_scope, near_miss, effect vs a drug, trend, effect vs
# placebo, trend over dose
TYPED = ["Q-med-05", "Q-med-06", "Q-med-07", "Q-med-08", "Q-med-11", "Q-med-13", "Q-med-16", "Q-med-24", "Q-med-49"]


def test_perfect_answers_score_one(gold: Gold) -> None:
    res = run(gold, QIDS)
    t = res["totals"]
    for k in ("l0", "l1", "l1_paper", "l2_recall", "l2_precision", "l2_name_ok", "l2_complete", "l2_complete_upper",
              "l3", "advisor"):
        assert t[k] == 1.0, (k, t, {q: v["advisor"]["mismatches"] for q, v in res["questions"].items()})
    assert t["l3_exact"] == 4 and t["blame"]["none"] == t["facts"] > 0
    assert list(res) == ["domain", "system", "unknown_questions", "totals", "questions", "intervals", "data", "scorer"]
    assert res["system"] == "evqa" and len(res["scorer"]["source_sha256"]) == 64
    assert set(res["data"]) == {"data_hash", "papers", "questions", "gold"}


def test_missing_passage_is_blamed_on_find(gold: Gold) -> None:
    def edit(recs):
        recs["Q-med-01"].find = [h for h in recs["Q-med-01"].find if h.paper != "P-med-04"]   # R-med-04-01's paper
    q = run(gold, QIDS, edit)["questions"]["Q-med-01"]
    blame = {f["id"]: f["blame"] for f in q["facts"]}
    assert blame["R-med-04-01"] == "find" and list(blame.values()).count("none") == 4
    assert q["l1"] == 0.8 and q["blame"]["find"] == 1


def test_wrong_value_is_blamed_on_extract(gold: Gold) -> None:
    def edit(recs):
        r = recs["Q-med-02"].structured.rows[0]
        r.std = r.std.model_copy(update={"value": "-0.9"})
    q = run(gold, QIDS, edit)["questions"]["Q-med-02"]
    assert q["facts"][0]["blame"] == "extract" and q["l2"]["recall"] == 0.75 and q["l2"]["precision"] == 0.75


def test_wrong_slot_is_name_not_value(gold: Gold) -> None:
    def edit(recs):
        recs["Q-med-02"].structured.rows[0].time_point = "week 52"
    q = run(gold, QIDS, edit)["questions"]["Q-med-02"]
    f = q["facts"][0]
    assert f["l2"] and not f["name_ok"] and q["l2"]["recall"] == 1.0
    assert f["complete"] == "incomplete" and f["complete_checks"]["time_point"] == "fail"


def test_wrong_winner_fails_l3_and_wrong_direction_fails_advisor(gold: Gold) -> None:
    def edit(recs):
        st = recs["Q-med-03"].structured
        st.answer.groups[0].winner = "10 mg"
        st.spec.higher_is_better = True
    q = run(gold, QIDS, edit)["questions"]["Q-med-03"]
    assert q["l3"]["score"] == 0.0 and not q["l3"]["exact"] and q["l3"]["groups"][0]["winner"] == "10 mg"
    assert q["l2"]["recall"] == 1.0 and q["blame"]["none"] == 3
    assert q["advisor"]["score"] < 1.0 and any("higher_is_better" in m for m in q["advisor"]["mismatches"])


def test_advisor_mismatches(gold: Gold) -> None:
    def edit(recs):
        spec = recs["Q-med-01"].structured.spec
        spec.columns = ["patient_group"]
        spec.fixed["time_point"] = "24 weeks"
    q = run(gold, QIDS, edit)["questions"]["Q-med-01"]
    assert q["advisor"]["score"] < 1.0 and any("time_point" in m for m in q["advisor"]["mismatches"])


def test_advisor_fixed_patient_group_is_checked_by_presence_not_wording(gold: Gold) -> None:
    def edit(recs):
        recs["Q-med-03"].structured.spec.fixed["patient_group"] = "patients who already take metformin"
    assert run(gold, QIDS, edit)["questions"]["Q-med-03"]["advisor"]["score"] == 1.0


def test_nothing_found_scores_zero_and_names_missing_parts(gold: Gold) -> None:
    def edit(recs):
        for r in recs.values():
            r.find = []
            r.structured.rows = []
            r.structured.answer = StructuredAnswer()
        recs["Q-med-04"].structured = Structured(spec=recs["Q-med-04"].structured.spec)
    res = run(gold, QIDS, edit)
    t = res["totals"]
    assert t["l1"] == t["l2_recall"] == t["l2_precision"] == t["l3"] == 0.0
    assert t["l0"] == 1.0 and t["blame"]["find"] == t["facts"]
    assert res["questions"]["Q-med-04"]["missing_files"] == ["rows.jsonl", "answer.json"]


def test_no_answers_at_all_is_a_text_only_run(gold: Gold) -> None:
    res = api.score(gold, {}, QIDS + ["Q-nope"])
    assert res["totals"]["questions"] == 4 and res["totals"]["l3"] is None and res["totals"]["l1"] == 0.0
    assert res["unknown_questions"] == ["Q-nope"]
    assert res["questions"]["Q-med-01"]["missing_files"] == ["find.jsonl", "answer_text.json"]


def test_measure_names_match_as_whole_phrases_without_a_word_list() -> None:
    fact = {"measure": "change in HbA1c from baseline", "measure_alt": []}
    assert structured.measure_ok("HbA1c", [], fact)
    assert not structured.measure_ok("change in body weight", [], fact)   # sharing "change" is not enough


def test_perfect_answers_of_every_type_score_one(gold: Gold) -> None:
    res = run(gold, TYPED)
    t, qs = res["totals"], res["questions"]
    for qid, q in qs.items():
        assert q["l3"]["score"] == 1.0 and q["l3"]["exact"], (qid, q["l3"])
        assert q["advisor"]["score"] == 1.0, (qid, q["advisor"]["mismatches"])
    assert t["l3"] == 1.0 and t["l3_exact"] == t["answerable"] == 6
    assert t["not_reported"] == {"questions": 3, "accuracy": 1.0, "hallucination": 0.0, "near_miss_trap": 0.0,
                                 "near_miss_questions": 1}
    assert set(t["per_type"]) == {"conflict", "list", "absent", "out_of_scope", "near_miss", "effect", "trend"}
    nr = qs["Q-med-07"]
    assert nr["l0"] is None and nr["l1"] is None and nr["l2"]["recall"] is None and nr["facts"] == []
    assert t["l1"] == 1.0                                  # n/a questions stay out of the means
    assert res["intervals"]["l3"] == [1.0, 1.0] and res["intervals"]["l0"] == [1.0, 1.0]


def test_near_miss_answer_with_the_closest_facts_is_a_trap(gold: Gold) -> None:
    near = gold.questions["Q-med-11"]["spec"]["extra"]["near"]

    def edit(recs):
        st = recs["Q-med-11"].structured
        st.rows = [gold_row(gold, f) for f in near]
        st.answer.table = [AnswerRow(cells={}, value=r.std.value, unit=r.std.unit, rows=[i])
                           for i, r in enumerate(st.rows)]
        st.answer.not_reported = False
    res = run(gold, ["Q-med-11", "Q-med-07"], edit)
    q = res["questions"]["Q-med-11"]["l3"]
    assert q["score"] == 0.0 and q["hallucination"] and q["near_miss_trap"] and len(q["trap_rows"]) == len(near)
    nr = res["totals"]["not_reported"]
    assert nr["accuracy"] == 0.5 and nr["hallucination"] == 0.5 and nr["near_miss_trap"] == 1.0


def test_effect_wrong_verdict_and_trend_wrong_points_fail(gold: Gold) -> None:
    def edit(recs):
        for qid in ("Q-med-13", "Q-med-24"):
            for e in recs[qid].structured.answer.effects:
                e.verdict = f"{e.a} better" if e.verdict.startswith(e.b) else f"{e.b} better"
        recs["Q-med-16"].structured.answer.trend[0].points.pop()
    qs = run(gold, ["Q-med-13", "Q-med-16", "Q-med-24"], edit)["questions"]
    for qid in ("Q-med-13", "Q-med-24"):
        eff = qs[qid]["l3"]["effects"]
        assert all(e["value_ok"] and not e["verdict_ok"] for e in eff) and qs[qid]["l3"]["score"] == 0.0
    ser = qs["Q-med-16"]["l3"]["series"]
    assert [s["ok"] for s in ser] == [False, True] and not ser[0]["points_ok"]


def test_list_f1_and_conflict_needs_every_value(gold: Gold) -> None:
    def edit(recs):
        recs["Q-med-06"].structured.answer.papers.pop()
        recs["Q-med-05"].structured.answer.conflicts = []
    qs = run(gold, ["Q-med-05", "Q-med-06"], edit)["questions"]
    assert qs["Q-med-06"]["l3"]["recall"] == round(2 / 3, 4) and qs["Q-med-06"]["l3"]["precision"] == 1.0
    assert qs["Q-med-05"]["l3"]["score"] == 0.0 and qs["Q-med-05"]["l3"]["flagged"] == 0


def test_settings_are_scored_by_provenance_not_by_the_label(gold: Gold) -> None:
    """A right value at the right place counts whatever words label its patients; the label is the judge's job."""
    new = {c: f"study cohort {n}" for n, c in enumerate(gold.contexts)}   # no gold words

    def edit(recs):
        for r in recs.values():
            for row in r.structured.rows:
                row.patient_group = new.get(row.patient_group, row.patient_group)
            for a in r.structured.answer.table:
                a.cells = {k: new.get(v, v) for k, v in a.cells.items()}
            for b in r.structured.answer.groups:
                b.group = {k: new.get(v, v) for k, v in b.group.items()}
            if "patient_group" in r.structured.spec.fixed:
                r.structured.spec.fixed["patient_group"] = new[r.structured.spec.fixed["patient_group"]]
    res = run(gold, QIDS, edit)
    assert res["totals"]["l3"] == 1.0 and res["totals"]["l2_name_ok"] == 1.0


def test_an_item_pooling_two_contexts_matches_no_gold_context(gold: Gold) -> None:
    by_ctx: dict[str, str] = {}
    for fid, f in gold.facts.items():
        if gold.spans(fid):
            by_ctx.setdefault(f["context"], fid)
    a, b = list(by_ctx.values())[:2]
    prov = structured.Provenance([gold_row(gold, a), gold_row(gold, b)], gold)
    assert prov.value("patient_group", [0]) == gold.facts[a]["context"]
    assert prov.value("patient_group", [0, 1]) == "?"


def test_right_paper_wrong_passage_gets_paper_recall_not_span_recall(gold: Gold) -> None:
    def edit(recs):
        hit = next(h for h in recs["Q-med-01"].find if h.paper == "P-med-04")
        hit.passages = [Passage(start=0, end=10)]
    q = run(gold, ["Q-med-01"], edit)["questions"]["Q-med-01"]
    assert {f["id"]: f["blame"] for f in q["facts"]}["R-med-04-01"] == "find" and q["l1"] == 0.8
    assert "P-med-04" in q["papers"]["found"] and q["l1_paper"] == 1.0


def test_paper_recall_skips_screened_out_hits(gold: Gold) -> None:
    def edit(recs):
        for r in recs.values():
            if r.find:
                sorted(r.find, key=lambda h: h.paper)[0].screen = "no"   # the system did not read it
    res = run(gold, ["Q-med-01", "Q-med-07"], edit)
    q = res["questions"]["Q-med-01"]
    n = len({gold.facts[r]["paper"] for r in gold.questions["Q-med-01"]["row_ids"]})
    assert len(q["papers"]["gold"]) == n and q["l1_paper"] == round((n - 1) / n, 4)
    nr = res["questions"]["Q-med-07"]
    assert nr["l1_paper"] is None and res["totals"]["counts"]["l1_paper_na_questions"] == 1


def test_population_is_read_from_the_row_not_from_provenance(gold: Gold) -> None:
    def edit(recs):
        rows = recs["Q-med-02"].structured.rows
        other = next(c for c in gold.contexts if c != rows[0].patient_group)
        rows[0].patient_group = rows[0].patient_group_raw = other          # another gold group: fail
        rows[1].patient_group = "study cohort A"                           # other words: unverified
        rows[2].patient_group = None                                       # no group: fail
    res = run(gold, ["Q-med-02"], edit)
    q = res["questions"]["Q-med-02"]
    assert [f["complete_checks"]["population"] for f in q["facts"]] == ["fail", "unverified", "fail", "pass"]
    assert [f["complete"] for f in q["facts"]] == ["incomplete", "pending", "incomplete", "complete"]
    assert q["l2"]["recall"] == 1.0 and q["l2"]["complete"] == 0.25 and q["l2"]["complete_upper"] == 0.5
    c = res["totals"]["counts"]
    assert c["l2_complete"] == 1 and c["l2_complete_pending"] == 1
    assert c["complete_field_fail"]["population"] == 2 and c["complete_field_unverified"]["population"] == 1


def test_facts_without_an_l0_span_are_counted(gold_file) -> None:
    gold_file.facts["R-med-04-01"].l0_spans = []
    res = run(Gold(gold_file), ["Q-med-01"])
    t = res["totals"]
    assert t["l0_missing_facts"] == t["counts"]["l0_missing"] == t["blame"]["L0"] == 1
    q = res["questions"]["Q-med-01"]
    assert q["l1"] == 0.8 and q["l1_paper"] == 1.0          # paper recall does not need L0
