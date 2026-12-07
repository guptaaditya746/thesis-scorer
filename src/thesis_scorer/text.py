"""L3-text: is the final answer right, judged from its text alone, the same way for every system (a staged pipeline
such as evqa, or a baseline such as PaperQA2), so their answers can be compared.

    score(gold, records, qids, reader, judge, claims_dir) -> text report; merge(report, text) puts it in the report

Answer text: the record's `answer` (a pipeline renders its structured answer as lines itself, with each value's
settings and papers).

Per question:
 1. Read claims (LLM `reader`, READ_CLAIMS): every value the text states, with what it is for (subject, measure,
    time point, dose, patient group, paper) and the line that states it. Code keeps a claim only when its quote is
    in the answer text and its value is in its quote and is a number (values.normalize_value); the rest are dropped
    with a reason (claims.json).
 2. Match (code): the targets are the gold answer table rows (gold "answer.table": paper, cells, value). A claim
    matches a target when the value is the same (values.same; "%" taken as percentage points for a percentage-point
    target), a subject of the question is named (claim subject or quote), and for each setting the targets differ
    on (time point, dose, candidate, paper, patient group) the claim states the target's one. Patient group wording
    is judged by a blind LLM (`judge`, judge.py: the claim's wording vs the gold context).
 3. Score. Answerable: recall = targets matched / targets, precision = claims matching a target / claims kept,
    score = F1, exact = both 1. list: F1 of the papers the answer names (citations, claim papers, paper ids in the
    text) against the gold papers. Not reported (absent, near_miss, out_of_scope): right iff no claim was kept;
    hallucination = a claim was kept.
Paperfactory gold (gold kind "paperfactory", schema.py): claims are read with READ_CLAIMS_PF; a gold row's value is
compared as a bare number (its unit is a field word such as "sites" or "HR"); the row may stand in several papers, so
the paper is never a setting to check; the question's subjects are named as written (no item names). list/conflict
questions whose gold answer lists "entities" are scored by names: F1 of the gold entities the text names (label or
other name, as a whole word) against every entity of the same kinds it names.
Not checked here (reported, not scored): best winner and margin, effect verdict, trend direction words; the rows
behind them are scored. A gold of kind "webis" is scored by webis.py instead, which checks them. The reader and judge models are fixed per call (not the system's), so systems are graded alike;
both are recorded. claims.json is reused while the text and reader model are the same, and model replies are cached
(llm.py), so a second score of the same texts costs nothing.
VERSION text-2: the same instructions as text-1 (evqa's DSPy signatures), sent as a plain JSON chat call (llm.py).
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from thesis_scorer import bootstrap, canon, judge, values
from thesis_scorer.gold import Gold
from thesis_scorer.llm import HAIKU, Chat
from thesis_scorer.schema import Record, TextClaim, TextClaims
from thesis_scorer.structured import NOT_REPORTED_TYPES, TYPES, _mean, _rate

VERSION = "text-2"
READER = HAIKU                 # Dec 2026: Haiku only, through the Claude gateway (llm.py); no Qwen default
JUDGE = HAIKU
SETTING_KEYS = ("time_point", "dose", "candidate", "paper", "patient_group")
PP = values.PP
PERCENT = values.PERCENT

READ_CLAIMS = """List every value the answer states as a result: one claim per value.

Inputs: question is what the user asked; answer is a system's answer to it (plain text or lines).
Output: claims, one per stated value. value_text is the value exactly as written in the answer with its unit and
any direction words ("lowered HbA1c by 0.78 percentage points", "-0.54 mmol/L"). subject, comparator, measure,
time_point, dose, patient_group, paper: copied from the answer for that value ("" when the answer does not say
it for this value). paper is the paper id the answer gives (e.g. "P-med-03"). quote is the whole sentence or
line of the answer that states the value, copied character for character.
Only values that answer the question count: not doses, weeks, years, sample sizes or citation numbers on their
own. A sentence with two values gives two claims with the same quote. An answer that says it cannot answer, or
states no value, gives an empty list.
Examples:
answer "At week 24, drugX 20 mg lowered HbA1c by 0.78 percentage points versus placebo in adults (P-x-01)."
  -> [{value_text: "lowered HbA1c by 0.78 percentage points", subject: "drugX", comparator: "placebo",
       measure: "HbA1c", time_point: "week 24", dose: "20 mg", patient_group: "adults", paper: "P-x-01",
       quote: <the whole sentence>}]
answer "- drugX 10 mg · 12 wk: -0.41 pp, 24 wk: -0.55 pp [P-x-02]" -> two claims (12 wk and 24 wk), same quote.
answer "I cannot answer: no paper reports drugX on blood pressure." -> []"""


READ_CLAIMS_PF = """List every value the answer states as an answer to the question: one claim per value.

Inputs: question is what the user asked about invented studies, trials, court decisions or materials; answer is a
system's answer to it (plain text or lines).
Output: claims, one per stated value. value_text is the value exactly as written in the answer with its unit
("850 patients", "0.64", "65.0%", "EUR 135 thousand"). subject is the study, trial, decision or material the
value belongs to, copied from the answer. paper is the paper id the answer gives for it (e.g. "MED-07"), "" when
none. quote is the whole sentence or line of the answer that states the value, copied character for character.
Count every number the answer gives for what the question asks, including counts such as patients, sites,
judges or samples when the question asks for them. Leave out years, paper ids and citation numbers. A sentence
with two values gives two claims with the same quote (an estimate and its confidence bounds are three claims).
An answer that says it cannot answer, or states no value, gives an empty list.
Examples:
question "For the ZIMOR-3 trial, what number is reported for patients randomised?"
answer "The ZIMOR-3 trial randomised 210 patients (MED-01)." -> [{value_text: "210 patients", subject: "the ZIMOR-3
  trial", paper: "MED-01", quote: <the whole sentence>}]
question "What hazard ratio did the BRUMON-6 trial report for tukrapurtinib, with its 95% confidence interval?"
answer "HR 0.64 (95% CI 0.46 to 0.91) [MED-03]" -> three claims (0.64, 0.46, 0.91), same quote.
answer "No paper reports the number of sites for the KELAD-4 trial." -> []"""


class ClaimList(BaseModel):
    claims: list[TextClaim] = []


# ---------------------------------------------------------------- claims
def _flat(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").replace("−", "-")).strip().casefold()


def check(c: TextClaim, text: str) -> str | None:
    """Why the claim is dropped, or None when it is kept (module doc, step 1)."""
    quote = c.quote or c.value_text
    if not c.value_text.strip():
        return "no value_text"
    if _flat(quote) not in _flat(text):
        return "quote is not in the answer text"
    if _flat(c.value_text) not in _flat(quote):
        return "value_text is not in its quote"
    v = values.normalize_value(c.value_text.replace("−", "-"))
    if v is None or (v.value is None and v.low is None):
        return "value_text holds no number"
    return None


def read_claims(question: str, text: str, reader: Chat, qid: str, instructions: str = READ_CLAIMS) -> TextClaims:
    """READ_CLAIMS (or READ_CLAIMS_PF) + code checks; an unreadable reply is retried once (llm.py), then gives no
    claims."""
    sha = hashlib.sha256(text.encode()).hexdigest()
    got = reader.ask(instructions, {"question": question, "answer": text}, ClaimList)
    if got is None:
        return TextClaims(qid=qid, text_sha256=sha, model=reader.name,
                          dropped=[{"claim": None, "why": "unreadable reply"}])
    kept, dropped = [], []
    for c in got.claims:
        why = check(c, text)
        (dropped.append({"claim": c.model_dump(), "why": why}) if why else kept.append(c))
    return TextClaims(qid=qid, text_sha256=sha, model=reader.name, claims=kept, dropped=dropped)


# ---------------------------------------------------------------- matching
def claim_value(c: TextClaim) -> values.Value | None:
    """The claim's value read inside its quote, so direction words earlier in the sentence count ("lowered HbA1c by
    0.52 points at week 12 and by 0.54 at week 24": the second value is -0.54 too); alone when not found there."""
    vt, quote = c.value_text.replace("−", "-"), c.quote.replace("−", "-")
    i = quote.casefold().find(vt.casefold()) if vt else -1
    if i >= 0:
        found = values.find_values(quote)
        inside = [f for f in found if i <= f.start < i + len(vt)]
        if inside:
            v = inside[0].value
            units = {f.value.unit for f in found if f.value.unit}
            if v.unit is None and len(units) == 1:   # "by 0.52 percentage points at week 12 and by 0.54 at week 24"
                v = values.Value(v.value, units.pop(), v.decimals, v.sign_basis, v.low, v.high, v.raw)
            return v
    return values.normalize_value(vt)


def same_value(c: TextClaim, value: str, unit: str) -> bool:
    v = claim_value(c)
    if v is None or not value:
        return False
    if unit == "":       # paperfactory rows: the number alone (units are field words such as "sites", "HR")
        return values.same(values.Value(v.value, None, v.decimals, v.sign_basis, v.low, v.high, v.raw),
                           values.seed_value(value, None)).verdict == values.Verdict.SAME  # type: ignore[arg-type]
    if unit == PP and v.unit == PERCENT:      # "-0.8 %" for an HbA1c change means percentage points
        v = values.Value(v.value, PP, v.decimals, v.sign_basis, v.low, v.high, v.raw)
    return values.same(v, values.seed_value(value, unit)).verdict == values.Verdict.SAME


def targets(g: dict[str, Any], gold: Gold) -> list[dict[str, Any]]:
    """The gold answer rows with a value: {row, paper, papers, cells, value, unit (IRI of the fact's unit; "" for a
    paperfactory row: compared as a bare number)}."""
    return [{"row": r["row"], "paper": r["paper"], "papers": r.get("papers", [r["paper"]]),
             "cells": dict(r.get("cells") or {}), "value": str(r["value"]),
             "unit": "" if gold.is_pf else gold.facts[r["row"]]["unit"]}
            for r in g.get("answer", {}).get("table", []) if str(r.get("value", ""))]


def varying(ts: list[dict[str, Any]]) -> list[str]:
    """The settings the targets differ on: a claim must state those to say which target it is."""
    out = [k for k in SETTING_KEYS if k != "paper" and len({t["cells"].get(k) for t in ts}) > 1]
    return [*out, "paper"] if len({t["paper"] for t in ts}) > 1 else out


class Matcher:
    def __init__(self, g: dict[str, Any], gold: Gold, judge_chat: Chat | None) -> None:
        slots = g.get("slots") or {}
        subj = [*(slots.get("subject") or []), *([slots["comparator"]] if slots.get("comparator") else [])]
        names = {} if gold.is_pf else gold.names
        self.subjects = [names.get(s, s).lower() for s in subj if s != "placebo"]
        cols = g.get("answer", {}).get("columns", [])
        cand = next((c for c in cols if c["key"] == "candidate"), None)
        self.candidate_slot = canon.slot(cand["label"]) if cand else ""
        self.judge = judge_chat
        self.verdicts: dict[tuple[str, str], str] = {}

    def names_subject(self, c: TextClaim) -> bool:
        said = f"{c.subject} {c.comparator} {c.quote}".lower()
        return not self.subjects or any(s in said for s in self.subjects)

    def group_ok(self, label: str, conditions: str) -> bool:
        key = (label.strip() or "not stated", conditions)
        if key not in self.verdicts:
            got = judge.ask(key[0], conditions, self.judge) if self.judge is not None else None
            self.verdicts[key] = got.verdict if got else "unreadable"
        return self.verdicts[key] == "matches"

    def setting_ok(self, key: str, c: TextClaim, t: dict[str, Any]) -> bool:
        want = t["paper"] if key == "paper" else t["cells"].get(key, "")
        if key == "paper":
            return c.paper.strip() == want or bool(re.search(rf"(?<![\w-]){re.escape(want)}(?![\w-])", c.quote))
        if key == "time_point":
            return bool(c.time_point) and canon.time(c.time_point) == canon.time(want)
        if key == "dose":
            return bool(c.dose) and canon.dose(c.dose) == canon.dose(want)
        if key == "candidate":
            if self.candidate_slot == "dose":
                return bool(c.dose) and canon.dose(c.dose) == canon.dose(want)
            if self.candidate_slot == "time_point":
                return bool(c.time_point) and canon.time(c.time_point) == canon.time(want)
            return want.lower() in f"{c.subject} {c.quote}".lower()
        if key == "patient_group":
            return self.group_ok(c.patient_group, want)
        return True

    def matches(self, c: TextClaim, t: dict[str, Any], keys: list[str]) -> bool:
        return (same_value(c, t["value"], t["unit"]) and self.names_subject(c)
                and all(self.setting_ok(k, c, t) for k in keys))


def _f1(r: float, p: float) -> float:
    return 0.0 if r + p == 0 else round(2 * r * p / (r + p), 4)


def _named_papers(rec: Record, claims: list[TextClaim], ids: list[str]) -> set[str]:
    named = set(rec.citations) | {c.paper.strip() for c in claims if c.paper.strip()}
    named |= {pid for pid in ids if re.search(rf"(?<![\w-]){re.escape(pid)}(?![\w-])", rec.answer or "")}
    return named & set(ids) if ids else named


def score_question(g: dict[str, Any], rec: Record | None, tc: TextClaims | None, gold: Gold,
                   judge_chat: Chat | None) -> dict[str, Any]:
    t = g["type"]
    answerable = t not in NOT_REPORTED_TYPES
    if rec is None or rec.answer is None or tc is None:
        out: dict[str, Any] = {"score": 0.0, "exact": False, "claims": 0, "missing": "no answer"}
        return {**out, "said_not_reported": False, "hallucination": False} if not answerable else out
    claims = tc.claims
    base = {"claims": len(claims), "dropped": len(tc.dropped), "cannot_answer": rec.cannot_answer}
    if not answerable:
        right = not claims
        return {**base, "score": 1.0 if right else 0.0, "exact": right, "said_not_reported": right,
                "hallucination": bool(claims)}
    if g["answer"].get("entities") is not None:
        return {**base, **score_entities(g, rec.answer or "", gold)}
    if t == "list":
        gp = {r["paper"] for r in g["answer"].get("table", [])}
        named = _named_papers(rec, claims, gold.papers)
        r = len(gp & named) / len(gp) if gp else 0.0
        p = len(gp & named) / len(named) if named else 0.0
        return {**base, "score": _f1(r, p), "exact": bool(gp) and named == gp, "recall": round(r, 4),
                "precision": round(p, 4), "papers": sorted(named), "gold_papers": sorted(gp),
                "matched": {rid: gold.facts[rid]["paper"] in named for rid in g["row_ids"]}}
    ts = targets(g, gold)
    keys = varying(ts)
    if gold.is_pf:     # one gold row per value; it may stand in several papers, so the paper is not checked
        keys = [k for k in keys if k != "paper"]
    m = Matcher(g, gold, judge_chat)
    hit = {tg["row"]: False for tg in ts}
    useful = 0
    per_claim = []
    for c in claims:
        rows = [tg["row"] for tg in ts if m.matches(c, tg, keys)]
        useful += bool(rows)
        for r in rows:
            hit[r] = True
        per_claim.append({"value_text": c.value_text, "rows": rows})
    r = sum(hit.values()) / len(hit) if hit else 0.0
    p = useful / len(claims) if claims else 0.0
    return {**base, "score": _f1(r, p), "exact": bool(hit) and r == 1.0 and p == 1.0, "recall": round(r, 4),
            "precision": round(p, 4), "targets": len(ts), "settings_checked": keys, "matched": hit,
            "per_claim": per_claim, "said_not_reported": not claims,
            "patient_group_verdicts": [{"label": k[0], "conditions": k[1], "verdict": v} for k, v in m.verdicts.items()]}


def _names_in(text: str, names: list[str]) -> bool:
    flat = _flat(text)
    return any(re.search(rf"(?<![\w-]){re.escape(_flat(n))}(?![\w-])", flat) for n in names if n.strip())


def score_entities(g: dict[str, Any], text: str, gold: Gold) -> dict[str, Any]:
    """list / conflict questions answered by names (paperfactory): F1 of the gold entities the text names against
    every entity of the same kinds it names (gold file "entities"). Code only."""
    ents = gold.entities
    want = {e["id"] for e in g["answer"]["entities"]}
    kinds = {ents[e]["kind"] for e in want if e in ents}
    named = {eid for eid, e in ents.items() if e["kind"] in kinds and _names_in(text, [e["label"], *e.get("alt", [])])}
    r = len(want & named) / len(want) if want else 0.0
    p = len(want & named) / len(named) if named else 0.0
    return {"score": _f1(r, p), "exact": bool(want) and named == want, "recall": round(r, 4), "precision": round(p, 4),
            "entities": sorted(named), "gold_entities": sorted(want),
            "matched": {e["row"]: e["id"] in named for e in g["answer"]["entities"]}}


# ---------------------------------------------------------------- run
def _totals(qs: dict[str, dict[str, Any]], golds: dict[str, dict[str, Any]]) -> dict[str, Any]:
    ans = [q for qid, q in qs.items() if golds[qid]["type"] not in NOT_REPORTED_TYPES]
    nr = [q for qid, q in qs.items() if golds[qid]["type"] in NOT_REPORTED_TYPES]
    per_type: dict[str, Any] = {}
    for t in TYPES:
        mine = [q for qid, q in qs.items() if golds[qid]["type"] == t]
        if mine:
            per_type[t] = {"questions": len(mine), "l3_text": _mean([q["score"] for q in mine]),
                           "exact": sum(bool(q["exact"]) for q in mine)}
    level = {qid: (golds[qid].get("spec") or {}).get("level") or "easy" for qid in qs}
    by_level = {lv: _rate([q["score"] == 1.0 for qid, q in qs.items()
                           if golds[qid]["type"] in NOT_REPORTED_TYPES and level[qid] == lv])
                for lv in sorted({level[qid] for qid in qs if golds[qid]["type"] in NOT_REPORTED_TYPES})}
    return {"l3_text": _mean([q["score"] for q in ans]),
            "l3_text_exact": sum(bool(q["exact"]) for q in ans),
            # every type counts the same, the not-reported ones included (25 Nov 2026: their share grew with the
            # hard traps; a system that never reads scores 3/9 here, whatever the type sizes)
            "l3_text_type_mean": _mean([row["l3_text"] for row in per_type.values()]),
            "text_not_reported": {"questions": len(nr), "accuracy": _rate([q["score"] == 1.0 for q in nr]),
                                  "hallucination": _rate([q["hallucination"] for q in nr]),
                                  "accuracy_by_level": by_level},
            "per_type": per_type,
            "intervals": {"l3_text": bootstrap.mean_interval([q["score"] for q in ans]),
                          "text_not_reported_accuracy": bootstrap.mean_interval(
                              [float(q["score"] == 1.0) for q in nr])}}


def claims_for(rec: Record, g: dict[str, Any], reader: Chat, claims_dir: Path | None,
               instructions: str = READ_CLAIMS) -> TextClaims:
    """<claims_dir>/<qid>/claims.json when it was read from the same text by the same model, else read anew (and
    saved there)."""
    text = rec.answer or ""
    path = claims_dir / rec.qid / "claims.json" if claims_dir else None
    sha = hashlib.sha256(text.encode()).hexdigest()
    if path is not None and path.is_file():
        old = TextClaims.model_validate_json(path.read_text(encoding="utf-8"))
        if old.text_sha256 == sha and old.model == reader.name:
            return old
    tc = read_claims(g.get("question", ""), text, reader, rec.qid, instructions)
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(tc.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return tc


def score(gold: Gold, records: dict[str, Record], qids: list[str], reader: Chat, judge_chat: Chat,
          claims_dir: Path | None = None, system: str = "") -> dict[str, Any]:
    """Score the answer text of every question in `qids` that the gold has (module doc)."""
    qs: dict[str, dict[str, Any]] = {}
    for qid in [q for q in qids if q in gold.questions]:
        rec = records.get(qid)
        tc = (claims_for(rec, gold.questions[qid], reader, claims_dir, READ_CLAIMS_PF if gold.is_pf else READ_CLAIMS)
              if rec and rec.answer is not None else None)
        qs[qid] = score_question(gold.questions[qid], rec, tc, gold, judge_chat)
    system = system or next((r.system for r in records.values() if r.system), "")
    return {"version": VERSION, "system": system, "reader": reader.name, "judge": judge_chat.name,
            "totals": _totals(qs, gold.questions), "questions": qs}


def merge(ev: dict[str, Any], text: dict[str, Any]) -> dict[str, Any]:
    """Put the text scores into a structured report (in place): totals l3_text, l3_text_exact, text_not_reported,
    per_type[t].l3_text, intervals.l3_text, questions[q].l3_text, text_eval {version, reader, judge}.
    A text-only system's fact Find found ("unscored") is blamed on the answer unless the text states it ("none")."""
    tt = text["totals"]
    tot = ev.setdefault("totals", {})
    tot["l3_text"], tot["l3_text_exact"] = tt["l3_text"], tt["l3_text_exact"]
    tot["l3_text_type_mean"] = tt["l3_text_type_mean"]
    tot["text_not_reported"] = tt["text_not_reported"]
    for t, row in tt["per_type"].items():
        tot.setdefault("per_type", {}).setdefault(t, {})["l3_text"] = row["l3_text"]
    ev.setdefault("intervals", {})["l3_text"] = tt["intervals"]["l3_text"]
    ev["text_eval"] = {k: text[k] for k in ("version", "reader", "judge")}
    blame = tot.get("blame")
    for qid, q in (ev.get("questions") or {}).items():
        tq = text["questions"].get(qid)
        if tq is None:
            continue
        q["l3_text"] = {k: tq[k] for k in ("score", "exact", "claims") if k in tq}
        matched = tq.get("matched") or {}
        for f in q.get("facts", []):
            if f.get("blame") == "unscored":
                f["blame"] = "none" if matched.get(f["id"]) else "answer"
                f["in_answer"] = bool(matched.get(f["id"]))
                q["blame"]["unscored"] -= 1
                q["blame"][f["blame"]] = q["blame"].get(f["blame"], 0) + 1
                if isinstance(blame, dict):
                    blame["unscored"] = blame.get("unscored", 0) - 1
                    blame[f["blame"]] = blame.get(f["blame"], 0) + 1
    return ev
