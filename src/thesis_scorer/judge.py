"""Label judge: does the settings label a reader sees describe the true conditions of its values? (blind LLM call)

    label_judge(gold, records, chat)              -> {"items", "counts", "match_rate", ...}   (`thesis-scorer judge-labels`)
    population_judge(gold, records, report, chat) -> {"l2_complete_judged", ...}           (`thesis-scorer judge-population`)

Reported apart from the provenance scores (structured.py never reads labels). label_judge: per structured answer
table item whose rows come from facts of exactly one gold context (structured.Provenance), one blind call
(INSTRUCTIONS) gets only the label (the item's cells other than subject) and the context description: no verdicts,
no ids, no scores. Code checks the verdict is on the list; an unreadable reply is retried once (llm.py), then counted
"unreadable". Items without one provenance context are counted, not judged.

population_judge: the structured score marks a value-matched row's population "unverified" when its own label names
the patients in other words than the gold context (structured.population_check). The same blind call gets that
label and the gold context only. "matches" -> pass, "does not match" -> fail, "unclear"/unreadable -> stays
unverified. l2_complete_judged = per question, facts complete by code or pending with only the population left and
judged "matches", / gold facts; mean over questions (as l2_complete). Use a judge model other than the system's own
extraction model (docs/prompt-writing.md of thesis-research-agent).
"""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel

from thesis_scorer import structured
from thesis_scorer.gold import Gold
from thesis_scorer.llm import Chat
from thesis_scorer.schema import Record

VERDICTS = ("matches", "does not match", "unclear")

INSTRUCTIONS = """Decide whether a table label describes the given study conditions.

Input: label is the text a reader sees next to a value (setting values joined by " · ", or "not stated");
conditions is the true description of the conditions the value was measured under.
Output: verdict "matches" (the label names these conditions, possibly in other words or shorter), "does not
match" (the label names other or narrower/broader conditions), or "unclear" (the label is empty, "not stated",
or too vague to tell); reason is one short sentence.
Examples: label "asthmatic adults", conditions "adults with asthma" -> matches. Label "annealed", conditions
"as-cast specimens" -> does not match. Label "not stated", conditions "zero-shot prompting" -> unclear."""


class LabelVerdict(BaseModel):
    verdict: Literal["matches", "does not match", "unclear"] = "unclear"
    reason: str = ""


def label_of(cells: dict[str, str]) -> str:
    vals = [v for k, v in cells.items() if k != "subject" and v and v != "not stated"]
    return " · ".join(vals) or "not stated"


def ask(label: str, conditions: str, chat: Chat) -> LabelVerdict | None:
    got = chat.ask(INSTRUCTIONS, {"label": label, "conditions": conditions}, LabelVerdict)
    return got if got is not None and got.verdict in VERDICTS else None


def _counts(items: list[dict[str, Any]]) -> dict[str, int]:
    return {v: sum(i["verdict"] == v for i in items) for v in (*VERDICTS, "unreadable")}


def label_judge(gold: Gold, records: dict[str, Record], chat: Chat, qids: list[str] | None = None) -> dict[str, Any]:
    items: list[dict[str, Any]] = []
    skipped = 0
    seen: dict[tuple[str, str], LabelVerdict | None] = {}
    for qid in qids if qids is not None else list(records):
        rec = records.get(qid)
        st = rec.structured if rec else None
        if st is None or st.answer is None:
            continue
        prov = structured.Provenance(st.rows or [], gold)
        for item in st.answer.table:
            context = prov.value("patient_group", item.rows)
            if context == "?" or not context:
                skipped += 1
                continue
            label = label_of(item.cells)
            if (label, context) not in seen:
                seen[(label, context)] = ask(label, context, chat)
            got = seen[(label, context)]
            items.append({"qid": qid, "label": label, "conditions": context,
                          "verdict": got.verdict if got else "unreadable", "reason": got.reason if got else ""})
    counts = _counts(items)
    return {"items": len(items), "not_judged_no_single_context": skipped, "counts": counts,
            "match_rate": round(counts["matches"] / len(items), 4) if items else None, "calls": len(seen),
            "judge_model": chat.name, "details": items}


def population_judge(gold: Gold, records: dict[str, Record], report: dict[str, Any], chat: Chat) -> dict[str, Any]:
    """Settle the report's unverified populations with the blind label judge (module doc). `report` is the
    structured score of these records (structured.score)."""
    seen: dict[tuple[str, str], LabelVerdict | None] = {}
    items: list[dict[str, Any]] = []
    per_q: list[float] = []
    for qid, q in report["questions"].items():
        if not q["facts"]:
            continue
        rec = records.get(qid)
        rows = (rec.structured.rows if rec and rec.structured else None) or []
        good = 0
        for f in q["facts"]:
            if f["complete"] == "complete":
                good += 1
                continue
            checks = f["complete_checks"]
            if f["complete"] != "pending" or [k for k, v in checks.items() if v == "unverified"] != ["population"]:
                continue
            row = rows[f["complete_row"]]
            label = row.patient_group or row.patient_group_raw or "not stated"
            context = gold.facts[f["id"]]["context"]
            if (label, context) not in seen:
                seen[(label, context)] = ask(label, context, chat)
            got = seen[(label, context)]
            verdict = got.verdict if got else "unreadable"
            good += verdict == "matches"
            items.append({"qid": qid, "fact": f["id"], "row": f["complete_row"], "label": label,
                          "conditions": context, "verdict": verdict, "reason": got.reason if got else ""})
        per_q.append(good / len(q["facts"]))
    return {"judge_model": chat.name, "items": len(items), "calls": len(seen), "counts": _counts(items),
            "l2_complete": report["totals"]["l2_complete"], "l2_complete_upper": report["totals"]["l2_complete_upper"],
            "l2_complete_judged": round(sum(per_q) / len(per_q), 4) if per_q else None, "details": items}
