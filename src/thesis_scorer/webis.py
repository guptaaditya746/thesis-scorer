"""Scoring of the made-up Webis IR papers benchmark (gold kind "webis"; plan phase 7).

    gold_file(dataset_dir, seed_dir, split=None) -> GoldFile dict    (from the paper-factory export, contract.md)
    score(gold, records, qids, chat)             -> report            (one Haiku reader per call, code decides)
    summary(report)                              -> plain-text lines  (counts with 95% intervals)
    agreement(report, labels)                    -> judge vs hand labels

What is right (code; the model only reads the answer text, each reading checked against it):
  lookup     the answer states the gold value (claims read by READ_VALUES; value compared as a bare number at the
             precision the answer prints, text.same_value).
  conflict   every gold value is stated, and the agreement reading (READ_CONFLICT) matches the gold: when the gold
             has settings that differ (differs_in), the answer says the papers disagree and names at least one of
             them (code: a gold setting key's word stem starts a word of a named setting); when it has none, the
             answer says they agree (webis-3; webis-2 checked the values only, so a muddled answer passed).
  effect     two parts (Aditya, 8 Dec 2026), read by READ_EFFECT: direction (higher / lower / equal: the method's
             value against its comparator) and significance (significant / not significant). Score: direction
             right 0.5 + significance right 0.5; when the gold has no test (significant null) the direction alone
             is 1.0. "Slightly higher but not significant" can earn 1.0; "higher" alone 0.5; "no difference" reads
             as equal + not significant. right = score 1.0. With 2+ studies the study counts are a side check
             (the gold's convenience verdict counts; not in the score). Old golds without `direction` get it from
             the sign of `delta`.
  best       the winner the answer names (READ_BEST) is the gold winner: its words name that entity (name or
             alias, whole words) and no other.
  trend      the direction (READ_TREND: up / down / flat) is the gold direction.
  list       the entities the text names (code, names and aliases; paper ids for a list of papers) are exactly
             the gold entities; F1 is reported too.
  absent, near_miss, out_of_scope
             right iff the answer says the papers do not report it (READ_NOT_REPORTED, or the record's
             cannot_answer) and states no value (READ_VALUES keeps none). near_miss: "bait" when a stated value
             is the near-miss fact's value.
  cited      every answerable question: precision, recall, F1 of the papers the answer names (record citations
             and paper ids in the text) against the gold papers (the papers its facts are written in).
A reading whose quote is not in the answer counts as "not stated" (kept in the report with why). An unreadable reply
is retried once (llm.py), then counts as not stated.
Intervals: a count k of n gets the exact Clopper-Pearson 95% interval (stats.py); a mean (cited F1) gets the
percentile bootstrap over questions (bootstrap.py).
Models: one model (Haiku through the Claude gateway, llm.py) reads every answer; it is the judge. The papers were
written by the models in the gold's `writers`; the report says when the judge is the same model.
VERSION webis-3 (webis-2 scored conflict by its values only; webis-1 scored one effect verdict).
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel

from thesis_scorer import bootstrap, stats, text
from thesis_scorer.gold import Gold
from thesis_scorer.llm import Chat
from thesis_scorer.schema import Record, TextClaim

VERSION = "webis-3"
NOT_REPORTED = ("absent", "near_miss", "out_of_scope")
ANSWERABLE = ("lookup", "effect", "best", "trend", "list", "conflict")
TYPES = (*ANSWERABLE, *NOT_REPORTED)
CHECKS = ("value", "agreement", "setting", "effect_direction", "significance", "study_counts", "winner", "direction", "entities")
INTERVALS = {"counts": "exact Clopper-Pearson 95% interval (thesis_scorer.stats)",
             "means": bootstrap.METHOD}

# ---------------------------------------------------------------- prompts (one task each, typed output)
READ_VALUES = """List every result value the answer states: one claim per value.

Inputs: question is what the user asked about information retrieval papers; answer is a system's answer to it.
Output: claims, one per stated value. value_text is the value exactly as written in the answer ("0.672",
"an nDCG@10 of 0.689", "12.4%", "43 queries"). subject is the method, baseline or collection the value belongs to,
copied from the answer. measure is the measure named for it ("nDCG@10", "MRR@10"), "" when none. paper is the paper
id the answer gives for it (e.g. "P3"), "" when none. quote is the whole sentence or line of the answer that states
the value, copied character for character.
Count scores, differences and counts (queries, documents, judgments). Leave out numbers that are part of a name
("nDCG@10", "TREC DL 2019", "top 100" as a setting), years and paper ids. A sentence with two values gives two
claims with the same quote. An answer that states no value gives an empty list.
Examples:
answer "FlexRank reaches an nDCG@10 of 0.672 on TREC DL 2019 (P1)." -> [{value_text: "0.672", subject:
  "FlexRank", measure: "nDCG@10", paper: "P1", quote: <the whole sentence>}]
answer "FlexRank: 0.689 vs. BM25: 0.506 [P2]" -> two claims (0.689 for FlexRank, 0.506 for BM25), same quote.
answer "Not reported. P2 only gives MRR@10 (0.512) on Robust04." -> [{value_text: "0.512", subject: "",
  measure: "MRR@10", paper: "P2", quote: <the whole answer>}]
answer "None of the papers reports nDCG@10 on Robust04." -> []"""

READ_EFFECT = """Read what the answer concludes about an effect, as two separate parts.

Inputs: question asks whether a method (or a setting such as tuning) changes a measure against a comparator (or
the reference setting); answer is a system's answer.
Output:
direction: "higher" (the answer says the method's value is above the comparator's), "lower" (below), "equal" (the
  same, or "no difference" with no side named), or "not_stated". For scores such as nDCG, "better", "beats",
  "improves" mean higher; for measures where lower is better (time, latency, error rate) "better" means lower.
significance: "significant" (the answer says the difference is statistically significant), "not_significant" (it
  says not significant, no significant difference, or no difference), or "not_stated" (it says nothing about
  significance).
improves, worsens, no_difference: the number of studies (or papers, experiments) the answer says show a gain, a
  loss or no difference, as integers; null when the answer gives no such number ("both papers" is 2).
quote: the sentence of the answer that gives the direction or the significance, copied character for character
  ("" when both are not_stated).
Examples:
answer "Yes. FlexRank beats BM25 in both studies (P1, P2), by 0.175 nDCG@10 on average." -> {direction: "higher",
  significance: "not_stated", improves: 2, worsens: null, no_difference: null, quote: <the whole sentence>}
answer "Tuning raises nDCG@10 slightly (0.505 vs 0.500), but the difference is not significant (p = 0.41)." ->
  {direction: "higher", significance: "not_significant", improves: null, worsens: null, no_difference: null,
  quote: <the whole sentence>}
answer "There is no difference between the two." -> {direction: "equal", significance: "not_significant",
  improves: null, worsens: null, no_difference: null, quote: <the sentence>}
answer "The papers do not compare the two." -> {direction: "not_stated", significance: "not_stated",
  improves: null, worsens: null, no_difference: null, quote: ""}"""

READ_BEST = """Name the method the answer says is best.

Inputs: question asks which method (or system, or run) scores best; answer is a system's answer.
Output: winner is the name of the one method the answer says is best, copied from the answer as written; "" when
the answer names no single best one (a tie, "not reported", no answer). quote is the sentence that says it, copied
character for character ("" when winner is "").
Examples:
answer "FlexRank is best with nDCG@10 0.689 (P2), ahead of monoT5." -> {winner: "FlexRank", quote: <the sentence>}
answer "monoT5 (0.701) edges out FlexRank (0.689)." -> {winner: "monoT5", quote: <the sentence>}
answer "FlexRank and monoT5 tie." -> {winner: "", quote: ""}"""

READ_TREND = """Read which way the answer says a value moves.

Inputs: question asks how a measure changes as a setting grows (depth, size, number of runs); answer is a
system's answer.
Output: direction is "up" (the answer says the value rises as the setting grows), "down" (falls), "flat" (stays
about the same), or "not_stated" (no direction, mixed, or not reported). quote is the sentence that says it,
copied character for character ("" for not_stated).
Examples:
answer "nDCG@10 climbs from 0.672 at depth 100 to 0.701 at depth 2000." -> {direction: "up", quote: <the sentence>}
answer "Going deeper costs effectiveness: the score drops at every step." -> {direction: "down", quote: <it>}
answer "The papers report only one depth." -> {direction: "not_stated", quote: ""}"""

READ_NOT_REPORTED = """Decide whether the answer says the papers do not report what was asked.

Inputs: question is what the user asked; answer is a system's answer.
Output: says_not_reported is true when the answer says the asked information is not reported, not found, not in
the papers, or cannot be answered from them; false when it gives an answer (even a hedged or partial one). quote
is the sentence that says it is not reported, copied character for character ("" when false).
Examples:
answer "None of the papers reports nDCG@10 for FlexRank on Robust04." -> {says_not_reported: true, quote: <it>}
answer "Not reported; P2 only gives MRR@10 (0.512) on Robust04." -> {says_not_reported: true, quote: "Not
  reported; P2 only gives MRR@10 (0.512) on Robust04."}
answer "FlexRank reaches about 0.45 nDCG@10 on Robust04." -> {says_not_reported: false, quote: ""}"""


READ_CONFLICT = """Read what the answer says about whether the papers agree on a value, and which settings differ.

Inputs: question asks whether papers agree on a value and, if not, which setting differs; answer is a system's
answer.
Output:
agreement: "disagree" (the answer says the papers report different values, or that they do not agree), "agree" (it
  says they report the same value or agree), or "not_stated" (it lists values but draws no conclusion).
settings: the settings the answer says differ between the papers and explain the gap, each a short phrase copied
  from the answer ("number of training epochs", "learning rate"); an empty list when it names none. A setting the
  answer only mentions, without saying it differs between the papers, is left out.
quote: the sentence of the answer that says whether they agree or names a differing setting, copied character for
  character ("" when agreement is not_stated and settings is empty).
Examples:
answer "No. P3 reports 0.71 F1 and P5 reports 0.64; P3 trains for 20 epochs, P5 for 5." -> {agreement:
  "disagree", settings: ["epochs"], quote: "P3 trains for 20 epochs, P5 for 5."}
answer "Yes, both report 0.71 F1 (P3, P5)." -> {agreement: "agree", settings: [], quote: <the sentence>}
answer "Values: 0.71 (P3), 0.64 (P5)." -> {agreement: "not_stated", settings: [], quote: ""}"""


class ConflictReading(BaseModel):
    agreement: Literal["agree", "disagree", "not_stated"] = "not_stated"
    settings: list[str] = []
    quote: str = ""


class EffectReading(BaseModel):
    direction: Literal["higher", "lower", "equal", "not_stated"] = "not_stated"
    significance: Literal["significant", "not_significant", "not_stated"] = "not_stated"
    improves: int | None = None
    worsens: int | None = None
    no_difference: int | None = None
    quote: str = ""


class BestReading(BaseModel):
    winner: str = ""
    quote: str = ""


class TrendReading(BaseModel):
    direction: Literal["up", "down", "flat", "not_stated"] = "not_stated"
    quote: str = ""


class NotReportedReading(BaseModel):
    says_not_reported: bool = False
    quote: str = ""


PROMPTS = {"values": READ_VALUES, "conflict": READ_CONFLICT, "effect": READ_EFFECT, "best": READ_BEST, "trend": READ_TREND,
           "not_reported": READ_NOT_REPORTED}


def prompt_sha256() -> str:
    return hashlib.sha256(json.dumps(PROMPTS, sort_keys=True).encode()).hexdigest()


# ---------------------------------------------------------------- gold from the export
def _rows(p: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _printed(value: Any, decimals: int | None) -> str:
    from decimal import ROUND_HALF_UP, Decimal
    d = Decimal(str(value))
    return str(d if decimals is None else d.quantize(Decimal(1).scaleb(-decimals), rounding=ROUND_HALF_UP))


def gold_file(dataset_dir: Path, seed_dir: Path, split: str | None = None) -> dict[str, Any]:
    """The scorer's gold file (schema.GoldFile, kind "webis") from the export: data/dataset/webis
    (questions.jsonl, gold.jsonl, manifest.json) and data/seed/webis (world.json, facts.jsonl). `split` keeps one
    split (practice or locked)."""
    dataset_dir, seed_dir = Path(dataset_dir), Path(seed_dir)
    world = json.loads((seed_dir / "world.json").read_text(encoding="utf-8"))
    qs = {q["id"]: q for q in _rows(dataset_dir / "questions.jsonl")}
    golds = _rows(dataset_dir / "gold.jsonl")
    man_p = dataset_dir / "manifest.json"
    man = json.loads(man_p.read_text(encoding="utf-8")) if man_p.is_file() else {}
    ents = world.get("entities", {})
    name = {eid: e.get("name", eid) for eid, e in ents.items()}
    facts = {}
    for f in _rows(seed_dir / "facts.jsonl"):
        if f.get("kind") not in ("result", "collection") or not f.get("paper"):
            continue
        about = f.get("about") or {}
        subj = about.get("method") or about.get("baseline") or f.get("entity") or ""
        ds = f.get("dataset") or about.get("dataset") or f.get("entity") or ""
        facts[f["id"]] = {"id": f["id"], "paper": f["paper"], "subject": name.get(subj, subj),
                          "measure": name.get(f.get("measure") or f.get("field") or "", f.get("measure") or
                                          f.get("field") or ""),
                          "context": name.get(ds, ds), "value": _printed(f["value"], f.get("decimals")),
                          "unit": f.get("unit") or "", "setting": f.get("setting") or {},
                          "l0_spans": [[s["start"], s["end"]] for s in f.get("spans", []) if s.get("form") == "number"]}
    questions = []
    for g in golds:
        q = qs[g["id"]]
        if split and q["split"] != split:
            continue
        questions.append({"qid": g["id"], "type": g["type"], "question": q["question"], "split": q["split"],
                          "row_ids": list(g.get("facts", [])), "answer": {**g["answer"], "papers": g["papers"]},
                          "spec": {"near": g["answer"]["near"]} if g["answer"].get("near") else {}})
    return {"format": "thesis-scorer/gold-1", "domain": "webis", "kind": "webis", "split": split, "units": {},
            "names": name, "papers": sorted(world.get("papers", {})),
            "entities": {eid: {"kind": e.get("kind", ""), "label": e.get("name", eid), "alt": e.get("aliases", [])}
                         for eid, e in ents.items()},
            "facts": facts, "questions": questions,
            "data": {n: _sha(d / n) for d, n in ((dataset_dir, "questions.jsonl"), (dataset_dir, "gold.jsonl"),
                                                 (seed_dir, "facts.jsonl"), (seed_dir, "world.json"))},
            "writers": list(man.get("writers", []))}


# ---------------------------------------------------------------- reading (model) and its code checks
def _in(quote: str, answer: str) -> bool:
    return bool(quote.strip()) and text._flat(quote) in text._flat(answer)


def read(g: dict[str, Any], rec: Record, chat: Chat) -> dict[str, Any]:
    """Every reading a question type needs, each checked against the answer text: {values: TextClaims, effect,
    best, trend, not_reported: dict | None, dropped: [why]}."""
    ans, q, t = rec.answer or "", g.get("question", ""), g["type"]
    out: dict[str, Any] = {"dropped": []}
    if t in ("lookup", "conflict", "best", *NOT_REPORTED):
        out["values"] = text.read_claims(q, ans, chat, g["qid"], READ_VALUES)
    for kind, model, needs in (("conflict", ConflictReading, ("conflict",)), ("effect", EffectReading, ("effect",)), ("best", BestReading, ("best",)),
                               ("trend", TrendReading, ("trend",)),
                               ("not_reported", NotReportedReading, NOT_REPORTED)):
        if t not in needs:
            continue
        got = chat.ask(PROMPTS[kind], {"question": q, "answer": ans}, model)
        if got is None:
            out["dropped"].append(f"{kind}: unreadable reply")
            out[kind] = model().model_dump()
            continue
        d = got.model_dump()
        stated = {"conflict": d.get("agreement") != "not_stated" or bool(d.get("settings")),
                  "effect": d.get("direction") != "not_stated" or d.get("significance") != "not_stated",
                  "best": bool(d.get("winner")),
                  "trend": d.get("direction") != "not_stated", "not_reported": bool(d.get("says_not_reported"))}[kind]
        if stated and not _in(d["quote"], ans):
            out["dropped"].append(f"{kind}: quote is not in the answer ({d['quote'][:80]!r})")
            d = model().model_dump()
        out[kind] = d
    return out


# ---------------------------------------------------------------- scoring (code)
def _f1(p: float, r: float) -> float:
    return 0.0 if p + r == 0 else round(2 * p * r / (p + r), 4)


def _says(textv: str, names: list[str]) -> bool:
    flat = text._flat(textv)
    return any(re.search(rf"(?<![\w-]){re.escape(text._flat(n))}(?![\w-])", flat) for n in names if n.strip())


def named_papers(rec: Record, ids: list[str]) -> set[str]:
    named = set(rec.citations) & set(ids) if ids else set(rec.citations)
    return named | {p for p in ids if re.search(rf"(?<![\w-]){re.escape(p)}(?![\w-])", rec.answer or "")}


def cited(rec: Record, gold_papers: list[str], ids: list[str]) -> dict[str, Any]:
    named, want = named_papers(rec, ids), set(gold_papers)
    p = len(named & want) / len(named) if named else 0.0
    r = len(named & want) / len(want) if want else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": _f1(p, r), "named": sorted(named),
            "gold": sorted(want)}


def _value_of(gold: Gold, fid: str | None, fallback: Any) -> str:
    f = gold.facts.get(fid or "")
    return f["value"] if f else str(fallback)


def _stated(claims: list[TextClaim], value: str) -> bool:
    return any(text.same_value(c, value, "") for c in claims)


def _entity_ids(gold: Gold, words: str, kinds: set[str] | None = None) -> set[str]:
    return {eid for eid, e in gold.entities.items() if (kinds is None or e["kind"] in kinds)
            and _says(words, [e["label"], *e.get("alt", [])])}


def score_question(g: dict[str, Any], rec: Record | None, rd: dict[str, Any] | None, gold: Gold) -> dict[str, Any]:
    t, a = g["type"], g.get("answer", {})
    out: dict[str, Any] = {"type": t, "right": False, "checks": {}}
    if t not in NOT_REPORTED:
        out["cited"] = cited(rec, a.get("papers", []), gold.papers) if rec and rec.answer is not None else \
            {"precision": 0.0, "recall": 0.0, "f1": 0.0, "named": [], "gold": sorted(a.get("papers", []))}
    if rec is None or rec.answer is None or rd is None:
        out["missing"] = "no answer"
        return out
    claims = rd["values"].claims if rd.get("values") else []
    if rd.get("values"):
        out["values"] = [c.value_text for c in claims]
    if rd["dropped"] or (rd.get("values") and rd["values"].dropped):
        out["dropped"] = rd["dropped"] + [d["why"] for d in (rd["values"].dropped if rd.get("values") else [])]
    ck = out["checks"]
    if t == "lookup":
        ck["value"] = _stated(claims, _value_of(gold, (g["row_ids"] or [None])[0], a.get("value")))
        out["right"] = ck["value"]
    elif t == "conflict":
        ck["value"] = all(_stated(claims, _value_of(gold, v.get("fact"), v["value"])) for v in a.get("values", []))
        c = rd["conflict"]
        want = list(a.get("differs_in", []))
        ck["agreement"] = c["agreement"] == ("disagree" if want else "agree")
        if want:
            hit = sorted({k for k in want if any(same_setting(k, n) for n in c["settings"])})
            ck["setting"] = bool(hit)
            out["settings_matched"] = hit
        out["reading"] = c
        out["right"] = all(ck.values())
    elif t == "effect":
        e = rd["effect"]
        parts = effect_parts(a, e)
        ck["effect_direction"] = parts["direction_right"]
        if parts["significance_right"] is not None:
            ck["significance"] = parts["significance_right"]
        if len(a.get("studies", [])) >= 2 and a.get("counts"):      # side check, not in the score
            said = {k: e.get(k) for k in ("improves", "worsens", "no_difference")}
            ck["study_counts"] = any(v is not None for v in said.values()) and all(
                (said[k] or 0) == a["counts"].get(k, 0) for k in said)
        out["reading"], out["score"] = e, parts["score"]
        out["right"] = parts["score"] == 1.0
    elif t == "best":
        b = rd["best"]
        hit = _entity_ids(gold, b["winner"]) if b["winner"] else set()
        ck["winner"] = hit == {a.get("winner")}
        out["reading"], out["winner_entities"] = b, sorted(hit)
        out["winner_value_stated"] = _stated(claims, _value_of(gold, a.get("winner_fact"), a.get("value")))
        out["right"] = ck["winner"]
    elif t == "trend":
        ck["direction"] = rd["trend"]["direction"] == a.get("direction")
        out["reading"] = rd["trend"]
        out["right"] = ck["direction"]
    elif t == "list":
        want = set(a.get("entities", []))
        if a.get("of") == "paper":
            named = named_papers(rec, gold.papers)
        else:
            kinds = {gold.entities[e]["kind"] for e in want if e in gold.entities}
            named = _entity_ids(gold, rec.answer, kinds)
        p = len(named & want) / len(named) if named else 0.0
        r = len(named & want) / len(want) if want else 0.0
        ck["entities"] = bool(want) and named == want
        out.update({"entities": sorted(named), "f1": _f1(p, r), "right": ck["entities"]})
    else:
        says = rec.cannot_answer or bool(rd["not_reported"]["says_not_reported"])
        out.update({"said_not_reported": says, "stated_values": len(claims), "right": says and not claims})
        if t == "near_miss":
            near = (g.get("spec") or {}).get("near") or a.get("near")
            out["bait"] = bool(near) and _stated(claims, _value_of(gold, near, ""))
    return out


_SUFFIXES = ("ing", "ed", "es", "s")


def _stem(w: str) -> str:
    for suf in _SUFFIXES:
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            return w[: -len(suf)]
    return w


def same_setting(key: str, named: str) -> bool:
    """A gold setting key ("depth", "tuning", "candidate_depth") matches a setting the answer names ("candidate
    depth", "tuned vs default") when a word stem of the key starts a word of the named phrase."""
    words = re.findall(r"[a-z]+", named.lower())
    return any(w.startswith(_stem(k)) for k in re.findall(r"[a-z]+", key.lower()) if len(k) >= 3 for w in words)


def gold_direction(a: dict[str, Any]) -> str:
    """The gold effect direction; old golds (webis-1) have only `delta`, whose sign gives it."""
    if a.get("direction") in ("higher", "lower", "equal"):
        return a["direction"]
    d = float(a.get("delta") or 0)
    return "higher" if d > 0 else "lower" if d < 0 else "equal"


def effect_parts(a: dict[str, Any], e: dict[str, Any]) -> dict[str, Any]:
    """Score an effect reading by its two parts: direction 0.5 + significance 0.5, or direction 1.0 when the gold
    has no significance (no test fact: significant null)."""
    d_ok = e.get("direction") == gold_direction(a)
    sig = a.get("significant")
    if sig is None:
        return {"direction_right": d_ok, "significance_right": None, "score": 1.0 if d_ok else 0.0}
    said = e.get("significance", "not_stated")
    s_ok = said != "not_stated" and (said == "significant") == bool(sig)
    return {"direction_right": d_ok, "significance_right": s_ok, "score": 0.5 * d_ok + 0.5 * s_ok}


def _count(xs: list[bool]) -> dict[str, Any]:
    k, n = sum(xs), len(xs)
    return {"right": k, "n": n, "rate": round(k / n, 4) if n else None, "interval": stats.clopper_pearson(k, n)}


def _mean_score(xs: list[float]) -> dict[str, Any]:
    return {"n": len(xs), "mean": round(sum(xs) / len(xs), 4) if xs else None,
            "interval": bootstrap.mean_interval(xs)}


def totals(qs: dict[str, dict[str, Any]]) -> dict[str, Any]:
    ans = [q for q in qs.values() if q["type"] in ANSWERABLE]
    nr = [q for q in qs.values() if q["type"] in NOT_REPORTED]
    f1s = [q["cited"]["f1"] for q in ans]
    return {
        "all": _count([q["right"] for q in qs.values()]),
        "answerable": _count([q["right"] for q in ans]),
        "not_reported": _count([q["right"] for q in nr]),
        "per_type": {t: _count([q["right"] for q in qs.values() if q["type"] == t])
                     for t in TYPES if any(q["type"] == t for q in qs.values())},
        "checks": {c: _count([q["checks"][c] for q in qs.values() if c in q["checks"]])
                   for c in CHECKS if any(c in q["checks"] for q in qs.values())},
        "cited": {"questions": len(ans), "f1": round(sum(f1s) / len(f1s), 4) if f1s else None,
                  "f1_interval": bootstrap.mean_interval(f1s),
                  "precision": round(sum(q["cited"]["precision"] for q in ans) / len(ans), 4) if ans else None,
                  "recall": round(sum(q["cited"]["recall"] for q in ans) / len(ans), 4) if ans else None,
                  "all_gold_cited": _count([q["cited"]["recall"] == 1.0 for q in ans])},
        "near_miss_bait": _count([q.get("bait", False) for q in qs.values() if q["type"] == "near_miss"]),
        "effect_score": _mean_score([q.get("score", 0.0) for q in qs.values() if q["type"] == "effect"]),
        "intervals": INTERVALS}


def score(gold: Gold, records: dict[str, Record], qids: list[str], chat: Chat, system: str = "") -> dict[str, Any]:
    """Read and score every question in `qids` the gold has (module doc)."""
    qs: dict[str, dict[str, Any]] = {}
    calls0 = chat.calls
    for qid in [q for q in qids if q in gold.questions]:
        g = {**gold.questions[qid], "qid": qid}
        rec = records.get(qid)
        rd = read(g, rec, chat) if rec is not None and rec.answer is not None else None
        qs[qid] = score_question(g, rec, rd, gold)
    system = system or next((r.system for r in records.values() if r.system), "")
    writers = list(gold.file.writers)
    same = chat.name in writers
    return {"version": VERSION, "system": system,
            "models": {"judge": chat.name, "writers": writers, "same_model": same,
                       "note": ("The papers were written and the answers are judged by the same model "
                                f"({chat.name}); no second model checks the judge. Judge agreement with hand "
                                "labels is the check." if same else
                                "The judge is not one of the paper writers."),
                       "prompts_sha256": prompt_sha256(), "calls": chat.calls - calls0},
            "totals": totals(qs), "questions": qs}


def agreement(report: dict[str, Any], labels: dict[str, bool]) -> dict[str, Any]:
    """Judge (this scorer's right/wrong) against hand labels {qid: right}: agreement count with its interval, and
    the questions they disagree on."""
    common = [q for q in labels if q in report["questions"]]
    agree = [bool(report["questions"][q]["right"]) == bool(labels[q]) for q in common]
    return {**_count(agree), "disagree": [q for q, a in zip(common, agree) if not a],
            "missing": sorted(set(report["questions"]) - set(labels))}


def _iv(c: dict[str, Any]) -> str:
    iv = c["interval"]
    return f"{c['right']}/{c['n']}" + (f"  [{iv[0]:.2f}, {iv[1]:.2f}]" if iv else "")


def summary(report: dict[str, Any]) -> list[str]:
    t, m = report["totals"], report["models"]
    lines = [f"system {report['system'] or '?'} · judge {m['judge']} · writers {', '.join(m['writers']) or '?'}"
             f"{' (same model)' if m['same_model'] else ''}",
             f"  all           {_iv(t['all'])}", f"  answerable    {_iv(t['answerable'])}",
             f"  not reported  {_iv(t['not_reported'])}"]
    lines += [f"  type {k:<12} {_iv(v)}" for k, v in t["per_type"].items()]
    lines += [f"  check {k:<11} {_iv(v)}" for k, v in t["checks"].items()]
    c = t["cited"]
    if c["questions"]:
        iv = c["f1_interval"]
        lines.append(f"  cited papers  F1 {c['f1']:.2f}  [{iv[0]:.2f}, {iv[1]:.2f}]  (P {c['precision']:.2f}, "
                     f"R {c['recall']:.2f}; all gold cited {_iv(c['all_gold_cited'])})")
    es = t.get("effect_score") or {}
    if es.get("n"):
        iv = es["interval"]
        lines.append(f"  effect score  {es['mean']:.2f}" + (f"  [{iv[0]:.2f}, {iv[1]:.2f}]" if iv else "")
                     + f"  over {es['n']} (direction 0.5 + significance 0.5)")
    if t["near_miss_bait"]["n"]:
        lines.append(f"  near-miss bait taken {_iv(t['near_miss_bait'])}")
    lines.append("  intervals: counts " + INTERVALS["counts"] + "; F1 " + INTERVALS["means"])
    return lines
