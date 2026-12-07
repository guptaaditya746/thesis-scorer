"""Python API: gold + answers in, one score report out.

    report = score(gold, records)                                   # code only: every layer the records allow
    report = score(gold, records, reader=Chat(READER), judge=Chat(JUDGE), claims_dir=run_dir)   # + L3-text
    report = score_files("gold.json", "answers.jsonl")              # the same from files

Report: {domain, system, unknown_questions, totals, questions, intervals, data, scorer} (structured.py), plus the
text keys merged in when a reader is given (text.py merge). A paperfactory gold (no seed graph) gives only
{domain, system, data, scorer} plus the merged text keys (totals, intervals, text_eval). A webis gold gives
{domain, system, data, scorer, version, models, totals, questions} (webis.py; reader default Haiku). `data` is the gold file's data hashes; `scorer` names
this scorer (version, sha256 of its source files, git commit when run from a checkout), so scores of one comparison
can be checked to come from one scorer revision.
"""
from __future__ import annotations

import hashlib
import subprocess
from functools import lru_cache
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

from thesis_scorer import structured, text, webis
from thesis_scorer.gold import Gold
from thesis_scorer.llm import HAIKU, Chat
from thesis_scorer.schema import Record, load_records

PACKAGE = Path(__file__).resolve().parent


@lru_cache(maxsize=1)
def revision() -> dict[str, str | None]:
    h = hashlib.sha256()
    for p in sorted(PACKAGE.glob("*.py")):
        h.update(p.name.encode() + b"\n" + p.read_bytes())
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=PACKAGE, capture_output=True, text=True,
                                timeout=10).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        commit = None
    try:
        ver = version("thesis-scorer")
    except PackageNotFoundError:
        ver = None
    return {"version": ver, "source_sha256": h.hexdigest(), "git_commit": commit}


def score(gold: Gold, records: list[Record] | dict[str, Record], qids: list[str] | None = None,
          reader: Chat | None = None, judge: Chat | None = None, claims_dir: Path | None = None,
          text_report: dict[str, Any] | None = None) -> dict[str, Any]:
    """Score `qids` (default: every gold question). With `reader` (and `judge`, default the reader) the answer texts
    are scored too (text.py); a saved `text_report` is merged instead when no reader is given."""
    recs = records if isinstance(records, dict) else {r.qid: r for r in records}
    qids = list(qids) if qids is not None else list(gold.questions)
    system = next((r.system for r in recs.values() if r.system), "")
    if gold.is_webis:    # made-up Webis papers: one reader (the judge) and code checks per question type
        rep = webis.score(gold, recs, qids, reader or Chat(HAIKU), system)
        return {"domain": gold.domain, "system": rep.pop("system"), "data": dict(gold.file.data),
                "scorer": revision(), **rep}
    if gold.is_pf:       # no seed graph: the report is the text score only (merged below)
        out: dict[str, Any] = {"domain": gold.domain, "system": system, "data": dict(gold.file.data),
                               "scorer": revision()}
    else:
        out = structured.score(gold, recs, qids)
        out = {"domain": out.pop("domain"), "system": system, **out, "data": dict(gold.file.data),
               "scorer": revision()}
    if reader is not None:
        text_report = text.score(gold, recs, qids, reader, judge or reader, claims_dir, system)
        out["text"] = text_report
    if text_report is not None:
        text.merge(out, text_report)
    return out


def score_files(gold: Path, answers: Path, qids: list[str] | None = None, **kw: Any) -> dict[str, Any]:
    return score(Gold.load(gold), load_records(answers), qids, **kw)
