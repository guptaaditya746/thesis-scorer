"""Fixtures: tests/data/gold-medical.json (a gold file of 16 medical questions) and perfect-pipeline.jsonl (what a
perfect staged pipeline answers to 13 of them). Both were made once by evqa (thesis-research-agent
`evqa gold-export` and a run folder built from the gold); the scorer only reads them."""
from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from thesis_scorer import api
from thesis_scorer.gold import Gold
from thesis_scorer.schema import GoldFile, Record, Row, StdValue, load_records

DATA = Path(__file__).parent / "data"
GOLD = DATA / "gold-medical.json"
PERFECT = DATA / "perfect-pipeline.jsonl"


@pytest.fixture()
def gold() -> Gold:
    return Gold.load(GOLD)


@pytest.fixture()
def gold_file() -> GoldFile:
    return GoldFile.model_validate_json(GOLD.read_text(encoding="utf-8"))


def perfect() -> dict[str, Record]:
    return {r.qid: r for r in load_records(PERFECT)}


Edit = Callable[[dict[str, Record]], None]


def run(gold: Gold, qids: list[str], edit: Edit | None = None, **kw: Any) -> dict[str, Any]:
    """Score the perfect answers of `qids`, after `edit(records)` broke them."""
    recs = {q: r for q, r in perfect().items() if q in qids}
    if edit:
        edit(recs)
    return api.score(gold, recs, qids, **kw)


def gold_row(gold: Gold, fid: str) -> Row:
    """The row a perfect extractor writes for one gold fact."""
    f = gold.facts[fid]
    s, e = gold.spans(fid)[0]
    return Row(paper=f["paper"], subject=f["subject"], comparator=f["comparator"], measure=f["measure"],
               patient_group=f["context"], dose=f"{f['dose']} mg", time_point=f"week {f['week']}",
               std=StdValue(value=f["value"], unit=f["unit"]), quote_start=s, quote_end=e, quote_ok=True)


def fake_send(reply: Callable[[dict[str, Any]], Any], seen: list[dict[str, Any]] | None = None):
    """A Chat sender that answers every request with reply(body) (a dict is sent as JSON)."""
    def send(body: dict[str, Any]) -> str:
        if seen is not None:
            seen.append(body)
        out = reply(body)
        return out if isinstance(out, str) else json.dumps(out)
    return send
