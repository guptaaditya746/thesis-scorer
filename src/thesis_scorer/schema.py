"""The scorer's input files. Plain JSON; nothing here knows which system made an answer.

Gold file (one per domain and split; `GoldFile`):
  format     "thesis-scorer/gold-1"
  domain     e.g. "medical"; split e.g. "test" (informational)
  kind       "seed" (default): gold facts are a seed graph with spans in the papers, so every layer applies.
             "paperfactory": no seed graph (facts is empty). Only the answer text is scored (text.py), with the
             paperfactory claim-reading prompt; gold rows are bare numbers (unit "") that may stand in several
             papers (row "papers"), and list/conflict questions with answer "entities" are scored by names.
             "webis": the made-up Webis IR papers (paper-factory export, data/dataset/webis). Made by
             webis.gold_file from the export; each question's answer is the export's gold answer plus "papers";
             scored by webis.py only (values, verdicts, study counts, winners, trend directions, cited papers).
  units      {unit IRI: {symbol, words, multiplier, dimension}}: how numbers and units are read (values.py)
  names      {item key: label}: the names the gold slots use (subjects, comparators)
  papers     every paper id of the corpus (list questions: paper ids named in an answer text)
  entities   {entity id: {kind, label, alt}}: the named things of a paperfactory domain (answer "entities" refer to
             them); empty for a seed domain
  facts      {fact id: Fact}: the true values behind the gold answers, with the character spans in paper.md where
             each one is written (l0_spans; empty when it could not be placed)
  questions  [GoldQuestion]: qid, type, question text, slots, gold answer, gold fact ids (row_ids)
  data       {name: sha256}: hashes of the data the gold was made from (copied into the report)
  writers    the models that wrote the papers (webis), so a report can say when the judge is the same model

Answers file (JSONL, one `Record` per question; the same for every system):
  qid, system
  answer         the final answer text (null: the system gave none)
  cannot_answer  the system said it cannot answer
  citations      paper ids the answer cites
  find           what the system retrieved: [{paper, screen, passages: [{start, end}]}], offsets into paper.md
                 (null: the system reports no retrieval)
  structured     only for a staged pipeline with typed outputs (evqa): {spec, rows, answer}; null for a text-only
                 system. With it the pipeline layers (L2, structured L3, advisor, blame) are scored too.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

GOLD_FORMAT = "thesis-scorer/gold-1"


class _Open(BaseModel):
    model_config = ConfigDict(extra="allow")


class _Lax(BaseModel):
    model_config = ConfigDict(extra="ignore")


# ---------------------------------------------------------------- gold
class Fact(_Open):
    """One true value (a seed fact)."""
    id: str
    paper: str
    subject: str
    comparator: str | None = None
    measure: str
    measure_alt: list[str] = []
    context: str                       # the patient group (or other setting) the value holds for
    dose: str | int | float | None = None   # as the seed prints it ("20", "2.5")
    dose_unit: str | None = None       # unit IRI
    week: str | int | float | None = None
    time_unit: str | None = None
    value: str                         # decimal as stored ("-0.90" keeps its zero)
    unit: str                          # unit IRI
    l0_spans: list[tuple[int, int]] = []   # [start, end) in paper.md where the value is written
    l0_ambiguous: bool = False         # every span was a tie with another fact of the same value


class GoldQuestion(_Open):
    qid: str
    type: str                          # lookup | effect | best | trend | list | conflict | absent | near_miss | out_of_scope
    question: str = ""                 # the text the systems were asked
    split: str | None = None
    slots: dict[str, Any] = {}
    open_columns: list[str] = []
    row_ids: list[str] = []            # gold fact ids
    answer: dict[str, Any] = {}        # gold answer: columns, table, groups, series, papers, ...
    spec: dict[str, Any] = {}          # extra.near: the closest real facts of a near_miss question
    labels: dict[str, Any] = {}        # context: label of a fixed context slot; measure: {measure, measure_alt}


class Entity(_Open):
    """A named thing of a paperfactory domain (a trial, a court decision, a material)."""
    kind: str
    label: str
    alt: list[str] = []


class GoldFile(BaseModel):
    format: Literal["thesis-scorer/gold-1"] = GOLD_FORMAT
    domain: str
    kind: Literal["seed", "paperfactory", "webis"] = "seed"
    split: str | None = None
    units: dict[str, dict[str, Any]]
    names: dict[str, str] = {}
    papers: list[str] = []
    entities: dict[str, Entity] = {}
    facts: dict[str, Fact] = {}
    questions: list[GoldQuestion]
    data: dict[str, str] = {}
    writers: list[str] = []


# ---------------------------------------------------------------- answers
class Passage(_Lax):
    start: int
    end: int


class FindHit(_Lax):
    paper: str
    screen: Literal["yes", "no", "unsure"] = "unsure"
    passages: list[Passage] = []


class Name(_Lax):
    label: str
    synonyms: list[str] = []


class OpenPoint(_Lax):
    id: str
    choice: str


class Spec(_Lax):
    type: str
    subjects: list[Name] = []
    measure: Name = Name(label="")
    fixed: dict[str, str] = {}
    open_points: list[OpenPoint] = []
    columns: list[str] = []
    higher_is_better: bool | None = None
    best_by: str | None = None
    trend_by: str | None = None


class StdValue(_Lax):
    value: str
    unit: str


class Setting(_Lax):
    dimension: str
    value: str = "not stated"


class SettingSet(_Lax):
    settings: list[Setting] = []


class Row(_Lax):
    paper: str
    subject: str
    comparator: str | None = None
    measure: str
    patient_group: str | None = None
    patient_group_raw: str | None = None
    setting_set: SettingSet | None = None
    dose: str | None = None
    time_point: str | None = None
    std: StdValue | None = None
    quote_start: int = -1
    quote_end: int = -1
    quote_ok: bool = False
    dropped: str | None = None


class AnswerRow(_Lax):
    cells: dict[str, str]
    value: str
    unit: str
    rows: list[int] = []


class BestGroup(_Lax):
    group: dict[str, str] = {}
    winner: str | None = None
    status: str = "winner"
    ranking: list[dict[str, Any]] = []


class EffectEntry(_Lax):
    group: dict[str, str] = {}
    a: str
    b: str
    difference: str
    unit: str
    verdict: str
    rows: list[int] = []


class TrendSeries(_Lax):
    group: dict[str, str] = {}
    axis: str
    points: list[dict[str, Any]] = []
    direction: str


class PaperEntry(_Lax):
    paper: str


class Conflict(_Lax):
    cells: dict[str, str]
    values: list[dict[str, Any]] = []


class StructuredAnswer(_Lax):
    table: list[AnswerRow] = []
    groups: list[BestGroup] = []
    not_reported: bool = False
    effects: list[EffectEntry] = []
    trend: list[TrendSeries] = []
    papers: list[PaperEntry] = []
    conflicts: list[Conflict] = []


class Structured(_Lax):
    spec: Spec | None = None           # null: missing
    rows: list[Row] | None = None      # indexes into this list are the `rows` of answer items
    answer: StructuredAnswer | None = None


class Record(_Lax):
    qid: str
    system: str = ""
    answer: str | None = None
    cannot_answer: bool = False
    citations: list[str] = []
    find: list[FindHit] | None = None
    structured: Structured | None = None


class TextClaim(_Lax):
    """One value an answer text states, as the reader model wrote it."""
    value_text: str = ""
    subject: str = ""
    comparator: str = ""
    measure: str = ""
    time_point: str = ""
    dose: str = ""
    patient_group: str = ""
    paper: str = ""
    quote: str = ""


class TextClaims(BaseModel):
    """claims.json: the claims kept (code checks passed) and the ones dropped, with why."""
    qid: str
    text_sha256: str
    model: str
    claims: list[TextClaim] = []
    dropped: list[dict[str, Any]] = []


# ---------------------------------------------------------------- io
def load_gold(path: Path) -> GoldFile:
    return GoldFile.model_validate_json(Path(path).read_text(encoding="utf-8"))


def load_records(path: Path) -> list[Record]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [Record.model_validate(json.loads(x)) for x in lines if x.strip()]

