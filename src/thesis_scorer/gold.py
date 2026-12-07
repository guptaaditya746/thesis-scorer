"""The gold file in memory: facts as dicts, questions by qid, spans by fact and by paper."""
from __future__ import annotations

from functools import cached_property
from pathlib import Path
from typing import Any

from thesis_scorer import values
from thesis_scorer.schema import GoldFile, load_gold


class Gold:
    def __init__(self, file: GoldFile) -> None:
        values.use_units(file.units)
        self.file = file
        self.domain = file.domain
        self.kind = file.kind
        self.entities: dict[str, dict[str, Any]] = {k: e.model_dump() for k, e in file.entities.items()}
        self.names = dict(file.names)
        self.papers = list(file.papers)
        self.facts: dict[str, dict[str, Any]] = {k: f.model_dump() for k, f in file.facts.items()}
        self.questions: dict[str, dict[str, Any]] = {q.qid: q.model_dump() for q in file.questions}

    @classmethod
    def load(cls, path: Path) -> Gold:
        return cls(load_gold(path))

    @property
    def is_pf(self) -> bool:
        """A paperfactory gold: text score only (schema.py, kind)."""
        return self.kind == "paperfactory"

    @property
    def is_webis(self) -> bool:
        """A Webis made-up-paper gold: scored by webis.py (schema.py, kind)."""
        return self.kind == "webis"

    @cached_property
    def contexts(self) -> tuple[str, ...]:
        return tuple(sorted({f["context"] for f in self.facts.values()}))

    def spans(self, fid: str) -> tuple[tuple[int, int], ...]:
        f = self.facts.get(fid)
        return tuple((int(s), int(e)) for s, e in f["l0_spans"]) if f else ()

    def ambiguous(self, fid: str) -> bool:
        return bool(self.facts.get(fid, {}).get("l0_ambiguous"))

    @cached_property
    def _by_paper(self) -> dict[str, dict[str, tuple[tuple[int, int], ...]]]:
        out: dict[str, dict[str, tuple[tuple[int, int], ...]]] = {}
        for fid, f in self.facts.items():
            out.setdefault(f["paper"], {})[fid] = self.spans(fid)
        return out

    def spans_of_paper(self, paper: str) -> dict[str, tuple[tuple[int, int], ...]]:
        """Fact id -> spans, for the facts of one paper."""
        return self._by_paper.get(paper, {})
