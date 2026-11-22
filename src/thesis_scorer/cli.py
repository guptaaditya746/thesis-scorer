"""thesis-scorer command line. Every command reads a gold file and an answers file (schema.py) and prints JSON.

    thesis-scorer score GOLD ANSWERS [--out report.json] [--questions Q1,Q2] [--text [--reader M] [--judge M]]
    thesis-scorer judge-labels GOLD ANSWERS [--judge M] [--out f.json]
    thesis-scorer judge-population GOLD ANSWERS [--judge M] [--out f.json]
    thesis-scorer compare BASE.json OTHER.json [--key l3_text]      paired bootstrap of a per-question score
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from thesis_scorer import api, bootstrap, judge, structured, text
from thesis_scorer.gold import Gold
from thesis_scorer.llm import Chat
from thesis_scorer.schema import load_records


def _write(out: dict[str, Any], path: Path | None, show: dict[str, Any] | None = None) -> None:
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out if show is None else show, indent=2))


def _qids(a: argparse.Namespace) -> list[str] | None:
    return a.questions.split(",") if a.questions else None


def cmd_score(a: argparse.Namespace) -> int:
    kw: dict[str, Any] = {}
    if a.text:
        kw = {"reader": Chat(a.reader), "judge": Chat(a.judge), "claims_dir": a.claims_dir}
    out = api.score_files(a.gold, a.answers, _qids(a), **kw)
    _write(out, a.out, out["totals"] if a.out else None)
    return 0


def cmd_judge_labels(a: argparse.Namespace) -> int:
    gold = Gold.load(a.gold)
    recs = {r.qid: r for r in load_records(a.answers)}
    _write(judge.label_judge(gold, recs, Chat(a.judge), _qids(a)), a.out)
    return 0


def cmd_judge_population(a: argparse.Namespace) -> int:
    gold = Gold.load(a.gold)
    recs = {r.qid: r for r in load_records(a.answers)}
    report = structured.score(gold, recs, _qids(a) or list(gold.questions))
    _write(judge.population_judge(gold, recs, report, Chat(a.judge)), a.out)
    return 0


def paired(base: dict[str, Any], other: dict[str, Any], key: str) -> dict[str, Any]:
    """Mean per-question `key` score of other minus base over the answerable questions both scored, with a paired
    bootstrap interval (bootstrap.py)."""
    bq, oq = base["questions"], other["questions"]

    def s(q: dict[str, Any]) -> Any:
        return (q.get(key) or {}).get("score")
    common = [q for q in bq if q in oq and bq[q].get("answerable", True) and s(bq[q]) is not None
              and s(oq[q]) is not None]
    a = [float(s(bq[q])) for q in common]
    b = [float(s(oq[q])) for q in common]
    diff = round(sum(b) / len(b) - sum(a) / len(a), 4) if common else None
    iv = bootstrap.paired_interval(a, b) if common else None
    return {"key": key, "questions": len(common), "difference": diff, "interval": iv,
            "may_be_noise": bootstrap.contains_zero(iv), "method": bootstrap.METHOD}


def cmd_compare(a: argparse.Namespace) -> int:
    base, other = (json.loads(Path(p).read_text(encoding="utf-8")) for p in (a.base, a.other))
    _write(paired(base, other, a.key), None)
    return 0


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="thesis-scorer", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def files(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("gold", type=Path, help="gold file (JSON, schema.GoldFile)")
        sp.add_argument("answers", type=Path, help="answers file (JSONL, one schema.Record per question)")
        sp.add_argument("--questions", help="comma-separated qids (default: every gold question)")
        sp.add_argument("--out", type=Path, help="write the full result here (stdout then shows the totals)")

    s = sub.add_parser("score", help="score a system's answers")
    files(s)
    s.add_argument("--text", action="store_true", help="also score the answer texts (LLM reader and judge)")
    s.add_argument("--reader", default=text.READER, help=f"reader model (default {text.READER})")
    s.add_argument("--judge", default=text.JUDGE, help=f"patient-group judge model (default {text.JUDGE})")
    s.add_argument("--claims-dir", type=Path, help="keep <dir>/<qid>/claims.json (reused for the same text)")
    s.set_defaults(fn=cmd_score)
    for name, fn in (("judge-labels", cmd_judge_labels), ("judge-population", cmd_judge_population)):
        j = sub.add_parser(name, help=(judge.__doc__ or "").splitlines()[0])
        files(j)
        j.add_argument("--judge", default=text.JUDGE)
        j.set_defaults(fn=fn)
    c = sub.add_parser("compare", help="paired difference of two reports on one per-question score")
    c.add_argument("base", type=Path)
    c.add_argument("other", type=Path)
    c.add_argument("--key", default="l3_text", help="l3_text (every system) or l3 (structured systems)")
    c.set_defaults(fn=cmd_compare)
    return p


def main(argv: list[str] | None = None) -> int:
    a = parser().parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
