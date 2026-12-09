"""thesis-scorer command line. Every command reads a gold file and an answers file (schema.py) and prints JSON.

    thesis-scorer score GOLD ANSWERS [--out report.json] [--questions Q1,Q2] [--text [--reader M] [--judge M]]
    thesis-scorer judge-labels GOLD ANSWERS [--judge M] [--out f.json]
    thesis-scorer judge-population GOLD ANSWERS [--judge M] [--out f.json]
    thesis-scorer compare BASE.json OTHER.json [--key l3_text]      paired bootstrap of a per-question score
    thesis-scorer webis-gold DATASET_DIR SEED_DIR --out gold.json [--split practice|locked]
    thesis-scorer baseline {always-not-reported,no-papers} GOLD --out answers.jsonl [--model M]
    thesis-scorer agreement REPORT.json LABELS.json      judge vs hand labels {qid: true|false}

A webis gold (kind "webis") is always scored with its reader (webis.py; --reader, default Haiku through the Claude
gateway); `score` then prints counts with 95% intervals.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from thesis_scorer import api, baselines, bootstrap, judge, structured, text, webis, kgbench
from thesis_scorer.gold import Gold
from thesis_scorer.llm import HAIKU, Chat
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
    gold = Gold.load(a.gold)
    if gold.is_webis:
        out = api.score(gold, load_records(a.answers), _qids(a), reader=Chat(a.reader))
        if a.out is not None:
            a.out.parent.mkdir(parents=True, exist_ok=True)
            a.out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
        print("\n".join(webis.summary(out)))
        return 0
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


def cmd_webis_gold(a: argparse.Namespace) -> int:
    out = webis.gold_file(a.dataset_dir, a.seed_dir, a.split)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{a.out}: {len(out['questions'])} questions, {len(out['facts'])} facts")
    return 0


def cmd_baseline(a: argparse.Namespace) -> int:
    qs = [{"qid": q.qid, "question": q.question} for q in Gold.load(a.gold).file.questions]
    recs = baselines.always_not_reported(qs) if a.kind == "always-not-reported" else \
        baselines.no_papers(qs, Chat(a.model))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text("".join(r.model_dump_json() + "\n" for r in recs), encoding="utf-8")
    print(f"{a.out}: {len(recs)} answers ({a.kind})")
    return 0


def cmd_agreement(a: argparse.Namespace) -> int:
    rep, labels = (json.loads(Path(p).read_text(encoding="utf-8")) for p in (a.report, a.labels))
    _write(webis.agreement(rep, labels), None)
    return 0


def cmd_compare(a: argparse.Namespace) -> int:
    base, other = (json.loads(Path(p).read_text(encoding="utf-8")) for p in (a.base, a.other))
    _write(paired(base, other, a.key), None)
    return 0


def cmd_score_kgbench(a: argparse.Namespace) -> int:
    records = {}
    for path in a.answers.glob("*.json"):
        record = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(record, dict) and record.get("qid"):
            if record["qid"] in records:
                raise ValueError(f"Duplicate question: {record['qid']}")
            records[record["qid"]] = record
    out = kgbench.score(a.corpus, records, kgbench.MiniLM())
    _write(out, a.out)
    return 0


def cmd_kgbench_compare(a: argparse.Namespace) -> int:
    base, other = (json.loads(path.read_text(encoding="utf-8")) for path in (a.base, a.other))
    _write(kgbench.compare(base, other), a.out)
    return 0


def cmd_kgbench_audit(a: argparse.Namespace) -> int:
    base, other = (json.loads(path.read_text(encoding="utf-8")) for path in (a.base, a.other))
    _write(kgbench.audit_sample(base, other, a.count, a.seed), a.out)
    return 0


def cmd_validate_kgbench_nli(a: argparse.Namespace) -> int:
    cases = json.loads(a.cases.read_text(encoding="utf-8"))
    _write(kgbench.validate_nli(cases, kgbench.MiniLM()), a.out)
    return 0


def cmd_kgbench_audit_agreement(a: argparse.Namespace) -> int:
    audit = json.loads(a.audit.read_text(encoding="utf-8"))
    _write(kgbench.audit_agreement(audit), a.out)
    return 0


def cmd_kgbench_source_facts(a: argparse.Namespace) -> int:
    gold, evidence, _ = kgbench.load_corpus(a.corpus)
    if a.out.exists():
        raise FileExistsError(a.out)
    _write(kgbench.source_fact_annotations(gold, evidence), a.out)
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

    kg = sub.add_parser("score-kgbench", help="score simplified kgbench prose gold")
    kg.add_argument("corpus", type=Path, help="run directory containing public/ and private/")
    kg.add_argument("answers", type=Path, help="directory of per-question JSON records")
    kg.add_argument("--out", type=Path)
    kg.set_defaults(fn=cmd_score_kgbench)
    kc = sub.add_parser("compare-kgbench", help="compare paired kgbench reports")
    kc.add_argument("base", type=Path)
    kc.add_argument("other", type=Path)
    kc.add_argument("--out", type=Path)
    kc.set_defaults(fn=cmd_kgbench_compare)
    ka = sub.add_parser("audit-kgbench", help="sample paired answers for independent review")
    ka.add_argument("base", type=Path)
    ka.add_argument("other", type=Path)
    ka.add_argument("--count", type=int, default=8)
    ka.add_argument("--seed", type=int, default=0)
    ka.add_argument("--out", type=Path, required=True)
    ka.set_defaults(fn=cmd_kgbench_audit)
    kv = sub.add_parser("validate-kgbench-nli", help="score labeled NLI practice pairs")
    kv.add_argument("cases", type=Path)
    kv.add_argument("--out", type=Path)
    kv.set_defaults(fn=cmd_validate_kgbench_nli)
    kag = sub.add_parser("kgbench-audit-agreement", help="compare adjudicated human labels with the automated result")
    kag.add_argument("audit", type=Path)
    kag.add_argument("--out", type=Path)
    kag.set_defaults(fn=cmd_kgbench_audit_agreement)
    kf = sub.add_parser("kgbench-source-facts", help="create source quotation annotations")
    kf.add_argument("corpus", type=Path)
    kf.add_argument("--out", type=Path, required=True)
    kf.set_defaults(fn=cmd_kgbench_source_facts)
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
    w = sub.add_parser("webis-gold", help="the scorer's gold file from the paper-factory Webis export")
    w.add_argument("dataset_dir", type=Path, help="data/dataset/webis (questions.jsonl, gold.jsonl)")
    w.add_argument("seed_dir", type=Path, help="data/seed/webis (world.json, facts.jsonl)")
    w.add_argument("--split", choices=["practice", "locked"], default=None, help="keep one split (default: all)")
    w.add_argument("--out", type=Path, required=True)
    w.set_defaults(fn=cmd_webis_gold)
    b = sub.add_parser("baseline", help="answers of a floor baseline (baselines.py)")
    b.add_argument("kind", choices=["always-not-reported", "no-papers"])
    b.add_argument("gold", type=Path)
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--model", default=HAIKU, help=f"no-papers model (default {HAIKU}, Claude gateway)")
    b.set_defaults(fn=cmd_baseline)
    g = sub.add_parser("agreement", help="judge vs hand labels of a webis report")
    g.add_argument("report", type=Path)
    g.add_argument("labels", type=Path, help="JSON {qid: true|false}")
    g.set_defaults(fn=cmd_agreement)
    return p


def main(argv: list[str] | None = None) -> int:
    a = parser().parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
