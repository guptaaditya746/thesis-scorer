"""Scoring for kgbench prose gold and observed source spans."""
from __future__ import annotations

import hashlib
import json
import re
from statistics import median, quantiles
from pathlib import Path
from typing import Any

MODEL = "cross-encoder/nli-MiniLM2-L6-H768"
REVISION = "9aa22b250d25a10ac39ab4a6b2bc28213507cb0c"
JUDGE = "sentence-windows-v3"
# v1 (before 10 Dec 2026): whole answer as premise when <=512 tokens; an NLI contradiction failed the rubric.
# v2: 1-3 sentence windows. v3: as v2, but an NLI contradiction is only a review flag and no longer fails
# rubric_complete (hand check on the dev pilot: 0 of 4 v2 contradictions were real).


def load_corpus(root: Path) -> tuple[list[dict], dict, dict]:
    gold = json.loads((root / "private/gold.json").read_text())
    ledger = json.loads((root / "private/ledger.json").read_text())
    papers = {}
    for pid, document in ledger["documents"].items():
        data = (root / document["file"]).read_bytes()
        if hashlib.sha256(data).hexdigest() != document["sha256"]:
            raise ValueError(f"Paper hash mismatch: {pid}")
        papers[pid] = data.decode("utf-8")
    evidence = {}
    for item in ledger["evidence"]:
        paper = papers[item["paper_id"]]
        if paper[item["start"]:item["end"]] != item["quote"]:
            raise ValueError(f"Invalid evidence offsets: {item['id']}")
        if item["id"] in evidence:
            raise ValueError(f"Duplicate evidence: {item['id']}")
        evidence[item["id"]] = item
    for question in gold:
        for item in items(question):
            if not item.get("evidence_sets") or any(not group for group in item["evidence_sets"]):
                raise ValueError(f"Missing evidence set for {question['question_id']}")
            for group in item["evidence_sets"]:
                for ref in group:
                    if ref not in evidence:
                        raise ValueError(f"Unknown evidence {ref}")
    return gold, evidence, papers


def load_global(runs: Path, collections: list[str] | None = None,
                fixes: Path | None = None) -> tuple[list[dict], dict, dict, dict]:
    """All collections as ONE corpus with global ids: paper `H03_PaperA`, evidence `H03:E001`, question `H03_Q01`.
    `collections` are folder names under `runs` (default: every `heldout_H??`). Each collection is checked by
    load_corpus (paper hashes, exact quotes). Gold content is unchanged; only ids are prefixed. Returns gold,
    evidence, papers and a corpus manifest (paper id -> sha256, plus one hash over all of it). `fixes` is a gold
    fix file (overlay); see apply_fixes. gold.json files are never changed."""
    names = collections or sorted(p.name for p in runs.glob("heldout_H[0-9][0-9]") if p.is_dir())
    if not names:
        raise ValueError(f"No collections under {runs}")
    gold, evidence, papers, hashes, gold_hashes = [], {}, {}, {}, {}
    for name in names:
        m = re.fullmatch(r"heldout_(H\d+)", name)
        key = m.group(1) if m else name
        if "_" in key or ":" in key:
            raise ValueError(f"Collection key must not contain '_' or ':': {key}")
        g, ev, pp = load_corpus(runs / name)
        gold_hashes[key] = hashlib.sha256((runs / name / "private/gold.json").read_bytes()).hexdigest()
        ledger = json.loads((runs / name / "private/ledger.json").read_text())
        for pid, text in pp.items():
            papers[f"{key}_{pid}"] = text
            hashes[f"{key}_{pid}"] = ledger["documents"][pid]["sha256"]
        for eid, item in ev.items():
            evidence[f"{key}:{eid}"] = {**item, "id": f"{key}:{eid}", "paper_id": f"{key}_{item['paper_id']}"}
        for q in g:
            q = json.loads(json.dumps(q))
            q["question_id"] = f"{key}_{q['question_id']}"
            q["generation_group"] = key
            for item in items(q) + q.get("optional_context", []):
                item["evidence_sets"] = [[f"{key}:{e}" for e in group] for group in item.get("evidence_sets", [])]
            gold.append(q)
    digest = hashlib.sha256(json.dumps(sorted(hashes.items())).encode()).hexdigest()
    applied = apply_fixes(gold, gold_hashes, fixes, evidence=evidence, papers=papers) if fixes else None
    if applied and collections is None and applied["not_loaded"]:
        raise ValueError(f"Whole-corpus run did not apply accepted fixes: {applied['not_loaded']}")
    return gold, evidence, papers, {"collections": names, "papers": hashes, "sha256": digest,
                                    "gold": gold_hashes, "gold_fixes": applied}


FIX_STATUSES = {"accepted", "proposed", "rejected"}


def apply_fixes(gold: list[dict], gold_hashes: dict, path: Path, local_key: str | None = None,
                evidence: dict | None = None, papers: dict | None = None) -> dict:
    """Apply a versioned gold fix file in memory (gold.json is never changed). Raises ValueError if: a loaded
    group's gold.json differs from the hash the file was written against; a fix names a group the file has no
    hash for (catches prefix typos like H3_Q20); a status is not in FIX_STATUSES; a fixed question is missing;
    or a field no longer holds the fix's `old` value. Only 'accepted' fixes are applied. A loaded group with no
    base hash is allowed on purpose (e.g. a new group no fix touches yet); a fix aimed at it still raises.
    `local_key`: gold holds one group with local ids (Q01), as in one-group scoring.
    A fix with "op": "add_evidence_set" appends one evidence set to a point (`target`: its id, or QL<n> for the
    n-th essential qualification). Its `evidence` items are new spans ({paper, start, end, quote}; the quote must
    equal the paper text at those offsets) or existing ones ({gold_evidence}); new spans are added to `evidence`
    as "<fix id>:<n>". In one-group scoring a set that uses another group's paper is listed in not_loaded.
    Returns version, file hash, applied fix ids and accepted fixes skipped because their group is not loaded."""
    data = path.read_bytes()
    spec = json.loads(data)
    base = spec.get("base_gold_sha256", {})
    for key, digest in gold_hashes.items():
        if key in base and base[key] != digest:
            raise ValueError(f"Gold fix file was written for another gold.json of {key}")
    by_id = {(f"{local_key}_{q['question_id']}" if local_key else q["question_id"]): q for q in gold}
    applied, not_loaded = [], []
    for fix in spec.get("fixes", []):
        if fix.get("status") not in FIX_STATUSES:
            raise ValueError(f"Gold fix {fix.get('id')}: unknown status {fix.get('status')!r}")
        key = fix["question_id"].split("_")[0]
        if key not in base:
            raise ValueError(f"Gold fix {fix.get('id')}: unknown group {key!r} in {fix['question_id']}")
        if fix["status"] != "accepted":
            continue
        if key not in gold_hashes:
            not_loaded.append(fix["id"])
            continue
        q = by_id.get(fix["question_id"])
        if q is None:
            raise ValueError(f"Gold fix {fix['id']}: unknown question {fix['question_id']}")
        op = fix.get("op", "set_field")
        if op in ("add_evidence_set", "add_point", "edit_point"):
            done = {"add_evidence_set": _add_evidence_set, "add_point": _add_point,
                    "edit_point": _edit_point}[op](fix, q, evidence, papers, local_key)
            (applied if done else not_loaded).append(fix["id"])
            continue
        if op != "set_field":
            raise ValueError(f"Gold fix {fix['id']}: unknown op {op!r}")
        if q.get(fix["field"]) != fix["old"]:
            raise ValueError(f"Gold fix {fix['id']}: {fix['question_id']}.{fix['field']} is not {fix['old']!r}")
        q[fix["field"]] = fix["new"]
        applied.append(fix["id"])
    exclusions = {}
    for qid, reason in spec.get("primary_exclusions", {}).items():
        key = qid.split("_")[0]
        if key not in base:
            raise ValueError(f"Primary exclusion {qid}: unknown group {key!r}")
        if not reason:
            raise ValueError(f"Primary exclusion {qid}: a reason is required")
        if key in gold_hashes:
            if qid not in by_id:
                raise ValueError(f"Primary exclusion {qid}: unknown question")
            exclusions[qid.split("_", 1)[1] if local_key else qid] = reason
    return {"file": str(path), "version": spec.get("version"), "sha256": hashlib.sha256(data).hexdigest(),
            "applied": applied, "not_loaded": not_loaded, "primary_exclusions": exclusions}


def _find_item(fix: dict, q: dict, target: str) -> dict:
    quals = q.get("essential_qualifications", [])
    if re.fullmatch(r"QL\d+", target) and 1 <= int(target[2:]) <= len(quals):
        return quals[int(target[2:]) - 1]
    item = next((x for x in q.get("required_propositions", []) if x.get("id") == target), None)
    if item is None:
        raise ValueError(f"Gold fix {fix['id']}: {fix['question_id']} has no point {target!r}")
    return item


def _resolve_sets(fix: dict, sets: list[list[dict]], evidence: dict | None, papers: dict | None,
                  local_key: str | None) -> tuple[list[list[str]], dict] | None:
    """Evidence items -> evidence ids. New spans become "<fix id>:<n>" (numbered across all sets of the fix).
    None when a set uses another group's paper in one-group scoring."""
    if evidence is None or papers is None:
        raise ValueError(f"Gold fix {fix['id']}: {fix.get('op')} needs the evidence and papers")
    if not sets or any(not group for group in sets):
        raise ValueError(f"Gold fix {fix['id']}: empty evidence set")

    def local(ref: str, sep: str) -> str | None:
        if local_key is None:
            return ref
        return ref.split(sep, 1)[1] if ref.startswith(f"{local_key}{sep}") else None

    out, new, n = [], {}, 0
    for items in sets:
        group = []
        for e in items:
            if "gold_evidence" in e:
                ref = local(e["gold_evidence"], ":")
                if ref is None:
                    return None
                if ref not in evidence:
                    raise ValueError(f"Gold fix {fix['id']}: unknown evidence {e['gold_evidence']}")
                group.append(ref)
                continue
            n += 1
            pid = local(e["paper"], "_")
            if pid is None:
                return None
            if pid not in papers or papers[pid][e["start"]:e["end"]] != e["quote"] or not e["quote"].strip():
                raise ValueError(f"Gold fix {fix['id']}: evidence {n} does not match {e['paper']} at its offsets")
            ref = f"{fix['id']}:{n}"
            new[ref] = {"id": ref, "paper_id": pid, "start": e["start"], "end": e["end"], "quote": e["quote"]}
            group.append(ref)
        out.append(group)
    if any(ref in evidence for ref in new):
        raise ValueError(f"Gold fix {fix['id']}: evidence ids already exist")
    return out, new


def _add_point(fix: dict, q: dict, evidence: dict | None, papers: dict | None, local_key: str | None) -> bool:
    """Append a new point to required_propositions, essential_qualifications or optional_context."""
    lists = ("required_propositions", "essential_qualifications", "optional_context")
    if fix["list"] not in lists:
        raise ValueError(f"Gold fix {fix['id']}: list must be one of {lists}")
    point = dict(fix["point"])
    if not (point.get("meaning") or point.get("text")):
        raise ValueError(f"Gold fix {fix['id']}: the new point has no text")
    if point.get("id") and any(x.get("id") == point["id"] for x in q.get("required_propositions", [])):
        raise ValueError(f"Gold fix {fix['id']}: {fix['question_id']} already has point {point['id']}")
    got = _resolve_sets(fix, fix["evidence_sets"], evidence, papers, local_key)
    if got is None:
        return False
    sets, new = got
    evidence.update(new)
    q.setdefault(fix["list"], []).append({**point, "evidence_sets": sets})
    return True


def _edit_point(fix: dict, q: dict, evidence: dict | None, papers: dict | None, local_key: str | None) -> bool:
    """Change a point's wording and/or evidence sets; `old` must match what the gold holds now."""
    item = _find_item(fix, q, fix["target"])
    for key, old in fix["old"].items():
        now = item.get(key)
        if key == "evidence_sets" and local_key:
            now = [[f"{local_key}:{e}" for e in group] for group in now]
        if now != old:
            raise ValueError(f"Gold fix {fix['id']}: {fix['question_id']} {fix['target']}.{key} is not the fix's old value")
    if set(fix["new"]) != set(fix["old"]):
        raise ValueError(f"Gold fix {fix['id']}: old and new must name the same keys")
    new_ev = {}
    if "evidence_sets" in fix["new"]:
        got = _resolve_sets(fix, fix["new"]["evidence_sets"], evidence, papers, local_key)
        if got is None:
            return False
        sets, new_ev = got
    for key, value in fix["new"].items():
        item[key] = sets if key == "evidence_sets" else value
    evidence.update(new_ev)
    return True


def _add_evidence_set(fix: dict, q: dict, evidence: dict | None, papers: dict | None,
                      local_key: str | None) -> bool:
    if evidence is None or papers is None:
        raise ValueError(f"Gold fix {fix['id']}: add_evidence_set needs the evidence and papers")
    target = fix["target"]
    quals = q.get("essential_qualifications", [])
    if re.fullmatch(r"QL\d+", target) and 1 <= int(target[2:]) <= len(quals):
        item = quals[int(target[2:]) - 1]
    else:
        item = next((x for x in q.get("required_propositions", []) if x.get("id") == target), None)
    if item is None:
        raise ValueError(f"Gold fix {fix['id']}: {fix['question_id']} has no point {target!r}")
    if not fix.get("evidence"):
        raise ValueError(f"Gold fix {fix['id']}: empty evidence set")

    def local(ref: str, sep: str) -> str | None:  # global id -> id in this scoring run (None: other group)
        if local_key is None:
            return ref
        return ref.split(sep, 1)[1] if ref.startswith(f"{local_key}{sep}") else None

    group, new = [], {}
    for n, e in enumerate(fix["evidence"], 1):
        if "gold_evidence" in e:
            ref = local(e["gold_evidence"], ":")
            if ref is None:
                return False
            if ref not in evidence:
                raise ValueError(f"Gold fix {fix['id']}: unknown evidence {e['gold_evidence']}")
            group.append(ref)
            continue
        pid = local(e["paper"], "_")
        if pid is None:
            return False
        if pid not in papers or papers[pid][e["start"]:e["end"]] != e["quote"] or not e["quote"].strip():
            raise ValueError(f"Gold fix {fix['id']}: evidence {n} does not match {e['paper']} at its offsets")
        ref = f"{fix['id']}:{n}"
        new[ref] = {"id": ref, "paper_id": pid, "start": e["start"], "end": e["end"], "quote": e["quote"]}
        group.append(ref)
    if any(ref in evidence for ref in new):
        raise ValueError(f"Gold fix {fix['id']}: evidence ids already exist")
    if group in item["evidence_sets"]:
        raise ValueError(f"Gold fix {fix['id']}: {fix['question_id']} {target} already has this evidence set")
    evidence.update(new)
    item["evidence_sets"].append(group)
    return True


def items(question: dict) -> list[dict]:
    return question.get("required_propositions", []) + question.get("essential_qualifications", [])


def locate(text: str, paper: str) -> tuple[int, int] | None:
    """Return a unique exact or whitespace-normalized mapping to original offsets."""
    if not text or not text.strip():
        return None
    pattern = r"\s+".join(re.escape(part) for part in text.split())
    matches = list(re.finditer(pattern, paper))
    return (matches[0].start(), matches[0].end()) if len(matches) == 1 else None


def covered(span: dict, passages: list[dict]) -> bool:
    start, end = span["start"], span["end"]
    intervals = sorted((p["start"], p["end"]) for p in passages if p["paper"] == span["paper_id"])
    for a, b in intervals:
        if a > start:
            break
        if b > start:
            start = b
        if start >= end:
            return True
    return False


def retrieval(question: dict, evidence: dict, papers_opened: set[str], passages: list[dict]) -> dict:
    scores = []
    paper_pass = True
    complete = True
    annotated = set()
    for item in items(question):
        sets = item["evidence_sets"]
        annotated.update(evidence[e]["paper_id"] for group in sets for e in group)
        paper_pass &= any(all(evidence[e]["paper_id"] in papers_opened for e in group) for group in sets)
        recalls = [sum(covered(evidence[e], passages) for e in group) / len(group) for group in sets]
        scores.append(max(recalls))
        complete &= max(recalls) == 1
    return {"paper_pass": paper_pass, "unneeded_papers": sorted(papers_opened - annotated),
            "find_recall": sum(scores) / len(scores) if scores else None, "complete_evidence": complete}


class MiniLM:
    def __init__(self) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
        self.model = AutoModelForSequenceClassification.from_pretrained(MODEL, revision=REVISION).eval()

    def pair(self, premise: str, hypothesis: str) -> dict:
        if len(self.tokenizer(premise, hypothesis)["input_ids"]) > 512:
            raise ValueError("NLI pair exceeds 512 tokens")
        inputs = self.tokenizer(premise, hypothesis, return_tensors="pt")
        with self.torch.no_grad():
            probs = self.model(**inputs).logits.softmax(dim=-1)[0].tolist()
        return {self.model.config.id2label[i].lower(): value for i, value in enumerate(probs)}

    def evaluate(self, premise: str, hypothesis: str) -> dict:
        """Judge v2 (JUDGE): the premise is always cut into windows of 1-3 consecutive sentences. A gold point is
        entailed if any window entails it. It is contradicted only if NO window entails it and some window's top
        label is contradiction, so added limit sentences ("X is not reported") cannot cancel a matching sentence."""
        results = [self.pair(window, hypothesis) for window in sentence_windows(premise, hypothesis, self.tokenizer)]
        entailed = any(max(r, key=r.get) == "entailment" for r in results)
        return {"windows": results, "entailment": entailed,
                "contradiction": not entailed and any(max(r, key=r.get) == "contradiction" for r in results)}


def sentence_windows(premise: str, hypothesis: str, tokenizer: Any) -> list[str]:
    sentences = [x for x in re.split(r"(?<=[.!?])\s+", premise.strip()) if x]
    if any(len(tokenizer(x, hypothesis)["input_ids"]) > 512 for x in sentences):
        raise ValueError("A sentence and hypothesis exceed the model limit")
    windows = []
    for i in range(len(sentences)):
        for size in (1, 2, 3):
            window = " ".join(sentences[i:i + size])
            if i + size <= len(sentences) and len(tokenizer(window, hypothesis)["input_ids"]) <= 512:
                windows.append(window)
    return windows


def score_answer(question: dict, answer: str, model: Any) -> dict:
    def score(values: list[str]) -> list[dict]:
        return [{"text": value, **model.evaluate(answer, value)} for value in values]
    claims = score([x["meaning"] for x in question.get("required_propositions", [])])
    caveats = score([x["text"] for x in question.get("essential_qualifications", [])])
    overclaims = score(question.get("unjustified_conclusions", []))
    flagged = any(x["contradiction"] for x in claims + caveats)
    overclaim = any(x["entailment"] for x in overclaims)
    return {"text": answer, "claims": claims, "caveats": caveats, "overclaims": overclaims,
            "claim_coverage": sum(x["entailment"] for x in claims) / len(claims) if claims else None,
            "caveat_coverage": sum(x["entailment"] for x in caveats) / len(caveats) if caveats else None,
            "contradiction": flagged, "overclaim": overclaim,
            "review_flag": flagged,  # NLI contradiction: recorded for hand review, not a failure (JUDGE v3)
            "rubric_complete": all(x["entailment"] for x in claims + caveats) and not overclaim}


def score(root: Path, records: dict[str, dict], model: Any, fixes: Path | None = None) -> dict:
    """One collection, local ids (historical scoring; passages from other collections cannot be scored). Applies
    the same gold fixes as score_global: `fixes`, else ../validation/gold_fixes.json if present."""
    gold, evidence, papers = load_corpus(root)
    if fixes is None and (root.parent / "validation/gold_fixes.json").exists():
        fixes = root.parent / "validation/gold_fixes.json"
    applied = None
    if fixes:
        m = re.fullmatch(r"heldout_(H\d+)", root.name)
        if not m:
            raise ValueError(f"Cannot match gold fixes to collection folder {root.name}")
        digest = hashlib.sha256((root / "private/gold.json").read_bytes()).hexdigest()
        applied = apply_fixes(gold, {m.group(1): digest}, fixes, local_key=m.group(1),
                              evidence=evidence, papers=papers)
    annotation_path = root / "private/source_facts.json"
    source_facts = json.loads(annotation_path.read_text()) if annotation_path.exists() else {}
    result = score_loaded(gold, evidence, papers, records, model, source_facts)
    return {**result, **primary_summary(result, applied), "gold_fixes": applied}


def score_global(runs: Path, records: dict[str, dict], model: Any, collections: list[str] | None = None,
                 fixes: Path | None = None) -> dict:
    """Whole corpus, global ids: passages from every collection are kept and checked against every gold span.
    No collection filter; an answer's generation group gives it no advantage. Gold fixes: `fixes`, else
    runs/validation/gold_fixes.json if present; the output's corpus.gold_fixes records which file and version."""
    if fixes is None and (runs / "validation/gold_fixes.json").exists():
        fixes = runs / "validation/gold_fixes.json"
    gold, evidence, papers, corpus = load_global(runs, collections, fixes)
    result = score_loaded(gold, evidence, papers, records, model, {})
    return {**result, **primary_summary(result, corpus["gold_fixes"]), "scope": "global", "corpus": corpus}


def primary_summary(result: dict, fixes: dict | None) -> dict:
    """With primary exclusions in the fix file: a second summary without the excluded questions (the main
    score); `summary` stays the all-question score, so both can be reported."""
    excluded = (fixes or {}).get("primary_exclusions") or {}
    if not excluded:
        return {}
    kept = {qid: v for qid, v in result["questions"].items() if qid not in excluded}
    return {"summary_primary": summarize(kept, len(kept)), "primary_excluded": sorted(excluded)}


def score_loaded(gold: list[dict], evidence: dict, papers: dict, records: dict[str, dict], model: Any,
                 source_facts: dict) -> dict:
    output = {}
    for question in gold:
        qid = question["question_id"]
        record = records.get(qid)
        if record is None or record.get("error") or record.get("status") == "error":
            output[qid] = {"scorable": False}
            continue
        result: dict[str, Any] = {"scorable": True}
        answer = record.get("answer", record.get("sentence"))
        result["answer"] = score_answer(question, answer, model) if isinstance(answer, str) else None
        # PaperQA2 records contain the chunk sent to the summary step.
        if "contexts" in record and "passages" not in record:
            aliases = {f"P{ord(pid[-1]) - ord('A') + 1}": pid for pid in papers if re.fullmatch(r"Paper[A-Z]", pid)}
            passages = []
            opened = set()
            unresolved = []
            for context in record["contexts"] or []:
                pid = context.get("paper")
                pid = pid if pid in papers else aliases.get(pid)
                if pid is None:
                    unresolved.append(context.get("paper"))
                    continue
                opened.add(pid)
                span = locate(context.get("text", ""), papers[pid])
                if span is None:
                    issue = {"paper": context.get("paper"), "reason": "unmapped or ambiguous chunk"}
                    try:
                        issue["candidate"] = fuzzy_candidates(context.get("text", ""), papers[pid])
                    except ImportError:
                        issue["candidate"] = None
                    unresolved.append(issue)
                else:
                    passages.append({"paper": pid, "start": span[0], "end": span[1]})
            if not unresolved:
                record = {**record, "passages": passages, "papers_opened": list(opened)}
            else:
                result["unmapped_contexts"] = unresolved
                if all(isinstance(issue, dict) for issue in unresolved):
                    result["paper_only"] = retrieval(question, evidence, opened, [])
        if "seen" in record and "contexts" not in record and "passages" not in record:
            aliases = {f"P{ord(pid[-1]) - ord('A') + 1}": pid for pid in papers if re.fullmatch(r"Paper[A-Z]", pid)}
            opened = {aliases[ref.split("/", 1)[0]] for ref in record["seen"] if ref.split("/", 1)[0] in aliases}
            result["paper_only"] = retrieval(question, evidence, opened, [])
        # Explicit normalized spans are supported for systems that record exactly what was shown.
        if "passages" in record and "papers_opened" in record:
            passages = record["passages"]
            for p in passages:
                if p["paper"] not in papers or not 0 <= p["start"] < p["end"] <= len(papers[p["paper"]]):
                    raise ValueError(f"Invalid passage in {qid}")
            result["retrieval"] = retrieval(question, evidence, set(record["papers_opened"]), passages)
            result["source_tokens_shown"] = sum(len(model.tokenizer(papers[p['paper']][p['start']:p['end']], add_special_tokens=False)["input_ids"]) for p in passages)
        else:
            result["retrieval"] = result.pop("paper_only", None)
            if result["retrieval"] is not None:
                result["retrieval"]["find_recall"] = None
                result["retrieval"]["complete_evidence"] = None
            result["source_tokens_shown"] = None
            result["retrieval_unavailable"] = "No complete record of source text shown"
        result["extract"] = None
        if "contexts" in record and qid in source_facts and result["retrieval"] is not None and "passages" in record:
            facts = []
            for fact in source_facts[qid]:
                refs = fact["evidence_sets"]
                if any(all(covered(evidence[ref], record["passages"]) for ref in group) for group in refs):
                    # Only summaries of passages containing a supporting span are eligible.
                    summaries = []
                    aliases = {f"P{ord(pid[-1]) - ord('A') + 1}": pid for pid in papers if re.fullmatch(r"Paper[A-Z]", pid)}
                    for context in record["contexts"] or []:
                        pid = context.get("paper")
                        pid = pid if pid in papers else aliases.get(pid)
                        if pid is None:
                            continue
                        span = locate(context.get("text", ""), papers[pid])
                        if span and any(covered(evidence[ref], [{"paper": pid, "start": span[0], "end": span[1]}]) for group in refs for ref in group):
                            summaries.append(context.get("summary", ""))
                    facts.append({"text": fact["text"], **model.evaluate(" ".join(summaries), fact["text"])})
            result["extract"] = {"facts": facts, "retention": sum(f["entailment"] for f in facts) / len(facts) if facts else None}
        result["seconds"] = record.get("seconds")
        result["cost"] = record.get("cost")
        output[qid] = result
    return {"model": MODEL, "revision": REVISION, "judge": JUDGE, "summary": summarize(output, len(gold)),
            "questions": output}


def summarize(output: dict, n_questions: int) -> dict:
    answered = [v for v in output.values() if v.get("answer") is not None]
    found = [v["retrieval"] for v in output.values() if v.get("retrieval") is not None]
    token_counts = [v["source_tokens_shown"] for v in output.values() if v.get("source_tokens_shown") is not None]
    recalls = [v["find_recall"] for v in found if v["find_recall"] is not None]
    claim_scores = [v["answer"]["claim_coverage"] for v in answered if v["answer"]["claim_coverage"] is not None]
    caveat_scores = [v["answer"]["caveat_coverage"] for v in answered if v["answer"]["caveat_coverage"] is not None]
    return {"questions": n_questions, "answer_scorable": len(answered), "paper_scorable": len(found), "retrieval_scorable": len(recalls),
               "paper_pass": sum(v["paper_pass"] for v in found),
               "complete_evidence": sum(v["complete_evidence"] is True for v in found),
               "median_find_recall": median(recalls) if recalls else None,
               "find_recall_iqr": [quantiles(recalls, n=4, method="inclusive")[i] for i in (0, 2)] if len(recalls) > 1 else None,
               "mean_claim_coverage": sum(claim_scores) / len(claim_scores) if claim_scores else None,
               "mean_caveat_coverage": sum(caveat_scores) / len(caveat_scores) if caveat_scores else None,
               "answers_with_contradiction": sum(v["answer"]["contradiction"] for v in answered),
               "answers_with_listed_overclaim": sum(v["answer"]["overclaim"] for v in answered),
               "median_source_tokens": median(token_counts) if token_counts else None,
               "rubric_complete": sum(v["answer"]["rubric_complete"] for v in answered)}


def compare(base: dict, other: dict) -> dict:
    """Paired rubric-complete outcomes, keeping missing answers out of the denominator."""
    pairs = []
    for qid, b in base["questions"].items():
        a = other["questions"].get(qid, {})
        if b.get("answer") is None or a.get("answer") is None:
            continue
        left = b["answer"]["rubric_complete"]
        right = a["answer"]["rubric_complete"]
        pairs.append({"question_id": qid, "base": left, "other": right})
    return {"paired_questions": len(pairs),
            "other_wins": sum(not p["base"] and p["other"] for p in pairs),
            "ties": sum(p["base"] == p["other"] for p in pairs),
            "other_losses": sum(p["base"] and not p["other"] for p in pairs), "questions": pairs}


def audit_sample(base: dict, other: dict, count: int, seed: int) -> dict:
    import random
    candidates = sorted(qid for qid, question in base["questions"].items()
                        if question.get("answer") is not None
                        and other["questions"].get(qid, {}).get("answer") is not None)
    selected = random.Random(seed).sample(candidates, min(count, len(candidates)))
    return {"seed": seed, "questions": [{"question_id": qid, "base": base["questions"][qid]["answer"],
                                           "other": other["questions"][qid]["answer"],
                                           "reviewer_1": None, "reviewer_2": None} for qid in selected]}


def source_fact_annotations(gold: list[dict], evidence: dict) -> dict:
    """Use each referenced source quotation as a directly attributed source fact."""
    annotations = {}
    for question in gold:
        refs = sorted({ref for item in items(question) for group in item["evidence_sets"] for ref in group})
        annotations[question["question_id"]] = [
            {"text": evidence[ref]["quote"], "evidence_sets": [[ref]]} for ref in refs
        ]
    return annotations


def fuzzy_candidates(text: str, paper: str) -> dict | None:
    """Suggest a near match for review, without treating it as observed source text."""
    if not text or not text.strip():
        return None
    from rapidfuzz import fuzz
    match = fuzz.partial_ratio_alignment(text, paper, score_cutoff=85)
    if match is None:
        return None
    return {"start": match.dest_start, "end": match.dest_end, "similarity": match.score}


def validate_nli(cases: list[dict], model: Any) -> dict:
    """Record predictions against labeled practice pairs without tuning the evaluator."""
    results = []
    for case in cases:
        prediction = model.evaluate(case["premise"], case["hypothesis"])
        results.append({**case, "prediction": prediction,
                        "correct": prediction["entailment"] == case["entailment"]})
    return {"model": MODEL, "revision": REVISION, "pairs": len(results),
            "correct": sum(row["correct"] for row in results),
            "false_entailments": sum(row["prediction"]["entailment"] and not row["entailment"] for row in results),
            "results": results}


def audit_agreement(audit: dict) -> dict:
    """Compare automated outcomes to adjudicated human labels by system."""
    result = {}
    for system in ("base", "other"):
        labeled = []
        double_labeled = 0
        for item in audit["questions"]:
            first = (item.get("reviewer_1") or {}).get(system)
            second = (item.get("reviewer_2") or {}).get(system)
            if not isinstance(first, bool) or not isinstance(second, bool):
                continue
            double_labeled += 1
            adjudicated = (item.get("adjudicated") or {}).get(system)
            human = first if first == second else adjudicated
            if not isinstance(human, bool):
                continue
            automated = item[system]["rubric_complete"]
            labeled.append((automated, human))
        result[system] = {"double_labeled": double_labeled, "adjudicated": len(labeled),
                          "agreements": sum(auto == human for auto, human in labeled),
                          "false_complete": sum(auto and not human for auto, human in labeled),
                          "agreement_rate": sum(auto == human for auto, human in labeled) / len(labeled) if labeled else None}
    return result
