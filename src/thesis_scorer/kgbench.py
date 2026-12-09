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
        if len(self.tokenizer(premise, hypothesis)["input_ids"]) <= 512:
            windows = [premise]
        else:
            sentences = re.split(r"(?<=[.!?])\s+", premise.strip())
            windows = []
            for i in range(len(sentences)):
                for size in (1, 2, 3):
                    window = " ".join(sentences[i:i + size])
                    if i + size <= len(sentences) and len(self.tokenizer(window, hypothesis)["input_ids"]) <= 512:
                        windows.append(window)
            if any(len(self.tokenizer(s, hypothesis)["input_ids"]) > 512 for s in sentences):
                raise ValueError("A sentence and hypothesis exceed the model limit")
        results = [self.pair(window, hypothesis) for window in windows]
        return {"windows": results, "entailment": any(max(r, key=r.get) == "entailment" for r in results),
                "contradiction": any(max(r, key=r.get) == "contradiction" for r in results)}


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
            "rubric_complete": all(x["entailment"] for x in claims + caveats) and not flagged and not overclaim}


def score(root: Path, records: dict[str, dict], model: Any) -> dict:
    gold, evidence, papers = load_corpus(root)
    annotation_path = root / "private/source_facts.json"
    source_facts = json.loads(annotation_path.read_text()) if annotation_path.exists() else {}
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
    answered = [v for v in output.values() if v.get("answer") is not None]
    found = [v["retrieval"] for v in output.values() if v.get("retrieval") is not None]
    token_counts = [v["source_tokens_shown"] for v in output.values() if v.get("source_tokens_shown") is not None]
    recalls = [v["find_recall"] for v in found if v["find_recall"] is not None]
    claim_scores = [v["answer"]["claim_coverage"] for v in answered if v["answer"]["claim_coverage"] is not None]
    caveat_scores = [v["answer"]["caveat_coverage"] for v in answered if v["answer"]["caveat_coverage"] is not None]
    summary = {"questions": len(gold), "answer_scorable": len(answered), "paper_scorable": len(found), "retrieval_scorable": len(recalls),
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
    return {"model": MODEL, "revision": REVISION, "summary": summary, "questions": output}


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
