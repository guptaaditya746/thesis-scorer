"""Distractor hit rate, for later QA scoring (defined by Aditya, 26 Nov 2026; not used by any score yet).

A distractor (true near-miss fact; role "decoy" in paper-factory facts.jsonl) is a true fact a paper states beside one
of its claims: the same relation with exactly one entity different. Claim [A1, r, B1] -> distractor [A2, r, B1] or
[A1, r, B2].

DEFINITION: the distractor hit rate is the share of questions asking for a claim's near-miss slot that are answered
with the distractor: of the questions whose gold is the claim's entity in the slot where claim and distractor differ,
the share whose answer names the distractor's entity there. Exact (Clopper-Pearson) 95% interval. Answers that name
both the claim's and the distractor's entity are counted as hits and reported apart (`both`).
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from thesis_scorer.stats import clopper_pearson

DEFINITION = ("answered with the distractor when the question asks for its near-miss claim: hits / questions whose "
              "gold is the claim's entity in the slot where claim and distractor differ")


def pairs(rows: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Claim-distractor pairs per paper from facts.jsonl relation rows: same paper, same relation, exactly one entity
    different. `slot` is "subject" or "object"; `gold` the claim's entity there, `distractor` the distractor's."""
    by: dict[str, list[Mapping[str, Any]]] = {}
    for r in rows:
        if r.get("what") == "relation":
            by.setdefault(r["paper"], []).append(r)
    out = []
    for pid, rs in sorted(by.items()):
        claims = [r for r in rs if r.get("role") == "claim"]
        dists = [r for r in rs if r.get("role") == "decoy"]
        for c in claims:
            for d in dists:
                if c["relation"] != d["relation"]:
                    continue
                same_s, same_o = c["subject"] == d["subject"], c["object"] == d["object"]
                if same_s != same_o:
                    slot = "object" if same_s else "subject"
                    out.append({"paper": pid, "claim": c["id"], "distractor": d["id"], "slot": slot,
                                "gold": c[slot], "distractor_entity": d[slot]})
    return out


def hit_rate(items: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """items: {"gold": entity id, "distractor_entity": entity id, "answer_entities": [entity ids the answer names]},
    one per question that asks for a claim's near-miss slot."""
    items = list(items)
    hits = [it for it in items if it["distractor_entity"] in it["answer_entities"]]
    both = sum(it["gold"] in it["answer_entities"] for it in hits)
    n = len(items)
    return {"definition": DEFINITION, "hits": len(hits), "n": n, "rate": round(len(hits) / n, 4) if n else None,
            "ci95_exact": clopper_pearson(len(hits), n), "both": both}
