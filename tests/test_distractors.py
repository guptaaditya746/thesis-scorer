from thesis_scorer.distractors import hit_rate, pairs

ROWS = [
    {"id": "P:S1-imp-M1", "paper": "P", "what": "relation", "subject": "S1", "relation": "imp", "object": "M1",
     "role": "claim"},
    {"id": "P:S2-imp-M1", "paper": "P", "what": "relation", "subject": "S2", "relation": "imp", "object": "M1",
     "role": "decoy"},
    {"id": "P:S1-imp-M2", "paper": "P", "what": "relation", "subject": "S1", "relation": "imp", "object": "M2",
     "role": "decoy"},
    {"id": "P:S3-drop-M1", "paper": "P", "what": "relation", "subject": "S3", "relation": "drop", "object": "M1",
     "role": "decoy"},
    {"id": "Q:S2-imp-M1", "paper": "Q", "what": "relation", "subject": "S2", "relation": "imp", "object": "M1",
     "role": "claim"},
]


def test_pairs_are_per_paper_same_relation_one_entity_different():
    got = {(p["distractor"], p["slot"], p["gold"], p["distractor_entity"]) for p in pairs(ROWS)}
    assert got == {("P:S2-imp-M1", "subject", "S1", "S2"), ("P:S1-imp-M2", "object", "M1", "M2")}


def test_hit_rate_counts_distractor_answers_and_both():
    items = [{"gold": "S1", "distractor_entity": "S2", "answer_entities": ["S2"]},
             {"gold": "S1", "distractor_entity": "S2", "answer_entities": ["S1", "S2"]},
             {"gold": "M1", "distractor_entity": "M2", "answer_entities": ["M1"]},
             {"gold": "M1", "distractor_entity": "M2", "answer_entities": []}]
    r = hit_rate(items)
    assert (r["hits"], r["n"], r["rate"], r["both"]) == (2, 4, 0.5, 1) and len(r["ci95_exact"]) == 2
    assert hit_rate([])["rate"] is None
