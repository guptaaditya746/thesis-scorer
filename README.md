# thesis-scorer

Scores any question-answering system against a gold file. Plain JSON in, one score report out. Every system
(the evqa agent, the PaperQA2 and long-context baselines, anything else) writes the same answers file, so all are
scored by the same rules and can be compared question by question.

```
gold.json ──────┐
                ├─> thesis-scorer score ─> report.json (totals, per question, 95% intervals)
answers.jsonl ──┘          │
                           └─ --text: LLM reader + judge via LITELLM_BASE_URL (default model-queue :4100)
```

Used as the git submodule `services/thesis-scorer` of
[thesis-research-agent](https://github.com/guptaaditya746/thesis-research-agent); evqa writes the two input files
(`evqa gold-export`, `evqa eval`). This package imports nothing from evqa.

## Input

`gold.json` (one per domain and split; [`schema.py`](src/thesis_scorer/schema.py) `GoldFile`): the true facts with
the character spans where each is written in its paper, the gold questions with their gold answers, the item
names, the corpus paper ids and the unit table used to read numbers.

A gold file of `kind: "paperfactory"` (invented papers with no seed graph) has no facts but an `entities` table
(`{id: {kind, label, alt}}`): only the answer text is scored, with the paperfactory claim prompt, gold values
compared as bare numbers in any of a row's `papers`, and list/conflict questions by entity names.

`answers.jsonl` (one `Record` per question):

```json
{"qid": "Q-med-01", "system": "paperqa2-rag",
 "answer": "At week 24, brenoxalin 20 mg lowered HbA1c by 0.78 percentage points (P-med-01).",
 "cannot_answer": false, "citations": ["P-med-01"],
 "find": [{"paper": "P-med-01", "screen": "yes", "passages": [{"start": 1200, "end": 1650}]}],
 "structured": null}
```

`find` (what the system read, offsets into paper.md) is optional; `structured` (`{spec, rows, answer}`) is only for
a staged pipeline with typed outputs such as evqa, and unlocks its layer scores.

## Scores

| Layer | Every system | What it measures |
|---|---|---|
| L0 | yes | gold fact is written in its paper (from the gold file) |
| L1, l1_paper | with `find` | a retrieved passage covers the fact; the fact's paper was retrieved |
| L3-text (`--text`) | yes | the answer text states the gold values with the right settings (F1), or says "not reported" |
| L2, L3, advisor, blame | with `structured` | extraction, structured answer and question reading of a pipeline |

Rules: module docs of [`structured.py`](src/thesis_scorer/structured.py) and [`text.py`](src/thesis_scorer/text.py).
Intervals: percentile bootstrap over questions ([`bootstrap.py`](src/thesis_scorer/bootstrap.py)).

## Run

```sh
uv sync
uv run thesis-scorer score gold.json answers.jsonl --out report.json
uv run thesis-scorer score gold.json answers.jsonl --text --claims-dir runs/x --out report.json
uv run thesis-scorer compare base-report.json other-report.json --key l3_text   # paired difference + interval
uv run pytest
```

Model calls (`--text`, `judge-labels`, `judge-population`, webis scoring, the no-papers baseline): the default
model is Claude Haiku (`claude-haiku-5-5`), sent to the Claude gateway (`CLAUDE_GATEWAY_URL`, default
`http://127.0.0.1:4199/v1`; thesis-research-agent `backend/evqa/claude_gateway.py`). Any other model name goes to
`LITELLM_BASE_URL` (default `http://127.0.0.1:4100/v1`, model-queue) with header `X-Caller: thesis-scorer`; key from
`LITELLM_MASTER_KEY`, never logged. Replies are cached in `SCORER_CACHE` (default `~/.cache/thesis-scorer`).

## Webis made-up papers (gold kind `webis`)

```sh
uv run thesis-scorer webis-gold data/dataset/webis data/seed/webis --out gold.json [--split locked]
uv run thesis-scorer baseline always-not-reported gold.json --out nr.jsonl      # code only
uv run thesis-scorer baseline no-papers gold.json --out closed.jsonl            # Haiku, closed book
uv run thesis-scorer score gold.json answers.jsonl --out report.json            # counts with 95% intervals
uv run thesis-scorer agreement report.json hand-labels.json                     # judge vs hand labels
```

Rules (values, effect verdicts and study counts, best winner, trend direction, list entities, not-reported,
cited papers): module doc of [`webis.py`](src/thesis_scorer/webis.py). The report names the judge and the paper
writers and says when they are the same model.

Python API:

```python
from thesis_scorer import api
report = api.score_files("gold.json", "answers.jsonl")
```
