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

## Simplified kgbench scoring

Install the local NLI dependencies with `uv sync --extra kgbench`. Run
`uv run thesis-scorer score-kgbench RUN_DIRECTORY ANSWERS_DIRECTORY --out report.json`.
The run directory contains `private/gold.json`, `private/ledger.json`, and the public papers.
The answer directory contains one JSON file per question. The report and gold are private.

For retrieval, a normalized record can provide `papers_opened` as ledger paper IDs and
`passages` as `[{"paper": "PaperA", "start": 10, "end": 20}]` using half-open character
offsets into the ledger's exact paper version. The passages must represent source text actually
shown to the answering system. PaperQA2 `contexts` are mapped if each chunk has a unique
whitespace-normalized match. Unmapped contexts make Find unscorable while Paper can still be scored
when the paper identities are known. Existing N records lack the initial source text and therefore
require a complete normalized record for Find. New N runs save the initial context, but an adapter
that maps those logs to source offsets is still needed.
Paper, Find, and Answer retain per-question results and NLI window probabilities. The current
span metric averages the best evidence-set recall across required items, where each span is
counted only when fully covered. `rubric_complete` covers the listed rubric only.

Optional `private/source_facts.json` maps question IDs to lists of source facts, each with a
`text` and `evidence_sets` in the same format as the gold. Extract retention is available for
PaperQA2 contexts with mapped spans and labeled source facts. Unlabeled facts yield no score.

For the DeepEval practice test, install `uv sync --extra deepeval`, start the repository's
Claude Code gateway on port 4199, and run
`RUN_KGBENCH_DEEPEVAL=1 uv run pytest tests/test_kgbench_deepeval.py -q` from this directory.
The judge always requests `claude-haiku-5-5`. `CLAUDE_GATEWAY_URL` can select an existing
Claude gateway. The test makes live model calls and is separate from the MiniLM score.

`thesis-scorer kgbench-source-facts RUN_DIRECTORY --out RUN_DIRECTORY/private/source_facts.json`
creates one direct quotation per referenced source span. Review these annotations before reporting
Extract. The command refuses to overwrite an existing file.

`thesis-scorer compare-kgbench BASE_REPORT OTHER_REPORT --out comparison.json` reports paired
rubric-complete wins, ties and losses for the second system. `thesis-scorer audit-kgbench
BASE_REPORT OTHER_REPORT --out audit.json` selects eight paired questions using seed 0 and leaves
space for two independent reviewers. Both files contain private evaluation material.
Approximate chunk matches are suggestions for review and cannot establish offset coverage.

Run `thesis-scorer validate-kgbench-nli tests/data/kgbench-nli-practice.json --out practice.json`
to record predictions on the small practice set. The five illustrative labels are a smoke check;
the independent human audit and larger labeled practice set remain necessary for judging reliability.
In the local five-pair practice run, MiniLM produced one false entailment on the word "only".
Review the generated source quotations before using Extract results.

In each sampled question, set `reviewer_1` and `reviewer_2` to objects containing boolean `base`
and `other` rubric-complete labels. Resolve disagreements in an `adjudicated` object using the same
keys. `thesis-scorer kgbench-audit-agreement audit.json` reports agreement and false-complete
counts separately for each system.
