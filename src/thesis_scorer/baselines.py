"""The two floor baselines every system must beat (plan phase 7), as answers files (schema.Record).

    always_not_reported(questions)        pure code: every answer is "not reported" (system "always-not-reported")
    no_papers(questions, chat)            closed book: the model answers from what it knows, with no papers
                                          (system "no-papers"; default Haiku through the Claude gateway, llm.py)

`questions` is [{qid, question}] (a gold file's questions). The no-papers answer cites nothing; the scorer reads it
like any other answer. Replies are cached (llm.py), so a second run makes no calls.
"""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel

from thesis_scorer.llm import Chat
from thesis_scorer.schema import Record

NOT_REPORTED_TEXT = "Not reported: none of the papers reports this."

NO_PAPERS = """Answer a question about information retrieval research papers without seeing the papers.

Input: question is what a user asks about specific papers, methods, test collections and their results.
Output: answer is your answer in one to three sentences, from what you know; give numbers only when you know them.
not_reported is true when you cannot answer (you do not know the method, collection or result), and then answer
says so; false when answer gives an answer.
Examples:
question "What nDCG@10 does BM25 reach on TREC DL 2019?" -> {answer: "BM25 reaches an nDCG@10 of about 0.5 on
  TREC DL 2019.", not_reported: false}
question "Does ZentaRank improve MRR@10 over monoT5 on MS MARCO?" (a method you do not know) -> {answer: "I do not
  know ZentaRank, so I cannot say.", not_reported: true}
question "Which collection has more judged queries, Robust04 or TREC DL 2019?" -> {answer: "Robust04, with 249
  topics against 43 queries for TREC DL 2019.", not_reported: false}"""


class ClosedBook(BaseModel):
    answer: str = ""
    not_reported: bool = True


def always_not_reported(questions: list[dict[str, Any]]) -> list[Record]:
    return [Record(qid=q["qid"], system="always-not-reported", answer=NOT_REPORTED_TEXT, cannot_answer=True)
            for q in questions]


def no_papers(questions: list[dict[str, Any]], chat: Chat) -> list[Record]:
    out = []
    for q in questions:
        got = chat.ask(NO_PAPERS, {"question": q["question"]}, ClosedBook)
        if got is None or not got.answer.strip():
            out.append(Record(qid=q["qid"], system="no-papers", answer=None))   # unreadable: scored as no answer
        else:
            out.append(Record(qid=q["qid"], system="no-papers", answer=got.answer, cannot_answer=got.not_reported))
    return out
