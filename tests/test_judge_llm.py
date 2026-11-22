"""Blind label judges (judge.py) and the model call (llm.py): no ids or scores in a prompt; JSON checked, retried
once, cached on disk."""
from __future__ import annotations

import json
from pathlib import Path

from conftest import fake_send, perfect, run

from thesis_scorer import judge, structured
from thesis_scorer.gold import Gold
from thesis_scorer.llm import Chat
from thesis_scorer.schema import Record


def _prompt(body: dict) -> str:
    return "\n".join(m["content"] for m in body["messages"])


def test_label_judge_is_blind_and_reported_apart(gold: Gold) -> None:
    seen: list[dict] = []
    chat = Chat("judge-m", send=fake_send(lambda b: {"verdict": "matches", "reason": "same patients"}, seen),
                cache=False)
    recs = {q: r for q, r in perfect().items() if q == "Q-med-01"}
    out = judge.label_judge(gold, recs, chat)
    assert out["items"] == 5 and out["counts"]["matches"] == 5 and out["match_rate"] == 1.0
    assert out["judge_model"] == "judge-m" and out["calls"] == len(seen) > 0
    assert all("R-med" not in _prompt(b) and "score" not in json.loads(b["messages"][1]["content"]) for b in seen)
    assert set(json.loads(seen[0]["messages"][1]["content"])) == {"label", "conditions"}
    assert seen[0]["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}}


def test_population_judge_settles_only_unverified(gold: Gold) -> None:
    def edit(recs: dict[str, Record]) -> None:
        rows = recs["Q-med-02"].structured.rows
        rows[0].patient_group = rows[0].patient_group_raw = "study cohort A"   # other words: unverified
        rows[1].patient_group = rows[1].patient_group_raw = "study cohort B"
    recs = {q: r for q, r in perfect().items() if q == "Q-med-02"}
    edit(recs)
    report = structured.score(gold, recs, ["Q-med-02"])
    seen: list[dict] = []

    def reply(body: dict) -> dict:
        label = json.loads(body["messages"][1]["content"])["label"]
        return {"verdict": "matches" if "cohort A" in label else "does not match", "reason": "r"}
    out = judge.population_judge(gold, recs, report, Chat("j", send=fake_send(reply, seen), cache=False))
    assert out["items"] == 2 and out["counts"]["matches"] == 1 and out["counts"]["does not match"] == 1
    assert out["l2_complete"] == 0.5 and out["l2_complete_upper"] == 1.0 and out["l2_complete_judged"] == 0.75
    assert all("R-med" not in _prompt(b) for b in seen)
    assert run(gold, ["Q-med-02"], edit)["totals"]["l2_complete"] == 0.5      # the report itself is not changed


def test_chat_retries_an_unreadable_reply_then_caches(tmp_path: Path) -> None:
    replies = iter(["```json\nnot json", '```json\n{"verdict": "unclear", "reason": "vague"}\n```'])
    seen: list[dict] = []
    chat = Chat("m", send=fake_send(lambda b: next(replies), seen), cache=tmp_path)
    got = judge.ask("not stated", "adults", chat)
    assert got is not None and got.verdict == "unclear" and chat.calls == 2
    assert [b["temperature"] for b in seen] == [0.0, 0.7] and [b["seed"] for b in seen] == [0, 1]
    assert seen[0]["response_format"]["type"] == "json_schema"
    again = Chat("m", send=fake_send(lambda b: 1 / 0), cache=tmp_path)    # served from the disk cache
    assert judge.ask("not stated", "adults", again).verdict == "unclear" and again.calls == 0
    assert "LITELLM" not in "".join(p.read_text() for p in tmp_path.rglob("*.json"))


def test_chat_gives_none_after_two_bad_replies() -> None:
    chat = Chat("m", send=fake_send(lambda b: {"verdict": "maybe"}), cache=False)
    assert judge.ask("x", "y", chat) is None and chat.calls == 2


def test_default_sender_uses_the_gateway_env(monkeypatch) -> None:
    from thesis_scorer import llm

    made = {}

    class FakeOpenAI:
        def __init__(self, **kw):
            made.update(kw)
            self.chat = self

        @property
        def completions(self):
            return self

        def create(self, **body):
            from types import SimpleNamespace
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content='{"verdict": "matches"}'))])
    import openai
    monkeypatch.setattr(openai, "OpenAI", FakeOpenAI)
    monkeypatch.setenv("LITELLM_BASE_URL", "http://gw:1/v1")
    monkeypatch.setenv("LITELLM_MASTER_KEY", "k")
    assert judge.ask("a", "b", Chat("m", cache=False)).verdict == "matches"
    assert made["base_url"] == "http://gw:1/v1" and made["default_headers"] == {"X-Caller": "thesis-scorer"}
    monkeypatch.delenv("LITELLM_BASE_URL")
    made.clear()
    llm.openai_send()({"model": "m", "messages": []})
    assert made["base_url"] == llm.DEFAULT_BASE_URL == "http://127.0.0.1:4100/v1"
