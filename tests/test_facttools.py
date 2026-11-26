"""facttools: schemas and code checks on a hand-made section (no model calls)."""
from __future__ import annotations

import ast
from pathlib import Path

from thesis_scorer import facttools as ft

REL = {"finds_benefit": "...", "finds_no_effect": "...", "contradicts": "..."}
SEC = ("## Results\n\nThe **Velor-2 trial** enrolled 1,234 patients at 51 sites and found that bramacet lowered "
       "HbA1c.\n\n| Trial | HR (95% CI) |\n|---|---|\n| Velor-2 | 0.98 (0.52–1.41) |\n\nIn the Kesto trial, the "
       "change was −0.3 points; accuracy rose from 63.5% to 65.2%. Pooling both, I² = 41%. Bramacet is an SGLT2 "
       "inhibitor.")


def call(tool, **kw):
    return {"tool": tool, "paper": "P1"} | kw


def test_spec_and_schemas():
    assert ft.names() == ["add_relation", "add_attr", "add_effect", "add_pool", "add_custom"]
    tools = ft.tools(REL)
    assert tools[0]["input_schema"]["properties"]["relation"]["enum"] == list(REL)
    assert list(tools[2]["input_schema"]["properties"])[:2] == ["paper", "quote"]
    s = ft.output_schema(REL)
    items = s["properties"]["calls"]["items"]["anyOf"]
    assert [i["properties"]["tool"]["enum"] for i in items] == [[n] for n in ft.names()]
    assert all(i["required"][:3] == ["tool", "paper", "quote"] for i in items)
    text = ft.render(REL, "medicine")
    assert "Velor-2" in text and text.count("- normal:") == 5
    for t in ft.spec()["tools"]:                      # three examples: normal, confusing, missing
        exs = t.get("examples") or t["examples_by_field"]["law"]
        assert [e["case"] for e in exs] == ["normal", "confusing", "missing"]


def test_no_paperfactory_import():
    tree = ast.parse(Path(ft.__file__).read_text())
    mods = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)} | {
        a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    assert not any(m and m.startswith("paperfactory") for m in mods)


def test_numbers():
    assert ft.value_of("1,234") == "1234"
    assert ft.value_of("65.2%") == "65.2"
    assert ft.value_of("−0.3") == "-0.3"
    assert ft.value_of("HR 0.98") == "0.98"
    assert ft.value_of("two") == "2"
    assert ft.value_of("0.52-1.41") is None           # two numbers
    assert ft.numbers_in("Velor-2 gave 0.98 (0.52–1.41)") == ["0.98", "0.52", "1.41"]


def test_valid_calls_pass():
    good = [call("add_relation", quote="found that bramacet lowered HbA1c", subject="Velor-2 trial",
                 relation="finds_benefit", object="bramacet"),
            call("add_attr", quote="enrolled 1,234 patients at 51 sites", subject="Velor-2 trial", attr="patients",
                 value="1,234"),
            call("add_effect", quote="| Velor-2 | 0.98 (0.52-1.41) |", subject="Velor-2", object="bramacet",
                 estimate="0.98", ci_low="0.52", ci_high="1.41"),
            call("add_effect", quote="accuracy rose from 63.5% to 65.2%", subject="Kesto trial", baseline="63.5%",
                 **{"with": "65.2%"}),
            call("add_pool", quote="Pooling both, I² = 41%.", subject="bramacet", studies=[], i2="41%"),
            call("add_attr", quote="Bramacet is an SGLT2 inhibitor.", subject="Bramacet", attr="drug class",
                 value="SGLT2 inhibitor"),
            call("add_custom", quote="the change was −0.3 points", statement="Kesto changed by -0.3 points.",
                 names=["Kesto trial"], numbers=[{"value": "-0.3", "unit": "points"}])]
    for c in good:
        got = ft.check_call(c, "P1", SEC, REL)
        assert got.errors == [], (c, got.errors)
    assert ft.check_call(good[5], "P1", SEC).flags == []
    assert "name_outside_quote" in ft.check_call(good[0], "P1", SEC).flags


def test_rejections():
    def errs(c):
        return " | ".join(ft.check_call(c, "P1", SEC, REL).errors)
    assert "paper must be" in errs(call("add_attr", paper="P2", quote="51 sites", subject="Velor-2", attr="s",
                                        value="51"))
    assert "not an exact span" in errs(call("add_attr", quote="52 sites", subject="Velor-2", attr="s", value="52"))
    assert "ellipsis" in errs(call("add_attr", quote="enrolled ... 51 sites", subject="Velor-2", attr="s",
                                   value="51"))
    assert "does not occur in the quote" in errs(call("add_attr", quote="51 sites", subject="Velor-2", attr="s",
                                                      value="1,234"))
    assert "exactly one number" in errs(call("add_effect", quote="0.98 (0.52–1.41)", subject="Velor-2",
                                             estimate="0.98 (0.52)"))
    assert "does not occur in the section" in errs(call("add_relation", quote="bramacet lowered HbA1c",
                                                        subject="Zorbo-1", relation="finds_benefit",
                                                        object="bramacet"))
    assert "not in the list" in errs(call("add_relation", quote="bramacet lowered HbA1c", subject="Velor-2",
                                          relation="finds_harm", object="bramacet"))
    assert "same name" in errs(call("add_relation", quote="bramacet lowered HbA1c", subject="bramacet",
                                    relation="finds_benefit", object="Bramacet"))
    assert "at least one of" in errs(call("add_effect", quote="bramacet lowered HbA1c", subject="Velor-2"))
    assert "i2 must" in errs(call("add_pool", quote="enrolled 1,234 patients", subject="bramacet", i2="1,234"))
    assert "statement is empty" in errs(call("add_custom", quote="bramacet lowered HbA1c", statement=" ",
                                             names=[], numbers=[]))
    assert "unknown tool" in errs({"tool": "add_x", "paper": "P1"})


def test_flags_and_claims():
    c = call("add_effect", quote="| Velor-2 | 0.98 (0.52–1.41) |", subject="Velor-2", object="bramacet",
             estimate="1.41", ci_low="0.52", ci_high="0.98")
    assert ft.check_call(c, "P1", SEC).flags == ["name_outside_quote", "ci_order"]
    neg = call("add_attr", quote="Velor-2 | 0.98", subject="Velor-2", attr="s", value="-0.98")
    assert ft.check_call(neg, "P1", SEC).flags == ["sign_from_words"]
    cl = ft.read_claims(call("add_effect", quote="q", subject="A", object="B", estimate="0.98", ci_low="0.52"))
    assert [(x["kind"], x["stat"], x["value"]) for x in cl] == [("effect", "estimate", "0.98"),
                                                                ("effect", "ci_low", "0.52")]
    t = ft.read_claims(call("add_attr", quote="q", subject="A", attr="class", value="SGLT2 inhibitor"))[0]
    assert t["text_value"] and t["value"] == "SGLT2 inhibitor"
    cu = ft.read_claims(call("add_custom", quote="q", statement="s", names=["A"], numbers=[{"value": "1,000"}]))[0]
    assert cu["numbers"] == [{"value": "1000", "unit": None}]
