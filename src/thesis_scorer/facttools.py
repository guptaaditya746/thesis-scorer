"""Fact-extraction tools: five tools, one per fact kind, shared by the paper-factory blind read-back and (later) evqa
extraction (Aditya, 26 Nov 2026). Code only; no model calls; no paperfactory import.

The tool definitions (when to use, field meanings, three examples each: normal, confusing, missing) are in a
versioned file next to this one (facttools_v1.json). The relation list differs per field, so it is filled in here.

    tools(relations)            -> Anthropic tool definitions (name, description, input_schema)
    output_schema(relations)    -> one JSON object {"calls": [...]} for structured output (one item per tool call,
                                   "tool" says which); for backends without tool use (claude -p --json-schema)
    render(relations, field)    -> the tools as prompt text, with the field's examples
    check_call(call, paper, section, relations) -> Checked(errors, flags): code checks of one call
    read_claims(call)           -> one read claim per stated fact (each number field of an effect or pool is one
                                   claim with stat = the field name)

Checks (an error rejects the call; a flag is kept with it):
    paper equals the input id; quote is non-empty, has no ellipsis and occurs in the section (compared without case,
    spaces, emphasis and table bars); every name occurs in the section (flag name_outside_quote when it is not in
    the quote); each number field holds exactly one number that occurs in the quote (a minus sign may come from words:
    flag sign_from_words); the relation is in the list; subject differs from object; effect and pool calls have at
    least one number; i2 lies in 0..100; ci_low <= estimate <= ci_high (flag ci_order, not rejected); custom
    statements are non-empty.
"""
from __future__ import annotations

import copy
import json
import re
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from functools import cache
from pathlib import Path
from typing import Any

VERSION = "facttools_v1"
SPEC_FILE = Path(__file__).with_name(f"{VERSION}.json")
COMMON = ("paper", "quote")
NUMBER_FIELDS = {"add_effect": ("estimate", "ci_low", "ci_high", "baseline", "with"),
                 "add_pool": ("estimate", "ci_low", "ci_high", "i2"),
                 "add_attr": ("value",)}
NAME_FIELDS = {"add_relation": ("subject", "object"), "add_attr": ("subject",), "add_effect": ("subject", "object"),
               "add_pool": ("subject",)}
KIND = {"add_relation": "relation", "add_attr": "attr", "add_effect": "effect", "add_pool": "pool",
        "add_custom": "custom"}
WORDNUM = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
           "ten": 10, "eleven": 11, "twelve": 12}
CHAR_MAP = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', "–": "-", "—": "-", "−": "-", "‒": "-",
                          " ": " "})
NUM = re.compile(r"(?<![\w.])(?:\d{1,3}(?:,\d{3})+(?!\d)|\d+)?(?:\.\d+)?(?![\w]|\.\d)")
SIGN_BEFORE = set(" ([,:;=/\n")


# ------------------------------------------------------------------ spec
@cache
def spec() -> dict[str, Any]:
    return json.loads(SPEC_FILE.read_text(encoding="utf-8"))


def names() -> list[str]:
    return [t["name"] for t in spec()["tools"]]


def _relation_names(relations: dict[str, Any] | list[str]) -> list[str]:
    return list(relations)


def input_schema(tool: dict[str, Any], relations: dict[str, Any] | list[str]) -> dict[str, Any]:
    """The JSON schema of one tool's arguments (paper and quote first), with the relation enum filled in."""
    props: dict[str, Any] = {"paper": {"type": "string", "description": tool["fields"]["paper"]},
                             "quote": {"type": "string", "description": tool["fields"]["quote"]}}
    for k, v in tool["properties"].items():
        p = copy.deepcopy(v)
        if "enum" in p:
            p["enum"] = _relation_names(relations)
        p["description"] = tool["fields"][k]
        props[k] = p
    return {"type": "object", "properties": props, "required": list(tool["required"]), "additionalProperties": False}


def tools(relations: dict[str, Any] | list[str]) -> list[dict[str, Any]]:
    """Anthropic tool definitions (for backends with tool use)."""
    return [{"name": t["name"], "description": t["when"], "input_schema": input_schema(t, relations)}
            for t in spec()["tools"]]


def output_schema(relations: dict[str, Any] | list[str]) -> dict[str, Any]:
    """{"calls": [one object per tool call]}; each item has "tool" (the tool name) and that tool's arguments."""
    items = []
    for t in spec()["tools"]:
        s = input_schema(t, relations)
        s["properties"] = {"tool": {"type": "string", "enum": [t["name"]]}} | s["properties"]
        s["required"] = ["tool"] + s["required"]
        items.append(s)
    return {"type": "object", "properties": {"calls": {"type": "array", "items": {"anyOf": items}}},
            "required": ["calls"], "additionalProperties": False}


def render(relations: dict[str, Any] | list[str], field_name: str) -> str:
    """The tools as prompt text: when to use, fields, the field's relations, three examples per tool."""
    out = []
    for t in spec()["tools"]:
        lines = [f"## {t['name']}", f"Use when: {t['when']}", "Fields:"]
        for k, v in t["fields"].items():
            req = "required" if k in t["required"] else "optional"
            lines.append(f"- {k} ({req}): {v}")
        if t.get("at_least_one_of"):
            lines.append(f"Give at least one of: {', '.join(t['at_least_one_of'])}.")
        exs = t.get("examples") or t["examples_by_field"].get(field_name) or []
        lines.append("Examples:")
        for ex in exs:
            lines.append(f"- {ex['case']}: text: {ex['text']}")
            lines.append(f"  calls: {json.dumps(ex['calls'], ensure_ascii=False)}")
            if ex.get("why"):
                lines.append(f"  why: {ex['why']}")
        out.append("\n".join(lines))
    return "\n\n".join(out)


# ------------------------------------------------------------------ numbers and text
def canon(s: str | None) -> str | None:
    """One form per number: no thousands commas, plain minus, no trailing zeros. None if not one number."""
    if s is None:
        return None
    t = s.strip().translate(CHAR_MAP).replace(",", "").lstrip("+")
    try:
        d = Decimal(t)
    except InvalidOperation:
        return None
    if not d.is_finite():
        return None
    out = format(d.normalize(), "f")
    return "0" if out in ("-0", "0") else out


def numbers_in(text: str) -> list[str]:
    """Canonical values of the numbers in text, in order. A "-" right before a number is a minus sign only at the
    start or after a space or opening bracket; a number joined to a word by "-" (Velor-2) is part of a name."""
    t = text.translate(CHAR_MAP)
    out = []
    for m in NUM.finditer(t):
        if not m.group() or not any(c.isdigit() for c in m.group()):
            continue
        a = m.start()
        if a > 1 and t[a - 1] == "-" and t[a - 2].isalpha():
            continue
        neg = a > 0 and t[a - 1] == "-" and (a == 1 or t[a - 2] in SIGN_BEFORE)
        if (v := canon(("-" if neg else "") + m.group())) is not None:
            out.append(v)
    return out


def value_of(s: str | None) -> str | None:
    """The one number in a number field ("65.2%", "1,234", "−0.3", "HR 0.98", "two"), canonical; None if the field
    holds no number or more than one."""
    if s is None:
        return None
    got = numbers_in(s)
    if not got and s.strip().lower() in WORDNUM:
        return str(WORDNUM[s.strip().lower()])
    return got[0] if len(got) == 1 else None


def _words_to_numbers(text: str) -> list[str]:
    return [str(WORDNUM[w]) for w in re.findall(r"[a-z]+", text.lower()) if w in WORDNUM]


def compact(s: str) -> str:
    """For containment checks: lower case, plain quotes and dashes, no spaces, emphasis or table bars."""
    return re.sub(r"[\s*_`|#]+", "", s.translate(CHAR_MAP).lower())


def has_number(s: str | None) -> bool:
    return bool(s) and bool(numbers_in(s))


# ------------------------------------------------------------------ checks
@dataclass
class Checked:
    errors: list[str] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)


def _present(v: Any) -> bool:
    return v is not None and (not isinstance(v, str) or v.strip() != "")


def check_call(call: dict[str, Any], paper: str, section: str,
               relations: dict[str, Any] | list[str] | None = None) -> Checked:
    """Code checks of one call against the section it was read from."""
    c = Checked()
    tool = call.get("tool")
    if tool not in KIND:
        c.errors.append(f"unknown tool {tool!r}")
        return c
    if call.get("paper") != paper:
        c.errors.append(f"paper must be {paper!r}, got {call.get('paper')!r}")
    quote = (call.get("quote") or "").strip()
    sec = compact(section)
    if not quote:
        c.errors.append("quote is empty")
    elif "..." in quote or "…" in quote:
        c.errors.append("quote has an ellipsis; copy one continuous span")
    elif compact(quote) not in sec:
        c.errors.append("quote is not an exact span of the section")
    q = compact(quote)
    name_list: list[str] = [call.get(k) for k in NAME_FIELDS.get(tool, ()) if _present(call.get(k))]
    name_list += [n for n in (call.get("studies") or []) + (call.get("names") or []) if _present(n)]
    for n in name_list:
        if compact(n) not in sec:
            c.errors.append(f"name {n!r} does not occur in the section; write names as they are written")
        elif compact(n) not in q and "name_outside_quote" not in c.flags:
            c.flags.append("name_outside_quote")
    for k in [*COMMON, *(k for k in spec_tool(tool)["required"] if k not in COMMON)]:
        if k in ("names", "numbers"):
            if not isinstance(call.get(k), list):
                c.errors.append(f"{k} must be a list")
        elif not _present(call.get(k)):
            c.errors.append(f"{k} is required")
    if relations is not None and _present(call.get("relation")) and call["relation"] not in relations:
        c.errors.append(f"relation {call['relation']!r} is not in the list")
    if tool in ("add_relation", "add_effect") and _present(call.get("subject")) and _present(call.get("object")) \
            and compact(call["subject"]) == compact(call["object"]):
        c.errors.append("subject and object are the same name")
    if tool == "add_custom" and not _present(call.get("statement")):
        c.errors.append("statement is empty")
    if tool in ("add_effect", "add_pool") and not any(_present(call.get(k)) for k in NUMBER_FIELDS[tool]):
        c.errors.append(f"give at least one of {', '.join(NUMBER_FIELDS[tool])}")
    in_quote = numbers_in(quote) + _words_to_numbers(quote)
    fields = [(k, call.get(k)) for k in NUMBER_FIELDS.get(tool, ()) if _present(call.get(k))]
    if tool == "add_attr" and not has_number(call.get("value")) and (call.get("value") or "").strip().lower() \
            not in WORDNUM:
        fields = []                      # a text value (e.g. a drug class): must occur in the quote instead
        if _present(call.get("value")) and compact(call["value"]) not in q:
            c.errors.append(f"value {call['value']!r} does not occur in the quote")
    fields += [(f"numbers[{i}]", (x or {}).get("value")) for i, x in enumerate(call.get("numbers") or [])]
    vals: dict[str, Decimal] = {}
    for k, raw in fields:
        v = value_of(raw)
        if v is None:
            c.errors.append(f"{k} must hold exactly one number, got {raw!r}")
        elif v not in in_quote:
            if v.startswith("-") and v[1:] in in_quote:
                if "sign_from_words" not in c.flags:
                    c.flags.append("sign_from_words")
                vals[k] = Decimal(v)
            else:
                c.errors.append(f"{k} {raw!r} does not occur in the quote")
        else:
            vals[k] = Decimal(v)
    if "i2" in vals and not (0 <= vals["i2"] <= 100):
        c.errors.append("i2 must lie between 0 and 100")
    lo, est, hi = vals.get("ci_low"), vals.get("estimate"), vals.get("ci_high")
    if (lo is not None and est is not None and lo > est) or (est is not None and hi is not None and est > hi) or \
            (lo is not None and hi is not None and lo > hi):
        c.flags.append("ci_order")
    return c


@cache
def _tools_by_name() -> dict[str, dict[str, Any]]:
    return {t["name"]: t for t in spec()["tools"]}


def spec_tool(name: str) -> dict[str, Any]:
    return _tools_by_name()[name]


# ------------------------------------------------------------------ read claims
def read_claims(call: dict[str, Any]) -> list[dict[str, Any]]:
    """One read claim per stated fact: relation and attr -> one; effect and pool -> one per number field (stat = the
    field name); custom -> one (its numbers kept as a list). Values are canonical numbers or, for a text attr, the
    text as written."""
    tool, base = call["tool"], {"kind": KIND[call["tool"]], "quote": call.get("quote")}
    if tool == "add_relation":
        return [base | {k: call.get(k) for k in ("subject", "relation", "object")}]
    if tool == "add_attr":
        v = value_of(call.get("value")) if (has_number(call.get("value")) or (call.get("value") or "").strip()
                                            .lower() in WORDNUM) else None
        return [base | {"subject": call.get("subject"), "attr": call.get("attr"), "unit": call.get("unit"),
                        "value": v if v is not None else call.get("value"), "text_value": v is None}]
    if tool in ("add_effect", "add_pool"):
        keep = ("subject", "object", "relation", "measure", "unit") if tool == "add_effect" else \
            ("subject", "studies", "measure", "unit")
        return [base | {k: call.get(k) for k in keep} | {"stat": st, "value": value_of(call[st]), "raw": call[st]}
                for st in NUMBER_FIELDS[tool] if _present(call.get(st))]
    return [base | {"statement": call.get("statement"), "names": list(call.get("names") or []),
                    "numbers": [{"value": value_of(x.get("value")), "unit": x.get("unit")}
                                for x in call.get("numbers") or []]}]
