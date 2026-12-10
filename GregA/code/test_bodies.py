"""Tests of bodies.bodies() on one real row of every agent source, plus small synthetic cases.

    code/py.sh -m pytest code/test_bodies.py -q

The real rows are the first row with a tool call among the first 300 lines of each corpus v1 file (and the first
dataset04 session); the files are only read.
"""
import itertools
import json
import re

import pytest

import bodies as BD
import common_v6 as K

V1 = K.DATA / "slayer-tokenizer-corpus/data"
DATASET04 = K.DATA / "agent-sbx-slayer-tool-calling/data/dataset04/sessions.jsonl"
SOURCES = {"mcp_atlas": "train", "playwright_mcp": "train", "codex": "train", "toolbench": "train",
           "terminalbench": "train", "hermes_agent": "train"}

if not (V1.is_dir() and DATASET04.exists()):
    pytest.skip("corpus v1 or dataset04 not in GREGA_DATA", allow_module_level=True)


def first_row_with_call(source, split):
    with open(V1 / split / f"{source}.jsonl", encoding="utf-8") as f:
        for line in itertools.islice(f, 300):
            msgs = json.loads(json.loads(line)["messages"])
            if any(m.get("tool_calls") for m in msgs) and any(m["role"] == "tool" for m in msgs):
                return msgs
    raise AssertionError(f"no row with a tool call in {source}")


def rows():
    for source, split in SOURCES.items():
        yield source, first_row_with_call(source, split)
    with open(DATASET04, encoding="utf-8") as f:
        yield "dataset04", json.loads(f.readline())["messages"]


ROWS = list(rows())


def is_json(text):
    try:
        json.loads(text)
        return True
    except json.JSONDecodeError:
        return False


def looks_escaped(t):
    return ((is_json(t) and isinstance(json.loads(t), str)) or ("\\n" in t and "\n" not in t)
            or ('\\"' in t and '"' not in t.replace('\\"', "")))


def test_looks_escaped():
    text = 'line 1\nprint("x\\n")\n'
    assert not looks_escaped(text)
    assert looks_escaped(json.dumps(text))
    assert looks_escaped(json.dumps(text)[1:-1])
    assert not looks_escaped("cat(\"\\\\neq\")\n")


@pytest.mark.parametrize("source,messages", ROWS, ids=[s for s, _ in ROWS])
def test_real_row(source, messages):
    bs = BD.bodies(messages, source)
    parts = {b["part"] for b in bs}
    assert parts <= set(BD.PARTS)
    assert {"user", "tool_call", "tool_result"} <= parts, parts
    # one body per non-empty value, in chat order, text unchanged
    want = []
    for m in messages:
        if m["role"] in ("user", "tool") and (m.get("content") or "").strip():
            want.append(m["content"])
    got = [b["text"] for b in bs if b["part"] in ("user", "tool_result")]
    assert got == want
    # tool-call arguments: one plain JSON document equal to the decoded argument string
    calls = [c for m in messages if m["role"] == "assistant" for c in m.get("tool_calls") or []]
    call_texts = [b["text"] for b in bs if b["part"] == "tool_call"]
    expected = [BD.call_body(c["arguments"], source)[0] for c in calls]
    assert call_texts == [t for t in expected if t.strip()]
    for c, t in zip(calls, expected):
        decoded = json.loads(c["arguments"])
        if source == "terminalbench":
            assert t == decoded["cmd"] or json.loads(t) == decoded["cmd"]
        elif isinstance(decoded, str):
            assert t == decoded
        else:
            assert json.loads(t) == decoded
            assert not t.startswith('"'), "arguments still a JSON string (JSON in JSON)"
    # no JSON escapes left in bodies that are not JSON documents. A literal \\n or \\" may be real content (R or
    # Python string literals, LaTeX \\neq, quoted page text), so the test flags what JSON encoding produces: a JSON
    # string literal, or escaped newlines / quotes in a text with no real newline / bare quote at all
    for b in bs:
        t = b["text"]
        if b["part"] in ("tool_call", "tool_result") and is_json(t) and not isinstance(json.loads(t), str):
            continue
        assert not looks_escaped(t), (b["part"], t[:200])
    # training parts exclude only system
    assert [b for b in BD.training(bs)] == [b for b in bs if b["part"] != "system"]


def test_synthetic():
    msgs = [{"role": "system", "content": "sys"},
            {"role": "user", "content": "line 1\nline \"2\""},
            {"role": "assistant", "content": "", "reasoning": "think",
             "tool_calls": [{"name": "f", "arguments": json.dumps({"path": "a.py", "text": "x = 1\ny = \"2\"\n"})},
                            {"name": "g", "arguments": "{}"}]},
            {"role": "tool", "content": "{\"ok\": true}"},
            {"role": "assistant", "content": "   "}]
    bs = BD.bodies(msgs)
    assert [b["part"] for b in bs] == ["system", "user", "reasoning", "tool_call", "tool_call", "tool_result"]
    assert bs[1]["text"] == "line 1\nline \"2\""
    assert json.loads(bs[3]["text"]) == {"path": "a.py", "text": "x = 1\ny = \"2\"\n"}
    assert bs[3]["text"] == '{"path": "a.py", "text": "x = 1\\ny = \\"2\\"\\n"}'
    assert bs[4]["text"] == "{}"
    assert [b["part"] for b in BD.training(bs)][0] == "user"


def test_terminalbench_and_toolbench_calls():
    assert BD.call_body(json.dumps({"cmd": "ls -la\ncat x"}), "terminalbench") == ("ls -la\ncat x", False)
    assert BD.call_body(json.dumps({"cmd": ["bash", "-lc", "echo 'a'"]}), "terminalbench") == (
        '["bash", "-lc", "echo \'a\'"]', True)
    assert BD.call_body(json.dumps({"cmd": None}), "terminalbench") == ("", False)
    raw = '{\n  "return_type": "give_answer",\n  "final_answer": "a\nb"\n}'  # ToolBench input that is not JSON
    assert BD.call_body(json.dumps(raw), "toolbench") == (raw, False)
    assert BD.call_body(json.dumps({"q": "zażółć"}), "codex") == ('{"q": "zażółć"}', True)


def test_placeholder_filter():
    ph = re.compile(r"\$[0-9a-z]+")
    for s in ("$31", "$3a", "$4f", "$ab"):
        assert ph.fullmatch(s)
    for s in ("$ ls", "$3a\n", "echo $HOME", "$A1"):
        assert not ph.fullmatch(s)
