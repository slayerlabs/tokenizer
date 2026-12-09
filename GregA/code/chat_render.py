"""Slayer1B chat text of an agent session, without tokenizing it (standard library only).

Same text as `chatfmt.Fmt.render` of agent-sbx-prep, the formatter that built gangel/agent-sbx-slayer-tool-calling:
ChatML turns, tool definitions as JSON lines inside <tools> in the system turn, Hermes-style <tool_call> and
<tool_response> blocks, consecutive tool messages merged into one tool turn, reasoning never rendered.
`render(messages, tools)` equals the `text` field of every dataset04 case (test_chat_render.py).
"""
import json
import re
from collections import defaultdict

TOOLS_HEADER = "# Tools\n\nYou can call functions to help with the user's request. Available functions:\n<tools>\n"
TOOLS_FOOTER = ("</tools>\n\nTo call a function, reply with one or more blocks:\n<tool_call>\n"
                "{\"name\": \"<function name>\", \"arguments\": {<arguments as JSON>}}\n</tool_call>\n"
                "Function results come back in a tool message inside <tool_response></tool_response>. "
                "Use them to answer the user.")
# chat markers; the trajectory tokenizer makes each one a special token
MARKERS = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<tools>", "</tools>", "<tool_call>", "</tool_call>",
           "<tool_response>", "</tool_response>"]
MARKER_RE = re.compile("|".join(map(re.escape, MARKERS)))
# parts of a session, in the order reports list them; "template" is what render() adds around them
SEGMENTS = ("tool_definitions", "tool_results", "tool_calls", "assistant_text", "user_text")


def _json(value):
    if isinstance(value, str):
        try:
            return json.loads(value) if value.strip() else {}
        except json.JSONDecodeError:
            return None
    return value


def tools_block(tools):
    lines = [json.dumps({"name": t["name"], "description": t.get("description") or "",
                         "parameters": _json(t.get("parameters")) or {"type": "object", "properties": {}}},
                        ensure_ascii=False) for t in tools]
    return TOOLS_HEADER + "\n".join(lines) + "\n" + TOOLS_FOOTER


def call_text(calls):
    return "\n".join("<tool_call>\n" + json.dumps({"name": c["name"], "arguments": _json(c["arguments"])},
                                                  ensure_ascii=False) + "\n</tool_call>" for c in calls)


def turns(messages, tools):
    """(role, text) turns of one session."""
    out = []
    sys_txt = "\n\n".join((m["content"] or "").strip() for m in messages
                          if m["role"] in ("system", "developer") and (m["content"] or "").strip())
    if tools:
        sys_txt = (sys_txt + "\n\n" if sys_txt else "") + tools_block(tools)
    if sys_txt:
        out.append(("system", sys_txt))
    for m in messages:
        role = m["role"]
        if role in ("system", "developer"):
            continue
        if role == "assistant":
            parts = [m["content"].strip()] if (m.get("content") or "").strip() else []
            if m.get("tool_calls"):
                parts.append(call_text(m["tool_calls"]))
            out.append(("assistant", "\n".join(parts)))
        elif role == "tool":
            block = "<tool_response>\n" + (m.get("content") or "") + "\n</tool_response>"
            if out and out[-1][0] == "tool":
                out[-1] = ("tool", out[-1][1] + "\n" + block)
            else:
                out.append(("tool", block))
        else:
            out.append(("user", m.get("content") or ""))
    return out


def render(messages, tools):
    return "<|endoftext|>" + "".join(f"<|im_start|>{role}\n{text}<|im_end|>\n" for role, text in turns(messages, tools))


def strip_markers(text):
    return MARKER_RE.sub("", text)


def segments(messages, tools):
    """Text of each part of a session (SEGMENTS), markers stripped; joined with newlines."""
    seg = defaultdict(list)
    if tools:
        seg["tool_definitions"].append(tools_block(tools))
    for m in messages:
        if m["role"] == "user":
            seg["user_text"].append(m.get("content") or "")
        elif m["role"] == "tool":
            seg["tool_results"].append(m.get("content") or "")
        elif m["role"] == "assistant":
            if (m.get("content") or "").strip():
                seg["assistant_text"].append(m["content"].strip())
            if m.get("tool_calls"):
                seg["tool_calls"].append(call_text(m["tool_calls"]))
    return {k: strip_markers("\n".join(seg.get(k, []))) for k in SEGMENTS}
