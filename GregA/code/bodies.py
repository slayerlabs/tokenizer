"""Message bodies of an agent chat (DESIGN.md decision 10), standard library only.

`bodies(messages, source)` turns one chat in the corpus message schema (role, content, tool_calls [{name,
arguments as a JSON string}], reasoning) into a list of {"part", "text"}, in chat order:

- `system`: system or developer content (counted in the statistics, never trained on);
- `user`, `assistant`: `content` as stored (the row is already JSON-decoded, so `\\n` is a newline);
- `reasoning`: the assistant's `reasoning` field, written before that message's content;
- `tool_call`: one per call, after the assistant content: `arguments` decoded once and written as one plain JSON
  document (`json.dumps(..., ensure_ascii=False)`); for Terminal-Bench the bare command (`cmd` as stored, or its
  argv list as a JSON array); when the reader stored a non-JSON argument string (ToolBench), that string itself;
- `tool_result`: tool message `content` as returned (JSON results stay JSON, runtime frames stay).

Empty or whitespace-only texts are skipped. `training(b)` drops the `system` parts: what the `bodies` column holds.
"""
import json

PARTS = ("system", "user", "assistant", "reasoning", "tool_call", "tool_result")
TRAIN_PARTS = PARTS[1:]


def _text(value):
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list):  # content parts: keep text parts only
        return "\n".join(p.get("text") or "" for p in value if isinstance(p, dict) and p.get("type", "text") == "text")
    return json.dumps(value, ensure_ascii=False)


def call_body(arguments, source=None):
    """The training text of one tool call, and whether it is a JSON document."""
    try:
        value = json.loads(arguments) if isinstance(arguments, str) else arguments
    except json.JSONDecodeError:
        return arguments, False
    if source == "terminalbench" and isinstance(value, dict) and set(value) == {"cmd"}:
        cmd = value["cmd"]
        if cmd is None:
            return "", False
        return (cmd, False) if isinstance(cmd, str) else (json.dumps(cmd, ensure_ascii=False), True)
    if isinstance(value, str):  # the reader kept unparsable input as a JSON string literal
        return value, False
    return json.dumps(value, ensure_ascii=False), True


def bodies(messages, source=None):
    out = []

    def add(part, text):
        if text and text.strip():
            out.append({"part": part, "text": text})

    for m in messages:
        role = m.get("role")
        if role in ("system", "developer"):
            add("system", _text(m.get("content")))
        elif role == "assistant":
            add("reasoning", _text(m.get("reasoning")))
            add("assistant", _text(m.get("content")))
            for c in m.get("tool_calls") or []:
                add("tool_call", call_body(c.get("arguments"), source)[0])
        elif role == "tool":
            add("tool_result", _text(m.get("content")))
        else:
            add("user", _text(m.get("content")))
    return out


def training(bs):
    return [b for b in bs if b["part"] != "system"]
