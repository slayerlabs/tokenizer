"""External agent sessions for ChatOutEval, converted to the session format of dataset04 (`messages` with role /
content / tool_calls [{name, arguments}], `tools` [{name, description, parameters}]). Final measurement only (decided
2026-12-09): never used to choose between design variants.

`--source toolathlon`: hkust-nlp/Toolathlon-Trajectories @ 6194034105bc27fa438447172be0e7b4e35396e4 (CC-BY-4.0), run 1
of each of the 22 models, in GREGA_DATA/toolathlon-trajectories-61940341/. Per row: system prompt
`config.system_prompts.agent`, `messages` (OpenAI chat format; tool calls may be a Python-literal string), the task's
tools `tool_calls.tools`; an MCP content block `{"type": "text", "text": ..}` in a tool result is unwrapped to its text.
Sample: at most `--per-task` runs per task (different models), picked by blake2b of model and task.

`--source exgentic` (default):

Source: https://huggingface.co/datasets/Exgentic/agent-llm-traces-v2 @ a66623128fe567c67c3cc467642c671a465f8fc2
(CDLA-Permissive-2.0), downloaded to GREGA_DATA/exgentic-agent-llm-traces-v2-a6662312/. Untrusted data: run with
`python -I`.

Per session: the chat span with the longest input (the main conversation; subagent spans are shorter) gives the
transcript = its system instructions + input messages + output messages; its `gen_ai.tool.definitions` give the tools.
Parts: `text` -> content, `tool_call` -> tool_calls (arguments as a mapping), `tool_call_response` -> a `tool` message
(a Claude Code content-block list `[{"type": "text", "text": ..}]` is unwrapped to its text, as the model reads it),
`thinking` dropped (decision 13). Harness `smolagents_code` is left out (code actions, no structured calls).
Sample: at most `--per-cell` sessions per (benchmark, harness, model), picked by blake2b of the session id.

    code/py.sh code/ext_sessions_v6.py --source exgentic --per-cell 10
    code/py.sh code/ext_sessions_v6.py --source toolathlon --per-task 3
"""
import argparse
import collections
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common_v6 as K  # noqa: E402

SRC = K.DATA / "exgentic-agent-llm-traces-v2-a6662312"
OUT = K.DATA / "chatouteval-exgentic-a6662312"
REVISION = "a66623128fe567c67c3cc467642c671a465f8fc2"
TLA_SRC = K.DATA / "toolathlon-trajectories-61940341"
TLA_OUT = K.DATA / "chatouteval-toolathlon-61940341"
TLA_REVISION = "6194034105bc27fa438447172be0e7b4e35396e4"
SKIP_HARNESS = {"smolagents_code"}


def _loads(x, default):
    if x is None or x == "":
        return default
    return json.loads(x) if isinstance(x, str) else x


def _result_text(result):
    r = result
    if isinstance(r, str):
        try:
            r = json.loads(r)
        except json.JSONDecodeError:
            return result
    if isinstance(r, dict) and r.get("type") == "text" and isinstance(r.get("text"), str):
        return r["text"]
    if isinstance(r, list) and r and all(isinstance(b, dict) and b.get("type") == "text" for b in r):
        return "\n".join(b.get("text") or "" for b in r)
    return result if isinstance(result, str) else json.dumps(result, ensure_ascii=False)


def _arguments(a):
    if isinstance(a, dict):
        return a
    if not a:
        return {}
    try:
        v = json.loads(a)
    except json.JSONDecodeError:
        return {"value": a}
    return v if isinstance(v, dict) else {"value": v}


def convert_messages(system, messages):
    """OTel gen_ai messages (+ system instruction parts) -> dataset04 messages."""
    out = []
    sys_text = "\n".join(p.get("content") or "" for p in system if p.get("type") == "text")
    if sys_text:
        out.append({"role": "system", "content": sys_text})
    for m in messages:
        texts, calls, results = [], [], []
        for p in m.get("parts") or []:
            t = p.get("type")
            if t == "text":
                texts.append(p.get("content") or "")
            elif t == "tool_call":
                calls.append({"name": p["name"], "arguments": json.dumps(_arguments(p.get("arguments")),
                                                                         ensure_ascii=False)})
            elif t == "tool_call_response":
                results.append(_result_text(p.get("result")))
        for r in results:
            out.append({"role": "tool", "content": r})
        role = "system" if m["role"] == "developer" else m["role"]
        if role == "tool":
            continue
        if role == "system":
            if texts:
                out.append({"role": "system", "content": "\n".join(texts)})
            continue
        if texts or calls:
            d = {"role": role, "content": "\n".join(texts)}
            if calls and role == "assistant":
                d["tool_calls"] = calls
            out.append(d)
    return out


def convert_tools(defs):
    return [{"name": d["name"], "description": d.get("description") or "",
             "parameters": d.get("parameters") or {"type": "object", "properties": {}}}
            for d in defs if d.get("name")]


def session(row):
    """(messages, tools) of one Exgentic session, or None without a chat span."""
    best, best_len = None, -1
    for sp in row["spans"]:
        a = sp["attributes"]
        inp = a.get("gen_ai.input.messages")
        if a.get("gen_ai.operation.name") != "chat" or not inp:
            continue
        if len(inp) > best_len:
            best, best_len = a, len(inp)
    if best is None:
        return None
    msgs = _loads(best.get("gen_ai.input.messages"), []) + _loads(best.get("gen_ai.output.messages"), [])
    return (convert_messages(_loads(best.get("gen_ai.system_instructions"), []), msgs),
            convert_tools(_loads(best.get("gen_ai.tool.definitions"), [])))


def model_of(models):
    return ",".join(m if isinstance(m, str) else (m.get("name") or json.dumps(m, sort_keys=True))
                    for m in models or [])


def rank(session_id):
    return hashlib.blake2b(f"chatouteval:{session_id}".encode(), digest_size=8).hexdigest()


def _literal(x, default):
    """A JSON string, a Python-literal string (Toolathlon tool calls) or the value itself."""
    import ast
    if x is None or x == "":
        return default
    if not isinstance(x, str):
        return x
    try:
        return json.loads(x)
    except json.JSONDecodeError:
        return ast.literal_eval(x)


def toolathlon_session(row):
    """(messages, tools) of one Toolathlon row."""
    cfg = _literal(row["config"], {})
    out = []
    system = ((cfg.get("system_prompts") or {}).get("agent") or "").strip()
    if system:
        out.append({"role": "system", "content": system})
    for m in _literal(row["messages"], []):
        role, content = m.get("role"), m.get("content")
        if isinstance(content, list):  # content blocks
            content = "\n".join(b.get("text") or "" for b in content if isinstance(b, dict))
        content = content or ""
        if role == "tool":
            out.append({"role": "tool", "content": _result_text(content)})
            continue
        role = "system" if role == "developer" else role
        d = {"role": role, "content": content}
        calls = _literal(m.get("tool_calls"), [])
        if calls and role == "assistant":
            d["tool_calls"] = [{"name": c["function"]["name"],
                                "arguments": json.dumps(_arguments(c["function"].get("arguments")), ensure_ascii=False)}
                               for c in calls]
        if content or d.get("tool_calls"):
            out.append(d)
    tools = _literal(row["tool_calls"], {})
    tools = tools.get("tools", []) if isinstance(tools, dict) else tools
    return out, convert_tools([t.get("function", t) for t in tools])


def main_toolathlon(args):
    files = sorted(Path(args.src or TLA_SRC).glob("*_1.jsonl"))
    tasks = collections.defaultdict(list)
    for f in files:
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                tasks[r["task_name"]].append(r["modelname_run"])
    keep = {(t, m) for t, ms in tasks.items() for m in sorted(ms, key=lambda m: rank(f"{m}/{t}"))[:args.per_task]}
    out = Path(args.out or TLA_OUT)
    out.mkdir(parents=True, exist_ok=True)
    stats = collections.Counter()
    with open(out / "sessions.jsonl", "w", encoding="utf-8") as w:
        for f in files:
            with open(f, encoding="utf-8") as fh:
                for line in fh:
                    r = json.loads(line)
                    if (r["task_name"], r["modelname_run"]) not in keep:
                        continue
                    msgs, tools = toolathlon_session(r)
                    if not any(m["role"] == "assistant" for m in msgs):
                        stats["no assistant turn"] += 1
                        continue
                    stats["sessions"] += 1
                    stats["calls"] += sum(len(m.get("tool_calls") or []) for m in msgs)
                    w.write(json.dumps({"id": f"{r['modelname_run']}/{r['task_name']}", "benchmark": "toolathlon",
                                        "harness": "toolathlon", "model": r["modelname_run"].rsplit("_", 1)[0],
                                        "task": r["task_name"],
                                        "servers": _literal(r["config"], {}).get("needed_mcp_servers"),
                                        "messages": json.dumps(msgs, ensure_ascii=False),
                                        "tools": json.dumps(tools, ensure_ascii=False)}, ensure_ascii=False) + "\n")
    meta = {"source": "hkust-nlp/Toolathlon-Trajectories", "revision": TLA_REVISION, "files": len(files),
            "tasks": len(tasks), "per_task": args.per_task, **stats}
    (out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(meta)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--source", default="exgentic", choices=("exgentic", "toolathlon"))
    ap.add_argument("--per-cell", type=int, default=10, help="exgentic: sessions per (benchmark, harness, model)")
    ap.add_argument("--per-task", type=int, default=3, help="toolathlon: runs (models) per task")
    ap.add_argument("--src")
    ap.add_argument("--out")
    args = ap.parse_args()
    if args.source == "toolathlon":
        return main_toolathlon(args)
    import pyarrow.parquet as pq
    args.src, args.out = args.src or str(SRC), args.out or str(OUT)
    files = sorted(Path(args.src).glob("data/train/*.parquet"))
    cols = ["session_id", "harness", "benchmark", "models"]
    cells = collections.defaultdict(list)  # pass 1: ids only
    for f in files:
        for b in pq.ParquetFile(f).iter_batches(batch_size=256, columns=cols):
            for r in b.to_pylist():
                if r["harness"] in SKIP_HARNESS:
                    continue
                cells[(r["benchmark"], r["harness"], model_of(r["models"]))].append(r["session_id"])
    keep = {s for ids in cells.values() for s in sorted(ids, key=rank)[:args.per_cell]}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stats = collections.Counter()
    with open(out / "sessions.jsonl", "w", encoding="utf-8") as w:
        for f in files:
            for b in pq.ParquetFile(f).iter_batches(batch_size=8, columns=cols + ["spans"]):
                for r in b.to_pylist():
                    if r["session_id"] not in keep:
                        continue
                    s = session(r)
                    if s is None or not s[0]:
                        stats["no chat span"] += 1
                        continue
                    msgs, tools = s
                    stats["sessions"] += 1
                    stats["calls"] += sum(len(m.get("tool_calls") or []) for m in msgs)
                    w.write(json.dumps({"id": r["session_id"], "benchmark": r["benchmark"], "harness": r["harness"],
                                        "model": model_of(r["models"]),
                                        "messages": json.dumps(msgs, ensure_ascii=False),
                                        "tools": json.dumps(tools, ensure_ascii=False)}, ensure_ascii=False) + "\n")
    meta = {"source": "Exgentic/agent-llm-traces-v2", "revision": REVISION, "per_cell": args.per_cell,
            "cells": len(cells), "skipped_harness": sorted(SKIP_HARNESS), **stats}
    (out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(meta)


if __name__ == "__main__":
    main()
