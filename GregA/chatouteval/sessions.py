"""Session sets of ChatOutEval: public agent sessions, none of them in the training data of GregA tokenizers.

Each set is pinned to a Hugging Face dataset at a fixed revision and converted to one session format: a JSONL row per
session with `id`, `benchmark` (the group a result column is reported for), `harness`, `messages` (JSON string: role /
content / tool_calls [{name, arguments}]) and `tools` (JSON string: [{name, description, parameters}]). The converted
file must have the pinned SHA-256, so every run of every user measures the same sessions. `words.json` holds the word
count of each session (`words.session_words`), so a measurement run needs no NLTK.

- `exgentic`: Exgentic/agent-llm-traces-v2 (CDLA-Permissive-2.0). Per session the chat span with the longest input
  (the main conversation; subagent spans are shorter) gives the transcript = its system instructions + input messages
  + output messages; its `gen_ai.tool.definitions` give the tools. Parts: `text` -> content, `tool_call` -> tool_calls,
  `tool_call_response` -> a `tool` message (a content-block list `[{"type": "text", "text": ..}]` is unwrapped to its
  text, as the model reads it), `thinking` dropped. Harness `smolagents_code` is left out (code actions, no
  structured calls). Sample: at most 10 sessions per (benchmark, harness, model), picked by blake2b of the session id.
- `toolathlon`: hkust-nlp/Toolathlon-Trajectories (CC-BY-4.0, gated: accept its terms on the Hub and log in with
  `hf auth login`), run 1 of each of the 22 models. Per row: system prompt `config.system_prompts.agent`, `messages`
  (OpenAI chat format; tool calls may be a Python-literal string), the task's tools `tool_calls.tools`; an MCP content
  block `{"type": "text", "text": ..}` in a tool result is unwrapped to its text. Sample: at most 3 runs per task
  (different models), picked by blake2b of model and task.
- `agentic-swe`: the `agentic-swe` corpus of huggingface/tokbench-corpora (MIT; an excerpt of
  SWE-bench/SWE-smith-trajectories @ 08e109b4): 57 whole SWE-agent sessions as text, `[role]` header lines, the tool
  calls of an assistant turn as one JSON list on its last line. All sessions are taken; the parse is accepted only if
  writing the sessions back gives the file byte for byte. No tool definitions, so `tools` is empty.
"""
import ast
import collections
import hashlib
import json
import os
import re
from pathlib import Path

from formats import sha256

# name: (dataset repo, revision, files to download, sha256 of the converted sessions.jsonl, licence)
SETS = {
    "exgentic": ("Exgentic/agent-llm-traces-v2", "a66623128fe567c67c3cc467642c671a465f8fc2",
                 ["data/train/*.parquet"],
                 "550ddb57ee0e87aa0f1cca01fec141ddd6ed52948ec9c616435c53070dae30ae", "CDLA-Permissive-2.0"),
    "toolathlon": ("hkust-nlp/Toolathlon-Trajectories", "6194034105bc27fa438447172be0e7b4e35396e4", ["*_1.jsonl"],
                   "82e89150b4e959f0fd0f68348db8773cecdd16bcb610b50605d8d0e276fa3394", "CC-BY-4.0"),
    "agentic-swe": ("huggingface/tokbench-corpora", "bafa2fb4795b3bff1ae0c883c9abcb016fdc5964",
                    ["fixtures/agentic-swe.txt"],
                    "1d81b096c16e38371e6ef006300615493d9c2975035969ae4ed332dab8f6734a", "MIT"),
}
EXGENTIC_PER_CELL = 10
EXGENTIC_SKIP_HARNESS = {"smolagents_code"}
TOOLATHLON_PER_TASK = 3
SWE_FILE_SHA256 = "a87d64294615569a06a0badc1440b57c55f3d69fa823cf8274ee95c1ba3ff11a"
SWE_HEADER = re.compile(r"^\[(system|user|assistant|tool)\]\n", re.MULTILINE)


# --- shared helpers ---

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


def convert_tools(defs):
    return [{"name": d["name"], "description": d.get("description") or "",
             "parameters": d.get("parameters") or {"type": "object", "properties": {}}}
            for d in defs if d.get("name")]


def rank(session_id):
    return hashlib.blake2b(f"chatouteval:{session_id}".encode(), digest_size=8).hexdigest()


def _row(id_, benchmark, harness, msgs, tools, **extra):
    return json.dumps({"id": id_, "benchmark": benchmark, "harness": harness, **extra,
                       "messages": json.dumps(msgs, ensure_ascii=False),
                       "tools": json.dumps(tools, ensure_ascii=False) if tools else "[]"},
                      ensure_ascii=False) + "\n"


# --- exgentic ---

def convert_messages(system, messages):
    """OTel gen_ai messages (+ system instruction parts) -> session messages."""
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


def exgentic_session(row):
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


def _model_of(models):
    return ",".join(m if isinstance(m, str) else (m.get("name") or json.dumps(m, sort_keys=True))
                    for m in models or [])


def convert_exgentic(src, w):
    import pyarrow.parquet as pq
    files = sorted(Path(src).glob("data/train/*.parquet"))
    assert files, f"{src}: no data/train/*.parquet"
    cols = ["session_id", "harness", "benchmark", "models"]
    cells = collections.defaultdict(list)  # pass 1: ids only
    for f in files:
        for b in pq.ParquetFile(f).iter_batches(batch_size=256, columns=cols):
            for r in b.to_pylist():
                if r["harness"] not in EXGENTIC_SKIP_HARNESS:
                    cells[(r["benchmark"], r["harness"], _model_of(r["models"]))].append(r["session_id"])
    keep = {s for ids in cells.values() for s in sorted(ids, key=rank)[:EXGENTIC_PER_CELL]}
    stats = collections.Counter(cells=len(cells))
    for f in files:
        for b in pq.ParquetFile(f).iter_batches(batch_size=8, columns=cols + ["spans"]):
            for r in b.to_pylist():
                if r["session_id"] not in keep:
                    continue
                s = exgentic_session(r)
                if s is None or not s[0]:
                    stats["no chat span"] += 1
                    continue
                stats["sessions"] += 1
                w.write(_row(r["session_id"], r["benchmark"], r["harness"], *s, model=_model_of(r["models"])))
    return stats


# --- toolathlon ---

def _literal(x, default):
    """A JSON string, a Python-literal string (Toolathlon tool calls) or the value itself."""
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


def convert_toolathlon(src, w):
    files = sorted(Path(src).glob("*_1.jsonl"))
    assert files, f"{src}: no *_1.jsonl"
    tasks = collections.defaultdict(list)
    for f in files:
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                tasks[r["task_name"]].append(r["modelname_run"])
    keep = {(t, m) for t, ms in tasks.items() for m in sorted(ms, key=lambda m: rank(f"{m}/{t}"))[:TOOLATHLON_PER_TASK]}
    stats = collections.Counter(files=len(files), tasks=len(tasks))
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
                w.write(_row(f"{r['modelname_run']}/{r['task_name']}", "toolathlon", "toolathlon", msgs, tools,
                             model=r["modelname_run"].rsplit("_", 1)[0], task=r["task_name"],
                             servers=_literal(r["config"], {}).get("needed_mcp_servers")))
    return stats


# --- agentic-swe ---

def agentic_swe_turns(text):
    """[(role, body)] of the fixture text; joining `[role]\\n` + body gives the text back."""
    parts = SWE_HEADER.split(text)
    assert parts[0] == "", "text before the first role header"
    turns = list(zip(parts[1::2], parts[2::2]))
    assert "".join(f"[{r}]\n{b}" for r, b in turns) == text
    return turns


def agentic_swe_sessions(text):
    """Session messages of the fixture; a `[system]` header starts a session."""
    out = []
    for role, body in agentic_swe_turns(text):
        body = body.rstrip("\n")  # the separator between turns
        if role == "system":
            out.append([])
        d = {"role": role, "content": body}
        if role == "assistant":
            head, _, last = body.rpartition("\n")
            if last.startswith('[{"') and '"function"' in last:
                calls = json.loads(last)
                d = {"role": role, "content": head,
                     "tool_calls": [{"name": c["function"]["name"],
                                     "arguments": json.dumps(_arguments(c["function"]["arguments"]),
                                                             ensure_ascii=False)} for c in calls]}
        out[-1].append(d)
    return out


def convert_agentic_swe(src, w):
    path = Path(src) / "fixtures" / "agentic-swe.txt"
    if not path.exists():
        path = Path(src) / "agentic-swe.txt"
    assert sha256(path) == SWE_FILE_SHA256, f"{path}: not the pinned file"
    sessions = agentic_swe_sessions(path.read_bytes().decode("utf-8"))
    for i, msgs in enumerate(sessions):
        w.write(_row(f"agentic-swe/{i}", "agentic-swe", "swe-agent", msgs, []))
    return collections.Counter(sessions=len(sessions))


CONVERT = {"exgentic": convert_exgentic, "toolathlon": convert_toolathlon, "agentic-swe": convert_agentic_swe}


# --- prepare and read ---

def download(name):
    """Local directory of a set's pinned source files (Hugging Face cache)."""
    from huggingface_hub import snapshot_download
    repo, rev, patterns, _, _ = SETS[name]
    return snapshot_download(repo, repo_type="dataset", revision=rev, allow_patterns=patterns)


def prepare(name, cache, src=None, check=True):
    """Convert set `name` into cache/sessions/<name>/ (sessions.jsonl, words.json, meta.json) and return the dir.
    src: a local copy of the source files instead of the Hub download."""
    import words
    repo, rev, _, pinned, licence = SETS[name]
    out = Path(cache) / "sessions" / name
    out.mkdir(parents=True, exist_ok=True)
    src = src or download(name)
    tmp = out / "sessions.jsonl.tmp"
    with open(tmp, "w", encoding="utf-8") as w:
        stats = CONVERT[name](src, w)
    got = sha256(tmp)
    if check and got != pinned:
        raise AssertionError(f"{name}: converted sessions sha256 {got} != pinned {pinned} ({tmp} kept)")
    os.replace(tmp, out / "sessions.jsonl")
    words.setup(cache)
    counts = {}
    for sid, _, messages, tools in _rows(out / "sessions.jsonl"):
        assert sid not in counts, f"{name}: duplicate session id {sid}"
        counts[sid] = words.session_words(messages, tools)
    (out / "words.json").write_text(json.dumps(counts), encoding="utf-8")
    meta = {"set": name, "source": repo, "revision": rev, "licence": licence, "sessions_sha256": got,
            "words_sha256": sha256(out / "words.json"), **stats}
    (out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return out


def _rows(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            yield r["id"], r["benchmark"], json.loads(r["messages"]), json.loads(r["tools"] or "[]")


def read(set_dir, limit=None):
    """(id, group, messages, tools, words) of each session of a prepared set, at most `limit` per group."""
    set_dir = Path(set_dir)
    counts = json.loads((set_dir / "words.json").read_text(encoding="utf-8"))
    seen = collections.Counter()
    for sid, group, messages, tools in _rows(set_dir / "sessions.jsonl"):
        if limit is not None and seen[group] >= limit:
            continue
        seen[group] += 1
        yield sid, group, messages, tools, counts[sid]
