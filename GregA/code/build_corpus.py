# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "tokenizers==0.22.2",
#     "huggingface_hub==0.36.2",
#     "pyarrow==21.0.0",
# ]
# ///
"""Tokenizer corpus v1: train, test_id and test_ood rows from 10 sources in one schema, chats in Slayer ChatML.

Every agent session is rebuilt as a chat in one message schema (role, content, tool_calls [{name, arguments as a
JSON string}], optional reasoning) with tool definitions as [{name, description, parameters}], then rendered by
chat_render.render, the Slayer1B ChatML + Hermes format of gangel/agent-sbx-slayer-tool-calling. Plain text (C4,
FineWeb-2) is kept as is. Each source is read by its own function below; the reading rules are listed in SOURCES
and copied into the generated README.md, which is the bill of materials (BOM) of the corpus.

Output, one JSON object per line:
    <out>/data/{train,test_id,test_ood}/<source>.jsonl
    <out>/bom.json      sources, revisions, licences, files read, row and character counts, drops, overlap checks
    <out>/README.md     the same as tables, plus the reading rules

Row fields: id, source, split, hf_repo, revision, config, source_split, source_file, source_columns, model, kind
("chat" or "text"), messages (JSON string or null), tools (JSON string or null), template ("slayer-chatml-hermes"
or null), text (the string a tokenizer is trained on), n_chars, meta (JSON string, source-specific fields).

    uv run code/build_corpus.py   # out: GREGA_DATA/slayer-tokenizer-corpus
"""
import argparse
import ast
import collections
import glob
import gzip
import hashlib
import json
import re
import subprocess
import time
import sys
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem, hf_hub_download, snapshot_download

sys.path.insert(0, str(Path(__file__).resolve().parent))
import chat_render as C  # noqa: E402
import common_v6 as K  # noqa: E402

# MCP-Atlas: pinned revision, tool-result cut, and the 6 servers absent from our own sessions (their tasks are test_ood)
ATLAS_REVISION = "8c563b55d7c967755f474299848049834d624617"
MAX_RESULT = 32000
HELD_OUT_SERVERS = {"mongodb", "national-parks", "met-museum", "open-library", "whois", "pubmed"}


def server_of(tool_name):
    return tool_name.split("_")[0]

VERSION = "v1"
TEMPLATE = "slayer-chatml-hermes"
GENERAL_TRAIN_CHARS = 500_000_000  # per plain-text source, whole documents in file order
GENERAL_TEST_CHARS = 10_000_000
PLACEHOLDER = re.compile(r"\$\d+")  # unresolved references left by the Terminal-Bench scraper
THINK = re.compile(r"<think>(.*?)</think>", re.S)
TOOL_CALL = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)
TOOL_RESPONSE = re.compile(r"<tool_response>\s*(.*?)\s*</tool_response>", re.S)
REACT = re.compile(r"^\s*(?:Thought:)?\s*(?P<thought>.*?)\s*\nAction:\s*(?P<name>[^\n]*?)\s*\nAction Input:\s*"
                   r"(?P<input>.*?)\s*$", re.S)
TB_APIS = "\nSpecifically, you have access to the following APIs: "

SOURCES = {
    "dataset05": dict(
        hf_repo="gangel/agent-sbx-slayer-tool-calling", licence="Apache-2.0", local=True,
        splits="`train` → train; `test_id` → test_id; `test_ood` → test_ood",
        rules="Longest case per (session, variant) from `data/dataset05/{train,test}.jsonl` (cases are prefixes of "
              "one session; the variant is the renamed-tools copy, the `~vN` suffix of `case_id`). Columns "
              "`messages`, `tools` are already in the schema; the rendered text is asserted equal to the `text` "
              "column."),
    "mcp_atlas": dict(
        hf_repo="ScaleAI/MCP-Atlas", revision=ATLAS_REVISION, licence="CC-BY-4.0",
        splits="one `train` split; tasks that call any of mongodb, national-parks, met-museum, open-library, whois, "
               "pubmed → test_ood (servers absent from our data), the rest → train",
        rules="Columns `TASK`, `PROMPT`, `TRAJECTORY`. PROMPT is the user turn; TRAJECTORY (OpenAI messages) gives "
              "assistant turns with tool_calls and tool results (text parts only, image parts dropped, each result "
              "cut to 32,000 characters). No tool definitions (the set has tool names only). Same reading and split "
              "by server (HELD_OUT_SERVERS)."),
    "playwright_mcp": dict(
        hf_repo="jdaddyalbs/playwright-mcp-toolcalling", revision="78806e42a8f9260e8dcbb5be42ab759b72b4babd",
        licence="MIT", splits="`train` (data/train.parquet) → train; `test` (data/test.parquet) → test_id; `val` and "
                              "`unprocessed` not used",
        rules="Column `messages` (list of JSON strings, Ollama format) gives the chat; tool definitions are parsed "
              "from the `<tools>` block of the `text` column (one JSON per line). `<think>` blocks in assistant "
              "content move to `reasoning`; empty assistant messages (no text, no calls) are dropped. Model "
              "qwen3:32b, real playwright-mcp v0.0.31 results."),
    "codex": dict(
        hf_repo="israellaguan/codex-tool-use-trajectories", revision="69019b2c717fe7be8f4fab16b317e4b8bbcf831b",
        licence="MIT", splits="config `trajectories`: `train` → train; `test` (trajectories.eval.jsonl, held out by "
                              "session) → test_id",
        rules="Column `messages` (OpenAI format: tool_calls with JSON-string arguments, tool messages by "
              "tool_call_id). No tool definitions in the set. One row per turn segment."),
    "toolbench": dict(
        hf_repo="tuandunghcmut/toolbench-v1", revision="36de9b189753ad5de276181974f97df15e8c3202",
        licence="Apache-2.0 (re-upload of OpenBMB ToolBench)",
        splits="config `default` `train` → train (`validation` not used); config `benchmark`: `g1_tool`, "
               "`g1_category`, `g2_category` → test_ood (tools or categories absent from train); `g1_instruction`, "
               "`g2_instruction`, `g3_instruction` → test_id",
        rules="Train: column `conversations` ({from: [...], value: [...]}). Each step of a session is a separate row "
              "(`id` = \"Step N: <query>\"); the longest row per (system, query) is kept. The system value is split "
              "at \"Specifically, you have access to the following APIs:\": the text before stays the system turn, "
              "the Python-literal list after it becomes the tool definitions. Assistant values in ReAct form "
              "(\"Thought: … Action: name Action Input: {…}\") become content (the thought) plus one tool call; "
              "`function` values become tool messages. Test: columns `query`, `api_list` only (no trajectories): one "
              "user turn plus the tool definitions, converted from `api_list` with ToolBench's own naming "
              "(`<api>_for_<tool>`, standardised) and the train set's `Finish` tool appended."),
    "terminalbench": dict(
        hf_repo="yoonholee/terminalbench-trajectories", revision="04e8940f5b6736a7ce8d22224fe2f2af74163ed2",
        licence="Apache-2.0", splits="one `train` split → train; no test split",
        rules="Column `steps` (JSON list of {src, msg, tools [{fn, cmd}], obs}); rows with no steps are skipped. "
              "Leading `system` steps form the system turn, later ones become user turns; `agent` steps become "
              "assistant turns with one tool call per tool (name `fn`, arguments {\"cmd\": cmd}); `obs` becomes a "
              "tool message after a call, or a user turn when the step has no call. Fields equal to an unresolved "
              "scraper reference (`$31` etc.) are treated as missing: a placeholder msg gives empty content, a "
              "placeholder obs no tool message, a tool whose cmd holds one is dropped. Sessions left with no "
              "assistant turn are dropped. No tool definitions."),
    "hermes_agent": dict(
        hf_repo="lambda/hermes-agent-reasoning-traces", revision="b92885e4f0161d4b2536512710e004d4892cac6e",
        licence="Apache-2.0", splits="configs `kimi` and `glm-5.1`, `train` → train; no test split (the "
                                     "unlisted data/train-*.parquet files are not used)",
        rules="Columns `conversations` (ShareGPT: system, human, gpt, tool) and `tools` (JSON). The system value is "
              "only the Hermes function-calling template with the tool list, so it is dropped and `tools` gives "
              "the definitions. gpt values: `<think>` → reasoning, each `<tool_call>` JSON → a tool call, the rest "
              "→ content. tool values: each `<tool_response>` block → one tool message whose content is the "
              "block's `content` field (JSON-dumped when not a string)."),
    "c4_en": dict(
        hf_repo="allenai/c4", revision="1588ec454efa1a09f29cd18ddd04fe05fc8653a2", licence="ODC-BY",
        splits="config `en`: en/c4-train.00000-of-01024.json.gz → train; en/c4-validation.00000-of-00008.json.gz → "
               "test_id",
        rules=f"Column `text`, documents in file order up to {GENERAL_TRAIN_CHARS:,} characters (train) and "
              f"{GENERAL_TEST_CHARS:,} (test)."),
    "c4_pl": dict(
        hf_repo="allenai/c4", revision="1588ec454efa1a09f29cd18ddd04fe05fc8653a2", licence="ODC-BY",
        splits="config `pl` (mC4): multilingual/c4-pl.tfrecord-00000-of-01024.json.gz → train; "
               "multilingual/c4-pl-validation.tfrecord-00000-of-00004.json.gz → test_id",
        rules=f"Column `text`, documents in file order up to {GENERAL_TRAIN_CHARS:,} characters (train) and "
              f"{GENERAL_TEST_CHARS:,} (test)."),
    "fineweb2_pl": dict(
        hf_repo="HuggingFaceFW/fineweb-2", revision="af9c13333eb981300149d5ca60a8e9d659b276b9", licence="ODC-BY",
        splits="config `pol_Latn`: data/pol_Latn/train/000_00000.parquet → train; data/pol_Latn/test/"
               "000_00000.parquet → test_id",
        rules=f"Column `text`, documents in file order up to {GENERAL_TRAIN_CHARS:,} characters (train) and "
              f"{GENERAL_TEST_CHARS:,} (test)."),
}


# ---------------------------------------------------------------- schema helpers

def msg(role, content, tool_calls=None, reasoning=None):
    m = {"role": role, "content": content or ""}
    if tool_calls:
        m["tool_calls"] = tool_calls
    if reasoning:
        m["reasoning"] = reasoning
    return m


def call(name, arguments, stats):
    """A tool call; arguments become a JSON string (unparsable text is kept as a JSON string literal)."""
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments) if arguments.strip() else {}
        except json.JSONDecodeError:
            stats["arguments_not_json"] += 1
    return {"name": name, "arguments": json.dumps(arguments, ensure_ascii=False)}


def flat_tool(t):
    f = t.get("function", t) if isinstance(t, dict) else {}
    return {"name": f.get("name") or "", "description": f.get("description") or "",
            "parameters": f.get("parameters") or {"type": "object", "properties": {}}}


def split_think(text, stats):
    text = text or ""
    reasoning = [r.strip() for r in THINK.findall(text)]
    text = THINK.sub("", text)
    if "<think>" in text:  # unclosed block: the rest is reasoning
        head, tail = text.split("<think>", 1)
        reasoning.append(tail.strip())
        text = head
        stats["unclosed_think"] += 1
    return text.strip(), "\n\n".join(r for r in reasoning if r)


def keep(m):
    return m["role"] != "assistant" or m["content"].strip() or m.get("tool_calls")


def first_user(messages):
    return next((m["content"] for m in messages if m["role"] == "user"), "")


class Writer:
    def __init__(self, out):
        self.out, self.files, self.stats = out, {}, collections.defaultdict(collections.Counter)
        self.keys = collections.defaultdict(list)  # (source, split) -> hashes of row keys, for the overlap check

    def write(self, source, split, rid, *, kind, text, messages=None, tools=None, model=None, meta=None,
              config=None, source_split=None, source_file=None, columns=(), key=None):
        spec = SOURCES[source]
        if (split, source) not in self.files:
            (self.out / "data" / split).mkdir(parents=True, exist_ok=True)
            self.files[split, source] = open(self.out / "data" / split / f"{source}.jsonl", "w", encoding="utf-8")
        row = {"id": f"{source}:{rid}", "source": source, "split": split, "hf_repo": spec["hf_repo"],
               "revision": spec.get("revision"), "config": config, "source_split": source_split,
               "source_file": source_file, "source_columns": list(columns), "model": model, "kind": kind,
               "messages": json.dumps(messages, ensure_ascii=False) if messages is not None else None,
               "tools": json.dumps(tools, ensure_ascii=False) if tools is not None else None,
               "template": TEMPLATE if kind == "chat" else None, "text": text, "n_chars": len(text),
               "meta": json.dumps(meta or {}, ensure_ascii=False)}
        self.files[split, source].write(json.dumps(row, ensure_ascii=False) + "\n")
        s = self.stats[f"{source}/{split}"]
        s["rows"] += 1
        s["chars"] += len(text)
        if source_split:
            s[f"rows_from:{source_split}"] += 1
        if kind == "chat":
            s["rows_with_tools"] += bool(tools)
            for m in messages:
                s[f"messages:{m['role']}"] += 1
                s["tool_calls"] += len(m.get("tool_calls") or [])
        key = key if key is not None else (first_user(messages) if kind == "chat" else text)
        self.keys[source, split].append(hashlib.sha1(" ".join(key.split()).encode()).hexdigest())

    def chat(self, source, split, rid, messages, tools, **kw):
        messages = [m for m in messages if keep(m)]
        self.write(source, split, rid, kind="chat", text=C.render(messages, tools), messages=messages,
                   tools=tools, **kw)

    def close(self):
        for f in self.files.values():
            f.close()
        for (source, split), keys in self.keys.items():
            if split != "train":
                train = set(self.keys.get((source, "train"), ()))
                self.stats[f"{source}/{split}"]["key_also_in_train"] = sum(k in train for k in keys)


# ---------------------------------------------------------------- sources

def read_dataset05(w, dataset_dir):
    for fname in ("train", "test"):
        best = {}
        with open(Path(dataset_dir) / "data" / "dataset05" / f"{fname}.jsonl", encoding="utf-8") as f:
            for line in f:
                c = json.loads(line)
                key = (c["split"], c["session_id"], c["case_id"].rsplit("~", 1)[1])
                if len(c["text"]) > len(best.get(key, {}).get("text", "")):
                    best[key] = c
        for key in sorted(best):
            c = best[key]
            assert C.render(c["messages"], c["tools"]) == c["text"], c["case_id"]
            w.write("dataset05", c["split"], c["case_id"], kind="chat", text=c["text"], messages=c["messages"],
                    tools=c["tools"], source_split=c["split"], source_file=f"data/dataset05/{fname}.jsonl",
                    columns=("messages", "tools"),
                    meta={"session_id": c["session_id"], "variant_kind": c["variant_kind"], "kind": c["kind"]})


def read_mcp_atlas(w):
    path = hf_hub_download("ScaleAI/MCP-Atlas", "MCP-Atlas.parquet", repo_type="dataset", revision=ATLAS_REVISION)
    stats = w.stats["mcp_atlas/_read"]
    rows = pq.read_table(path).to_pylist()
    for r in sorted(rows, key=lambda r: r["TASK"]):
        msgs, call_server, servers = [msg("user", r["PROMPT"])], {}, []
        for m in json.loads(r["TRAJECTORY"]):
            if m["role"] == "assistant":
                calls = m.get("tool_calls") or []
                call_server.update((c["id"], server_of(c["function"]["name"])) for c in calls)
                msgs.append(msg("assistant", (m.get("content") or "").strip(),
                                [call(c["function"]["name"], c["function"]["arguments"], stats) for c in calls]))
            else:
                text = "\n".join(p["text"] for p in m["content"] if p.get("type") == "text")
                stats["results_cut_to_32k"] += len(text) > MAX_RESULT
                msgs.append(msg("tool", text[:MAX_RESULT]))
                servers.append(call_server.get(m.get("tool_call_id")))
        split = "test_ood" if set(call_server.values()) & HELD_OUT_SERVERS else "train"
        w.chat("mcp_atlas", split, r["TASK"], msgs, [], source_split="train", source_file="MCP-Atlas.parquet",
               columns=("TASK", "PROMPT", "TRAJECTORY"),
               meta={"servers": sorted({s for s in call_server.values() if s}), "result_servers": servers})


def read_playwright(w):
    rev = SOURCES["playwright_mcp"]["revision"]
    root = snapshot_download("jdaddyalbs/playwright-mcp-toolcalling", repo_type="dataset", revision=rev,
                             allow_patterns=["data/train.parquet", "data/test.parquet"])
    stats = w.stats["playwright_mcp/_read"]
    for src, split in (("train", "train"), ("test", "test_id")):
        for i, r in enumerate(pq.read_table(f"{root}/data/{src}.parquet").to_pylist()):
            blocks = re.findall(r"<tools>\n(.*?)\n</tools>", r["text"], re.S)
            tools = [flat_tool(json.loads(line)) for line in blocks[-1].split("\n") if line.strip()] if blocks else []
            stats["rows_without_tools_block"] += not blocks
            msgs = []
            for raw in r["messages"]:
                m = json.loads(raw)
                if m["role"] == "assistant":
                    content, reasoning = split_think(m.get("content"), stats)
                    if m.get("thinking"):
                        reasoning = (m["thinking"].strip() + "\n\n" + reasoning).strip()
                    tcs = m.get("tool_calls")
                    tcs = json.loads(tcs) if isinstance(tcs, str) else (tcs or [])
                    msgs.append(msg("assistant", content,
                                    [call(t["function"]["name"], t["function"].get("arguments") or {}, stats)
                                     for t in tcs], reasoning))
                else:
                    msgs.append(msg(m["role"], m.get("content")))
            w.chat("playwright_mcp", split, f"{src}-{i:05d}", msgs, tools, model=r["model"], source_split=src,
                   source_file=f"data/{src}.parquet", columns=("messages", "text"),
                   meta={"query": r["query"], "num_tools": r["num_tools"], "llm_match": r["llm_match"]})


def read_codex(w):
    rev = SOURCES["codex"]["revision"]
    stats = w.stats["codex/_read"]
    for fname, src, split in (("trajectories.train.jsonl", "train", "train"),
                              ("trajectories.eval.jsonl", "test", "test_id")):
        path = hf_hub_download("israellaguan/codex-tool-use-trajectories", fname, repo_type="dataset", revision=rev)
        with open(path, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                msgs = []
                for m in r["messages"]:
                    if m["role"] == "assistant":
                        msgs.append(msg("assistant", (m.get("content") or "").strip(),
                                        [call(c["function"]["name"], c["function"]["arguments"], stats)
                                         for c in m.get("tool_calls") or []]))
                    else:
                        msgs.append(msg(m["role"], m.get("content")))
                w.chat("codex", split, r["id"], msgs, [], model=r["model"], config="trajectories", source_split=src,
                       source_file=fname, columns=("messages",),
                       meta={"session_id": r["session_id"], "segment": r["segment"],
                             "segments_total": r["segments_total"], "effort": r["effort"]})


def tb_standardize(s):
    """ToolBench's own name standardisation (ToolBench toolbench/utils.py)."""
    s = re.sub(r"(_)\1+", "_", re.sub("[^一-龥^a-z^A-Z^0-9^_]", "_", s)).lower().strip("_")
    return "get_" + s if s and s[0].isdigit() else s


def tb_change_name(name):
    return "is_" + name if name in ("from", "class", "return", "false", "true", "id", "and") else name


def tb_api_to_tool(api):
    """ToolBench's api_json_to_openai_json: a benchmark api_list entry as a train-style function definition."""
    tool = tb_standardize(api["tool_name"])
    name = (tb_change_name(tb_standardize(api["api_name"])) + f"_for_{tool}")[-64:]
    desc = f"This is the subfunction for tool \"{tool}\", you can use this tool."
    if (api.get("api_description") or "").strip():
        desc += ("The description of this function is: \""
                 + api["api_description"].strip().replace(api["api_name"], name)[:256] + "\"")
    params = {"type": "object", "properties": {}, "required": [], "optional": []}
    types = {"NUMBER": "integer", "STRING": "string", "BOOLEAN": "boolean"}
    for group, key in (("required_parameters", "required"), ("optional_parameters", "optional")):
        for p in api.get(group) or []:
            pname = tb_change_name(tb_standardize(p["name"]))
            prop = {"type": types.get(p.get("type"), "string"), "description": (p.get("description") or "")[:256]}
            if len(str(p.get("default", ""))) != 0:
                prop["example_value"] = p["default"]
            params["properties"][pname] = prop
            params[key].append(pname)
    return {"name": name, "description": desc, "parameters": params}


def read_toolbench(w):
    rev = SOURCES["toolbench"]["revision"]
    root = snapshot_download("tuandunghcmut/toolbench-v1", repo_type="dataset", revision=rev)
    stats = w.stats["toolbench/_read"]
    best = {}
    for path in sorted(glob.glob(f"{root}/data/train-*.parquet")):
        for i, r in enumerate(pq.read_table(path).to_pylist()):
            c = r["conversations"]
            key = (c["value"][0], c["value"][1])
            size = (len(c["from"]), sum(map(len, c["value"])))
            if key not in best or size > best[key][0]:
                best[key] = (size, r, f"data/{Path(path).name}", i)
            stats["train_rows_read"] += 1
    finish = None
    for key in sorted(best, key=lambda k: hashlib.sha1((k[0] + k[1]).encode()).hexdigest()):
        _, r, fname, i = best[key]
        c = r["conversations"]
        system, _, apis = c["value"][0].partition(TB_APIS)
        tools = [flat_tool(t) for t in ast.literal_eval(apis.strip())] if apis else []
        stats["sessions_without_api_list"] += not apis
        finish = finish or next((t for t in tools if t["name"] == "Finish"), None)
        msgs = [msg("system", system.strip())]
        for role, value in zip(c["from"][1:], c["value"][1:]):
            if role == "assistant":
                m = REACT.match(value)
                if m:
                    msgs.append(msg("assistant", m["thought"], [call(m["name"], m["input"], stats)]))
                else:
                    stats["assistant_not_react"] += 1
                    msgs.append(msg("assistant", value.strip()))
            elif role == "function":
                msgs.append(msg("tool", value))
            else:
                msgs.append(msg("user", value.strip()))
        query = re.sub(r"\s*Begin!\s*$", "", c["value"][1]).strip()
        w.chat("toolbench", "train", "q" + hashlib.sha1((key[0] + key[1]).encode()).hexdigest()[:16], msgs, tools,
               config="default", source_split="train", source_file=fname, columns=("conversations",),
               meta={"source_row": i, "source_id_step": r["id"].split(":", 1)[0]}, key=query)
    for sub in ("g1_tool", "g1_category", "g2_category", "g1_instruction", "g2_instruction", "g3_instruction"):
        split = "test_id" if sub.endswith("instruction") else "test_ood"
        fname = f"benchmark/{sub}-00000-of-00001.parquet"
        for r in pq.read_table(f"{root}/{fname}").to_pylist():
            tools = [tb_api_to_tool(a) for a in json.loads(r["api_list"])] + ([finish] if finish else [])
            w.chat("toolbench", split, f"{sub}-{r['query_id']}", [msg("user", r["query"])], tools, config="benchmark",
                   source_split=sub, source_file=fname, columns=("query", "api_list"), key=r["query"],
                   meta={"query_id": r["query_id"], "relevant_apis": json.loads(r["relevant_apis"])})


def read_terminalbench(w):
    rev = SOURCES["terminalbench"]["revision"]
    root = snapshot_download("yoonholee/terminalbench-trajectories", repo_type="dataset", revision=rev,
                             allow_patterns=["data/*"])
    stats = w.stats["terminalbench/_read"]
    ph = lambda v: isinstance(v, str) and bool(PLACEHOLDER.fullmatch(v))
    for path in sorted(glob.glob(f"{root}/data/train-*.parquet")):
        for r in pq.read_table(path).to_pylist():
            stats["trials_read"] += 1
            steps = json.loads(r["steps"]) if r["steps"] else None
            if not steps:
                stats["trials_without_steps"] += 1
                continue
            msgs, started = [], False
            for st in steps:
                src, text, obs = st.get("src"), st.get("msg"), st.get("obs")
                if ph(text):
                    stats["placeholder_msg"] += 1
                    text = None
                if ph(obs):
                    stats["placeholder_obs"] += 1
                    obs = None
                if src == "system" and not started:
                    msgs.append(msg("system", text))
                    continue
                started = True
                if src == "agent":
                    calls = []
                    for t in st.get("tools") or []:
                        cmd = t.get("cmd")
                        if ph(cmd) or (isinstance(cmd, list) and any(ph(x) for x in cmd)):
                            stats["placeholder_cmd_call_dropped"] += 1
                            continue
                        calls.append(call(t.get("fn") or "tool", {"cmd": cmd}, stats))
                    msgs.append(msg("assistant", (text or "").strip(), calls))
                    if obs is not None:
                        msgs.append(msg("tool" if calls else "user", obs))
                else:
                    if text is not None:
                        msgs.append(msg("user", text))
                    if obs is not None:
                        msgs.append(msg("user", obs))
            if not any(m["role"] == "assistant" and keep(m) for m in msgs):
                stats["trials_without_assistant_turn"] += 1
                continue
            w.chat("terminalbench", "train", r["trial_id"], msgs, [], model=r["model"], source_split="train",
                   source_file=f"data/{Path(path).name}", columns=("steps",),
                   meta={"task_name": r["task_name"], "agent": r["agent"], "reward": r["reward"]})


def read_hermes(w):
    rev = SOURCES["hermes_agent"]["revision"]
    stats = w.stats["hermes_agent/_read"]
    for cfg in ("kimi", "glm-5.1"):
        fname = f"data/{cfg}/train.parquet"
        path = hf_hub_download("lambda/hermes-agent-reasoning-traces", fname, repo_type="dataset", revision=rev)
        for r in pq.read_table(path).to_pylist():
            tools = [flat_tool(t) for t in json.loads(r["tools"])]
            msgs = []
            for m in r["conversations"]:
                role, value = m["from"], m["value"] or ""
                if role == "system":
                    stats["system_dropped"] += 1
                    if not value.startswith("You are a function calling AI model."):
                        stats["system_not_hermes_template"] += 1
                elif role == "human":
                    msgs.append(msg("user", value))
                elif role == "gpt":
                    text, reasoning = split_think(value, stats)
                    calls = []
                    for block in TOOL_CALL.findall(text):
                        try:
                            j = json.loads(block)
                            calls.append(call(j["name"], j.get("arguments") or {}, stats))
                        except (json.JSONDecodeError, KeyError, TypeError):
                            stats["tool_call_not_json"] += 1
                    text = TOOL_CALL.sub("", text).strip() if calls else text
                    msgs.append(msg("assistant", text, calls, reasoning))
                elif role == "tool":
                    for block in TOOL_RESPONSE.findall(value):
                        try:
                            content = json.loads(block).get("content")
                        except (json.JSONDecodeError, AttributeError):
                            stats["tool_response_not_json"] += 1
                            content = block
                        msgs.append(msg("tool", content if isinstance(content, str)
                                        else json.dumps(content, ensure_ascii=False)))
                else:
                    stats[f"unknown_role:{role}"] += 1
            w.chat("hermes_agent", "train", f"{cfg}/{r['id']}", msgs, tools, model=cfg, config=cfg,
                   source_split="train", source_file=fname, columns=("conversations", "tools"),
                   meta={"category": r["category"], "subcategory": r["subcategory"]})


def read_plain(w, source, items):
    """items: (split, config, source_split, file name, iterator of (doc id, text, meta))."""
    for split, config, src, fname, docs in items:
        cap = GENERAL_TRAIN_CHARS if split == "train" else GENERAL_TEST_CHARS
        total = 0
        for rid, text, meta in docs:
            if total >= cap:
                break
            total += len(text)
            w.write(source, split, rid, kind="text", text=text, config=config,
                    source_split=src, source_file=fname, columns=("text",), meta=meta)


def c4_docs(fname):
    path = hf_hub_download("allenai/c4", fname, repo_type="dataset", revision=SOURCES["c4_en"]["revision"])
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for i, line in enumerate(f):
            d = json.loads(line)
            yield f"{Path(fname).name.split('.json')[0]}-{i}", d["text"], {"url": d.get("url")}


def fineweb_docs(fname):
    fs = HfFileSystem()
    with fs.open(f"datasets/HuggingFaceFW/fineweb-2@{SOURCES['fineweb2_pl']['revision']}/{fname}", "rb") as f:
        for batch in pq.ParquetFile(f).iter_batches(columns=["id", "text", "url"], batch_size=2048):
            for d in batch.to_pylist():
                yield d["id"], d["text"], {"url": d.get("url")}


# ---------------------------------------------------------------- BOM

def readme(bom):
    lines = [f"# Slayer tokenizer corpus {VERSION}", "",
             f"Generated by `GregA/code/build_corpus.py` on {bom['built']}; do not edit by hand. Bill of "
             "materials (BOM) of the corpus for tokenizer experiments: every source, the exact revision read, the "
             "split mapping and the reading rules. Machine-readable copy: `bom.json`.", "",
             "Layout: `data/{train,test_id,test_ood}/<source>.jsonl`. Chats are rebuilt in one message schema and "
             f"rendered by `chat_render.render` ({TEMPLATE}: ChatML turns, tool definitions as JSON lines in "
             "`<tools>`, Hermes `<tool_call>` / `<tool_response>` blocks, reasoning not rendered); `messages` and "
             "`tools` keep the chat so it can be rendered with another template later. Plain text is stored as is.",
             "", "## Sources", "", "| source | Hugging Face repo | revision | licence | splits used |",
             "|---|---|---|---|---|"]
    for k, s in SOURCES.items():
        rev = bom["sources"][k].get("revision") or ""
        lines.append(f"| `{k}` | [{s['hf_repo']}](https://huggingface.co/datasets/{s['hf_repo']}) | "
                     f"`{rev[:12]}` | {s['licence']} | {s['splits']} |")
    lines += ["", "## Rows and characters", "", "| source | split | rows | characters | rows with tool definitions | "
              "tool calls | test rows whose first user turn (or text) is also in train |", "|---|---|---:|---:|---:|---:|---:|"]
    totals = collections.Counter()
    for key, s in sorted(bom["counts"].items()):
        source, split = key.split("/")
        totals[split, "rows"] += s["rows"]
        totals[split, "chars"] += s["chars"]
        overlap = s.get("key_also_in_train", 0) if split != "train" else ""
        lines.append(f"| `{source}` | {split} | {s['rows']:,} | {s['chars']:,} | {s.get('rows_with_tools', 0):,} | "
                     f"{s.get('tool_calls', 0):,} | {overlap} |")
    for split in ("train", "test_id", "test_ood"):
        lines.append(f"| **all** | {split} | {totals[split, 'rows']:,} | {totals[split, 'chars']:,} | | | |")
    lines += ["", "## Reading rules", ""]
    for k, s in SOURCES.items():
        lines.append(f"- **`{k}`**: {s['rules']}")
    lines += ["", "## Drops and repairs while reading", ""]
    for k, s in sorted(bom["read_stats"].items()):
        if s:
            lines.append(f"- `{k}`: " + ", ".join(f"{a} {b:,}" for a, b in sorted(s.items())))
    lines += ["", "## Row fields", "",
              "`id`, `source`, `split` (train, test_id, test_ood), `hf_repo`, `revision`, `config`, `source_split`, "
              "`source_file`, `source_columns`, `model`, `kind` (chat or text), `messages` (JSON string: role, "
              "content, tool_calls [{name, arguments as JSON string}], reasoning), `tools` (JSON string: name, "
              "description, parameters), `template`, `text` (what the tokenizer is trained on), `n_chars`, `meta` "
              "(JSON string)."]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default=str(K.DATA / "slayer-tokenizer-corpus"))
    ap.add_argument("--dataset-dir", default=str(K.DATA / "agent-sbx-slayer-tool-calling"))
    ap.add_argument("--only", nargs="*", help="build only these sources (for testing)")
    args = ap.parse_args()
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    w = Writer(out)
    readers = {
        "dataset05": lambda: read_dataset05(w, Path(args.dataset_dir).expanduser()),
        "mcp_atlas": lambda: read_mcp_atlas(w),
        "playwright_mcp": lambda: read_playwright(w),
        "codex": lambda: read_codex(w),
        "toolbench": lambda: read_toolbench(w),
        "terminalbench": lambda: read_terminalbench(w),
        "hermes_agent": lambda: read_hermes(w),
        "c4_en": lambda: read_plain(w, "c4_en", [
            ("train", "en", "train", "en/c4-train.00000-of-01024.json.gz", c4_docs("en/c4-train.00000-of-01024.json.gz")),
            ("test_id", "en", "validation", "en/c4-validation.00000-of-00008.json.gz",
             c4_docs("en/c4-validation.00000-of-00008.json.gz"))]),
        "c4_pl": lambda: read_plain(w, "c4_pl", [
            ("train", "pl", "train", "multilingual/c4-pl.tfrecord-00000-of-01024.json.gz",
             c4_docs("multilingual/c4-pl.tfrecord-00000-of-01024.json.gz")),
            ("test_id", "pl", "validation", "multilingual/c4-pl-validation.tfrecord-00000-of-00004.json.gz",
             c4_docs("multilingual/c4-pl-validation.tfrecord-00000-of-00004.json.gz"))]),
        "fineweb2_pl": lambda: read_plain(w, "fineweb2_pl", [
            ("train", "pol_Latn", "train", "data/pol_Latn/train/000_00000.parquet",
             fineweb_docs("data/pol_Latn/train/000_00000.parquet")),
            ("test_id", "pol_Latn", "test", "data/pol_Latn/test/000_00000.parquet",
             fineweb_docs("data/pol_Latn/test/000_00000.parquet"))]),
    }
    timings = {}
    for k, read in readers.items():
        if args.only and k not in args.only:
            continue
        t0 = time.time()
        read()
        timings[k] = round(time.time() - t0)
        print(k, timings[k], "s", {s: dict(v) for s, v in w.stats.items() if s.startswith(k + "/")}, flush=True)
    w.close()

    ds_rev = subprocess.run(["git", "-C", str(Path(args.dataset_dir).expanduser()), "rev-parse", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    sources = {k: {kk: vv for kk, vv in s.items() if kk != "local"} for k, s in SOURCES.items()}
    sources["dataset05"]["revision"] = ds_rev
    bom = {"version": VERSION, "built": time.strftime("%Y-%m-%d"), "template": TEMPLATE,
           "general_text_caps": {"train_chars": GENERAL_TRAIN_CHARS, "test_chars": GENERAL_TEST_CHARS},
           "sources": sources,
           "counts": {k: dict(v) for k, v in sorted(w.stats.items()) if not k.endswith("/_read")},
           "read_stats": {k.split("/")[0]: dict(v) for k, v in sorted(w.stats.items()) if k.endswith("/_read")},
           "seconds": timings,
           "files": {str(p.relative_to(out)): p.stat().st_size for p in sorted((out / "data").rglob("*.jsonl"))}}
    if not args.only:
        (out / "bom.json").write_text(json.dumps(bom, indent=1, ensure_ascii=False), encoding="utf-8")
        (out / "README.md").write_text(readme(bom), encoding="utf-8")
    print(json.dumps(bom["counts"], indent=1))


if __name__ == "__main__":
    main()
