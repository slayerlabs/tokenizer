"""Training corpus pool for the 64K tokenizer: corpus/{pl,en,code,math,agent}.txt + corpus/manifest.json.

  python code/corpus_build.py fetch   # parallel download -> corpus/raw/<domain>/<source>.txt (+ .json stats)
  python code/corpus_build.py clean   # NFC, control tokens, exact-dup docs, repeated lines -> corpus/<domain>.txt
  python code/corpus_build.py scan    # 13-gram overlap vs bench/data/*.txt, drop docs -> corpus/excluded.json
  python code/corpus_build.py all

Document format: text + "\\x00\\n" (no \\x00 inside text), UTF-8, NFC.
Forbidden sources (bench) are never fetched; bench/manifest.json github_repos are filtered out of code/agent sources
and the final word-13-gram scan removes any remaining overlap.
"""
import hashlib, json, os, random, re, sys, time, unicodedata
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CORPUS = ROOT / "corpus"
RAW = CORPUS / "raw"
BENCH = ROOT / "bench"
SEED = 20261207
DOMAINS = ["pl", "en", "code", "math", "agent"]
MB = 1_000_000
PERMISSIVE = {"mit", "apache-2.0", "bsd-3-clause", "bsd-2-clause", "isc", "cc0-1.0", "unlicense"}

FW2 = ("HuggingFaceFW/fineweb-2", "af9c13333eb981300149d5ca60a8e9d659b276b9")
FPDF = ("HuggingFaceFW/finepdfs", "220bac3acbf07789502c621d2d33952f51ac7f86")
WIKI = ("wikimedia/wikipedia", "b04c8d1ceb2f5cd4588862100d08de323dccfbaa")
DYNA = ("SlayerLab/polish-dynaword", "cc80dd9ae30203a54cf669f402f25754d964cf3c")
FWE = ("HuggingFaceFW/fineweb-edu", "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9")
FMATH = ("HuggingFaceTB/finemath", "e92b25a616738fe95dc186b64dfb19f9c8525594")
GCC = ("codeparrot/github-code-clean", "c48d40f9e70f0196f8236901ee35807f7d6c44c0")
SMOL = ("bigcode/the-stack-smol-xl", "e782ebf35c")
K8S = ("substratusai/the-stack-yaml-k8s", "0ff728d19f")
CPFT = ("bigcode/commitpackft", "fc56fe33c030c6daa414c2b112c932b8eed085e6")
GLAIVE = ("glaiveai/glaive-function-calling-v2", "e7f4b6456019f5d8bcb991ef0dd67d8ff23221ac")
GLAIVE_PL = ("mpieck/glaive-function-calling-v2-pl", "2bccc9aed9")
XLAM = ("lockon/xlam-function-calling-60k", "26d14ebfe1")  # ungated mirror, same commit as Salesforce/ (gated, 403)
APIGEN = ("argilla/apigen-function-calling", "170a8a7e08")
NEMO = ("nvidia/Nemotron-Agentic-v1", "650d590978ca35c8f1ecea2faf136e5fac421b62")
TOUCAN = ("Agent-Ark/Toucan-1.5M", "0df3cf37f2")
SWEGYM = ("SWE-Gym/SWE-Gym", "bb94ed9e39")
SWEGYM_TRAJ = ("SWE-Gym/OpenHands-SFT-Trajectories", "4aaa5a4a4b")
OPENTHOUGHTS = ("open-thoughts/OpenThoughts-114k", "bd093c3994fd54d2390985b66988ddf282a55eb6")
PL_MEDCOT = ("Gregniuki/polish-medical-cot-PES", "bf5d634911")
PL_R1 = ("mag-pl/pl-thinking-r1", "509651828d")
MONITOR = ("PolskiAgentW/monitor-polski-md", "f2fbab9359")
MONITOR_OLD = ("PolskiAgentW/monitor-polski-2000-2011-md", "5404173f42")

# github-code-clean "language" -> byte cap in the code domain (whole fetch, split across GCC_TASKS workers)
GCC_LANG_CAP = {"Python": 170, "JavaScript": 120, "Java": 100, "C": 80, "C++": 90, "C#": 70, "PHP": 70, "HTML": 45,
                "Markdown": 45, "Ruby": 40, "TypeScript": 50, "GO": 45, "Rust": 30, "Shell": 25, "SQL": 18, "CSS": 25,
                "Scala": 10, "Lua": 10, "Perl": 8, "Haskell": 8, "Makefile": 5, "Dockerfile": 3, "PowerShell": 5,
                "CMake": 4, "Batchfile": 2, "TeX": 6, "Julia": 4, "Visual Basic": 2, "Assembly": 2, "FORTRAN": 2}
GCC_FILES = [f"data/train-{i:05d}-of-00880.parquet" for i in range(0, 880, 55)]  # 16 files spread over the set
GCC_TASKS = 4
SMOL_LANGS = {"rust": 25, "typescript": 25, "go": 20, "sql": 15, "shell": 10, "kotlin": 10, "dart": 6,
              "dockerfile": 3, "makefile": 4, "protocol-buffer": 3, "r": 5}  # the-stack-smol-xl has no swift
CPFT_AGENT_LANGS = ["c", "c#", "php", "ruby", "kotlin", "swift", "markdown", "html", "css", "json", "makefile",
                    "dockerfile", "lua", "scala", "perl", "powershell", "xml", "toml", "haskell", "dart"]

LIC = {"fw2": "ODC-BY-1.0 (+CommonCrawl ToU)", "fpdf": "ODC-BY-1.0", "wiki": "CC-BY-SA-3.0 / GFDL",
       "fwe": "ODC-BY-1.0", "fmath": "ODC-BY-1.0", "gcc": "per-file licence in {%s}" % ", ".join(sorted(PERMISSIVE)),
       "cpft": "MIT (dataset); per-commit permissive repo licence"}

# Source table: name -> (domain, kind, repo, revision, files, cap_bytes, licence, extra)
SOURCES = {}


def _src(name, dom, kind, rr, files, cap, lic, **extra):
    SOURCES[name] = dict(domain=dom, kind=kind, repo=rr[0], revision=rr[1], files=files, cap=int(cap * MB),
                         licence=lic, **extra)


# ---- pl (target 1.4 GB after cleaning)
# (000_00001 / 000_00002 were added after the first scan dropped ~12% of pl as bench overlap)
for f, cap in [("000_00000", 275), ("001_00000", 275), ("001_00001", 275), ("000_00001", 120), ("000_00002", 160)]:
    _src(f"fineweb2_pol_{f}", "pl", "parquet", FW2, [f"data/pol_Latn/train/{f}.parquet"], cap, LIC["fw2"], col="text")
_src("wikipedia_pl", "pl", "parquet", WIKI, ["20231101.pl/train-00000-of-00006.parquet", "20231101.pl/train-00003-of-00006.parquet"],
     155, LIC["wiki"], col="text", title=True)
_src("finepdfs_pol", "pl", "parquet", FPDF, ["data/pol_Latn/train/000_00003.parquet"], 155, LIC["fpdf"], col="text")
for sub, cap, lic in [("eurlex", 45, "EU Commission reuse policy (Decision 2011/833/EU), CC-BY-4.0-like"),
                      ("govpl", 40, "CC-BY-SA-4.0"),
                      ("sejm_api", 20, "public domain (official documents, art. 4 Polish copyright act)"),
                      ("sejm_api_2011_2022", 15, "public domain (official documents)"),
                      ("sejm_committee_transcripts", 25, "public domain (official documents)"),
                      ("parliamentary", 25, "public domain (official parliamentary materials)")]:
    _src(f"dynaword_{sub}", "pl", "parquet", DYNA, [f"data/{sub}/{sub}.parquet"], cap, lic, col="text")
_src("monitor_polski", "pl", "parquet", MONITOR, ["data/monitor-polski-md.parquet"], 30, "CC0-1.0", col="markdown")
_src("monitor_polski_2000_2011", "pl", "parquet", MONITOR_OLD, ["data/monitor-polski-2000-2011-md.parquet"], 15, "CC0-1.0",
     col="markdown")
# ---- en (target 1.0 GB)
for f in ["010_00000", "011_00000"]:
    _src(f"fineweb_edu_{f}", "en", "parquet", FWE, [f"sample/100BT/{f}.parquet"], 470, LIC["fwe"], col="text")
_src("wikipedia_en", "en", "parquet", WIKI, ["20231101.en/train-00000-of-00041.parquet", "20231101.en/train-00020-of-00041.parquet"],
     110, LIC["wiki"], col="text", title=True)
# ---- math (target 0.25 GB)
# 00022 added after the scan: FineMath shards share many templated near-duplicate pages with bench shard 00010
for f, cap in [("00020", 135), ("00021", 135), ("00022", 70)]:
    _src(f"finemath4plus_{f}", "math", "parquet", FMATH, [f"finemath-4plus/train-{f}-of-00064.parquet"], cap, LIC["fmath"], col="text")
# ---- code (target 1.0 GB)
for t in range(GCC_TASKS):
    _src(f"github_code_clean_{t}", "code", "gcc", GCC, GCC_FILES[t::GCC_TASKS], sum(GCC_LANG_CAP.values()) / GCC_TASKS,
         LIC["gcc"])
for lang, cap in SMOL_LANGS.items():
    _src(f"stack_smol_xl_{lang}", "code", "smol", SMOL, [f"data/{lang}/data.json"], cap,
         "per-file repo licence in permissive set (the-stack licence metadata)")
_src("stack_yaml_k8s", "code", "k8s", K8S, [f"data/train-0000{i}-of-00005" for i in range(5)], 35,
     "per-file repo licence in permissive set (the-stack licence metadata)")
# JSON files from CommitPackFT rows after the ones the agent diffs use (commitpackft_diff_json stops near row 9.2k;
# toml has only 3.4k rows, all used by the agent diffs)
_src("commitpackft_json_files", "code", "cpft_file", CPFT, ["data/json/data.jsonl"], 30, LIC["cpft"], skip_rows=9500)
# ---- agent (target 0.6 GB, >= 50% Hermes/Qwen rendered)
_src("glaive_v2_hermes", "agent", "glaive", GLAIVE, ["glaive-function-calling-v2.json"], 200, "Apache-2.0", hermes=True)
_src("glaive_v2_pl_hermes", "agent", "glaive_pl", GLAIVE_PL, ["data/train-00000-of-00001.parquet"], 20, "Apache-2.0", hermes=True)
_src("xlam_60k_hermes", "agent", "xlam", XLAM, ["xlam_function_calling_60k.json"], 120, "CC-BY-4.0", hermes=True)
_src("apigen_distilabel_hermes", "agent", "apigen", APIGEN, ["data/train-00000-of-00001.parquet"], 80, "CC-BY-4.0", hermes=True)
_src("nemotron_tool_calling_hermes", "agent", "nemotron", NEMO, ["data/tool_calling.jsonl"], 110, "CC-BY-4.0", hermes=True)
_src("nemotron_interactive_agent_hermes", "agent", "nemotron", NEMO, ["data/interactive_agent.jsonl"], 60, "CC-BY-4.0", hermes=True)
_src("toucan_mcp_hermes", "agent", "toucan", TOUCAN, [f"Kimi-K2/train-{i:05d}-of-00040.parquet" for i in (0, 1, 2, 4, 5, 6)],
     80, "Apache-2.0", hermes=True)
_src("swegym_issue_patch", "agent", "swegym", SWEGYM, ["data/train-00000-of-00001.parquet"], 60, "MIT")
_src("swegym_openhands_sft_traj", "agent", "openhands", SWEGYM_TRAJ, ["data/train.success.oss-00000-of-00001.parquet"], 40, "MIT")
for lang in CPFT_AGENT_LANGS:
    _src(f"commitpackft_diff_{lang}", "agent", "cpft_diff", CPFT, [f"data/{lang}/data.jsonl"], 100 / len(CPFT_AGENT_LANGS), LIC["cpft"])
# Reasoning traces (Main's addendum): OpenThoughts assistant turns, files 00001-00005 (00000 is a measurement set),
# control markers <|begin_of_thought|> etc. removed; plus Polish chain-of-thought sets with permissive licences.
for i in range(1, 6):
    _src(f"openthoughts_114k_{i:05d}", "agent", "openthoughts", OPENTHOUGHTS, [f"data/train-{i:05d}-of-00006.parquet"], 20,
         "Apache-2.0")
_src("pl_medical_cot", "agent", "pl_medcot", PL_MEDCOT, ["QA_cleaned.jsonl"], 25, "CC-BY-4.0")
_src("pl_thinking_r1", "agent", "pl_r1", PL_R1, ["pl-thinking-r1-answers-1.jsonl"], 10, "MIT")

# Literal control tokens of foreign chat formats (Arek's v8 CLEAN_ALL / CLEAN_AGENT). Hermes tags are not matched.
CLEAN_ALL = re.compile(r"<\|[A-Za-z0-9_]+\|>")
CLEAN_AGENT = re.compile(r"<\|[A-Za-z0-9_]+\|>|</?s>|\[/?INST\]|<<SYS>>|<</SYS>>")
LINE_REPEAT = 30                                    # a line seen >= 30 times in a domain keeps only its first 30
LINE_MINLEN = {"pl": 12, "en": 12, "math": 32, "code": 32, "agent": 32}  # stripped length; shorter lines are structure


def bench_forbidden():
    p = BENCH / "manifest.json"
    if not p.exists():
        return set(), set()
    m = json.load(open(p, encoding="utf-8"))["forbidden_for_training"]
    repos = {r.split(" ")[0].lower() for r in m.get("github_repos", []) if "*" not in r}
    hf = {(d["repo"], f) for d in m.get("hf_datasets", []) for f in (d["files"] if isinstance(d["files"], list) else ["*"])}
    return repos, hf


def _fs():
    from huggingface_hub import HfFileSystem
    return HfFileSystem()


def _open(fs, s, path, bs=16 << 20):
    return fs.open(f"datasets/{s['repo']}@{s['revision']}/{path}", "rb", block_size=bs)


# ------------------------------------------------------------------ Hermes / Qwen rendering
QWEN_DEFAULT_SYS = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."
QWEN_TOOLS_HEAD = ("# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
                   "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n")
QWEN_TOOLS_TAIL = ("\n</tools>\n\nFor each function call, return a json object with function name and arguments within "
                   "<tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>")
HERMES2_HEAD = ("You are a function calling AI model. You are provided with function signatures within <tools></tools> XML tags. "
                "You may call one or more functions to assist with the user query. Don't make assumptions about what values to "
                "plug into functions. Here are the available tools: <tools> ")
HERMES2_TAIL = (" </tools> Use the following pydantic model json schema for each tool call you will make: "
                "{\"properties\": {\"name\": {\"title\": \"Name\", \"type\": \"string\"}, \"arguments\": {\"title\": \"Arguments\", "
                "\"type\": \"object\"}}, \"required\": [\"name\", \"arguments\"], \"title\": \"FunctionCall\", \"type\": \"object\"}\n"
                "For each function call return a json object with function name and arguments within <tool_call></tool_call> "
                "XML tags as follows:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-dict>}\n</tool_call>")


def _jdump(o, style):
    if style == "pretty":
        return json.dumps(o, ensure_ascii=False, indent=2)
    if style == "min":
        return json.dumps(o, ensure_ascii=False, separators=(",", ":"))
    return json.dumps(o, ensure_ascii=False)


def _as_tool(t):
    if isinstance(t, dict) and t.get("type") == "function" and "function" in t:
        return t
    return {"type": "function", "function": t}


def _args(a):
    if isinstance(a, str):
        try:
            return json.loads(a)
        except Exception:
            return a
    return a if a is not None else {}


def render_hermes(rng, system, tools, msgs):
    """msgs: [{"role": user|assistant|tool, "content": str, "tool_calls": [{"name","arguments"}], "think": str}]
    Tool schemas: 30% indent=2, 55% one line json.dumps default, 15% minified."""
    r = rng.random()
    style = "pretty" if r < 0.30 else ("line" if r < 0.85 else "min")
    tools = [_as_tool(t) for t in (tools or [])]
    out = []
    if tools:
        v = rng.random()
        if v < 0.6:  # Qwen2.5 / Qwen3 template
            body = "\n".join(_jdump(t, style) for t in tools)
            sysm = (system.strip() or QWEN_DEFAULT_SYS) + "\n\n" + QWEN_TOOLS_HEAD + body + QWEN_TOOLS_TAIL
        elif v < 0.85:  # Hermes-2-Pro template, tools as one JSON list
            sysm = HERMES2_HEAD + _jdump(tools, style) + HERMES2_TAIL
            if system.strip():
                sysm = system.strip() + "\n\n" + sysm
        else:  # bare: system prompt + <tools> block
            body = "\n".join(_jdump(t, style) for t in tools)
            sysm = (system.strip() + "\n\n" if system.strip() else "") + "<tools>\n" + body + "\n</tools>"
        out.append(f"<|im_start|>system\n{sysm}<|im_end|>")
    elif system.strip():
        out.append(f"<|im_start|>system\n{system.strip()}<|im_end|>")
    i = 0
    while i < len(msgs):
        m = msgs[i]
        if m["role"] == "tool":
            parts = []
            while i < len(msgs) and msgs[i]["role"] == "tool":
                c = msgs[i]["content"]
                c = c if isinstance(c, str) else json.dumps(c, ensure_ascii=False)
                parts.append(f"<tool_response>\n{c.strip()}\n</tool_response>")
                i += 1
            out.append("<|im_start|>user\n" + "\n".join(parts) + "<|im_end|>")
            continue
        c = m.get("content") or ""
        c = c if isinstance(c, str) else json.dumps(c, ensure_ascii=False)
        if m["role"] == "assistant":
            segs = []
            if m.get("think"):
                segs.append(f"<think>\n{m['think'].strip()}\n</think>\n")
            if c.strip():
                segs.append(c.strip())
            for tc in m.get("tool_calls") or []:
                segs.append("<tool_call>\n" + json.dumps({"name": tc["name"], "arguments": _args(tc.get("arguments"))},
                                                         ensure_ascii=False) + "\n</tool_call>")
            c = "\n".join(segs)
        out.append(f"<|im_start|>{m['role']}\n{c.strip()}<|im_end|>")
        i += 1
    return "\n".join(out) + "\n"


def _openai_msgs(rng, messages, think_p=0.5):
    """OpenAI-style messages (Nemotron) -> render_hermes msgs; returns (system, msgs)."""
    system, msgs = "", []
    use_think = rng.random() < think_p
    for m in messages:
        role = m.get("role")
        if role == "system":
            system += (m.get("content") or "")
            continue
        if role == "tool":
            msgs.append({"role": "tool", "content": m.get("content") or ""})
            continue
        if role not in ("user", "assistant"):
            continue
        tcs = [{"name": t["function"]["name"], "arguments": t["function"].get("arguments")}
               for t in (m.get("tool_calls") or []) if t.get("function")]
        think = m.get("reasoning_content") if use_think else None
        msgs.append({"role": role, "content": m.get("content") or "", "tool_calls": tcs, "think": think})
    return system, msgs


_GLAIVE_TURN = re.compile(r"(USER|ASSISTANT|FUNCTION RESPONSE):\s?")
_GLAIVE_CALL = re.compile(r"<functioncall>\s*(.*)$", re.S)


def _glaive_functions(sys_txt):
    """Split glaive SYSTEM text into (prompt, [function dicts])."""
    sys_txt = sys_txt.replace("\r\n", "\n")
    sys_txt = re.sub(r"^SYSTEM:\s*", "", sys_txt)
    j = sys_txt.find("{")
    if j < 0:
        return sys_txt.strip(), []
    prompt, rest, funcs = sys_txt[:j], sys_txt[j:], []
    dec = json.JSONDecoder()
    while rest.strip():
        rest = rest.lstrip()
        if not rest.startswith("{"):
            break
        o, k = dec.raw_decode(rest)
        funcs.append(o)
        rest = rest[k:]
    prompt = re.sub(r"\s*[-:]\s*$", ".", prompt.strip()) if prompt.strip() else ""
    return prompt, funcs


def _glaive_call(s):
    s = s.strip()
    m = re.match(r'\{\s*"name"\s*:\s*"([^"]+)"\s*,\s*"arguments"\s*:\s*\'(.*)\'\s*\}\s*$', s, re.S)
    if m:
        return {"name": m.group(1), "arguments": json.loads(m.group(2))}
    o = json.loads(s)
    return {"name": o["name"], "arguments": _args(o.get("arguments"))}


def glaive_to_hermes(rng, system, chat):
    prompt, funcs = _glaive_functions(system)
    chat = CLEAN_AGENT.sub("", chat.replace("\r\n", "\n"))
    parts = _GLAIVE_TURN.split(chat)
    msgs = []
    for role, txt in zip(parts[1::2], parts[2::2]):
        txt = txt.strip()
        if role == "USER":
            msgs.append({"role": "user", "content": txt})
        elif role == "FUNCTION RESPONSE":
            msgs.append({"role": "tool", "content": txt})
        else:
            m = _GLAIVE_CALL.search(txt)
            if m:
                msgs.append({"role": "assistant", "content": txt[:m.start()].strip(), "tool_calls": [_glaive_call(m.group(1))]})
            else:
                msgs.append({"role": "assistant", "content": txt})
    if not msgs:
        return None
    return render_hermes(rng, prompt, funcs, msgs)


_XLAM_TYPE = [("list", "array"), ("dict", "object"), ("str", "string"), ("int", "integer"), ("float", "number"),
              ("bool", "boolean"), ("tuple", "array"), ("set", "array")]


def xlam_tool(t):
    if "function" in t or (t.get("parameters") or {}).get("type") == "object":
        return t  # already a JSON-schema tool
    props, req = {}, []
    for k, v in (t.get("parameters") or {}).items():
        if not isinstance(v, dict):
            continue
        raw = str(v.get("type", "string"))
        typ = next((js for py, js in _XLAM_TYPE if raw.lower().startswith(py)), "string")
        p = {"type": typ}
        if v.get("description"):
            p["description"] = v["description"]
        if "default" in v and v["default"] not in (None, ""):
            p["default"] = v["default"]
        elif "optional" not in raw.lower():
            req.append(k)
        props[k] = p
    params = {"type": "object", "properties": props}
    if req:
        params["required"] = req
    return {"name": t["name"], "description": t.get("description", ""), "parameters": params}


XLAM_SYS = ["", "", "You are a helpful assistant.", "You are a helpful assistant with access to external tools.",
            "You are an expert in composing functions. Use the available tools to answer the user's question."]


def xlam_to_hermes(rng, query, tools, answers):
    tools = [xlam_tool(t) for t in json.loads(tools or "[]")]
    if not tools:
        return None
    try:
        calls = [{"name": a["name"], "arguments": a.get("arguments", {})} for a in json.loads(answers)]
        reply = {"role": "assistant", "content": "", "tool_calls": calls}
    except (ValueError, TypeError, KeyError):  # irrelevance samples answer in plain text
        reply = {"role": "assistant", "content": answers}
    msgs = [{"role": "user", "content": query}, reply]
    return render_hermes(rng, rng.choice(XLAM_SYS), tools, msgs)


_CJK = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af\uff00-\uffef]")


def toucan_to_hermes(rng, messages, banned_repos, metadata):
    if _CJK.search(messages):
        return None, "cjk"
    meta = metadata or ""
    if any(r in meta.lower() for r in banned_repos):
        return None, "bench_repo"
    ms = json.loads(messages)
    tools, system, msgs = [], "", []
    for m in ms:
        role, c = m.get("role"), m.get("content") or ""
        if role == "system":
            if "tool_declare" in c:
                j = c.find("[")
                tools, _ = json.JSONDecoder().raw_decode(c[j:])
            else:
                system += CLEAN_ALL.sub("", c)
        elif role == "user":
            msgs.append({"role": "user", "content": c})
        elif role == "assistant":
            fc = m.get("function_call")
            tcs = [{"name": fc["name"], "arguments": fc.get("arguments")}] if fc else []
            if tcs and msgs and msgs[-1]["role"] == "assistant" and not msgs[-1].get("tool_calls"):
                msgs[-1]["tool_calls"] = tcs  # Kimi writes the text and the call as two assistant messages
            else:
                msgs.append({"role": "assistant", "content": c, "tool_calls": tcs})
        elif role in ("function", "tool"):
            msgs.append({"role": "tool", "content": c})
    if not tools or not msgs:
        return None, "parse"
    return render_hermes(rng, system, tools, msgs), None


# ------------------------------------------------------------------ fetch
def _records(fs, s, stats, banned_repos):
    """Yield document texts for source s."""
    import difflib
    import pyarrow.parquet as pq
    kind = s["kind"]
    rng = random.Random(f"{SEED}-{s['name']}")
    if kind == "parquet":
        for path in s["files"]:
            f = pq.ParquetFile(_open(fs, s, path))
            # random runs of 16 consecutive row groups: spread over the file (not only its first dumps) while
            # keeping reads sequential (FineWeb files have ~3000 row groups of 1000 rows; single random groups
            # waste most of every 16 MB read block)
            runs = [list(range(a, min(a + 16, f.num_row_groups))) for a in range(0, f.num_row_groups, 16)]
            rng.shuffle(runs)
            groups = [g for run in runs for g in run]
            cols = [s["col"]] + (["title"] if s.get("title") else [])
            for g in groups:
                stats.setdefault("row_groups", {}).setdefault(path, []).append(g)
                t = f.read_row_group(g, columns=cols)
                texts = t.column(0).to_pylist()
                titles = t.column(1).to_pylist() if s.get("title") else [None] * len(texts)
                for x, ti in zip(texts, titles):
                    if x:
                        yield f"{ti}\n\n{x}" if ti else x
    elif kind == "gcc":
        caps = {k: v * MB / GCC_TASKS for k, v in GCC_LANG_CAP.items()}
        got = Counter()
        stats["languages"] = got
        for path in s["files"]:
            f = pq.ParquetFile(_open(fs, s, path))
            stats.setdefault("row_groups", {})[path] = []
            for g in range(f.num_row_groups):
                if all(got[k] >= caps[k] for k in caps):
                    return
                stats["row_groups"][path].append(g)
                t = f.read_row_group(g, columns=["code", "language", "license", "repo_name"]).to_pydict()
                for code, lang, lic, repo in zip(t["code"], t["language"], t["license"], t["repo_name"]):
                    if lic not in PERMISSIVE or lang not in caps or got[lang] >= caps[lang] or not code:
                        continue
                    if (repo or "").lower() in banned_repos:
                        stats["bench_repo_skipped"] = stats.get("bench_repo_skipped", 0) + 1
                        continue
                    got[lang] += len(code.encode("utf-8"))
                    yield code
    elif kind in ("smol", "k8s"):
        def rows():
            if kind == "smol":
                with _open(fs, s, s["files"][0], 4 << 20) as fh:
                    for line in fh:
                        yield json.loads(line)
            else:
                for path in s["files"]:
                    path = next(p for p in fs.ls(f"datasets/{s['repo']}@{s['revision']}/data", detail=False)
                                if p.split("/")[-1].startswith(path.split("/")[-1]))
                    path = path.split(f"@{s['revision']}/", 1)[1]
                    f = pq.ParquetFile(_open(fs, s, path))
                    for b in f.iter_batches(batch_size=1000, columns=["content", "max_stars_repo_licenses", "max_stars_repo_name"]):
                        yield from b.to_pylist()
        for r in rows():
            lics = [l.lower() for l in (r.get("max_stars_repo_licenses") or [])]
            if not lics or any(l not in PERMISSIVE for l in lics):
                continue
            if (r.get("max_stars_repo_name") or "").lower() in banned_repos:
                continue
            yield r["content"]
    elif kind in ("cpft_file", "cpft_diff"):
        with _open(fs, s, s["files"][0], 4 << 20) as fh:
            for n, line in enumerate(fh):
                if n < s.get("skip_rows", 0):
                    continue
                r = json.loads(line)
                if any(x.lower() in banned_repos for x in (r.get("repos") or "").split(",")):
                    continue
                if kind == "cpft_file":
                    if r["new_contents"].strip():
                        yield r["new_contents"]
                else:
                    d = "".join(difflib.unified_diff(r["old_contents"].splitlines(True), r["new_contents"].splitlines(True),
                                                     f"a/{r['old_file']}", f"b/{r['new_file']}"))
                    yield f"{r['subject']}\n\n{r['message']}\ndiff --git a/{r['old_file']} b/{r['new_file']}\n{d}"
    elif kind == "glaive":
        with _open(fs, s, s["files"][0]) as fh:
            data = json.load(fh)
        rng.shuffle(data)
        for r in data:
            try:
                d = glaive_to_hermes(rng, r["system"], r["chat"])
            except Exception:
                stats["parse_failed"] = stats.get("parse_failed", 0) + 1
                continue
            if d:
                yield d
    elif kind == "glaive_pl":
        for r in pq.read_table(_open(fs, s, s["files"][0])).to_pylist():
            try:
                d = glaive_to_hermes(rng, r["system"], r["chat"])
            except Exception:
                stats["parse_failed"] = stats.get("parse_failed", 0) + 1
                continue
            if d:
                yield d
    elif kind in ("xlam", "apigen"):
        if kind == "xlam":
            with _open(fs, s, s["files"][0]) as fh:
                data = json.load(fh)
        else:
            data = [r for r in pq.read_table(_open(fs, s, s["files"][0]), columns=["query", "tools", "answers", "origin"]).to_pylist()
                    if r["origin"] != "xLAM"]  # xLAM rows come from xlam_60k_hermes
        for r in data:
            try:
                d = xlam_to_hermes(rng, r["query"], r["tools"], r["answers"])
            except Exception:
                stats["parse_failed"] = stats.get("parse_failed", 0) + 1
                continue
            if d:
                yield d
    elif kind == "nemotron":
        with _open(fs, s, s["files"][0], 8 << 20) as fh:
            for line in fh:
                r = json.loads(line)
                try:
                    system, msgs = _openai_msgs(rng, r["messages"])
                    d = render_hermes(rng, system, r.get("tools") or [], msgs)
                except Exception:
                    stats["parse_failed"] = stats.get("parse_failed", 0) + 1
                    continue
                yield d
    elif kind == "toucan":
        for path in s["files"]:
            f = pq.ParquetFile(_open(fs, s, path))
            for b in f.iter_batches(batch_size=500, columns=["messages", "metadata"]):
                for m, meta in zip(b.column(0).to_pylist(), b.column(1).to_pylist()):
                    try:
                        d, why = toucan_to_hermes(rng, m, banned_repos, meta)
                    except Exception:
                        d, why = None, "parse_failed"
                    if d is None:
                        stats.setdefault("skipped", Counter())[why] += 1
                        continue
                    yield d
    elif kind == "swegym":
        for r in pq.read_table(_open(fs, s, s["files"][0])).to_pylist():
            if r["repo"].lower() in banned_repos:
                continue
            yield f"{r['problem_statement']}\n{r['patch']}\n{r['test_patch']}"
    elif kind == "openhands":
        for r in pq.read_table(_open(fs, s, s["files"][0])).to_pylist():
            yield "\n".join(f"<|im_start|>{m['role']}\n{(m['content'] or '').strip()}<|im_end|>" for m in r["messages"]) + "\n"
    elif kind == "openthoughts":
        f = pq.ParquetFile(_open(fs, s, s["files"][0]))
        groups = list(range(f.num_row_groups))
        rng.shuffle(groups)
        for g in groups:
            stats.setdefault("row_groups", {}).setdefault(s["files"][0], []).append(g)
            for conv in f.read_row_group(g, columns=["conversations"]).column(0).to_pylist():
                for m in conv:
                    if m["from"] == "assistant" and m["value"]:
                        yield re.sub(r"\n{3,}", "\n\n", CLEAN_ALL.sub("", m["value"])).strip() + "\n"
    elif kind in ("pl_medcot", "pl_r1"):
        with _open(fs, s, s["files"][0], 4 << 20) as fh:
            for line in fh:
                r = json.loads(line)
                msgs = r["messages"] if kind == "pl_medcot" else [{"role": "user", "content": r["question"]},
                                                                  {"role": "assistant", "content": r["answer"]}]
                yield "\n".join(f"<|im_start|>{m['role']}\n{(m['content'] or '').strip()}<|im_end|>" for m in msgs) + "\n"
    else:
        raise ValueError(kind)


def fetch_one(name):
    s = dict(SOURCES[name], name=name)
    banned, _ = bench_forbidden()
    fs = _fs()
    out = RAW / s["domain"] / f"{name}.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    stats, got, n, t0 = {}, 0, 0, time.time()
    h = hashlib.sha256()
    with out.open("w", encoding="utf-8", newline="\n") as w:
        for t in _records(fs, s, stats, banned):
            t = unicodedata.normalize("NFC", t.replace("\x00", ""))
            if not t.strip():
                continue
            rec = t + "\x00\n"
            w.write(rec)
            h.update(rec.encode("utf-8"))
            got += len(rec.encode("utf-8"))
            n += 1
            if got >= s["cap"]:
                break
    stats = {k: (dict(v) if isinstance(v, Counter) else v) for k, v in stats.items()}
    info = {"name": name, **{k: v for k, v in s.items() if k != "name"}, "docs": n, "bytes": got, "sha256": h.hexdigest(),
            "seconds": round(time.time() - t0), **stats}
    json.dump(info, open(out.with_suffix(".json"), "w"), indent=1, ensure_ascii=False)
    return name, n, got


def fetch(names=None):
    _, hf = bench_forbidden()
    names = names or list(SOURCES)
    for nm in names:
        s = SOURCES[nm]
        for f in s["files"]:
            assert (s["repo"], f) not in hf and (s["repo"], "*") not in hf, f"forbidden source {s['repo']} {f}"
    todo = [nm for nm in names if not (RAW / SOURCES[nm]["domain"] / f"{nm}.json").exists()]
    # big downloads first so the pool stays busy
    todo.sort(key=lambda nm: -SOURCES[nm]["cap"])
    with ProcessPoolExecutor(int(os.environ.get("JOBS", "14"))) as ex:
        futs = {ex.submit(fetch_one, nm): nm for nm in todo}
        for f in as_completed(futs):
            try:
                nm, n, got = f.result()
                print(f"FETCH {nm} docs={n} bytes={got}", flush=True)
            except Exception as e:
                print(f"FAIL {futs[f]} {type(e).__name__}: {str(e)[:300]}", flush=True)
    print("FETCH-OK", flush=True)


# ------------------------------------------------------------------ clean
def read_docs(path, chunk=64 << 20):
    buf = ""
    with open(path, encoding="utf-8", newline="") as fh:
        while True:
            block = fh.read(chunk)
            if not block:
                break
            buf += block
            parts = buf.split("\x00\n")
            buf = parts.pop()
            yield from parts
    if buf.strip():
        yield buf


def clean_domain(dom):
    import numpy as np
    pat = CLEAN_AGENT if dom == "agent" else CLEAN_ALL
    minlen = LINE_MINLEN[dom]
    srcs = [nm for nm in SOURCES if SOURCES[nm]["domain"] == dom and (RAW / dom / f"{nm}.txt").exists()]
    stage = RAW / f"{dom}.stage1.txt"
    seen, counts = set(), Counter()
    rm = {"control_token_bytes": 0, "duplicate_docs": 0, "duplicate_doc_bytes": 0, "repeated_line_bytes": 0,
          "repeated_lines": 0, "emptied_docs": 0}
    src_idx, raw_bytes = [], 0
    with stage.open("w", encoding="utf-8", newline="\n") as w:
        for si, nm in enumerate(srcs):
            for d in read_docs(RAW / dom / f"{nm}.txt"):
                raw_bytes += len(d.encode("utf-8")) + 2
                d = unicodedata.normalize("NFC", d)
                c = pat.sub("", d)
                if len(c) != len(d):
                    rm["control_token_bytes"] += len(d.encode("utf-8")) - len(c.encode("utf-8"))
                key = hashlib.blake2b(c.encode("utf-8"), digest_size=16).digest()
                if key in seen:
                    rm["duplicate_docs"] += 1
                    rm["duplicate_doc_bytes"] += len(c.encode("utf-8")) + 2
                    continue
                seen.add(key)
                for ln in c.split("\n"):
                    if len(ln.strip()) >= minlen:
                        counts[hash(ln)] += 1
                w.write(c + "\x00\n")
                src_idx.append(si)
    seen = None
    frequent = {k: 0 for k, v in counts.items() if v >= LINE_REPEAT}
    top = []
    counts = None
    out = CORPUS / f"{dom}.txt"
    keep_src, h, tot, ndocs = [], hashlib.sha256(), 0, 0
    per_src = Counter()
    per_src_docs = Counter()
    examples = Counter()
    with out.open("w", encoding="utf-8", newline="\n") as w:
        for i, d in enumerate(read_docs(stage)):
            lines = d.split("\n")
            kept = []
            for ln in lines:
                k = hash(ln) if len(ln.strip()) >= minlen else None
                if k is not None and k in frequent:
                    frequent[k] += 1
                    if frequent[k] > LINE_REPEAT:
                        rm["repeated_lines"] += 1
                        rm["repeated_line_bytes"] += len(ln.encode("utf-8")) + 1
                        if len(examples) < 200000:
                            examples[ln.strip()[:160]] += 1
                        continue
                kept.append(ln)
            d2 = "\n".join(kept)
            if not d2.strip():
                rm["emptied_docs"] += 1
                continue
            rec = (d2 + "\x00\n").encode("utf-8")
            w.write(d2 + "\x00\n")
            h.update(rec)
            tot += len(rec)
            ndocs += 1
            keep_src.append(src_idx[i])
            per_src[srcs[src_idx[i]]] += len(rec)
            per_src_docs[srcs[src_idx[i]]] += 1
    stage.unlink()
    np.save(RAW / f"{dom}.src.npy", np.array(keep_src, dtype=np.uint8))
    rm["top_repeated_lines"] = [[k, v] for k, v in examples.most_common(25)]
    res = {"domain": dom, "sources": srcs, "raw_bytes": raw_bytes, "bytes": tot, "docs": ndocs, "sha256": h.hexdigest(),
           "removed": rm, "frequent_line_kinds": len(frequent),
           "per_source_bytes": dict(per_src), "per_source_docs": dict(per_src_docs)}
    json.dump(res, open(RAW / f"{dom}.clean.json", "w"), indent=1, ensure_ascii=False)
    return dom, tot, rm


def clean():
    with ProcessPoolExecutor(len(DOMAINS)) as ex:
        for dom, tot, rm in ex.map(clean_domain, DOMAINS):
            print(f"CLEAN {dom} bytes={tot} " + json.dumps({k: v for k, v in rm.items() if k != 'top_repeated_lines'}), flush=True)
    write_manifest()


# ------------------------------------------------------------------ scan (word 13-grams, lowercase)
N = 13
BENCH_DOC_FREQ_MAX = 5   # bench 13-grams present in >= 5 bench docs are templates/licence headers, not content
# A corpus doc is dropped when it shares with the bench (template 13-grams excluded) either
#  - at least one RARE 13-gram: one found in <= RARE_MAX corpus docs of the domain (a specific passage), or
#  - at least BULK_MIN distinct 13-grams (~a paragraph; catches mirrored copies of a bench doc even when common).
# Bench 13-grams found in > RARE_MAX corpus docs and shared in smaller amounts are stock phrases ("ustawy z dnia
# 16 października 1992 r. o orderach…", CC/Apache licence sentences, booking/cookie widgets, JSON-schema phrases
# like "the currency to convert from"), the GPT-3 decontamination convention.
RARE_MAX = 10
BULK_MIN = 20
_W = re.compile(r"\w+")
_G = {}


def _ngram_hashes(doc, vocab, table):
    import numpy as np
    ids = [vocab.get(w, -1) for w in _W.findall(doc.lower())]
    n = len(ids) - N + 1
    if n <= 0:
        return np.empty(0, np.uint64)
    a = np.array(ids, dtype=np.int64)
    bad = np.concatenate([[0], np.cumsum(a < 0)])
    ok = (bad[N:] - bad[:-N]) == 0
    if not ok.any():
        return np.empty(0, np.uint64)
    r = table[np.where(a < 0, 0, a)]
    hsh = np.zeros(n, dtype=np.uint64)
    P = np.uint64(0x100000001B3)
    for k in range(N):
        hsh = hsh * P + r[k:k + n]
    return np.unique(hsh[ok])


def _scan_init(vocab, table, keys):
    _G.update(vocab=vocab, table=table, keys=keys)


def _scan_batch(args):
    import numpy as np
    start, docs = args
    hits = []
    keys = _G["keys"]
    for j, d in enumerate(docs):
        hs = _ngram_hashes(d, _G["vocab"], _G["table"])
        if not len(hs):
            continue
        pos = np.searchsorted(keys, hs)
        pos[pos >= len(keys)] = 0
        m = keys[pos] == hs
        if m.any():
            hits.append((start + j, pos[m].astype(np.int64)))
    return hits


def _batches(path, size=2000):
    batch, start, i = [], 0, 0
    for d in read_docs(path):
        batch.append(d)
        i += 1
        if len(batch) >= size:
            yield start, batch
            start, batch = i, []
    if batch:
        yield start, batch


def scan():
    import numpy as np
    from multiprocessing import Pool
    bfiles = sorted((BENCH / "data").glob("*.txt"))
    assert bfiles, "bench/data is empty"
    vocab = {}
    bdocs = []
    for bi, p in enumerate(bfiles):
        for d in read_docs(p):
            ws = _W.findall(d.lower())
            for w in ws:
                if w not in vocab:
                    vocab[w] = len(vocab)
            bdocs.append((bi, d))
    table = np.random.default_rng(SEED).integers(1, 2**63, size=len(vocab), dtype=np.uint64) | np.uint64(1)
    allh, allf, alld = [], [], []
    for di, (bi, d) in enumerate(bdocs):
        hs = _ngram_hashes(d, vocab, table)
        allh.append(hs)
        allf.append(np.full(len(hs), bi, np.int32))
        alld.append(np.full(len(hs), di, np.int64))
    H, F, D = np.concatenate(allh), np.concatenate(allf), np.concatenate(alld)
    o = np.argsort(H, kind="stable")
    H, F, D = H[o], F[o], D[o]
    keys, first = np.unique(H, return_index=True)
    docfreq = np.add.reduceat(np.r_[1, (np.diff(H) != 0) | (np.diff(D) != 0)].astype(np.int64), first)
    fmask = np.zeros(len(keys), np.int64)  # bitmask of bench files per key
    np.bitwise_or.at(fmask, np.searchsorted(keys, H), (np.int64(1) << F.astype(np.int64)))
    boiler = docfreq >= BENCH_DOC_FREQ_MAX
    print(f"SCAN bench files={len(bfiles)} docs={len(bdocs)} 13grams={len(keys)} template_13grams={int(boiler.sum())}", flush=True)
    excluded = {"ngram": N, "tokenization": "lowercase, regex \\w+ words", "bench_files": [p.name for p in bfiles],
                "bench_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in bfiles},
                "ignored_template_13grams": int(boiler.sum()), "bench_doc_freq_max": BENCH_DOC_FREQ_MAX,
                "drop_rule": f"doc shares >= 1 non-template bench 13-gram seen in <= {RARE_MAX} corpus docs of its domain, "
                             f"or >= {BULK_MIN} distinct non-template bench 13-grams",
                "domains": {}}
    for dom in DOMAINS:
        path = CORPUS / f"{dom}.txt"
        cand, kf = [], Counter()
        with Pool(int(os.environ.get("JOBS", "16")), initializer=_scan_init, initargs=(vocab, table, keys)) as pool:
            for hits in pool.imap(_scan_batch, _batches(path), chunksize=1):
                for idx, pos in hits:
                    pos = np.unique(pos[~boiler[pos]])
                    if len(pos):
                        cand.append((idx, pos))
                        kf.update(pos.tolist())
        drop, per_file, why = set(), Counter(), Counter()
        for idx, pos in cand:
            rare = any(kf[p] <= RARE_MAX for p in pos.tolist())
            bulk = len(pos) >= BULK_MIN
            if not (rare or bulk):
                why["kept_stock_phrase_only"] += 1
                continue
            why["rare" if rare else "bulk"] += 1
            drop.add(idx)
            m = int(np.bitwise_or.reduce(fmask[pos]))
            for bi in range(len(bfiles)):
                if m >> bi & 1:
                    per_file[bfiles[bi].name] += 1
        src = np.load(RAW / f"{dom}.src.npy")
        info = json.load(open(RAW / f"{dom}.clean.json"))
        srcs = info["sources"]
        tmp = path.with_suffix(".tmp")
        h, tot, n, per_src, per_src_docs, drop_src, drop_bytes = hashlib.sha256(), 0, 0, Counter(), Counter(), Counter(), 0
        keep = []
        with tmp.open("w", encoding="utf-8", newline="\n") as w:
            for i, d in enumerate(read_docs(path)):
                rec = d + "\x00\n"
                b = len(rec.encode("utf-8"))
                if i in drop:
                    drop_src[srcs[src[i]]] += 1
                    drop_bytes += b
                    continue
                w.write(rec)
                h.update(rec.encode("utf-8"))
                tot += b
                n += 1
                keep.append(src[i])
                per_src[srcs[src[i]]] += b
                per_src_docs[srcs[src[i]]] += 1
        tmp.replace(path)
        np.save(RAW / f"{dom}.src.npy", np.array(keep, dtype=np.uint8))
        info.update(bytes=tot, docs=n, sha256=h.hexdigest(), per_source_bytes=dict(per_src), per_source_docs=dict(per_src_docs),
                    scan={"dropped_docs": len(drop), "dropped_bytes": drop_bytes})
        json.dump(info, open(RAW / f"{dom}.clean.json", "w"), indent=1, ensure_ascii=False)
        excluded["domains"][dom] = {"dropped_docs": len(drop), "dropped_bytes": drop_bytes, "per_bench_file": dict(per_file),
                                    "per_source": dict(drop_src), "reasons": dict(why),
                                    "docs_with_any_overlap": len(cand)}
        print(f"SCAN {dom} dropped={len(drop)} bytes={drop_bytes} " + json.dumps(dict(per_file)), flush=True)
    json.dump(excluded, open(CORPUS / "excluded.json", "w"), indent=1)
    write_manifest()


# ------------------------------------------------------------------ manifest
def write_manifest():
    m = {"format": "UTF-8, NFC, each document terminated by \\x00\\n (\\x00 inside text removed)", "seed": SEED,
         "builder": "code/corpus_build.py",
         "cleaning": {"control_tokens_all": CLEAN_ALL.pattern, "control_tokens_agent": CLEAN_AGENT.pattern,
                      "kept_tags": ["<tool_call>", "</tool_call>", "<tools>", "</tools>", "<tool_response>", "</tool_response>"],
                      "exact_duplicate_docs": "dropped per domain (blake2b of cleaned text)",
                      "repeated_lines": f"line seen >= {LINE_REPEAT} times in a domain keeps its first {LINE_REPEAT} occurrences; "
                                        f"only lines with stripped length >= {LINE_MINLEN} chars are counted",
                      "hermes_render": "Qwen2.5 (60%) / Hermes-2-Pro (25%) / bare <tools> (15%) system templates; tool schemas "
                                       "indent=2 30%, one-line 55%, minified 15%; <|im_start|>/<|im_end|> markers are removed by cleaning"},
         "bench_manifest_sha256": hashlib.sha256((BENCH / "manifest.json").read_bytes()).hexdigest()
         if (BENCH / "manifest.json").exists() else None,
         "domains": {}}
    for dom in DOMAINS:
        p = RAW / f"{dom}.clean.json"
        if not p.exists():
            continue
        info = json.load(open(p))
        srcs = []
        for nm in info["sources"]:
            raw = json.load(open(RAW / dom / f"{nm}.json"))
            srcs.append({"name": nm, "repo": raw["repo"], "revision": raw["revision"], "files": raw["files"],
                         "licence": raw["licence"], "kind": raw["kind"], "hermes": bool(raw.get("hermes")),
                         "fetched_docs": raw["docs"], "fetched_bytes": raw["bytes"], "fetched_sha256": raw["sha256"],
                         "docs": info["per_source_docs"].get(nm, 0), "bytes": info["per_source_bytes"].get(nm, 0),
                         **{k: raw[k] for k in ("row_groups", "languages", "skipped", "parse_failed", "skip_rows",
                                                "bench_repo_skipped", "col") if k in raw}})
        m["domains"][dom] = {"file": f"{dom}.txt", "bytes": info["bytes"], "docs": info["docs"], "sha256": info["sha256"],
                             "raw_bytes": info["raw_bytes"], "removed": info["removed"], "scan": info.get("scan"),
                             "hermes_share_bytes": round(sum(s["bytes"] for s in srcs if s["hermes"]) / max(1, info["bytes"]), 4),
                             "sources": srcs}
    json.dump(m, open(CORPUS / "manifest.json", "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    for step in (["fetch", "clean", "scan"] if sys.argv[1] == "all" else [sys.argv[1]]):
        if step == "fetch" and len(sys.argv) > 2:
            fetch(sys.argv[2:])
        else:
            globals()[step]()
