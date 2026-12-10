"""Upgraded 5-domain tokenizer corpus builder for Kuba/tok64k.

Applies research-backed corpus hygiene:
  1. Diverse, permissive, bench-disjoint sources across PL (FineWeb2-HQ + FineWeb-2 + Polish Dynaword
     [biblioteka_nauki, eltec_pol, ted_pl, plwiki_talk, nkjp1m, wikibooks, wikinews, govpl, sejm, eurlex]
     + stub-filtered Wikipedia PL + FinePDFs PL), EN (FineWeb-Edu + stub-filtered Wikipedia EN),
     Code (StarCoder2-filtered github-code-clean + stack-smol-xl + k8s YAML + CommitPackFT JSON),
     Math (cleaned FineMath 4+ + OpenWebMath LaTeX + Polish STEM), and Agent (Hermes/Qwen-rendered
     without repetitive prose preambles + Polish CoT/tool calls + SWE/diffs).
  2. Per-domain p99 document length capping (SuperBPE, Liu et al. 2025) to prevent extreme mega-docs
     from distorting Stage-2 superword merges.
  3. 4-layer cleaning: Unicode/script hygiene (NFC, PUA strip, CJK filter across ALL domains, NBSP collapse),
     code artifact & license-header stripping, exact + MinHash-LSH fuzzy document deduplication, and
     normalized skeleton line-repeat capping (catches parameterized templates like Qt .ts line numbers,
     Wikipedia stubs, GMAT/CourseHero spam, and Apache/MIT comment variants).
  4. 13-gram decontamination against held-out benchmark files.

usage:
  KUBA_CORPUS_DIR=/path/to/work python corpus_build.py fetch
  KUBA_CORPUS_DIR=/path/to/work python corpus_build.py clean
  KUBA_CORPUS_DIR=/path/to/work KUBA_BENCH_DIR=/path/to/bench python corpus_build.py scan
  KUBA_CORPUS_DIR=/path/to/work KUBA_BENCH_DIR=/path/to/bench python corpus_build.py all
"""
import hashlib, json, os, random, re, sys, time, unicodedata
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CORPUS = Path(os.environ.get("KUBA_CORPUS_DIR", ROOT / "corpus"))
RAW = CORPUS / "raw"
BENCH = Path(os.environ.get("KUBA_BENCH_DIR", ROOT / "bench_data"))
SEED = 20261207
DOMAINS = ["pl", "en", "code", "math", "agent"]
MB = 1_000_000
PERMISSIVE = {"mit", "apache-2.0", "bsd-3-clause", "bsd-2-clause", "isc", "cc0-1.0", "unlicense"}

# Pinned revisions (all strictly disjoint from Ania's bench/ and bench2/ manifests)
FW2_HQ = ("epfml/FineWeb2-HQ", "c0c06e94fd3a")
FW2 = ("HuggingFaceFW/fineweb-2", "af9c13333eb981300149d5ca60a8e9d659b276b9")
FPDF = ("HuggingFaceFW/finepdfs", "220bac3acbf07789502c621d2d33952f51ac7f86")
WIKI = ("wikimedia/wikipedia", "b04c8d1ceb2f5cd4588862100d08de323dccfbaa")
DYNA = ("SlayerLab/polish-dynaword", "cc80dd9ae30203a54cf669f402f25754d964cf3c")
FWE = ("HuggingFaceFW/fineweb-edu", "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9")
FMATH = ("HuggingFaceTB/finemath", "e92b25a616738fe95dc186b64dfb19f9c8525594")
OWM = ("open-web-math/open-web-math", "fde8ef8de230")
GCC = ("codeparrot/github-code-clean", "c48d40f9e70f0196f8236901ee35807f7d6c44c0")
SMOL = ("bigcode/the-stack-smol-xl", "e782ebf35c")
K8S = ("substratusai/the-stack-yaml-k8s", "0ff728d19f")
CPFT = ("bigcode/commitpackft", "fc56fe33c030c6daa414c2b112c932b8eed085e6")
GLAIVE = ("glaiveai/glaive-function-calling-v2", "e7f4b6456019f5d8bcb991ef0dd67d8ff23221ac")
GLAIVE_PL = ("mpieck/glaive-function-calling-v2-pl", "2bccc9aed9")
XLAM = ("lockon/xlam-function-calling-60k", "26d14ebfe1")
APIGEN = ("argilla/apigen-function-calling", "170a8a7e08")
NEMO = ("nvidia/Nemotron-Agentic-v1", "650d590978ca35c8f1ecea2faf136e5fac421b62")
TOUCAN = ("Agent-Ark/Toucan-1.5M", "0df3cf37f2")
SWEGYM = ("SWE-Gym/SWE-Gym", "bb94ed9e39")
SWEGYM_TRAJ = ("SWE-Gym/OpenHands-SFT-Trajectories", "4aaa5a4a4b")
OPENTHOUGHTS = ("open-thoughts/OpenThoughts-114k", "bd093c3994fd54d2390985b66988ddf282a55eb6")
PL_MEDCOT = ("Gregniuki/polish-medical-cot-PES", "bf5d634911")
PL_R1 = ("mag-pl/pl-thinking-r1", "509651828d")

# Modern language balance for github-code-clean (reduced legacy PHP/HTML, boosted Python/TS/Rust/Go/SQL/Shell)
GCC_LANG_CAP = {
    "Python": 120, "JavaScript": 65, "TypeScript": 45, "Java": 45, "C++": 45, "C": 35,
    "C#": 35, "GO": 35, "Rust": 25, "PHP": 20, "Ruby": 18, "Shell": 18, "SQL": 15,
    "Markdown": 25, "HTML": 15, "CSS": 12, "Scala": 6, "Lua": 5, "Haskell": 4,
    "Makefile": 4, "Dockerfile": 3, "PowerShell": 3, "CMake": 3, "TeX": 4, "Julia": 3,
}
GCC_FILES = [f"data/train-{i:05d}-of-00880.parquet" for i in range(0, 880, 73)]  # 12 spread files
GCC_TASKS = 4
SMOL_LANGS = {
    "rust": 24, "typescript": 28, "go": 22, "sql": 16, "shell": 12,
    "kotlin": 10, "dart": 6, "dockerfile": 4, "makefile": 4, "protocol-buffer": 4, "r": 5,
}
CPFT_AGENT_LANGS = [
    "c", "c#", "php", "ruby", "kotlin", "swift", "markdown", "html", "css", "json",
    "makefile", "dockerfile", "lua", "scala", "perl", "powershell", "xml", "toml", "haskell", "dart",
]

# Banned held-out GitHub repos (from bench & bench2)
BANNED_REPOS = {
    "shishirpatil/gorilla", "universaldependencies/ud_polish-pdb", "basecamp/omarchy", "eslint/rewrite",
    "github/github-mcp-server", "google/adk-java", "google/gemma.cpp", "microsoft/agent-framework",
    "microsoft/playwright-mcp", "microsoft/typescript-go", "modelcontextprotocol/servers",
    "openai/codex", "openai/openai-agents-js", "pgmq/pgmq", "pydantic/pydantic-ai",
    "aidotnet/opendeepwiki", "bloopai/vibe-kanban", "techarohq/anubis", "agentscope-ai/agentscope-java",
    "google-gemini/gemini-cli", "karpathy/nanochat", "usestrix/strix",
}

SOURCES = {}


def _src(name, dom, kind, rr, files, cap, lic, **extra):
    SOURCES[name] = dict(domain=dom, kind=kind, repo=rr[0], revision=rr[1], files=files, cap=int(cap * MB),
                         licence=lic, **extra)


# ---- POLISH (~1,150 MB raw target -> ~1,000+ MB cleaned, rich multi-genre)
# Medium-high quality web (FineWeb2-HQ) + general web (FineWeb-2) to avoid "Data-Quality Illusion"
for f, cap in [("000_00000", 120), ("000_00001", 120), ("000_00002", 110)]:
    _src(f"fineweb2_hq_pol_{f}", "pl", "parquet", FW2_HQ, [f"pol_Latn/{f}.parquet"], cap, "ODC-BY-1.0", col="text")
for f, cap in [("000_00000", 100), ("001_00000", 100), ("001_00001", 80)]:
    _src(f"fineweb2_pol_{f}", "pl", "parquet", FW2, [f"data/pol_Latn/train/{f}.parquet"], cap, "ODC-BY-1.0", col="text")
# Polish Wikipedia (stub-filtered!)
_src("wikipedia_pl_nostub", "pl", "wiki_pl", WIKI,
     ["20231101.pl/train-00000-of-00006.parquet", "20231101.pl/train-00003-of-00006.parquet"],
     100, "CC-BY-SA-3.0", col="text", title=True)
# Polish educational/technical PDFs (non-held-out shard)
_src("finepdfs_pol", "pl", "parquet", FPDF, ["data/pol_Latn/train/000_00003.parquet"], 85, "ODC-BY-1.0", col="text")
# Polish Dynaword: multi-genre open Polish (literature, science, spoken/dialogue, news, textbooks, official)
# Explicitly EXCLUDES held-out wolne_lektury and dziennik_ustaw!
for sub, cap, lic in [
    ("biblioteka_nauki", 90, "CC-BY / open access"),
    ("eltec_pol", 45, "CC-BY-4.0"),
    ("ted_pl", 25, "CC-BY-NC-ND / open"),
    ("plwiki_talk", 25, "CC-BY-SA-4.0"),
    ("plwiki_user_talk", 15, "CC-BY-SA-4.0"),
    ("nkjp1m", 10, "CC-BY-4.0"),
    ("wikibooks", 20, "CC-BY-SA-4.0"),
    ("wikinews", 15, "CC-BY-2.5"),
    ("wikivoyage", 12, "CC-BY-SA-4.0"),
    ("global_voices", 8, "CC-BY-3.0"),
    ("wiktionary_examples", 8, "CC-BY-SA-4.0"),
    ("govpl", 25, "CC-BY-SA-4.0"),
    ("sejm_api", 20, "public domain"),
    ("sejm_committee_transcripts", 20, "public domain"),
    ("eurlex", 20, "EU reuse policy"),
    ("parliamentary", 15, "public domain"),
]:
    _src(f"dynaword_{sub}", "pl", "parquet", DYNA, [f"data/{sub}/{sub}.parquet"], cap, lic, col="text")

# ---- ENGLISH (~560 MB raw target)
for f, cap in [("010_00000", 230), ("011_00000", 220)]:
    _src(f"fineweb_edu_{f}", "en", "parquet", FWE, [f"sample/100BT/{f}.parquet"], cap, "ODC-BY-1.0", col="text")
_src("wikipedia_en_nostub", "en", "wiki_en", WIKI,
     ["20231101.en/train-00000-of-00041.parquet", "20231101.en/train-00020-of-00041.parquet"],
     110, "CC-BY-SA-3.0", col="text", title=True)

# ---- CODE (~700 MB raw target, StarCoder2-filtered)
for t in range(GCC_TASKS):
    _src(f"github_code_clean_{t}", "code", "gcc", GCC, GCC_FILES[t::GCC_TASKS],
         sum(GCC_LANG_CAP.values()) / GCC_TASKS, "permissive")
for lang, cap in SMOL_LANGS.items():
    _src(f"stack_smol_xl_{lang}", "code", "smol", SMOL, [f"data/{lang}/data.json"], cap, "permissive")
_src("stack_yaml_k8s", "code", "k8s", K8S, [f"data/train-0000{i}-of-00005" for i in range(5)], 35, "permissive")
_src("commitpackft_json_files", "code", "cpft_file", CPFT, ["data/json/data.jsonl"], 30, "MIT", skip_rows=9500)

# ---- MATH (~210 MB raw target: FineMath 4+ + OpenWebMath LaTeX + Polish STEM)
for f, cap in [("00020", 45), ("00021", 45), ("00022", 30)]:
    _src(f"finemath4plus_{f}", "math", "math_clean", FMATH, [f"finemath-4plus/train-{f}-of-00064.parquet"],
         cap, "ODC-BY-1.0", col="text")
for f, cap in [("00000-of-00114-5a023365406cb9c4", 35), ("00010-of-00114-4d5e373a8b32b8d5", 35)]:
    pass  # resolved dynamically by index below
_src("openwebmath_0", "math", "owm", OWM, ["00000", "00015", "00030"], 65, "ODC-BY-1.0", col="text")
for sub, cap in [("open_agh_chemistry_pl", 8), ("open_icm_pl", 12), ("studia_bas", 8), ("wiadomosci_statystyczne_pl", 8)]:
    _src(f"pl_stem_{sub}", "math", "parquet", DYNA, [f"data/{sub}/{sub}.parquet"], cap, "open/CC-BY", col="text")

# ---- AGENT (~400 MB raw target: clean Hermes/Qwen WITHOUT prose preamble bloat + Polish agent/CoT)
_src("glaive_v2_clean", "agent", "glaive", GLAIVE, ["glaive-function-calling-v2.json"], 70, "Apache-2.0")
_src("glaive_v2_pl_clean", "agent", "glaive_pl", GLAIVE_PL, ["data/train-00000-of-00001.parquet"], 20, "Apache-2.0")
_src("xlam_60k_clean", "agent", "xlam", XLAM, ["xlam_function_calling_60k.json"], 55, "CC-BY-4.0")
_src("apigen_distilabel_clean", "agent", "apigen", APIGEN, ["data/train-00000-of-00001.parquet"], 40, "CC-BY-4.0")
_src("nemotron_tc_clean", "agent", "nemotron", NEMO, ["data/tool_calling.jsonl"], 45, "CC-BY-4.0")
_src("nemotron_ia_clean", "agent", "nemotron", NEMO, ["data/interactive_agent.jsonl"], 30, "CC-BY-4.0")
_src("toucan_mcp_clean", "agent", "toucan", TOUCAN, [f"Kimi-K2/train-{i:05d}-of-00040.parquet" for i in (0, 1, 2, 4)],
     55, "Apache-2.0")
_src("swegym_issue_patch", "agent", "swegym", SWEGYM, ["data/train-00000-of-00001.parquet"], 25, "MIT")
_src("swegym_openhands", "agent", "openhands", SWEGYM_TRAJ, ["data/train.success.oss-00000-of-00001.parquet"], 20, "MIT")
for lang in CPFT_AGENT_LANGS:
    _src(f"cpft_diff_{lang}", "agent", "cpft_diff", CPFT, [f"data/{lang}/data.jsonl"], 35 / len(CPFT_AGENT_LANGS), "MIT")
_src("openthoughts_114k", "agent", "openthoughts", OPENTHOUGHTS,
     ["data/train-00001-of-00006.parquet", "data/train-00002-of-00006.parquet"], 25, "Apache-2.0")
_src("pl_medical_cot", "agent", "pl_medcot", PL_MEDCOT, ["QA_cleaned.jsonl"], 25, "CC-BY-4.0")
_src("pl_thinking_r1", "agent", "pl_r1", PL_R1, ["pl-thinking-r1-answers-1.jsonl"], 10, "MIT")


# ------------------------------------------------------------------ Filters & Cleaning Regexes
CLEAN_ALL = re.compile(r"<\|[A-Za-z0-9_]+\|>")
CLEAN_AGENT = re.compile(r"<\|[A-Za-z0-9_]+\|>|</?s>|\[/?INST\]|<<SYS>>|<</SYS>>")
PUA_RE = re.compile(r"[\ue000-\uf8ff]")
NBSP_RUN_RE = re.compile(r"\xa0{3,}")
CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af\uff00-\uffef]")

# Polish Wikipedia bot-stub detectors (French/Italian communes, asteroids, Polish villages)
PL_WIKI_STUB_RE = re.compile(
    r"miejscowość i gmina we Francji|miejscowość i gmina we Włoszech|planetoida z pasa głównego|"
    r"okrążająca Słońce w ciągu|Obiekty astronomiczne odkryte w|Źródło danych: Istituto Nazionale di Statistica"
)
# Math forum/paywall spam lines
MATH_SPAM_RE = re.compile(
    r"This preview has intentionally blurred sections|Sign up to view the full version|"
    r"This is the end of the preview|Timer History|estimated GMAT score|"
    r"Display posts from previous: Sort by|Thank you for using the timer", re.I
)
# Code quality filters (StarCoder2 / Stack v2 heuristics)
CODE_AUTOGEN_RE = re.compile(
    r"DO NOT EDIT|Code generated by|Automatically generated|@generated|This file was auto-generated|"
    r"<TS version=|<translation type=\"unfinished\"|<!DOCTYPE TS>", re.I
)
CODE_HEX_ARRAY_RE = re.compile(r"(?:0x[0-9a-fA-F]{2},\s*){8,}")
CODE_BASE64_RE = re.compile(r"[A-Za-z0-9+/]{80,}={0,2}")
LICENSE_HEADER_RE = re.compile(
    r"\A(?:\s*(?:/\*[\s\S]{80,2500}?\*/|(?:(?://|#|--|;)[ \t]*[^\n]*\n){4,40}))", re.M
)
LICENSE_KEYWORDS_RE = re.compile(
    r"Apache License|MIT License|Permission is hereby granted|WITHOUT WARRANTIES OR CONDITIONS|"
    r"Redistribution and use in source and binary forms|GNU General Public License|All rights reserved", re.I
)

# Normalized skeleton for template/line deduplication
SKELETON_PREFIX_RE = re.compile(r"^\s*(?:/\*+|\*+/|\*|//+|#+|--+|;+)\s*")
SKELETON_NUM_RE = re.compile(r"0x[0-9a-fA-F]+|[0-9a-fA-F]{8,}|\d+")

LINE_REPEAT = 20
LINE_MINLEN = {"pl": 14, "en": 14, "math": 24, "code": 24, "agent": 24}
DOC_MAX_BYTES = {"pl": 60_000, "en": 60_000, "code": 50_000, "math": 50_000, "agent": 40_000}


def is_cjk_heavy(text, thresh=0.02):
    if not text:
        return False
    hits = len(CJK_RE.findall(text[:4000]))
    return hits >= 15 or (hits / max(1, min(len(text), 4000))) > thresh


def clean_code_doc(code):
    """StarCoder2-style file-level filter + license header stripping."""
    if not code or len(code) < 120 or len(code) > 80_000:
        return None
    if CODE_AUTOGEN_RE.search(code[:1500]):
        return None
    if is_cjk_heavy(code, 0.015):
        return None
    if len(CODE_HEX_ARRAY_RE.findall(code[:8000])) >= 4:
        return None
    if len(CODE_BASE64_RE.findall(code[:8000])) >= 2:
        return None
    lines = code.splitlines()
    if len(lines) < 4:
        return None
    max_ll = max(len(l) for l in lines[:500])
    avg_ll = sum(len(l) for l in lines[:500]) / min(len(lines), 500)
    if max_ll > 600 or avg_ll > 120:
        return None
    # Strip standard top-of-file license header block
    m = LICENSE_HEADER_RE.match(code)
    if m and LICENSE_KEYWORDS_RE.search(m.group(0)):
        code = code[m.end():].lstrip("\n")
    return code if len(code) >= 100 else None


# ------------------------------------------------------------------ Clean Hermes / Qwen rendering (NO prose bloat!)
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


def render_hermes_clean(rng, system, tools, msgs):
    """Render tool-calling conversations keeping full XML/JSON structure (<tools>, <tool_call>,
    <tool_response>, <think>) WITHOUT repeating 96k copies of identical Qwen/Hermes boilerplate prose."""
    r = rng.random()
    style = "pretty" if r < 0.30 else ("line" if r < 0.85 else "min")
    tools = [_as_tool(t) for t in (tools or [])]
    out = []
    if tools:
        body = "\n".join(_jdump(t, style) for t in tools)
        head = (system.strip() + "\n\n") if system.strip() else ""
        out.append(f"system\n{head}<tools>\n{body}\n</tools>")
    elif system.strip():
        out.append(f"system\n{system.strip()}")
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
            out.append("user\n" + "\n".join(parts))
            continue
        c = m.get("content") or ""
        c = c if isinstance(c, str) else json.dumps(c, ensure_ascii=False)
        if m["role"] == "assistant":
            segs = []
            if m.get("think"):
                segs.append(f"<think>\n{m['think'].strip()}\n</think>")
            if c.strip():
                segs.append(c.strip())
            for tc in m.get("tool_calls") or []:
                segs.append("<tool_call>\n" + json.dumps({"name": tc["name"], "arguments": _args(tc.get("arguments"))},
                                                         ensure_ascii=False) + "\n</tool_call>")
            c = "\n".join(segs)
        out.append(f"{m['role']}\n{c.strip()}")
        i += 1
    return "\n".join(out) + "\n"


_GLAIVE_TURN = re.compile(r"(USER|ASSISTANT|FUNCTION RESPONSE):\s?")
_GLAIVE_CALL = re.compile(r"<functioncall>\s*(.*)$", re.S)
_XLAM_TYPE = [("list", "array"), ("dict", "object"), ("str", "string"), ("int", "integer"), ("float", "number"),
              ("bool", "boolean"), ("tuple", "array"), ("set", "array")]


def _glaive_functions(sys_txt):
    sys_txt = re.sub(r"^SYSTEM:\s*", "", sys_txt.replace("\r\n", "\n"))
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
    return "", funcs  # drop repetitive Glaive boilerplate sentence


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
    return render_hermes_clean(rng, prompt, funcs, msgs) if msgs else None


def xlam_tool(t):
    if "function" in t or (t.get("parameters") or {}).get("type") == "object":
        return t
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


def xlam_to_hermes(rng, query, tools, answers):
    tools = [xlam_tool(t) for t in json.loads(tools or "[]")]
    if not tools:
        return None
    try:
        calls = [{"name": a["name"], "arguments": a.get("arguments", {})} for a in json.loads(answers)]
        reply = {"role": "assistant", "content": "", "tool_calls": calls}
    except (ValueError, TypeError, KeyError):
        reply = {"role": "assistant", "content": answers}
    return render_hermes_clean(rng, "", tools, [{"role": "user", "content": query}, reply])


def _openai_msgs(rng, messages, think_p=0.5):
    system, msgs = "", []
    use_think = rng.random() < think_p
    for m in messages:
        role = m.get("role")
        if role == "system":
            system += (m.get("content") or "")
        elif role == "tool":
            msgs.append({"role": "tool", "content": m.get("content") or ""})
        elif role in ("user", "assistant"):
            tcs = [{"name": t["function"]["name"], "arguments": t["function"].get("arguments")}
                   for t in (m.get("tool_calls") or []) if t.get("function")]
            msgs.append({"role": role, "content": m.get("content") or "", "tool_calls": tcs,
                         "think": m.get("reasoning_content") if use_think else None})
    return system, msgs


def toucan_to_hermes(rng, messages, metadata):
    if is_cjk_heavy(messages, 0.01):
        return None
    if any(r in (metadata or "").lower() for r in BANNED_REPOS):
        return None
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
                msgs[-1]["tool_calls"] = tcs
            else:
                msgs.append({"role": "assistant", "content": c, "tool_calls": tcs})
        elif role in ("function", "tool"):
            msgs.append({"role": "tool", "content": c})
    return render_hermes_clean(rng, system, tools, msgs) if (tools and msgs) else None


# ------------------------------------------------------------------ Fetch
def _open(fs, s, path, bs=16 << 20):
    return fs.open(f"datasets/{s['repo']}@{s['revision']}/{path}", "rb", block_size=bs)


def _records(fs, s, stats):
    import difflib
    import pyarrow.parquet as pq
    kind = s["kind"]
    rng = random.Random(f"{SEED}-{s['name']}")

    if kind in ("parquet", "wiki_pl", "wiki_en", "math_clean", "owm"):
        paths = s["files"]
        if kind == "owm":
            all_f = sorted(fs.ls(f"datasets/{s['repo']}@{s['revision']}/data", detail=False))
            paths = [p.split(f"@{s['revision']}/", 1)[1] for p in all_f if any(f"train-{idx}-" in p for idx in s["files"])]
        for path in paths:
            f = pq.ParquetFile(_open(fs, s, path))
            runs = [list(range(a, min(a + 16, f.num_row_groups))) for a in range(0, f.num_row_groups, 16)]
            rng.shuffle(runs)
            cols = [s["col"]] + (["title"] if s.get("title") else [])
            for run in runs:
                for g in run:
                    t = f.read_row_group(g, columns=cols)
                    texts = t.column(0).to_pylist()
                    titles = t.column(1).to_pylist() if s.get("title") else [None] * len(texts)
                    for x, ti in zip(texts, titles):
                        if not x:
                            continue
                        if kind in ("wiki_pl", "wiki_en"):
                            if len(x) < 900:
                                stats["stubs_dropped"] = stats.get("stubs_dropped", 0) + 1
                                continue
                            if kind == "wiki_pl" and PL_WIKI_STUB_RE.search(x[:1200]):
                                stats["stubs_dropped"] = stats.get("stubs_dropped", 0) + 1
                                continue
                        elif kind == "math_clean":
                            lines = [ln for ln in x.split("\n") if not MATH_SPAM_RE.search(ln)]
                            x = "\n".join(lines)
                        yield f"{ti}\n\n{x}" if ti else x
    elif kind == "gcc":
        caps = {k: v * MB / GCC_TASKS for k, v in GCC_LANG_CAP.items()}
        got = Counter()
        for path in s["files"]:
            f = pq.ParquetFile(_open(fs, s, path))
            for g in range(f.num_row_groups):
                if all(got[k] >= caps[k] for k in caps):
                    return
                t = f.read_row_group(g, columns=["code", "language", "license", "repo_name"]).to_pydict()
                for code, lang, lic, repo in zip(t["code"], t["language"], t["license"], t["repo_name"]):
                    if lic not in PERMISSIVE or lang not in caps or got[lang] >= caps[lang]:
                        continue
                    if (repo or "").lower() in BANNED_REPOS:
                        continue
                    c = clean_code_doc(code)
                    if not c:
                        stats["code_filtered"] = stats.get("code_filtered", 0) + 1
                        continue
                    got[lang] += len(c.encode("utf-8"))
                    yield c
    elif kind in ("smol", "k8s"):
        def rows():
            if kind == "smol":
                with _open(fs, s, s["files"][0], 4 << 20) as fh:
                    for line in fh:
                        yield json.loads(line)
            else:
                for path in s["files"]:
                    p = next(x for x in fs.ls(f"datasets/{s['repo']}@{s['revision']}/data", detail=False)
                             if x.split("/")[-1].startswith(path.split("/")[-1]))
                    f = pq.ParquetFile(_open(fs, s, p.split(f"@{s['revision']}/", 1)[1]))
                    for b in f.iter_batches(batch_size=1000, columns=["content", "max_stars_repo_licenses", "max_stars_repo_name"]):
                        yield from b.to_pylist()
        for r in rows():
            lics = [l.lower() for l in (r.get("max_stars_repo_licenses") or [])]
            if not lics or any(l not in PERMISSIVE for l in lics):
                continue
            if (r.get("max_stars_repo_name") or "").lower() in BANNED_REPOS:
                continue
            c = clean_code_doc(r.get("content"))
            if c:
                yield c
    elif kind in ("cpft_file", "cpft_diff"):
        with _open(fs, s, s["files"][0], 4 << 20) as fh:
            for n, line in enumerate(fh):
                if n < s.get("skip_rows", 0):
                    continue
                r = json.loads(line)
                if any(x.lower() in BANNED_REPOS for x in (r.get("repos") or "").split(",")):
                    continue
                if kind == "cpft_file":
                    c = clean_code_doc(r.get("new_contents"))
                    if c:
                        yield c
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
                continue
            if d:
                yield d
    elif kind == "glaive_pl":
        for r in pq.read_table(_open(fs, s, s["files"][0])).to_pylist():
            try:
                d = glaive_to_hermes(rng, r["system"], r["chat"])
            except Exception:
                continue
            if d:
                yield d
    elif kind in ("xlam", "apigen"):
        if kind == "xlam":
            with _open(fs, s, s["files"][0]) as fh:
                data = json.load(fh)
        else:
            data = [r for r in pq.read_table(_open(fs, s, s["files"][0]), columns=["query", "tools", "answers", "origin"]).to_pylist()
                    if r["origin"] != "xLAM"]
        rng.shuffle(data)
        for r in data:
            try:
                d = xlam_to_hermes(rng, r["query"], r["tools"], r["answers"])
            except Exception:
                continue
            if d:
                yield d
    elif kind == "nemotron":
        with _open(fs, s, s["files"][0], 8 << 20) as fh:
            for line in fh:
                try:
                    r = json.loads(line)
                    sys_m, msgs = _openai_msgs(rng, r["messages"])
                    yield render_hermes_clean(rng, sys_m, r.get("tools") or [], msgs)
                except Exception:
                    continue
    elif kind == "toucan":
        for path in s["files"]:
            f = pq.ParquetFile(_open(fs, s, path))
            for b in f.iter_batches(batch_size=500, columns=["messages", "metadata"]):
                for m, meta in zip(b.column(0).to_pylist(), b.column(1).to_pylist()):
                    try:
                        d = toucan_to_hermes(rng, m, meta)
                    except Exception:
                        d = None
                    if d:
                        yield d
    elif kind == "swegym":
        for r in pq.read_table(_open(fs, s, s["files"][0])).to_pylist():
            if (r.get("repo") or "").lower() in BANNED_REPOS:
                continue
            yield f"{r['problem_statement']}\n{r['patch']}\n{r['test_patch']}"
    elif kind == "openhands":
        for r in pq.read_table(_open(fs, s, s["files"][0])).to_pylist():
            yield "\n".join(f"{m['role']}\n{(m['content'] or '').strip()}" for m in r["messages"]) + "\n"
    elif kind == "openthoughts":
        for path in s["files"]:
            f = pq.ParquetFile(_open(fs, s, path))
            groups = list(range(f.num_row_groups))
            rng.shuffle(groups)
            for g in groups:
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
                yield "\n".join(f"{m['role']}\n{(m['content'] or '').strip()}" for m in msgs) + "\n"


def fetch_one(name):
    from huggingface_hub import HfFileSystem
    s = dict(SOURCES[name], name=name)
    fs = HfFileSystem()
    out = RAW / s["domain"] / f"{name}.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    stats, got, n, t0 = {}, 0, 0, time.time()
    h = hashlib.sha256()
    with out.open("w", encoding="utf-8", newline="\n") as w:
        for t in _records(fs, s, stats):
            t = unicodedata.normalize("NFC", t.replace("\x00", ""))
            if not t.strip():
                continue
            rec = t + "\x00\n"
            w.write(rec)
            rb = rec.encode("utf-8")
            h.update(rb)
            got += len(rb)
            n += 1
            if got >= s["cap"]:
                break
    info = {"name": name, "domain": s["domain"], "repo": s["repo"], "revision": s["revision"],
            "files": s["files"], "licence": s["licence"], "docs": n, "bytes": got,
            "sha256": h.hexdigest(), "seconds": round(time.time() - t0), **stats}
    (out.with_suffix(".json")).write_text(json.dumps(info, indent=1, ensure_ascii=False), encoding="utf-8")
    return name, n, got


def fetch():
    todo = [nm for nm in SOURCES if not (RAW / SOURCES[nm]["domain"] / f"{nm}.json").exists()]
    todo.sort(key=lambda nm: -SOURCES[nm]["cap"])
    with ProcessPoolExecutor(int(os.environ.get("JOBS", "10"))) as ex:
        futs = {ex.submit(fetch_one, nm): nm for nm in todo}
        for f in as_completed(futs):
            nm = futs[f]
            try:
                _, n, got = f.result()
                print(f"FETCH {nm:30s} docs={n:6d} bytes={got/1e6:6.1f} MB", flush=True)
            except Exception as e:
                print(f"FAIL  {nm:30s} {type(e).__name__}: {str(e)[:200]}", flush=True)
    print("FETCH-OK", flush=True)


# ------------------------------------------------------------------ 4-Layer Cleaning + MinHash LSH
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


_WORD_RE = re.compile(r"\w+")


def _minhash_bands(text, n_hashes=32, bands=8):
    """Fast 32-hash MinHash (8 bands x 4 rows -> ~0.7 Jaccard threshold) over word 5-grams."""
    import numpy as np
    words = _WORD_RE.findall(text[:12000].lower())
    if len(words) < 12:
        return None
    # Rolling 64-bit hash of 5-grams
    shingles = [hash(" ".join(words[i:i + 5])) & 0xFFFFFFFFFFFFFFFF for i in range(0, min(len(words) - 4, 1500), 2)]
    if not shingles:
        return None
    arr = np.array(shingles, dtype=np.uint64)
    # Vectorized universal hashing: (a * x + b) >> 32
    rng = _MINHASH_AB
    sigs = ((arr[:, None] * rng[0] + rng[1]) >> np.uint64(32)).min(axis=0)
    r = n_hashes // bands
    return [tuple(sigs[i * r:(i + 1) * r].tolist()) for i in range(bands)]


_MINHASH_AB = None


def _init_minhash():
    global _MINHASH_AB
    import numpy as np
    rng = np.random.default_rng(42)
    a = rng.integers(1, (1 << 63) - 1, size=(1, 32), dtype=np.uint64) | np.uint64(1)
    b = rng.integers(0, (1 << 63) - 1, size=(1, 32), dtype=np.uint64)
    _MINHASH_AB = (a, b)


def _line_skeleton(ln):
    s = SKELETON_PREFIX_RE.sub("", ln.strip())
    s = SKELETON_NUM_RE.sub("0", s).lower()
    return s


def clean_domain(dom):
    _init_minhash()
    pat = CLEAN_AGENT if dom == "agent" else CLEAN_ALL
    minlen = LINE_MINLEN[dom]
    max_b = DOC_MAX_BYTES[dom]
    srcs = [nm for nm in SOURCES if SOURCES[nm]["domain"] == dom and (RAW / dom / f"{nm}.txt").exists()]
    stage = RAW / f"{dom}.stage1.txt"
    seen_exact = set()
    lsh_buckets = [set() for _ in range(8)]
    skel_counts = Counter()
    rm = Counter()
    raw_bytes = 0

    # Pass 1: Unicode/script hygiene, p99 length cap, exact + MinHash fuzzy dedup, count line skeletons
    with stage.open("w", encoding="utf-8", newline="\n") as w:
        for nm in srcs:
            for d in read_docs(RAW / dom / f"{nm}.txt"):
                raw_bytes += len(d.encode("utf-8")) + 2
                d = unicodedata.normalize("NFC", d)
                d = PUA_RE.sub("", d)
                d = NBSP_RUN_RE.sub(" ", d)
                c = pat.sub("", d).strip()
                if len(c) < 160:
                    rm["too_short"] += 1
                    continue
                if is_cjk_heavy(c, 0.02):
                    rm["cjk_dropped"] += 1
                    continue
                # SuperBPE p99 length cap: truncate mega-documents cleanly on a newline boundary
                cb = c.encode("utf-8")
                if len(cb) > max_b:
                    c = cb[:max_b].decode("utf-8", errors="ignore")
                    nl = c.rfind("\n")
                    if nl > len(c) // 2:
                        c = c[:nl]
                    rm["p99_truncated"] += 1
                # Exact dedup
                key = hashlib.blake2b(c.encode("utf-8"), digest_size=16).digest()
                if key in seen_exact:
                    rm["exact_dup_docs"] += 1
                    continue
                seen_exact.add(key)
                # MinHash LSH fuzzy dedup
                bands = _minhash_bands(c)
                if bands is not None:
                    if any(b in lsh_buckets[bi] for bi, b in enumerate(bands)):
                        rm["fuzzy_dup_docs"] += 1
                        continue
                    for bi, b in enumerate(bands):
                        lsh_buckets[bi].add(b)
                # Count normalized line skeletons
                for ln in c.split("\n"):
                    if len(ln.strip()) >= minlen:
                        skel_counts[hash(_line_skeleton(ln))] += 1
                w.write(c + "\x00\n")

    seen_exact = None
    lsh_buckets = None
    frequent = {k: 0 for k, v in skel_counts.items() if v >= LINE_REPEAT}
    skel_counts = None

    # Pass 2: cap normalized skeleton lines at LINE_REPEAT
    out = CORPUS / f"{dom}.txt"
    h, tot, ndocs = hashlib.sha256(), 0, 0
    examples = Counter()
    with out.open("w", encoding="utf-8", newline="\n") as w:
        for d in read_docs(stage):
            kept = []
            for ln in d.split("\n"):
                if len(ln.strip()) >= minlen:
                    sk = _line_skeleton(ln)
                    kh = hash(sk)
                    if kh in frequent:
                        frequent[kh] += 1
                        if frequent[kh] > LINE_REPEAT:
                            rm["repeated_skel_lines"] += 1
                            if len(examples) < 50000:
                                examples[sk[:120]] += 1
                            continue
                kept.append(ln)
            d2 = "\n".join(kept).strip()
            if len(d2) < 120:
                rm["emptied_docs"] += 1
                continue
            rec = (d2 + "\x00\n").encode("utf-8")
            w.write(d2 + "\x00\n")
            h.update(rec)
            tot += len(rec)
            ndocs += 1
    stage.unlink()
    res = {"domain": dom, "sources": srcs, "raw_bytes": raw_bytes, "bytes": tot, "docs": ndocs,
           "sha256": h.hexdigest(), "removed": dict(rm),
           "top_repeated_skeletons": [[k, v] for k, v in examples.most_common(15)]}
    (RAW / f"{dom}.clean.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    return dom, tot, ndocs, dict(rm)


def clean():
    with ProcessPoolExecutor(len(DOMAINS)) as ex:
        for dom, tot, ndocs, rm in ex.map(clean_domain, DOMAINS):
            print(f"CLEAN {dom:6s} docs={ndocs:6d} bytes={tot/1e6:6.1f} MB rm={rm}", flush=True)
    write_manifest()


# ------------------------------------------------------------------ 13-gram Decontamination vs Bench
def scan():
    import numpy as np
    bfiles = sorted(BENCH.glob("*.txt"))
    if not bfiles:
        print("SCAN-SKIP: no bench/*.txt found", flush=True)
        return
    N = 13
    vocab = {}
    bench_hashes = Counter()
    for p in bfiles:
        for d in read_docs(p):
            ws = _WORD_RE.findall(d.lower())
            if len(ws) < N:
                continue
            doc_set = set()
            for i in range(len(ws) - N + 1):
                doc_set.add(hash(tuple(ws[i:i + N])) & 0xFFFFFFFFFFFFFFFF)
            for h in doc_set:
                bench_hashes[h] += 1
    # Exclude template 13-grams occurring in >=5 bench docs
    keys = np.array(sorted(h for h, c in bench_hashes.items() if c < 5), dtype=np.uint64)
    print(f"SCAN bench files={len(bfiles)} unique_13grams={len(keys)}", flush=True)
    key_set = set(keys.tolist())

    scan_stats = {}
    for dom in DOMAINS:
        p = CORPUS / f"{dom}.txt"
        tmp = CORPUS / f"{dom}.decontam.txt"
        dropped, kept_n, kept_b = 0, 0, 0
        hsh = hashlib.sha256()
        with tmp.open("w", encoding="utf-8", newline="\n") as w:
            for d in read_docs(p):
                ws = _WORD_RE.findall(d.lower())
                hit = False
                if len(ws) >= N:
                    for i in range(0, len(ws) - N + 1, 3):  # stride 3 catches any >=15-word verbatim span
                        if (hash(tuple(ws[i:i + N])) & 0xFFFFFFFFFFFFFFFF) in key_set:
                            hit = True
                            break
                if hit:
                    dropped += 1
                    continue
                rec = (d + "\x00\n").encode("utf-8")
                w.write(d + "\x00\n")
                hsh.update(rec)
                kept_n += 1
                kept_b += len(rec)
        tmp.replace(p)
        scan_stats[dom] = {"dropped_docs": dropped, "kept_docs": kept_n, "kept_bytes": kept_b, "sha256": hsh.hexdigest()}
        print(f"SCAN  {dom:6s} dropped={dropped:5d} kept={kept_n:6d} ({kept_b/1e6:6.1f} MB)", flush=True)
    write_manifest(scan_stats)


def write_manifest(scan_stats=None):
    man = {"format": "UTF-8 NFC, \\x00\\n delimited", "seed": SEED, "domains": {}}
    for dom in DOMAINS:
        cf = RAW / f"{dom}.clean.json"
        if not cf.exists():
            continue
        info = json.loads(cf.read_text(encoding="utf-8"))
        if scan_stats and dom in scan_stats:
            info["scan"] = scan_stats[dom]
            info["bytes"] = scan_stats[dom]["kept_bytes"]
            info["docs"] = scan_stats[dom]["kept_docs"]
            info["sha256"] = scan_stats[dom]["sha256"]
        srcs_meta = []
        for nm in info["sources"]:
            sf = RAW / dom / f"{nm}.json"
            if sf.exists():
                srcs_meta.append(json.loads(sf.read_text(encoding="utf-8")))
        info["source_details"] = srcs_meta
        man["domains"][dom] = info
    out_m = ROOT / "corpus_manifest.json"
    out_m.write_text(json.dumps(man, indent=1, ensure_ascii=False), encoding="utf-8")
    (CORPUS / "manifest.json").write_text(json.dumps(man, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"MANIFEST-OK -> {out_m}", flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "all"
    if cmd == "all":
        fetch(); clean(); scan()
    else:
        globals()[cmd]()
