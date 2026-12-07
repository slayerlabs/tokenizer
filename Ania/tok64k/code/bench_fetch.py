"""Build the held-out bench test sets: bench/data/<name>.txt + bench/manifest.json.

Document format: UTF-8, NFC, every document terminated by "\\x00\\n" (any \\x00 inside text removed).
The manifest is written first with the planned sources (corpus builder reads `forbidden_for_training`),
then each set's docs/bytes/sha256 (or skip reason) is filled in as it is built.

usage: python code/bench_fetch.py [set names...]     (no names = all sets; existing files are rebuilt)
"""
import ast, hashlib, io, json, random, subprocess, sys, tempfile, types, unicodedata, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BENCH = ROOT / "bench"
DATA = BENCH / "data"
RAW = BENCH / "raw"
MANIFEST = BENCH / "manifest.json"

# ---------------------------------------------------------------- pinned sources
FLORES = ("alexei-v-ivanov-amd/flores_plus", "95695a94af481f94f652676dbe572313e0dcfe84")
UD_PDB = ("UniversalDependencies/UD_Polish-PDB", "d5c68e37e7c927028907b5a8b7bbc6e77a0f393c", "pl_pdb-ud-test.conllu")
# Arek's tokbench.py SOURCES, same files, filter (200 < len < 60000), row-group shuffle seed 7, batch 200.
AREK = {
    "pl_fineweb2": ("HuggingFaceFW/fineweb-2", "af9c13333eb981300149d5ca60a8e9d659b276b9", "data/pol_Latn/train/001_00004.parquet", "text", 6000),
    "pl_finepdfs": ("HuggingFaceFW/finepdfs-edu", "9cfabe2127faca99b3d5c4dc6d1fcb397399ebde", "data/pol_Latn/train/000_00010.parquet", "text", 3000),
    "pl_wolne_lektury": ("SlayerLab/polish-dynaword", "cc80dd9ae30203a54cf669f402f25754d964cf3c", "data/wolne_lektury/wolne_lektury.parquet", "text", 1500),
    "pl_dziennik_ustaw": ("SlayerLab/polish-dynaword", "cc80dd9ae30203a54cf669f402f25754d964cf3c", "data/dziennik_ustaw/dziennik_ustaw.parquet", "text", 2000),
    "en_fineweb_edu": ("HuggingFaceFW/fineweb-edu", "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9", "sample/100BT/013_00000.parquet", "text", 4000),
    # Arek used @main; pinned here to the main commit at fetch time
    "math_finemath": ("HuggingFaceTB/finemath", "e92b25a616738fe95dc186b64dfb19f9c8525594", "finemath-4plus/train-00010-of-00064.parquet", "text", 3000),
    # refs/convert/parquet pinned to its commit at fetch time
    "code_python_valid": ("codeparrot/codeparrot-clean-valid", "5b57998a7113db34fe3c7de7d462fc2cfcc356dc", "default/train/0001.parquet", "content", 4000),
}
CODE_FRESH_BUDGET = 250_000  # bytes per language
CODE_FRESH = [  # (lang, repo, commit, licence, created, sparse patterns, keep-file predicate name)
    ("python", "pydantic/pydantic-ai", "db81a3f9b83c15120a202f648125db932f3e8309", "MIT", "2024-06", ["/pydantic_ai_slim/**/*.py"], None),
    ("javascript", "eslint/rewrite", "ce17c2361bc7236f788500ae9c0c21f524d8752a", "Apache-2.0", "2024-04", ["/packages/**/*.js"], None),
    ("typescript", "openai/openai-agents-js", "85b159e2ff358ffc9e994efbeb0b6937ab69e9a3", "MIT", "2025-05", ["/packages/**/*.ts"], None),
    ("rust", "openai/codex", "2984948552791947ad95be4db7bd98a747d73fee", "Apache-2.0", "2025-04", ["/codex-rs/**/*.rs"], None),
    ("go", "microsoft/typescript-go", "89d5d5b2849a0db0957065889ca58536fa6d2e4a", "Apache-2.0", "2024-09", ["/internal/**/*.go"], None),
    ("java", "google/adk-java", "0239ff08a4f8e52500cecd47b91fe905b5444f26", "Apache-2.0", "2025-05", ["/core/**/*.java"], None),
    ("cpp", "google/gemma.cpp", "3ed403e28707c0e3eb5f48b0e487b63a446d8e2e", "Apache-2.0", "2024-02", ["*.cc", "*.h"], None),
    ("csharp", "microsoft/agent-framework", "567e4d458b59b83ac9b19088a43a2853094c6df1", "MIT", "2025-04", ["/dotnet/**/*.cs"], None),
    ("shell", "basecamp/omarchy", "196bf5d06e3062f5b7107e8dfba27ce4a4dba081", "MIT", "2025-06", ["*.sh", "/bin/*"], "shell"),
    # created 2023-07; the SQL (versioned extension scripts) is mostly written 2024-2025
    ("sql", "pgmq/pgmq", "51468f6ba2afeb4a4a9a67e9a532f37b590a0929", "PostgreSQL", "2023-07", ["*.sql"], None),
]
GORILLA = ("ShishirPatil/gorilla", "6ea57973c7a6097fd7c5915698c54c17c5b1b6c8")
BFCL_DIR = "berkeley-function-call-leaderboard/bfcl_eval"
BFCL_SINGLE = ["simple_python", "simple_java", "simple_javascript", "multiple", "parallel", "parallel_multiple",
               "live_simple", "live_multiple", "live_parallel", "live_parallel_multiple"]
BFCL_BUDGET, BFCL_MT_BUDGET = 1_500_000, 400_000
MCP_TOOLS_CAP = 32
MCP_REPOS = {
    "github/github-mcp-server": ("0f01201313c2858dd127010aa04262747054463c", "MIT"),
    "modelcontextprotocol/servers": ("e849e7cd19678b358ec1cd0465a74e122b6443c1", "MIT"),
    "microsoft/playwright-mcp": ("1c3292069e5e04b6f206734eaa64464c6fc10cea", "Apache-2.0"),
}
MCP_SERVERS = [  # (label, repo, command) — published packages built from the repos above, versions pinned
    ("everything", "modelcontextprotocol/servers", ["npx", "-y", "@modelcontextprotocol/server-everything@2.4.1"]),
    ("filesystem", "modelcontextprotocol/servers", ["npx", "-y", "@modelcontextprotocol/server-filesystem@2.4.2", "{tmp}"]),
    ("memory", "modelcontextprotocol/servers", ["npx", "-y", "@modelcontextprotocol/server-memory@2.2.3"]),
    ("sequential-thinking", "modelcontextprotocol/servers", ["npx", "-y", "@modelcontextprotocol/server-sequential-thinking@2.2.1"]),
    ("git", "modelcontextprotocol/servers", ["uvx", "mcp-server-git==2026.12.5", "--repository", "{tmp}"]),
    ("fetch", "modelcontextprotocol/servers", ["uvx", "mcp-server-fetch==2026.12.5"]),
    ("time", "modelcontextprotocol/servers", ["uvx", "mcp-server-time==2026.12.5", "--local-timezone", "Europe/Warsaw"]),
    ("playwright", "microsoft/playwright-mcp", ["npx", "-y", "@playwright/mcp@0.0.86", "--headless"]),
]
HERMES_FC = ("NousResearch/hermes-function-calling-v1", "dae3e1d28cfbcf4b915c04ea1e072030529b4bda")
TOOLACE = ("Team-ACE/ToolACE", "6bda777c88d21e5a204703c1ee45597a8fa4f734")
CPFT = ("bigcode/commitpackft", "fc56fe33c030c6daa414c2b112c932b8eed085e6")
CPFT_LANGS = ["python", "javascript", "typescript", "go", "rust", "java", "c++", "shell", "sql", "yaml"]
AREK_AGENT_PARTS = [  # (part, budget bytes)
    ("hermes:func-calling-singleturn.json", 300_000), ("hermes:func-calling.json", 300_000),
    ("hermes:json-mode-singleturn.json", 150_000), ("hermes:json-mode-agentic.json", 150_000),
    ("toolace", 500_000)] + [(f"cpft:{l}", 60_000) for l in CPFT_LANGS]

SETS = {
    "pl_flores": "pl", "en_flores": "en", "pl_ud_pdb": "pl",
    "pl_fineweb2": "pl", "pl_finepdfs": "pl", "pl_wolne_lektury": "pl", "pl_dziennik_ustaw": "pl",
    "en_fineweb_edu": "en", "math_finemath": "math", "code_python_valid": "code",
    "code_fresh": "code", "agent_hermes": "agent", "agent_mcp": "agent", "agent_arek": "agent",
}


def plan():
    """Static description of every source (written before fetching)."""
    hf = lambda repo, rev, files: {"type": "hf_dataset", "repo": repo, "revision": rev, "files": files}
    gh = lambda repo, rev, files, **kw: {"type": "github", "repo": repo, "revision": rev, "files": files, **kw}
    p = {
        "pl_flores": [hf(*FLORES, ["pol_Latn.parquet"]) | {"note": "ungated mirror of openlanguagedata/flores_plus devtest (official repo gated for this account: 403); 1012 sentences, one doc per source article url"}],
        "en_flores": [hf(*FLORES, ["eng_Latn.parquet"]) | {"note": "same mirror, devtest eng_Latn"}],
        "pl_ud_pdb": [gh(*UD_PDB[:2], [UD_PDB[2]], filter="`# text =` lines, one doc per 50 consecutive sentences (no newdoc ids in file)")],
        "code_fresh": [gh(r, c, pats, language=l, licence=lic, created=cr) for l, r, c, lic, cr, pats, _ in CODE_FRESH],
        "agent_hermes": [gh(*GORILLA, [f"{BFCL_DIR}/data/BFCL_v4_{c}.json" for c in BFCL_SINGLE + ["multi_turn_base"]],
                            render="Hermes/Qwen: tools JSON in <tools>, calls in <tool_call>, multi_turn_base tool results executed with BFCL's own simulated API classes in <tool_response>; chat markers <|im_start|>/<|im_end|> omitted (inserted by id)")],
        "agent_mcp": [gh(r, c, [], licence=lic) for r, (c, lic) in MCP_REPOS.items()],
        "agent_arek": [hf(*HERMES_FC, ["func-calling-singleturn.json", "func-calling.json", "json-mode-singleturn.json", "json-mode-agentic.json"]),
                       hf(*TOOLACE, ["data.json"]),
                       hf(*CPFT, [f"data/{l}/data.jsonl" for l in CPFT_LANGS])],
    }
    for name, (repo, rev, path, col, n) in AREK.items():
        p[name] = [hf(repo, rev, [path]) | {"column": col, "filter": "200 < len(text) < 60000; row groups shuffled with random.Random(7); first N in that order (Arek tokbench.py)", "max_docs": n}]
    return p


def forbidden():
    """Everything the training corpus must not read."""
    return {
        "hf_datasets": [
            {"repo": "openlanguagedata/flores_plus", "files": "all"}, {"repo": FLORES[0], "files": "all"},
            {"repo": "facebook/flores", "files": "all"},
            *({"repo": r, "files": [p]} for r, _, p, _, _ in AREK.values()),
            {"repo": "codeparrot/codeparrot-clean-valid", "files": "all"},
            {"repo": HERMES_FC[0], "files": "all"}, {"repo": TOOLACE[0], "files": "all"},
            {"repo": CPFT[0], "files": [f"data/{l}/data.jsonl" for l in CPFT_LANGS]},
            {"repo": "bigcode/commitpack", "files": [f"data/{l}/*" for l in CPFT_LANGS]},
            {"repo": "gorilla-llm/Berkeley-Function-Calling-Leaderboard", "files": "all"},
        ],
        "github_repos": sorted({UD_PDB[0], GORILLA[0], *(r for _, r, *_ in CODE_FRESH), *MCP_REPOS}) + ["UniversalDependencies/* (all UD treebanks)"],
        "npm_pypi_packages": [" ".join(c[1:3]) if c[0] == "uvx" else c[2] for _, _, c in MCP_SERVERS],
        "text_markers": ["FLORES+ sentences", "BFCL questions"],
    }


def load_manifest():
    if MANIFEST.exists():
        return json.loads(MANIFEST.read_text())
    return {}


def save_manifest(m):
    MANIFEST.write_text(json.dumps(m, ensure_ascii=False, indent=1) + "\n")


def init_manifest():
    m = load_manifest()
    m["format"] = "UTF-8, NFC, each document terminated by \\x00\\n (\\x00 inside text removed)"
    m["forbidden_for_training"] = forbidden()
    p = plan()
    sets = m.setdefault("sets", {})
    for name, dom in SETS.items():
        s = sets.setdefault(name, {})
        s.update({"domain": dom, "file": f"bench/data/{name}.txt", "sources": p[name]})
        s.setdefault("status", "planned")
    save_manifest(m)
    return m


# ---------------------------------------------------------------- writing
def clean(t):
    return unicodedata.normalize("NFC", t.replace("\x00", ""))


def write_set(name, docs, extra=None):
    DATA.mkdir(parents=True, exist_ok=True)
    out = DATA / f"{name}.txt"
    h, nb, n = hashlib.sha256(), 0, 0
    with out.open("w", encoding="utf-8", newline="") as w:
        for d in docs:
            d = clean(d)
            if not d.strip():
                continue
            rec = d + "\x00\n"
            b = rec.encode("utf-8")
            w.write(rec); h.update(b); nb += len(b); n += 1
    m = load_manifest()
    s = m["sets"][name]
    s.update({"status": "ok", "docs": n, "bytes": nb, "sha256": h.hexdigest()})
    s.pop("reason", None)
    if extra:
        s.update(extra)
    save_manifest(m)
    print(f"SET {name} docs={n} bytes={nb}", flush=True)


def skip_set(name, reason):
    m = load_manifest()
    m["sets"][name].update({"status": "skipped", "reason": reason})
    save_manifest(m)
    print(f"SKIP {name}: {reason}", flush=True)


def hf_file(repo, rev, path):
    from huggingface_hub import hf_hub_download
    return hf_hub_download(repo, path, repo_type="dataset", revision=rev)


def git_sparse(repo, commit, patterns, blob_limit="512k"):
    """Shallow, blob-filtered, non-cone sparse checkout of one pinned commit into bench/raw/<owner>__<name>."""
    d = RAW / repo.replace("/", "__")
    run = lambda *a: subprocess.run(["git", "-C", str(d), *a], check=True, capture_output=True, text=True)
    if not (d / ".git").exists():
        d.mkdir(parents=True, exist_ok=True)
        run("init", "-q")
        run("remote", "add", "origin", f"https://github.com/{repo}.git")
    run("sparse-checkout", "set", "--no-cone", *patterns)
    have = subprocess.run(["git", "-C", str(d), "rev-parse", "-q", "--verify", "HEAD"], capture_output=True, text=True).stdout.strip()
    if have != commit:
        run("fetch", "-q", "--depth", "1", f"--filter=blob:limit={blob_limit}", "origin", commit)
        run("-c", "advice.detachedHead=false", "checkout", "-q", commit)
    else:
        run("checkout", "-q", commit)
    return d


# ---------------------------------------------------------------- sets
def build_flores():
    import pyarrow.parquet as pq
    for name, lang in (("pl_flores", "pol_Latn"), ("en_flores", "eng_Latn")):
        t = pq.read_table(hf_file(*FLORES, f"{lang}.parquet")).to_pylist()
        assert len(t) == 1012, f"expected FLORES devtest (1012 rows), got {len(t)}"
        t.sort(key=lambda r: r["id"])
        docs, cur, url = [], [], None
        for r in t:
            if r["url"] != url and cur:
                docs.append(" ".join(cur)); cur = []
            url = r["url"]; cur.append(r["text"])
        docs.append(" ".join(cur))
        write_set(name, docs, {"split": "devtest", "sentences": len(t)})


def build_ud():
    repo, rev, path = UD_PDB
    raw = urllib.request.urlopen(f"https://raw.githubusercontent.com/{repo}/{rev}/{path}").read().decode("utf-8")
    sents = [l[len("# text = "):] for l in raw.splitlines() if l.startswith("# text = ")]
    docs = [" ".join(sents[i:i + 50]) for i in range(0, len(sents), 50)]
    write_set("pl_ud_pdb", docs, {"sentences": len(sents)})


def build_arek(name):
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem
    repo, rev, path, col, n = AREK[name]
    f = pq.ParquetFile(HfFileSystem().open(f"datasets/{repo}@{rev}/{path}", "rb", block_size=16 << 20))
    rg = list(range(f.num_row_groups))
    random.Random(7).shuffle(rg)
    docs = []
    for g in rg:
        for b in f.iter_batches(batch_size=200, row_groups=[g], columns=[col]):
            docs += [t for t in b.column(0).to_pylist() if t and 200 < len(t) < 60000]
            if len(docs) >= n:
                break
        if len(docs) >= n:
            break
    write_set(name, docs[:n])


def _is_shell(p, text):
    first = text.split("\n", 1)[0]
    return p.suffix == ".sh" or (first.startswith("#!") and any(s in first for s in ("bash", "/sh", "zsh", "env sh")))


SKIP_PARTS = {"node_modules", "vendor", "third_party", "testdata", "fixtures", "__snapshots__", "dist", "build"}


def build_code_fresh():
    docs, per = [], []
    for lang, repo, commit, lic, created, pats, pred in CODE_FRESH:
        d = git_sparse(repo, commit, pats)
        files = sorted(p for p in d.rglob("*") if p.is_file() and ".git" not in p.parts)
        random.Random(f"code_fresh:{lang}").shuffle(files)
        got, n = 0, 0
        for p in files:
            rel = p.relative_to(d)
            if SKIP_PARTS & set(rel.parts) or ".min." in p.name or "generated" in p.name.lower():
                continue
            size = p.stat().st_size
            if not 200 <= size <= 100_000:
                continue
            try:
                text = p.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
            if pred == "shell" and not _is_shell(p, text):
                continue
            docs.append(text); got += size; n += 1
            if got >= CODE_FRESH_BUDGET:
                break
        per.append({"language": lang, "repo": repo, "revision": commit, "files": n, "bytes": got})
        print("CODE", lang, repo, n, got, flush=True)
    write_set("code_fresh", docs, {"per_language": per})


# ---- BFCL -> Hermes/Qwen
QWEN_SYS = ("You are a helpful assistant.\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
            "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n{tools}\n</tools>\n\n"
            "For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n"
            "<tool_call>\n{{\"name\": <function-name>, \"arguments\": <args-json-object>}}\n</tool_call>")
TYPE_MAP = {"dict": "object", "float": "number", "tuple": "array", "int": "integer", "bool": "boolean", "str": "string", "list": "array"}


def _schema(x):
    if isinstance(x, dict):
        return {k: (TYPE_MAP.get(v, v) if k == "type" and isinstance(v, str) else _schema(v)) for k, v in x.items()}
    if isinstance(x, list):
        return [_schema(v) for v in x]
    return x


def _tool(fn):
    fn = {k: v for k, v in fn.items() if k != "response"}
    return {"type": "function", "function": _schema(fn)}


def render_chat(turns):
    return "\n".join(f"{role}\n{content}" for role, content in turns)


def _tc(name, args):
    return "<tool_call>\n" + json.dumps({"name": name, "arguments": args}, ensure_ascii=False) + "\n</tool_call>"


def _pick(vals):
    """BFCL possible answers: list of acceptable values, "" = may be omitted."""
    for v in vals:
        if v != "":
            return _pick_nested(v)
    return None


def _pick_nested(v):
    if isinstance(v, dict):
        out = {}
        for k, vs in v.items():
            pv = _pick(vs) if isinstance(vs, list) else vs
            if pv is not None:
                out[k] = pv
        return out
    return v


def _bfcl_backend():
    """Import BFCL's simulated API classes without executing the bfcl_eval package __init__."""
    root = RAW / "gorilla" / "berkeley-function-call-leaderboard"
    for mod, sub in [("bfcl_eval", "bfcl_eval"), ("bfcl_eval.eval_checker", "bfcl_eval/eval_checker"),
                     ("bfcl_eval.eval_checker.multi_turn_eval", "bfcl_eval/eval_checker/multi_turn_eval"),
                     ("bfcl_eval.eval_checker.multi_turn_eval.func_source_code", "bfcl_eval/eval_checker/multi_turn_eval/func_source_code")]:
        if mod not in sys.modules:
            m = types.ModuleType(mod); m.__path__ = [str(root / sub)]; sys.modules[mod] = m
    import importlib
    mapping = {"GorillaFileSystem": "gorilla_file_system", "MathAPI": "math_api", "MessageAPI": "message_api",
               "TwitterAPI": "posting_api", "TicketAPI": "ticket_api", "TradingBot": "trading_bot",
               "TravelAPI": "travel_booking", "VehicleControlAPI": "vehicle_control"}
    docs = {"GorillaFileSystem": "gorilla_file_system.json", "MathAPI": "math_api.json", "MessageAPI": "message_api.json",
            "TwitterAPI": "posting_api.json", "TicketAPI": "ticket_api.json", "TradingBot": "trading_bot.json",
            "TravelAPI": "travel_booking.json", "VehicleControlAPI": "vehicle_control.json"}
    pfx = "bfcl_eval.eval_checker.multi_turn_eval.func_source_code."
    classes = {c: getattr(importlib.import_module(pfx + m), c) for c, m in mapping.items()}
    return classes, docs


def _exec_call(call, methods, fdocs):
    node = ast.parse(call, mode="eval").body
    assert isinstance(node, ast.Call) and isinstance(node.func, ast.Name), call
    name = node.func.id
    args = [ast.literal_eval(a) for a in node.args]
    kw = {k.arg: ast.literal_eval(k.value) for k in node.keywords}
    props = list(fdocs[name]["parameters"].get("properties", {})) if name in fdocs else []
    named = dict(zip(props, args)) | kw
    try:
        r = methods[name](*args, **kw)
        r = r if isinstance(r, str) else (json.dumps(r, ensure_ascii=False) if isinstance(r, dict) else str(r))
    except Exception as e:  # BFCL records the same error string
        r = f"Error during execution: {e}"
    return name, named, r


def build_agent_hermes():
    root = RAW / "gorilla"
    have = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip() if (root / ".git").exists() else ""
    if have != GORILLA[1]:
        if not (root / ".git").exists():
            subprocess.run(["git", "clone", "-q", "--depth", "1", "--filter=blob:none", "--sparse", f"https://github.com/{GORILLA[0]}.git", str(root)], check=True)
        subprocess.run(["git", "-C", str(root), "fetch", "-q", "--depth", "1", "origin", GORILLA[1]], check=True)
        subprocess.run(["git", "-C", str(root), "-c", "advice.detachedHead=false", "checkout", "-q", GORILLA[1]], check=True)
    subprocess.run(["git", "-C", str(root), "sparse-checkout", "set", f"{BFCL_DIR}/data", f"{BFCL_DIR}/eval_checker/multi_turn_eval"], check=True)
    data = root / BFCL_DIR / "data"
    rd = lambda p: [json.loads(l) for l in p.open(encoding="utf-8") if l.strip()]
    entries = []
    for cat in BFCL_SINGLE:
        ans = {a["id"]: a["ground_truth"] for a in rd(data / "possible_answer" / f"BFCL_v4_{cat}.json")}
        for e in rd(data / f"BFCL_v4_{cat}.json"):
            if e["id"] in ans:
                entries.append((cat, e, ans[e["id"]]))
    rng = random.Random(2026)
    rng.shuffle(entries)
    docs, got, per = [], 0, {}
    single_budget = BFCL_BUDGET - BFCL_MT_BUDGET
    for cat, e, gt in entries:
        turns = [("system", QWEN_SYS.format(tools="\n".join(json.dumps(_tool(f), ensure_ascii=False) for f in e["function"])))]
        for msg in e["question"][0]:
            turns.append((msg["role"], msg["content"]))
        turns.append(("assistant", "\n".join(_tc(n, _pick_nested(a)) for c in gt for n, a in c.items())))
        d = render_chat(turns)
        docs.append(d); got += len(d.encode()); per[cat] = per.get(cat, 0) + 1
        if got >= single_budget:
            break
    # multi-turn with executed tool results
    classes, fdoc_files = _bfcl_backend()
    fdocs_all = {c: rd(data / "multi_turn_func_doc" / f) for c, f in fdoc_files.items()}
    ans = {a["id"]: a["ground_truth"] for a in rd(data / "possible_answer" / "BFCL_v4_multi_turn_base.json")}
    mt = rd(data / "BFCL_v4_multi_turn_base.json")
    rng.shuffle(mt)
    mt_got, mt_errors = 0, 0
    for e in mt:
        fns = [f for c in e["involved_classes"] for f in fdocs_all[c]]
        fdocs = {f["name"]: f for f in fns}
        methods = {}
        for c in e["involved_classes"]:
            inst = classes[c]()
            if c != "MathAPI":
                inst._load_scenario(json.loads(json.dumps(e.get("initial_config", {}).get(c, {}))), long_context=False)
            methods.update({n: getattr(inst, n) for n in dir(inst) if not n.startswith("_") and callable(getattr(inst, n))})
        turns = [("system", QWEN_SYS.format(tools="\n".join(json.dumps(_tool(f), ensure_ascii=False) for f in fns)))]
        for q, calls in zip(e["question"], ans[e["id"]]):
            for msg in q:
                turns.append((msg["role"], msg["content"]))
            if not calls:
                continue
            res = [_exec_call(c, methods, fdocs) for c in calls]
            mt_errors += sum(r.startswith("Error during execution") for _, _, r in res)
            turns.append(("assistant", "\n".join(_tc(n, a) for n, a, _ in res)))
            turns.append(("user", "\n".join(f"<tool_response>\n{r}\n</tool_response>" for _, _, r in res)))
        d = render_chat(turns)
        docs.append(d); mt_got += len(d.encode()); per["multi_turn_base"] = per.get("multi_turn_base", 0) + 1
        if mt_got >= BFCL_MT_BUDGET:
            break
    write_set("agent_hermes", docs, {"per_category": per, "multi_turn_tool_errors": mt_errors})


# ---- MCP
def _mcp_tools_list(cmd, timeout=180):
    with tempfile.TemporaryDirectory() as tmp:
        if "{tmp}" in " ".join(cmd):
            subprocess.run(["git", "init", "-q", tmp], check=True)
        cmd = [c.replace("{tmp}", tmp) for c in cmd]
        p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1)
        import threading, queue
        q = queue.Queue()
        threading.Thread(target=lambda: [q.put(l) for l in p.stdout], daemon=True).start()

        def rpc(msg, want=None):
            p.stdin.write(json.dumps(msg) + "\n"); p.stdin.flush()
            while want is not None:
                line = q.get(timeout=timeout)
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if r.get("id") == want:
                    if "error" in r:
                        raise RuntimeError(r["error"])
                    return r
        try:
            init = rpc({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
                "protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "tok64k-bench", "version": "1"}}}, 1)
            rpc({"jsonrpc": "2.0", "method": "notifications/initialized"})
            tools, cursor, i = [], None, 2
            while True:
                r = rpc({"jsonrpc": "2.0", "id": i, "method": "tools/list", "params": {"cursor": cursor} if cursor else {}}, i)
                tools += r["result"]["tools"]; cursor = r["result"].get("nextCursor"); i += 1
                if not cursor:
                    break
            return init["result"].get("serverInfo", {}), tools
        finally:
            p.kill()


EX_STR = [("path", "/home/user/project/README.md"), ("dir", "/home/user/project"), ("url", "https://example.com/docs/getting-started"),
          ("owner", "octocat"), ("repo", "hello-world"), ("branch", "main"), ("query", "tokenizer benchmark"),
          ("time", "2026-12-07T09:30:00"), ("timezone", "Europe/Warsaw"), ("message", "Fix typo in README"),
          ("name", "example"), ("title", "Update docs"), ("body", "Short description of the change."), ("sha", "3f9c2a1"),
          ("selector", "#submit"), ("element", "Submit button"), ("ref", "e12"), ("text", "Hello, world!"), ("key", "Enter")]


def _example(schema, name="", depth=0):
    """Deterministic example value for a JSON schema (synthesized, not observed)."""
    if not isinstance(schema, dict) or depth > 4:
        return "example"
    for k in ("const",):
        if k in schema:
            return schema[k]
    if schema.get("enum"):
        return schema["enum"][0]
    if "default" in schema:
        return schema["default"]
    if schema.get("examples"):
        return schema["examples"][0]
    for k in ("anyOf", "oneOf"):
        if schema.get(k):
            alts = [a for a in schema[k] if a.get("type") != "null"] or schema[k]
            return _example(alts[0], name, depth + 1)
    t = schema.get("type")
    if isinstance(t, list):
        t = next((x for x in t if x != "null"), "string")
    if t == "integer":
        return max(int(schema.get("minimum", 1)), 1)
    if t == "number":
        return 1
    if t == "boolean":
        return True
    if t == "array":
        return [_example(schema.get("items", {}), name, depth + 1)]
    if t == "object" or "properties" in schema:
        return _args(schema, depth + 1)
    low = name.lower()
    return next((v for k, v in EX_STR if k in low), "example")


def _args(schema, depth=0):
    schema = schema or {}
    props = schema.get("properties", {}) or {}
    req = schema.get("required", []) or []
    keys = [k for k in props if k in req] + [k for k in props if k not in req][:1]
    return {k: _example(props[k], k, depth) for k in keys}


def _mcp_docs(label, tools):
    docs = []
    for i in range(0, len(tools), 12):
        chunk = tools[i:i + 12]
        docs.append(json.dumps({"jsonrpc": "2.0", "id": 2, "result": {"tools": chunk}}, ensure_ascii=False, indent=2))
        hermes = [{"type": "function", "function": {"name": t["name"], "description": t.get("description", ""),
                                                    "parameters": t.get("inputSchema", {"type": "object"})}} for t in chunk]
        calls = []
        for j, t in enumerate(chunk):
            a = _args(t.get("inputSchema", {}))
            calls.append(json.dumps({"jsonrpc": "2.0", "id": 10 + j, "method": "tools/call", "params": {"name": t["name"], "arguments": a}}, ensure_ascii=False))
            calls.append(_tc(t["name"], a))
        docs.append(QWEN_SYS.format(tools="\n".join(json.dumps(h, ensure_ascii=False) for h in hermes)) + "\n" + "\n".join(calls))
    return docs


def _cap_tools(label, tools):
    """At most MCP_TOOLS_CAP tools per server (seeded sample, original order) to keep the set ~0.5 MB."""
    if len(tools) <= MCP_TOOLS_CAP:
        return tools
    keep = set(random.Random(f"agent_mcp:{label}").sample(range(len(tools)), MCP_TOOLS_CAP))
    return [t for i, t in enumerate(tools) if i in keep]


def build_agent_mcp():
    docs, per, skipped = [], [], []
    # github-mcp-server: tools/list snapshots committed in the repo
    commit = MCP_REPOS["github/github-mcp-server"][0]
    d = git_sparse("github/github-mcp-server", commit, ["/pkg/github/__toolsnaps__/*"])
    snaps = sorted((d / "pkg/github/__toolsnaps__").glob("*.snap"))
    tools = _cap_tools("github", [json.loads(p.read_text(encoding="utf-8")) for p in snaps])
    docs += _mcp_docs("github", tools)
    per.append({"server": "github", "repo": "github/github-mcp-server", "revision": commit, "source": "pkg/github/__toolsnaps__/*.snap",
                "tools_total": len(snaps), "tools": len(tools)})
    for label, repo, cmd in MCP_SERVERS:
        try:
            info, tools = _mcp_tools_list(cmd)
        except Exception as e:
            skipped.append({"server": label, "command": " ".join(cmd), "reason": f"{type(e).__name__}: {str(e)[:200]}"})
            print("MCP-SKIP", label, e, flush=True)
            continue
        total = len(tools)
        tools = _cap_tools(label, tools)
        docs += _mcp_docs(label, tools)
        per.append({"server": label, "repo": repo, "revision": MCP_REPOS[repo][0], "package": " ".join(cmd[1:3]) if cmd[0] == "uvx" else cmd[2],
                    "serverInfo": info, "tools_total": total, "tools": len(tools), "source": "live tools/list over stdio"})
        print("MCP", label, len(tools), flush=True)
    write_set("agent_mcp", docs, {"servers": per, "skipped_servers": skipped,
                                  "note": "tools/list results are real; tools/call arguments are synthesized deterministically from each inputSchema (enum/default/examples/type)"})


# ---- Arek's agent bench (#56) composition
def _hermes_render(convs):
    return "\n".join(f"{c['from']}: {c['value']}" for c in convs)


def build_agent_arek():
    from huggingface_hub import HfFileSystem
    import difflib
    docs, per, skipped = [], [], []
    for part, budget in AREK_AGENT_PARTS:
        src, _, what = part.partition(":")
        rng = random.Random(f"agent_arek:{part}")
        try:
            if src == "hermes":
                rows = json.load(open(hf_file(*HERMES_FC, what), encoding="utf-8"))
                rng.shuffle(rows)
                texts = (_hermes_render(r["conversations"]) for r in rows)
            elif src == "toolace":
                rows = json.load(open(hf_file(*TOOLACE, "data.json"), encoding="utf-8"))
                rng.shuffle(rows)
                texts = (f"system: {r['system']}\n" + _hermes_render(r["conversations"]) for r in rows)
            else:
                fs = HfFileSystem()
                rows = []
                with fs.open(f"datasets/{CPFT[0]}@{CPFT[1]}/data/{what}/data.jsonl", "rb", block_size=4 << 20) as fh:
                    for line in fh:
                        rows.append(json.loads(line))
                        if len(rows) >= 3000:
                            break
                rng.shuffle(rows)

                def cp(r):
                    d = "".join(difflib.unified_diff(r["old_contents"].splitlines(True), r["new_contents"].splitlines(True),
                                                     f"a/{r['old_file']}", f"b/{r['new_file']}"))
                    return f"{r['subject']}\n\n{r['message']}\ndiff --git a/{r['old_file']} b/{r['new_file']}\n{d}"
                texts = (cp(r) for r in rows)
            got, n = 0, 0
            for t in texts:
                b = len(t.encode())
                if b > 40_000:
                    continue
                docs.append(t); got += b; n += 1
                if got >= budget:
                    break
            per.append({"part": part, "docs": n, "bytes": got})
            print("AREK-AGENT", part, n, got, flush=True)
        except Exception as e:
            skipped.append({"part": part, "reason": f"{type(e).__name__}: {str(e)[:200]}"})
            print("AREK-AGENT-SKIP", part, e, flush=True)
    write_set("agent_arek", docs, {"parts": per, "skipped_parts": skipped,
                                   "note": "rebuild of the #56 composition; rendering `role: content` (Arek's _render_messages style), CPFT as subject+message+unified diff (his cpft format); CPFT sampled from the first 3000 records per language"})


BUILDERS = {"pl_flores": build_flores, "en_flores": build_flores, "pl_ud_pdb": build_ud, "code_fresh": build_code_fresh,
            "agent_hermes": build_agent_hermes, "agent_mcp": build_agent_mcp, "agent_arek": build_agent_arek,
            **{n: (lambda n=n: build_arek(n)) for n in AREK}}


def main(names):
    init_manifest()
    done = set()
    for name in names or list(SETS):
        fn = BUILDERS[name]
        if fn in done:
            continue
        done.add(fn)
        try:
            fn()
        except Exception as e:
            import traceback; traceback.print_exc()
            targets = ["pl_flores", "en_flores"] if fn is build_flores else [name]
            for t in targets:
                skip_set(t, f"{type(e).__name__}: {str(e)[:300]}")


if __name__ == "__main__":
    main(sys.argv[1:])
