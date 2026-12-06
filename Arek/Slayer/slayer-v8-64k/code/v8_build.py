"""SlayerTok v8 candidate: same trainer and size as v7 (rustbpe, 65,280 merges + 256 structural), with fixes:
1. pinned corpus with a manifest (repo, revision, file, row groups, sha256 of the extracted text per domain);
2. NFC on all text; o200k-style pre-tokenizer that keeps combining marks with letters (rustbpe default is cl100k);
3. punctuation/symbol runs capped at 16 characters per pre-token (no 128-byte "🚨"x32 tokens);
4. no unnamed "chat" or "eu" sources; code only from permissive licences.

usage: python v8_build.py fetch | train | all
"""
import hashlib, json, os, random, re, sys, time, unicodedata
from pathlib import Path

HERE = Path(__file__).parent
WORK = HERE / "v8_corpus"
NAME = os.environ.get("NAME", "v8")
OUT = HERE / f"{NAME}.json"
CAP = int(os.environ.get("CAP", "16"))          # max punctuation/symbol run per pre-token
NFD_FRAC = float(os.environ.get("NFD_FRAC", "0"))  # share of PL docs also added in NFD form (teaches decomposed diacritics)
WS_CAP = int(os.environ.get("WS_CAP", "0"))     # max whitespace run per pre-token (0 = unbounded, as o200k)
VOCAB = int(os.environ.get("VOCAB", "65536"))  # total incl. the 256 structural tokens
BUDGET = 2.0e9  # bytes of text, like v7's default BUDGET_GB=2
MIX = {"pl": .35, "en": .33, "code": .27, "math": .05}
if os.environ.get("AGENT") == "1":  # add the "agent" domain built by fetch_agent()
    MIX["agent"] = 0.0

# o200k_base pattern with the punctuation run capped at CAP (was "+")
PATTERN = (r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
           r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
           r"|\p{N}{1,3}| ?[^\s\p{L}\p{N}]{1," + str(CAP) + r"}[\r\n/]{0,3}|\s*[\r\n]+"
           + (r"|\s{1,%d}(?!\S)|\s{1,%d}" % (WS_CAP, WS_CAP) if WS_CAP else r"|\s+(?!\S)|\s+"))

# Held-out files used by tokbench.py are excluded on purpose (FineWeb-2 001_00004, FinePDFs 000_00010,
# FineWeb-Edu 013_00000, FineMath 00010, codeparrot-clean-valid).
SOURCES = {
    "pl": [("HuggingFaceFW/fineweb-2", "af9c13333eb981300149d5ca60a8e9d659b276b9", "data/pol_Latn/train/001_00000.parquet", "text", None),
           ("HuggingFaceFW/fineweb-2", "af9c13333eb981300149d5ca60a8e9d659b276b9", "data/pol_Latn/train/001_00001.parquet", "text", None)],
    "en": [("HuggingFaceFW/fineweb-edu", "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9", "sample/100BT/010_00000.parquet", "text", None),
           ("HuggingFaceFW/fineweb-edu", "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9", "sample/100BT/011_00000.parquet", "text", None)],
    "code": [("codeparrot/github-code-clean", "refs%2Fconvert%2Fparquet", f"all-all/partial-train/{i:04d}.parquet", "code",
              ("license", {"mit", "apache-2.0", "bsd-3-clause", "bsd-2-clause", "isc", "cc0-1.0", "unlicense"}))
             for i in range(0, 12)],
    "math": [("HuggingFaceTB/finemath", "main", "finemath-4plus/train-00020-of-00064.parquet", "text", None),
             ("HuggingFaceTB/finemath", "main", "finemath-4plus/train-00021-of-00064.parquet", "text", None)],
}


def fetch():
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem
    fs = HfFileSystem()
    WORK.mkdir(exist_ok=True)
    manifest = {"budget_bytes": BUDGET, "mix": MIX, "normalization": "NFC", "domains": {}}
    for dom, files in SOURCES.items():
        cap = int(BUDGET * MIX[dom])
        out = WORK / f"{dom}.txt"
        h = hashlib.sha256()
        got, used = 0, []
        with out.open("w", encoding="utf-8", newline="\n") as w:
            for repo, rev, path, col, filt in files:
                if got >= cap:
                    break
                try:
                    f = pq.ParquetFile(fs.open(f"datasets/{repo}@{rev}/{path}", "rb", block_size=16 << 20))
                except Exception as e:
                    print("SKIP", dom, path, type(e).__name__, str(e)[:100], flush=True)
                    continue
                cols = [col] + ([filt[0]] if filt else [])
                groups = []
                for g in range(f.num_row_groups):
                    if got >= cap:
                        break
                    for b in f.iter_batches(batch_size=500, row_groups=[g], columns=cols):
                        texts = b.column(0).to_pylist()
                        keep = b.column(1).to_pylist() if filt else [None] * len(texts)
                        for t, lic in zip(texts, keep):
                            if not t or (filt and lic not in filt[1]):
                                continue
                            t = unicodedata.normalize("NFC", t)
                            rec = t + "\x00\n"  # document separator as in v7 corpus files
                            w.write(rec)
                            h.update(rec.encode("utf-8"))
                            got += len(t.encode("utf-8"))
                        if got >= cap:
                            break
                    groups.append(g)
                used.append({"repo": repo, "revision": rev, "file": path, "row_groups": groups,
                             "filter": {"column": filt[0], "allowed": sorted(filt[1])} if filt else None})
                print("FETCH", dom, path, "rg", len(groups), "bytes", got, flush=True)
        manifest["domains"][dom] = {"bytes": got, "cap": cap, "file": out.name, "sha256": h.hexdigest(), "sources": used}
    json.dump(manifest, open(HERE / "v8_manifest.json", "w"), indent=1)
    print("FETCH-OK", flush=True)


# "agent" domain: tool calls, agent trajectories, issue+patch pairs and commit diffs.
# Projektant's held-out bench_agent uses Hermes func-calling/json-mode, ToolACE and CommitPackFT in
# python/javascript/typescript/go/rust/java/c++/shell/sql/yaml: none of those sources/languages are used here.
CPFT_LANGS = ["c", "c#", "php", "ruby", "kotlin", "swift", "markdown", "html", "css", "json", "makefile",
              "dockerfile", "lua", "scala", "perl", "powershell", "xml", "toml", "haskell", "dart"]
AGENT = [  # (name, repo, revision, path, kind, byte cap)
    ("glaive", "glaiveai/glaive-function-calling-v2", "refs%2Fconvert%2Fparquet", "default/train/0000.parquet", "glaive", 160e6),
    # Toucan-1.5M (Kimi-K2 shard 3) was tried in v8f/v8g and dropped: largely Chinese MCP-server names and
    # content, it added ~260 tokens unused on every held-out file.
    ("swegym", "SWE-Gym/SWE-Gym", "bb94ed9e39", "data/train-00000-of-00001.parquet", "swegym", 80e6),
    ("nemotron", "nvidia/Nemotron-Agentic-v1", "650d590978", "data/interactive_agent.jsonl", "nemotron", 60e6),
    ("nemotron-tc", "nvidia/Nemotron-Agentic-v1", "650d590978", "data/tool_calling.jsonl", "nemotron", 80e6),
] + [(f"cpft-{l}", "bigcode/commitpackft", "fc56fe33c0", f"data/{l}/data.jsonl", "cpft", 60e6 / len(CPFT_LANGS))
     for l in CPFT_LANGS]


def _render_messages(msgs):
    import re
    out = []
    for m in msgs:
        c = m.get("content") or ""
        if not isinstance(c, str):
            c = json.dumps(c, ensure_ascii=False)
        c = re.sub(r"<\|[a-z_]+\|>", "\n", c)  # drop foreign chat-template markers (Kimi-K2 etc.)
        out.append(f"{m.get('role', '')}: {c}")
        if m.get("tool_calls"):
            out.append(json.dumps(m["tool_calls"], ensure_ascii=False))
    return "\n".join(out)


def _agent_records(fs, repo, rev, path, kind):
    import difflib
    import pyarrow.parquet as pq
    src = f"datasets/{repo}@{rev}/{path}"
    if path.endswith(".parquet"):
        f = pq.ParquetFile(fs.open(src, "rb", block_size=16 << 20))
        for b in f.iter_batches(batch_size=200):
            for r in b.to_pylist():
                if kind == "glaive":
                    yield f"{r['system']}\n{r['chat']}"
                elif kind == "swegym":
                    yield f"{r['problem_statement']}\n{r['patch']}\n{r['test_patch']}"
    else:
        with fs.open(src, "rb", block_size=4 << 20) as fh:
            for line in fh:
                r = json.loads(line)
                if kind == "nemotron":
                    tools = r.get("tools")
                    yield (f"tools: {json.dumps(tools, ensure_ascii=False)}\n" if tools else "") + _render_messages(r["messages"])
                elif kind == "cpft":
                    d = "".join(difflib.unified_diff(r["old_contents"].splitlines(True), r["new_contents"].splitlines(True),
                                                     f"a/{r['old_file']}", f"b/{r['new_file']}"))
                    yield f"{r['subject']}\n\n{r['message']}\ndiff --git a/{r['old_file']} b/{r['new_file']}\n{d}"


def fetch_agent():
    from huggingface_hub import HfFileSystem
    fs = HfFileSystem()
    out = WORK / "agent.txt"
    h = hashlib.sha256()
    total, used = 0, []
    with out.open("w", encoding="utf-8", newline="\n") as w:
        for name, repo, rev, path, kind, cap in AGENT:
            got, n = 0, 0
            try:
                for t in _agent_records(fs, repo, rev, path, kind):
                    if not t or not t.strip():
                        continue
                    t = unicodedata.normalize("NFC", t.replace("\x00", ""))
                    rec = t + "\x00\n"
                    w.write(rec)
                    h.update(rec.encode("utf-8"))
                    got += len(t.encode("utf-8"))
                    n += 1
                    if got >= cap:
                        break
            except Exception as e:
                print("SKIP", name, type(e).__name__, str(e)[:120], flush=True)
            used.append({"name": name, "repo": repo, "revision": rev, "file": path, "docs": n, "bytes": got})
            total += got
            print("FETCH agent", name, n, got, flush=True)
    m = json.load(open(HERE / "v8_manifest.json"))
    m["domains"]["agent"] = {"bytes": total, "file": out.name, "sha256": h.hexdigest(), "sources": used,
                             "excluded_for_bench_agent": "Hermes func-calling/json-mode, ToolACE, CommitPackFT langs of bench_agent"}
    json.dump(m, open(HERE / "v8_manifest.json", "w"), indent=1)
    print("FETCH-AGENT-OK", total, flush=True)


# Documents overlapping the held-out benches (Projektant's 13-gram scan, skan_13gram_v8_dokumenty.json),
# indexed by position in <domain>.txt counting every separator. Applied when EXCLUDE=1.
EXCLUDE_FILE = HERE / "v8_exclude.json"
EXCLUDE = {}
if os.environ.get("EXCLUDE") == "1":
    for e in json.load(open(EXCLUDE_FILE, encoding="utf-8"))["docs"]:
        EXCLUDE.setdefault(e["file"].removesuffix(".txt"), set()).add(e["doc_index"])


# Literal control-token strings of other chat formats (Glaive appends "<|endoftext|>" as text, 225k times in
# agent.txt). Superword merges absorb them (" for you. <|endoftext"), so CLEAN=1 removes them before training.
# "<s>", "</s>", "[INST]" are only removed from the agent domain: in code/web they can be legitimate HTML/text.
CLEAN = os.environ.get("CLEAN") == "1"
CLEAN_ALL = re.compile(r"<\|[A-Za-z0-9_]+\|>")
CLEAN_AGENT = re.compile(r"<\|[A-Za-z0-9_]+\|>|</?s>|\[/?INST\]|<<SYS>>|<</SYS>>")


def docs(dom):
    """Documents end with "\\x00\\n"; the separator usually follows the text on the same line
    (fetch() appends it without a newline), so split on the line suffix, not on a whole line."""
    skip = EXCLUDE.get(dom, set())
    pat = (CLEAN_AGENT if dom == "agent" else CLEAN_ALL) if CLEAN else None
    buf, idx = [], 0
    with (WORK / f"{dom}.txt").open(encoding="utf-8", newline="\n") as fh:
        for line in fh:
            if line.endswith("\x00\n"):
                buf.append(line[:-2])
                d = "".join(buf)
                buf = []
                if pat is not None:
                    d = pat.sub("", d)
                if d and idx not in skip:
                    yield d
                idx += 1
            else:
                buf.append(line)
    if buf and idx not in skip:
        d = "".join(buf)
        yield pat.sub("", d) if pat is not None else d


def mixed():
    gens = {d: docs(d) for d in MIX}
    done = set()
    step = round(1 / NFD_FRAC) if NFD_FRAC > 0 else 0
    n_pl = 0
    while len(done) < len(gens):
        for d in MIX:
            if d in done:
                continue
            try:
                doc = next(gens[d])
            except StopIteration:
                done.add(d)
                continue
            yield doc
            if d == "pl" and step:
                n_pl += 1
                if n_pl % step == 0:
                    yield unicodedata.normalize("NFD", doc)


def train():
    import rustbpe
    sys.path.insert(0, str(HERE))  # slayertok_run.py (SlayerTok v7, fabryka-experiments) is vendored next to this file
    import slayertok_run as v7  # reuse the bit-exact rustbpe -> HF export and the same 256 structural tokens
    t0 = time.time()
    t = rustbpe.Tokenizer()
    t.train_from_iterator(mixed(), vocab_size=VOCAB - 256, pattern=PATTERN)
    assert t.get_pattern() == PATTERN, "rustbpe did not keep the requested pattern"
    tk = v7.rustbpe_to_hf(t, str(OUT), PATTERN)
    s = "Zażółć gęślą jaźń 🚨🚨🚨 def f(x):\n    return x**2"
    nat = t.encode(s)
    hf = tk.encode(s, add_special_tokens=False).ids
    print("TRAIN-OK", round(time.time() - t0), "s vocab", tk.get_vocab_size(), "native==HF", nat == hf,
          "roundtrip", tk.decode(hf) == s, flush=True)
    m = json.load(open(HERE / "v8_manifest.json"))
    m.update({"name": NAME, "pattern": PATTERN, "punct_cap": CAP, "nfd_augment_share_of_pl_docs": NFD_FRAC,
              "domains_used": list(MIX), "excluded_docs": {k: sorted(v) for k, v in EXCLUDE.items()},
              "clean_foreign_specials": CLEAN, "vocab_total": VOCAB,
              "tokenizer_sha256": hashlib.sha256(OUT.read_bytes()).hexdigest()})
    json.dump(m, open(HERE / f"{NAME}_manifest.json", "w"), indent=1)


if __name__ == "__main__":
    for p in (["fetch", "train"] if sys.argv[1] == "all" else [sys.argv[1]]):
        globals()[p]()
