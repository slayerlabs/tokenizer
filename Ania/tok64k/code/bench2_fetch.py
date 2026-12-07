"""Second, unseen test set (bench2/) to check that candidate selection did not overfit bench/data.

Same document format and manifest layout as bench_fetch.py; nothing here may appear in corpus/manifest.json or
bench/manifest.json (checked by disjoint() before fetching, recorded in bench2/manifest.json).

usage: python code/bench2_fetch.py [set names...]
"""
import json, mmap, random, sys
from pathlib import Path

import bench_fetch as bf

ROOT = bf.ROOT
# bench_fetch's writers resolve DATA/MANIFEST at call time: point them at bench2/
bf.DATA = ROOT / "bench2" / "data"
bf.MANIFEST = ROOT / "bench2" / "manifest.json"

FLORES_DEV = ("israel/flores_plus", "1d1f263512cd1486de8ff1836c057f90f9f788ac", "validation.csv")
FW2 = ("HuggingFaceFW/fineweb-2", "af9c13333eb981300149d5ca60a8e9d659b276b9", "data/pol_Latn/train/001_00007.parquet")
FWE = ("HuggingFaceFW/fineweb-edu", "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9", "sample/100BT/013_00005.parquet")
# shards are ordered by page id; the last one holds the newest pages (ids ~5.60M), i.e. mostly created after 2023-11
WIKI_NEW = ("omarkamali/wikipedia-monthly", "155cc6a7906ee0cfa0e4f80ad5dd77630e29720c", "20250702.pl/train-00025-of-00026.parquet")
WIKI_OLD = ("wikimedia/wikipedia", "b04c8d1ceb2f5cd4588862100d08de323dccfbaa", [f"20231101.pl/train-0000{i}-of-00006.parquet" for i in range(6)])
APIGEN_MT = ("Salesforce/APIGen-MT-5k", "abc4a517d67c541f85f6470cbd8fd3186b36830e", "apigen-mt_5k.json")
BUDGET = 2_000_000
CALLS_BUDGET = 300_000
PL_WEB_DOCS = 3000
CODE_B = [  # (lang, repo, commit, licence, created, sparse patterns)
    ("python", "karpathy/nanochat", "92d63d4e8bb4df75c3b71618f31ddde2378b2bcd", "MIT", "2025-10", ["*.py"]),
    ("python", "usestrix/strix", "a5156209d2534d7e330177f55a56d8864ff251ab", "Apache-2.0", "2025-08", ["/strix/**/*.py"]),
    ("typescript", "google-gemini/gemini-cli", "8ba1fdb293b6647f5f66a0a2fe91cb590d16b6f6", "Apache-2.0", "2025-04", ["/packages/**/*.ts"]),
    ("rust", "BloopAI/vibe-kanban", "09576b3e6589abe3ee11d090fc1abd506bc39272", "Apache-2.0", "2025-06", ["*.rs"]),
    ("go", "TecharoHQ/anubis", "c7971de2bd79d4b132bb314165a1ba2301b2b257", "MIT", "2025-03", ["*.go"]),
    ("java", "agentscope-ai/agentscope-java", "d42bc7799b847d313478daa96e667f0eb7f47b72", "Apache-2.0", "2025-09", ["*.java"]),
    ("csharp", "AIDotNet/OpenDeepWiki", "4703a5e55d96c457f6dd270380df39a373147829", "MIT", "2025-04", ["*.cs"]),
]
CODE_B_BUDGET = 250_000
MCP_B = [  # (label, source repo, command)
    ("context7", "upstash/context7", ["npx", "-y", "@upstash/context7-mcp@4.9.6"]),
    ("chrome-devtools", "ChromeDevTools/chrome-devtools-mcp", ["npx", "-y", "chrome-devtools-mcp@1.15.0", "--headless"]),
    ("notion", "makenotion/notion-mcp-server", ["npx", "-y", "@notionhq/notion-mcp-server@2.6.1"]),
    ("brave-search", "brave/brave-search-mcp-server", ["npx", "-y", "@brave/brave-search-mcp-server@2.2.0"]),
    ("aws-documentation", "awslabs/mcp", ["uvx", "awslabs.aws-documentation-mcp-server==1.2.8"]),
]
SETS = {"pl_flores_dev": "pl", "en_flores_dev": "en", "pl_web_b": "pl", "pl_wiki_b": "pl", "en_edu_b": "en",
        "code_b": "code", "agent_b": "agent", "agent_b_calls": "agent", "mcp_b": "agent"}


def plan():
    hf = lambda repo, rev, files, **kw: {"type": "hf_dataset", "repo": repo, "revision": rev, "files": files, **kw}
    gh = lambda repo, rev, files, **kw: {"type": "github", "repo": repo, "revision": rev, "files": files, **kw}
    return {
        "pl_flores_dev": [hf(*FLORES_DEV[:2], [FLORES_DEV[2]], note="ungated mirror of FLORES+ dev split (997 sentences); column pol_Latn, one doc per source URL")],
        "en_flores_dev": [hf(*FLORES_DEV[:2], [FLORES_DEV[2]], note="same, column eng_Latn")],
        "pl_web_b": [hf(*FW2[:2], [FW2[2]], filter=f"200 < len < 60000, row groups shuffled random.Random(2), first {PL_WEB_DOCS} docs")],
        "pl_wiki_b": [hf(*WIKI_NEW[:2], [WIKI_NEW[2]], filter="articles whose page id AND title are absent from wikimedia/wikipedia 20231101.pl (all 6 files); len > 500; row groups shuffled random.Random(3)"),
                      hf(WIKI_OLD[0], WIKI_OLD[1], WIKI_OLD[2], role="exclusion list only (id, title columns)")],
        "en_edu_b": [hf(*FWE[:2], [FWE[2]], filter="200 < len < 60000, row groups shuffled random.Random(4)")],
        "code_b": [gh(r, c, pats, language=l, licence=lic, created=cr) for l, r, c, lic, cr, pats in CODE_B],
        "agent_b": [hf(*APIGEN_MT[:2], [APIGEN_MT[2]], licence="CC-BY-NC-4.0 (measurement only, never training)",
                       render="Hermes/Qwen: system = policy + <tools> block, function_call -> assistant <tool_call>, observation -> user <tool_response>; chat markers omitted")],
        "agent_b_calls": [hf(*APIGEN_MT[:2], [APIGEN_MT[2]], note="only the <tool_call>...</tool_call> segments, one doc per conversation (segments joined by \\n): the agent_b conversations first, then the following ones in the same seeded order up to 300 KB")],
        "mcp_b": [{"type": "npm/pypi", "repo": r, "package": " ".join(c[1:3]) if c[0] == "uvx" else c[2]} for _, r, c in MCP_B],
    }


def disjoint():
    """Every bench2 source must be absent from corpus/manifest.json and bench/manifest.json."""
    corpus = json.loads((ROOT / "corpus" / "manifest.json").read_text())
    bench = json.loads((ROOT / "bench" / "manifest.json").read_text())
    used = set()
    for o in _objects(corpus) + _objects(bench):
        if "repo" in o:
            files = o.get("files") or ([o["file"]] if o.get("file") else ["*"])
            for f in files if isinstance(files, list) else ["*"]:
                used.add((o["repo"], f))
    gh_used = set(bench["forbidden_for_training"]["github_repos"])
    pkgs_used = set(bench["forbidden_for_training"]["npm_pypi_packages"])
    clashes = []
    for name, srcs in plan().items():
        for s in srcs:
            if s.get("role"):
                continue
            if s["type"] == "hf_dataset":
                clashes += [(name, s["repo"], f) for f in s["files"] if (s["repo"], f) in used or (s["repo"], "*") in used]
            elif s["type"] == "github" and s["repo"] in gh_used:
                clashes.append((name, s["repo"], "repo"))
            elif s["type"] == "npm/pypi" and (s["package"] in pkgs_used or s["repo"] in gh_used):
                clashes.append((name, s["package"], "package"))
    return clashes


def _objects(x):
    out = []
    if isinstance(x, dict):
        out.append(x)
        for v in x.values():
            out += _objects(v)
    elif isinstance(x, list):
        for v in x:
            out += _objects(v)
    return out


def init_manifest():
    m = bf.load_manifest()
    m["format"] = "UTF-8, NFC, each document terminated by \\x00\\n (\\x00 inside text removed)"
    m["purpose"] = "unseen second test set: candidate selection was tuned on bench/; nothing here is in corpus/ or bench/"
    clashes = disjoint()
    m["disjoint_check"] = {"against": ["corpus/manifest.json", "bench/manifest.json"], "clashes": clashes}
    srcs = [s for v in plan().values() for s in v if not s.get("role")]
    m["forbidden_for_training"] = {
        "hf_datasets": list({(s["repo"], tuple(s["files"])): {"repo": s["repo"], "files": s["files"]}
                             for s in srcs if s["type"] == "hf_dataset"}.values()),
        "github_repos": sorted({s["repo"] for s in srcs if s["type"] == "github"}),
        "npm_pypi_packages": sorted({s["package"] for s in srcs if s["type"] == "npm/pypi"}),
        "note": "pl_wiki_b: pages of omarkamali/wikipedia-monthly 20250702.pl shard 25 (new since 2023-11); any newer pl Wikipedia dump also contains them",
    }
    assert not clashes, f"bench2 source overlaps corpus/bench: {clashes}"
    sets = m.setdefault("sets", {})
    for name, dom in SETS.items():
        s = sets.setdefault(name, {})
        s.update({"domain": dom, "file": f"bench2/data/{name}.txt", "sources": plan()[name]})
        s.setdefault("status", "planned")
    bf.save_manifest(m)


# ---------------------------------------------------------------- sets
def build_flores_dev():
    import pyarrow.csv as pc
    t = pc.read_csv(bf.hf_file(*FLORES_DEV)).select(["id", "URL", "pol_Latn", "eng_Latn"]).to_pylist()
    assert len(t) == 997, f"expected FLORES+ dev (997 rows), got {len(t)}"
    t.sort(key=lambda r: r["id"])
    for name, col in (("pl_flores_dev", "pol_Latn"), ("en_flores_dev", "eng_Latn")):
        docs, cur, url = [], [], None
        for r in t:
            if r["URL"] != url and cur:
                docs.append(" ".join(cur)); cur = []
            url = r["URL"]; cur.append(r[col])
        docs.append(" ".join(cur))
        bf.write_set(name, docs, {"split": "dev", "sentences": len(t)})


def _parquet_docs(repo, rev, path, col, seed, keep, stop):
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem
    f = pq.ParquetFile(HfFileSystem().open(f"datasets/{repo}@{rev}/{path}", "rb", block_size=16 << 20))
    rg = list(range(f.num_row_groups))
    random.Random(seed).shuffle(rg)
    docs, got = [], 0
    for g in rg:
        for b in f.iter_batches(batch_size=200, row_groups=[g], columns=col if isinstance(col, list) else [col]):
            for row in b.to_pylist():
                t = keep(row)
                if t:
                    docs.append(t); got += len(t.encode())
                    if stop(len(docs), got):
                        return docs
    return docs


def build_pl_web_b():
    docs = _parquet_docs(*FW2, "text", 2, lambda r: r["text"] if r["text"] and 200 < len(r["text"]) < 60000 else None,
                         lambda n, b: n >= PL_WEB_DOCS)
    bf.write_set("pl_web_b", docs)


def build_en_edu_b():
    docs = _parquet_docs(*FWE, "text", 4, lambda r: r["text"] if r["text"] and 200 < len(r["text"]) < 60000 else None,
                         lambda n, b: b >= BUDGET)
    bf.write_set("en_edu_b", docs)


def build_pl_wiki_b():
    """New articles only: page id and title absent from the 2023-11-01 dump (whole files downloaded: ranged column
    reads over HfFileSystem were far slower than fetching the ~2 GB)."""
    import pyarrow.parquet as pq
    old_ids, old_titles = set(), set()
    for p in WIKI_OLD[2]:
        t = pq.read_table(bf.hf_file(WIKI_OLD[0], WIKI_OLD[1], p), columns=["id", "title"])
        old_ids.update(t.column("id").to_pylist()); old_titles.update(t.column("title").to_pylist())
    f = pq.ParquetFile(bf.hf_file(*WIKI_NEW))
    rg = list(range(f.num_row_groups))
    random.Random(3).shuffle(rg)
    docs, got, seen = [], 0, 0
    for g in rg:
        for r in f.read_row_group(g, columns=["id", "title", "text"]).to_pylist():
            seen += 1
            t = r["text"]
            if t and len(t) > 500 and r["id"] not in old_ids and r["title"] not in old_titles:
                docs.append(t); got += len(t.encode())
        if got >= BUDGET:
            break
    bf.write_set("pl_wiki_b", docs, {"excluded_2023_pages": len(old_ids), "articles_scanned": seen})


def build_code_b():
    docs, per = [], []
    for lang, repo, commit, lic, created, pats in CODE_B:
        d = bf.git_sparse(repo, commit, pats)
        files = sorted(p for p in d.rglob("*") if p.is_file() and ".git" not in p.parts)
        random.Random(f"code_b:{repo}").shuffle(files)
        got, n = 0, 0
        for p in files:
            rel = p.relative_to(d)
            if bf.SKIP_PARTS & set(rel.parts) or ".min." in p.name or "generated" in p.name.lower():
                continue
            size = p.stat().st_size
            if not 200 <= size <= 100_000:
                continue
            try:
                text = p.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
            docs.append(text); got += size; n += 1
            if got >= CODE_B_BUDGET:
                break
        per.append({"language": lang, "repo": repo, "revision": commit, "files": n, "bytes": got})
        print("CODE_B", lang, repo, n, got, flush=True)
    bf.write_set("code_b", docs, {"per_repo": per})


def build_agent_b():
    rows = json.load(open(bf.hf_file(*APIGEN_MT), encoding="utf-8"))
    random.Random(5).shuffle(rows)
    docs, calls, got, got_calls = [], [], 0, 0
    for r in rows:
        tools = json.loads(r["tools"]) if isinstance(r["tools"], str) else r["tools"]
        system = r.get("system", "").rstrip() + "\n\n" + bf.QWEN_SYS.format(
            tools="\n".join(json.dumps(bf._tool(t), ensure_ascii=False) for t in tools)).split("\n\n", 1)[1]
        turns, segs = [("system", system)], []
        for c in r["conversations"]:
            role, v = c["from"], c["value"]
            if role == "function_call":
                fc = json.loads(v)
                seg = bf._tc(fc["name"], fc.get("arguments", {}))
                segs.append(seg)
                turns.append(("assistant", seg))
            elif role == "observation":
                turns.append(("user", f"<tool_response>\n{v}\n</tool_response>"))
            else:
                turns.append(({"human": "user", "gpt": "assistant"}.get(role, role), v))
        d = bf.render_chat(turns)
        if got < BUDGET:  # agent_b: first conversations up to 2 MB
            docs.append(d); got += len(d.encode())
        if segs:  # agent_b_calls: the same conversations first, continued up to CALLS_BUDGET
            c = "\n".join(segs)
            calls.append(c); got_calls += len(c.encode())
        if got >= BUDGET and got_calls >= CALLS_BUDGET:
            break
    bf.write_set("agent_b", docs, {"conversations": len(docs)})
    bf.write_set("agent_b_calls", calls, {"conversations": len(calls)})


def build_mcp_b():
    docs, per, skipped = [], [], []
    corpus_agent = ROOT / "corpus" / "agent.txt"
    for label, repo, cmd in MCP_B:
        try:
            info, tools = bf._mcp_tools_list(cmd)
        except Exception as e:
            reason = (f"no JSON-RPC response within the timeout (server exited or blocked at start, e.g. missing API key)"
                      if type(e).__name__ == "Empty" else f"{type(e).__name__}: {str(e)[:200]}")
            skipped.append({"server": label, "command": " ".join(cmd), "reason": reason})
            print("MCP-SKIP", label, e, flush=True)
            continue
        total = len(tools)
        tools = bf._cap_tools(label, tools)
        docs += bf._mcp_docs(label, tools)
        seen = _names_in(corpus_agent, [t["name"] for t in tools])
        per.append({"server": label, "repo": repo, "package": " ".join(cmd[1:3]) if cmd[0] == "uvx" else cmd[2], "serverInfo": info,
                    "tools_total": total, "tools": len(tools), "tool_names_seen_in_corpus_agent": seen})
        print("MCP_B", label, len(tools), "seen-in-corpus", len(seen), flush=True)
    bf.write_set("mcp_b", docs, {"servers": per, "skipped_servers": skipped,
                                 "note": "tools/list results are real; tools/call arguments synthesized from inputSchema; "
                                         "tool_names_seen_in_corpus_agent = quoted tool names found verbatim in corpus/agent.txt"})


def _names_in(path, names):
    if not path.exists():
        return None
    with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as m:
        return [n for n in names if m.find(f'"{n}"'.encode()) != -1]


BUILDERS = {"pl_flores_dev": build_flores_dev, "en_flores_dev": build_flores_dev, "pl_web_b": build_pl_web_b,
            "pl_wiki_b": build_pl_wiki_b, "en_edu_b": build_en_edu_b, "code_b": build_code_b,
            "agent_b": build_agent_b, "agent_b_calls": build_agent_b, "mcp_b": build_mcp_b}
GROUPS = {build_flores_dev: ["pl_flores_dev", "en_flores_dev"], build_agent_b: ["agent_b", "agent_b_calls"]}


def main(names):
    bf.MANIFEST.parent.mkdir(parents=True, exist_ok=True)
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
            for t in GROUPS.get(fn, [name]):
                bf.skip_set(t, f"{type(e).__name__}: {str(e)[:300]}")


if __name__ == "__main__":
    main(sys.argv[1:])
