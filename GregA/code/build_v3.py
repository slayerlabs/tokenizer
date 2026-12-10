# /// script
# requires-python = ">=3.10,<3.14"
# dependencies = [
#     "tokenizers==0.22.2",
#     "huggingface_hub==0.36.2",
#     "pyarrow==21.0.0",
# ]
# ///
"""Tokenizer corpus v3 (GregA v6): pipeline step 3 of DESIGN.md.

Stages, run one at a time (each writes results/manifest_<stage>.json for bom_v3.py):

    stage     re-read mcp_atlas (no 32,000-character cut) and terminalbench (placeholder filter `\\$[0-9a-z]+` on a
              whole field) with the v1 readers of build_corpus.py, and convert dataset04/sessions.jsonl to the corpus
              row schema; output in build/stage/data/<split>/<source>.jsonl
    agents    the 7 agent sources: v2 columns + `bodies` (training parts) + `bodies_dropped`, `val` cut by the
              make_val.py rule, train bodies deduplicated per source and part
    text      the 5 plain-text sources of corpus v2, copied byte for byte (train, val, test_id), SHA-256 checked
    fineweb   fineweb2_other: FineWeb-2 in 7 languages, row groups read over HTTP range requests
    stack     stackv2_edu: one cached shard per language
    mcp       mcp_tools: verified-mcp-tools rebuilt as {"name", "description", "inputSchema"}
    tooldefs  tool-definition test_ood sets: mcp_tools (our agent sessions), toolbench_tools (ToolBench)
    valjson   val.json of v3
    check     no group in two splits; row counts per split

    uv run code/build_v3.py <stage> [--only source ...]

Data paths are constants below (all under GREGA_DATA, read only) and --out; nothing from a download is executed.
"""
import argparse
import collections
import glob
import gzip
import hashlib
import json
import random
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import build_corpus as B  # noqa: E402  (v1 readers, Writer, SOURCES)
import chat_render as C  # noqa: E402
import make_val as MV  # noqa: E402  (group_key, bucket, RATE, KEEP_EVERY)
import pyarrow.parquet as pq  # noqa: E402
from huggingface_hub import HfApi, HfFileSystem, hf_hub_download  # noqa: E402

import bodies as BD  # noqa: E402
import common_v6 as K  # noqa: E402
import sources as S  # noqa: E402

V1 = K.DATA / "slayer-tokenizer-corpus"
V2 = K.DATA / "slayer-tokenizer-corpus-v2"
DATASET_DIR = K.DATA / "agent-sbx-slayer-tool-calling"
RAW_DIR = K.DATA / "agent-sbx-datasets"
STAGE = K.BUILD / "stage"
RESULTS = K.RESULTS

AGENTS = ("dataset04", "mcp_atlas", "playwright_mcp", "codex", "toolbench", "terminalbench", "hermes_agent")
TEXT = ("c4_en", "c4_pl", "fineweb2_pl", "speakleash_pl", "wikipedia_en")
TB_PLACEHOLDER = re.compile(r"\$[0-9a-z]+")
SPLITS = ("train", "val", "test_id", "test_ood")


def agent_inputs(source):
    """{split: input file}; `train` is the pool that train and val are cut from."""
    staged = {"dataset04": ("train", "test_id", "test_ood"), "mcp_atlas": ("train", "test_ood"),
              "terminalbench": ("train",)}
    if source in staged:
        return {s: STAGE / "data" / s / f"{source}.jsonl" for s in staged[source]}
    return {s: V1 / "data" / s / f"{source}.jsonl" for s in ("train", "test_id", "test_ood")
            if (V1 / "data" / s / f"{source}.jsonl").exists()}


def val_rule(source):
    """(salt source, per mille, write every n-th excluded row): make_val.py's rule; dataset04 reuses dataset05's
    salt and rate so its val sessions are the v2 dataset05 val sessions."""
    if source == "dataset04":
        return "dataset05", MV.RATE["dataset05"], 1
    return source, MV.RATE.get(source, MV.DEFAULT_RATE), MV.KEEP_EVERY.get(source, 1)


def h16(text):
    return hashlib.blake2b(text.encode("utf-8"), digest_size=16).digest()


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def git_rev(path):
    return subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()


def save_manifest(stage, data):
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / f"manifest_{stage}.json"
    old = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    for k, v in data.items():  # one level deep, so a rerun with --only keeps the other sources
        if isinstance(v, dict) and isinstance(old.get(k), dict):
            old[k].update(v)
        else:
            old[k] = v
    path.write_text(json.dumps(old, indent=1, ensure_ascii=False), encoding="utf-8")


def excerpt(text, n=160):
    return repr(text[:n]) + (f"... (+{len(text) - n:,} chars)" if len(text) > n else "")


class Out:
    """Lazy per-(split, source) JSONL writers with row and character counts."""

    def __init__(self, root):
        self.root, self.files, self.counts = Path(root), {}, collections.defaultdict(collections.Counter)

    def write(self, split, source, row, chars):
        if (split, source) not in self.files:
            (self.root / "data" / split).mkdir(parents=True, exist_ok=True)
            self.files[split, source] = open(self.root / "data" / split / f"{source}.jsonl", "w", encoding="utf-8")
        self.files[split, source].write(json.dumps(row, ensure_ascii=False) + "\n")
        c = self.counts[f"{source}/{split}"]
        c["rows"] += 1
        c["chars"] += chars

    def close(self):
        for f in self.files.values():
            f.close()
        return {k: dict(v) for k, v in sorted(self.counts.items())}


def text_row(source, split, rid, text, *, hf_repo, revision, config, source_split, source_file, meta):
    return {"id": f"{source}:{rid}", "source": source, "split": split, "hf_repo": hf_repo, "revision": revision,
            "config": config, "source_split": source_split, "source_file": source_file, "source_columns": ["text"],
            "model": None, "kind": "text", "messages": None, "tools": None, "template": None, "text": text,
            "n_chars": len(text), "meta": json.dumps(meta, ensure_ascii=False)}


# ---------------------------------------------------------------- stage: fixed readers and dataset04 rows

def stage_sources(args):
    STAGE.mkdir(parents=True, exist_ok=True)
    B.PLACEHOLDER = TB_PLACEHOLDER  # read_terminalbench looks it up at call time
    B.A.MAX_RESULT = 10 ** 12  # read_mcp_atlas cuts at A.MAX_RESULT: no cut
    ds_rev = git_rev(DATASET_DIR)
    B.SOURCES["dataset04"] = dict(hf_repo="gangel/agent-sbx-slayer-tool-calling", revision=ds_rev,
                                  licence="Apache-2.0")
    w = B.Writer(STAGE)
    todo = args.only or ("mcp_atlas", "terminalbench", "dataset04")
    for source in todo:
        t0 = time.time()
        if source == "mcp_atlas":
            B.read_mcp_atlas(w)
        elif source == "terminalbench":
            B.read_terminalbench(w)
        elif source == "dataset04":
            with open(DATASET_DIR / "data" / "dataset04" / "sessions.jsonl", encoding="utf-8") as f:
                for line in f:
                    s = json.loads(line)
                    w.write("dataset04", s["split"], s["session_id"], kind="chat",
                            text=C.render(s["messages"], s["tools"]), messages=s["messages"], tools=s["tools"],
                            source_split=s["split"], source_file="data/dataset04/sessions.jsonl",
                            columns=("messages", "tools"),
                            meta={k: s[k] for k in ("session_id", "release", "file", "line", "scenario", "language",
                                                    "n_runtime_notes_replaced")})
        print(source, round(time.time() - t0), "s", {k: dict(v) for k, v in w.stats.items() if k.startswith(source)},
              flush=True)
    w.close()
    save_manifest("stage", {"dataset04_revision": ds_rev,
                            "stats": {k: dict(v) for k, v in sorted(w.stats.items()) if k.split("/")[0] in todo}})


# ---------------------------------------------------------------- agents: bodies, val, dedup

def build_agent(source, out, rng):
    inputs = agent_inputs(source)
    salt, rate, keep_every = val_rule(source)
    st = collections.Counter()
    eval_hashes = collections.defaultdict(set)  # part -> hashes of val and test bodies
    samples = collections.defaultdict(list)

    def make_bodies(r):
        bs = BD.training(BD.bodies(json.loads(r["messages"]), source))
        for b in bs:
            if TB_PLACEHOLDER.fullmatch(b["text"].strip()):
                st[f"placeholder_left:{b['part']}"] += 1
        return bs

    def sample(split, bs):
        for b in bs:
            if len(samples[split, b["part"]]) < 2 and rng.random() < 0.02:
                samples[split, b["part"]].append(excerpt(b["text"]))

    # test splits first: their bodies are the eval set for train dedup
    test_queries = set()
    for split in ("test_id", "test_ood"):
        if split not in inputs:
            continue
        with open(inputs[split], encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                bs = make_bodies(r)
                for b in bs:
                    eval_hashes[b["part"]].add(h16(b["text"]))
                if source == "playwright_mcp" and split == "test_id":
                    test_queries.add(json.loads(r["meta"])["query"])
                r.update(split=split, bodies=bs, bodies_dropped=[])
                out.write(split, source, r, sum(len(b["text"]) for b in bs))
                sample(split, bs)
                st[f"{split}_rows"] += 1

    # pass 1 over the train pool: val rows (make_val.py rule)
    excluded = set()
    val_groups = set()
    with open(inputs["train"], encoding="utf-8") as f:
        for i, line in enumerate(f):
            r = json.loads(line)
            key = MV.group_key(source, r)
            if MV.bucket("val", salt, key) >= rate:
                continue
            n_before = len(excluded)
            excluded.add(i)
            if n_before % keep_every:
                st["val_group_rows_not_kept"] += 1
                continue
            if source == "playwright_mcp" and json.loads(r["meta"])["query"] in test_queries:
                st["val_twin_of_test_id_dropped"] += 1
                continue
            bs = make_bodies(r)
            for b in bs:
                eval_hashes[b["part"]].add(h16(b["text"]))
            r.update(split="val", bodies=bs, bodies_dropped=[])
            out.write("val", source, r, sum(len(b["text"]) for b in bs))
            val_groups.add(key)
            sample("val", bs)
            st["val_rows"] += 1

    # pass 2: train rows, bodies deduplicated per part
    seen = collections.defaultdict(set)
    with open(inputs["train"], encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i in excluded:
                continue
            r = json.loads(line)
            if source == "playwright_mcp" and json.loads(r["meta"])["query"] in test_queries:
                st["train_twin_of_test_id_dropped"] += 1
                continue
            full = make_bodies(r)
            kept, dropped = [], []
            for j, b in enumerate(full):
                h, part = h16(b["text"]), b["part"]
                if h in eval_hashes[part]:
                    dropped.append([j, "eval"])
                    st[f"dedup_eval:{part}"] += 1
                    st[f"dedup_eval_chars:{part}"] += len(b["text"])
                elif h in seen[part]:
                    dropped.append([j, "repeat"])
                    st[f"dedup_repeat:{part}"] += 1
                    st[f"dedup_repeat_chars:{part}"] += len(b["text"])
                else:
                    seen[part].add(h)
                    kept.append(b)
                st[f"bodies:{part}"] += 1
                st[f"bodies_chars:{part}"] += len(b["text"])
            r.update(split="train", bodies=kept, bodies_dropped=dropped)
            out.write("train", source, r, sum(len(b["text"]) for b in kept))
            sample("train", kept)
            st["train_rows"] += 1
            st["train_rows_without_bodies"] += not kept
    del seen, eval_hashes
    print(source, dict(st), flush=True)
    for (split, part), ex in sorted(samples.items()):
        for e in ex:
            print(f"  sample {source}/{split}/{part}: {e}", flush=True)
    return {"inputs": {k: str(v) for k, v in inputs.items()}, "val_rule": {"salt_source": salt, "per_mille": rate,
            "keep_every": keep_every}, "stats": dict(st)}


def stage_agents(args):
    out = Out(args.out)
    rng = random.Random(3)
    info = {}
    for source in args.only or AGENTS:
        t0 = time.time()
        info[source] = build_agent(source, out, rng)
        info[source]["seconds"] = round(time.time() - t0)
    counts = out.close()
    save_manifest("agents", {"sources": info, "counts": counts})


# ---------------------------------------------------------------- text: copies of the v2 plain-text sources

def stage_text(args):
    out = Path(args.out)
    files = {}
    for source in TEXT:
        for split in ("train", "val", "test_id"):
            src = (V2 / "data" / split / f"{source}.jsonl").resolve()
            dst = out / "data" / split / f"{source}.jsonl"
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
            a, b = sha256(src), sha256(dst)
            assert a == b, (src, dst)
            files[f"data/{split}/{source}.jsonl"] = {"copied_from": str(src), "bytes": dst.stat().st_size,
                                                     "sha256": b}
            print("copied", src, "->", dst, b, flush=True)
    save_manifest("text", {"files": files})


# ---------------------------------------------------------------- fineweb2_other

def retry(fn, what, tries=8):
    for attempt in range(tries):
        try:
            return fn()
        except Exception as e:  # network errors of range reads: reopen and try again
            if attempt == tries - 1:
                raise
            print(f"  retry {attempt + 1} {what}: {type(e).__name__}: {str(e)[:200]}", flush=True)
            time.sleep(10 * (attempt + 1))


def fw_docs(fs, fname, stats, key):
    path = f"datasets/{S.FW_REPO}@{S.FW_REV}/{fname}"

    def meta():
        with fs.open(path, "rb") as f:
            pf = pq.ParquetFile(f)
            return pf.metadata.num_row_groups, pf.schema_arrow.names

    n_groups, names = retry(meta, f"{fname} footer")
    cols = [c for c in ("id", "text", "url", "dump", "language_score") if c in names]
    for g in range(n_groups):
        def read(g=g):
            with fs.open(path, "rb") as f:
                return pq.ParquetFile(f).read_row_group(g, columns=cols).to_pylist()
        docs = retry(read, f"{fname} row group {g}")
        stats[f"{key}:row_groups_read"] += 1
        for d in docs:
            yield g, d
        del docs


def stage_fineweb(args):
    fs, api, out = HfFileSystem(), HfApi(), Out(args.out)
    manifest = {"files": {}, "stats": {}}
    for lang in args.only or S.FW_LANGS:
        st = collections.Counter()
        files = [f"data/{lang}/test/000_00000.parquet", f"data/{lang}/train/000_00000.parquet"]
        for p in api.get_paths_info(S.FW_REPO, files, repo_type="dataset", revision=S.FW_REV):
            manifest["files"][p.path] = {"bytes": p.size, "sha256": p.lfs.sha256, "sha256_kind": "upstream LFS",
                                         "read": "row groups over HTTP range requests"}
        test_urls, total = set(), 0
        for g, d in fw_docs(fs, files[0], st, "test"):
            if total >= S.FW_TEST_CHARS:
                break
            total += len(d["text"])
            test_urls.add(d.get("url"))
            out.write("test_id", "fineweb2_other", text_row(
                "fineweb2_other", "test_id", f"{lang}:{d['id']}", d["text"], hf_repo=S.FW_REPO, revision=S.FW_REV,
                config=lang, source_split="test", source_file=files[0],
                meta={"url": d.get("url"), "dump": d.get("dump"), "language_score": d.get("language_score"),
                      "row_group": g}), len(d["text"]))
            st["test_id_rows"] += 1
            st["test_id_chars"] += len(d["text"])
        st["test:last_row_group"] = g
        total = 0
        for g, d in fw_docs(fs, files[1], st, "train"):
            if total >= S.FW_TRAIN_CHARS:
                break
            url = d.get("url") or d["id"]
            if url in test_urls:
                st["train_url_in_test_skipped"] += 1
                continue
            split = "val" if MV.bucket("val", "fineweb2_other", url) < S.FW_VAL_PER_MILLE else "train"
            if split == "train":
                total += len(d["text"])
            out.write(split, "fineweb2_other", text_row(
                "fineweb2_other", split, f"{lang}:{d['id']}", d["text"], hf_repo=S.FW_REPO, revision=S.FW_REV,
                config=lang, source_split="train", source_file=files[1],
                meta={"url": d.get("url"), "dump": d.get("dump"), "language_score": d.get("language_score"),
                      "row_group": g}), len(d["text"]))
            st[f"{split}_rows"] += 1
            st[f"{split}_chars"] += len(d["text"])
            if st[f"{split}_rows"] in (1, 5000):
                print(f"  sample fineweb2_other/{lang}/{split}: {excerpt(d['text'])}", flush=True)
        st["train:last_row_group"] = g
        manifest["stats"][lang] = dict(st)
        print("fineweb2", lang, dict(st), flush=True)
    manifest["counts"] = out.close()
    save_manifest("fineweb", manifest)


# ---------------------------------------------------------------- stackv2_edu

def stage_stack(args):
    out, manifest = Out(args.out), {"files": {}, "stats": {}}
    for lang in args.only or S.STACK_SHARDS:
        fname = f"stack-edu-{S.STACK_SHARDS[lang]:04d}.json.gz"
        path = hf_hub_download(S.STACK_REPO, fname, repo_type="dataset", revision=S.STACK_REV)
        manifest["files"][fname] = {"bytes": Path(path).stat().st_size, "sha256": sha256(path),
                                    "sha256_kind": "local file", "read": "streamed from the start"}
        st, langs, licences = collections.Counter(), collections.Counter(), collections.Counter()
        train = test = 0
        with gzip.open(path, "rt", encoding="utf-8") as f:
            for line in f:
                if train >= S.STACK_TRAIN_CHARS and test >= S.STACK_TEST_CHARS:
                    break
                st["docs_read"] += 1
                r = json.loads(line)
                m, text = r["metadata"], r["text"]
                repo = m.get("repo_name") or ""
                b = MV.bucket("split", "stackv2_edu", repo)
                split = "val" if b < S.STACK_VAL_PER_MILLE else "test_id" if b < S.STACK_VAL_PER_MILLE + \
                    S.STACK_TEST_PER_MILLE else "train"
                if split == "test_id":
                    if test >= S.STACK_TEST_CHARS:
                        continue
                    test += len(text)
                elif train >= S.STACK_TRAIN_CHARS:  # train and val stop together
                    continue
                elif split == "train":
                    train += len(text)
                langs[m.get("language")] += 1
                licences[m.get("license_type")] += 1
                out.write(split, "stackv2_edu", text_row(
                    "stackv2_edu", split, f"{lang}:{m.get('blob_id') or r.get('id')}", text, hf_repo=S.STACK_REPO,
                    revision=S.STACK_REV, config=lang, source_split="train", source_file=fname,
                    meta={k: m.get(k) for k in ("repo_name", "path", "language", "extension", "license",
                                                "detected_licenses", "license_type", "blob_id", "url")}
                    | {"int_score": r.get("int_score")}), len(text))
                st[f"{split}_rows"] += 1
                st[f"{split}_chars"] += len(text)
                if st[f"{split}_rows"] in (1, 3000):
                    print(f"  sample stackv2_edu/{lang}/{split} {m.get('path')}: {excerpt(text)}", flush=True)
        manifest["stats"][lang] = dict(st) | {"languages": dict(langs), "license_types": dict(licences)}
        print("stackv2_edu", lang, manifest["stats"][lang], flush=True)
    manifest["counts"] = out.close()
    save_manifest("stack", manifest)


# ---------------------------------------------------------------- tool definitions

def canon(doc):
    return json.dumps(doc, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def tool_doc(name, description, schema):
    if isinstance(schema, str):
        schema = json.loads(schema) if schema.strip() else None
    return {"name": name, "description": description or "",
            "inputSchema": schema or {"type": "object", "properties": {}}}


def mcp_rows():
    path = hf_hub_download(S.MCP_REPO, "tools.jsonl", repo_type="dataset", revision=S.MCP_REV)
    with open(path, encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def stage_mcp(args):
    out, st, seen = Out(args.out), collections.Counter(), set()
    servers = collections.defaultdict(set)
    for r in mcp_rows():
        st["tools_read"] += 1
        if r.get("input_schema") is None:
            st["schema_truncated_dropped"] += 1
            continue
        doc = tool_doc(r["tool_name"], r.get("tool_description"), r["input_schema"])
        key = canon(doc)
        if key in seen:
            st["duplicate_dropped"] += 1
            continue
        seen.add(key)
        server = r["server_identifier"]
        b = MV.bucket("split", "mcp_tools", server)
        split = "val" if b < S.MCP_VAL_PER_MILLE else "test_id" if b < S.MCP_VAL_PER_MILLE + \
            S.MCP_TEST_PER_MILLE else "train"
        servers[split].add(server)
        text = json.dumps(doc, ensure_ascii=False)
        row = text_row("mcp_tools", split, f"{server}:{r['tool_name']}", text, hf_repo=S.MCP_REPO,
                       revision=S.MCP_REV, config=None, source_split="train", source_file="tools.jsonl",
                       meta={"server": server, "server_name": r.get("server_name"), "publisher": r.get("publisher"),
                             "endpoint": r.get("endpoint"), "verified_at": r.get("verified_at")})
        row["kind"] = "tool_definition"
        out.write(split, "mcp_tools", row, len(text))
        st[f"{split}_rows"] += 1
        if st[f"{split}_rows"] in (1, 500):
            print(f"  sample mcp_tools/{split}: {excerpt(text, 240)}", flush=True)
    st.update({f"{k}_servers": len(v) for k, v in servers.items()})
    print("mcp_tools", dict(st), flush=True)
    path = hf_hub_download(S.MCP_REPO, "tools.jsonl", repo_type="dataset", revision=S.MCP_REV)
    save_manifest("mcp", {"stats": dict(st), "counts": out.close(),
                          "files": {"tools.jsonl": {"bytes": Path(path).stat().st_size, "sha256": sha256(path),
                                                    "sha256_kind": "local file", "read": "whole"}}})


def session_tool_defs():
    """(origin, tool dict) from our agent sessions: dataset04, raw sessions, Hermes, playwright-mcp."""
    with open(DATASET_DIR / "data" / "dataset04" / "sessions.jsonl", encoding="utf-8") as f:
        for line in f:
            for t in json.loads(line)["tools"]:
                yield "dataset04", t
    for path in sorted(glob.glob(str(RAW_DIR / "data" / "dataset0*" / "*.jsonl"))):
        with open(path, encoding="utf-8") as f:
            for line in f:
                for t in json.loads(line).get("tools") or []:
                    yield "raw_sessions", B.flat_tool(t)
    for source, splits in (("hermes_agent", ("train",)), ("playwright_mcp", ("train", "test_id"))):
        for split in splits:
            with open(V1 / "data" / split / f"{source}.jsonl", encoding="utf-8") as f:
                for line in f:
                    for t in json.loads(json.loads(line)["tools"]):
                        yield source, t


def toolbench_tool_defs():
    for split in ("train", "test_id", "test_ood"):
        with open(V1 / "data" / split / "toolbench.jsonl", encoding="utf-8") as f:
            for line in f:
                for t in json.loads(json.loads(line)["tools"]):
                    yield f"toolbench/{split}", t


def stage_tooldefs(args):
    mcp = set()
    for split in ("train", "val", "test_id"):
        with open(Path(args.out) / "data" / split / "mcp_tools.jsonl", encoding="utf-8") as f:
            for line in f:
                mcp.add(canon(json.loads(json.loads(line)["text"])))
    out, info = Out(args.out), {}
    for name, gen, hf_repo in (("mcp_tools", session_tool_defs(), "local agent sessions (dataset04, "
                                "agent-sbx-datasets raw sessions, hermes_agent, playwright_mcp)"),
                               ("toolbench_tools", toolbench_tool_defs(), "tuandunghcmut/toolbench-v1")):
        st, docs = collections.Counter(), {}
        for origin, t in gen:
            st[f"read:{origin}"] += 1
            doc = tool_doc(t["name"], t.get("description"), t.get("parameters"))
            key = canon(doc)
            if key in mcp:
                st[f"in_mcp_tools_dropped:{origin}"] += 1
                continue
            if key not in docs:
                docs[key] = (doc, [])
                st[f"unique_first_seen:{origin}"] += 1
            if origin not in docs[key][1]:
                docs[key][1].append(origin)
        for key, (doc, origins) in docs.items():
            text = json.dumps(doc, ensure_ascii=False)
            row = text_row(name, "test_ood", hashlib.sha1(key.encode()).hexdigest()[:16], text, hf_repo=hf_repo,
                           revision=None, config=None, source_split=None, source_file=None,
                           meta={"origins": origins, "name": doc["name"]})
            row["kind"] = "tool_definition"
            out.write("test_ood", name, row, len(text))
        st["unique"] = len(docs)
        info[name] = dict(st)
        print(name, dict(st), flush=True)
        for doc, _ in list(docs.values())[:: max(1, len(docs) // 3)][:3]:
            print(f"  sample {name}/test_ood: {excerpt(json.dumps(doc, ensure_ascii=False), 240)}", flush=True)
        del docs
    save_manifest("tooldefs", {"stats": info, "counts": out.close(),
                               "revisions": {"dataset04": git_rev(DATASET_DIR), "raw_sessions": git_rev(RAW_DIR)}})


# ---------------------------------------------------------------- val.json

def stage_valjson(args):
    out = Path(args.out)
    v2 = json.loads((V2 / "val.json").read_text(encoding="utf-8"))
    info = {"rule": "Trainers skip the `lines` (0-based line indices) of data/train/<source>.jsonl. Only the five "
                    "plain-text sources copied unchanged from corpus v2 have such lines (their v2 make_val.py rule, "
                    "copied from v2 val.json); every other source has its val rows only in data/val/<source>.jsonl "
                    "and an empty `lines` list.", "v2_rule": v2["rule"], "sources": {}}
    for source in TEXT:
        info["sources"][source] = v2["sources"][source]
    for p in sorted((out / "data" / "val").glob("*.jsonl")):
        if p.stem not in TEXT:
            with open(p, encoding="utf-8") as f:
                info["sources"][p.stem] = {"lines": [], "val_rows": sum(1 for _ in f)}
    (out / "val.json").write_text(json.dumps(info, ensure_ascii=False), encoding="utf-8")
    print({k: {kk: vv for kk, vv in v.items() if kk not in ("lines", "val_lines")} for k, v in info["sources"].items()})


# ---------------------------------------------------------------- checks

def group_of(source, row):
    meta = json.loads(row["meta"])
    if source == "fineweb2_other":
        return "url=" + (meta.get("url") or row["id"])
    if source == "stackv2_edu":
        return "repo=" + (meta.get("repo_name") or "")
    if source == "mcp_tools" and "server" in meta:
        return "server=" + meta["server"]
    if source in ("mcp_tools", "toolbench_tools"):
        return "def=" + row["id"]
    return MV.group_key(source, row)


def stage_check(args):
    out = Path(args.out)
    val = json.loads((out / "val.json").read_text(encoding="utf-8"))["sources"]
    sources = sorted({p.stem for p in (out / "data").glob("*/*.jsonl")})
    report, ok = {}, True
    for source in args.only or sources:
        groups, rows = {}, collections.Counter()
        skip = set(val.get(source, {}).get("lines", []))
        for split in SPLITS:
            p = out / "data" / split / f"{source}.jsonl"
            if not p.exists():
                continue
            g = set()
            with open(p, encoding="utf-8") as f:
                for i, line in enumerate(f):
                    if split == "train" and i in skip:
                        continue
                    g.add(group_of(source, json.loads(line)))
                    rows[split] += 1
            groups[split] = g
        cross = {f"{a}&{b}": len(groups[a] & groups[b]) for a in groups for b in groups if a < b}
        bad = {k: v for k, v in cross.items() if v}
        ok &= not bad
        report[source] = {"rows": dict(rows), "groups": {k: len(v) for k, v in groups.items()}, "crossing": cross}
        print(source, "OK" if not bad else f"GROUPS CROSS SPLITS {bad}", report[source], flush=True)
        del groups
    save_manifest("check", {"groups": report, "all_disjoint": ok})


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("stage", choices=("stage", "agents", "text", "fineweb", "stack", "mcp", "tooldefs", "valjson",
                                      "check"))
    ap.add_argument("--out", default=str(K.CORPUS))
    ap.add_argument("--only", nargs="*")
    args = ap.parse_args()
    Path(args.out).mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    {"stage": stage_sources, "agents": stage_agents, "text": stage_text, "fineweb": stage_fineweb,
     "stack": stage_stack, "mcp": stage_mcp, "tooldefs": stage_tooldefs, "valjson": stage_valjson,
     "check": stage_check}[args.stage](args)
    print(f"stage {args.stage} done in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
