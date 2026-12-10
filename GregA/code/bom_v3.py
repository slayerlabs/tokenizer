# /// script
# requires-python = ">=3.10,<3.14"
# dependencies = [
#     "huggingface_hub==0.36.2",
# ]
# ///
"""Bill of materials of corpus v3: bom.json (machine) and README.md (human), from the build manifests
(results/manifest_*.json), stats.json and the files themselves (SHA-256 and size of every file in the corpus folder,
of every input file read, and of the code).

    uv run code/bom_v3.py 
"""
import argparse
import glob
import hashlib
import json
import platform
import time
import sys
from pathlib import Path

from huggingface_hub import try_to_load_from_cache
from huggingface_hub.constants import HF_HUB_CACHE

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common_v6 as K  # noqa: E402
import sources as S  # noqa: E402

HERE = Path(__file__).resolve().parent
GREGA = HERE.parent
RESULTS = K.RESULTS
V1 = K.DATA / "slayer-tokenizer-corpus"
V2 = K.DATA / "slayer-tokenizer-corpus-v2"
DATASET_DIR = K.DATA / "agent-sbx-slayer-tool-calling"
RAW_DIR = K.DATA / "agent-sbx-datasets"
PACKAGES = {"tokenizers": "0.22.2", "huggingface_hub": "0.36.2", "pyarrow": "21.0.0"}
ATLAS_REV = "8c563b55d7c967755f474299848049834d624617"

COMMANDS = [
    "cd GregA",
    "uv run code/download.py small",
    "uv run code/download.py stack",
    "uv run code/build_v3.py stage            # mcp_atlas, terminalbench re-read; dataset04 rows",
    "uv run code/build_v3.py agents",
    "uv run code/build_v3.py text",
    "uv run code/build_v3.py fineweb",
    "uv run code/build_v3.py stack",
    "uv run code/build_v3.py mcp",
    "uv run code/build_v3.py tooldefs",
    "uv run code/build_v3.py valjson",
    "uv run code/build_v3.py check",
    "code/py.sh -m pytest code/test_bodies.py -q",
    "uv run code/stats_v3.py",
    "uv run code/bom_v3.py",
]
# each long step ran as: systemd-run --user --scope -q -p MemoryMax=18G -p MemorySwapMax=0 <command>

# upstream files of the v2 sources (as build_corpus.py / build_corpus_v2.py read them)
UPSTREAM = {
    "mcp_atlas": ("ScaleAI/MCP-Atlas", ATLAS_REV, ["MCP-Atlas.parquet"]),
    "playwright_mcp": ("jdaddyalbs/playwright-mcp-toolcalling", "78806e42a8f9260e8dcbb5be42ab759b72b4babd",
                       ["data/train.parquet", "data/test.parquet"]),
    "codex": ("israellaguan/codex-tool-use-trajectories", "69019b2c717fe7be8f4fab16b317e4b8bbcf831b",
              ["trajectories.train.jsonl", "trajectories.eval.jsonl"]),
    "toolbench": ("tuandunghcmut/toolbench-v1", "36de9b189753ad5de276181974f97df15e8c3202",
                  ["data/train-*.parquet", "benchmark/g1_tool-00000-of-00001.parquet",
                   "benchmark/g1_category-00000-of-00001.parquet", "benchmark/g2_category-00000-of-00001.parquet",
                   "benchmark/g1_instruction-00000-of-00001.parquet",
                   "benchmark/g2_instruction-00000-of-00001.parquet",
                   "benchmark/g3_instruction-00000-of-00001.parquet"]),
    "terminalbench": ("yoonholee/terminalbench-trajectories", "04e8940f5b6736a7ce8d22224fe2f2af74163ed2",
                      ["data/train-*.parquet"]),
    "hermes_agent": ("lambda/hermes-agent-reasoning-traces", "b92885e4f0161d4b2536512710e004d4892cac6e",
                     ["data/kimi/train.parquet", "data/glm-5.1/train.parquet"]),
    "c4_en": ("allenai/c4", "1588ec454efa1a09f29cd18ddd04fe05fc8653a2",
              ["en/c4-train.00000-of-01024.json.gz", "en/c4-validation.00000-of-00008.json.gz"]),
    "c4_pl": ("allenai/c4", "1588ec454efa1a09f29cd18ddd04fe05fc8653a2",
              ["multilingual/c4-pl.tfrecord-00000-of-01024.json.gz",
               "multilingual/c4-pl-validation.tfrecord-00000-of-00004.json.gz"]),
}
FW_PL = {"data/pol_Latn/train/000_00000.parquet": (4845749942, "a39f0c8fcca883022fcf025944a81a6319c032c857a3410c261cf5386307df63"),
         "data/pol_Latn/test/000_00000.parquet": (56463099, "70579d75902b50faa3a3fc6127357f1436719fcb71252b7c5b71a3c37b2d40da")}

LICENCES = {
    "dataset04": "Apache-2.0 (own data, gangel/agent-sbx-slayer-tool-calling); tool results are what the MCP servers returned",
    "mcp_atlas": "CC-BY-4.0; attribution: Scale AI, MCP-Atlas (ScaleAI/MCP-Atlas)",
    "playwright_mcp": "MIT",
    "codex": "MIT",
    "toolbench": "Apache-2.0 (re-upload of OpenBMB ToolBench)",
    "terminalbench": "Apache-2.0",
    "hermes_agent": "Apache-2.0",
    "c4_en": "ODC-BY 1.0 (allenai/c4; also Common Crawl terms of use)",
    "c4_pl": "ODC-BY 1.0 (allenai/c4 mC4; also Common Crawl terms of use)",
    "fineweb2_pl": "ODC-By 1.0 (also Common Crawl terms of use)",
    "speakleash_pl": "per SpeakLeash dataset (see sources.speakleash_pl.v2_bom.speakleash_files): CC-BY-SA 3.0 "
                     "(plwiki, plwikisource), CC BY-SA 4.0 (Wolne Lektury), CC BY 4.0 (CLARIN-PL novels), public "
                     "domain (PPC), mixed (open subtitles), conditional licence (news, web_dokumenty_prawo_*), none "
                     "recorded (SAOS), ISAP",
    "wikipedia_en": "CC-BY-SA 3.0 and GFDL",
    "fineweb2_other": "ODC-By 1.0 (also Common Crawl terms of use)",
    "stackv2_edu": "no licence on the dataset card; every file comes from a repository whose detected licences are all "
                   "on the Blue Oak Council list; the per-file licence is kept in `meta.license`, "
                   "`meta.detected_licenses`, `meta.license_type` of each row",
    "mcp_tools": "CC-BY-4.0; attribution: \"Neuronto Agentic Resource Discovery (ARD) Index, neuronto.com\" "
                 "(train / val / test_id). test_ood: tool definitions from our own agent sessions (Apache-2.0 for "
                 "dataset04 and agent-sbx-datasets, Apache-2.0 hermes_agent, MIT playwright_mcp); the definitions "
                 "themselves are the MCP servers' published interface metadata",
    "toolbench_tools": "Apache-2.0 (ToolBench; definitions built from RapidAPI listings)",
}

DOMAIN = {"c4_pl": "Polish", "fineweb2_pl": "Polish", "speakleash_pl": "Polish", "c4_en": "English",
          "wikipedia_en": "English", "fineweb2_other": "other languages", "stackv2_edu": "code, Markdown",
          "mcp_tools": "tool definitions", "toolbench_tools": "tool definitions (test_ood only)"}
AGENTS = ("dataset04", "mcp_atlas", "playwright_mcp", "codex", "toolbench", "terminalbench", "hermes_agent")
TEXT = ("c4_en", "c4_pl", "fineweb2_pl", "speakleash_pl", "wikipedia_en")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def finfo(path, **extra):
    p = Path(path)
    return {"bytes": p.stat().st_size, "sha256": sha256(p), **extra}


def manifest(stage):
    p = RESULTS / f"manifest_{stage}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def cached(repo, rev, pattern):
    if "*" in pattern:
        snap = Path(HF_HUB_CACHE) / f"datasets--{repo.replace('/', '--')}" / "snapshots" / rev
        files = sorted(glob.glob(str(snap / pattern)))
        return {str(Path(f).relative_to(snap)): f for f in files}
    p = try_to_load_from_cache(repo, pattern, revision=rev, repo_type="dataset")
    return {pattern: p if isinstance(p, str) else None}


def hf_url(repo, rev):
    return f"https://huggingface.co/datasets/{repo}/tree/{rev}"


def build_sources(m):
    v2bom = json.loads((V2 / "bom.json").read_text(encoding="utf-8"))
    src = {}
    agents = m["agents"].get("sources", {})
    for s in AGENTS:
        a = agents.get(s, {})
        entry = {"domain": "agent bodies", "licence": LICENCES[s]}
        if s == "dataset04":
            rev = m["stage"].get("dataset04_revision")
            entry.update(origin="gangel/agent-sbx-slayer-tool-calling (local git repository)", revision=rev,
                         files_read={"data/dataset04/sessions.jsonl": finfo(
                             DATASET_DIR / "data/dataset04/sessions.jsonl")},
                         selection="all 657 sessions of data/dataset04/sessions.jsonl (replace the v2 dataset05 rows)",
                         splits="`split` field: train / test_id / test_ood; val = train sessions with blake2b-64 of "
                                "'val:dataset05:session_id=<id>' mod 1000 < 50 (make_val.py rule and salt of v2 "
                                "dataset05, so the val sessions are the v2 dataset05 val sessions)")
        else:
            repo, rev, pats = UPSTREAM[s]
            up = {}
            for pat in pats:
                for name, path in cached(repo, rev, pat).items():
                    up[name] = finfo(path, read="whole, by the v1 reader") if path else {"cached": False}
            entry.update(origin=repo, url=hf_url(repo, rev), revision=rev, upstream_files=up,
                         v2_reader=v2bom["sources"][s]["rules"], v2_splits=v2bom["sources"][s]["splits"])
            if s in ("mcp_atlas", "terminalbench"):
                entry["selection"] = ("re-read from the upstream files with the v1 reader of build_corpus.py and one "
                                      "fix: " + ("tool results not cut (v1 cut 161 results to 32,000 characters)"
                                                 if s == "mcp_atlas" else
                                                 "placeholder filter widened from `\\$\\d+` to `\\$[0-9a-z]+` on a "
                                                 "whole field (scraper references such as `$3a`)"))
            else:
                entry["selection"] = "rows of corpus v1 (the files v2 links to), same line order, messages unchanged"
                entry["files_read"] = {str(Path(p).relative_to(V1)): finfo(p) for p in a.get("inputs", {}).values()}
            entry["splits"] = "as in v2: " + v2bom["sources"][s]["splits"] + "; val by the make_val.py rule (" + \
                json.dumps(a.get("val_rule")) + ") on the group key (session, task, query or row id)"
        entry["build_stats"] = a.get("stats")
        src[s] = entry
    text = m["text"].get("files", {})
    for s in TEXT:
        v = v2bom["sources"][s]
        entry = {"domain": DOMAIN[s], "licence": LICENCES[s], "origin": v["hf_repo"], "revision": v.get("revision"),
                 "url": hf_url(v["hf_repo"], v["revision"]) if v.get("revision") else None,
                 "selection": "copied byte for byte from corpus v2 (train, val, test_id); v2 rules: " + v["rules"],
                 "splits": v["splits"] + "; val lines of train listed in val.json (v2 make_val.py rule)",
                 "copied_files": {k: vv for k, vv in text.items() if k.endswith(f"/{s}.jsonl")}}
        if s in UPSTREAM:
            repo, rev, pats = UPSTREAM[s]
            entry["upstream_files"] = {}
            for pat in pats:
                for name, path in cached(repo, rev, pat).items():
                    entry["upstream_files"][name] = finfo(path, read="whole") if path else {"cached": False}
        if s == "fineweb2_pl":
            entry["upstream_files"] = {k: {"bytes": b, "sha256": h, "sha256_kind": "upstream LFS",
                                           "read": "first row groups, streamed"} for k, (b, h) in FW_PL.items()}
        if s == "speakleash_pl":
            entry["v2_bom"] = {"selection": v2bom["selection"]["speakleash_pl"],
                               "speakleash_files": v2bom["speakleash_files"]}
        if s == "wikipedia_en":
            entry["v2_bom"] = {"selection": v2bom["selection"]["wikipedia_en"],
                               "row_groups": v2bom["wikipedia_row_groups"],
                               "sha256_note": "files streamed by row group at the pinned revision; not cached"}
        src[s] = entry
    fw, st, mcp, td = m["fineweb"], m["stack"], m["mcp"], m["tooldefs"]
    src["fineweb2_other"] = {
        "domain": DOMAIN["fineweb2_other"], "licence": LICENCES["fineweb2_other"], "origin": S.FW_REPO,
        "revision": S.FW_REV, "url": hf_url(S.FW_REPO, S.FW_REV), "configs": list(S.FW_LANGS),
        "files_read": fw.get("files"),
        "selection": f"per language: documents of data/<lang>/train/000_00000.parquet in file order (row groups read "
                     f"over HTTP range requests, not downloaded) until train holds {S.FW_TRAIN_CHARS:,} characters; "
                     f"official data/<lang>/test/000_00000.parquet in file order up to {S.FW_TEST_CHARS:,} characters. "
                     "Columns text, id, url, dump, language_score. A train document whose URL is in the test rows is "
                     "skipped.",
        "splits": f"val: blake2b-64 of 'val:fineweb2_other:<url>' mod 1000 < {S.FW_VAL_PER_MILLE} (1%, same row "
                  "groups as train); test_id: official test split; no test_ood",
        "build_stats": fw.get("stats")}
    src["stackv2_edu"] = {
        "domain": DOMAIN["stackv2_edu"], "licence": LICENCES["stackv2_edu"], "origin": S.STACK_REPO,
        "revision": S.STACK_REV, "url": hf_url(S.STACK_REPO, S.STACK_REV), "shards": S.STACK_SHARDS,
        "files_read": st.get("files"),
        "selection": f"per language one shard (the first of its range in the verified shard map), files in shard "
                     f"order; train up to {S.STACK_TRAIN_CHARS:,} characters, test_id up to {S.STACK_TEST_CHARS:,} "
                     "(the shard is read on until the test cap or its end); column `text` as is, metadata kept in "
                     "`meta` (repo_name, path, language, extension, license, detected_licenses, license_type, "
                     "blob_id, url, int_score)",
        "splits": f"by repository: blake2b-64 of 'split:stackv2_edu:<repo_name>' mod 1000 < {S.STACK_VAL_PER_MILLE} "
                  f"-> val, < {S.STACK_VAL_PER_MILLE + S.STACK_TEST_PER_MILLE} -> test_id, else train; val rows are "
                  "taken only while train is under its cap; no test_ood",
        "build_stats": st.get("stats")}
    src["mcp_tools"] = {
        "domain": DOMAIN["mcp_tools"], "licence": LICENCES["mcp_tools"], "origin": S.MCP_REPO, "revision": S.MCP_REV,
        "url": hf_url(S.MCP_REPO, S.MCP_REV), "files_read": mcp.get("files"),
        "selection": "tools.jsonl rows rebuilt as {\"name\": tool_name, \"description\": tool_description or \"\", "
                     "\"inputSchema\": input_schema}, written with json.dumps(ensure_ascii=False) and default "
                     "separators; rows without input_schema (flagged input_schema_truncated upstream) dropped; exact "
                     "duplicates (same sorted-key compact JSON) across servers dropped, first kept",
        "splits": f"by server_identifier: blake2b-64 of 'split:mcp_tools:<server>' mod 1000 < {S.MCP_VAL_PER_MILLE} "
                  f"-> val, < {S.MCP_VAL_PER_MILLE + S.MCP_TEST_PER_MILLE} -> test_id, else train. test_ood: unique "
                  "tool definitions of our agent sessions (dataset04 sessions, agent-sbx-datasets raw sessions, "
                  "hermes_agent, playwright_mcp) in the same document shape, minus any definition equal to a "
                  "train/val/test_id one",
        "test_ood_sources": {"dataset04": m["stage"].get("dataset04_revision"),
                             "agent-sbx-datasets": td.get("revisions", {}).get("raw_sessions"),
                             "raw_session_files": {str(Path(p).relative_to(RAW_DIR)): finfo(p) for p in sorted(
                                 glob.glob(str(RAW_DIR / "data/dataset0*/*.jsonl")))}},
        "build_stats": {"train_val_test_id": mcp.get("stats"), "test_ood": td.get("stats", {}).get("mcp_tools")}}
    src["toolbench_tools"] = {
        "domain": DOMAIN["toolbench_tools"], "licence": LICENCES["toolbench_tools"],
        "origin": "tuandunghcmut/toolbench-v1", "revision": UPSTREAM["toolbench"][1],
        "url": hf_url("tuandunghcmut/toolbench-v1", UPSTREAM["toolbench"][1]),
        "selection": "unique tool definitions of every ToolBench row of corpus v1 (train, test_id, test_ood), "
                     "{\"name\", \"description\", \"inputSchema\": parameters}, minus any equal to an mcp_tools one",
        "splits": "test_ood only (a separate set for the tool-definition domain)",
        "build_stats": td.get("stats", {}).get("toolbench_tools")}
    return src


def counts_from_stats(stats):
    """{source: {split: {rows, chars, bytes, tokens}}} of the training text (agent: bodies after dedup, no system)."""
    out = {}
    for r in stats["rows"]:
        if r["part"] in ("system", "_rows") or r["dedup"] != "after":
            continue
        s = out.setdefault(r["source"], {}).setdefault(r["split"], {"items": 0, "chars": 0, "bytes": 0, "tokens": 0})
        for k in ("items", "chars", "bytes", "tokens"):
            s[k] += r[k]
    for r in stats["rows"]:
        if r["part"] == "_rows" or (r["part"] in ("text", "tool_definition") and r["dedup"] == "after"):
            out[r["source"]][r["split"]]["rows"] = out[r["source"]][r["split"]].get("rows", 0) + r["rows"]
    return out


def dedup_table(src):
    rows = []
    for s in AGENTS:
        st = src[s].get("build_stats") or {}
        for part in ("user", "assistant", "reasoning", "tool_call", "tool_result"):
            n = st.get(f"bodies:{part}", 0)
            if not n:
                continue
            rows.append((s, part, n, st.get(f"bodies_chars:{part}", 0), st.get(f"dedup_repeat:{part}", 0),
                         st.get(f"dedup_repeat_chars:{part}", 0), st.get(f"dedup_eval:{part}", 0),
                         st.get(f"dedup_eval_chars:{part}", 0)))
    return rows


def readme(bom, stats_md):
    src = bom["sources"]
    L = ["# Slayer tokenizer corpus v3", "",
         f"Generated by `GregA/code/bom_v3.py` on {bom['built']}; do not edit by hand. The tokenizer corpus for "
         "GregA v6 (`GregA/code/DESIGN.md`). Machine-readable copy: `bom.json`; "
         "token statistics: `stats.json`, `stats.md`.", "",
         "## What is in it", "",
         "- Plain text: Polish (`c4_pl`, `fineweb2_pl`, `speakleash_pl`) and English (`c4_en`, `wikipedia_en`) "
         "copied unchanged from corpus v2; seven more languages from FineWeb-2 (`fineweb2_other`).",
         "- Code and Markdown: `stackv2_edu`, one shard each of Python, JavaScript, TypeScript, Java, C, C++, Go, Rust, "
         "shell and Markdown.",
         "- Tool definitions: `mcp_tools` (verified-mcp-tools, MCP `{\"name\", \"description\", \"inputSchema\"}` "
         "documents); `test_ood` from our own agent sessions; `toolbench_tools` (ToolBench) as a separate `test_ood`.",
         "- Agent sessions (`dataset04`, `mcp_atlas`, `playwright_mcp`, `codex`, `toolbench`, `terminalbench`, "
         "`hermes_agent`): v2 rows with a new `bodies` column, the decoded message bodies (DESIGN.md decision 10). "
         "System prompts and the sessions' tool definitions are not training text.", "",
         "## Layout and how to read it", "",
         "- `data/{train,val,test_id,test_ood}/<source>.jsonl`, one JSON object per line, the v2 row fields: `id, "
         "source, split, hf_repo, revision, config, source_split, source_file, source_columns, model, kind, messages, "
         "tools, template, text, n_chars, meta`. `kind` is `text`, `tool_definition` or `chat`.",
         "- Training text: `text` for `kind` text and tool_definition; for `kind` chat the `bodies` column, a list of "
         "`{\"part\", \"text\"}` with parts `user`, `assistant`, `reasoning`, `tool_call`, `tool_result` (each "
         "can be dropped on its own). The rendered chat in `text` is kept only for comparisons with v1-v5.",
         "- `bodies_dropped` (train rows of agent sources): `[index, reason]` for each training body removed by the "
         "dedup, index into `bodies.training(bodies.bodies(messages, source))` of `GregA/code/bodies.py`; reason "
         "`repeat` (an earlier identical train body of the same source and part) or `eval` (identical to a val or "
         "test body of the same source and part).",
         "- `val.json`: trainers skip the `lines` of `data/train/<source>.jsonl`. Only the five plain-text sources "
         "copied from v2 have such lines (their val rows also sit in `data/val/`); every other source has its val "
         "rows only in `data/val/` and an empty list.",
         "- Parts of a body: user and assistant `content` as stored; `tool_result` the tool message `content` as the "
         "tool returned it (a JSON result stays JSON, runtime frames such as `<returncode>` or `Exit code:` stay); "
         "`tool_call` the arguments decoded once and written as one JSON document (`json.dumps(..., "
         "ensure_ascii=False)`), for Terminal-Bench the bare command (an argv list as a JSON array), for the "
         "ToolBench inputs that are not JSON the string itself; `reasoning` the reasoning text.", "",
         "## Sources", "",
         "| source | domain | origin at revision | licence | splits |", "|---|---|---|---|---|"]
    for s, e in src.items():
        origin = f"[{e['origin']}]({e['url']}) `{(e.get('revision') or '')[:12]}`" if e.get("url") else \
            (f"{e['origin']} `{e['revision'][:12]}`" if e.get("revision") else e["origin"])
        splits = ", ".join(sp for sp in ("train", "val", "test_id", "test_ood") if sp in bom["counts"].get(s, {}))
        L.append(f"| `{s}` | {e['domain']} | {origin} | {e['licence']} | {splits} |")
    L += ["", "Attribution: `mcp_tools` contains data from the Neuronto Agentic Resource Discovery (ARD) Index, "
          "neuronto.com (CC BY 4.0). `mcp_atlas` contains data from Scale AI MCP-Atlas (CC BY 4.0). FineWeb-2 and C4 "
          "are ODC-By 1.0 and also subject to the Common Crawl terms of use. `stackv2_edu` files keep their own "
          "licences (per row in `meta`).", "", "## Selection and split rules", ""]
    for s, e in src.items():
        L.append(f"- **`{s}`**: {e.get('selection', '')} Splits: {e.get('splits', '')}")
    L += ["", "Groups never cross splits (checked by `build_v3.py check`, result "
          f"`all_disjoint: {bom['checks'].get('all_disjoint')}`): session, task, query or row id for the v2 sources "
          "(make_val.py `group_key`), URL for `fineweb2_other`, repository for `stackv2_edu`, server for "
          "`mcp_tools`.", "",
          "## Rows, characters and tokens of the training text", "",
          "Agent sources: training bodies after dedup (no system). Tokens by GregA v5.2 64k (see `stats.md`).", "",
          "| source | split | rows | items | characters | UTF-8 bytes | tokens |", "|---|---|---:|---:|---:|---:|---:|"]
    for s in src:
        for sp in ("train", "val", "test_id", "test_ood"):
            c = bom["counts"].get(s, {}).get(sp)
            if c:
                L.append(f"| `{s}` | {sp} | {c.get('rows', 0):,} | {c['items']:,} | {c['chars']:,} | {c['bytes']:,} | "
                         f"{c['tokens']:,} |")
    head = "## Share of train tokens by domain"
    if head in stats_md:
        L += ["", head + stats_md.split(head, 1)[1].split("## Every source")[0].rstrip(), ""]
    L += ["## Dedup of agent train bodies", "",
          "Per source and part, exact text. `repeat`: an earlier identical train body; `eval`: identical to a val or "
          "test body of the same source and part. Also dropped as whole rows: `playwright_mcp` train and val rows "
          "whose `query` is a `test_id` query (the test rows stay).", "",
          "| source | part | train bodies | characters | repeat dropped | characters | eval dropped | characters |",
          "|---|---|---:|---:|---:|---:|---:|---:|"]
    for r in dedup_table(src):
        L.append("| `{}` | {} | {:,} | {:,} | {:,} | {:,} | {:,} | {:,} |".format(*r))
    L += ["", "## Files", "", "SHA-256 and size of every file in this folder except `README.md` and `bom.json` "
          "(they describe themselves); input files with their SHA-256 are listed per source in `bom.json`.", "",
          "| file | bytes | sha256 |", "|---|---:|---|"]
    for k, v in bom["files"].items():
        L.append(f"| `{k}` | {v['bytes']:,} | `{v['sha256']}` |")
    L += ["", "## Build", "", "Code in `GregA/code/` of slayerlabs-tokenizer. Each long step ran under "
          "`systemd-run --user --scope -q -p MemoryMax=18G -p MemorySwapMax=0`; logs in `GREGA_WORK/results/`.", "",
          "```", *COMMANDS, "```", "",
          "| code | sha256 |", "|---|---|"]
    for k, v in bom["code"].items():
        L.append(f"| `{k}` | `{v['sha256']}` |")
    L += ["", "Packages: " + ", ".join(f"`{k}=={v}`" for k, v in PACKAGES.items()) + f"; Python "
          f"{bom['python']}.", "", "## Known limitations", ""]
    L += [f"- {x}" for x in bom["limitations"]]
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--corpus", default=str(K.CORPUS))
    ap.add_argument("--limitations", default=str(RESULTS / "limitations.json"))
    args = ap.parse_args()
    corpus = Path(args.corpus).expanduser()
    m = {k: manifest(k) for k in ("stage", "agents", "text", "fineweb", "stack", "mcp", "tooldefs", "check")}
    stats = json.loads((corpus / "stats.json").read_text(encoding="utf-8"))
    files = {str(p.relative_to(corpus)): finfo(p) for p in sorted(corpus.rglob("*"))
             if p.is_file() and p.name not in ("README.md", "bom.json")}
    code = {str(p.relative_to(GREGA)): finfo(p) for p in sorted(HERE.glob("*.py"))}
    limitations = json.loads(Path(args.limitations).read_text(encoding="utf-8")) if Path(args.limitations).exists() \
        else []
    bom = {"version": "v3", "built": time.strftime("%Y-%m-%d"), "python": platform.python_version(),
           "packages": PACKAGES, "tokenizer_for_stats": stats["tokenizer"], "commands": COMMANDS,
           "base": {"v1": str(V1), "v2": str(V2), "v2_bom_sha256": sha256(V2 / "bom.json")},
           "sources": build_sources(m), "counts": counts_from_stats(stats),
           "train_shares_tokens": stats["train_shares"],
           "train_tool_results_by_source_tokens": stats["train_tool_results_by_source"],
           "checks": m["check"], "files": files, "code": code, "limitations": limitations}
    (corpus / "bom.json").write_text(json.dumps(bom, indent=1, ensure_ascii=False), encoding="utf-8")
    (corpus / "README.md").write_text(readme(bom, (corpus / "stats.md").read_text(encoding="utf-8")),
                                      encoding="utf-8")
    print("wrote", corpus / "bom.json", corpus / "README.md", len(files), "files")


if __name__ == "__main__":
    main()
