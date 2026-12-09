#!/usr/bin/env python3
"""build_agent_bench.py — held-out test files for agent work and multi-language code.

Writes <out>/*.txt for bench_metrics.py and <out>/MANIFEST.json with the exact records used
(repository, revision, file, record IDs or commits). Those records must be excluded from any
tokenizer corpus that is later measured on these files.

Sources (licence from the dataset card):
- NousResearch/hermes-function-calling-v1 (Apache-2.0): multi-turn tool calls, JSON-mode agent turns
- Team-ACE/ToolACE (Apache-2.0): tool calls with API schemas
- bigcode/commitpackft (MIT): code files in 10 languages and unified diffs with commit messages
"""
import argparse
import difflib
import hashlib
import json
import os

from huggingface_hub import HfApi, hf_hub_download

LANGS = ["python", "javascript", "typescript", "go", "rust", "java", "c++", "shell", "sql", "yaml"]
N_TOOL = 300   # last N records of each tool-call file
N_CODE = 150   # code files per language: records [-300:-150]
N_DIFF = 50    # diffs per language: records [-150:-100], disjoint from the code files


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="bench_agent")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    api = HfApi()
    manifest = {"rule": "held-out records; exclude them from the tokenizer corpus", "files": {}}

    def fetch(repo, path, rev):
        return hf_hub_download(repo, path, repo_type="dataset", revision=rev)

    def save(name, docs, sources):
        text = "\n\n".join(docs)
        with open(os.path.join(a.out, f"{name}.txt"), "w", encoding="utf-8") as f:
            f.write(text)
        manifest["files"][name] = {"sources": sources, "docs": len(docs), "bytes": len(text.encode()),
                                   "sha256": hashlib.sha256(text.encode()).hexdigest()}
        print(f"{name:28} {len(docs):4} docs {len(text.encode()):>9} bytes")

    repo = "NousResearch/hermes-function-calling-v1"
    rev = api.dataset_info(repo).sha
    for path, name in [("func-calling.json", "agent_toolcalls_hermes"), ("json-mode-agentic.json", "agent_json_hermes")]:
        sel = json.load(open(fetch(repo, path, rev), encoding="utf-8"))[-N_TOOL:]
        docs = ["\n".join(f"{t['from']}: {t['value']}" for t in d["conversations"]) for d in sel]
        save(name, docs, [{"repo": repo, "revision": rev, "file": path, "ids": [d.get("id") for d in sel]}])

    repo = "Team-ACE/ToolACE"
    rev = api.dataset_info(repo).sha
    data = json.load(open(fetch(repo, "data.json", rev), encoding="utf-8"))
    sel = data[-N_TOOL:]
    docs = [d.get("system", "") + "\n" + "\n".join(f"{t['from']}: {t['value']}" for t in d["conversations"]) for d in sel]
    save("agent_toolcalls_toolace", docs, [{"repo": repo, "revision": rev, "file": "data.json",
                                            "record_index_from": len(data) - N_TOOL, "record_index_to": len(data) - 1}])

    repo = "bigcode/commitpackft"
    rev = api.dataset_info(repo).sha
    diffs, diff_sources = [], []
    for lang in LANGS:
        path = f"data/{lang}/data.jsonl"
        rows = [json.loads(line) for line in open(fetch(repo, path, rev), encoding="utf-8")]
        code = rows[-2 * N_CODE:-N_CODE]
        save(f"code_{lang.replace('+', 'p')}", [r["new_contents"] for r in code],
             [{"repo": repo, "revision": rev, "file": path, "commits": [r["commit"] for r in code]}])
        for r in rows[-N_CODE:-N_CODE + N_DIFF]:
            diffs.append(f"commit {r['commit']}\n{r['message']}\n" + "".join(difflib.unified_diff(
                r["old_contents"].splitlines(True), r["new_contents"].splitlines(True),
                "a/" + r["old_file"], "b/" + r["new_file"])))
        diff_sources.append({"repo": repo, "revision": rev, "file": path,
                             "commits": [r["commit"] for r in rows[-N_CODE:-N_CODE + N_DIFF]]})
    save("agent_diffs_commitpackft", diffs, diff_sources)

    with open(os.path.join(a.out, "MANIFEST.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
