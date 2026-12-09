"""build_dev_extra.py — two extra dev domains for tokenizer selection: math and real user prompts.

- math: FineMath 4+ `finemath-4plus/train-00040-of-00064.parquet` (no tokenizer corpus or A/B training uses shard 40);
- prompts_pl / prompts_en: first user turn of WildChat-1M conversations from `data/train-00013..00011-of-00014`
  (read in that order until the targets are met), by the dataset's `language` field, deduplicated, 1-4000 characters.
  Reserved for dev: these WildChat files must not enter any tokenizer or A/B training corpus.
Range reads only (HfFileSystem), no full downloads. Writes <domain>.txt (documents separated by "\\x00\\n") and
manifest.json with revisions, files, rows read, documents, bytes and sha256.
"""
import hashlib
import json
import os
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import HfApi, HfFileSystem

HERE = Path(os.environ.get("BENCH_ROOT", ".")) / "dev_extra"  # output folder read by wybor_v9.py --dev2
HERE.mkdir(parents=True, exist_ok=True)
SEP = "\x00\n"
FMATH = ("HuggingFaceTB/finemath", "finemath-4plus/train-00040-of-00064.parquet", 2_500_000)
WCHAT = ("allenai/WildChat-1M", [f"data/train-{i:05d}-of-00014.parquet" for i in (13, 12, 11)])
PROMPT_TARGET = {"Polish": 400_000, "English": 1_500_000}


def open_pq(repo, file, rev):
    return pq.ParquetFile(HfFileSystem().open(f"datasets/{repo}@{rev}/{file}", "rb", block_size=8 << 20))


def write(name, docs, src, manifest):
    data = SEP.join(docs).encode("utf-8")
    (HERE / f"{name}.txt").write_bytes(data)
    manifest[name] = {"documents": len(docs), "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(), **src}
    print(f"{name:11s} {len(docs):6d} docs {len(data):>10,d} B {manifest[name]['sha256'][:12]}")


def main():
    api, manifest = HfApi(), {}
    rev = api.dataset_info(FMATH[0]).sha
    pf, docs, size, rows = open_pq(FMATH[0], FMATH[1], rev), [], 0, 0
    for rg in range(pf.num_row_groups):
        for t in pf.read_row_group(rg, columns=["text"]).column("text").to_pylist():
            rows += 1
            if t and "\x00" not in t:
                docs.append(t)
                size += len(t.encode()) + 2
            if size >= FMATH[2]:
                break
        if size >= FMATH[2]:
            break
    write("math", docs, {"repo": FMATH[0], "revision": rev, "file": FMATH[1], "rows_read": rows}, manifest)

    rev = api.dataset_info(WCHAT[0]).sha
    got = {lang: ([], 0, set()) for lang in PROMPT_TARGET}
    rows, used = {}, []
    done = lambda: all(got[l][1] >= PROMPT_TARGET[l] for l in got)
    for file in WCHAT[1]:
        if done():
            break
        pf, used = open_pq(WCHAT[0], file, rev), used + [file]
        rows[file] = 0
        for rg in range(pf.num_row_groups):
            tab = pf.read_row_group(rg, columns=["conversation", "language"])
            for conv, lang in zip(tab.column("conversation").to_pylist(), tab.column("language").to_pylist()):
                rows[file] += 1
                if lang not in got or got[lang][1] >= PROMPT_TARGET[lang]:
                    continue
                lst, size, seen = got[lang]
                first = next((m.get("content") for m in conv if m.get("role") == "user"), None)
                if not first or "\x00" in first or not 1 <= len(first) <= 4000 or first in seen:
                    continue
                seen.add(first)
                lst.append(first)
                got[lang] = (lst, size + len(first.encode()) + 2, seen)
            if done():
                break
    for lang, short in (("Polish", "prompts_pl"), ("English", "prompts_en")):
        write(short, got[lang][0], {"repo": WCHAT[0], "revision": rev, "files": used, "rows_read": rows,
                                    "filter": f"language == {lang}, first user turn, dedup, 1-4000 chars"}, manifest)
    (HERE / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
