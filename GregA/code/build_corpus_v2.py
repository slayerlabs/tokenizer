# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "tokenizers==0.22.2",
#     "huggingface_hub==0.36.2",
#     "pyarrow==21.0.0",
#     "zstandard==0.23.0",
# ]
# ///
"""Tokenizer corpus v2 = corpus v1 (linked, unchanged) + general Polish from SpeakLeash + English Wikipedia.

Adds a share of non-agent general Polish and English text.
- `speakleash_pl`: SpeakLeash datasets listed in SPEAKLEASH, documents whose `meta.quality` is HIGH, then 10% of them:
  blake2b-64 of "sl:<dataset>:<line index>" mod 1000 below 100 -> train, 100-101 -> test_id (0.2% of HIGH, disjoint).
  Files come from the public SpeakLeash bucket (BASE below, as in speakleash/config.json of the `speakleash` package);
  each file's ETag, Last-Modified, size and sha256 are recorded, since the bucket has no revisions.
- `wikipedia_en`: wikimedia/wikipedia config 20231101.en at a pinned revision, sampled by parquet row group (1,000
  articles each): blake2b-64 of "wiki:<file>:<row group>" mod 1000 below 20 -> train (about 2% of the articles),
  20 -> test_id. Only the chosen row groups are downloaded.

v1 files are symlinked, so v1 rows and their line indices stay identical (val.json rules carry over).

    uv run code/build_corpus_v2.py   # SpeakLeash files in GREGA_DATA/speakleash-dl
"""
import argparse
import ast
import hashlib
import io
import json
import time
import urllib.parse
import urllib.request
import sys
from pathlib import Path

import pyarrow.parquet as pq
import zstandard
from huggingface_hub import HfApi, HfFileSystem

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_corpus as B  # noqa: E402
import common_v6 as K  # noqa: E402

VERSION = "v2"
BASE = "https://d6t0.c15.e2-2.dev/speakleash-ds-pub/datasets_text/"
SPEAKLEASH = ("plwiki", "plwikisource", "wolne_lektury_corpus", "1000_novels_corpus_CLARIN-PL", "PPC_corpus",
              "open_subtitles_corpus", "news_3_automotive_corpus", "news_4_business_corpus",
              "news_5_lifestyle_corpus", "saos", "ISAP_corpus", "web_dokumenty_prawo_inne",
              "web_dokumenty_prawo_ustawy", "web_dokumenty_prawo_uchwały", "web_dokumenty_prawo_rozporzadzenia",
              "web_dokumenty_prawo_zarzadzenia")
SL_TRAIN, SL_TEST = 100, 102  # per mille of HIGH documents: [0, 100) train, [100, 102) test_id
WIKI_REPO, WIKI_REV, WIKI_CONFIG = "wikimedia/wikipedia", "b04c8d1ceb2f5cd4588862100d08de323dccfbaa", "20231101.en"
WIKI_TRAIN, WIKI_TEST = 20, 21  # per mille of row groups

B.SOURCES["speakleash_pl"] = dict(
    hf_repo="speakleash (S3 bucket, not on Hugging Face)", revision=None, licence="per dataset, see bom.json",
    splits="no splits upstream; HIGH documents hashed: 10% -> train, 0.2% -> test_id",
    rules="Field `text` of each `.jsonl.zst` record as is; `meta` (a Python-literal string) gives quality, title, "
          "url, category. Only `quality == HIGH`. Datasets: " + ", ".join(SPEAKLEASH) + ".")
B.SOURCES["wikipedia_en"] = dict(
    hf_repo=WIKI_REPO, revision=WIKI_REV, licence="CC-BY-SA 3.0, GFDL",
    splits=f"config `{WIKI_CONFIG}`, split train only; row groups hashed: 2% -> train, 0.1% -> test_id",
    rules="Column `text` as is (the article without its title; title and url in meta).")


def bucket(key):
    return int.from_bytes(hashlib.blake2b(key.encode(), digest_size=8).digest(), "big") % 1000


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def head(url):
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "research-script"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return {k: r.headers.get(k) for k in ("ETag", "Last-Modified", "Content-Length")}


def url_of(fname):
    return BASE + urllib.parse.quote(fname)


def read_speakleash(w, dl_dir, datasets=SPEAKLEASH):
    files, stats = {}, w.stats["speakleash_pl/_read"]
    for name in datasets:
        path = dl_dir / f"{name}.jsonl.zst"
        h = head(url_of(path.name))
        assert path.stat().st_size == int(h["Content-Length"]), f"{path} incomplete"
        manifest = dl_dir / f"{name}.manifest"
        files[name] = {"url": url_of(path.name), "etag": h["ETag"], "last_modified": h["Last-Modified"],
                       "bytes": path.stat().st_size, "sha256": sha256(path),
                       "manifest_sha256": sha256(manifest) if manifest.exists() else None,
                       "licence": json.loads(manifest.read_text(encoding="utf-8")).get("license")
                       if manifest.exists() else None}
        with open(path, "rb") as raw:
            text_in = io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(raw), encoding="utf-8")
            for i, line in enumerate(text_in):
                stats[f"{name}:docs"] += 1
                r = json.loads(line)
                meta = r.get("meta") or {}
                if isinstance(meta, str):
                    meta = ast.literal_eval(meta)
                if meta.get("quality") != "HIGH":
                    continue
                stats[f"{name}:high"] += 1
                b = bucket(f"sl:{name}:{i}")
                split = "train" if b < SL_TRAIN else "test_id" if b < SL_TEST else None
                if split is None:
                    continue
                cat = meta.get("category") or {}
                w.write("speakleash_pl", split, f"{name}-{i}", kind="text", text=r["text"], config=name,
                        source_split=None, source_file=path.name, columns=("text",),
                        meta={"dataset": name, "line": i, "title": meta.get("title"), "url": meta.get("url"),
                              "category": max(cat, key=cat.get) if cat else None})
                stats[f"{name}:{split}_rows"] += 1
                stats[f"{name}:{split}_chars"] += len(r["text"])
                del r, meta
        print("speakleash", name, {k: v for k, v in stats.items() if k.startswith(name + ":")}, flush=True)
    return files


def read_wikipedia(w):
    fs, stats = HfFileSystem(), w.stats["wikipedia_en/_read"]
    names = sorted(f for f in HfApi().list_repo_files(WIKI_REPO, repo_type="dataset", revision=WIKI_REV)
                   if f.startswith(WIKI_CONFIG + "/"))
    chosen = {}
    for fname in names:
        with fs.open(f"datasets/{WIKI_REPO}@{WIKI_REV}/{fname}", "rb") as f:
            pf = pq.ParquetFile(f)
            stats["row_groups"] += pf.metadata.num_row_groups
            stats["articles"] += pf.metadata.num_rows
            for g in range(pf.metadata.num_row_groups):
                b = bucket(f"wiki:{fname}:{g}")
                split = "train" if b < WIKI_TRAIN else "test_id" if b < WIKI_TEST else None
                if split is None:
                    continue
                chosen.setdefault(fname, []).append([g, split])
                for d in pf.read_row_group(g, columns=["id", "url", "title", "text"]).to_pylist():
                    w.write("wikipedia_en", split, d["id"], kind="text", text=d["text"], config=WIKI_CONFIG,
                            source_split="train", source_file=fname, columns=("text",),
                            meta={"title": d["title"], "url": d["url"], "row_group": g})
                    stats[f"{split}_rows"] += 1
                    stats[f"{split}_chars"] += len(d["text"])
                stats[f"{split}_row_groups"] += 1
        print("wikipedia", fname, dict(stats), flush=True)
    return chosen


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--base", default=str(K.DATA / "slayer-tokenizer-corpus"))
    ap.add_argument("--out", default=str(K.DATA / "slayer-tokenizer-corpus-v2"))
    ap.add_argument("--speakleash-dir", default=str(K.DATA / "speakleash-dl"))
    ap.add_argument("--only", nargs="*", choices=("speakleash_pl", "wikipedia_en"))
    ap.add_argument("--sl-datasets", nargs="*", default=SPEAKLEASH, help="subset, for smoke tests")
    args = ap.parse_args()
    base, out = Path(args.base).expanduser(), Path(args.out).expanduser()
    for split in ("train", "test_id", "test_ood"):
        (out / "data" / split).mkdir(parents=True, exist_ok=True)
        for p in sorted((base / "data" / split).glob("*.jsonl")):
            link = out / "data" / split / p.name
            if not link.exists():
                link.symlink_to(p)
    w = B.Writer(out)
    t0, seconds, extra = time.time(), {}, {}
    if not args.only or "speakleash_pl" in args.only:
        extra["speakleash_files"] = read_speakleash(w, Path(args.speakleash_dir).expanduser(), args.sl_datasets)
        seconds["speakleash_pl"] = round(time.time() - t0)
    if not args.only or "wikipedia_en" in args.only:
        t1 = time.time()
        extra["wikipedia_row_groups"] = read_wikipedia(w)
        seconds["wikipedia_en"] = round(time.time() - t1)
    w.close()
    base_bom = json.loads((base / "bom.json").read_text(encoding="utf-8"))
    counts = {**base_bom["counts"], **{k: dict(v) for k, v in w.stats.items() if not k.endswith("/_read")}}
    bom = {"version": VERSION, "built": time.strftime("%Y-%m-%d"), "base": str(base),
           "base_bom_sha256": sha256(base / "bom.json"), "template": base_bom["template"],
           "sources": {**base_bom["sources"], "speakleash_pl": B.SOURCES["speakleash_pl"],
                       "wikipedia_en": B.SOURCES["wikipedia_en"]},
           "selection": {"speakleash_pl": {"datasets": SPEAKLEASH, "quality": "HIGH", "train_per_mille": SL_TRAIN,
                                           "test_id_per_mille": SL_TEST - SL_TRAIN, "hash": "blake2b-64 of "
                                           "'sl:<dataset>:<line index>' mod 1000"},
                         "wikipedia_en": {"config": WIKI_CONFIG, "train_per_mille_row_groups": WIKI_TRAIN,
                                          "test_id_per_mille_row_groups": WIKI_TEST - WIKI_TRAIN,
                                          "hash": "blake2b-64 of 'wiki:<file>:<row group>' mod 1000"}},
           "counts": counts,
           "read_stats": {**base_bom["read_stats"],
                          **{k.split("/")[0]: dict(v) for k, v in w.stats.items() if k.endswith("/_read")}},
           "seconds": seconds, **extra,
           "files": {str(p.relative_to(out)): p.stat().st_size for p in sorted((out / "data").rglob("*.jsonl"))}}
    if not args.only:
        (out / "bom.json").write_text(json.dumps(bom, indent=1, ensure_ascii=False), encoding="utf-8")
        B.VERSION = VERSION
        (out / "README.md").write_text(B.readme(bom).replace(
            "Bill of materials (BOM)", "Corpus v1 (symlinked) plus `speakleash_pl` and `wikipedia_en`. Bill of "
            "materials (BOM)").replace("[speakleash (S3 bucket, not on Hugging Face)](https://huggingface.co/datasets/"
            "speakleash (S3 bucket, not on Hugging Face))", f"SpeakLeash bucket `{BASE}`"), encoding="utf-8")
    print(json.dumps({k: v for k, v in w.stats.items()}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
