"""Held-out sample from the same distribution as the v8 corpus, disjoint from it.

Per domain, ~1/50 of the training bytes, taken from files/rows the build never read:
pl/en/math/code: the next file of the same source (fetch() hit its byte cap inside the first files);
agent: records after the ones fetch_agent() consumed (counts from v8_manifest.json).
Output: v8_heldout/<domain>.txt in the corpus format, plus v8_heldout_manifest.json.

usage: python v8_heldout.py fetch | unused <tokenizer.json>...
"""
import hashlib, json, sys, unicodedata
from pathlib import Path

import v8_build as b

OUT = b.HERE / "v8_heldout"
SHARE = 1 / 50
NEXT_FILE = {
    "pl": ("HuggingFaceFW/fineweb-2", "af9c13333eb981300149d5ca60a8e9d659b276b9", "data/pol_Latn/train/001_00002.parquet", "text", None),
    "en": ("HuggingFaceFW/fineweb-edu", "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9", "sample/100BT/012_00000.parquet", "text", None),
    "code": ("codeparrot/github-code-clean", "refs%2Fconvert%2Fparquet", "all-all/partial-train/0005.parquet", "code",
             ("license", {"mit", "apache-2.0", "bsd-3-clause", "bsd-2-clause", "isc", "cc0-1.0", "unlicense"})),
    "math": ("HuggingFaceTB/finemath", "main", "finemath-4plus/train-00022-of-00064.parquet", "text", None),
}


def fetch():
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem
    fs = HfFileSystem()
    OUT.mkdir(exist_ok=True)
    m = json.load(open(b.HERE / "v8_manifest.json"))
    used_files = {s["file"] for d in m["domains"].values() for s in d["sources"]}
    man = {"share_of_training_bytes": SHARE, "domains": {}}
    for dom, (repo, rev, path, col, filt) in NEXT_FILE.items():
        assert path not in used_files, f"{path} was used for training"
        cap = int(m["domains"][dom]["bytes"] * SHARE)
        f = pq.ParquetFile(fs.open(f"datasets/{repo}@{rev}/{path}", "rb", block_size=16 << 20))
        got, n, h = 0, 0, hashlib.sha256()
        with (OUT / f"{dom}.txt").open("w", encoding="utf-8", newline="\n") as w:
            cols = [col] + ([filt[0]] if filt else [])
            for bt in f.iter_batches(batch_size=500, columns=cols):
                texts = bt.column(0).to_pylist()
                keep = bt.column(1).to_pylist() if filt else [None] * len(texts)
                for t, lic in zip(texts, keep):
                    if not t or (filt and lic not in filt[1]):
                        continue
                    rec = unicodedata.normalize("NFC", t) + "\x00\n"
                    w.write(rec); h.update(rec.encode()); got += len(rec.encode()); n += 1
                if got >= cap:
                    break
        man["domains"][dom] = {"repo": repo, "revision": rev, "file": path, "docs": n, "bytes": got, "sha256": h.hexdigest()}
        print("HELDOUT", dom, n, got, flush=True)
    # agent: skip the records fetch_agent() consumed, take the next ones in the same proportion
    srcs = {s["name"]: s for s in m["domains"]["agent"]["sources"]}
    got_all, h = 0, hashlib.sha256()
    parts = []
    with (OUT / "agent.txt").open("w", encoding="utf-8", newline="\n") as w:
        for name, repo, rev, path, kind, cap in b.AGENT:
            skip, want = srcs[name]["docs"], srcs[name]["bytes"] * SHARE
            got, n = 0, 0
            for i, t in enumerate(b._agent_records(fs, repo, rev, path, kind)):
                if i < skip or not t or not t.strip():
                    continue
                rec = unicodedata.normalize("NFC", t.replace("\x00", "")) + "\x00\n"
                w.write(rec); h.update(rec.encode()); got += len(rec.encode()); n += 1
                if got >= want:
                    break
            parts.append({"name": name, "skipped": skip, "docs": n, "bytes": got})
            got_all += got
            print("HELDOUT agent", name, n, got, flush=True)
    man["domains"]["agent"] = {"bytes": got_all, "sha256": h.hexdigest(), "sources": parts}
    json.dump(man, open(b.HERE / "v8_heldout_manifest.json", "w"), indent=1)
    print("HELDOUT-OK", flush=True)


def unused(paths):
    import collections
    from tokenizers import Tokenizer
    docs = []
    for f in sorted(OUT.glob("*.txt")):
        docs += [d for d in f.read_text(encoding="utf-8").split("\x00\n") if d]
    for p in paths:
        t = Tokenizer.from_file(p)
        c = collections.Counter()
        for e in t.encode_batch(docs, add_special_tokens=False):
            c.update(e.ids)
        n = t.get_vocab_size() - 256  # the 256 structural tokens are never produced by plain text
        u = sum(1 for i in range(n) if c[i] == 0)
        print("UNUSED-HELDOUT", Path(p).name, u, round(u / t.get_vocab_size(), 4), flush=True)


if __name__ == "__main__":
    fetch() if sys.argv[1] == "fetch" else unused(sys.argv[2:])
