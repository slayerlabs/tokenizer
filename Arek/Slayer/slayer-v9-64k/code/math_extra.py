"""Extra math text for the Slayer v9 tokenizer corpus, and the math.txt that the build reads.

math_extra.txt: FineMath-4plus files 00042-00043 (pinned revision), up to 130e6 bytes. Files 00040 and 00050 stay out
of the corpus: they are the dev and final test sets of the math domain.
math.txt = math.txt of the v8 corpus + math_extra.txt (pl, en, code and agent are the v8 files unchanged).

    python math_extra.py fetch  <out_dir>
    python math_extra.py corpus <v8_corpus_dir> <out_dir>   # -> <out_dir>/v9_corpus/{pl,en,code,agent,math}.txt
"""
import os, sys, unicodedata
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

FMATH = ("HuggingFaceTB/finemath", "e92b25a616738fe95dc186b64dfb19f9c8525594")
FILES = ("finemath-4plus/train-00042-of-00064.parquet", "finemath-4plus/train-00043-of-00064.parquet")
CAP = 130e6


def clean(t):
    return unicodedata.normalize("NFC", (t or "").replace("\x00", "")).strip()


def rows(repo, rev, path, cols):
    f = pq.ParquetFile(HfFileSystem(token=False).open(f"datasets/{repo}@{rev}/{path}", "rb", block_size=16 << 20))
    for g in range(f.num_row_groups):
        yield from f.read_row_group(g, columns=cols).to_pylist()


def fetch(out):
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(out / "math_extra.txt", "w", encoding="utf-8", newline="\n") as w:
        for f in FILES:
            for r in rows(*FMATH, f, ["text"]):
                t = clean(r["text"])
                if t:
                    w.write(t + "\x00\n")
                    n += len(t.encode())
                if n >= CAP:
                    break
    print("math_extra bytes", n)


def corpus(v8, out):
    dst = out / "v9_corpus"
    dst.mkdir(parents=True, exist_ok=True)
    for d in ("pl", "en", "code", "agent"):
        if not (dst / f"{d}.txt").exists():
            os.symlink((v8 / f"{d}.txt").resolve(), dst / f"{d}.txt")
    with open(dst / "math.txt", "wb") as w:
        for src in (v8 / "math.txt", out / "math_extra.txt"):
            with open(src, "rb") as r:
                while b := r.read(1 << 24):
                    w.write(b)
    print("math.txt bytes", (dst / "math.txt").stat().st_size)


if __name__ == "__main__":
    if sys.argv[1] == "fetch":
        fetch(Path(sys.argv[2]))
    else:
        corpus(Path(sys.argv[2]), Path(sys.argv[3]))
