"""Odtwarza próbki polish-dynaword i SIB-200 z list ID i sprawdza SHA-256 każdego tekstu.

  python zbuduj_probki.py --out dane

Tworzy dane/polish/<źródło>.jsonl (12 plików) i dane/sib200/{pol_Latn,eng_Latn}.jsonl
w formacie {"text": ...}, czyli tym, który czyta pomiar.py. Teksty nie są w repo.
Ogłoszeń BZP ten skrypt nie odtwarza (patrz README.md w tym katalogu).

Wymaga: `datasets` (strumieniowo, pobiera tylko potrzebne fragmenty plików parquet).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys

DYNAWORD = "SlayerLab/polish-dynaword"
DYNAWORD_REV = "49a1df6ead40ccad3972310be63f0eb4c37a57a3"
SIB = "Davlan/sib200"
MAX_CHARS_PER_DOC = 20000  # z jednego dokumentu bierzemy najwyżej tyle znaków
HERE = os.path.dirname(os.path.abspath(__file__))


def sha(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def read_tsv(name):
    with open(os.path.join(HERE, name), encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def write_jsonl(path, texts):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for t in texts:
            f.write(json.dumps({"text": t}, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="dane")
    a = ap.parse_args()
    from datasets import load_dataset

    bad = 0
    rows = read_tsv("dynaword_probki.tsv")
    by_src = {}
    for r in rows:
        by_src.setdefault(r["zrodlo"], []).append(r)
    for src, items in sorted(by_src.items()):
        want = {r["id"]: r for r in items}
        got = {}
        ds = load_dataset(DYNAWORD, data_files=f"data/{src}/{src}.parquet",
                          split="train", streaming=True, revision=DYNAWORD_REV)
        for row in ds:
            if row["id"] in want:
                got[row["id"]] = str(row.get("text") or "")[:MAX_CHARS_PER_DOC]
                if len(got) == len(want):
                    break
        texts = []
        for r in sorted(items, key=lambda r: int(r["lp"])):
            t = got.get(r["id"])
            if t is None or sha(t) != r["sha256_tekstu"]:
                bad += 1
                print(f"! {src} {r['id']}: brak albo inna treść", file=sys.stderr)
                continue
            texts.append(t)
        write_jsonl(os.path.join(a.out, "polish", f"{src}.jsonl"), texts)
        print(f"{src}: {len(texts)}/{len(items)}")

    rows = read_tsv("sib200_index_id.tsv")
    for lang in ("pol_Latn", "eng_Latn"):
        items = sorted((r for r in rows if r["jezyk"] == lang), key=lambda r: int(r["lp"]))
        ds = load_dataset(SIB, lang, split="test")
        by_id = {int(x["index_id"]): x["text"] for x in ds}
        texts = []
        for r in items:
            t = by_id.get(int(r["index_id"]))
            if t is None or sha(t) != r["sha256_tekstu"]:
                bad += 1
                print(f"! {lang} {r['index_id']}: brak albo inna treść", file=sys.stderr)
                continue
            texts.append(t)
        write_jsonl(os.path.join(a.out, "sib200", f"{lang}.jsonl"), texts)
        print(f"{lang}: {len(texts)}/{len(items)}")
    print("niezgodnych tekstów:", bad)
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
