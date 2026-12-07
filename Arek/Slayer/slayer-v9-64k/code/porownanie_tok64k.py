"""porownanie_tok64k.py — Slayer v9 vs Slayer v8 on the bench files, plus a vocabulary audit.

Bytes per token (UTF-8 bytes of the file / tokens, no BOS) on the agent bench (bench_agent/*.txt, held-out
records, see manifests/bench_agent_manifest.json and code/build_agent_bench.py) and FLORES dev PL/EN; plus the
vocabulary audit: longest token in bytes, tokens that glue a newline to punctuation, tokens that glue a newline to
indentation, and round-trip on every file.
Environment: BENCH_ROOT (folder with bench/flores_{pl,en}.txt and bench_agent/, default "."), V8_TOKENIZER
(default ../slayer-v8-64k/tokenizer.json relative to this folder).
"""
import json
import os
import re
import sys
from pathlib import Path

from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("BENCH_ROOT", "."))
V8 = Path(os.environ.get("V8_TOKENIZER", HERE.parent.parent / "slayer-v8-64k" / "tokenizer.json"))
TOKS = {"v8": V8, "v9": HERE.parent / "tokenizer.json"}
FILES = sorted((ROOT / "bench_agent").glob("*.txt")) + [ROOT / "bench/flores_pl.txt", ROOT / "bench/flores_en.txt"]

BYTE_DEC = {}
_bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
_cs = _bs[:]
_n = 0
for _b in range(256):
    if _b not in _bs:
        _bs.append(_b)
        _cs.append(256 + _n)
        _n += 1
BYTE_DEC = {chr(c): b for b, c in zip(_bs, _cs)}


def token_bytes(tok):
    try:
        return bytes(BYTE_DEC[ch] for ch in tok)
    except KeyError:
        return tok.encode("utf-8")  # added/special tokens are stored as plain text


def audit(tk):
    vocab = tk.get_vocab()
    raw = [token_bytes(t) for t in vocab]
    punct_nl = sum(1 for b in raw if re.search(rb"[^\w\s][\r\n]|[\r\n][^\w\s]", b) and re.search(rb"[\r\n]", b))
    nl_indent = sum(1 for b in raw if re.search(rb"[\r\n][ \t]+", b))
    return {"vocab": len(vocab), "longest_token_bytes": max(map(len, raw)),
            "tokens_punct_and_newline": punct_nl, "tokens_newline_then_indent": nl_indent}


def main():
    tks = {k: Tokenizer.from_file(str(p)) for k, p in TOKS.items()}
    rows = {}
    for f in FILES:
        text = f.read_text(encoding="utf-8")
        nbytes = len(text.encode("utf-8"))
        rows[f.stem] = {}
        for k, tk in tks.items():
            ids = tk.encode(text, add_special_tokens=False).ids
            ok = tk.decode(ids, skip_special_tokens=False) == text
            rows[f.stem][k] = (round(nbytes / len(ids), 3), ok)
    print(f"{'file':28s} {'v8':>7s} {'v9':>7s} {'delta':>7s} lossless")
    for name, r in rows.items():
        a, b = r["v8"][0], r["v9"][0]
        print(f"{name:28s} {a:7.3f} {b:7.3f} {100 * (b / a - 1):+6.1f}% {r['v8'][1]}/{r['v9'][1]}")
    for k, tk in tks.items():
        print(k, json.dumps(audit(tk)))


if __name__ == "__main__":
    sys.exit(main())
