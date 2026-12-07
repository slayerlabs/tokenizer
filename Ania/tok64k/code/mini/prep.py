"""Tokenize the SAME text with one tokenizer for the mini-model comparison.

Train text: a fixed byte budget per domain sampled from corpus/<domain>.txt with a seed that does not depend on the
tokenizer, so every tokenizer sees identical bytes. Validation: bench/data/*.txt grouped by prefix (pl, en, code,
agent, math); bits per byte are computed against the UTF-8 bytes of exactly this text.

usage: python prep.py --tok path/to/tokenizer.json --name arek_v8 [--budget 2e9] [--mix pl=.35,en=.30,code=.18,math=.07,agent=.10]
writes data/<name>/{train.bin, val_<group>.bin, meta.json}
"""
import argparse, hashlib, json, random, sys
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
import train as T  # docs(), parse_mix()

SEP_CANDIDATES = ["<|eot|>", "<|endoftext|>", "</s>", "<|end_of_text|>", "<eos>"]


def text_sample(mix, budget, seed="mini-v1"):
    for dom, share in mix.items():
        pool = (T.CORPUS / f"{dom}.txt").stat().st_size
        cap, p = budget * share, min(1.0, budget * share / pool)
        rng, got = random.Random(f"{seed}:{dom}"), 0
        for d in T.docs(dom):
            if rng.random() < p:
                yield d
                got += len(d.encode())
                if got >= cap:
                    break


def encode_stream(tk, texts, sep, out_path, dtype):
    n_tok = n_bytes = 0
    with open(out_path, "wb") as f:
        batch = []
        def flush():
            nonlocal n_tok
            ids = []
            for e in tk.encode_batch(batch, add_special_tokens=False):
                ids.extend(e.ids)
                ids.append(sep)
            np.asarray(ids, dtype=dtype).tofile(f)
            n_tok += len(ids)
        for t in texts:
            batch.append(t)
            n_bytes += len(t.encode())
            if len(batch) == 2000:
                flush()
                batch = []
        if batch:
            flush()
    return n_tok, n_bytes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tok", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--budget", type=float, default=2e9)
    ap.add_argument("--mix", default="pl=.35,en=.30,code=.18,math=.07,agent=.10")
    ap.add_argument("--val-cap", type=float, default=1e6, help="validation bytes per bench file (first docs)")
    a = ap.parse_args()
    tk = Tokenizer.from_file(a.tok)
    tk.encode_special_tokens = True  # data text never becomes control tokens
    sep = next(tk.token_to_id(s) for s in SEP_CANDIDATES if tk.token_to_id(s) is not None)
    V = tk.get_vocab_size()
    dtype = np.uint16 if V <= 65536 else np.uint32
    out = ROOT / "code" / "mini" / "data" / a.name
    out.mkdir(parents=True, exist_ok=True)
    meta = {"tokenizer": a.tok, "tokenizer_sha256": hashlib.sha256(Path(a.tok).read_bytes()).hexdigest(),
            "vocab": V, "sep": sep, "dtype": np.dtype(dtype).name, "mix": a.mix, "budget": a.budget}
    n_tok, n_bytes = encode_stream(tk, text_sample(T.parse_mix(a.mix), a.budget), sep, out / "train.bin", dtype)
    meta["train"] = {"tokens": n_tok, "bytes": n_bytes}
    print("TRAIN", a.name, n_tok, n_bytes, round(n_bytes / n_tok, 3), flush=True)
    groups = {}
    for f in sorted((ROOT / "bench" / "data").glob("*.txt")):
        groups.setdefault(f.stem.split("_")[0], []).append(f)
    meta["val"] = {}
    for g, files in groups.items():
        texts = []
        for f in files:
            got = 0
            for d in f.read_text(encoding="utf-8").split("\x00\n"):
                if d and got < a.val_cap:
                    texts.append(d)
                    got += len(d.encode())
        n_tok, n_bytes = encode_stream(tk, texts, sep, out / f"val_{g}.bin", dtype)
        meta["val"][g] = {"tokens": n_tok, "bytes": n_bytes, "files": [f.name for f in files]}
        print("VAL", g, n_tok, n_bytes, flush=True)
    (out / "meta.json").write_text(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
