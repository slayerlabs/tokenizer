"""Independent re-count, written separately from bench.py (no shared code), for the numbers we publish.

1. Bytes/token per held-out file and per domain (macro = mean of files, micro = total bytes / total tokens).
2. Vocabulary use on a training-distribution sample: tokens never produced on ~N MB of corpus text are the ones
   a model would never train (glitch-token risk). Bytes that can never appear in UTF-8 (C0, C1, F5-FF) are listed
   apart: their single-byte tokens are dead by definition.

usage: python crosscheck.py bench2 tok.json [tok.json ...]  [--corpus-mb 200]
"""
import argparse, json, random
from pathlib import Path

from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent.parent
NEVER_UTF8 = {0xC0, 0xC1} | set(range(0xF5, 0x100))


def docs(path):
    return [d for d in path.read_text(encoding="utf-8").split("\x00\n") if d]


def bytes_per_token(tk, bench):
    files = {}
    for f in sorted((ROOT / bench / "data").glob("*.txt")):
        ds = docs(f)
        n_tok = sum(len(e.ids) for e in tk.encode_batch(ds, add_special_tokens=False))
        files[f.stem] = (sum(len(d.encode()) for d in ds), n_tok)
    dom = {}
    for name, (b, t) in files.items():
        dom.setdefault(name.split("_")[0], []).append((b, t))
    out = {}
    for d, xs in dom.items():
        out[d] = {"macro": sum(b / t for b, t in xs) / len(xs), "micro": sum(b for b, _ in xs) / sum(t for _, t in xs)}
    return files, out


def corpus_sample(mb, seed=5):
    rng, out = random.Random(seed), []
    for dom, share in {"pl": .35, "en": .30, "code": .18, "math": .07, "agent": .10}.items():
        got = 0
        with (ROOT / "corpus" / f"{dom}.txt").open(encoding="utf-8") as fh:
            buf = []
            for line in fh:
                if line.endswith("\x00\n"):
                    buf.append(line[:-2])
                    d = "".join(buf)
                    buf = []
                    if rng.random() < 0.05:
                        out.append(d)
                        got += len(d.encode())
                        if got > mb * 1e6 * share:
                            break
                else:
                    buf.append(line)
    return out


def usage(tk, sample):
    seen = set()
    for e in tk.encode_batch(sample, add_special_tokens=False):
        seen.update(e.ids)
    special = {t.content for t in tk.get_added_tokens_decoder().values()}
    vocab = {i: s for s, i in tk.get_vocab(with_added_tokens=False).items() if s not in special}
    from train import _byte_alphabet
    sym = {c: b for b, c in enumerate(_byte_alphabet())}
    never = [i for i, s in vocab.items() if i not in seen]
    by_def = [i for i in never if len(vocab[i]) == 1 and sym.get(vocab[i]) in NEVER_UTF8]
    return {"vocab": len(vocab), "never_used": len(never), "dead_by_definition": len(by_def),
            "examples": [bytes(sym[c] for c in vocab[i]).decode("utf-8", "replace") for i in never if i not in by_def][:25]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bench")
    ap.add_argument("toks", nargs="+")
    ap.add_argument("--corpus-mb", type=float, default=200)
    a = ap.parse_args()
    import sys
    sys.path.insert(0, str(ROOT / "code"))
    sample = corpus_sample(a.corpus_mb)
    print(f"corpus sample: {len(sample)} docs, {sum(len(d.encode()) for d in sample) / 1e6:.0f} MB")
    for p in a.toks:
        tk = Tokenizer.from_file(p)
        tk.encode_special_tokens = True
        files, dom = bytes_per_token(tk, a.bench)
        print(Path(p).name, json.dumps({d: {k: round(v, 3) for k, v in x.items()} for d, x in dom.items()}))
        print("  usage", json.dumps(usage(tk, sample), ensure_ascii=False))


if __name__ == "__main__":
    main()
