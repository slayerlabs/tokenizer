"""Podział kilku krótkich ciągów na tokeny: pre-tokenizer (kawałki) i wynik końcowy.

  python proby.py nazwa=ścieżka/tokenizer.json [nazwa2=...]

Spacja w wydruku jest pokazana jako ␣. Kodowanie z add_special_tokens=False.
"""
import sys

from tokenizers import Tokenizer

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

TEKSTY = ["1 234 567,89 zł", "1234567", "1234567890", "w 1999 roku"]


def pokaz(s):
    return s.replace(" ", "␣")


def main(specs):
    for spec in specs:
        name, path = spec.split("=", 1)
        tok = Tokenizer.from_file(path)
        print(f"## {name}")
        for t in TEKSTY:
            ids = tok.encode(t, add_special_tokens=False).ids
            pieces = [tok.decode([i], skip_special_tokens=False) for i in ids]
            chunks = []
            if tok.normalizer is not None:
                t_n = tok.normalizer.normalize_str(t)
            else:
                t_n = t
            if tok.pre_tokenizer is not None:
                chunks = [t_n[a:b] for _, (a, b) in tok.pre_tokenizer.pre_tokenize_str(t_n)]
            print(f"  {t!r}: {len(ids)} tok. | " + "|".join(pokaz(p) for p in pieces))
            if chunks:
                print(f"      pre-tokenizer: " + "|".join(pokaz(c) for c in chunks))


if __name__ == "__main__":
    main(sys.argv[1:])
