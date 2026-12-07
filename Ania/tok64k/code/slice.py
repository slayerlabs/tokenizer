"""Cut a nested BPE tokenizer (train.py --total > 65536) down to N ids.

BPE learns merges in order, so the first k merges of a long run are exactly the run stopped at k. Ids:
0..65279 bytes+merges, 65280..65535 structural tokens, 65536.. later merges. Cutting keeps ids < N.

usage: python slice.py code/out/nest256.json 131072 [196608 ...]  -> code/out/nest256_128k.json, ...
"""
import hashlib, json, sys
from pathlib import Path

from tokenizers import Tokenizer

BASE = 65280


def cut(src, n):
    j = json.loads(Path(src).read_text(encoding="utf-8"))
    assert n >= 65536
    vocab = {t: i for t, i in j["model"]["vocab"].items() if i < n}
    merges = []
    for m in j["model"]["merges"]:
        a, b = m if isinstance(m, list) else m.split(" ")
        if a + b in vocab:
            assert a in vocab and b in vocab, (a, b)
            merges.append([a, b])
    j["model"] = dict(j["model"], vocab=vocab, merges=merges)
    tk = Tokenizer.from_str(json.dumps(j, ensure_ascii=False))
    assert tk.get_vocab_size() == n, (tk.get_vocab_size(), n)
    return tk


if __name__ == "__main__":
    src = Path(sys.argv[1])
    for n in map(int, sys.argv[2:]):
        out = src.with_name(f"{src.stem}_{n // 1024}k.json")
        cut(src, n).save(str(out))
        print(out.name, n, hashlib.sha256(out.read_bytes()).hexdigest()[:12])
