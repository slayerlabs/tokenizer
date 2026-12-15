"""13-word overlap between the sampled `train` and the test documents (DESIGN.md decisions 6, 18).

A test document (a body of a test_id / test_ood agent row, a test document of the other sources, or a benchmark
document) that shares any 13-word sequence with the train rows of a mix plan is counted per domain and listed for
removal (`remove`: [split, source, line, body index]; for the benchmark ["bench", "<lang>/<file>", line, 0]).

Words: runs of `\\w` characters after lowercasing (punctuation and whitespace ignored, as in the GPT-3
contamination study). Memory-bounded: the 13-grams of the test side are hashed (64-bit, word hashes combined
polynomially with numpy) into one sorted array with the owning document, then the train rows are streamed and their
13-gram hashes looked up in batches; nothing of the train side is kept. A 64-bit hash collision can only add a
removal, never hide one.

This module reads the test splits by design (that is its job) and prints only counts; the output file holds keys,
never text.

    code/py.sh code/contamination_v6.py --mix work/results/mix/full-3G.json --name full-3G [--bench]
"""
import argparse
import collections
import gzip
import json
import re
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common_v6 as K  # noqa: E402
import mix_v6 as MX  # noqa: E402

N = 13
WORD = re.compile(r"\w+")
ALL_PARTS = ("user", "assistant", "reasoning", "tool_call", "tool_result")
_P = 0x100000001B3  # odd multiplier for the polynomial combination (mod 2**64)


def word_hashes(text):
    import numpy as np
    words = WORD.findall(text.lower())
    if len(words) < N:
        return None
    # Python's str hash is salted per process; train and test are hashed in the same process, so it is consistent
    return np.fromiter((hash(w) & 0xFFFFFFFFFFFFFFFF for w in words), dtype=np.uint64, count=len(words))


def ngram_hashes(text):
    """uint64 array of the 13-gram hashes of a text (empty if fewer than 13 words)."""
    import numpy as np
    w = word_hashes(text)
    if w is None:
        return np.zeros(0, dtype=np.uint64)
    m = len(w) - N + 1
    h = np.zeros(m, dtype=np.uint64)
    with np.errstate(over="ignore"):
        for k in range(N):
            h = h * np.uint64(_P) + w[k:k + m]
    return h


class TestIndex:
    def __init__(self):
        self.keys, self.domains, self.parts = [], [], []
        self.n_docs = collections.Counter()

    def add(self, key, domain, text):
        self.n_docs[domain] += 1
        h = ngram_hashes(text)
        if len(h):
            import numpy as np
            self.parts.append((h, np.full(len(h), len(self.keys), dtype=np.int32)))
        self.keys.append(key)
        self.domains.append(domain)

    def build(self):
        import numpy as np
        if self.parts:
            h = np.concatenate([p[0] for p in self.parts])
            d = np.concatenate([p[1] for p in self.parts])
        else:
            h, d = np.zeros(0, dtype=np.uint64), np.zeros(0, dtype=np.int32)
        self.parts = None
        order = np.argsort(h, kind="stable")
        self.h, self.doc = h[order], d[order]
        del h, d, order
        self.hit = np.zeros(len(self.keys), dtype=bool)

    def lookup(self, hashes):
        import numpy as np
        if not len(hashes) or not len(self.h):
            return
        pos = np.searchsorted(self.h, hashes)
        pos[pos >= len(self.h)] = len(self.h) - 1
        found = self.h[pos] == hashes
        if not found.any():
            return
        for p, x in zip(pos[found], hashes[found]):  # every document owning this hash
            q = p
            while q < len(self.h) and self.h[q] == x:
                self.hit[self.doc[q]] = True
                q += 1


def test_docs(corpus, splits):
    """(key, domain, text) of every test document; reads test splits by design (counts only are printed)."""
    for split in splits:
        for s, i, r in K.iter_rows(corpus, split, final=True):
            for j, (part, text) in enumerate(K.row_texts(s, r, parts=ALL_PARTS)):
                yield [split, s, i, j], K.domain_of(s, K.sub_of(s, r), part), text


def bench_docs(bench_dir, langs):
    for lang in langs:
        for p in sorted((Path(bench_dir) / lang).glob("*.jsonl.gz")):
            name = p.name[:-len(".jsonl.gz")]
            with gzip.open(p, "rt", encoding="utf-8") as f:
                for i, line in enumerate(f):
                    yield ["bench", f"{lang}/{name}", i, 0], f"bench {lang}/{name}", json.loads(line)["text"]


def session_docs(path):
    """External sessions (`sessions.jsonl` of `chatouteval.py prepare`): every message content, tool-call argument
    list and the tool definitions of a session; key ["ext", session id, item index, 0], domain
    "ext <benchmark> <role>"."""
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            j = 0
            for m in json.loads(r["messages"]):
                items = [(m["role"], m.get("content") or "")]
                items += [("tool_call", c["arguments"]) for c in m.get("tool_calls") or []]
                for role, text in items:
                    if text:
                        yield ["ext", r["id"], j, 0], f"ext {r['benchmark']} {role}", text
                    j += 1
            if r["tools"] and r["tools"] != "[]":
                yield ["ext", r["id"], j, 0], f"ext {r['benchmark']} tool definitions", r["tools"]


def train_texts(corpus, mix):
    for s, r, texts in MX.selected(corpus, mix):
        for _, t in texts:
            yield t


def run(test_iter, train_iter, batch=1 << 20):
    import numpy as np
    idx = TestIndex()
    for key, dom, text in test_iter:
        idx.add(key, dom, text)
    idx.build()
    buf, nbuf, n_train = [], 0, 0
    for t in train_iter:
        h = ngram_hashes(t)
        n_train += 1
        if len(h):
            buf.append(h)
            nbuf += len(h)
        if nbuf >= batch:
            idx.lookup(np.unique(np.concatenate(buf)))
            buf, nbuf = [], 0
    if buf:
        idx.lookup(np.unique(np.concatenate(buf)))
    per = collections.defaultdict(lambda: {"docs": 0, "contaminated": 0})
    for k, d in enumerate(idx.domains):
        per[d]["docs"] += 1
        per[d]["contaminated"] += int(idx.hit[k])
    remove = [idx.keys[k] for k in np.flatnonzero(idx.hit)]
    return {"train_texts": n_train, "test_ngrams": int(len(idx.h)), "per_domain": dict(per), "remove": remove}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--mix", required=True, help="mix plan: its selected train rows are the train side")
    ap.add_argument("--name", required=True)
    ap.add_argument("--corpus", default=str(K.CORPUS))
    ap.add_argument("--splits", nargs="*", default=list(K.TEST_SPLITS))
    ap.add_argument("--bench", action="store_true", help="also the external benchmark documents")
    ap.add_argument("--sessions", action="append", default=[], help="also an external sessions file "
                    "(`chatouteval/cache/sessions/<set>/sessions.jsonl`); repeatable")
    args = ap.parse_args()
    corpus = Path(args.corpus).expanduser()
    log = K.RunLog(args.name, "contamination_v6.py", vars(args), corpus)
    plan = json.loads(Path(args.mix).read_text(encoding="utf-8"))
    mix = plan["mix"]
    log.data["mix_selected_keys_blake2b"] = mix["selected_keys_blake2b"]

    def tests():
        yield from test_docs(corpus, args.splits)
        if args.bench:
            import eval_v6 as E
            yield from bench_docs(E.BENCH, E.BENCH_LANGS)
        for path in args.sessions:
            yield from session_docs(path)

    t0 = time.time()
    res = run(tests(), train_texts(corpus, mix))
    out = log.write(K.RESULTS / "contamination" / f"{args.name}.json", n=N, words="lowercased \\w+ runs", **res)
    for d, c in sorted(res["per_domain"].items()):
        print(f"{d:>40}: {c['contaminated']:>7,} of {c['docs']:>8,} documents share a 13-word sequence with train")
    print(f"{len(res['remove']):,} documents to remove; {time.time() - t0:.0f} s, peak RSS {out['peak_rss_gb']} GB")


if __name__ == "__main__":
    main()
