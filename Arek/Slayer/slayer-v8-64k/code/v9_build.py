"""SlayerTok v9 candidate: v8i recipe as the word-level base + SuperBPE-style superword merges,
exported as ONE standard byte-level BPE tokenizer.json (merges in order: base words, then superwords).

Why one file: a byte-level BPE with all 256 bytes in the vocabulary cannot drop characters, and it loads in
any HF-compatible trainer/server. Kacper's two-stage build (fabryka-experiments #58) loses 72 base symbols
(\\r, \\x00..) because stage 2 had no full alphabet; this build seeds stage 2 with every base symbol.

Stage 2 learns merges over the base-token stream of a corpus sample.
PRETOK=isolate (default, v9a-c): newline and digit tokens are isolated; the exported pre-tokenizer isolates the same
  pieces and otherwise applies merges without the base regex (as SuperBPE releases do).
PRETOK=wordrun (v9d+): the exported pre-tokenizer is the base regex with one extra first alternative, a run of up to
  four letter words joined by single spaces. Code, numbers, punctuation and whitespace are cut exactly as in the base,
  so superwords can only form inside such word runs; stage 2 sees the same pieces.

usage (env as for the base, e.g. AGENT=1 EXCLUDE=1 NFD_FRAC=0.15):
  python v9_build.py <base.json> <out_name> [sample_every=6] [max_symbols=6]
"""
import hashlib, json, os, re, sys, time
from pathlib import Path

from tokenizers import Tokenizer, models, trainers

import v8_build as b

HERE = Path(__file__).parent
BASE, NAME = sys.argv[1], sys.argv[2]
EVERY = int(sys.argv[3]) if len(sys.argv) > 3 else 6
MAX_SYM = int(sys.argv[4]) if len(sys.argv) > 4 else 6
TOTAL, N_STRUCT = 65536, 256
OFF = 0x10000  # base id -> one private symbol for stage 2
ISOLATE = r"\s*[\r\n]+|\p{N}{1,3}"  # pieces superwords may not cross (mirrors the base regex alternatives)
MODE = os.environ.get("PRETOK", "isolate")

base_json = json.load(open(BASE, encoding="utf-8"))
bvocab = base_json["model"]["vocab"]
bmerges = [list(m) if isinstance(m, list) else m.split(" ") for m in base_json["model"]["merges"]]
n_base = len(bvocab)
id2tok = {i: t for t, i in bvocab.items()}
base_tk = Tokenizer.from_file(BASE)
iso = re.compile(r"Ċ|č|^[0-9]+$")  # byte-level newline/CR or a digit token
BASE_PAT = base_json["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"]
WORDRUN = r"[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+(?: [\p{L}\p{M}]+){0,3}|" + BASE_PAT


def pretok_json(regex):
    return {"type": "Sequence", "pretokenizers": [
        {"type": "Split", "pattern": {"Regex": regex}, "behavior": "Isolated", "invert": False},
        {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": False}]}


if MODE == "wordrun":
    piece_tk = Tokenizer.from_str(json.dumps(dict(base_json, pre_tokenizer=pretok_json(WORDRUN))))


def pieces(enc):
    """Group base ids by pre-token (word run); only runs of two or more base tokens can merge."""
    cur, wid = [], None
    for i, w in zip(enc.ids, enc.word_ids):
        if w != wid:
            if len(cur) > 1:
                yield "".join(chr(OFF + j) for j in cur)
            cur, wid = [], w
        cur.append(i)
    if len(cur) > 1:
        yield "".join(chr(OFF + j) for j in cur)


def chunks(ids):
    cur = []
    for i in ids:
        t = id2tok.get(i)
        if t is None:
            continue
        if iso.search(t):
            if len(cur) > 1:
                yield "".join(chr(OFF + j) for j in cur)
            cur = []
        else:
            cur.append(i)
    if len(cur) > 1:
        yield "".join(chr(OFF + j) for j in cur)


def stream():
    batch, seen = [], 0
    for k, d in enumerate(b.mixed()):
        if k % EVERY:
            continue
        batch.append(d)
        seen += len(d.encode())
        if len(batch) == 1000:
            yield from encode(batch)
            batch = []
    yield from encode(batch)
    print("STAGE2-SAMPLE-MB", round(seen / 1e6), flush=True)


def encode(batch):
    if MODE == "wordrun":
        for e in piece_tk.encode_batch(batch, add_special_tokens=False):
            yield from pieces(e)
    else:
        for e in base_tk.encode_batch(batch, add_special_tokens=False):
            yield from chunks(e.ids)


t0 = time.time()
n_super = TOTAL - N_STRUCT - n_base
alphabet = [chr(OFF + i) for i in range(n_base)]
st2 = Tokenizer(models.BPE())
trainer = trainers.BpeTrainer(vocab_size=n_base + n_super + 512, initial_alphabet=alphabet, limit_alphabet=n_base,
                              max_token_length=MAX_SYM, min_frequency=2, show_progress=False, special_tokens=[])
st2.train_from_iterator(stream(), trainer=trainer)
s2 = json.loads(st2.to_str())["model"]
s2_merges = [list(m) if isinstance(m, list) else m.split(" ") for m in s2["merges"]]
print("STAGE2-OK merges", len(s2_merges), round(time.time() - t0), "s", flush=True)


def bl(sym):
    return "".join(id2tok[ord(c) - OFF] for c in sym)


vocab = dict(bvocab)
merges = list(bmerges)
skipped = 0
for a, c in s2_merges:
    if len(vocab) >= TOTAL - N_STRUCT:
        break
    A, B = bl(a), bl(c)
    if A not in vocab or B not in vocab:
        skipped += 1
        continue
    R = A + B
    if R in vocab:
        skipped += 1
        continue
    vocab[R] = len(vocab)
    merges.append([A, B])

out = dict(base_json)
out["model"] = dict(base_json["model"], vocab=vocab, merges=merges)
out["added_tokens"] = [dict(t, id=TOTAL - N_STRUCT + k) for k, t in enumerate(base_json["added_tokens"])]
out["pre_tokenizer"] = pretok_json(WORDRUN if MODE == "wordrun" else ISOLATE)
path = HERE / f"{NAME}.json"
path.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")

tk = Tokenizer.from_file(str(path))
probe = ["Zażółć gęślą jaźń\r\n\tdef f(x):\r\n    return x**2  # ok", "a\x00b\x07c\r\n", bytes(range(256)).decode("latin-1")]
probe += [chr(i) for i in range(256)]
bad = sum(tk.decode(tk.encode(s, add_special_tokens=False).ids) != s for s in probe)
print("V9-OK", NAME, "vocab", tk.get_vocab_size(), "base", n_base, "super", len(vocab) - n_base, "skipped", skipped,
      "probe_fail", bad, "sha", hashlib.sha256(path.read_bytes()).hexdigest()[:12], flush=True)
json.dump({"name": NAME, "base": BASE, "base_sha256": hashlib.sha256(Path(BASE).read_bytes()).hexdigest(),
           "stage2_sample_every": EVERY, "max_symbols": MAX_SYM, "pretok": MODE,
           "pretok_regex": WORDRUN if MODE == "wordrun" else ISOLATE, "superwords": len(vocab) - n_base,
           "tokenizer_sha256": hashlib.sha256(path.read_bytes()).hexdigest()},
          open(HERE / f"{NAME}_manifest.json", "w"), indent=1)
