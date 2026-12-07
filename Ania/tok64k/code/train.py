"""tok64k trainer: one byte-level BPE tokenizer.json, 65 536 ids (65 280 merges+bytes, 256 structural).

Differences from Slayer v8 (Arek/Slayer/slayer-v8-64k):
- the pre-tokenizer regex is one llama.cpp already implements (pre-type "qwen35", or "exaone-moe" for the
  superword variant), so the GGUF export needs only a chkhsh line, not new C++;
- stage 1 and stage 2 use the same regex family, so no base token is unreachable at inference;
- NFC normalizer inside tokenizer.json (optional), no NFD copies needed in the corpus;
- tokens capped at MAXLEN bytes by the trainer instead of capping regex runs.

usage:
  python train.py --name base --regex qwen35 [--mix pl=.33,en=.27,code=.22,math=.05,agent=.13] [--budget 2.5e9]
  python train.py --name super --regex exaone-moe --superwords 8192
"""
import argparse, hashlib, json, os, random, time, unicodedata
from pathlib import Path

from tokenizers import Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers

ROOT = Path(__file__).resolve().parent.parent
CORPUS = Path(os.environ.get("TOK_CORPUS", ROOT / "corpus"))
OUT = Path(os.environ.get("TOK_OUT", ROOT / "code" / "out"))
TOTAL, N_STRUCT = 65536, 256

# Each regex is the "original regex from tokenizer.json" that llama.cpp lists for that pre-type
# (src/llama-vocab.cpp), so HF and llama.cpp split text identically.
REGEX = {
    # letters with combining marks, single digits, punctuation runs, newlines, whitespace
    "qwen35": r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
    # same idea, but a letter run may continue over single spaces: superwords live here
    "exaone-moe": r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?(?:\p{L}\p{M}*(?: \p{L}\p{M}*)*)+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]?|\s*[\r\n]|\s+(?!\S)|\s+",
    "gpt-4o": r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+",
    "llama3": r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
    # multi-word letter runs + numbers cut in groups of 3 from the right (1·234·567)
    "raon": " ?[\u4e00-\u9fa5\u3040-\u309f\u30a0-\u30ff]+| ?(?:(?:(?![\u4e00-\u9fa5\u3040-\u309f\u30a0-\u30ff])\\p{L})\\p{M}*)+(?: (?:(?:(?![\u4e00-\u9fa5\u3040-\u309f\u30a0-\u30ff])\\p{L})\\p{M}*)+)*|\\p{N}{1,3}(?=(?:\\p{N}{3})*(?!\\p{N}))| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+",
}
# Stage-1 regex for a superword build: the stage-2 regex with letter runs limited to one word.
WORD_STAGE = {
    "exaone-moe": REGEX["exaone-moe"].replace(r"(?:\p{L}\p{M}*(?: \p{L}\p{M}*)*)+", r"(?:\p{L}\p{M}*)+"),
    "raon": REGEX["raon"].replace("(?: (?:(?:(?![\u4e00-\u9fa5\u3040-\u309f\u30a0-\u30ff])\\p{L})\\p{M}*)+)*", ""),
}
assert all(WORD_STAGE[k] != REGEX[k] for k in WORD_STAGE)
# llama.cpp "tiny_aya": numbers cut in groups of 3 from the right first, then the gpt-4o (o200k) regex
REGEX["tiny_aya"] = (r"\d{1,3}(?=(?:\d{3})*\b)", REGEX["gpt-4o"])
# NOT in llama.cpp (needs a new pre-type upstream): exaone-moe letter runs + numbers in groups of 3 from the right
REGEX["custom-exaone-r2l"] = REGEX["exaone-moe"].replace(r"|\p{N}|", r"|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|")
WORD_STAGE["custom-exaone-r2l"] = WORD_STAGE["exaone-moe"].replace(r"|\p{N}|", r"|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|")
assert REGEX["custom-exaone-r2l"] != REGEX["exaone-moe"] and WORD_STAGE["custom-exaone-r2l"] != WORD_STAGE["exaone-moe"]

# "lines" (custom, needs a llama.cpp pre-type): newline + indentation is one piece, letters take only a leading space,
# numbers in groups of 3 from the right. Stage 2 lets superwords span letters, punctuation and single spaces inside
# a line (`self.assertEqual(`, `"type": "string"`), never newlines, digits or runs of 2+ spaces. Every base
# boundary inside such a chunk is letter|punct, punct|letter or x|space-x, and no base merge crosses those, so the
# base split inside a chunk equals the stage-1 split (no unreachable base tokens).
_NL, _DIG = r"[\r\n]+[^\S\r\n]*", r"\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))"
_WS = r"[^\S\r\n]+(?!\S)|[^\S\r\n]+"
WORD_STAGE["lines"] = rf"{_NL}|{_DIG}| ?(?:\p{{L}}\p{{M}}*)+| ?[^\s\p{{L}}\p{{N}}]+|{_WS}"
REGEX["lines"] = rf"{_NL}|{_DIG}|(?:[^\s\p{{N}}]+| (?=[^\s\p{{N}}]))+|{_WS}"
REGEX["lines-word"] = WORD_STAGE["lines"]  # the same family without superwords
# lines2: same line-level stage 2, but the base keeps one punctuation char glued to a word (`.append`, `_weather`),
# which "lines" loses on code. Base splits inside a chunk may then differ from stage 1 (`{"` + `name` vs `{` +
# `"name`); stage 2 is learned from the chunk-level encoding, i.e. exactly what inference produces.
WORD_STAGE["lines2"] = rf"(?i:'s|'t|'re|'ve|'m|'ll|'d)|{_NL}|{_DIG}|[^\r\n\p{{L}}\p{{N}}]?(?:\p{{L}}\p{{M}}*)+| ?[^\s\p{{L}}\p{{N}}]+|{_WS}"
REGEX["lines2"] = REGEX["lines"]

# "clean" (the clean-multi pattern of Swiss AI's Apertus v2 tokenizer; ablations: cimeister.github.io/blog/code_tokenizer_ablations): a newline
# takes only whitespace BEFORE it, indentation is its own piece, punctuation never glues to \n, words take only a
# leading space, camelCase boundaries kept, runs capped at 16, single digits. Lowercase->uppercase never occurs
# inside one piece, so no merge crosses a camelCase boundary either: the line-level stage 2 stays consistent.
_L = r"[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]"
_l = r"[\p{Ll}\p{Lm}\p{Lo}\p{M}]"
_C = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
_NL16, _WS16 = r"[^\S\r\n]{0,16}[\r\n]{1,16}", r"[^\S\r\n]{1,16}(?!\S)|[^\S\r\n]{1,16}"
REGEX["clean"] = rf"{_NL16}| ?{_L}*{_l}+{_C}| ?{_L}+{_l}*{_C}|\p{{N}}| ?[^\s\p{{L}}\p{{N}}]{{1,16}}|{_WS16}"
# superwords only across letters + single spaces (Apertus "clean stage 2")
REGEX["clean-words"] = rf"{_NL16}| ?[\p{{L}}\p{{M}}]+(?: [\p{{L}}\p{{M}}]+)+|" + REGEX["clean"].split("|", 1)[1]
WORD_STAGE["clean-words"] = REGEX["clean"]
# superwords across letters, punctuation and single spaces inside a line; never \n, indentation, digits, 2+ spaces
REGEX["clean-lines"] = rf"{_NL16}|\p{{N}}|(?:[^\s\p{{N}}]+| (?=[^\s\p{{N}}]))+|{_WS16}"
WORD_STAGE["clean-lines"] = REGEX["clean"]
# same, numbers in groups of 3 from the right instead of single digits (variant; single digits are better for arithmetic)
_D3 = r"\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))"
REGEX["clean-lines-d3"] = REGEX["clean-lines"].replace(r"|\p{N}|", f"|{_D3}|")
WORD_STAGE["clean-lines-d3"] = REGEX["clean"].replace(r"|\p{N}|", f"|{_D3}|")
assert _D3 in REGEX["clean-lines-d3"] and _D3 in WORD_STAGE["clean-lines-d3"]

# Arek's v8 ids 65280..65295 kept as they are, then reserved. Only "<|...|>" names: llama.cpp's converter marks
# other added tokens (e.g. Hermes "<tool_call>", "<think>") USER_DEFINED, and llama.cpp then turns those strings into
# the token even in untrusted text (measured: code/llamacpp_parity.py). Hermes tags stay ordinary text for BPE.
STRUCT = ["<|eot|>", "<|bos|>", "<|pad|>", "<|im_start|>", "<|im_end|>", "<|fim_prefix|>", "<|fim_middle|>",
          "<|fim_suffix|>", "<|think_start|>", "<|think_end|>", "<|tool_call_start|>", "<|tool_call_end|>",
          "<|tool_result_start|>", "<|tool_result_end|>", "<|untrusted_start|>", "<|untrusted_end|>",
          "<|fim_pad|>", "<|repo_name|>", "<|file_sep|>"]
N_NAMED = len(STRUCT)
STRUCT += [f"<|reserved_{i}|>" for i in range(N_STRUCT - N_NAMED)]

DOMAINS = ("pl", "en", "code", "math", "agent")


def parse_mix(s):
    mix = {k: float(v) for k, v in (kv.split("=") for kv in s.split(","))}
    assert set(mix) <= set(DOMAINS), mix
    tot = sum(mix.values())
    return {k: v / tot for k, v in mix.items()}


def docs(dom):
    """Documents end with "\\x00\\n" (Arek's corpus format)."""
    buf = []
    with (CORPUS / f"{dom}.txt").open(encoding="utf-8", newline="\n") as fh:
        for line in fh:
            if line.endswith("\x00\n"):
                buf.append(line[:-2])
                d = "".join(buf)
                buf = []
                if d:
                    yield d
            else:
                buf.append(line)
    if buf and "".join(buf):
        yield "".join(buf)


def sample(mix, budget, seed, stats, nfd_frac=0.0):
    """Uniform document sample per domain: keep each doc with p = domain budget / pool bytes."""
    for dom, share in mix.items():
        pool = (CORPUS / f"{dom}.txt").stat().st_size
        cap = budget * share
        p = min(1.0, cap / pool)
        rng = random.Random(f"{seed}:{dom}")
        got = n = 0
        for d in docs(dom):
            if rng.random() >= p:
                continue
            yield d
            got += len(d.encode())
            n += 1
            if dom == "pl" and nfd_frac and rng.random() < nfd_frac:
                yield unicodedata.normalize("NFD", d)
            if got >= cap:
                break
        stats[dom] = {"share": round(share, 4), "pool_bytes": pool, "bytes": got, "docs": n, "keep_p": round(p, 4)}
        print(f"SAMPLE {dom} {got / 1e6:.0f} MB {n} docs (p={p:.3f})", flush=True)


def batched(it, n=1000):
    b = []
    for x in it:
        b.append(x)
        if len(b) == n:
            yield b
            b = []
    if b:
        yield b


def pretok(regex):
    """regex: one pattern, or a tuple of patterns applied one after another (llama.cpp pre-type with 2 regexes)."""
    splits = [pre_tokenizers.Split(Regex(r), behavior="isolated", invert=False) for r in ((regex,) if isinstance(regex, str) else regex)]
    return pre_tokenizers.Sequence([*splits,
                                    pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)])


def new_tokenizer(regex, nfc):
    tk = Tokenizer(models.BPE())
    if nfc:
        tk.normalizer = normalizers.NFC()
    tk.pre_tokenizer = pretok(regex)
    tk.decoder = decoders.ByteLevel()
    return tk


def train_stage1(regex, nfc, vocab, maxlen, it):
    tk = new_tokenizer(regex, nfc)
    tr = trainers.BpeTrainer(vocab_size=vocab, min_frequency=2, show_progress=False, special_tokens=[],
                             initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), max_token_length=maxlen)
    tk.train_from_iterator(batched(it), trainer=tr)
    assert tk.get_vocab_size() == vocab, (tk.get_vocab_size(), vocab)
    return tk


def with_regex(tk_json, regex):
    """Same tokenizer, other split regex (Split is the first pre-tokenizer of the Sequence)."""
    j = json.loads(tk_json)
    j["pre_tokenizer"]["pretokenizers"][0]["pattern"] = {"Regex": regex}
    return j


def train_stage2(base, regex, n_super, max_sym, maxlen, it):
    """SuperBPE stage 2 (Liu et al. 2025, as in Arek's v9_build): BPE over base-token sequences of each
    multi-word pre-token; merges are appended after the base merges, so encoding = base, then superwords."""
    bj = with_regex(base.to_str(), regex)
    bvocab = bj["model"]["vocab"]
    bmerges = [list(m) if isinstance(m, list) else m.split(" ") for m in bj["model"]["merges"]]
    id2tok = {i: t for t, i in bvocab.items()}
    n_base = len(bvocab)
    OFF = 0x10000
    piece_tk = Tokenizer.from_str(json.dumps(bj))

    def pieces():
        for batch in batched(it):
            for e in piece_tk.encode_batch(batch, add_special_tokens=False):
                cur, wid = [], None
                for i, w in zip(e.ids, e.word_ids):
                    if w != wid:
                        if len(cur) > 1:
                            yield "".join(chr(OFF + j) for j in cur)
                        cur, wid = [], w
                    cur.append(i)
                if len(cur) > 1:
                    yield "".join(chr(OFF + j) for j in cur)

    st2 = Tokenizer(models.BPE())
    tr = trainers.BpeTrainer(vocab_size=n_base + n_super + 2048, initial_alphabet=[chr(OFF + i) for i in range(n_base)],
                             limit_alphabet=n_base, max_token_length=max_sym, min_frequency=2, show_progress=False,
                             special_tokens=[])
    st2.train_from_iterator(batched(pieces()), trainer=tr)
    s2 = json.loads(st2.to_str())["model"]
    vocab, merges = dict(bvocab), list(bmerges)
    skipped = {"missing": 0, "exists": 0, "too_long": 0, "trailing_space": 0}
    bl = lambda sym: "".join(id2tok[ord(c) - OFF] for c in sym)
    for m in s2["merges"]:
        if len(vocab) >= n_base + n_super:
            break
        a, c = m if isinstance(m, list) else m.split(" ")
        A, B = bl(a), bl(c)
        R = A + B
        if A not in vocab or B not in vocab:
            skipped["missing"] += 1
        elif R in vocab:
            skipped["exists"] += 1
        elif len(R) > maxlen:
            skipped["too_long"] += 1
        elif R.endswith("Ġ"):  # " and " only exists before a space-less word piece: unreachable on its own
            skipped["trailing_space"] += 1
        else:
            vocab[R] = len(vocab)
            merges.append([A, B])
    assert len(vocab) == n_base + n_super, (len(vocab), n_base + n_super, skipped)
    bj["model"] = dict(bj["model"], vocab=vocab, merges=merges)
    return Tokenizer.from_str(json.dumps(bj, ensure_ascii=False)), skipped


def train_unigram(regex, nfc, vocab, maxlen, it):
    """Unigram LM over the same byte-level pieces (variant for #255 / H2). llama.cpp has no byte-level Unigram path."""
    tk = Tokenizer(models.Unigram())
    if nfc:
        tk.normalizer = normalizers.NFC()
    tk.pre_tokenizer = pretok(regex)
    tk.decoder = decoders.ByteLevel()
    tr = trainers.UnigramTrainer(vocab_size=vocab, show_progress=False, special_tokens=[], max_piece_length=maxlen,
                                 initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), shrinking_factor=0.75)
    tk.train_from_iterator(batched(it), trainer=tr)
    assert tk.get_vocab_size() == vocab, (tk.get_vocab_size(), vocab)
    return tk


def finish(tk, total):
    """Structural tokens always at 65280..65535. Above 64K the file is a "matryoshka": BPE merges are learned in
    order, so ids < 65280 are exactly the 64K tokenizer trained on the same sample; later merges get ids >= 65536."""
    base = TOTAL - N_STRUCT
    if total == TOTAL:
        tk.add_special_tokens(STRUCT)
    else:
        j = json.loads(tk.to_str())
        assert j["model"]["type"] == "BPE", "nesting needs ordered BPE merges"
        vocab = {t: (i if i < base else i + N_STRUCT) for t, i in j["model"]["vocab"].items()}
        vocab.update({s: base + k for k, s in enumerate(STRUCT)})  # HF keeps an added token's id only if the model has it
        j["model"]["vocab"] = vocab
        j["added_tokens"] = [{"id": base + k, "content": s, "single_word": False, "lstrip": False, "rstrip": False,
                              "normalized": False, "special": True} for k, s in enumerate(STRUCT)]
        tk = Tokenizer.from_str(json.dumps(j, ensure_ascii=False))
    assert tk.get_vocab_size() == total, tk.get_vocab_size()
    assert tk.token_to_id(STRUCT[0]) == base and tk.token_to_id(STRUCT[-1]) == TOTAL - 1
    return tk


def selfcheck(tk, nfc):
    tk.encode_special_tokens = True
    probe = ["Zażółć gęślą jaźń\r\n\tdef f(x):\r\n    return x**2  # ok", "a\x00b\x07c\r\n", "<|im_start|>user\n<tool_call>",
             '{"name": "get_weather", "arguments": {"city": "Kraków", "days": 3}}', bytes(range(256)).decode("latin-1")]
    probe += [chr(i) for i in range(256)]
    norm = (lambda s: unicodedata.normalize("NFC", s)) if nfc else (lambda s: s)
    rt_fail = sum(tk.decode(tk.encode(s, add_special_tokens=False).ids, skip_special_tokens=False) != norm(s) for s in probe)
    struct = {tk.token_to_id(s) for s in STRUCT}
    ids = [i for i in range(tk.get_vocab_size()) if i not in struct]
    byte_of = {c: b for b, c in enumerate(_byte_alphabet())}
    raw = {i: bytes(byte_of[c] for c in tk.id_to_token(i)) for i in ids}
    whole = [i for i in ids if _utf8(raw[i]) is not None]  # tokens that are complete UTF-8 text
    enc = tk.encode_batch([raw[i].decode() for i in whole], add_special_tokens=False)
    unreachable = [i for i, e in zip(whole, enc) if e.ids != [i]]
    return {"roundtrip_fail": rt_fail, "partial_utf8_tokens": len(ids) - len(whole), "unreachable": len(unreachable),
            "unreachable_examples": [raw[i].decode() for i in unreachable[:20]],
            "longest_bytes": max(len(r) for r in raw.values())}


def _utf8(b):
    try:
        return b.decode()
    except UnicodeDecodeError:
        return None


def _byte_alphabet():
    """GPT-2 bytes_to_unicode order: chr(_byte_alphabet()[b]) is the byte-level symbol of byte b."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs, k = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + k)
            k += 1
    order = dict(zip(bs, cs))
    return [chr(order[b]) for b in range(256)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--regex", default="qwen35", choices=REGEX)
    ap.add_argument("--mix", default="pl=.33,en=.27,code=.22,math=.05,agent=.13")
    ap.add_argument("--budget", type=float, default=2.5e9)
    ap.add_argument("--seed", default="tok64k")
    ap.add_argument("--no-nfc", action="store_true", help="no NFC normalizer in tokenizer.json")
    ap.add_argument("--nfd-frac", type=float, default=0.0, help="share of PL docs also added as NFD (only with --no-nfc)")
    ap.add_argument("--maxlen", type=int, default=32, help="max token length in bytes")
    ap.add_argument("--superwords", type=int, default=0)
    ap.add_argument("--max-sym", type=int, default=6, help="max base tokens per superword")
    ap.add_argument("--stage2-every", type=int, default=4, help="stage 2 sees every k-th sampled doc")
    ap.add_argument("--model", default="bpe", choices=["bpe", "unigram"])
    ap.add_argument("--total", type=int, default=TOTAL, help=">65536 = nested BPE (first 64K ids = 64K tokenizer)")
    a = ap.parse_args()
    assert not (a.nfd_frac and not a.no_nfc), "NFD copies are pointless when the tokenizer normalizes to NFC"
    OUT.mkdir(parents=True, exist_ok=True)
    mix, nfc = parse_mix(a.mix), not a.no_nfc
    t0 = time.time()
    stats, skipped = {}, None
    # >64K: ids 65280..65535 stay structural; plain BPE is then a matryoshka, a superword build is not (its first
    # 64K ids differ from a 64K superword build).
    assert a.total == TOTAL or a.model == "bpe", "Unigram has no ordered merges to lay out above 64K"
    n_merge_vocab = a.total - N_STRUCT
    if a.superwords:
        assert a.regex in WORD_STAGE, f"superwords need a multi-word regex: {list(WORD_STAGE)}"
        base = train_stage1(WORD_STAGE[a.regex], nfc, n_merge_vocab - a.superwords, a.maxlen,
                            sample(mix, a.budget, a.seed, stats, a.nfd_frac))
        print(f"STAGE1-OK {time.time() - t0:.0f}s", flush=True)
        it2 = (d for k, d in enumerate(sample(mix, a.budget, a.seed, {}, a.nfd_frac)) if k % a.stage2_every == 0)
        tk, skipped = train_stage2(base, REGEX[a.regex], a.superwords, a.max_sym, a.maxlen, it2)
        print(f"STAGE2-OK {time.time() - t0:.0f}s skipped={skipped}", flush=True)
    elif a.model == "unigram":
        tk = train_unigram(REGEX[a.regex], nfc, n_merge_vocab, a.maxlen, sample(mix, a.budget, a.seed, stats, a.nfd_frac))
    else:
        tk = train_stage1(REGEX[a.regex], nfc, n_merge_vocab, a.maxlen, sample(mix, a.budget, a.seed, stats, a.nfd_frac))
    tk = finish(tk, a.total)
    path = OUT / f"{a.name}.json"
    tk.save(str(path))
    check = selfcheck(Tokenizer.from_file(str(path)), nfc)
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    corpus_manifest = CORPUS / "manifest.json"
    man = {"name": a.name, "args": vars(a), "regex": REGEX[a.regex], "llama_cpp_pre_type": a.regex,
           "stage1_regex": WORD_STAGE[a.regex] if a.superwords else REGEX[a.regex], "nfc_normalizer": nfc,
           "sample": stats, "stage2_skipped": skipped, "selfcheck": check, "named_struct_tokens": STRUCT[:N_NAMED],
           "corpus_manifest_sha256": hashlib.sha256(corpus_manifest.read_bytes()).hexdigest() if corpus_manifest.exists() else None,
           "tokenizer_sha256": sha, "seconds": round(time.time() - t0)}
    (OUT / f"{a.name}_manifest.json").write_text(json.dumps(man, indent=1, ensure_ascii=False))
    print("TRAIN-OK", a.name, sha[:12], json.dumps(check, ensure_ascii=False), f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
