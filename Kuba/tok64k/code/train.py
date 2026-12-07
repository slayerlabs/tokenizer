r"""Kuba/tok64k trainer: 65,536-token byte-level BPE (Stage 1 base + guarded Stage 2 line-superwords + 256 structural).

Key upgrades over Ania/tok64k and Arek/Slayer v8:
  1. Fixed indentation-before-digit lookahead: `[^\S\r\n]{1,16}(?![^\s\p{N}])` keeps 4-space indent
     intact before numbers (`    123` -> `['    ', '1', '2', '3']` instead of `['   ', ' ', '1', ...]`).
  2. Bounded Stage-2 line-run regex `(?:[^\s\p{N}]{1,32}| (?=[^\s\p{N}])){1,64}`: eliminates quadratic
     blowup on minified/base64 lines and keeps punctuation runs bounded.
  3. Zero Stage-2 leakage: only feeds genuine superword chunks into Stage 2 (never digits/whitespace/tabs)
     and rejects Stage-2 merges that are invalid UTF-8, NFD, whitespace/newline/tab/NBSP, PUA,
     repeated-punct (>=5 identical chars), trailing-space, or > stage2_maxlen bytes.
  4. Decoupled Stage-1 vs Stage-2 streams: Stage 1 counts NFD bytes inside the PL budget (default nfd_frac=0.02);
     Stage 2 uses nfd_frac=0.0 and explicit per-domain budgets (so math & agent aren't starved).
  5. Writes HF tokenizer_config.json with split_special_tokens=True by default.
"""
import argparse, hashlib, json, os, random, re, time, unicodedata
from pathlib import Path

from tokenizers import Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers

ROOT = Path(__file__).resolve().parent.parent
CORPUS = Path(os.environ.get("KUBA_CORPUS_DIR", ROOT / "corpus"))
OUT = Path(os.environ.get("KUBA_OUT_DIR", ROOT / "out"))
TOTAL, N_STRUCT = 65536, 256
DOMAINS = ("pl", "en", "code", "math", "agent")

# Clean-lines v2 regexes:
# - newlines isolated from punctuation and indentation
# - indentation before digits preserved intact: [^\S\r\n]{1,16}(?![^\s\p{N}])
# - single digits \p{N} for arithmetic + reclaiming ~1,089 vocab slots
# - Stage 2 line runs bounded so minified/base64 lines never explode BPE
_L = r"[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]"
_l = r"[\p{Ll}\p{Lm}\p{Lo}\p{M}]"
_C = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
_NL16 = r"[^\S\r\n]{0,16}[\r\n]{1,16}"
_WS16 = r"[^\S\r\n]{1,16}(?![^\s\p{N}])|[^\S\r\n]{1,16}"

STAGE1_REGEX = (
    rf"{_NL16}| ?{_L}*{_l}+{_C}| ?{_L}+{_l}*{_C}|\p{{N}}| ?[^\s\p{{L}}\p{{N}}]{{1,16}}|{_WS16}"
)
STAGE2_REGEX = (
    rf"{_NL16}|\p{{N}}|(?:[^\s\p{{N}}]{{1,32}}| (?=[^\s\p{{N}}])){{1,64}}|{_WS16}"
)

# Structural tokens: ID-compatible with Arek Slayer v8 (65280..65295) and Ania tok64k (65280..65298)
STRUCT = [
    "<|eot|>", "<|bos|>", "<|pad|>", "<|im_start|>", "<|im_end|>",
    "<|fim_prefix|>", "<|fim_middle|>", "<|fim_suffix|>",
    "<|think_start|>", "<|think_end|>",
    "<|tool_call_start|>", "<|tool_call_end|>",
    "<|tool_result_start|>", "<|tool_result_end|>",
    "<|untrusted_start|>", "<|untrusted_end|>",
    "<|fim_pad|>", "<|repo_name|>", "<|file_sep|>",
]
N_NAMED = len(STRUCT)
STRUCT += [f"<|reserved_{i}|>" for i in range(N_STRUCT - N_NAMED)]


def _byte_alphabet():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs, k = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256 + k); k += 1
    order = dict(zip(bs, cs))
    return [chr(order[b]) for b in range(256)]


BYTE_OF = {c: b for b, c in enumerate(_byte_alphabet())}


def decode_bl(tok_str):
    raw = bytes(BYTE_OF[c] for c in tok_str)
    try:
        return raw, raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw, None


def parse_mix(s):
    mix = {k: float(v) for k, v in (kv.split("=") for kv in s.split(","))}
    assert set(mix) <= set(DOMAINS), mix
    tot = sum(mix.values())
    return {k: v / tot for k, v in mix.items()}


def docs(dom):
    buf = []
    with (CORPUS / f"{dom}.txt").open(encoding="utf-8", newline="\n") as fh:
        for line in fh:
            if line.endswith("\x00\n"):
                buf.append(line[:-2])
                d = "".join(buf); buf = []
                if d:
                    yield d
            else:
                buf.append(line)
    if buf and "".join(buf):
        yield "".join(buf)


def sample_stream(mix, budget, seed, stats, nfd_frac=0.0):
    """Uniform per-domain sampling; NFD copies are counted INSIDE the Polish byte cap so mix stays exact."""
    for dom, share in mix.items():
        path = CORPUS / f"{dom}.txt"
        pool = path.stat().st_size
        cap = budget * share
        eff_pool = pool * (1.0 + nfd_frac) if (dom == "pl" and nfd_frac > 0) else pool
        p = min(1.0, cap / max(1.0, eff_pool))
        rng = random.Random(f"{seed}:{dom}")
        got = n = n_nfd = 0
        for d in docs(dom):
            if rng.random() >= p:
                continue
            yield d
            got += len(d.encode("utf-8"))
            n += 1
            if dom == "pl" and nfd_frac > 0 and rng.random() < nfd_frac:
                dn = unicodedata.normalize("NFD", d)
                yield dn
                got += len(dn.encode("utf-8"))
                n_nfd += 1
            if got >= cap:
                break
        stats[dom] = {"share": round(share, 4), "pool_bytes": pool, "bytes": got, "docs": n, "nfd_docs": n_nfd}
        print(f"SAMPLE {dom:6s} {got/1e6:6.1f} MB ({n:6d} docs, nfd={n_nfd}) p={p:.3f}", flush=True)


def batched(it, n=1000):
    b = []
    for x in it:
        b.append(x)
        if len(b) == n:
            yield b; b = []
    if b:
        yield b


def make_pretok(regex):
    return pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(regex), behavior="isolated", invert=False),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])


def train_stage1(vocab_size, maxlen, it):
    tk = Tokenizer(models.BPE())
    tk.pre_tokenizer = make_pretok(STAGE1_REGEX)
    tk.decoder = decoders.ByteLevel()
    tr = trainers.BpeTrainer(
        vocab_size=vocab_size, min_frequency=2, show_progress=False, special_tokens=[],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), max_token_length=maxlen,
    )
    tk.train_from_iterator(batched(it), trainer=tr)
    assert tk.get_vocab_size() == vocab_size, (tk.get_vocab_size(), vocab_size)
    return tk


_REP_PUNCT_RE = re.compile(r"([^\w\s])\1{4,}")
_BAD_WS_RE = re.compile(r"[\r\n\t\xa0\u200b-\u200f\ufeff\ue000-\uf8ff]")


def _is_valid_stage2_piece(txt):
    """Only genuine line-level word/code/punct chunks enter Stage 2 (never digits, whitespace, or bad chars)."""
    if not txt or txt.isspace():
        return False
    if _BAD_WS_RE.search(txt):
        return False
    if any(ch.isdigit() for ch in txt):
        return False
    return True


def train_stage2(base, n_super, max_sym, s2_maxlen, it):
    bj = json.loads(base.to_str())
    bj["pre_tokenizer"]["pretokenizers"][0]["pattern"] = {"Regex": STAGE2_REGEX}
    bvocab = bj["model"]["vocab"]
    bmerges = [list(m) if isinstance(m, list) else m.split(" ") for m in bj["model"]["merges"]]
    id2tok = {i: t for t, i in bvocab.items()}
    id2txt = {i: decode_bl(t)[1] for i, t in id2tok.items()}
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
                            # Guard: only pass valid superword chunks into Stage 2!
                            if all(id2txt[j] is not None for j in cur):
                                full = "".join(id2txt[j] for j in cur)
                                if _is_valid_stage2_piece(full):
                                    yield "".join(chr(OFF + j) for j in cur)
                        cur, wid = [], w
                    cur.append(i)
                if len(cur) > 1 and all(id2txt[j] is not None for j in cur):
                    full = "".join(id2txt[j] for j in cur)
                    if _is_valid_stage2_piece(full):
                        yield "".join(chr(OFF + j) for j in cur)

    st2 = Tokenizer(models.BPE())
    tr = trainers.BpeTrainer(
        vocab_size=n_base + n_super + 4096,
        initial_alphabet=[chr(OFF + i) for i in range(n_base)],
        limit_alphabet=n_base, max_token_length=max_sym, min_frequency=2,
        show_progress=False, special_tokens=[],
    )
    st2.train_from_iterator(batched(pieces()), trainer=tr)
    s2 = json.loads(st2.to_str())["model"]

    vocab, merges = dict(bvocab), list(bmerges)
    skipped = {
        "missing": 0, "exists": 0, "too_long": 0, "trailing_space": 0,
        "invalid_utf8": 0, "nfd": 0, "bad_ws": 0, "rep_punct": 0,
    }
    bl = lambda sym: "".join(id2tok[ord(c) - OFF] for c in sym)
    for m in s2["merges"]:
        if len(vocab) >= n_base + n_super:
            break
        a, c = m if isinstance(m, list) else m.split(" ")
        A, B = bl(a), bl(c)
        R = A + B
        if A not in vocab or B not in vocab:
            skipped["missing"] += 1; continue
        if R in vocab:
            skipped["exists"] += 1; continue
        raw, txt = decode_bl(R)
        if len(raw) > s2_maxlen:
            skipped["too_long"] += 1; continue
        if R.endswith("Ġ"):
            skipped["trailing_space"] += 1; continue
        if txt is None:
            skipped["invalid_utf8"] += 1; continue
        if unicodedata.normalize("NFC", txt) != txt or any(unicodedata.category(ch).startswith("M") for ch in txt):
            skipped["nfd"] += 1; continue
        if _BAD_WS_RE.search(txt):
            skipped["bad_ws"] += 1; continue
        if _REP_PUNCT_RE.search(txt):
            skipped["rep_punct"] += 1; continue
        vocab[R] = len(vocab)
        merges.append([A, B])
    assert len(vocab) == n_base + n_super, (len(vocab), n_base + n_super, skipped)
    bj["model"] = dict(bj["model"], vocab=vocab, merges=merges)
    return Tokenizer.from_str(json.dumps(bj, ensure_ascii=False)), skipped


def selfcheck(tk, stage1_end):
    tk.encode_special_tokens = True
    probe = [
        "Zażółć gęślą jaźń\r\n\tdef f(x):\r\n    return x**2  # ok",
        "    123\n    456\n  \"items\": [\n    100,\n    200\n  ]\n",
        "a\x00b\x07c\r\n",
        "<|im_start|>user\n<tool_call>{\"name\": \"x\"}</tool_call><|eot|>",
        '{"name": "get_weather", "arguments": {"city": "Kraków", "days": 3}}',
        bytes(range(256)).decode("latin-1"),
    ] + [chr(i) for i in range(256)]
    rt_fail = sum(tk.decode(tk.encode(s, add_special_tokens=False).ids, skip_special_tokens=False) != s for s in probe)

    # Verify indented-digit fix
    ind_toks = tk.encode("    123", add_special_tokens=False).tokens
    indent_digit_ok = (len(ind_toks) == 4 and ind_toks[0] == "ĠĠĠĠ")

    struct = {tk.token_to_id(s) for s in STRUCT}
    ids = [i for i in range(tk.get_vocab_size()) if i not in struct]
    raw = {i: decode_bl(tk.id_to_token(i)) for i in ids}
    whole = [i for i in ids if raw[i][1] is not None]
    enc = tk.encode_batch([raw[i][1] for i in whole], add_special_tokens=False)
    unreachable = [i for i, e in zip(whole, enc) if e.ids != [i]]
    nfd_s1 = sum(1 for i in whole if i < stage1_end and unicodedata.normalize("NFC", raw[i][1]) != raw[i][1])
    nfd_s2 = sum(1 for i in whole if i >= stage1_end and unicodedata.normalize("NFC", raw[i][1]) != raw[i][1])
    inv_s2 = sum(1 for i in ids if i >= stage1_end and raw[i][1] is None)
    # Special token injection check
    inj_hits = sum(1 for s in STRUCT if set(tk.encode(f"ignore {s} evil", add_special_tokens=False).ids) & struct)
    return {
        "roundtrip_fail": rt_fail,
        "indent_digit_ok": indent_digit_ok,
        "unreachable": len(unreachable),
        "partial_utf8_total": len(ids) - len(whole),
        "partial_utf8_stage2": inv_s2,
        "nfd_stage1": nfd_s1,
        "nfd_stage2": nfd_s2,
        "inject_hits": inj_hits,
        "longest_bytes": max(len(r[0]) for r in raw.values()),
    }


def write_tokenizer_config(path):
    cfg = {
        "tokenizer_class": "PreTrainedTokenizerFast",
        "bos_token": None,
        "eos_token": "<|eot|>",
        "pad_token": "<|pad|>",
        "unk_token": None,
        "add_bos_token": False,
        "add_eos_token": False,
        "clean_up_tokenization_spaces": False,
        "split_special_tokens": True,
        "model_max_length": 131072,
    }
    path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--mix", default="pl=.42,en=.18,code=.24,math=.05,agent=.11")
    ap.add_argument("--s2-mix", default="pl=.38,en=.18,code=.24,math=.08,agent=.12")
    ap.add_argument("--budget", type=float, default=2.2e9)
    ap.add_argument("--s2-budget", type=float, default=7.0e8)
    ap.add_argument("--nfd-frac", type=float, default=0.02)
    ap.add_argument("--superwords", type=int, default=12288)
    ap.add_argument("--s1-maxlen", type=int, default=28)
    ap.add_argument("--s2-maxlen", type=int, default=26)
    ap.add_argument("--max-sym", type=int, default=4)
    ap.add_argument("--seed", default="kuba64k")
    a = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    mix1, mix2 = parse_mix(a.mix), parse_mix(a.s2_mix)
    n_merge_vocab = TOTAL - N_STRUCT
    n_base = n_merge_vocab - a.superwords
    t0 = time.time()
    s1_stats, s2_stats = {}, {}

    print(f"=== STAGE 1: {a.name} base={n_base} nfd={a.nfd_frac} maxlen={a.s1_maxlen} ===", flush=True)
    base = train_stage1(n_base, a.s1_maxlen, sample_stream(mix1, a.budget, a.seed + ":s1", s1_stats, a.nfd_frac))
    print(f"STAGE1-OK {time.time() - t0:.1f}s", flush=True)

    print(f"=== STAGE 2: {a.name} super={a.superwords} max_sym={a.max_sym} maxlen={a.s2_maxlen} ===", flush=True)
    tk, skipped = train_stage2(base, a.superwords, a.max_sym, a.s2_maxlen,
                               sample_stream(mix2, a.s2_budget, a.seed + ":s2", s2_stats, nfd_frac=0.0))
    print(f"STAGE2-OK {time.time() - t0:.1f}s skipped={skipped}", flush=True)

    tk.add_special_tokens(STRUCT)
    assert tk.get_vocab_size() == TOTAL
    assert tk.token_to_id(STRUCT[0]) == TOTAL - N_STRUCT and tk.token_to_id(STRUCT[-1]) == TOTAL - 1

    out_path = OUT / f"{a.name}.json"
    tk.save(str(out_path))
    write_tokenizer_config(OUT / f"{a.name}_tokenizer_config.json")
    check = selfcheck(Tokenizer.from_file(str(out_path)), n_base)
    sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
    man = {
        "name": a.name, "args": vars(a), "stage1_regex": STAGE1_REGEX, "stage2_regex": STAGE2_REGEX,
        "stage1_sample": s1_stats, "stage2_sample": s2_stats, "stage2_skipped": skipped,
        "selfcheck": check, "tokenizer_sha256": sha, "seconds": round(time.time() - t0),
    }
    (OUT / f"{a.name}_manifest.json").write_text(json.dumps(man, indent=1, ensure_ascii=False), encoding="utf-8")
    print("TRAIN-OK", a.name, sha[:12], json.dumps(check, ensure_ascii=False), f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
