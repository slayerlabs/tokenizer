#!/usr/bin/env python3
"""slayertok_run.py — jeden runner: config -> build -> export HF -> bench.

Config przez zmienne środowiskowe (albo defaults). Kolapsuje cały pipeline do
jednego polecenia, żeby iteracje miksu/wokabularza były sekundami, nie godzinami.

  TRAINER=rustbpe|hf  VOCAB=65536  NAME=v7_bpe_rs  BUDGET_GB=2  DOMS=pl,en,code,math,eu
"""
import glob
import itertools
import json
import os
import sys
import time

WORK = "/home/black/slayertok/work"
DEMO = "/home/black/slayertok-demo/tokenizers"
BENCH = "/home/black/slayertok-demo/bench"

TRAINER = os.environ.get("TRAINER", "rustbpe")
VOCAB = int(os.environ.get("VOCAB", "65536"))
NAME = os.environ.get("NAME", "v7_bpe_rs")
BUDGET_GB = float(os.environ.get("BUDGET_GB", "2.0"))
DOMS = os.environ.get("DOMS", "pl,en,code,math,eu").split(",")

# proporcje (PL-priorytet); można nadpisać MIX=pl:.35,en:.33,...
MIX = {"pl": .35, "en": .33, "code": .27, "math": .03, "eu": .02}
for kv in os.environ.get("MIX", "").split(","):
    if ":" in kv:
        k, v = kv.split(":"); MIX[k] = float(v)

PATTERN = (r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
           r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
           r"|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+")


CAPS = os.environ.get("CAPS", "0") == "1"


def caps_encode(t):
    """Kodowanie caps-code: 'ash' -> 'ash', 'Ash' -> '↑ash', 'ASH' -> '⇑ash' (wspólny wpis)."""
    import re
    def repl(m):
        w = m.group(0)
        if len(w) >= 2:
            if w.isupper():
                return "\u21d1" + w.lower()
            if w[0].isupper() and w[1:].islower():
                return "\u2191" + w.lower()
        return w
    return re.sub(r"[^\W\d_]+", repl, t, flags=re.UNICODE)


def docs(dom, cap):
    total, buf = 0, []
    files = [f"{WORK}/docs_{dom}.txt"] + sorted(glob.glob(f"{WORK}/dl_{dom}_*.txt"))
    for path in files:
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                if line == "\x00\n":
                    if buf:
                        d = "".join(buf); buf = []
                        if CAPS:
                            d = caps_encode(d)
                        yield d; total += len(d)
                        if total > cap:
                            return
                else:
                    buf.append(line)
    if buf:
        yield "".join(buf)


def mixed():
    caps = {d: int(BUDGET_GB * 1e9 * MIX[d]) for d in DOMS}
    gens = {d: docs(d, caps[d]) for d in DOMS}
    done = set()
    while len(done) < len(gens):
        for d in DOMS:
            if d in done:
                continue
            try:
                yield next(gens[d])
            except StopIteration:
                done.add(d)


def preflight():
    """Twarda kontrola: każda domena MUSI coś dawać (łapie bugi typu generator)."""
    bad = []
    for d in DOMS:
        n = sum(1 for _ in itertools.islice(docs(d, 5_000_000), 50))
        if n == 0:
            bad.append(d)
    if bad:
        sys.exit(f"PREFLIGHT FAIL: puste domeny {bad} — przerywam (nie marnuję runu)")
    print(f"[preflight] OK, domeny niepuste: {DOMS}", flush=True)


def build_rustbpe():
    import rustbpe
    t = rustbpe.Tokenizer()
    # -256: bajty(256) + mergery; potem dokładamy 256 strukturalnych → dokładnie VOCAB
    t.train_from_iterator(mixed(), vocab_size=VOCAB - 256)
    return t


def bytes_to_unicode():
    bs = (list(range(ord("!"), ord("~") + 1)) + list(range(ord("\xa1"), ord("\xac") + 1))
          + list(range(ord("\xae"), ord("\xff") + 1)))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256 + n); n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


def _bpe_replay(ranks, token, max_rank):
    """Kanoniczna rekonstrukcja mergera (xenova/openai tiktoken->HF): replay BPE po rankach."""
    parts = [bytes([b]) for b in token]
    while True:
        min_idx = None
        min_rank = None
        for i in range(len(parts) - 1):
            r = ranks.get(parts[i] + parts[i + 1])
            if r is not None and (min_rank is None or r < min_rank):
                min_idx = i; min_rank = r
        if min_rank is None or (max_rank is not None and min_rank >= max_rank):
            break
        parts = parts[:min_idx] + [parts[min_idx] + parts[min_idx + 1]] + parts[min_idx + 2:]
    return parts


def rustbpe_to_hf(tok, out_path, pattern=None):
    from tokenizers import (Regex, Tokenizer, decoders, models, pre_tokenizers)
    raw = tok.get_mergeable_ranks()
    # rustbpe zwraca listę [(bytes, rank), ...] — normalizujemy do dict
    ranks = dict(raw) if not isinstance(raw, dict) else raw
    b2u = bytes_to_unicode()
    pat = pattern or PATTERN

    def enc(tb):
        return "".join(b2u[x] for x in tb)

    vocab = {enc(tb): int(r) for tb, r in ranks.items()}
    merges = []
    bad = 0
    for tb in sorted(ranks, key=lambda k: ranks[k]):
        if len(tb) < 2:
            continue
        merged = _bpe_replay(ranks, tb, ranks[tb])
        if len(merged) == 2:
            merges.append((enc(merged[0]), enc(merged[1])))
        else:
            bad += 1
    print(f"[conv] merges (replay)={len(merges)} nie_stanowi_dwoch={bad} / {len(ranks)}", flush=True)
    specials = [
        "<|eot|>", "<|bos|>", "<|pad|>",                            # eos/bos/pad
        "<|im_start|>", "<|im_end|>",                                # role/tury (ChatML)
        "<|fim_prefix|>", "<|fim_middle|>", "<|fim_suffix|>",        # FIM
        "<|think_start|>", "<|think_end|>",                          # reasoning (DeepSeek/Qwen3)
        "<|tool_call_start|>", "<|tool_call_end|>",                   # tool calling
        "<|tool_result_start|>", "<|tool_result_end|>",
        "<|untrusted_start|>", "<|untrusted_end|>",                   # granica zaufania (LTBD)
    ]
    # pula strukturalna = 256 (spec): 16 funkcjonalnych + 240 reserved
    n_reserved = 256 - len(specials)
    specials += [f"<|reserved_{i}|>" for i in range(n_reserved)]
    tk = Tokenizer(models.BPE(vocab=vocab, merges=merges))
    tk.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(pat), behavior="isolated"),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)])
    tk.decoder = decoders.ByteLevel()
    # rejestruje tokeny strukturalne jako special=True (poprawne skip_special_tokens)
    tk.add_special_tokens(specials)
    tk.save(out_path)
    return tk


def bench_hf(path):
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(path)
    cols = ["flores_pl", "flores_en", "ood_wiki_pl", "ood_climbmix_en", "code",
            "ood_code_python", "ood_code_rust", "ood_code_go", "ood_code_bash"]
    res = {}
    for c in cols:
        p = f"{BENCH}/{c}.txt"
        if not os.path.exists(p):
            continue
        t = open(p, encoding="utf-8", errors="ignore").read()
        orig = len(t.encode())
        tt = caps_encode(t) if CAPS else t
        res[c] = round(orig / len(tk.encode(tt).ids), 3)
    return res


def main():
    preflight()
    t0 = time.time()
    if TRAINER == "rustbpe":
        raw = build_rustbpe()
        os.makedirs("/tmp/stk", exist_ok=True)
        out = f"{DEMO}/{NAME}.json"
        pat = raw.get_pattern() if hasattr(raw, "get_pattern") else None
        tk = rustbpe_to_hf(raw, out, pat)
        # porównanie natywne vs HF (kontrola konwersji)
        try:
            import rustbpe  # noqa: F401
            t = open(f"{BENCH}/flores_pl.txt", encoding="utf-8").read()
            if CAPS:
                t = caps_encode(t)
            nb = len(t.encode()) / len(raw.encode(t))
            hb = len(t.encode()) / len(tk.encode(t).ids)
            print(f"[verify] flores_pl natywnie={nb:.3f} vs HF={hb:.3f}", flush=True)
            s = "The quick brown fox jumps"
            print(f"[verify] native={raw.encode(s)} HF={tk.encode(s).ids} tok={tk.encode(s).tokens}", flush=True)
        except Exception as e:  # noqa: BLE001
            print("[verify] skip", type(e).__name__, flush=True)
    else:
        from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
        tk = Tokenizer(models.BPE())
        tk.pre_tokenizer = pre_tokenizers.Sequence([
            pre_tokenizers.Split(Regex(PATTERN), behavior="isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)])
        tk.decoder = decoders.ByteLevel()
        tk.train_from_iterator(mixed(), trainer=trainers.BpeTrainer(
            vocab_size=VOCAB, initial_alphabet=pre_tokenizers.ByteLevel.alphabet()), length=None)
        out = f"{DEMO}/{NAME}.json"; os.makedirs(DEMO, exist_ok=True)
        tk.save(out)
    dt = time.time() - t0
    # sanity round-trip
    s = "Cześć! żółć 2+2=4 def f(x): return x**2 fn main()"
    ok = tk.decode(tk.encode(s).ids, skip_special_tokens=False) == s
    print(f"[build] {TRAINER} vocab={tk.get_vocab_size()} w {dt:.1f}s -> {out} | roundtrip={ok}", flush=True)
    print("[bench]", json.dumps(bench_hf(out), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
