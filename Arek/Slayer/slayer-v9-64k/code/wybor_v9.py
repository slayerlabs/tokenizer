"""wybor_v9.py — choose a tokenizer variant by a criterion fixed before the numbers.

Domains (no BOS): PL = FLORES pl, EN = FLORES en, code = 10 code files of bench_agent, agent = the 4 agent files of
bench_agent; with --dev2 also math (FineMath 4+ shard 40) and chat (WildChat-1M first user turns, files 11-13),
built by code/build_dev_extra.py into BENCH_ROOT/dev_extra/. Domain B/token = total UTF-8 bytes / total tokens.
Score = geometric mean of the domain values. Conditions: 0 tokens that do not encode from their own text,
round-trip on every file, code >= 98% of Slayer v8, PL >= the tokenizer named "v9" (if given); with --dev2 also no
domain below 99% of "v9". Also reported: minimum domain ratio to v8, Rényi efficiency (alpha 2.5), unused share.
Usage: python wybor_v9.py [--dev2] name=path.json ...   (Slayer v8 is added from V8_TOKENIZER)
"""
import math
import sys
from pathlib import Path

from tokenizers import Tokenizer

from porownanie_tok64k import ROOT, V8, token_bytes

DOMAINS = {
    "pl": [ROOT / "bench/flores_pl.txt"],
    "en": [ROOT / "bench/flores_en.txt"],
    "code": sorted((ROOT / "bench_agent").glob("code_*.txt")),
    "agent": sorted((ROOT / "bench_agent").glob("agent_*.txt")),
}
CODE_FLOOR = 0.98


def unreachable(tk):
    added = {a.content for a in tk.get_added_tokens_decoder().values()}
    bad = 0
    for tok, i in tk.get_vocab().items():
        if tok in added:
            continue
        try:
            s = token_bytes(tok).decode("utf-8")
        except UnicodeDecodeError:
            continue  # partial UTF-8 piece: only reachable inside a character sequence
        bad += tk.encode(s, add_special_tokens=False).ids != [i]
    return bad


def measure(tk):
    from collections import Counter
    out, lossless, counts = {}, True, Counter()
    for dom, files in DOMAINS.items():
        nb = nt = 0
        for f in files:
            text = f.read_text(encoding="utf-8")
            ids = tk.encode(text, add_special_tokens=False).ids
            lossless &= tk.decode(ids, skip_special_tokens=False) == text
            counts.update(ids)
            nb += len(text.encode("utf-8"))
            nt += len(ids)
        out[dom] = nb / nt
    out["score"] = math.exp(sum(math.log(out[d]) for d in DOMAINS) / len(DOMAINS))
    # Rényi efficiency, alpha = 2.5 (Zouhar et al. 2023): H_a(p) / log2(V) over all dev tokens
    n, a, V = sum(counts.values()), 2.5, tk.get_vocab_size()
    out["renyi"] = (1 / (1 - a)) * math.log2(sum((c / n) ** a for c in counts.values())) / math.log2(V)
    out["unused"] = 1 - len(counts) / V
    return out, lossless


def main():
    # dev v2 (fixed 7.12 16:05Z, before any math/chat variant): + math (FineMath shard 40) + chat (WildChat first user
    # turns PL+EN, files 11-13); extra condition: no domain below 99% of current v9.
    global DOMAINS
    dev2 = "--dev2" in sys.argv
    if dev2:
        sys.argv.remove("--dev2")
        extra = ROOT / "dev_extra"
        DOMAINS = DOMAINS | {"math": [extra / "math.txt"], "chat": [extra / "prompts_pl.txt", extra / "prompts_en.txt"]}
    toks = {"v8": V8} | dict(a.split("=", 1) for a in sys.argv[1:])
    rows = {}
    for name, path in toks.items():
        tk = Tokenizer.from_file(str(path))
        m, ok = measure(tk)
        rows[name] = m | {"lossless": ok, "unreachable": unreachable(tk),
                          "longest": max(len(token_bytes(t)) for t in tk.get_vocab())}
    floor = CODE_FLOOR * rows["v8"]["code"]
    pl_floor = rows["v9"]["pl"] if "v9" in rows else 0.0  # 7.12 15:00Z: variants must keep PL >= current v9
    for r in rows.values():
        r["min_rel"] = min(r[d] / rows["v8"][d] for d in DOMAINS)
    extra_cols = [d for d in ("math", "chat") if d in DOMAINS]
    print(f"{'tokenizer':18s} {'PL':>6s} {'EN':>6s} {'kod':>6s} {'agent':>6s} " + "".join(f"{d:>6s} " for d in extra_cols)
          + f"{'score':>6s} {'min/v8':>6s} {'renyi':>6s} {'unused':>6s} unreach longest lossless code>=98%v8 PL>=v9")
    for name, r in rows.items():
        print(f"{name:18s} {r['pl']:6.3f} {r['en']:6.3f} {r['code']:6.3f} {r['agent']:6.3f} "
              + "".join(f"{r[d]:6.3f} " for d in extra_cols)
              + f"{r['score']:6.3f} {r['min_rel']:6.3f} {r['renyi']:6.4f} {r['unused']:6.1%} {r['unreachable']:7d} "
              f"{r['longest']:7d} {str(r['lossless']):8s} {str(r['code'] >= floor):14s} {r['pl'] >= pl_floor}")
    guard = (lambda r: all(r[d] >= 0.99 * rows["v9"][d] for d in DOMAINS)) if dev2 and "v9" in rows else (lambda r: True)
    ok = {n: r for n, r in rows.items() if n != "v8" and r["unreachable"] == 0 and r["lossless"] and r["code"] >= floor
          and r["pl"] >= pl_floor and guard(r)}
    print("wybór:", max(ok, key=lambda n: ok[n]["score"]) if ok else "żaden wariant nie spełnia warunków")


if __name__ == "__main__":
    main()
