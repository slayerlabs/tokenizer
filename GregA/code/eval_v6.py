"""Evaluation of GregA v6 candidates against the pinned baselines (DESIGN.md decisions
5, 14, 15, 18).

Every body or document is encoded on its own, special-token parsing off (`encode_special_tokens = True`), no added
special tokens. Tokenizers: the candidates given with `--tok name=path` plus the baselines of common_v6.BASELINES,
each checked against its pinned SHA-256.

Domains (corpus v3, `val` by default; `test_id` / `test_ood` only with `--final`): the stats.md rows, i.e. nine
languages, ten code languages, tool definitions, agent user / assistant / tool calls / tool results (each also by
source), and reasoning as an information-only domain (weight 0). Per domain and tokenizer: characters and bytes per
token, fertility (tokens per word, words counted as in the Multilingual Tokenizer Leaderboard, leaderboard_v6.py),
tokens seen as % of the vocabulary, hapax count, Shannon and Rényi (alpha 3) efficiency, mid-frequency mass, Gini
(leaderboard definitions: divided by log2 of the token types observed), and Rényi efficiency as TokEval defines it
(`renyi2_eff`: alpha 2 divided by log2 of the declared vocabulary size, Zouhar et al. 2023; TokEval arXiv 2608.18062,
tokenizer-intrinsic-evals @ 7d03a61c, the strongest intrinsic predictor of model bits per byte there).

Per tokenizer: near duplicates (% of the vocabulary, the leaderboard's `duplicates_plus_lower`, plus the variant with
diacritics stripped); FLORES+ parity (tokens of a language's parity file / tokens of the English one); the weighted
CPT with the training-mix shares (decision 15): `weighted_cpt` = sum of share x CPT over the domains (the macro
average), `mix_cpt` = characters / tokens of text mixed in those shares (information);
`weighted_renyi2` = the same shares over the per-domain `renyi2_eff` (TokEval also averages per language). Vocabulary
composition: regular and special tokens, multi-word tokens (whitespace between two non-whitespace characters), the
longest token in bytes. `--compare a b` applies decision 14 to two tokenizers.

`--bench` adds the external set (eduagarcia/multilingual_tokenizer_benchmark @ 74fa5907: pl, en, de, es, fr, it and
code): per file as the leaderboard does it (text stripped, empty skipped, the file's own `word_count`, `char_count`,
`byte_count`).

    code/py.sh code/eval_v6.py --name smoke --tok a=work/build/v6/smoke-a-64k.json:A:native --mix work/results/mix/full-3G.json \\
        --limit-rows 40 --bench
"""
import argparse
import collections
import gzip
import json
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common_v6 as K  # noqa: E402
import leaderboard_v6 as L  # noqa: E402

BENCH = K.DATA / "multilingual-tokenizer-benchmark-74fa5907"
BENCH_LANGS = ("pl", "en", "de", "es", "fr", "it", "code")
WORD_LANG = {"Polish": "pl", "English": "en", "German": "de", "Spanish": "es", "French": "fr", "Italian": "it",
             "Czech": "cs", "Ukrainian": "uk", "Dutch": "nl", **{v: k for k, v in K.CODE_LANGS.items()}}
ALL_PARTS = ("user", "assistant", "reasoning", "tool_call", "tool_result")
DOMAIN_ORDER = (["Polish", "English"] + list(K.OTHER_LANGS.values()) + list(K.CODE_LANGS.values())
                + ["tool definitions"] + [K.PART_NAMES[p] for p in ("user", "assistant", "tool_call", "tool_result",
                                                                    "reasoning")])


def load_tokenizers(specs, baselines):
    """[(key, label, path, needs_patch or None)]; spec `name=path[:regex:digits]` for candidates."""
    out = []
    for spec in specs:
        name, rest = spec.split("=", 1)
        parts = rest.split(":")
        patch = None
        if len(parts) == 3:
            import regexes_v6 as R
            patch = R.variant(parts[1], parts[2])["needs_patch"]
        out.append((name, name, Path(parts[0]), patch))
    for key in baselines:
        out.append((key, K.BASELINES[key][2], K.pinned(key), True if key.startswith(("arek", "grega")) else None))
    return out


def renyi2_eff(counter, vocab_size, alpha=2.0):
    """TokEval Rényi efficiency: H_alpha(unigram token distribution) / log2(|V|), |V| = the declared vocabulary size
    (`len(get_vocab())`, added tokens included), micro-pooled counts (information_theoretic.py @ 7d03a61c)."""
    import math
    total = sum(counter.values())
    if not total or vocab_size < 2:
        return 0.0
    s = sum((c / total) ** alpha for c in counter.values())
    return (1 / (1 - alpha)) * math.log2(s) / math.log2(vocab_size)


def _bytes_of(token, u2b):
    try:
        return bytes(u2b[c] for c in token)
    except KeyError:  # not a byte-level string
        return token.encode("utf-8")


def vocab_composition(tok):
    """Regular / special tokens, multi-word tokens (whitespace between two non-whitespace bytes), longest token."""
    import re
    # GPT-2 byte-to-unicode map, inverted
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    u2b = {chr(c): b for b, c in zip(bs, cs)}
    multi = re.compile(rb"[^\s][ \t]+[^\s]")
    regular = tok.get_vocab(with_added_tokens=False)
    added = tok.get_added_tokens_decoder()
    raw = [_bytes_of(t, u2b) for t in regular]
    total = tok.get_vocab_size()
    mw = sum(1 for b in raw if multi.search(b))
    return {"regular": len(regular), "special": sum(1 for a in added.values() if a.special),
            "added": len(added), "multiword": mw, "multiword_pct": 100 * mw / total,
            "max_bytes": max(len(b) for b in raw)}


def open_tok(path):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(path))
    tok.encode_special_tokens = True
    return tok


class Acc:
    """Per (domain row, tokenizer) counts: tokens, id counter; per domain row: chars, bytes, words, items."""

    def __init__(self, toks):
        self.toks = toks
        self.text = collections.defaultdict(collections.Counter)
        self.tokens = collections.defaultdict(collections.Counter)
        self.ids = collections.defaultdict(collections.Counter)
        self.buf = []

    def add(self, keys, text, wlang):
        for k in keys:
            t = self.text[k]
            t["items"] += 1
            t["chars"] += len(text)
            t["bytes"] += len(text.encode("utf-8"))
        words = L.word_count(text, wlang) if wlang else 0
        for k in keys:
            self.text[k]["words"] += words
        self.buf.append((keys, text))
        if len(self.buf) >= 512:
            self.flush()

    def flush(self):
        if not self.buf:
            return
        texts = [t for _, t in self.buf]
        for name, tok in self.toks.items():
            for (keys, _), e in zip(self.buf, tok.encode_batch(texts, add_special_tokens=False)):
                for k in keys:
                    self.tokens[k][name] += len(e.ids)
                    self.ids[(k, name)].update(e.ids)
        self.buf = []


def domain_keys(source, row, part):
    d = K.domain_of(source, K.sub_of(source, row), part)
    if part in ALL_PARTS:
        return [d, f"{d} / {source}"], "agent"
    if d == "tool definitions":
        return [d, f"{d} / {source}"], "agent"
    return [d], WORD_LANG[d]


def corpus_pass(acc, corpus, split, final, limit_rows, max_chars, exclude):
    for s, i, r in K.iter_rows(corpus, split, final=final, limit=limit_rows):
        if (split, s, i) in exclude:
            continue
        for part, text in K.row_texts(s, r, parts=ALL_PARTS):
            text = text[:max_chars] if max_chars else text
            keys, wlang = domain_keys(s, r, part)
            acc.add(keys, text, wlang)
    acc.flush()


def bench_files(langs=BENCH_LANGS):
    out = []
    for lang in langs:
        for p in sorted((BENCH / lang).glob("*.jsonl.gz")):
            out.append((lang, p.name[:-len(".jsonl.gz")], p))
    return out


def bench_pass(toks, langs=BENCH_LANGS):
    """Leaderboard-style rows per benchmark file and parity per language."""
    rows, parity_tokens = [], collections.defaultdict(dict)
    for lang, dom, path in bench_files(langs):
        texts, words, chars, nbytes = [], 0, 0, 0
        with gzip.open(path, "rt", encoding="utf-8") as f:
            for line in f:
                e = json.loads(line)
                t = e["text"].strip()
                if not t:
                    continue
                texts.append(t)
                words += e.get("word_count", len(t.split()))
                chars += e.get("char_count", len(t))
                nbytes += e.get("byte_count", len(t.encode("utf-8")))
        row = {"lang": lang, "domain": dom, "docs": len(texts), "words": words, "chars": chars, "bytes": nbytes}
        for name, tok in toks.items():
            enc = tok.encode_batch(texts, add_special_tokens=False)
            n = sum(len(e.ids) for e in enc)
            if dom == "parity":
                parity_tokens[name][lang] = n
                row[name] = {"tokens": n}
                continue
            c = collections.Counter(i for e in enc for i in e.ids)
            z = L.compute_zipf_metrics(c, tok.get_vocab_size(with_added_tokens=False))
            row[name] = {"tokens": n, "cpt": chars / n, "bpt": nbytes / n, "fertility": n / words if words else None,
                         **{k: z[k] for k in ("freq_cardinality_ratio", "freq_renyi_efficiency", "freq_gini")},
                         "renyi2_eff": renyi2_eff(c, len(tok.get_vocab()))}
            del enc, c
        rows.append(row)
        del texts
    parity = {name: {lang: round(v / d["en"], 4) for lang, v in d.items() if lang != "en"}
              for name, d in parity_tokens.items() if "en" in d}
    return rows, parity


def mix_weights(mix_path):
    """Training-mix character shares per stats.md domain (decision 15; reasoning 0)."""
    mix = json.loads(Path(mix_path).read_text(encoding="utf-8"))["mix"]
    d = mix.get("domains")
    assert d, "the plan needs --domains"
    total = sum(d.values())
    return {k: v / total for k, v in d.items()}, mix["selected_keys_blake2b"]


def weighted(domains, weights, name):
    """(macro weighted CPT, mix-level CPT, weight covered) over the domains that have a weight."""
    s, h, w = 0.0, 0.0, 0.0
    for d, wd in weights.items():
        if wd <= 0 or d not in domains or not domains[d]["tokens"].get(name):
            continue
        cpt = domains[d]["chars"] / domains[d]["tokens"][name]
        s += wd * cpt
        h += wd / cpt
        w += wd
    return (s / w if w else None), (w / h if h else None), w


def weighted_metric(domains, weights, name, metric):
    """Training-mix-share average of a per-domain metric (decision 15 weights)."""
    s = w = 0.0
    for d, wd in weights.items():
        if wd > 0 and d in domains and name in domains[d]["metrics"]:
            s += wd * domains[d]["metrics"][name][metric]
            w += wd
    return s / w if w else None


def decide(a, b, domains, weights, patch):
    """Decision 14 for tokenizers a, b. patch: {name: needs a llama.cpp patch}."""
    wa, wb = weighted(domains, weights, a)[0], weighted(domains, weights, b)[0]
    rel = {d: domains[d]["chars"] / domains[d]["tokens"][a] / (domains[d]["chars"] / domains[d]["tokens"][b]) - 1
           for d, w in weights.items() if w > 0 and d in domains}
    out = {"weighted_cpt": {a: wa, b: wb}, "gain": wa / wb - 1, "needs_patch": {a: patch.get(a), b: patch.get(b)},
           "per_domain_rel": rel}
    pa, pb = patch.get(a), patch.get(b)
    if pa is None or pb is None:
        out["winner"], out["why"] = None, "patch status unknown for a tokenizer"
    elif pa == pb and not pa:
        out["winner"], out["why"] = (a if wa > wb else b), "both upstream-compatible: higher weighted CPT"
    elif pa != pb:
        p, u = (a, b) if pa else (b, a)
        g = (wa / wb - 1) if p == a else (wb / wa - 1)
        worst = min((v if p == a else 1 / (1 + v) - 1) for v in rel.values())
        ok = g >= 0.03 and worst >= -0.01
        out["winner"] = p if ok else u
        out["why"] = (f"patched {p}: gain {100 * g:+.2f}% (need >= +3%), worst domain {100 * worst:+.2f}% "
                      f"(need >= -1%)")
    else:
        out["winner"], out["why"] = None, "both need a patch: decision 14 does not cover this pair"
    return out


def table(title, keys, names, labels, cell):
    lines = [f"### {title}", "", "| domain | " + " | ".join(labels[n] for n in names) + " |",
             "|---|" + "---:|" * len(names)]
    for k in keys:
        lines.append(f"| {k} | " + " | ".join(cell(k, n) for n in names) + " |")
    return lines + [""]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--name", required=True)
    ap.add_argument("--tok", action="append", default=[], help="candidate name=path[:regex:digits]")
    ap.add_argument("--baselines", nargs="*", default=list(K.BASELINES))
    ap.add_argument("--corpus", default=str(K.CORPUS))
    ap.add_argument("--split", default="val", choices=K.SPLITS[1:])
    ap.add_argument("--final", action="store_true", help="allow test_id / test_ood")
    ap.add_argument("--exclude", help="contamination_v6.py output: test documents to leave out")
    ap.add_argument("--limit-rows", type=int, help="first N rows of each source and config (a small slice)")
    ap.add_argument("--max-chars", type=int, help="cut each body or document to N characters")
    ap.add_argument("--mix", help="mix plan with --domains: weights of the weighted CPT")
    ap.add_argument("--compare", nargs=2, action="append", default=[], metavar=("A", "B"))
    ap.add_argument("--bench", action="store_true", help="also the external benchmark")
    args = ap.parse_args()
    K.check_split_access(args.split, args.final)
    corpus = Path(args.corpus).expanduser()
    log = K.RunLog(args.name, "eval_v6.py", vars(args), corpus)
    specs = load_tokenizers(args.tok, args.baselines)
    toks, labels, patch = {}, {}, {}
    for key, label, path, p in specs:
        log.tokenizer(key, path)
        toks[key], labels[key], patch[key] = open_tok(path), label, p
    exclude = set()
    if args.exclude:
        exclude = {tuple(x) for x in json.loads(Path(args.exclude).read_text(encoding="utf-8"))["remove"]}
    t0 = time.time()
    acc = Acc(toks)
    corpus_pass(acc, corpus, args.split, args.final, args.limit_rows, args.max_chars, exclude)
    print(f"corpus pass {time.time() - t0:.0f} s", flush=True)
    domains = {}
    for k in sorted(acc.text, key=lambda k: (DOMAIN_ORDER.index(k.split(" / ")[0]), k)):
        t = acc.text[k]
        row = {**t, "tokens": dict(acc.tokens[k]), "metrics": {}}
        for name, tok in toks.items():
            n = acc.tokens[k][name]
            z = L.compute_zipf_metrics(acc.ids[(k, name)], tok.get_vocab_size(with_added_tokens=False))
            row["metrics"][name] = {"cpt": t["chars"] / n, "bpt": t["bytes"] / n,
                                    "fertility": n / t["words"] if t["words"] else None,
                                    "seen_pct": 100 * z["freq_cardinality_ratio"], "hapax": z["freq_hapax_count"],
                                    "shannon_eff": z["freq_shannon_efficiency"],
                                    "renyi_eff": z["freq_renyi_efficiency"],
                                    "renyi2_eff": renyi2_eff(acc.ids[(k, name)], len(tok.get_vocab())),
                                    "mid_mass": z["freq_percentile_freq"], "gini": z["freq_gini"]}
        domains[k] = row
    del acc
    K.release()
    per_tok = {}
    for name, tok in toks.items():
        nd = L.detect_near_duplicated_tokens(L.filtered_vocab(tok))
        per_tok[name] = {"label": labels[name], "vocab": tok.get_vocab_size(), "needs_patch": patch[name],
                         "near_dup_pct": 100 * nd["duplicates_plus_lower"],
                         "near_dup_norm_pct": 100 * nd["duplicates_plus_lower_norm"],
                         "composition": vocab_composition(tok)}
    weights, compares = {}, []
    if args.mix:
        weights, digest = mix_weights(args.mix)
        log.data["mix_selected_keys_blake2b"] = digest
        for name in toks:
            w, m, cov = weighted(domains, weights, name)
            per_tok[name].update(weighted_cpt=w, mix_cpt=m, weight_covered=cov,
                                 weighted_renyi2=weighted_metric(domains, weights, name, "renyi2_eff"))
        compares = [decide(a, b, domains, weights, patch) for a, b in args.compare]
    bench = parity = None
    if args.bench:
        bench, parity = bench_pass(toks)
        for name in toks:
            per_tok[name]["parity"] = parity.get(name)
        log.data["bench"] = {"repo": "eduagarcia/multilingual_tokenizer_benchmark",
                             "revision": "74fa5907af0265f42c09e21379bf21847e066990", "dir": str(BENCH)}
    names = list(toks)
    md = [f"# GregA v6 evaluation: {args.name}", "",
          f"Generated by `code/eval_v6.py`; split `{args.split}`"
          + (f", first {args.limit_rows} rows per source and language" if args.limit_rows else "")
          + (f", bodies cut to {args.max_chars} characters" if args.max_chars else "")
          + ". Each body or document encoded on its own, special-token parsing off.", ""]
    keys = list(domains)
    md += table("Characters per token (higher is better)", keys, names, labels,
                lambda k, n: f"{domains[k]['metrics'][n]['cpt']:.3f}")
    md += table("Bytes per token", keys, names, labels, lambda k, n: f"{domains[k]['metrics'][n]['bpt']:.3f}")
    md += table("Fertility, tokens per word (lower is better)", keys, names, labels,
                lambda k, n: "" if domains[k]['metrics'][n]['fertility'] is None
                else f"{domains[k]['metrics'][n]['fertility']:.3f}")
    md += table("Rényi efficiency, TokEval (alpha 2, divided by log2 of the declared vocabulary; higher is better)",
                keys, names, labels, lambda k, n: f"{domains[k]['metrics'][n]['renyi2_eff']:.3f}")
    md += table("Rényi efficiency, leaderboard (alpha 3, divided by log2 of the observed token types)", keys, names,
                labels, lambda k, n: f"{domains[k]['metrics'][n]['renyi_eff']:.3f}")
    md += ["### Per tokenizer", "",
           "| tokenizer | vocab | needs patch | near dup % | near dup (no diacritics) % | weighted CPT | mix CPT | "
           "weighted Rényi (TokEval) | parity pl / de / es / fr / it |", "|---|---:|---|---:|---:|---:|---:|---:|---|"]
    for n in names:
        p = per_tok[n]
        par = " / ".join(f"{p['parity'].get(x, 0):.3f}" for x in ("pl", "de", "es", "fr", "it")) if p.get("parity") else ""
        fmt = lambda v: "" if v is None else f"{v:.3f}"  # noqa: E731
        md.append(f"| {p['label']} | {p['vocab']:,} | {p['needs_patch']} | {p['near_dup_pct']:.2f} | "
                  f"{p['near_dup_norm_pct']:.2f} | {fmt(p.get('weighted_cpt'))} | {fmt(p.get('mix_cpt'))} | "
                  f"{fmt(p.get('weighted_renyi2'))} | {par} |")
    md += ["", "### Vocabulary composition", "",
           "| tokenizer | vocab | regular | special | multi-word tokens | multi-word % | longest token (bytes) |",
           "|---|---:|---:|---:|---:|---:|---:|"]
    for n in names:
        p, c = per_tok[n], per_tok[n]["composition"]
        md.append(f"| {p['label']} | {p['vocab']:,} | {c['regular']:,} | {c['special']} | {c['multiword']:,} | "
                  f"{c['multiword_pct']:.1f} | {c['max_bytes']} |")
    md.append("")
    for c in compares:
        a, b = c["weighted_cpt"]
        md += [f"Decision 14, {a} vs {b}: winner **{c['winner']}** ({c['why']}).", ""]
    if bench:
        bkeys = [f"{r['lang']}/{r['domain']}" for r in bench if r["domain"] != "parity"]
        brow = {f"{r['lang']}/{r['domain']}": r for r in bench}
        md += table("Benchmark: characters per token", bkeys, names, labels, lambda k, n: f"{brow[k][n]['cpt']:.3f}")
        md += table("Benchmark: fertility", bkeys, names, labels, lambda k, n: f"{brow[k][n]['fertility']:.3f}")
        md += table("Benchmark: Rényi efficiency, TokEval", bkeys, names, labels,
                    lambda k, n: f"{brow[k][n]['renyi2_eff']:.3f}")
    out = K.RESULTS / "eval" / args.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "RESULTS.md").write_text("\n".join(md), encoding="utf-8")
    log.write(out / "results.json", domains=domains, per_tokenizer=per_tok, weights=weights, compare=compares,
              bench=bench)
    print("\n".join(md[:60]))
    print("wrote", out)


if __name__ == "__main__":
    main()
