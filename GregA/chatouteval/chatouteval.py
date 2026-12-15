"""ChatOutEval: compression of whole agent sessions as a model reads and writes them, one result per chat format.

Each session (system prompt, tool definitions, messages, tool calls and results) is rendered with a chat format's
template, the special tokens of that format's own tokenizer are removed, and every measured tokenizer encodes the
rest without parsing special tokens. Per (format, tokenizer): CPT = characters / tokens, BPT = UTF-8 bytes / tokens
(higher is better), fertility = tokens / words of the session content (lower is better; the same words for every
format). Every value is a ratio of sums over sessions: a set's over its sessions, a format's over all sessions of all
sets, so each set weighs as much as its text. The mean of the formats is reported next to them, never instead.

    uv run chatouteval.py prepare                                    # sessions, word counts, template check
    uv run chatouteval.py run --name NAME --tok v6-64k=../published/v6.0c/grega-multi-v6.0c-64k.json \\
        --tok slayer-v9.1-64k=SlayerLab/slayer-tokenizer-v9.1-64k [--tok ...]
    uv run chatouteval.py run --name board --leaderboard-tokenizers leaderboard.json [--only ID ...]

`--tok NAME=SOURCE`: a `tokenizer.json`, a directory holding one, a Hub repo `[model:|dataset:]owner/name[@rev][:path]`
or a URL (`toksource.py`). Every run also checks that each tokenizer gives back each measured text exactly, computes
95% bootstrap confidence intervals over sessions and writes the result in the leaderboard's format (`leaderboard.py`).
In Python: `measure({name: tokenizers.Tokenizer}, prepared_sets(cache), [Format(f) for f in FORMATS])` gives
the sums, the scores with their confidence intervals, the means of the formats and the ids of lossy sessions.
"""
import argparse
import datetime
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import formats as F  # noqa: E402
import leaderboard as L  # noqa: E402
import sessions as S  # noqa: E402
import toksource as T  # noqa: E402

CACHE = Path(os.environ.get("CHATOUTEVAL_CACHE", HERE / "cache"))
BATCH = 16  # sessions encoded in one encode_batch call
METRICS = {"cpt": ("chars", "CPT, characters per token", "higher is better", max),
           "bpt": ("bytes", "BPT, UTF-8 bytes per token", "higher is better", max),
           "fertility": ("words", "Fertility, tokens per word", "lower is better", min)}


# --- measurement ---

def _encode(pending, d, toks):
    """Token counts and the lossless check of the pending sessions [(id, {fmt: text})] of one set."""
    for f in pending[0][1]:
        texts = [t[f] for _, t in pending]
        fd = d["formats"][f]
        for tok_name, tok in toks.items():
            encs = tok.encode_batch(texts, add_special_tokens=False)
            fd["tokens"][tok_name] += [len(e.ids) for e in encs]
            decoded = tok.decode_batch([e.ids for e in encs], skip_special_tokens=False)
            fd["lossy"][tok_name] += [sid for (sid, _), text, back in zip(pending, texts, decoded) if back != text]
    pending.clear()


def evaluate(toks, sets, formats, limit=None, log=print):
    """Per-session measurement {set: {"id", "group", "words": [per session], "formats": {fmt: {"chars", "bytes":
    [per session], "tokens": {tok: [per session]}, "lossy": {tok: [ids of sessions not given back exactly]}}}}}.

    toks: {name: tokenizers.Tokenizer} (with `encode_special_tokens = True`); sets: {name: prepared set dir};
    formats: [Format]; limit: at most this many sessions per group (smoke runs)."""
    m = {}
    for set_name, set_dir in sets.items():
        d = m[set_name] = {"id": [], "group": [], "words": [],
                           "formats": {f.name: {"chars": [], "bytes": [], "tokens": {t: [] for t in toks},
                                                "lossy": {t: [] for t in toks}} for f in formats}}
        pending = []  # (id, {fmt: text})
        for sid, group, messages, tools, words in S.read(set_dir, limit):
            d["id"].append(sid)
            d["group"].append(group)
            d["words"].append(words)
            texts = {}
            for f in formats:
                texts[f.name] = text = f.final_text(messages, tools)
                d["formats"][f.name]["chars"].append(len(text))
                d["formats"][f.name]["bytes"].append(len(text.encode("utf-8")))
            pending.append((sid, texts))
            if len(pending) >= BATCH:
                _encode(pending, d, toks)
                if len(d["id"]) % 160 == 0:
                    log(f"  {set_name}: {len(d['id'])} sessions")
        if pending:
            _encode(pending, d, toks)
        log(f"  {set_name}: {len(d['id'])} sessions, done")
    return m


def group_counts(m):
    """Sums per group {set: {group: {"sessions", "words", "formats": {fmt: {"chars", "bytes", "tokens": {tok: n},
    "lossy": {tok: sessions}}}}}}."""
    out = {}
    for s, d in m.items():
        groups = out[s] = {}
        for i, g in enumerate(d["group"]):
            c = groups.setdefault(g, {"sessions": 0, "words": 0, "formats": {
                f: {"chars": 0, "bytes": 0, "tokens": dict.fromkeys(fd["tokens"], 0),
                    "lossy": dict.fromkeys(fd["tokens"], 0)} for f, fd in d["formats"].items()}})
            c["sessions"] += 1
            c["words"] += d["words"][i]
            for f, fd in d["formats"].items():
                c["formats"][f]["chars"] += fd["chars"][i]
                c["formats"][f]["bytes"] += fd["bytes"][i]
                for t, n in fd["tokens"].items():
                    c["formats"][f]["tokens"][t] += n[i]
        group_of = dict(zip(d["id"], d["group"]))
        for f, fd in d["formats"].items():
            for t, ids in fd["lossy"].items():
                for sid in ids:
                    groups[group_of[sid]]["formats"][f]["lossy"][t] += 1
    return out


def _ratio(cells, fmt, tok, metric):
    tokens = sum(c["formats"][fmt]["tokens"][tok] for c in cells)
    if metric == "fertility":
        return tokens / sum(c["words"] for c in cells)
    return sum(c["formats"][fmt][METRICS[metric][0]] for c in cells) / tokens


def scores(counts, ci=None):
    """{tok: {fmt: {metric, "lossy_sessions", "ci", "sets": {set: {metric, "lossy_sessions", "ci",
    "groups": {group: {metric}}}}}}}. A format's value is the ratio of the sums over all sessions of all sets, so each
    set weighs as much as its text. `ci` (from `leaderboard.bootstrap`) is merged in when given."""
    first = next(iter(next(iter(counts.values())).values()))
    fmts = list(first["formats"])
    toks = list(first["formats"][fmts[0]]["tokens"])
    out = {}
    for tok in toks:
        out[tok] = {}
        for fmt in fmts:
            per_set = {}
            for s, groups in counts.items():
                per_set[s] = {m: _ratio(groups.values(), fmt, tok, m) for m in METRICS}
                per_set[s]["lossy_sessions"] = sum(c["formats"][fmt]["lossy"][tok] for c in groups.values())
                if ci:
                    per_set[s]["ci"] = ci[tok][fmt]["sets"][s]
                per_set[s]["groups"] = {g: {m: _ratio([c], fmt, tok, m) for m in METRICS} for g, c in groups.items()}
            every = [c for groups in counts.values() for c in groups.values()]
            o = out[tok][fmt] = {m: _ratio(every, fmt, tok, m) for m in METRICS}
            o["lossy_sessions"] = sum(v["lossy_sessions"] for v in per_set.values())
            if ci:
                o["ci"] = {m: ci[tok][fmt][m] for m in METRICS}
            o["sets"] = per_set
    return out


def means(sc, ci=None):
    """{tok: {metric: mean over the formats, "ci", "sets": {set: {metric: mean over the formats}}}}: the plain mean
    of the per-format values, reported next to them (never instead of them)."""
    out = {}
    for tok, by_fmt in sc.items():
        vals = list(by_fmt.values())
        out[tok] = {m: sum(v[m] for v in vals) / len(vals) for m in METRICS}
        if ci:
            out[tok]["ci"] = ci[tok]["mean"]
        out[tok]["sets"] = {s: {m: sum(v["sets"][s][m] for v in vals) / len(vals) for m in METRICS}
                            for s in vals[0]["sets"]}
    return out


def measure(toks, sets, formats, limit=None, log=print):
    """evaluate + sums + scores with confidence intervals: (counts, scores, means, lossy ids)."""
    m = evaluate(toks, sets, formats, limit, log)
    counts = group_counts(m)
    ci = L.bootstrap(m, [f.name for f in formats], list(toks), {k: v[0] for k, v in METRICS.items()})
    sc = scores(counts, ci)
    lossy = {t: {f: {s: d["formats"][f]["lossy"][t] for s, d in m.items() if d["formats"][f]["lossy"][t]}
                 for f in sc[t]} for t in sc}
    return counts, sc, means(sc, ci), lossy


# --- report ---

def _table(header, rows, best):
    """Markdown table; rows: [(label, [value])]; the best value of each column in bold."""
    cols = list(zip(*[v for _, v in rows])) if rows else []
    tops = [best(c) for c in cols]
    md = ["| tokenizer | " + " | ".join(header) + " |", "|---|" + "---:|" * len(header)]
    for label, vals in rows:
        cells = [f"**{v:.3f}**" if v == t and len(rows) > 1 else f"{v:.3f}" for v, t in zip(vals, tops)]
        md.append(f"| {label} | " + " | ".join(cells) + " |")
    return md


def _value(sc_fmt, metric, key):
    """A format's value over all sets (key None), a set's value (set, None) or a group's value (set, group)."""
    if key is None:
        return sc_fmt[metric]
    s, g = key
    v = sc_fmt["sets"][s]
    return v[metric] if g is None else v["groups"][g][metric]


def summary(sc, mn):
    """Markdown tables, one per metric: tokenizer x (each format, mean of the formats); values over all sets."""
    toks = list(sc)
    fmts = list(sc[toks[0]])
    md = []
    for m, (_, title, direction, best) in METRICS.items():
        md += [f"### {title} ({direction})", ""]
        md += _table([*fmts, "mean of formats"], [(t, [*(sc[t][f][m] for f in fmts), mn[t][m]]) for t in toks],
                     best) + [""]
    return md


def _ci_table(sc, mn, metric):
    toks = list(sc)
    fmts = list(sc[toks[0]])
    md = ["| tokenizer | " + " | ".join([*fmts, "mean of formats"]) + " |", "|---|" + "---:|" * (len(fmts) + 1)]
    for t in toks:
        cis = [sc[t][f]["ci"][metric] for f in fmts] + [mn[t]["ci"][metric]]
        md.append(f"| {t} | " + " | ".join(f"{lo:.3f} – {hi:.3f}" for lo, hi in cis) + " |")
    return md


def lossless_lines(sc, lossy):
    """Markdown on the lossless check: which tokenizer does not give back which measured texts."""
    bad = [(t, f) for t in sc for f in sc[t] if sc[t][f]["lossy_sessions"]]
    if not bad:
        return ["Every tokenizer gives back every measured text exactly (`decode(encode(text)) == text`)."]
    sets = list(next(iter(next(iter(sc.values())).values()))["sets"])
    md = [("Sessions whose measured text a tokenizer does not give back exactly (`decode(encode(text)) != text`); "
           "the leaderboard marks such cells `lossy`. First session id of each set in brackets."), "",
          "| tokenizer | format | " + " | ".join(sets) + " |", "|---|---|" + "---:|" * len(sets)]
    for t, f in bad:
        cells = []
        for s in sets:
            ids = lossy[t][f].get(s, [])
            cells.append(f"{len(ids)} (`{ids[0]}`)" if ids else "0")
        md.append(f"| {t} | {f} | " + " | ".join(cells) + " |")
    return md


def report(name, counts, sc, mn, lossy, meta):
    toks = list(sc)
    fmts = list(sc[toks[0]])
    sets = list(counts)
    md = [f"# ChatOutEval: {name}", "",
          "Generated by `chatouteval.py`. Whole agent sessions rendered with each chat template, the special tokens "
          "of the format's own tokenizer removed, the rest encoded by each tokenizer. CPT = characters / tokens, "
          "BPT = UTF-8 bytes / tokens (higher is better), fertility = tokens / words of the session content (lower "
          "is better). Every value is a ratio of sums over sessions: a format's value over all sessions of all sets ("
          + ", ".join(f"`{s}`" for s in sets) + "), so each set weighs as much as its text. `mean of formats` is "
          "the plain mean of the format values, given next to them.",
          ""]
    if meta.get("limit"):
        md += [f"**Smoke run:** at most {meta['limit']} sessions per group; not comparable with full runs.", ""]
    if meta.get("skipped"):
        md += ["**Not measured:** " + "; ".join(f"`{t}`: {why}" for t, why in meta["skipped"].items()), ""]
    md += ["## Sessions", "", "| set | group | sessions | words | " + " | ".join(f"chars {f}" for f in fmts) + " |",
           "|---|---|---:|---:|" + "---:|" * len(fmts)]
    for s, groups in counts.items():
        for g, c in groups.items():
            md.append(f"| {s} | {g} | {c['sessions']:,} | {c['words']:,} | "
                      + " | ".join(f"{c['formats'][f]['chars']:,}" for f in fmts) + " |")
    md += ["", "## Result per chat format (all sets together)", ""] + summary(sc, mn)
    md += ["## 95% confidence intervals", "",
           (f"Percentile bootstrap over sessions: {L.REPLICATES} replicates, seed {L.SEED}, sessions drawn with "
            "replacement within each set."), ""]
    for m in ("bpt", "cpt"):
        md += [f"### {METRICS[m][1]}", ""] + _ci_table(sc, mn, m) + [""]
    md += ["## Lossless check", ""] + lossless_lines(sc, lossy) + [""]
    for f in fmts:
        md += [f"## Format `{f}`", ""]
        for m in ("cpt", "fertility"):
            _, title, direction, best = METRICS[m]
            header, keys = ["all sets"], [None]
            for s in sets:
                header.append(s)
                keys.append((s, None))
                groups = list(counts[s])
                if len(groups) > 1 or groups[0] != s:
                    header += [f"{s}/{g}" for g in groups]
                    keys += [(s, g) for g in groups]
            md += [f"### {title} ({direction})", ""]
            md += _table(header, [(t, [_value(sc[t][f], m, k) for k in keys]) for t in toks], best) + [""]
    return "\n".join(md)


# --- provenance ---

def _git(*args):
    try:
        r = subprocess.run(["git", "-C", str(HERE), *args], capture_output=True, text=True, check=True)
        return r.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def provenance():
    from importlib.metadata import PackageNotFoundError, version
    pk = {}
    for p in ("tokenizers", "jinja2", "huggingface_hub", "nltk", "pygments", "pyarrow", "numpy"):
        try:
            pk[p] = version(p)
        except PackageNotFoundError:
            pk[p] = None
    status = _git("status", "--porcelain", "--", ".")
    return {"created": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
            "git_commit": _git("rev-parse", "HEAD"), "git_dirty": bool(status) if status is not None else None,
            "python": sys.version.split()[0], "packages": pk}


def prepared_sets(cache, names=None):
    """{set: dir} of the prepared sets; fails with the command to run when one is missing."""
    out = {}
    for s in names or S.SETS:
        d = Path(cache) / "sessions" / s
        if not (d / "meta.json").exists():
            raise SystemExit(f"set `{s}` is not prepared: run `uv run chatouteval.py prepare --sets {s}`")
        out[s] = d
    return out


# --- CLI ---

def cmd_prepare(args):
    src = dict(x.split("=", 1) for x in args.src)
    for f in F.FORMATS:
        F.verify(f)
        print(f"format {f}: templates/{f}/ equals the pinned upstream files")
    for s in args.sets:
        d = S.prepare(s, args.cache, src.get(s))
        print(f"set {s}: {json.loads((d / 'meta.json').read_text())}")


def load_tokenizers(args):
    """({id: Tokenizer}, {id: provenance}, {id: why not loaded}). --tok failures stop the run; tokenizers from the
    leaderboard list that cannot be loaded are reported and skipped."""
    sources = {}
    for spec in args.tok:
        name, _, source = spec.partition("=")
        assert name and source and name not in sources, f"--tok {spec}: expected a new NAME=SOURCE"
        sources[name] = source
    listed, skipped = T.leaderboard_sources(args.leaderboard_tokenizers, args.only) if args.leaderboard_tokenizers \
        else ({}, {})
    overrides = dict(x.split("=", 1) for x in args.override)
    for name in set(overrides) & set(skipped):  # a row the list cannot load, pointed at a file by hand
        listed[name] = skipped.pop(name)
    assert set(overrides) <= set(listed), f"--override for ids not in the list: {set(overrides) - set(listed)}"
    toks, prov = {}, {}
    for name, why in skipped.items():
        print(f"skipped {name}: {why}")
    for name, source in sources.items():
        toks[name], prov[name] = T.load(source, args.cache)
    for name, source in listed.items():
        assert name not in toks, f"{name}: both --tok and the leaderboard list"
        try:
            toks[name], prov[name] = T.load(overrides.get(name, source), args.cache)
        except Exception as e:  # noqa: BLE001  a row that cannot be loaded is reported, the others are measured
            skipped[name] = f"{type(e).__name__}: {e}"
            print(f"skipped {name}: {skipped[name]}")
    if not toks:
        raise SystemExit("no tokenizer to measure: give --tok or --leaderboard-tokenizers")
    return toks, prov, skipped


def cmd_run(args):
    sets = prepared_sets(args.cache, args.sets)
    toks, tok_meta, skipped = load_tokenizers(args)
    formats = [F.Format(f) for f in args.formats]
    print(f"{len(toks)} tokenizers, formats {args.formats}, sets {list(sets)}")
    counts, sc, mn, lossy = measure(toks, sets, formats, args.limit)
    meta = {"name": args.name, "limit": args.limit, **provenance(), "tokenizers": tok_meta, "skipped": skipped,
            "formats": {f.name: f.meta for f in formats},
            "sets": {s: json.loads((d / "meta.json").read_text(encoding="utf-8")) for s, d in sets.items()}}
    out = Path(args.out or HERE / "results" / args.name)
    out.mkdir(parents=True, exist_ok=True)
    (out / "RESULTS.md").write_text(report(args.name, counts, sc, mn, lossy, meta) + "\n", encoding="utf-8")
    (out / "results.json").write_text(json.dumps({"meta": meta, "scores": sc, "means": mn, "counts": counts,
                                                  "lossy": lossy}, indent=1, ensure_ascii=False), encoding="utf-8")
    (out / "leaderboard.json").write_text(json.dumps(L.export(sc, meta), indent=1, ensure_ascii=False) + "\n",
                                          encoding="utf-8")
    print("\n" + "\n".join(summary(sc, mn)))
    print("\n".join(lossless_lines(sc, lossy)))
    if skipped:
        print(f"not measured: {sorted(skipped)}")
    print(f"wrote {out}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cache", type=Path, default=CACHE,
                    help="prepared sessions, NLTK data, downloaded tokenizers (env CHATOUTEVAL_CACHE)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare", help="check the chat templates against the Hub; download, convert and check "
                       "the session sets")
    p.add_argument("--sets", nargs="*", default=list(S.SETS), choices=list(S.SETS))
    p.add_argument("--src", action="append", default=[], metavar="SET=DIR",
                   help="a local copy of a set's source files instead of the Hub download")
    p.set_defaults(func=cmd_prepare)
    r = sub.add_parser("run", help="measure tokenizers")
    r.add_argument("--name", required=True)
    r.add_argument("--tok", action="append", default=[], metavar="NAME=SOURCE")
    r.add_argument("--leaderboard-tokenizers", metavar="LEADERBOARD_JSON",
                   help="measure the tokenizers of a leaderboard data file (spec v0.4) at their pinned revisions")
    r.add_argument("--only", nargs="*", metavar="ID", help="with --leaderboard-tokenizers: only these ids")
    r.add_argument("--override", action="append", default=[], metavar="ID=SOURCE",
                   help="with --leaderboard-tokenizers: load this id from SOURCE (e.g. a repo path)")
    r.add_argument("--sets", nargs="*", default=list(S.SETS), choices=list(S.SETS))
    r.add_argument("--formats", nargs="*", default=list(F.FORMATS), choices=list(F.FORMATS))
    r.add_argument("--limit", type=int, help="at most N sessions per group (smoke run)")
    r.add_argument("--out", help="output directory (default results/NAME)")
    r.set_defaults(func=cmd_run)
    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
