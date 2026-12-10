"""Training mix of GregA v6 from corpus v3 (DESIGN.md decision 12).

Units: each agent source, `mcp_tools`, each plain-text source, each `fineweb2_other` language and each
`stackv2_edu` language. Characters of a row: for agent rows the bodies of parts user, assistant, tool_call and
tool_result (never system, reasoning or the `tools` field); otherwise `text`.

- Shares of `--budget` characters (decision 12, version of 2026-12-09): Polish 25%, English 15%, other languages 10%
  (the seven equal), code and Markdown 20%, agent bodies and tool definitions 30% (tool definitions at their
  natural proportion inside it, no upsampling). Inside a domain the units share by their sizes. A domain whose pool
  is smaller than its quota is taken whole and keeps its real, smaller share; nothing is redistributed, so the
  total can stay below the budget.
- `--budget max` (default): the budget at which all agent bodies and tool definitions fit, i.e. their characters
  / 0.30 (about 5.15 G). Below it agent rows are sampled by the same hash rank as everything else. Smoke runs use a
  small budget (`--budget 50M`).
- Within a unit rows are taken in the order of blake2b-64("mix:<source>:<row key>") until the quota is reached,
  the crossing row only if that lands closer to the quota (row key: the row `id`; for rows with an empty id,
  Terminal-Bench, `<id>@<split>:<line>`). The plan stores the largest hash taken per unit, so the same budget always
  selects the same rows and a larger one a superset.
- `val`: design runs leave val out (the val.json lines of the five v2-copied sources, which keep their val rows in
  the train file; the other sources have val rows only in data/val/). `--final` puts val in: the full train files
  plus data/val/ of the sources without val.json lines.

    code/py.sh code/mix_v6.py                                   # plan at max, print shares for max and 3G
    code/py.sh code/mix_v6.py --budget 50M --name smoke-50M --domains

Writes GREGA_WORK/results/mix/<name>.json: per-unit quota, cutoff, rows and characters, shares per domain and per unit,
per-domain characters (`--domains`), the shares at 3 G and at max, and `selected_keys_blake2b`, a digest of every
selected (unit, row hash).
"""
import argparse
import array
import collections
import hashlib
import re
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common_v6 as K  # noqa: E402

SHARES = {"agent": 0.30, "Polish": 0.25, "English": 0.15, "other": 0.10, "code": 0.20}
BUCKET = {"agent": "agent", "tool definitions": "agent", "Polish": "Polish", "English": "English", "code": "code"}
REPORT_BUDGETS = ("3G", "max")


def bucket(group):
    """Decision-12 share bucket of a domain group."""
    return "other" if group.startswith("other:") else BUCKET[group]


def parse_size(s, sizes=None, groups=None):
    """Characters from `3G`, `50M`, ...; `max` = agent and tool-definition characters / their share (needs the pool
    sizes and groups)."""
    if str(s) == "max":
        assert sizes is not None, "`max` needs the pool sizes"
        return int(sum(n for u, n in sizes.items() if bucket(groups[u]) == "agent") / SHARES["agent"])
    m = re.fullmatch(r"([0-9.]+)\s*([kKmMgG]?)", str(s))
    assert m, s
    return int(float(m.group(1)) * {"": 1, "k": 1e3, "m": 1e6, "g": 1e9}[m.group(2).lower()])


def unit_of(source, row):
    """(unit, domain group) of a row."""
    if source in K.AGENTS:
        return f"agent/{source}", "agent"
    if source == "mcp_tools":
        return "tool/mcp_tools", "tool definitions"
    if source in K.POLISH:
        return f"nl/{source}", "Polish"
    if source in K.ENGLISH:
        return f"nl/{source}", "English"
    if source == "fineweb2_other":
        return f"nl/fineweb2_other/{row['config']}", "other:" + K.OTHER_LANGS[row["config"]]
    if source == "stackv2_edu":
        return f"code/stackv2_edu/{row['config']}", "code"
    return None, None


def row_key(source, split, line, row):
    rid = row.get("id") or ""
    return f"{rid}@{split}:{line}" if rid.endswith(":") or not rid else rid


def row_hash(source, key):
    return int.from_bytes(hashlib.blake2b(f"mix:{source}:{key}".encode(), digest_size=8).digest(), "big")


def row_chars(source, row):
    return sum(len(t) for _, t in K.row_texts(source, row))


def has_fffd(source, row):
    """A training part holds U+FFFD (bytes lost when the crawl was decoded)."""
    return any("\ufffd" in t for _, t in K.row_texts(source, row))


def pool(corpus, final, drop_fffd=False):
    """(split, source, line, row) of every row a run may train on: train without val lines for a design run; for
    --final the whole train files plus data/val/ of the sources whose val rows are not inside the train file.
    drop_fffd: leave out rows whose training parts hold U+FFFD."""
    val_lines = K.load_val_lines(corpus)

    def rows():
        for s, i, r in K.iter_rows(corpus, "train", with_val_lines=final):
            yield "train", s, i, r
        if final:
            for s, i, r in K.iter_rows(corpus, "val"):
                if not val_lines.get(s):
                    yield "val", s, i, r

    for split, s, i, r in rows():
        if drop_fffd and has_fffd(s, r):
            continue
        yield split, s, i, r


def targets(sizes, groups, budget):
    """{unit: quota in characters}. sizes: {unit: characters}; groups: {unit: domain group}."""
    by_bucket, by_group = collections.defaultdict(int), collections.defaultdict(int)
    for u, n in sizes.items():
        by_bucket[bucket(groups[u])] += n
        by_group[groups[u]] += n
    others = sorted(g for g in by_group if g.startswith("other:"))
    quota = {}
    for u, n in sizes.items():
        g = groups[u]
        if g.startswith("other:"):  # the seven languages equal; inside a language its units by size
            quota[u] = budget * SHARES["other"] / len(others) * n / by_group[g]
        else:
            b = bucket(g)
            quota[u] = budget * SHARES[b] * n / by_bucket[b]
    return quota


def select(hashes, chars, quota):
    """Rows in hash order until `quota` characters are reached; the row that crosses the quota is taken only if
    that ends closer to the quota than stopping before it (one 6 M-character file would otherwise overshoot).
    Returns (cutoff hash, rows, characters); cutoff -1 = nothing taken."""
    order = sorted(range(len(hashes)), key=hashes.__getitem__)
    total, n, cut = 0, 0, -1
    for k in order:
        if total >= quota or total + chars[k] - quota > quota - total:
            break
        total += chars[k]
        n += 1
        cut = hashes[k]
    return cut, n, total


def read_pool(corpus, final, log=print, drop_fffd=False):
    """{unit: row hashes}, {unit: row characters}, {unit: domain group} of the whole pool."""
    t0 = time.time()
    hashes = collections.defaultdict(lambda: array.array("Q"))
    chars = collections.defaultdict(lambda: array.array("q"))
    groups = {}
    for split, s, i, r in pool(corpus, final, drop_fffd):
        u, g = unit_of(s, r)
        if u is None:
            continue
        n = row_chars(s, r)
        if n == 0:
            continue
        groups[u] = g
        hashes[u].append(row_hash(s, row_key(s, split, i, r)))
        chars[u].append(n)
    log(f"pool read in {time.time() - t0:.0f} s, peak RSS {K.peak_rss_gb()} GB")
    return hashes, chars, groups


def plan_from_pool(hashes, chars, groups, budget, final=False):
    """Plan dict for one budget (characters, or a string for parse_size) from read_pool's output."""
    sizes = {u: sum(c) for u, c in chars.items()}
    budget = parse_size(budget, sizes, groups) if isinstance(budget, str) else int(budget)
    quota = targets(sizes, groups, budget)
    units, digest = {}, hashlib.blake2b(digest_size=16)
    for u in sorted(sizes):
        cut, n, got = select(hashes[u], chars[u], quota[u])
        units[u] = {"group": groups[u], "pool_rows": len(chars[u]), "pool_chars": sizes[u], "quota": round(quota[u]),
                    "cutoff": cut, "rows": n, "chars": got}
        sel = sorted(h for h in hashes[u] if h <= cut)
        digest.update(u.encode() + b"\0" + array.array("Q", sel).tobytes())
        del sel
    return {"budget": budget, "final": final, "units": units, "selected_keys_blake2b": digest.hexdigest()}


def plan(corpus, budget="max", final=False, log=print, report=(), drop_fffd=False):
    """Read the pool once and return the plan for `budget`; `report`: further budgets whose shares go into
    plan["report"]."""
    t0 = time.time()
    hashes, chars, groups = read_pool(corpus, final, log, drop_fffd)
    out = plan_from_pool(hashes, chars, groups, budget, final)
    out["drop_fffd"] = drop_fffd
    out["report"] = {}
    for b in report:
        p = plan_from_pool(hashes, chars, groups, b, final)
        out["report"][b] = {"budget": p["budget"], "shares": shares(p["units"], p["budget"]),
                            "sources": source_shares(p["units"])}
    del hashes, chars
    K.release()
    out["plan_seconds"] = round(time.time() - t0, 1)
    return out


def selected(corpus, mix, final=None, sources=None):
    """Stream (source, row, texts) of the rows in `mix` (a plan dict); texts = [(part, text)] of training parts."""
    final = mix["final"] if final is None else final
    assert final == mix["final"], "plan and run disagree on --final"
    units = mix["units"]
    for split, s, i, r in pool(corpus, final, mix.get("drop_fffd", False)):
        if sources and s not in sources:
            continue
        u, _ = unit_of(s, r)
        if u is None or u not in units:
            continue
        if row_hash(s, row_key(s, split, i, r)) > units[u]["cutoff"]:
            continue
        texts = K.row_texts(s, r)
        if texts:
            yield s, r, texts


def measured_domains(corpus, mix, final=None):
    """Characters per domain (stats.md rows) of the selected rows: a second pass, used by the manifest."""
    c = collections.Counter()
    for s, r, texts in selected(corpus, mix, final):
        for part, t in texts:
            c[K.domain_of(s, K.sub_of(s, r), part)] += len(t)
    return dict(c)


def shares(units, budget=None):
    """Share of the selected characters by domain (agent, tool definitions, Polish, English, other languages,
    code); `of_budget` = characters / budget (below the target share when a domain ran out)."""
    g = collections.Counter()
    for u in units.values():
        key = "other languages" if u["group"].startswith("other:") else u["group"]
        g[key] += u["chars"]
    total = sum(g.values())
    out = {k: {"chars": v, "share": round(v / total, 4), "of_budget": round(v / budget, 4) if budget else None}
           for k, v in sorted(g.items(), key=lambda kv: -kv[1])}
    out["total"] = {"chars": total, "share": 1.0, "of_budget": round(total / budget, 4) if budget else None}
    return out


def source_shares(units):
    """Share of the selected characters per unit (source, or source/config) and the fraction of its pool taken."""
    total = sum(u["chars"] for u in units.values())
    return {k: {"chars": u["chars"], "share": round(u["chars"] / total, 5),
                "pool_taken": round(u["chars"] / u["pool_chars"], 4)} for k, u in sorted(units.items())}


def print_shares(title, budget, sh, src=None):
    print(f"--- {title}: budget {budget:,} characters")
    for k, v in sh.items():
        print(f"{k:>18}: {v['chars']:>15,} chars  {100 * v['share']:5.1f}%")
    for k, v in (src or {}).items():
        print(f"    {k:<40} {v['chars']:>14,}  {100 * v['share']:6.2f}%  ({100 * v['pool_taken']:5.1f}% of pool)")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--corpus", default=str(K.CORPUS))
    ap.add_argument("--budget", default="max", help="characters per run, e.g. 3G or 50M; `max` (default): all agent "
                    "bodies and tool definitions in, about 5.15G")
    ap.add_argument("--final", action="store_true", help="val rows in (final build)")
    ap.add_argument("--name", help="write GREGA_WORK/results/mix/<name>.json")
    ap.add_argument("--domains", action="store_true", help="second pass: characters per stats.md domain")
    ap.add_argument("--drop-fffd", action="store_true", help="leave out rows that hold U+FFFD")
    args = ap.parse_args()
    corpus = Path(args.corpus).expanduser()
    log = K.RunLog(args.name or "plan", "mix_v6.py", vars(args), corpus)
    report = tuple(b for b in REPORT_BUDGETS if b != args.budget)
    mix = plan(corpus, args.budget, args.final, report=report, drop_fffd=args.drop_fffd)
    mix["shares"] = shares(mix["units"], mix["budget"])
    mix["sources"] = source_shares(mix["units"])
    if args.domains:
        mix["domains"] = measured_domains(corpus, mix)
    print_shares(f"requested ({args.budget})", mix["budget"], mix["shares"], mix["sources"])
    for b, r in mix["report"].items():
        print_shares(b, r["budget"], r["shares"])
    print("selected_keys_blake2b", mix["selected_keys_blake2b"])
    if args.name:
        out = K.RESULTS / "mix" / f"{args.name}.json"
        log.write(out, mix=mix)
        print("wrote", out)


if __name__ == "__main__":
    main()
