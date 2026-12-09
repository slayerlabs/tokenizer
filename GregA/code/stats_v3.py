# /// script
# requires-python = ">=3.10,<3.14"
# dependencies = [
#     "tokenizers==0.22.2",
# ]
# ///
"""Statistics of corpus v3: rows, characters, UTF-8 bytes and tokens for every source x part x split.

Reference tokenizer: GregA v5.2 64k (`tokenizers`, `encode_special_tokens = True`, i.e. special-token parsing off,
`add_special_tokens=False`, batches, counts only). Text sources have one part (`text`, or `tool_definition` for
mcp_tools / toolbench_tools). Agent rows are split into bodies by bodies.bodies() from their `messages` column:
`system` (counted, not trained on) and the training parts; for `train` the counts are given after dedup (`after`,
the `bodies` column) and before it (`before`, every training body). Each body is tokenized on its own.

    uv run code/stats_v3.py 

Writes <corpus>/stats.json and <corpus>/stats.md.
"""
import argparse
import collections
import hashlib
import itertools
import json
import time
import sys
from pathlib import Path

import tokenizers
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bodies as BD  # noqa: E402
import common_v6 as K  # noqa: E402

HERE = Path(__file__).resolve().parent
TOKENIZER = HERE.parents[1] / "published" / "v5.2" / "GregA-v5.2-64k.json"
SPLITS = ("train", "val", "test_id", "test_ood")
SUB = ("fineweb2_other", "stackv2_edu")  # sources broken down by `config` (language)
POLISH, ENGLISH = ("c4_pl", "fineweb2_pl", "speakleash_pl"), ("c4_en", "wikipedia_en")
LANG_NAMES = {"deu_Latn": "German", "spa_Latn": "Spanish", "fra_Latn": "French", "ita_Latn": "Italian",
              "ces_Latn": "Czech", "ukr_Cyrl": "Ukrainian", "nld_Latn": "Dutch"}
CODE_NAMES = {"py": "Python", "js": "JavaScript", "ts": "TypeScript", "java": "Java", "c": "C", "cpp": "C++",
              "go": "Go", "rs": "Rust", "sh": "Shell", "md": "Markdown"}
AGENT_PARTS = {"user": "agent user", "assistant": "agent assistant", "reasoning": "reasoning",
               "tool_call": "tool calls", "tool_result": "tool results"}
FIELDS = ("rows", "items", "chars", "bytes", "tokens")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Counter:
    def __init__(self, tok, batch_chars=4_000_000):
        self.tok, self.batch_chars = tok, batch_chars
        self.buf, self.buf_chars = [], 0
        self.stats = collections.defaultdict(collections.Counter)
        self.encode = getattr(tok, "encode_batch_fast", tok.encode_batch)
        self.total_chars, self.t0 = 0, time.time()

    def add(self, keys, text):
        """keys: stat keys this body counts towards (chars, bytes, tokens, items)."""
        for k in keys:
            s = self.stats[k]
            s["items"] += 1
            s["chars"] += len(text)
            s["bytes"] += len(text.encode("utf-8"))
        self.buf.append((keys, text))
        self.buf_chars += len(text)
        if self.buf_chars >= self.batch_chars or len(self.buf) >= 8192:
            self.flush()

    def row(self, keys):
        for k in keys:
            self.stats[k]["rows"] += 1

    def flush(self):
        if not self.buf:
            return
        encs = self.encode([t for _, t in self.buf], add_special_tokens=False)
        for (keys, _), e in zip(self.buf, encs):
            n = len(e.ids)
            for k in keys:
                self.stats[k]["tokens"] += n
        self.total_chars += self.buf_chars
        self.buf, self.buf_chars = [], 0


def key(source, sub, split, part, dedup):
    return (source, sub or "", split, part, dedup)


def count_file(c, path, source, split, skip, limit=None):
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(itertools.islice(f, limit)):
            if i in skip:
                continue
            r = json.loads(line)
            sub = r.get("config") if source in SUB else None
            if r["kind"] != "chat":
                part = "tool_definition" if r["kind"] == "tool_definition" else "text"
                k = [key(source, sub, split, part, "after")]
                c.row(k)
                c.add(k, r["text"])
                continue
            full = BD.bodies(json.loads(r["messages"]), source)
            train_bodies = BD.training(full)
            dropped = {j for j, _ in r.get("bodies_dropped") or []}
            kept = [b for j, b in enumerate(train_bodies) if j not in dropped]
            assert [b["text"] for b in kept] == [b["text"] for b in r["bodies"]], (path, i)
            seen_parts = collections.defaultdict(set)
            for b in full:
                if b["part"] == "system":
                    keys = [key(source, None, split, "system", "after")]
                    c.add(keys, b["text"])
                    seen_parts["after"].add("system")
            for j, b in enumerate(train_bodies):
                keys = [key(source, None, split, b["part"], "before")]
                seen_parts["before"].add(b["part"])
                if j not in dropped:
                    keys.append(key(source, None, split, b["part"], "after"))
                    seen_parts["after"].add(b["part"])
                c.add(keys, b["text"])
            for dedup, parts in seen_parts.items():
                c.row([key(source, None, split, p, dedup) for p in parts])
            c.row([key(source, None, split, "_rows", "after")])


def domain_of(source, sub, part):
    if source in POLISH:
        return "Polish"
    if source in ENGLISH:
        return "English"
    if source == "fineweb2_other":
        return LANG_NAMES.get(sub, sub)
    if source == "stackv2_edu":
        return CODE_NAMES.get(sub, sub)
    if part == "tool_definition":
        return "tool definitions"
    return AGENT_PARTS.get(part)


DOMAIN_ORDER = (["Polish", "English"] + list(LANG_NAMES.values()) + list(CODE_NAMES.values())
                + ["tool definitions"] + list(AGENT_PARTS.values()))


def train_shares(rows):
    """{dedup: {domain: tokens}} for train; 'before' uses pre-dedup agent bodies, other domains unchanged."""
    out = {"after": collections.Counter(), "before": collections.Counter()}
    per_source_results = {"after": collections.Counter(), "before": collections.Counter()}
    for r in rows:
        if r["split"] != "train" or r["part"] in ("system", "_rows"):
            continue
        d = domain_of(r["source"], r["sub"], r["part"])
        if d is None:
            continue
        agent = r["part"] in AGENT_PARTS
        targets = [r["dedup"]] if agent else ["after", "before"]
        for t in targets:
            out[t][d] += r["tokens"]
            if r["part"] == "tool_result":
                per_source_results[t][r["source"]] += r["tokens"]
    return out, per_source_results


def pct(a, b):
    return f"{100 * a / b:.2f}%" if b else ""


def markdown(stats):
    rows, shares, results = stats["rows"], stats["train_shares"], stats["train_tool_results_by_source"]
    ta, tb = sum(shares["after"].values()), sum(shares["before"].values())
    lines = ["# Corpus v3 statistics", "",
             f"Tokens by GregA v5.2 64k (`{stats['tokenizer']['file']}`, sha256 `{stats['tokenizer']['sha256'][:16]}`), "
             f"`tokenizers` {stats['tokenizer']['tokenizers_version']}, special-token parsing off, no added special "
             "tokens; each body or document tokenized on its own.", "",
             "## Share of train tokens by domain", "",
             "`after dedup` is what goes into training. `before dedup` puts back the agent bodies dropped by the dedup "
             "(other domains unchanged), each column as a share of its own total.", "",
             "| domain | train tokens (after dedup) | share | train tokens (before dedup) | share |",
             "|---|---:|---:|---:|---:|"]
    for d in DOMAIN_ORDER:
        lines.append(f"| {d} | {shares['after'].get(d, 0):,} | {pct(shares['after'].get(d, 0), ta)} | "
                     f"{shares['before'].get(d, 0):,} | {pct(shares['before'].get(d, 0), tb)} |")
        if d == "tool results":
            for s in sorted(results["after"], key=lambda s: -results["after"][s]):
                lines.append(f"| &nbsp;&nbsp;of which `{s}` | {results['after'][s]:,} | {pct(results['after'][s], ta)} "
                             f"| {results['before'][s]:,} | {pct(results['before'][s], tb)} |")
    lines.append(f"| **all train** | **{ta:,}** | 100% | **{tb:,}** | 100% |")
    lines += ["", "## Every source x part x split", "",
              "`rows`: rows (documents, sessions) with at least one body of that part; `items`: bodies or documents. "
              "`dedup`: `after` for everything that is not an agent train body before dedup. The `system` part of "
              "agent rows is counted but never trained on.", "",
              "| source | sub | split | part | dedup | rows | items | characters | UTF-8 bytes | tokens | chars/token |",
              "|---|---|---|---|---|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        if r["part"] == "_rows":
            continue
        cpt = f"{r['chars'] / r['tokens']:.2f}" if r["tokens"] else ""
        lines.append(f"| `{r['source']}` | {r['sub']} | {r['split']} | {r['part']} | {r['dedup']} | {r['rows']:,} | "
                     f"{r['items']:,} | {r['chars']:,} | {r['bytes']:,} | {r['tokens']:,} | {cpt} |")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--corpus", default=str(K.CORPUS))
    ap.add_argument("--only", nargs="*", help="sources (for a smoke test; does not write stats.json)")
    ap.add_argument("--limit-lines", type=int, help="smoke test: only the first N lines of each file")
    args = ap.parse_args()
    corpus = Path(args.corpus).expanduser()
    tok = Tokenizer.from_file(str(TOKENIZER))
    tok.encode_special_tokens = True
    c = Counter(tok)
    val = json.loads((corpus / "val.json").read_text(encoding="utf-8"))["sources"]
    for split in SPLITS:
        for path in sorted((corpus / "data" / split).glob("*.jsonl")):
            source = path.stem
            if args.only and source not in args.only:
                continue
            skip = set(val.get(source, {}).get("lines", [])) if split == "train" else set()
            t0, c0 = time.time(), c.total_chars
            count_file(c, path, source, split, skip, args.limit_lines)
            c.flush()
            dt = time.time() - t0
            print(f"{split}/{source}: {(c.total_chars - c0) / 1e6:,.1f}M chars in {dt:.0f} s "
                  f"({(c.total_chars - c0) / 1e6 / max(dt, 1e-9):.1f}M/s)", flush=True)
    rows = [dict(zip(("source", "sub", "split", "part", "dedup"), k), **{f: v.get(f, 0) for f in FIELDS})
            for k, v in sorted(c.stats.items(), key=lambda kv: (kv[0][0], kv[0][1], SPLITS.index(kv[0][2]),
                                                                    kv[0][3], kv[0][4]))]
    shares, results = train_shares(rows)
    stats = {"tokenizer": {"file": str(TOKENIZER.relative_to(HERE.parents[1].parent)), "sha256": sha256(TOKENIZER),
                           "tokenizers_version": tokenizers.__version__, "encode_special_tokens": True,
                           "add_special_tokens": False},
             "corpus": str(corpus), "rows": rows, "train_shares": {k: dict(v) for k, v in shares.items()},
             "train_tool_results_by_source": {k: dict(v) for k, v in results.items()},
             "seconds": round(time.time() - c.t0)}
    md = markdown(stats)
    if args.only or args.limit_lines:
        print(md[:6000])
        return
    (corpus / "stats.json").write_text(json.dumps(stats, indent=1, ensure_ascii=False), encoding="utf-8")
    (corpus / "stats.md").write_text(md, encoding="utf-8")
    print(md.split("## Every source")[0])


if __name__ == "__main__":
    main()
