# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""Cut a validation split out of tokenizer corpus v1 `train`, for design choices that must not touch the tests.

Rule (fixed before any measurement): a row goes to `val` when blake2b-64 of "val:<source>:<group>" mod 1000 is below
50 for the small agent sources (dataset05, mcp_atlas, codex, playwright_mcp; about 5%, so each has enough text to
measure) and for terminalbench (89 tasks only, so 1% would be no task at all), and below 10 for the rest (about 1%).
All rows of a selected group leave `train`; terminalbench writes only every 10th of them to `val` (about 385 runs
per task would otherwise outweigh the other sources). The group keeps related rows together, so near-copies cannot sit on
both sides: the session for dataset05 and codex, the task for terminalbench, the query for playwright_mcp, the row
id elsewhere (ToolBench rows are already one per query).

The train files are not rewritten. `val` rows are copied to `data/val/<source>.jsonl` and listed by line index in
`val.json` (terminalbench rows have an empty `id`, so the line index is the only exact address). Trainers skip those
lines.

    uv run code/make_val.py 
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common_v6 as K  # noqa: E402

SMALL = ("dataset05", "mcp_atlas", "codex", "playwright_mcp")
RATE = {**{s: 50 for s in SMALL}, "terminalbench": 50}  # per mille
KEEP_EVERY = {"terminalbench": 10}  # write every n-th excluded row to val
DEFAULT_RATE = 10


def group_key(source, row):
    meta = json.loads(row["meta"])
    for k in ("session_id", "task_name", "query"):
        if meta.get(k):
            return f"{k}={meta[k]}"
    return f"id={row['id']}"


def bucket(salt, source, key):
    return int.from_bytes(hashlib.blake2b(f"{salt}:{source}:{key}".encode(), digest_size=8).digest(), "big") % 1000


def load_val_lines(corpus):
    """{source: set of train line indices excluded from training (val groups)}."""
    v = json.loads((Path(corpus) / "val.json").read_text(encoding="utf-8"))
    return {s: set(d["lines"]) for s, d in v["sources"].items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--corpus", default=str(K.DATA / "slayer-tokenizer-corpus"))
    args = ap.parse_args()
    corpus = Path(args.corpus).expanduser()
    out = corpus / "data" / "val"
    out.mkdir(exist_ok=True)
    info = {"rule": __doc__.split("\n\n")[1], "sources": {}}
    for path in sorted((corpus / "data" / "train").glob("*.jsonl")):
        s, rate, keep = path.stem, RATE.get(path.stem, DEFAULT_RATE), KEEP_EVERY.get(path.stem, 1)
        lines, val_lines, groups, all_groups, chars, train_chars = [], [], set(), set(), 0, 0
        with open(path, encoding="utf-8") as f, open(out / path.name, "w", encoding="utf-8") as w:
            for i, line in enumerate(f):
                r = json.loads(line)
                key = group_key(s, r)
                all_groups.add(key)
                if bucket("val", s, key) < rate:
                    if len(lines) % keep == 0:
                        w.write(line)
                        val_lines.append(i)
                        chars += len(r["text"])
                    lines.append(i)
                    groups.add(key)
                else:
                    train_chars += len(r["text"])
        info["sources"][s] = {"per_mille": rate, "group_field": key.split("=")[0],
                              "excluded_rows": len(lines), "val_rows": len(val_lines),
                              "val_groups": len(groups), "all_groups": len(all_groups), "val_chars": chars,
                              "train_chars_left": train_chars, "lines": lines,
                              "val_lines": val_lines}
        print(s, {k: v for k, v in info["sources"][s].items() if k not in ("lines", "val_lines")}, flush=True)
        del all_groups, groups
    (corpus / "val.json").write_text(json.dumps(info, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
