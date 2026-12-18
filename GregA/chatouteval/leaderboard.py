"""What the Slayer of Tokenizers Leaderboard needs from a ChatOutEval run: 95% confidence intervals and the result
in the leaderboard's data format (`data/leaderboard.json`, spec v0.4).

Confidence interval: percentile bootstrap over sessions, `REPLICATES` replicates with a fixed seed. Each replicate
draws the sessions of every set with replacement, separately per set, and recomputes every metric (`values` of
chatouteval.py) from the sums: per set, per format (sums over all sets) and the mean of the formats, the ChatOutEval
value included. The same draws serve every format and every tokenizer, so differences between them are compared on
the same resampled sessions.

Export (`export`): one leaderboard benchmark, `chatouteval`, with cells
`{value: ChatOutEval, ci: [low, high], status: "lossy" | null, overlap: false}`. `status` is `lossy` when the
tokenizer does not give back at least one measured text of any format exactly (`decode(encode(text)) != text`).
`overlap` (a known training source shared with the benchmark) is not known to this tool and is left false for the
leaderboard maintainers to set.
"""
REPLICATES = 1000
SEED = 0
REPO = "github.com/slayerlabs/tokenizer"
TOOL_PATH = "GregA/chatouteval"
LICENCE = "CDLA-Permissive-2.0 (Exgentic) · CC-BY-4.0 (Toolathlon)"
KEY = "chatouteval"
FORMAT_NAMES = {"slayer": "Slayer", "lfm2": "LFM2", "lfm3": "LFM3"}


def bootstrap(m, fmts, toks, values, replicates=REPLICATES, seed=SEED):
    """{tok: {fmt: {metric: [lo, hi] | None, "sets": {set: {metric: [lo, hi] | None}}}, "mean": {metric: ..}}}.

    m: the per-session measurement of `chatouteval.evaluate`; values: sums {key: array of replicates} -> {metric:
    array of replicates or None}."""
    import numpy as np
    rng = np.random.default_rng(seed)
    idx = {s: rng.integers(0, len(d["id"]), size=(replicates, len(d["id"]))) for s, d in m.items()}

    def pick(s, per_session):
        return np.asarray(per_session)[idx[s]].sum(1)

    def ci(x):
        if x is None:
            return None
        lo, hi = np.percentile(x, [2.5, 97.5])
        return [float(lo), float(hi)]

    def cis(v):
        return {k: ci(x) for k, x in v.items()}

    fixed = {(s, f): {k: pick(s, fd[k]) for k in ("chars", "bytes", "tools_bytes")} | {"words": pick(s, d["words"])}
             for s, d in m.items() for f, fd in d["formats"].items() if f in fmts}
    out = {}
    for tok in toks:
        o = out[tok] = {}
        per_fmt = []
        for fmt in fmts:
            per_set = {s: fixed[s, fmt] | {k: pick(s, m[s]["formats"][fmt][k][tok]) for k in ("tokens", "tools_tokens")}
                       for s in m}
            v = values({k: sum(x[k] for x in per_set.values()) for k in next(iter(per_set.values()))})  # pooled
            o[fmt] = cis(v) | {"sets": {s: cis(values(x)) for s, x in per_set.items()}}
            per_fmt.append(v)
        o["mean"] = cis({k: None if any(v[k] is None for v in per_fmt) else np.mean([v[k] for v in per_fmt], axis=0)
                         for k in per_fmt[0]})
    return out


def export(sc, mn, meta):
    """The run as leaderboard data (spec v0.4): the `datasets` entry and `cells` of the benchmark, plus provenance."""
    commit = meta.get("git_commit")
    fmts = list(next(iter(sc.values())))
    return {
        "spec_version": "v0.4",
        "generated_by": {"tool": f"{REPO}/{TOOL_PATH}", "git_commit": commit, "git_dirty": meta.get("git_dirty"),
                         "created": meta.get("created"), "run": meta.get("name"), "smoke_run_limit": meta.get("limit"),
                         "formats": fmts, "tools_weight": meta.get("tools_weight"),
                         "bootstrap": {"replicates": REPLICATES, "seed": SEED, "unit": "session, within each set"}},
        "datasets": [{"key": KEY,
                      "name": "ChatOutEval · agent sessions (" + ", ".join(FORMAT_NAMES.get(f, f) for f in fmts) + ")",
                      "source_repo": REPO, "revision": commit, "license": LICENCE, "text": True,
                      "source_url": f"https://{REPO}/blob/{commit}/{TOOL_PATH}/README.md"}],
        "benchmark_sets": {KEY: [KEY]},
        "cells": {KEY: {t: {"value": mn[t]["score"], "ci": mn[t]["ci"]["score"],
                            "status": "lossy" if any(sc[t][f]["lossy_sessions"] for f in fmts) else None,
                            "overlap": False} for t in sc}},
    }
