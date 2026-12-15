"""What the Slayer of Tokenizers Leaderboard needs from a ChatOutEval run: 95% confidence intervals and the result
in the leaderboard's data format (`data/leaderboard.json`, spec v0.4).

Confidence interval: percentile bootstrap over sessions, `REPLICATES` replicates with a fixed seed. Each replicate
draws the sessions of every set with replacement, separately per set, and recomputes the set values (ratio of sums),
the value of each format (ratio of the sums over all sets) and the mean of the formats. The same draws serve every format and
every tokenizer, so differences between them are compared on the same resampled sessions.

Export (`export`): one leaderboard benchmark per chat format, `chatout_<format>`, with cells
`{value: BPT, ci: [low, high], status: "lossy" | null, overlap: false}`; `status` is `lossy` when the tokenizer does
not give back at least one measured text exactly (`decode(encode(text)) != text`). `overlap` (a known training source
shared with the benchmark) is not known to this tool and is left false for the leaderboard maintainers to set. The
mean of the formats is not exported as a benchmark: the leaderboard averages the benchmarks it selects.
"""
REPLICATES = 1000
SEED = 0
REPO = "github.com/slayerlabs/tokenizer"
TOOL_PATH = "GregA/chatouteval"
LICENCE = "CDLA-Permissive-2.0 (Exgentic) · CC-BY-4.0 (Toolathlon)"
FORMAT_NAMES = {"slayer": "ChatOutEval · Slayer (ChatML, Hermes JSON)", "lfm2": "ChatOutEval · LFM2 (Python calls)",
                "lfm3": "ChatOutEval · LFM3 (XML parameters)"}


def bootstrap(m, fmts, toks, metrics, replicates=REPLICATES, seed=SEED):
    """{tok: {fmt: {metric: [lo, hi], "sets": {set: {metric: [lo, hi]}}}, "mean": {metric: [lo, hi]}}}.

    m: the per-session measurement of `chatouteval.evaluate`; metrics: {metric: numerator key or "words"}."""
    import numpy as np
    rng = np.random.default_rng(seed)
    idx = {s: rng.integers(0, len(d["id"]), size=(replicates, len(d["id"]))) for s, d in m.items()}

    def sums(s, fmt, tok, metric):
        """(numerator, denominator) sums of each replicate of set s."""
        d, i = m[s], idx[s]
        tokens = np.asarray(d["formats"][fmt]["tokens"][tok])[i].sum(1)
        if metric == "fertility":
            return tokens, np.asarray(d["words"])[i].sum(1)
        return np.asarray(d["formats"][fmt][metrics[metric]])[i].sum(1), tokens

    def ci(x):
        lo, hi = np.percentile(x, [2.5, 97.5])
        return [float(lo), float(hi)]

    out = {}
    for tok in toks:
        out[tok] = {"mean": {}}
        per_fmt = {met: [] for met in metrics}
        for fmt in fmts:
            o = out[tok][fmt] = {"sets": {s: {} for s in m}}
            for met in metrics:
                sets = {s: sums(s, fmt, tok, met) for s in m}
                for s, (num, den) in sets.items():
                    o["sets"][s][met] = ci(num / den)
                fmt_rep = sum(num for num, _ in sets.values()) / sum(den for _, den in sets.values())  # pooled
                o[met] = ci(fmt_rep)
                per_fmt[met].append(fmt_rep)
        for met, reps in per_fmt.items():
            out[tok]["mean"][met] = ci(np.mean(reps, axis=0))
    return out


def export(sc, meta):
    """The run as leaderboard data (spec v0.4): `datasets` entries and `cells`, plus provenance."""
    commit = meta.get("git_commit")
    fmts = list(next(iter(sc.values())))
    keys = {f: f"chatout_{f}" for f in fmts}
    return {
        "spec_version": "v0.4",
        "generated_by": {"tool": f"{REPO}/{TOOL_PATH}", "git_commit": commit, "git_dirty": meta.get("git_dirty"),
                         "created": meta.get("created"), "run": meta.get("name"), "smoke_run_limit": meta.get("limit"),
                         "bootstrap": {"replicates": REPLICATES, "seed": SEED, "unit": "session, within each set"}},
        "datasets": [{"key": keys[f], "name": FORMAT_NAMES.get(f, f"ChatOutEval · {f}"), "source_repo": REPO,
                      "revision": commit, "license": LICENCE, "text": True,
                      "source_url": f"https://{REPO}/blob/{commit}/{TOOL_PATH}/README.md"} for f in fmts],
        "benchmark_sets": {"chatouteval": list(keys.values())},
        "cells": {keys[f]: {t: {"value": sc[t][f]["bpt"], "ci": sc[t][f]["ci"]["bpt"],
                                "status": "lossy" if sc[t][f]["lossy_sessions"] else None, "overlap": False}
                            for t in sc} for f in fmts},
    }
