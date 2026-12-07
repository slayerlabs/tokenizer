"""Prompt-boundary cost: how often does a prompt that ends mid-text tokenize differently than the same text inside
a longer document? Superwords make this more frequent (SuperBPE FAQ); the model then continues from a token
sequence it rarely saw in training, unless the runtime does token healing.

Cut points: right after a word (next char is a space) and right after ": " / '"' (typical JSON prompt ends).
Mismatch = encode(prefix) is not a prefix of encode(full doc) token for token.

usage: python boundary.py arek_v8 ours:lines8 ...   (cut points are the same for every tokenizer)
"""
import json, random, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))
import bench_registry as reg

GROUPS = {"pl": ["pl_flores", "pl_fineweb2"], "en": ["en_flores", "en_fineweb_edu"], "code": ["code_fresh"],
          "agent": ["agent_hermes", "agent_mcp"]}
PER_GROUP = 600


def cuts():
    rng = random.Random(11)
    out = {}
    for g, files in GROUPS.items():
        docs = [d[:3000] for f in files for d in (ROOT / "bench" / "data" / f"{f}.txt").read_text(encoding="utf-8").split("\x00\n") if len(d) > 200]
        picks = []
        while len(picks) < PER_GROUP:
            d = rng.choice(docs)
            pos = [m.end() for m in re.finditer(r"\w(?= )|: |\"", d) if 20 < m.end() < len(d) - 20]
            if pos:
                picks.append((d, rng.choice(pos)))
        out[g] = picks
    return out


def main(names):
    cs = cuts()
    print("| tokenizer | " + " | ".join(GROUPS) + " |")
    print("|---|" + "---:|" * len(GROUPS))
    for n in names:
        t = reg.load(n)
        row = []
        for g, picks in cs.items():
            bad = 0
            for d, c in picks:
                p, f = t.encode(d[:c]), t.encode(d)
                bad += f[:len(p)] != p
            row.append(f"{100 * bad / len(picks):.1f}%")
        print(f"| {n} | " + " | ".join(row) + " |", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
