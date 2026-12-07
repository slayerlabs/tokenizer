"""Share of Arek's v8_heldout docs whose long lines (>=60 chars) appear verbatim in our tokenizer corpus pool."""
import hashlib, json, sys
from pathlib import Path
CORP = Path("../../tok64k/corpus")
man = json.load(open("v8_heldout_manifest.json"))
def h(s): return hashlib.blake2b(s.encode(), digest_size=8).digest()
for dom in sys.argv[1:]:
    seen = set()
    with open(CORP / f"{dom}.txt", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.rstrip("\n").replace("\x00", "")
            if len(line) >= 60: seen.add(h(line))
    docs = [d for d in Path(f"v8_heldout/{dom}.txt").read_text(encoding="utf-8").split("\x00\n") if d]
    # agent: split docs back into the manifest parts
    parts = [(p["name"], p["docs"]) for p in man["domains"][dom]["sources"]] if dom == "agent" else [(dom, len(docs))]
    i = 0
    for name, n in parts:
        if not n: continue
        hit_docs, tot_l, hit_l = 0, 0, 0
        for d in docs[i:i + n]:
            ls = [l for l in d.split("\n") if len(l) >= 60]
            k = sum(h(l) in seen for l in ls)
            tot_l += len(ls); hit_l += k
            hit_docs += bool(ls) and k / len(ls) >= 0.5
        print(f"OVERLAP {dom}/{name}: docs={n} docs_with>=50%_long_lines_in_our_pool={hit_docs} long_lines_hit={hit_l}/{tot_l}", flush=True)
        i += n
