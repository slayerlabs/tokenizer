"""B/token of arek_v8 / cleanl16 / lines16p on Arek's v8_heldout (v8_heldout.py fetch), per domain and per agent part."""
import json
from pathlib import Path
from tokenizers import Tokenizer
T = {k: Tokenizer.from_file(f"../{k}.json") for k in ("arek_v8", "cleanl16", "lines16p")}
man = json.load(open("v8_heldout_manifest.json"))
CPFT_OVERLAP = {"cpft-php", "cpft-ruby", "cpft-swift", "cpft-markdown", "cpft-html", "cpft-json", "cpft-scala", "cpft-xml"}
def row(name, docs):
    nb = sum(len(d.encode()) for d in docs)
    r = {k: nb / sum(len(e.ids) for e in t.encode_batch(docs, add_special_tokens=False)) for k, t in T.items()}
    print(f"| {name} | {len(docs)} | {nb:,} | " + " | ".join(f"{v:.3f}" for v in r.values()) + f" | {r['cleanl16']/r['arek_v8']-1:+.1%} | {r['lines16p']/r['arek_v8']-1:+.1%} |", flush=True)
print("| set | docs | bytes | v8 | cleanl16 | lines16p | clean/v8 | lines/v8 |\n|---|---:|---:|---:|---:|---:|---:|---:|")
D = {}
for dom in ("pl", "en", "code", "math", "agent"):
    D[dom] = [d for d in Path(f"v8_heldout/{dom}.txt").read_text(encoding="utf-8").split("\x00\n") if d]
    row(dom, D[dom])
i, clean = 0, []
for p in man["domains"]["agent"]["sources"]:
    part = D["agent"][i:i + p["docs"]]; i += p["docs"]
    if part:
        row("agent/" + p["name"], part)
        if p["name"] not in CPFT_OVERLAP: clean += part
row("agent minus cpft parts overlapping our corpus", clean)
