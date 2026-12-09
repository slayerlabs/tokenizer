"""pOnczek-v4 (64K & 128K): Right-to-left 3-digit grouping + multi-newline + 1600MB budget + maxlen=32."""
from __future__ import annotations

import sys
from pathlib import Path

from tokenizers import Tokenizer

ROOT = Path(r"d:\GitPolMATH\TokenizerRL\Oris_Polish_Model_Family\Slayer_Research\slayertok_x1")
sys.path.insert(0, str(ROOT))

import run_x2

# Technique 1: Multi-newline + leading space grouping
run_x2._NL = r"[^\S\r\n]{0,16}[\r\n]{1,16}"
# Technique 2: Right-to-left 3-digit grouping (10000 -> 10 + 000, better for numbers/math/prices)
run_x2._D3 = r"\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))"

mix_v4 = {
    "pl": 0.34,
    "pl_wiki": 0.07,
    "en": 0.20,
    "code": 0.19,
    "agent": 0.05,
    "agent_nemo": 0.04,
    "math": 0.07,
    "eu": 0.02,
    "struct": 0.02,
}

# 1. Train pOnczek-v4-64k
run_x2.TOTAL = 65536
p_v4_64 = run_x2.train_x2(
    "ponczek_v4_64k",
    mix_v4,
    budget_mb=1600.0,
    n_super=24576,
    digits="d3",
    cross_digits=True,
    maxlen=32,
    max_sym=8,
)

# 2. Train pOnczek-v4-128k
run_x2.TOTAL = 131072
p_v4_128 = run_x2.train_x2(
    "ponczek_v4_128k",
    mix_v4,
    budget_mb=1600.0,
    n_super=49152,
    digits="d3",
    cross_digits=True,
    maxlen=32,
    max_sym=8,
)

# 3. Direct 1:1 OOD benchmark vs v9.1 and v3b
pb = ROOT / "public_bench"
slices = {
    k: (pb / fn).read_text(encoding="utf-8")
    for k, fn in [("PL_OOD", "fw2_pl_ood.txt"), ("EN_OOD", "fwe_en_ood.txt"), ("EU_OOD", "eu_ood.txt"), ("MAT_OOD", "math_ood.txt")]
}

v9_64 = list(Path(r"C:\Users\Aleksander\.cache\huggingface\hub\models--SlayerLab--slayer-tokenizer-v9.1-64k\snapshots").glob("*/tokenizer.json"))
v9_128 = list(Path(r"C:\Users\Aleksander\.cache\huggingface\hub\models--SlayerLab--slayer-tokenizer-v9.1-128k\snapshots").glob("*/tokenizer.json"))

toks = [
    ("pOnczek-v3b-64k", str(run_x2.OUT / "ponczek_v3b_64k_ml32.json")),
    ("pOnczek-v4-64k", str(p_v4_64)),
    ("pOnczek-v3-128k", str(run_x2.OUT / "ponczek_v3_128k.json")),
    ("pOnczek-v4-128k", str(p_v4_128)),
]
if v9_64:
    toks.insert(0, ("v9.1-64k", str(v9_64[0])))
if v9_128:
    toks.insert(3, ("v9.1-128k", str(v9_128[0])))

print("\n=== pOnczek-v4 (64K & 128K) vs v9.1 OOD COMPARISON ===", flush=True)
print(f"{'Tokenizer':<20} | {'PL_OOD':>7} {'EN_OOD':>7} {'EU_OOD':>7} {'MAT_OOD':>7} | {'MEAN':>6}", flush=True)
print("-" * 68, flush=True)
for name, p in toks:
    tk = Tokenizer.from_file(p)
    vals = [len(t.encode("utf-8")) / len(tk.encode(t, add_special_tokens=False).ids) for t in slices.values()]
    print(f"{name:<20} | " + " ".join(f"{v:7.3f}" for v in vals) + f" | {sum(vals)/len(vals):6.3f}", flush=True)
