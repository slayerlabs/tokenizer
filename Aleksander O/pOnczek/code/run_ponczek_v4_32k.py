"""Train pOnczek-v4-32k (32,768 vocab, 12,288 SuperBPE merges) using the winning v4 recipe."""
from __future__ import annotations

import sys
from pathlib import Path

from tokenizers import Tokenizer

ROOT = Path(r"d:\GitPolMATH\TokenizerRL\Oris_Polish_Model_Family\Slayer_Research\slayertok_x1")
sys.path.insert(0, str(ROOT))

import run_x2

run_x2._NL = r"[^\S\r\n]{0,16}[\r\n]{1,16}"
run_x2._D3 = r"\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))"
run_x2.TOTAL = 32768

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

p_v4_32 = run_x2.train_x2(
    "ponczek_v4_32k",
    mix_v4,
    budget_mb=1600.0,
    n_super=12288,
    digits="d3",
    cross_digits=True,
    maxlen=32,
    max_sym=8,
)

pb = ROOT / "public_bench"
slices = {
    k: (pb / fn).read_text(encoding="utf-8")
    for k, fn in [("PL_OOD", "fw2_pl_ood.txt"), ("EN_OOD", "fwe_en_ood.txt"), ("EU_OOD", "eu_ood.txt"), ("MAT_OOD", "math_ood.txt")]
}

tk = Tokenizer.from_file(str(p_v4_32))
vals = [len(t.encode("utf-8")) / len(tk.encode(t, add_special_tokens=False).ids) for t in slices.values()]
print("\n=== pOnczek-v4-32k OOD RESULT ===", flush=True)
print(f"{'pOnczek-v4-32k':<20} | " + " ".join(f"{v:7.3f}" for v in vals) + f" | {sum(vals)/len(vals):6.3f}", flush=True)
