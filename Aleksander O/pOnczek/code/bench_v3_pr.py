"""Full 7-axis OOD benchmark + hygiene check for pOnczek-v3 (32K/64K/128K) vs v9.1, Ania, Arek, DynaWord."""
from __future__ import annotations

import json
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

ROOT = Path(r"d:\GitPolMATH\TokenizerRL\Oris_Polish_Model_Family\Slayer_Research\slayertok_x1")
sys.path.insert(0, str(ROOT))

from eval_harness import build_independent_eval_suite

PB = ROOT / "public_bench"
OUT = ROOT / "artifacts"
REF = Path(r"d:\GitPolMATH\TokenizerRL\Oris_Polish_Model_Family\Slayer_Research\slayertok_next\out")

local = build_independent_eval_suite()
slices = {
    "PL": (PB / "fw2_pl_ood.txt").read_text(encoding="utf-8"),
    "EN": (PB / "fwe_en_ood.txt").read_text(encoding="utf-8"),
    "KOD": local["Code_Py"],
    "EU": (PB / "eu_ood.txt").read_text(encoding="utf-8"),
    "MAT": (PB / "math_ood.txt").read_text(encoding="utf-8"),
    "CHAT": local["Agent_Real"],
    "STRUCT": local["Struct_OOD"],
}

v9_64 = hf_hub_download("SlayerLab/slayer-tokenizer-v9.1-64k", "tokenizer.json")
v9_128 = hf_hub_download("SlayerLab/slayer-tokenizer-v9.1-128k", "tokenizer.json")

cands = [
    ("pOnczek-v3-128k", 131072, OUT / "ponczek_v4_128k.json"),
    ("v9.1-128k", 131072, Path(v9_128)),
    ("pOnczek-v3-64k", 65536, OUT / "ponczek_v4_64k.json"),
    ("v9.1-64k", 65536, Path(v9_64)),
    ("pOnczek-v2-64k", 65536, OUT / "ponczek_v2_sw26k.json"),
    ("pOnczek-v1-64k", 65536, OUT / "x2_crossdig_sw22k.json"),
    ("ania_tok64k", 65536, REF / "ania_tok64k.json"),
    ("arek_v8", 65536, REF / "arek_v8_64k.json"),
    ("pOnczek-v3-32k", 32768, OUT / "ponczek_v4_32k.json"),
]

print("| Tokenizer | Vocab | PL | EN | KOD | PRIMARY | EU | MAT | CHAT | STRUCT | SCORE7 |")
print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
rows = {}
for name, vocab, path in cands:
    if not path.exists():
        continue
    tk = Tokenizer.from_file(str(path))
    sc = {}
    for k, txt in slices.items():
        ids = tk.encode(txt, add_special_tokens=False).ids
        sc[k] = len(txt.encode("utf-8")) / max(1, len(ids))
    prim = (sc["PL"] + sc["EN"] + sc["KOD"]) / 3.0
    s7 = sum(sc.values()) / len(sc)
    rows[name] = {"vocab": tk.get_vocab_size(), "bpt": sc, "primary": prim, "score7": s7}
    print(
        f"| {name} | {tk.get_vocab_size():,} | {sc['PL']:.3f} | {sc['EN']:.3f} | {sc['KOD']:.3f} | "
        f"**{prim:.3f}** | {sc['EU']:.3f} | {sc['MAT']:.3f} | {sc['CHAT']:.3f} | {sc['STRUCT']:.3f} | **{s7:.3f}** |"
    )

# Hygiene & roundtrip check for pOnczek-v3 family
test_str = "Zażółć gęślą jaźń! 1234567890\n\n```python\ndef f(x):\n    return x**2\n```\n{\"key\": \"wartość\", \"ok\": true}\nÜbung français español"
print("\n=== HYGIENE & ROUNDTRIP CHECK ===")
for name, _, path in [cands[0], cands[2], cands[-1]]:
    tk = Tokenizer.from_file(str(path))
    enc = tk.encode(test_str, add_special_tokens=False)
    dec = tk.decode(enc.ids, skip_special_tokens=False)
    rt = (dec == test_str)
    print(f"{name}: vocab={tk.get_vocab_size()}, roundtrip_100pct={rt}, test_tokens={len(enc.ids)}")

(OUT / "ponczek_v3_pr_bench.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
