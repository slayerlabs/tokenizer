"""Reship a tokenizer.json with a different `pre_tokenizer` block (vocab, merges, decoder untouched).

Used to make the SuperBPE variants load as a stock llama.cpp preset: the HF tokenizer is rewritten with the
pre-tokenizer of the target preset (e.g. `superbpe`, `seed-coder`), and the GGUF is then converted with
`tokenizer.ggml.pre` set to that preset name. Ids are not changed by this script; check the effect with
llamacpp_parity.py and by encoding a corpus with both files.

Usage:
  python reship_pretokenizer.py --in tokenizer.json --block preset_block.json --out tokenizer_swapped.json

preset_block.json holds the preset's pre_tokenizer object as in the preset's own tokenizer.json, ending with
ByteLevel(add_prefix_space=false, use_regex=false). Example, preset `superbpe`:
{"type": "Sequence", "pretokenizers": [{"type": "Digits", "individual_digits": false},
 {"type": "Split", "pattern": {"Regex": "(?=(\\d{3})+(?!\\d))"}, "behavior": "Isolated", "invert": false},
 {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false}]}
"""
import argparse, json

ap = argparse.ArgumentParser()
ap.add_argument("--in", dest="src", required=True)
ap.add_argument("--block", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()

tok = json.load(open(a.src, encoding="utf-8"))
block = json.load(open(a.block, encoding="utf-8"))
tok["pre_tokenizer"] = block
with open(a.out, "w", encoding="utf-8") as f:
    json.dump(tok, f, ensure_ascii=False, indent=2)
print("pre_tokenizer replaced; vocab size", len(tok["model"]["vocab"]), "merges", len(tok["model"]["merges"]))
