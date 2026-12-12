"""Drugi, niezależny przebieg: inna ścieżka kodu i inne wczytanie tekstów niż w pomiar.py.

  python -I skrypty/kontrola.py

Różnice wobec pomiar.py (celowe):
  * tokenizer ładowany przez transformers.PreTrainedTokenizerFast(tokenizer_file=...), nie tokenizers.Tokenizer,
  * kodowanie dokument po dokumencie (bez encode_batch), dekodowanie przez transformers,
  * teksty czytane wprost ze źródeł (TSV SIB-200, pliki CPython, JSONL dynaword/BZP), nie z teksty/*.jsonl,
  * nic nie jest importowane z pomiar.py.
Porównuje liczbę tokenów i round-trip z wyniki.json; zapisuje kontrola.json.
"""
import glob
import json
import os
import sys

from transformers import PreTrainedTokenizerFast

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DYN = os.environ.get("DYNAWORD_DIR", "data/polish-dynaword")
BZP = os.environ.get("BZP_JSONL", "data/bzp/proba.jsonl")
TOKS = ["TOKENIZATOREX-2.2-32k", "Slayer-v9.1-64k", "pOnczek-v3-128k", "Hipek-128k", "Slayer-v11.1-64k-PP"]


def sib(lang):
    rows = {}
    for p in glob.glob(os.path.join(R, "teksty", "zrodla", "sib200", lang + "_*.tsv")):
        with open(p, "rb") as f:
            lines = f.read().decode("utf-8").split("\n")
        for line in lines[1:]:
            line = line.rstrip("\r")
            if line:
                idx, _cat, text = line.split("\t", 2)
                rows[int(idx)] = text
    return [rows[k] for k in sorted(rows)]


def jl(p):
    out = []
    with open(p, "rb") as f:
        for line in f:
            if line.strip():
                out.append(json.loads(line.decode("utf-8"))["text"])
    return out


def cpy(names):
    return [open(os.path.join(R, "teksty", "zrodla", "cpython", n), "rb").read().decode("utf-8") for n in names]


CORP = {
    "PL_sib200": sib("pol_Latn"),
    "EN_sib200": sib("eng_Latn"),
    "PL_dynaword_dziennik_ustaw": jl(os.path.join(DYN, "dziennik_ustaw.jsonl")),
    "PL_dynaword_wikipedia": jl(os.path.join(DYN, "wikipedia.jsonl")),
    "KOD_python": cpy(["Lib__json__decoder.py", "Lib__json__encoder.py", "Lib__heapq.py", "Lib__bisect.py",
                       "Lib__textwrap.py", "Lib__fnmatch.py", "Lib__glob.py", "Lib__shlex.py", "Lib__string.py",
                       "Lib__csv.py", "Lib__queue.py", "Lib__statistics.py"]),
    "KOD_c": cpy(["Objects__tupleobject.c", "Objects__boolobject.c", "Modules___bisectmodule.c",
                  "Modules___heapqmodule.c"]),
}
if os.path.isfile(BZP):
    CORP["BZP_800"] = jl(BZP)

main = json.load(open(os.path.join(R, "wyniki.json"), encoding="utf-8"))["tokenizery"]
out = {"opis": "transformers.PreTrainedTokenizerFast, dokument po dokumencie; porównanie z wyniki.json",
       "porownania": [], "zgodne": 0, "wszystkie": 0}
for tid in TOKS:
    tok = PreTrainedTokenizerFast(tokenizer_file=os.path.join(R, "tokenizery", tid, "tokenizer.json"),
                                  clean_up_tokenization_spaces=False)
    for cname, texts in CORP.items():
        nb = nt = rt = 0
        for t in texts:
            ids = tok(t, add_special_tokens=False)["input_ids"]
            nb += len(t.encode("utf-8"))
            nt += len(ids)
            rt += tok.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False) == t
        m = main[tid]["korpusy"][cname]
        ok = (nb == m["bajty"] and nt == m["tokeny"] and rt == m["roundtrip_dokladny"])
        out["wszystkie"] += 1
        out["zgodne"] += ok
        out["porownania"].append({
            "tokenizer": tid, "korpus": cname, "zgodne": bool(ok),
            "kontrola": {"bajty": nb, "tokeny": nt, "bajty_na_token": round(nb / nt, 4), "roundtrip_dokladny": rt},
            "pomiar": {"bajty": m["bajty"], "tokeny": m["tokeny"], "bajty_na_token": m["bajty_na_token"],
                       "roundtrip_dokladny": m["roundtrip_dokladny"]}})
        print("OK " if ok else "ROZNICA", tid, cname, nb, nt, rt, "| pomiar:", m["bajty"], m["tokeny"],
              m["roundtrip_dokladny"], flush=True)
print("zgodne %d / %d" % (out["zgodne"], out["wszystkie"]))
with open(os.path.join(R, "kontrola.json"), "w", encoding="utf-8", newline="\n") as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
    f.write("\n")
