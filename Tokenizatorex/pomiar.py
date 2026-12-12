"""Kompresja i proste próby dla dowolnych plików tokenizer.json (HF `tokenizers`).

Bajty UTF-8 na token na stałych korpusach, tokeny na słowo, próby na krótkich
ciągach (kwoty, NIP, daty), kara za NFD, podmiana znaku jak w OCR, round-trip
i SHA-256 każdego pliku tokenizera. Wszystko do jednego pliku JSON.

Użycie (ścieżki do danych podaje się jawnie; jak zbudować próbki: probki/README.md):

  python pomiar.py --out wyniki/pomiar.json \
      --bzp probki/dane/bzp_800.jsonl \
      --pl-dir probki/dane/polish --sib-dir probki/dane/sib200 \
      --code-dir sciezka/do/tokenizatorex@4afe4f8 \
      --tokenizers tkx-32k=tokenizatorex-2.2-32k/tokenizer.json \
                   slayer-v9.2-64k=slayer-tokenizer-v9.2-64k/tokenizer.json

Wymaga: Python 3.10+, `tokenizers` (mierzone na 0.23.3).
Kodowanie zawsze z `add_special_tokens=False`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import sys
import time
import unicodedata

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# 7 plików Pythona z publicznego repo github.com/adgr3/tokenizatorex
# (commit 4afe4f85548e510b5ab43ec5aa61aafc4fd8c3e2), czytane w trybie tekstowym.
CODE_FILES = ["superbpe.py", "train.py", "export_hf.py", "benchmark.py",
              "evaluate.py", "prepare_data.py", "demo.py"]

PROBES = {
    "kwota_1": "1 234 567,89 zł",
    "kwota_2": "Kwota zamówienia: 1 234 567,89 zł netto",
    "nip_z_myslnikami": "526-104-08-28",
    "nip_bez": "5261040828",
    "regon9": "351555980",
    "regon14": "35155598000012",
    "data_iso": "2024-01-19",
    "data_pl": "19.01.2024",
    "cpv": "45233140-2",
    "rok_2024": "w roku 2024 r.",
    "liczba_7cyfr": "1234567",
    "liczba_10cyfr": "1234567890",
    "znak_sprawy": "ZP.271.12.2026",
    "skrot_dzu": "Dz.U. z 2024 r. poz. 1320",
    "skrot_art": "art. 5 ust. 1 pkt 2",
    "skrot_tj": "z późn. zm. t.j. m.in. np.",
    "pangram": "Zażółć gęślą jaźń",
    "lata": " ".join(str(y) for y in range(2015, 2036)),
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_jsonl_texts(path):
    texts = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                texts.append(json.loads(line).get("text", ""))
    return texts


def load_corpora(a):
    corp = {"BZP": load_jsonl_texts(a.bzp)}
    for fn in sorted(os.listdir(a.pl_dir)):
        if fn.endswith(".jsonl"):
            corp[f"PL:{fn[:-6]}"] = load_jsonl_texts(os.path.join(a.pl_dir, fn))
    corp["PL:sib200"] = load_jsonl_texts(os.path.join(a.sib_dir, "pol_Latn.jsonl"))
    corp["EN:sib200"] = load_jsonl_texts(os.path.join(a.sib_dir, "eng_Latn.jsonl"))
    code = []
    if a.code_dir:
        for fn in CODE_FILES:
            p = os.path.join(a.code_dir, fn)
            if os.path.isfile(p):
                code.append(open(p, encoding="utf-8").read())
    corp["CODE:repo_py"] = code
    return corp


def encode_docs(tok, texts):
    total_tok = 0
    ids_used = set()
    for t in texts:
        ids = tok.encode(t, add_special_tokens=False).ids
        total_tok += len(ids)
        ids_used.update(ids)
    return total_tok, ids_used


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--bzp", required=True, help="JSONL z polem text (ogłoszenia BZP)")
    ap.add_argument("--pl-dir", required=True, help="katalog z <domena>.jsonl (polish-dynaword)")
    ap.add_argument("--sib-dir", required=True, help="katalog z pol_Latn.jsonl i eng_Latn.jsonl")
    ap.add_argument("--code-dir", default=None, help="katalog z plikami CODE_FILES")
    ap.add_argument("--tokenizers", nargs="+", required=True,
                    help="nazwa=ścieżka/tokenizer.json")
    ap.add_argument("--soft-docs", type=int, default=50,
                    help="liczba dok. BZP do testu NFD/OCR/round-trip (domyślnie 50)")
    a = ap.parse_args()

    from tokenizers import Tokenizer

    corp = load_corpora(a)
    toks = {}
    meta = {}
    for spec in a.tokenizers:
        name, path = spec.split("=", 1)
        toks[name] = Tokenizer.from_file(path)
        meta[name] = {
            "sha256": sha256(path),
            "vocab_size": toks[name].get_vocab_size(),
        }
        print(f"# {name}: vocab={meta[name]['vocab_size']} sha={meta[name]['sha256'][:12]}")

    results = {"tokenizers": meta, "corpora": {}, "unused_union": {}, "probes": {},
               "nfd": {}, "ocr": {}, "roundtrip": {}, "speed": {},
               "native_nonnfc_bzp": None}

    bzp = corp["BZP"]
    nonnfc = sum(1 for t in bzp if unicodedata.normalize("NFC", t) != t)
    results["native_nonnfc_bzp"] = {"docs": nonnfc, "of": len(bzp)}

    used_union = {name: set() for name in toks}  # wszystkie korpusy poza kodem
    for cname, texts in corp.items():
        nbytes = sum(len(t.encode("utf-8")) for t in texts)
        nwords = sum(len(t.split()) for t in texts)
        entry = {"docs": len(texts), "bytes": nbytes, "words": nwords}
        results["corpora"][cname] = entry
        for name, tok in toks.items():
            t0 = time.time()
            ntok, used = encode_docs(tok, texts)
            el = time.time() - t0
            entry[name] = {
                "tokens": ntok,
                "bytes_per_token": round(nbytes / ntok, 4) if ntok else None,
                "tokens_per_word": round(ntok / nwords, 4) if nwords else None,
                "mb_per_s": round(nbytes / 1e6 / el, 3) if el > 0 else None,
                "used_tokens": len(used),
            }
            if not cname.startswith("CODE:"):
                used_union[name] |= used
            print(f"  {cname} {name}: {ntok} tok, {entry[name]['bytes_per_token']} B/tok")

    # tokeny słownika nieużyte ani razu na BZP + PL + SIB-200 PL/EN ("martwe")
    results["unused_union"] = {
        name: {"unused": toks[name].get_vocab_size() - len(u),
               "unused_pct": round(100 * (toks[name].get_vocab_size() - len(u))
                                   / toks[name].get_vocab_size(), 2)}
        for name, u in used_union.items()}

    # próby: podział krótkich ciągów na tokeny
    for pname, text in PROBES.items():
        results["probes"][pname] = {"text": text}
        for name, tok in toks.items():
            ids = tok.encode(text, add_special_tokens=False).ids
            pieces = [tok.decode([i], skip_special_tokens=False) for i in ids]
            results["probes"][pname][name] = {"n": len(ids), "pieces": pieces}

    # koszt roku 2015-2035 w zdaniu
    results["lata_koszt"] = {}
    for name, tok in toks.items():
        costs = {}
        for y in range(2015, 2036):
            s = f"w roku {y} r. zadanie"
            costs[str(y)] = len(tok.encode(s, add_special_tokens=False).ids)
        vals = list(costs.values())
        results["lata_koszt"][name] = {
            "min": min(vals), "max": max(vals), "all_equal": len(set(vals)) == 1,
            "per_year": costs}

    # NFD / OCR / round-trip na pierwszych --soft-docs dok. BZP
    sample = bzp[:a.soft_docs]
    pangram_nfd = unicodedata.normalize("NFD", PROBES["pangram"])
    ocr_sample = []
    for t in sample:
        chars = list(t)
        n = 0
        for i, ch in enumerate(chars):
            if ch == "ś" and n < 5:
                chars[i] = "\ufffd"
                n += 1
        ocr_sample.append("".join(chars))
    for name, tok in toks.items():
        base = sum(len(tok.encode(t, add_special_tokens=False).ids) for t in sample)
        nfd = sum(len(tok.encode(unicodedata.normalize("NFD", t),
                                 add_special_tokens=False).ids) for t in sample)
        nfc_of_nfd = sum(len(tok.encode(unicodedata.normalize("NFC", unicodedata.normalize("NFD", t)),
                                        add_special_tokens=False).ids) for t in sample)
        ocr = sum(len(tok.encode(t, add_special_tokens=False).ids) for t in ocr_sample)
        results["nfd"][name] = {
            "bzp50_tokens": base, "bzp50_nfd_tokens": nfd,
            "ratio_nfd": round(nfd / base, 4) if base else None,
            "ratio_nfc_of_nfd": round(nfc_of_nfd / base, 4) if base else None,
            "pangram_nfc": len(tok.encode(PROBES["pangram"], add_special_tokens=False).ids),
            "pangram_nfd": len(tok.encode(pangram_nfd, add_special_tokens=False).ids),
        }
        results["ocr"][name] = {"ratio": round(ocr / base, 4) if base else None,
                                "tokens": ocr}
        # round-trip: decode(encode(x)) == x oraz == NFC(x)
        rt_exact = rt_nfc = 0
        for t in sample:
            ids = tok.encode(t, add_special_tokens=False).ids
            dec = tok.decode(ids, skip_special_tokens=False)
            rt_exact += dec == t
            rt_nfc += dec == unicodedata.normalize("NFC", t)
        results["roundtrip"][name] = {
            "exact": rt_exact, "nfc": rt_nfc, "of": len(sample)}
        # szybkość: mediana z 3 przebiegów na 100 dok. BZP (zależy od maszyny)
        speeds = []
        for _ in range(3):
            t0 = time.time()
            for t in bzp[:100]:
                tok.encode(t, add_special_tokens=False)
            speeds.append(sum(len(t.encode("utf-8")) for t in bzp[:100]) / 1e6 / (time.time() - t0))
        results["speed"][name] = {"mb_per_s_median_bzp100": round(statistics.median(speeds), 3)}

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print("zapisano", a.out)


if __name__ == "__main__":
    main()
