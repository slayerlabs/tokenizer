"""Pomiar 30 tokenizerów pierwotnie niezmierzonych, własnym czytnikiem.

  python -I skrypty/pomiar_30.py [--tylko ID ...] [--bez-bzp]

Te same teksty (manifest teksty.json, SHA sprawdzany w pomiar.load_corpora),
te same miary i ta sama procedura co 67 tokenizerów: `pomiar.measure`.
Różnica tylko w ładowaniu: plik autora czytamy `czytnik_wlasny.load`,
zapisujemy skonwertowany tokenizer do katalogu tymczasowego i oddajemy
go niezmienionemu `pomiar.measure`. Wyjście: wyniki_30.json (struktura jak
wyniki.json). Przebieg można wznawiać na podzbiorze przez --tylko:
wyniki wcześniej policzonych id są zachowywane.
"""
import argparse
import datetime
import json
import os
import sys
import tempfile
import tokenizers

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "skrypty"))

import czytnik_wlasny  # noqa: E402
import pomiar  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tylko", nargs="*")
    ap.add_argument("--bez-bzp", action="store_true")
    ap.add_argument("--out", default=os.path.join(ROOT, "wyniki_30.json"))
    a = ap.parse_args()

    src = json.load(open(os.path.join(ROOT, "zrodla.json"), encoding="utf-8"))
    poprzednie = json.load(open(os.path.join(ROOT, "wyniki.json"), encoding="utf-8"))
    ids = list(poprzednie["niezmierzone"].keys())
    assert len(ids) == 30, len(ids)
    man, corp = pomiar.load_corpora(a.bez_bzp)

    out = {"meta": {}, "tokenizery": {}, "niezmierzone": {}}
    if os.path.exists(a.out):
        stary = json.load(open(a.out, encoding="utf-8"))
        out["tokenizery"] = stary.get("tokenizery", {})
        out["niezmierzone"] = stary.get("niezmierzone", {})
    out["meta"] = {"data": datetime.date.today().isoformat(), "tokenizers": tokenizers.__version__,
                   "python": sys.version.split()[0], "add_special_tokens": False,
                   "czytnik": "skrypty/czytnik_wlasny.py (konwersja formatow autorow, bez kodu autorow)",
                   "pomiar": "skrypty/pomiar.py:measure (niezmieniony)",
                   "korpusy": {k: {x: man[k][x] for x in ("dokumenty", "bajty", "sha256_korpusu", "zestaw")}
                               for k in corp}}

    def zapisz():
        with open(a.out, "w", encoding="utf-8", newline="\n") as f:
            json.dump(out, f, ensure_ascii=False, indent=1)
            f.write("\n")

    with tempfile.TemporaryDirectory(prefix="tok30_") as tmp:
        for tid in ids:
            if a.tylko and tid not in a.tylko:
                continue
            e = src[tid]
            info = {k: e.get(k) for k in ("autor", "pr", "rola", "zrodlo", "repo", "ref", "rewizja", "sciezka", "sha256")}
            path = os.path.join(ROOT, "tokenizery", tid, "tokenizer.json")
            assert pomiar.sha_file(path) == e["sha256"], tid  # ten sam plik co w pomiarze 67
            try:
                spec = czytnik_wlasny.parse_file(path)
                tok, _ = czytnik_wlasny.build_tokenizer(spec)
                opis = czytnik_wlasny.describe(path)
                tmp_path = os.path.join(tmp, tid + ".json")
                tok.save(tmp_path)
                r = pomiar.measure(tid, tmp_path, corp, man)
            except Exception as ex:  # tokenizer nieudany -> "nie zmierzono" z powodem
                out["tokenizery"].pop(tid, None)
                out["niezmierzone"][tid] = dict(info, powod="nie zmierzono: %s: %s" % (type(ex).__name__, str(ex)[:200]))
                print("--", tid, "niezmierzony:", ex, flush=True)
                zapisz()
                continue
            out["niezmierzone"].pop(tid, None)
            out["tokenizery"][tid] = dict(info, **r)
            out["tokenizery"][tid]["czytnik"] = opis
            k = r["korpusy"]
            print(tid, r["slownik"]["rozmiar"],
                  *["%s=%.3f" % (n[:14], k[n]["bajty_na_token"]) for n in k
                    if n in ("PL_sib200", "EN_sib200", "KOD_python", "BZP_800")], flush=True)
            zapisz()
    zapisz()
    print("zapisano", a.out, "zmierzone:", len(out["tokenizery"]), "niezmierzone:", len(out["niezmierzone"]))


if __name__ == "__main__":
    main()
