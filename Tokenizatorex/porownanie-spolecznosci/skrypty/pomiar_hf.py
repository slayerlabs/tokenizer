"""Pomiar 8 tokenizerów PiotrSty z HF (rewizje z leaderboard.json).

  python -I skrypty/pomiar_hf.py [--tylko ID ...] [--bez-bzp]

Dokładnie jak skrypty/pomiar_30.py: te same teksty (manifest teksty.json,
SHA sprawdzany w pomiar.load_corpora), te same miary i ta sama, niezmieniona
procedura skrypty/pomiar.py:measure. Źródło listy: zrodla_hf.json (SHA-256
pliku sprawdzane przed pomiarem). Wyjście: wyniki_hf.json (struktura jak
wyniki.json). Przebieg można wznawiać na podzbiorze przez --tylko.

Wyjątek jawnie odnotowywany: jeśli niezmieniony measure() pada na korpusie
BZP (np. Unigram bez unk_id na dokumencie ze znakiem spoza słownika),
tokenizer jest mierzony procedurą z --bez-bzp (opcja istniejąca w pomiar.py),
a błąd kodowania BZP (liczba dokumentów, komunikat biblioteki) jest zapisany
w polu "bzp_blad_kodowania" — liczby pozostałych korpusów są wtedy pełne,
kolumna BZP pozostaje pusta i w raporcie oznaczona jako błąd, nie jako wynik.
Dodatkowo dla każdego tokenizera zapisywana jest obecność 256 tokenów
bajtowych alfabetu ByteLevel (pole tokeny_bajtowe_256; Ċ to znak bajtu 0x0A).
"""
import argparse
import datetime
import json
import os
import sys
import tokenizers

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "skrypty"))

import pomiar  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tylko", nargs="*")
    ap.add_argument("--bez-bzp", action="store_true")
    ap.add_argument("--out", default=os.path.join(ROOT, "wyniki_hf.json"))
    a = ap.parse_args()

    src_doc = json.load(open(os.path.join(ROOT, "zrodla_hf.json"), encoding="utf-8"))
    src = src_doc["tokenizery"]
    man, corp = pomiar.load_corpora(a.bez_bzp)

    out = {"meta": {}, "tokenizery": {}, "niezmierzone": {}}
    if os.path.exists(a.out):
        stary = json.load(open(a.out, encoding="utf-8"))
        out["tokenizery"] = stary.get("tokenizery", {})
        out["niezmierzone"] = stary.get("niezmierzone", {})
    out["meta"] = {"data": datetime.date.today().isoformat(), "tokenizers": tokenizers.__version__,
                   "python": sys.version.split()[0], "add_special_tokens": False,
                   "leaderboard": src_doc.get("leaderboard"),
                   "pomiar": "skrypty/pomiar.py:measure (niezmieniony)",
                   "korpusy": {k: {x: man[k][x] for x in ("dokumenty", "bajty", "sha256_korpusu", "zestaw")}
                               for k in corp}}

    def zapisz():
        with open(a.out, "w", encoding="utf-8", newline="\n") as f:
            json.dump(out, f, ensure_ascii=False, indent=1)
            f.write("\n")

    for tid, e in src.items():
        if a.tylko and tid not in a.tylko:
            continue
        info = {k: e.get(k) for k in ("autor", "pr", "rola", "zrodlo", "repo", "ref",
                                      "rewizja", "rewizja_zrodlo", "sciezka", "sha256")}
        if not e.get("ok"):
            out["niezmierzone"][tid] = dict(info, powod="nie pobrano: " + e.get("blad", "?"))
            zapisz()
            continue
        path = os.path.join(ROOT, "tokenizery", tid, "tokenizer.json")
        assert pomiar.sha_file(path) == e["sha256"], tid
        try:
            Tokenizer.from_file(path)
        except Exception as ex:
            out["tokenizery"].pop(tid, None)
            out["niezmierzone"][tid] = dict(
                info, powod="nie zmierzono: wymaga własnego kodu (plik nie jest w formacie biblioteki tokenizers: %s)"
                % str(ex).split("\n")[0][:80])
            print("--", tid, "niezmierzony", flush=True)
            zapisz()
            continue
        # obecność 256 tokenów bajtowych ByteLevel (pojedyncze znaki alfabetu, np. Ċ = bajt 0x0A)
        vocab = Tokenizer.from_file(path).get_vocab(with_added_tokens=True)
        brakujace = [b for b in range(256) if pomiar.B2C[b] not in vocab]
        extra256 = {
            "obecne_jako_pojedyncze": 256 - len(brakujace),
            "brakujace_bajty": brakujace,
            "czy_wszystkie_256": not brakujace,
            "ma_C_podwojny_newline_C": (pomiar.B2C[0x0A] in vocab),
        }
        blad_bzp = None
        try:
            r = pomiar.measure(tid, path, corp, man)
        except Exception as ex:
            # pełny measure padł (zwykle kodowanie BZP); mierz bez BZP, błąd zapisz jawnie
            tok = Tokenizer.from_file(path)
            padniete = []
            for i, t in enumerate(corp.get("BZP_800", [])):
                try:
                    tok.encode(t, **pomiar.ADD)
                except Exception:
                    padniete.append(i)
            blad_bzp = {
                "blad_pelnego_pomiaru": "%s: %s" % (type(ex).__name__, str(ex)[:200]),
                "dokumenty_BZP_z_bledem_kodowania": len(padniete),
                "indeksy_dokumentow_BZP": padniete,
                "dokumenty_BZP": len(corp.get("BZP_800", [])),
                "pomiar_bez": "BZP_800",
            }
            _, corp_bez = pomiar.load_corpora(True)
            r = pomiar.measure(tid, path, corp_bez, man)
        out["niezmierzone"].pop(tid, None)
        out["tokenizery"][tid] = dict(info, **r)
        out["tokenizery"][tid]["tokeny_bajtowe_256"] = extra256
        if blad_bzp:
            out["tokenizery"][tid]["bzp_blad_kodowania"] = blad_bzp
            print("  UWAGA", tid, "pełny pomiar padł:", blad_bzp["blad_pelnego_pomiaru"],
                  "| dokumenty BZP z błędem:", blad_bzp["dokumenty_BZP_z_bledem_kodowania"], flush=True)
        k = r["korpusy"]
        print(tid, r["slownik"]["rozmiar"],
              *["%s=%.3f" % (n[:14], k[n]["bajty_na_token"]) for n in k
                if n in ("PL_sib200", "EN_sib200", "KOD_python", "BZP_800")], flush=True)
        zapisz()
    zapisz()
    print("zapisano", a.out, "zmierzone:", len(out["tokenizery"]), "niezmierzone:", len(out["niezmierzone"]))


if __name__ == "__main__":
    main()
