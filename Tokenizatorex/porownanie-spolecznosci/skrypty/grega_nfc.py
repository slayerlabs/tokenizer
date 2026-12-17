"""GregA v6.0c: kara NFD bez normalizatora i z dodanym normalizatorem NFC (kopia).

  python -I skrypty/grega_nfc.py

Twierdzenie z komentarza GregA w PR #42 (grzegorz-aniol, 2026-12-13,
https://github.com/slayerlabs/tokenizer/pull/42#issuecomment-7670252168):
normalizacja do NFC przed tokenizacją daje ten sam wynik co tekst NFC
(przykład autora: 23 zamiast 39 tokenów) bez nowych tokenów w słowniku,
i nie wymaga kopii NFD w korpusie treningowym.

Co tu robimy:
- Mierzymy pliki GregA-v6.0c-64k/-128k niezmienioną procedurą pomiar.measure
  (te same teksty, SHA sprawdzane w pomiar.load_corpora).
- Ta sama procedura na kopii w pamięci z normalizatorem NFC (tokenizer.normalizer
  = NFC(), zapis wyłącznie do katalogu tymczasowego). Plik autora nie jest
  zmieniany; SHA-256 pliku przed i po są zapisywane i muszą się zgadzać.
- To analiza „co by było”: wynik kopii nie jest wynikiem opublikowanego pliku.

Przykład 23 vs 39: komentarz nie podaje treści zdania testowego, więc
dokładnego przykładu nie da się odtworzyć z komentarza. Przyjęte zdanie
testowe (zapisane też w wyniku, pole przyklad_adoptowany.zdanie) to zdanie
z kodu autora w tym samym PR (GregA/code/checks_v6.py, przypadek brzegowy
"nfc_polish" w gałęzi PR #42): "Zażółć gęślą jaźń. ŻÓŁW, Łódź, źdźbło".
Na tym zdaniu mechanizm jest sprawdzany osobno dla obu rozmiarów.
Wyjście: wyniki_grega_nfc.json.
"""
import datetime
import json
import os
import sys
import tempfile
import tokenizers
import unicodedata

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "skrypty"))

import pomiar  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402
from tokenizers.normalizers import NFC  # noqa: E402

ADD = dict(add_special_tokens=False)
IDS = ["GregA-v6.0c-64k", "GregA-v6.0c-128k"]
ZDANIE = "Zażółć gęślą jaźń. ŻÓŁW, Łódź, źdźbło"
KOMENTARZ = {
    "autor": "grzegorz-aniol",
    "data": "2026-12-13T10:05:47Z",
    "url": "https://github.com/slayerlabs/tokenizer/pull/42#issuecomment-7670252168",
    "treść co do liczb": "zdanie testowe w NFD daje z normalizatorem NFC te same 23 tokeny co w NFC, zamiast 39",
    "czy_podaje_treść_zdania": False,
}


def przyklad(tok):
    nfd = unicodedata.normalize("NFD", ZDANIE)
    e_nfc = tok.encode(ZDANIE, **ADD)
    e_nfd = tok.encode(nfd, **ADD)
    return {
        "zdanie_nfc": ZDANIE,
        "zdanie_nfd_znaki": len(nfd),
        "tokeny_NFC": len(e_nfc.ids),
        "tokeny_NFC_lista": e_nfc.tokens,
        "tokeny_NFD": len(e_nfd.ids),
        "tokeny_NFD_lista": e_nfd.tokens,
        "decode_NFD_zwraca_NFD": tok.decode(e_nfd.ids, skip_special_tokens=False) == nfd,
        "decode_NFD_zwraca_NFC": tok.decode(e_nfd.ids, skip_special_tokens=False) == ZDANIE,
    }


def main():
    src = json.load(open(os.path.join(ROOT, "zrodla.json"), encoding="utf-8"))
    man, corp = pomiar.load_corpora(False)
    out = {
        "meta": {
            "data": datetime.date.today().isoformat(),
            "tokenizers": tokenizers.__version__,
            "python": sys.version.split()[0],
            "add_special_tokens": False,
            "pomiar": "skrypty/pomiar.py:measure (niezmieniony), korpusy jak w teksty.json",
            "komentarz_GregA": KOMENTARZ,
            "zdanie_testowe_przyjete": ZDANIE,
            "zdanie_testowe_zrodlo": "GregA/code/checks_v6.py EDGE/'nfc_polish' (PR #42, "
                                     "gałąź grega-v6 @41b38f60146ab208aa7e0b2f8f8d63e0c021b258); "
                                     "komentarz liczb 23/39 nie podaje treści zdania",
            "korpusy": {k: {x: man[k][x] for x in ("dokumenty", "bajty", "sha256_korpusu", "zestaw")}
                        for k in corp},
            "dokumenty_nie_nfc_w_korpusach": {
                k: sum(1 for t in texts if unicodedata.normalize("NFC", t) != t)
                for k, texts in corp.items()
            },
        },
        "tokenizery": {},
    }
    with tempfile.TemporaryDirectory(prefix="grega_nfc_") as tmp:
        for tid in IDS:
            path = os.path.join(ROOT, "tokenizery", tid, "tokenizer.json")
            sha_przed = pomiar.sha_file(path)
            assert sha_przed == src[tid]["sha256"], tid
            tok = Tokenizer.from_file(path)
            warianty = {}
            warianty["bez_normalizatora_plik_autora"] = pomiar.measure(tid, path, corp, man)
            przyklad_bez = przyklad(tok)
            # kopia w pamięci z NFC; zapis tylko do tmp
            tok_nfc = Tokenizer.from_file(path)
            tok_nfc.normalizer = NFC()
            tmp_path = os.path.join(tmp, tid + "-nfc.json")
            tok_nfc.save(tmp_path)
            warianty["z_normalizatorem_NFC_kopia"] = pomiar.measure(tid, tmp_path, corp, man)
            przyklad_z = przyklad(tok_nfc)
            assert pomiar.sha_file(path) == sha_przed, "plik autora zmieniony!"
            assert warianty["bez_normalizatora_plik_autora"]["slownik"]["rozmiar"] == \
                warianty["z_normalizatorem_NFC_kopia"]["slownik"]["rozmiar"], "NFC zmienił słownik?"

            def nfd_podsumowanie(w):
                n = w["nfd"]
                return {
                    "tokeny_oryginal_PL_sib200": n["tokeny_oryginal"],
                    "tokeny_NFD_PL_sib200": n["tokeny_nfd"],
                    "kara_NFD_pct": round(100 * (n["stosunek_nfd"] - 1), 1),
                    "decode_zwraca_NFD": n["decode_zwraca_nfd"],
                    "decode_zwraca_NFC": n["decode_zwraca_nfc"],
                    "pangram_NFC_tokeny": n["pangram_nfc_tokeny"],
                    "pangram_NFD_tokeny": n["pangram_nfd_tokeny"],
                }

            korp_roznice = {}
            for k in corp:
                a = warianty["bez_normalizatora_plik_autora"]["korpusy"][k]["tokeny"]
                b = warianty["z_normalizatorem_NFC_kopia"]["korpusy"][k]["tokeny"]
                korp_roznice[k] = {"bez_NFC": a, "z_NFC": b, "roznica": b - a}
            out["tokenizery"][tid] = {
                "plik_autora_sha256": sha_przed,
                "plik_autora_sha256_po_pomiarze": pomiar.sha_file(path),
                "repo": src[tid].get("repo"), "ref": src[tid].get("ref"),
                "sciezka": src[tid].get("sciezka"),
                "bez_normalizatora_plik_autora": warianty["bez_normalizatora_plik_autora"],
                "z_normalizatorem_NFC_kopia": warianty["z_normalizatorem_NFC_kopia"],
                "porownanie_NFD": {
                    "bez": nfd_podsumowanie(warianty["bez_normalizatora_plik_autora"]),
                    "z_NFC": nfd_podsumowanie(warianty["z_normalizatorem_NFC_kopia"]),
                },
                "tokeny_wg_korpusow_bez_vs_z_NFC": korp_roznice,
                "przyklad_adoptowany": {
                    "zdanie": ZDANIE,
                    "bez_normalizatora": przyklad_bez,
                    "z_normalizatorem_NFC": przyklad_z,
                    "uwaga": "komentarz autora (23 vs 39) nie podaje treści zdania; "
                             "to zdanie przyjęte przez nas, liczby nie są odtworzeniem przykładu autora",
                },
            }
            print(tid, "kara NFD bez:", out["tokenizery"][tid]["porownanie_NFD"]["bez"]["kara_NFD_pct"],
                  "% | z NFC:", out["tokenizery"][tid]["porownanie_NFD"]["z_NFC"]["kara_NFD_pct"], "%", flush=True)
            print("  przykład:", przyklad_bez["tokeny_NFC"], "NFC /", przyklad_bez["tokeny_NFD"],
                  "NFD bez /", przyklad_z["tokeny_NFD"], "NFD z NFC", flush=True)
    with open(os.path.join(ROOT, "wyniki_grega_nfc.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
        f.write("\n")
    print("zapisano wyniki_grega_nfc.json")


if __name__ == "__main__":
    main()
