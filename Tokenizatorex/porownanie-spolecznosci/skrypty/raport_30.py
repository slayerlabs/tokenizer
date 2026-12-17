"""Raporty RAPORT_30.md / RAPORT_30_EN.md z wyników 67 + 30 tokenizerów.

  python -I skrypty/raport_30.py

Grupy słownika i agregacje identyczne jak w skrypty/tabele.py:
<=33k, 33k-70k ("64k"), >70k ("96k+"); "PL dynaword (9)" = suma bajtów /
suma tokenów po 9 głównych domenach dynaword.
"""
import json
import os
import sys

sys.stdout.reconfigure(encoding="utf-8")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
W = json.load(open(os.path.join(ROOT, "wyniki.json"), encoding="utf-8"))
W30 = json.load(open(os.path.join(ROOT, "wyniki_30.json"), encoding="utf-8"))
KORP = W30["meta"]["korpusy"]
DYN9 = [k for k, v in KORP.items() if k.startswith("PL_dynaword_") and v["zestaw"] == "glowny"]
GLOWNY = DYN9 + ["PL_sib200", "EN_sib200", "KOD_python", "KOD_c"]


def f(x, n=2):
    return ("%.*f" % (n, x)).replace(".", ",")


def agg(t, keys):
    return sum(t["korpusy"][k]["bajty"] for k in keys) / sum(t["korpusy"][k]["tokeny"] for k in keys)


def row(tid, t):
    k = t["korpusy"]
    docs = sum(k[c]["dokumenty"] for c in GLOWNY)
    rt = sum(k[c]["roundtrip_dokladny"] for c in GLOWNY)
    return {
        "id": tid, "V": t["slownik"]["rozmiar"], "pl9": agg(t, DYN9),
        "plsib": k["PL_sib200"]["bajty_na_token"], "en": k["EN_sib200"]["bajty_na_token"],
        "py": k["KOD_python"]["bajty_na_token"], "c": k["KOD_c"]["bajty_na_token"],
        "bzp": k["BZP_800"]["bajty_na_token"], "bzp_rt": k["BZP_800"]["roundtrip_dokladny"],
        "rt": rt / docs, "cyf": t["cyfry"]["losowe_3000"]["cyfr_na_token"],
        "nfd": t["nfd"]["stosunek_nfd"] - 1,
        "par": k["PL_sib200"]["tokeny"] / k["EN_sib200"]["tokeny"],
    }


def grupa(v):
    return "<=32k" if v <= 33000 else ("64k" if v <= 70000 else "96k+")


ROWS30 = {tid: row(tid, t) for tid, t in W30["tokenizery"].items()}
ROWS67 = {tid: row(tid, t) for tid, t in W["tokenizery"].items()}
WSZYSTKIE = list(ROWS67.values()) + list(ROWS30.values())


def miejsce(r):
    """Miejsce (1..N) w grupie wielkości wśród 67+30, wg PL dynaword (9)."""
    g = [x for x in WSZYSTKIE if grupa(x["V"]) == grupa(r["V"]) and x["id"] != "pOnczek-v3-128k-HF"]
    g.sort(key=lambda x: -x["pl9"])
    return [x["id"] for x in g].index(r["id"]) + 1, len(g)


MIEJSCA = {tid: miejsce(r) for tid, r in ROWS30.items()}


def nazwa(tid):
    return tid.replace("__", "/")


def liczba(v):
    return "{:,}".format(v).replace(",", " ")


def tabela_k(grad, lang="pl"):
    rows = sorted([r for r in ROWS30.values() if grupa(r["V"]) == grad], key=lambda r: -r["pl9"])
    if lang == "pl":
        out = ["| miejsce* | tokenizer | słownik | PL dynaword (9) | PL FLORES | EN FLORES | kod Python | kod C | BZP |",
               "|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
    else:
        out = ["| place* | tokenizer | vocab | PL dynaword (9) | PL FLORES | EN FLORES | Python code | C code | BZP |",
               "|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        m, n = MIEJSCA[r["id"]]
        out.append("| %d/%d | %s | %s | %s | %s | %s | %s | %s | %s |" % (
            m, n, nazwa(r["id"]), liczba(r["V"]), f(r["pl9"]), f(r["plsib"]), f(r["en"]),
            f(r["py"]), f(r["c"]), f(r["bzp"])))
    return "\n".join(out)


def tabela_tech(grad, lang="pl"):
    rows = sorted([r for r in ROWS30.values() if grupa(r["V"]) == grad], key=lambda r: -r["pl9"])
    if lang == "pl":
        out = ["| tokenizer | round-trip dokładny (zestaw główny) | cyfr na token | kara NFD | tokeny PL/EN (FLORES) |",
               "|---|---:|---:|---:|---:|"]
    else:
        out = ["| tokenizer | exact round-trip (main set) | digits per token | NFD penalty | PL/EN tokens (FLORES) |",
               "|---|---:|---:|---:|---:|"]
    for r in rows:
        out.append("| %s | %s%% | %s | +%s%% | %s |" % (
            nazwa(r["id"]), f(100 * r["rt"], 1), f(r["cyf"]), f(100 * r["nfd"], 1) if r["nfd"] >= 0 else f(100 * r["nfd"], 1), f(r["par"], 3)))
    return "\n".join(out)


def v(tid, col, n=2):
    return f(ROWS30[tid][col], n)


def mp(tid):
    m, n = MIEJSCA[tid]
    return "%d/%d" % (m, n)


def raport_pl():
    meta = W30["meta"]
    L = []
    L.append("# 30 wcześniej niezmierzonych tokenizerów: pomiar własnym, niezależnym czytnikiem")
    L.append("")
    L.append("Data pomiaru: %s. Biblioteka `tokenizers` %s, Python %s, laptop, sam procesor." % (
        meta["data"], meta["tokenizers"], meta["python"]))
    L.append("Teksty i miary są te same co dla 67 tokenizerów w `RAPORT.md` (te same bajty, sumy SHA-256 "
             "w `teksty.json` sprawdzane przed pomiarem; ta sama procedura `skrypty/pomiar.py`). "
             "Pliki tokenizerów zweryfikowano po SHA-256 względem `zrodla.json`. "
             "Różnica: plików w formacie własnym autorów nie da się wczytać biblioteką `tokenizers`, "
             "więc napisaliśmy własny czytnik (`skrypty/czytnik_wlasny.py`, opis formatów: `FORMATY_30.md`). "
             "Reader tylko czyta JSON autora; kodu autorów nie uruchamiano.")
    L.append("")
    L.append("## W skrócie")
    L.append("")
    L.append("- **Zmierzone: 30/30 plików.** Żaden nie został po drodze „nie zmierzony”. "
             "Wszystkie 30 to byte-level BPE (baza 256 bajtów); różnią się zapisem sklejeń, "
             "pre-tokenizacją i rozmiarem słownika.")
    L.append("- **Round-trip: 100,0% dokumentów zestawu głównego we wszystkich 30** (i 0 bajtów "
             "zgubionych/zmienionych na zestawie głównym). Wyjątek, zgodny z deklaracją w pliku: "
             "`ola/polish_bpe_8k` normalizuje NFC, więc na BZP wraca 795/800 ogłoszeń "
             "(pozostałe 29 ma tam 800/800).")
    L.append("- **W grupie do 32k** najlepsze z nowych jest `Arek/32000/slayer-v2`: PL dynaword %s (miejsce %s). "
             "Wyżej są tylko tokenizery z `RAPORT.md` (grupa do 32k: TOKENIZATOREX 2.2-32k 4,58 i 2.2-24k 4,37 "
             "oraz trzy ppuzio dynaword-32k i KasiaMP tokenizer32k). Po polsku FLORES ma %s." % (
                 v("Arek__32000__slayer-v2", "pl9"), mp("Arek__32000__slayer-v2"), v("Arek__32000__slayer-v2", "plsib")))
    L.append("- **W grupie 64k** `Arek/64000/slayer-v2` ma PL dynaword %s (miejsce %s) — środek stawki 64k "
             "z `RAPORT.md` (najlepszy tam: Ania-tokv2-F3-clT 4,82), a `maciej/hplt-pl-64k-pl` %s (miejsce %s)." % (
                 v("Arek__64000__slayer-v2", "pl9"), mp("Arek__64000__slayer-v2"),
                 v("maciej__tokenizers__hplt-pl-64k-pl", "pl9"), mp("maciej__tokenizers__hplt-pl-64k-pl")))
    L.append("- **W grupie 96k+** `Arek/512000/slayer-v2` ma PL dynaword %s (miejsce %s) — za oficjalnym "
             "`Slayer-v10-256k-PP` (5,82) i `pOnczek-v4-128k` (5,38), przed innymi 128k. Uwaga: ma 512 tys. tokenów, "
             "czyli 2–4 razy więcej niż reszta grupy, więc jest to porównanie słownika, nie tylko jakości sklejeń." % (
                 v("Arek__512000__slayer-v2", "pl9"), mp("Arek__512000__slayer-v2")))
    L.append("- **Wszystkie 30 są wyraźnie polskojęzyczne.** Po angielsku mają %s–%s bajtów na token "
             "(dla porównania mieszane 32k z `RAPORT.md` mają ok. 4,8–4,9), w kodzie Python %s–%s. "
             "Stosunek tokenów PL/EN (FLORES) to 0,61–0,85: polska wersja zdań kosztuje mniej tokenów "
             "niż angielska — odwrotnie niż u tokenizerów mieszanych (ok. 1,1–1,2)." % (
                 f(min(r["en"] for r in ROWS30.values())), f(max(r["en"] for r in ROWS30.values())),
                 f(min(r["py"] for r in ROWS30.values())), f(max(r["py"] for r in ROWS30.values()))))
    L.append("- **Cyfry:** w prostych próbach widać trzy style: pełny run cyfr w jednym kawałku pre-tokenizacji "
             "(Arek v1/fast i v2, np. `1234567` jako jeden kawałek), grupy 1–3 cyfry od lewej "
             "(maciej `pl`, ola `polish_bpe_8k`), oraz brak reguły/podział znak po znaku wewnątrz kawałka "
             "(ppuzio v1 i małe naiwne: 1,00 cyfry na token, rok zawsze rozbity na 4 tokeny). "
             "Liczby są w `wyniki_30.json` (`cyfry`).")
    L.append("- **Kara NFD** (tekst polski przepisany na NFD): od 0,0% (`ola/polish_bpe_8k`, bo plik deklaruje NFC) "
             "do ok. +72% (`maciej/hplt-pl-64k-pl`).")
    L.append("")
    L.append("Miejsce w tabelach poniżej liczono wśród wszystkich 97 tokenizerów (67 z `RAPORT.md` + te 30, "
             "bez duplikatu HF pOnczek-v3-128k), osobno w grupach wielkości słownika jak w raporcie: "
             "do 33 tys., 33–70 tys. („64k”), powyżej 70 tys. („96k+”).")
    L.append("")
    L.append("## Jak działa czytnik i jak sprawdzono, że nie wymyśla tokenizacji")
    L.append("")
    L.append("Czytnik (`skrypty/czytnik_wlasny.py`) dla każdego pliku odtwarza: bajty każdego tokenu, "
             "listę sklejeń BPE w kolejności rang, pre-tokenizację (gdy plik ją podaje), normalizację "
             "i tokeny specjalne — a potem buduje z tego zwykły obiekt biblioteki `tokenizers` "
             "i oddaje go niezmienionej procedurze pomiarowej. Szczegóły i założenia per rodzina: `FORMATY_30.md`. "
             "Testy: `tests/test_czytnik_wlasny.py` (`python tests/test_czytnik_wlasny.py`, 6/6 OK).")
    L.append("")
    L.append("Sprawdzenia wobec kodów/podanych przykładów autorów:")
    L.append("")
    L.append("1. **Przykład autorki (KasiaMP, `tokenizer z boilerplate`):** plik podaje tekst i dokładne id tokenów. "
             "Czytnik odtwarza je co do jednego (25/25 id). To jest pełny test zewnętrzny ścieżki kodowania.")
    L.append("2. **Niezależna implementacja BPE w testach:** dla rodzin bez pre-tokenizacji (Jakub K., KasiaMP, "
             "ola `diverse`, ppuzio v1) test koduje krótkie teksty PL/EN/kod własnym naiwnym algorytmem sklejeń "
             "(czytając tylko listę sklejeń z pliku) i porównuje id z czytnikiem — zgodne we wszystkich przypadkach.")
    L.append("3. **Spójność wewnętrzna każdego pliku:** przy wczytaniu czytnik asercyjnie sprawdza, że każde sklejenie "
             "jest konkatenacją bajtów swoich składników i że id wynikowe są kolejne; rozmiary słowników zgadzają "
             "się z deklarowanymi w plikach (jedyny wyjątek: Jakub K. nie podaje rozmiaru — 1256 wynika ze sklejeń).")
    L.append("4. **Round-trip:** na tekstach PL/EN/kod/emoji wszystkie 30 wczytują się i odtwarzają tekst bajt w bajt "
             "(zbiór główny: 100,0% dla każdego; patrz wyżej wyjątek NFC na BZP).")
    L.append("")
    L.append("Czego te sprawdzenia **nie** dowodzą: nie mamy przykładowej tokenizacji autorów poza KasiaMP, "
             "więc dla plików bez pola pre-tokenizacji przyjęliśmy „brak pre-tokenizacji” (cały tekst naraz). "
             "Wskazuje na to kształt sklejeń (tokeny kończące się spacją, np. `\", \"`), a w przypadku KasiaMP "
             "potwierdza to przykład autorki. Gdyby kod autora faktycznie dzielił tekst na słowa, sklejenia "
             "przez granicę słów w naszym pomiarze mogłyby wystąpić tam, gdzie autor by ich nie użył "
             "(efekt: co najwyżej lekko zawyżona kompresja). Dla wariantów Arek v2 plik podaje tylko słowny opis "
             "„cl100k regex + pełne runy cyfr (\\p{N}+)”: przyjęliśmy standardowy regex cl100k z zamieną "
             "`\\p{N}{1,3}` na `\\p{N}+`. Wrażliwość tego wyboru zmierzyliśmy na `Arek/32000/slayer-v2`: "
             "z klasycznym `{1,3}` zamiast pełnych runów PL dynaword zmienia się z 4,23 na 4,20 (−0,9%), "
             "EN/Python o mniej niż 0,2% — wnioski z tabeli by się nie zmieniły.")
    L.append("")
    L.append("Tokeny specjalne: maciej ma `<|endoftext|>` na ostatniej pozycji słownika — id zachowane. "
             "U patryka (id 256) i oli `polish_bpe_8k` (id 256–260) biblioteka `tokenizers` stawia tokeny specjalne "
             "na końcu słownika, więc id tokenów BPE po nich są w czytniku niższe o 1 (patryk) lub 5 (ola) — sam podział "
             "tekstu na tokeny jest ten sam. W tekstach pomiarowych napisów `<|…|>` nie ma (0 linii), "
             "więc na liczby to nie wpływa.")
    L.append("")
    for grad, tytul in [("<=32k", "### Słownik do 32k"), ("64k", "### Słownik 64k"), ("96k+", "### Słownik 96k i więcej")]:
        L.append("## %s" % tytul[4:])
        L.append("")
        L.append(tabela_k(grad, "pl"))
        L.append("")
        L.append(tabela_tech(grad, "pl"))
        L.append("")
    L.append("\\* Miejsce wśród wszystkich tokenizerów grupy (67 z `RAPORT.md` + 30 nowych) wg kolumny "
             "„PL dynaword (9)”. Tabele pokazują wyłącznie 30 nowych.")
    L.append("")
    L.append("## Ograniczenia")
    L.append("")
    L.append("- To jest nadal tylko kompresja i cechy techniczne; nie trenowaliśmy żadnego modelu.")
    L.append("- Czytnik własny może różnić się od kodu autora tam, gdzie plik nie określa pre-tokenizacji "
             "albo określa ją słownie (Arek v2) — opisano wyżej, wraz ze zmierzoną wrażliwością dla v2. "
             "Dla pozostałych rodzin zgodność z autorskim kodowaniem potwierdzają: przykład KasiaMP (1/1), "
             "niezależny BPE w testach (rodziny naiwne), spójność sklejeń ze słownikiem w każdym pliku "
             "i round-trip 100% na zestawie głównym.")
    L.append("- Próby są te same co w `RAPORT.md` (ok. 130 KB na domenę dynaword); różnice poniżej 1–2% "
             "nie są rozstrzygające. Dynaword jest publicznym zbiorem treningowym — część autorów mogła "
             "na nim trenować słownik, więc kolumna PL dynaword może im sprzyjać; kolumna PL FLORES jest od tego wolna.")
    L.append("- Grupa „96k+” jest wewnętrznie nierówna (115 tys. do 512 tys. tokenów); miejsce w niej "
             "warto czytać razem z kolumną „słownik”.")
    L.append("")
    L.append("## Jak odtworzyć")
    L.append("")
    L.append("```")
    L.append("python -I skrypty/pomiar_30.py        # wyniki_30.json (wymaga teksty/ jak pomiar.py)")
    L.append("python tests/test_czytnik_wlasny.py   # testy czytnika")
    L.append("python -I skrypty/raport_30.py        # RAPORT_30.md, RAPORT_30_EN.md")
    L.append("```")
    L.append("")
    L.append("Pliki: `wyniki_30.json` (pełne miary jak w `wyniki.json`, także per domena i cyfry), "
             "`FORMATY_30.md`, `skrypty/czytnik_wlasny.py`, `skrypty/pomiar_30.py`.")
    L.append("")
    return "\n".join(L) + "\n"


def raport_en():
    meta = W30["meta"]
    L = []
    L.append("# The 30 previously unmeasured community tokenizers, measured with our own independent reader")
    L.append("")
    L.append("Measurement date: %s. Library `tokenizers` %s, Python %s, laptop, CPU only." % (
        meta["data"], meta["tokenizers"], meta["python"]))
    L.append("Texts and metrics are identical to the 67 tokenizers in `RAPORT.md` (same bytes, SHA-256 manifest "
             "in `teksty.json` checked before measuring; unchanged `skrypty/pomiar.py` procedure). "
             "Tokenizer files were verified by SHA-256 against `zrodla.json`. The only difference: these files use "
             "their authors' own formats, which `tokenizers` cannot load, so we wrote our own reader "
             "(`skrypty/czytnik_wlasny.py`; format descriptions in `FORMATY_30.md`). The reader only reads the authors' "
             "JSON; no author code was run.")
    L.append("")
    L.append("## Summary")
    L.append("")
    L.append("- **Measured: 30/30 files.** All 30 are byte-level BPE (256-byte base); they differ in merge encoding, "
             "pre-tokenization and vocabulary size.")
    L.append("- **Round-trip: 100.0% of main-set documents for all 30** (0 lost/changed bytes on the main set). "
             "One declared exception: `ola/polish_bpe_8k` NFC-normalizes, so on BZP it restores 795/800 notices "
             "(the other 29 restore 800/800).")
    L.append("- **Up-to-32k group:** best of the new ones is `Arek/32000/slayer-v2`, PL dynaword %s (place %s). "
             "Above it are only tokenizers already in `RAPORT.md`." % (
                 v("Arek__32000__slayer-v2", "pl9").replace(",", "."), mp("Arek__32000__slayer-v2")))
    L.append("- **64k group:** `Arek/64000/slayer-v2` PL dynaword %s (place %s); `maciej/hplt-pl-64k-pl` %s (place %s) — "
             "mid-field among the 64k tokenizers of `RAPORT.md` (best there: Ania-tokv2-F3-clT 4.82)." % (
                 v("Arek__64000__slayer-v2", "pl9").replace(",", "."), mp("Arek__64000__slayer-v2"),
                 v("maciej__tokenizers__hplt-pl-64k-pl", "pl9").replace(",", "."), mp("maciej__tokenizers__hplt-pl-64k-pl")))
    L.append("- **96k+ group:** `Arek/512000/slayer-v2` PL dynaword %s (place %s), behind Slayer-v10-256k-PP (5.82) "
             "and pOnczek-v4-128k (5.38) — but with 512k tokens, 2–4x the rest of the group, so this is "
             "mostly a vocabulary-size effect." % (
                 v("Arek__512000__slayer-v2", "pl9").replace(",", "."), mp("Arek__512000__slayer-v2")))
    L.append("- **All 30 are strongly Polish-oriented:** EN %s–%s bytes/token (mixed 32k tokenizers reach ~4.8–4.9), "
             "Python code %s–%s. PL/EN token ratio (FLORES) is 0.61–0.85 — Polish costs fewer tokens than English, "
             "the reverse of mixed tokenizers (~1.1–1.2)." % (
                 f(min(r["en"] for r in ROWS30.values())), f(max(r["en"] for r in ROWS30.values())),
                 f(min(r["py"] for r in ROWS30.values())), f(max(r["py"] for r in ROWS30.values()))))
    L.append("")
    L.append("Places in the tables are among all 97 tokenizers (67 from `RAPORT.md` + these 30), within the same "
             "vocabulary-size groups as the original report (<=33k, 33–70k “64k”, >70k “96k+”), ranked by PL dynaword (9).")
    L.append("")
    L.append("## How the reader was verified against the authors' own definitions")
    L.append("")
    L.append("The reader reconstructs, per file, each token's bytes, the ranked BPE merge list, pre-tokenization "
             "(where the file states it), normalization and special tokens, then builds a standard `tokenizers` object "
             "and hands it to the unchanged measurement procedure. Checks: (1) KasiaMP's file contains a worked example "
             "— reproduced exactly, 25/25 token ids; (2) an independent naive BPE implementation in the tests matches "
             "the reader on the no-pre-tokenization families (Jakub K., KasiaMP, ola `diverse`, ppuzio v1); "
             "(3) every file's merges are asserted to be concatenations of their parts with consecutive ids, and "
             "vocabulary sizes match the declared ones; (4) exact round-trip on PL/EN/code texts. Not proven: "
             "for files that state no pre-tokenization we assumed none (whole text) — indicated by merges ending "
             "in a space and, for KasiaMP, confirmed by the author's example. Arek v2 files describe their pattern "
             "only in words (“cl100k regex + full digit runs”); we used the standard cl100k pattern with `\\p{N}+` "
             "instead of `\\p{N}{1,3}`. Sensitivity measured on Arek/32000/slayer-v2: with `{1,3}` PL dynaword moves "
             "from 4.23 to 4.20 (−0.9%), EN/Python by <0.2% — conclusions unchanged. Special-token ids: maciej's are "
             "preserved; patryk's and ola-8k's specials sit mid-vocabulary in the originals and `tokenizers` places "
             "them at the end (regular-token ids shift by 1 or 5; the tokenization itself is unchanged, and the "
             "measurement corpora contain no `<|…|>` strings).")
    L.append("")
    for grad, tytul in [("<=32k", "## Up to 32k"), ("64k", "## 64k"), ("96k+", "## 96k and more")]:
        L.append(tytul)
        L.append("")
        L.append(tabela_k(grad, "en"))
        L.append("")
        L.append(tabela_tech(grad, "en"))
        L.append("")
    L.append("\\* Place among all tokenizers of the group (67 + 30) by PL dynaword (9). Tables show only the 30 new ones.")
    L.append("")
    L.append("## Limitations")
    L.append("")
    L.append("- Still compression and technical features only; no model was trained.")
    L.append("- Our reader could differ from an author's encoder where the file does not state pre-tokenization "
             "or states it only verbally (Arek v2); see the sensitivity note above. Elsewhere, agreement is supported "
             "by KasiaMP's example (1/1), the independent test BPE, merge/vocabulary consistency in every file, "
             "and 100% main-set round-trip.")
    L.append("- Same small samples as `RAPORT.md` (~130 KB per dynaword domain); differences below 1–2% are not decisive. "
             "Dynaword is a public training set, so the PL dynaword column may favour tokenizers trained on it; "
             "PL FLORES does not.")
    L.append("- The “96k+” group is internally uneven (115k–512k tokens); read places together with the vocab column.")
    L.append("")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    with open(os.path.join(ROOT, "RAPORT_30.md"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write(raport_pl())
    with open(os.path.join(ROOT, "RAPORT_30_EN.md"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write(raport_en())
    print("zapisano RAPORT_30.md, RAPORT_30_EN.md")
