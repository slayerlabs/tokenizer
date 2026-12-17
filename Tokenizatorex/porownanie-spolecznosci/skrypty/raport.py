"""Składa RAPORT.md i RAPORT_EN.md z wyniki.json (+ wyniki_hf.json: 8 zgłoszeń HF PiotrSty), teksty.json, kontrola.json, kontrola_pr45.json.

  python -I skrypty/raport.py

Liczby w tekście są wstawiane z wyniki.json (funkcja v), tabele generuje tabele.py.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import tabele as tb  # noqa: E402

R = os.path.dirname(HERE)
MAN = json.load(open(os.path.join(R, "teksty.json"), encoding="utf-8"))
K1 = json.load(open(os.path.join(R, "kontrola.json"), encoding="utf-8"))
K2 = json.load(open(os.path.join(R, "kontrola_pr45.json"), encoding="utf-8"))
W = tb.W
ROWS = tb.ROWS
f = tb.f


def v(tid, col, n=2):
    return f(ROWS[tid][col], n)


def pct(tid, col, n=1):
    return f(100 * ROWS[tid][col], n) + "%"


def bzp_rt(tid):
    a, b = ROWS[tid]["bzp_rt"]
    return "%d/%d" % (a, b)


GREGA = json.load(open(os.path.join(R, "wyniki_grega_nfc.json"), encoding="utf-8"))


def gkara(tid, wariant):
    return f(GREGA["tokenizery"][tid]["porownanie_NFD"][wariant]["kara_NFD_pct"], 1)


def teksty_tabela():
    out = ["| korpus | zestaw | dokumenty | bajty | źródło | licencja / status |", "|---|---|---:|---:|---|---|"]
    for k, m in MAN.items():
        out.append("| `%s` | %s | %d | %s | %s | %s |" % (
            k, m["zestaw"].split(" (")[0].replace("glowny", "główny"), m["dokumenty"], tb.liczba(m["bajty"]),
            m["zrodlo"].split(";")[0].split(": Lib/")[0].split(": Objects/")[0].split(", train+dev")[0]
            .replace("@49a1df6ead40ccad3972310be63f0eb4c37a57a3", "@49a1df6e")
            .replace("@38977a667f6fc264d5c26ec57a01e16db040b358", "@38977a66"), m["licencja"]))
    return "\n".join(out)


def kontrola_tabela():
    out = ["| tokenizer | korpus | tokeny (pomiar.py) | tokeny (kontrola.py) | round-trip (oba) | zgodne |",
           "|---|---|---:|---:|---:|---|"]
    for p in K1["porownania"]:
        out.append("| %s | `%s` | %s | %s | %d / %d | %s |" % (
            p["tokenizer"], p["korpus"], tb.liczba(p["pomiar"]["tokeny"]), tb.liczba(p["kontrola"]["tokeny"]),
            p["pomiar"]["roundtrip_dokladny"], p["kontrola"]["roundtrip_dokladny"], "tak" if p["zgodne"] else "NIE"))
    return "\n".join(out)


NM = len(W["tokenizery"])
NHF = len(tb.HF_IDS)
NN = len(W["niezmierzone"])
KAND = [t for t in W["tokenizery"] if W["tokenizery"][t]["rola"] != "folder w main" and t != "pOnczek-v3-128k-HF"] + list(tb.HF_IDS)
HF_RT_MIN = f(100 * min(ROWS[t]["rt"] for t in tb.HF_IDS), 1) if tb.HF_IDS else "–"
HF_LOST_MAX = f(100 * max(ROWS[t]["lost"] for t in tb.HF_IDS), 2) if tb.HF_IDS else "–"
HF_NFD_MIN = f(100 * min(ROWS[t]["nfd"] for t in tb.HF_IDS), 1) if tb.HF_IDS else "–"
HF_NFD_MAX = f(100 * max(ROWS[t]["nfd"] for t in tb.HF_IDS), 1) if tb.HF_IDS else "–"

PL = f"""# Tokenizery społeczności Slayera: niezależny pomiar na tych samych tekstach

Data pomiaru: {W["meta"]["data"]}. Biblioteka `tokenizers` {W["meta"]["tokenizers"]}, Python {W["meta"]["python"]}, laptop, sam procesor.
Zmierzone: **{NM+NHF} plików tokenizerów** (w tym kandydaci z PR #36–#44, oficjalne Slayer v9.1/v9.2/v10/v11.1, pOnczek v4,
nasz TOKENIZATOREX 2.2.1 oraz {NHF} zgłoszeń konkursowych HF PiotrSty z `wyniki_hf.json`, rewizje z leaderboard.json).
Niezmierzone: **{NN} plików** w formacie własnym autorów (lista na końcu).

To jest pomiar **samej kompresji i cech technicznych**. Nie trenowaliśmy żadnego modelu, więc raport nie mówi,
z którym tokenizerem model będzie lepszy.

## W skrócie

- **Każdy tokenizer dostał identyczne bajty.** Teksty mają sumy SHA-256 w `teksty.json`, skrypt sprawdza je przed pomiarem.
  W PR #45 kod był w dwóch rundach liczony na różnych plikach; tu jest jeden zestaw dla wszystkich.
- **Większy słownik daje więcej bajtów na token i to jest normalne.** Dlatego porównujemy w trzech grupach:
  do 32k, 64k, 96k i więcej. Porównanie 32k z 128k wprost nie ma sensu.
- **Grupa 64k (najwięcej kandydatów):** po polsku najwięcej bajtów na token ma `Ania-tokv2-F3-clT` ({v("Ania-tokv2-F3-clT","pl9")}),
  potem zgłoszenie konkursowe HF `slayer-tokenizer-superbpe-64k` ({v("slayer-tokenizer-superbpe-64k","pl9")}) i `pOnczek-v3-64k` ({v("pOnczek-v3-64k","pl9")}).
  Oficjalny `Slayer-v9.2-64k` ma {v("Slayer-v9.2-64k","pl9")}.
  Po angielsku `Ania-tokv2-F2/F1` ({v("Ania-tokv2-F2-kur40dr","en")} / {v("Ania-tokv2-F1-cl","en")}), w kodzie oficjalny `Slayer-v11.1-64k`
  ({v("Slayer-v11.1-64k-PP","py")} Python, {v("Slayer-v11.1-64k-PP","c")} C), a z kandydatów PR `pOnczek-v3-64k` ({v("pOnczek-v3-64k","py")} Python) i `GregA-v6.0c-64k` ({v("GregA-v6.0c-64k","c")} C).
- **Grupa 96k+:** z kandydatów PR (bez zgłoszeń HF) najlepszy po polsku i angielsku jest `pOnczek-v3-128k` ({v("pOnczek-v3-128k","pl9")} / {v("pOnczek-v3-128k","en")}).
  Po polsku wyżej są oficjalne `pOnczek-v4-128k`, `Slayer-v10-128k` i `Slayer-v10-256k` (ten ostatni ma dwa razy większy słownik)
  oraz zgłoszenia konkursowe HF PiotrSty, z `HIP-tokenizer` ({v("HIP-tokenizer","pl9")}) na czele.
- **Stara wersja Hipka z katalogu `PiotrS/Hipek` (PR #39, NFKC) gubi znaki nowej linii** przy wczytaniu biblioteką `tokenizers`: w słowniku nie ma tokenu `\\n`.
  Round-trip {pct("Hipek-128k","rt")} dokumentów, {bzp_rt("Hipek-128k")} ogłoszeń BZP. Jej liczby kompresji są przez to trochę zawyżone
  (oznaczone gwiazdką). Zaleta starej wersji potwierdzona: kara NFD 0%.
  Zgłoszenia konkursowe HF PiotrSty mają token nowej linii i round-trip {pct("HIP-tokenizer","rt")} na zestawie głównym (szczegóły niżej, sekcja korekt).
- **Nasz TOKENIZATOREX 2.2-32k** jest najlepszy po polsku w grupie do 32k ({v("TOKENIZATOREX-2.2-32k","pl9")}) i po polsku jest na poziomie
  tokenizerów 64k (v9.1: {v("Slayer-v9.1-64k","pl9")}). Po angielsku i w kodzie przegrywa mniej więcej dwukrotnie z każdym tokenizerem
  mieszanym ({v("TOKENIZATOREX-2.2-32k","en")} EN, {v("TOKENIZATOREX-2.2-32k","py")} Python). Z tokenizerami 128k po polsku też przegrywa i to jest w porządku: ma cztery razy mniejszy słownik.
  Ma też wadę, której kandydaci nie mają: round-trip {pct("TOKENIZATOREX-2.2-32k","rt")} (normalizuje spacje Unicode i NFC).
- **Kontrola:** drugi skrypt (inna biblioteka wejściowa, inne wczytanie tekstów) dał te same liczby w **{K1["zgodne"]}/{K1["wszystkie"]}** porównaniach,
  a liczby tokenów zgadzają się z opublikowanym pomiarem z PR #45 w **{K2["zgodne"]}/{K2["wszystkie"]}** przypadkach.

## Co zmierzono, czego nie

Zmierzone (plik wczytuje się przez `tokenizers.Tokenizer.from_file`, bez kodu autora):

| PR | autor | tokenizery |
|---|---|---|
| #36 | Aleksander O (pOnczek) | v1: 64k, 96k, 128k |
| #40 | Aleksander O (pOnczek) | v2-64k |
| #41 | Aleksander O (pOnczek) | v3: 32k, 64k, 128k (plik 128k z repo i z HF `SlayerLab/pOnczek-v3-128k` to ten sam plik, SHA-256 zgodne) |
| #37 | Arek | Slayer v9-64k |
| #38 | Kuba | tok64k |
| #39 | PiotrS | Hipek 128k, 200k, 256k (stara wersja z zajęć, NFKC); zgłoszenie konkursowe HF PiotrSty: slayer-tokenizer-superbpe 32k, 64k, 128k, 256k, HIP-tokenizer, HIP-tokenizer-128k, HIP-BEAT, HIP-BEAT-256k (rewizje z leaderboard.json) |
| #42 | GregA | v6.0c: 64k, 128k |
| #43 | dariosl | Aciciapla v0.2: 64k, 64k-ns, 128k, 128k-ns |
| #44 | Ania | tokv2: F0-cl, F1-cl, F2-kur40dr, F3-clT (wszystkie 64k) |
| — | oficjalne (HF SlayerLab) | Slayer v9.1-64k, v9.1-128k, v9.2-64k, v10 PathPiece 32k/128k/256k, v11.1 BPE i PathPiece 64k/96k/128k, pOnczek v4-128k |
| — | nasze (HF SlayerLab) | TOKENIZATOREX 2.2-16k, 24k, 32k |
| — | inne foldery w `main` | Ania/tok64k (64k, 128k, 160k, 200k), Arek/Slayer v8-64k, GregA v5.2 (64k, 128k), Janek, KasiaMP 32k, Konrad, Kuba (starszy 14k), dawidm (8 plików), ppuzio (9 plików) |

Niezmierzone: {NN} plików z `main`, które nie są w formacie biblioteki `tokenizers` (własny zapis słownika i sklejeń:
Arek/`<rozmiar>`/*.json, Jakub K., maciej, ola, patryk, ppuzio v1, jeden plik KasiaMP). Zgodnie z zasadą nie uruchamialiśmy
kodu autorów, więc mają wpis „nie zmierzono: wymaga własnego kodu". Pełna lista na końcu.

Poza zakresem tego raportu: otwarte PR #25–#30 (nie były na liście) i foldery bez pliku tokenizera (piotr).

Pliki pobrane publicznie, bez logowania: z GitHuba ze stałych commitów, z Hugging Face ze stałych rewizji.
Źródło, rewizja i SHA-256 każdego pliku: `zrodla.json` i dla zgłoszeń HF `zrodla_hf.json` (rewizje z leaderboard.json).

## Teksty

Samych tekstów w repozytorium nie ma. Jest manifest `teksty.json` (źródło, licencja, liczba dokumentów, bajty, SHA-256 korpusu)
i skrypt `skrypty/zbuduj_teksty.py`, który je odtwarza.

{teksty_tabela()}

- **Zestaw główny** to teksty o jasnym statusie: 9 domen polish-dynaword, 1004 zdania FLORES/SIB-200 po polsku
  i te same 1004 zdania po angielsku, kod z CPython 3.12.10 (Python i C).
- **Zestaw dodatkowy** liczymy, ale nie wchodzi do kolumn „PL dynaword (9)": Biblioteka Nauki i Wolne Lektury (licencja zależy
  od rekordu, w naszej próbce nie jest zapisana), ogłoszenia TED (karta zbioru: bez licencji) i 800 ogłoszeń BZP
  (nasz plik po własnej ekstrakcji; służy tylko do liczenia, treści nie publikujemy). Liczby dla nich są w `wyniki.json`.
- Próbka dynaword to te same dokumenty co w PR #45 (skrypt sprawdza SHA-256 każdego dokumentu z listą z PR).
- **Uwaga o uczciwości:** polish-dynaword jest publicznym zbiorem treningowym i część kandydatów uczyła na nim słownik
  (Kuba i ppuzio piszą to wprost). Nie wiemy, czy akurat nasze dokumenty były w czyimś treningu. FLORES/SIB-200 jest pod tym względem
  czystszy, dlatego ma osobną kolumnę. BZP to z kolei nasza dziedzina i tokenizer TOKENIZATOREX był pod nią strojony.

## Miary

Wszystko liczone identycznie dla każdego tokenizera, `add_special_tokens=False`.

- **Bajty na token** = bajty UTF-8 oryginalnego tekstu / liczba tokenów. Więcej = mniej tokenów na ten sam tekst.
- **Round-trip dokładny** = odsetek dokumentów zestawu głównego, dla których `decode(encode(x)) == x` bajt w bajt.
  **Round-trip po NFC** = to samo, ale porównanie z tekstem znormalizowanym do NFC.
- **Bajty zgubione/zmienione** = o ile krótszy (w bajtach) jest tekst po `decode(encode(x))`. 0% = nic nie ginie.
- **Tokeny-bajty** = odsetek tokenów, które są pojedynczym surowym bajtem ≥ 0x80, czyli kawałkiem znaku, którego tokenizer
  nie ma w słowniku (np. obce alfabety). Żaden zmierzony tokenizer nie ma tokenu `<unk>`, więc zamiast „nieznanych" są takie bajty.
- **Cyfr na token** = na 3000 losowych liczbach o długości 1–12 cyfr (stałe ziarno), wstawionych w zdanie „to N i".
  1,00 = każda cyfra osobno; 2,60 = stałe grupy po trzy od prawej. To opis, nie ocena: pojedyncze cyfry są przewidywalne, grupy są krótsze.
- **Kara NFD** = o ile więcej tokenów ma polski tekst (FLORES) po zamianie na NFD (litera + osobny znak diakrytyczny).
  0% = tokenizer normalizuje; duża kara = tekst z PDF-ów lub macOS będzie dużo dłuższy.
- **Tokeny PL/EN** = liczba tokenów polskiej wersji zdań FLORES podzielona przez liczbę tokenów angielskiej. Bliżej 1 = równiej.

Czego nie mierzymy: jakości modelu, szybkości (jeden laptop, wynik byłby przypadkowy), odporności na wstrzyknięcie tokenów specjalnych.
Nie liczyliśmy przedziałów ufności; przy próbkach po ok. 130 KB na domenę różnic poniżej 1–2% nie traktujemy jako rozstrzygających.

## Wyniki

Bajty na token, więcej = mniej tokenów. **Pogrubienie** = najwyższa wartość w tabeli. Wiersze od najlepszego po polsku (dynaword).
Gwiazdka `*` = tokenizer gubi część bajtów, patrz druga tabela. W tych tabelach są kandydaci z PR, oficjalne, nasze
i zgłoszenia konkursowe HF PiotrSty (z adnotacją w kolumnie „skąd”); starsze tokenizery z folderów `main` są w osobnej sekcji niżej.

### Słownik do 32k

{tb.tabela(tb.wiersze("<=32k", False))}

{tb.tabela_tech(tb.wiersze("<=32k", False))}

TOKENIZATOREX jest tu jedynym tokenizerem tylko polskim, pozostałe są mieszane (PL + EN + kod), w tym nowe zgłoszenie HF superbpe-32k. Stąd obraz:
u nas najwięcej po polsku, u nich dużo więcej po angielsku i w kodzie. `pOnczek-v3-32k` ma najlepszy wynik w Pythonie w tej grupie.

### Słownik 64k

{tb.tabela(tb.wiersze("64k", False))}

{tb.tabela_tech(tb.wiersze("64k", False))}

### Słownik 96k i więcej

W tej grupie są słowniki od 98 tys. do 262 tys. tokenów, więc i tu większy ma przewagę (kolumna „słownik").

{tb.tabela(tb.wiersze("96k+", False))}

{tb.tabela_tech(tb.wiersze("96k+", False))}

### Cyfry

Jak tokenizer dzieli liczby (`¦` = granica tokenu, `␣` = spacja).

{tb.tabela_cyfr(KAND)}

Trzy style: (1) stałe grupy po trzy cyfry od prawej (Slayer v9.x, Arek v9, GregA v6.0c, Ania tokv2, TOKENIZATOREX), rok zawsze 2 tokeny;
(2) każda cyfra osobno (Kuba, Aciciapla), rok zawsze 4 tokeny; (3) bez reguły dla cyfr, podział wynika ze statystyki BPE (pOnczek i zgłoszenia HF PiotrSty):
częste liczby jak `2024` to jeden token, ale rzadkie rozpadają się nieregularnie (`1234567` → `12345¦67`).
Hipek grupuje po trzy od lewej (`202¦4`). Kwota `1 234 567,89 zł` to 6 tokenów w TOKENIZATOREX (spacja sklejona z grupą cyfr), 7–8 w oficjalnych Slayer
i 8 lub więcej u kandydatów z PR, bo spacja między grupami jest osobnym tokenem.

## Korekta po uwagach autorów

- **Hipek (PiotrS, PR #39):** najpierw zmierzono starą wersję z katalogu `PiotrS/Hipek` (NFKC, w tabelach wyżej: „stara wersja z zajęć”):
  round-trip {pct("Hipek-128k","rt")} na zestawie głównym, {pct("Hipek-128k","lost",2)} bajtów zgubionych/zmienionych i kara NFD +{pct("Hipek-128k","nfd")}.
  Teraz obok niej są zgłoszenia konkursowe HF PiotrSty (8 plików, rewizje z leaderboard.json): wszystkie mają token nowej linii `Ċ`,
  round-trip {HF_RT_MIN}% na zestawie głównym i {HF_LOST_MAX}% bajtów zgubionych/zmienionych, ale bez normalizatora, więc kara NFD to
  +{HF_NFD_MIN}%…+{HF_NFD_MAX}% zamiast 0,0% starej wersji. Po polsku (PL dynaword) nowe 128k mają {v("slayer-tokenizer-superbpe-128k","pl9")}–{v("HIP-tokenizer-128k","pl9")}
  wobec starego Hipek-128k {v("Hipek-128k","pl9")}; nowe 256k {v("slayer-tokenizer-superbpe-256k","pl9")}–{v("HIP-tokenizer","pl9")} wobec {v("Hipek-256k","pl9")}.
  Dla `HIP-tokenizer` i `HIP-tokenizer-128k` kolumna BZP ma kreskę (błąd kodowania 7 dokumentów BZP; szczegóły w `RAPORT_HF_HIPEK.md`).
- **GregA v6.0c (PR #42):** to analiza „co by było”, nie wynik pliku autora. Plik autora bez normalizatora ma karę NFD
  +{gkara("GregA-v6.0c-64k","bez")}% (64k) i +{gkara("GregA-v6.0c-128k","bez")}% (128k); kopia tego pliku z dodanym normalizatorem NFC
  (tylko w pamięci, plik autora bez zmian) ma karę NFD +{gkara("GregA-v6.0c-64k","z_NFC")}% / +{gkara("GregA-v6.0c-128k","z_NFC")}%
  przy tym samym rozmiarze słownika. Na tekstach już w NFC liczby tokenów się nie zmieniają. Szczegóły: `RAPORT_HF_HIPEK.md`.

## Mocne strony każdego autora

Kolejność według numerów PR. Porównania zawsze w obrębie grupy słownika.

**pOnczek (Aleksander O; PR #36, #40, #41).**
- `pOnczek-v3-128k` to najlepszy kandydat z PR (bez zgłoszeń HF) w grupie 96k+: PL {v("pOnczek-v3-128k","pl9")}, EN {v("pOnczek-v3-128k","en")}, BZP {v("pOnczek-v3-128k","bzp")}.
- `pOnczek-v3-64k`: trzeci po polsku w połączonej grupie 64k ({v("pOnczek-v3-64k","pl9")}; za Anią F3 i HF superbpe-64k), trzeci na BZP ({v("pOnczek-v3-64k","bzp")}) i najlepszy z kandydatów PR w Pythonie ({v("pOnczek-v3-64k","py")}).
- `pOnczek-v3-32k`: najlepszy Python w grupie do 32k ({v("pOnczek-v3-32k","py")}) przy dobrym angielskim ({v("pOnczek-v3-32k","en")}).
- Widać postęp między wersjami 64k: PL {v("pOnczek-v1-64k","pl9")} (v1) → {v("pOnczek-v2-64k","pl9")} (v2) → {v("pOnczek-v3-64k","pl9")} (v3), Python {v("pOnczek-v1-64k","py")} → {v("pOnczek-v2-64k","py")} → {v("pOnczek-v3-64k","py")}.
- Wszystkie wersje: round-trip 100%, niska kara NFD (ok. +9–10%).
- Do sprawdzenia przez autora: opis PR #41 mówi o grupach po 3 cyfry od prawej, a w plikach `tokenizer.json` pre-tokenizer nie ma reguły dla cyfr
  (`1234567` → `12345¦67`, `1234567890` → jeden token; losowa liczba 12-cyfrowa to średnio {f(W["tokenizery"]["pOnczek-v3-64k"]["cyfry"]["losowe_3000"]["srednio_tokenow_wg_dlugosci"]["12"],1)} tokenu zamiast 4). To samo zauważyliśmy w PR #45 dla v4. Możliwe, że reguła jest w innym miejscu, którego nie widzimy.

**Slayer v9-64k (Arek; PR #37).**
- Bardzo przewidywalny podział: cyfry zawsze po trzy od prawej, rok zawsze 2 tokeny, round-trip 100%, kara NFD tylko +{pct("Slayer-v9-64k-Arek","nfd")}.
- Wyraźnie lepszy od poprzednika v8 na tych samych tekstach: PL {v("Arek__Slayer__slayer-v8-64k","pl9")} → {v("Slayer-v9-64k-Arek","pl9")}, PL FLORES {v("Arek__Slayer__slayer-v8-64k","plsib")} → {v("Slayer-v9-64k-Arek","plsib")}, EN {v("Arek__Slayer__slayer-v8-64k","en")} → {v("Slayer-v9-64k-Arek","en")}. To potwierdza kierunek z opisu PR.
  W kodzie różnica jest mała (Python {v("Arek__Slayer__slayer-v8-64k","py")} → {v("Slayer-v9-64k-Arek","py")}), a w C v8 ma na naszej próbce więcej ({v("Arek__Slayer__slayer-v8-64k","c")} wobec {v("Slayer-v9-64k-Arek","c")}).
- Kompresja w środku grupy 64k (PL {v("Slayer-v9-64k-Arek","pl9")}); nowsze oficjalne v9.1 i v9.2 są o 1,5–3% wyżej.

**Kuba tok64k (PR #38).**
- Trzeci wynik w połączonej grupie 64k na polskim FLORES ({v("Kuba-tok64k","plsib")}), za zgłoszeniem HF `slayer-tokenizer-superbpe-64k` ({v("slayer-tokenizer-superbpe-64k","plsib")}) i `Ania-tokv2-F3-clT`. Nasza liczba jest bliska tej z README autora (5,47 na FLORES dev).
- Jeden z najrówniejszych PL/EN: {v("Kuba-tok64k","parytet",3)} tokenu polskiego na angielski.
- Cyfry zawsze pojedynczo. To świadomy wybór (arytmetyka, oszczędność słownika), który kosztuje na tekstach z wieloma liczbami: BZP {v("Kuba-tok64k","bzp")}.
- Round-trip 100%.
- Do sprawdzenia przez autora: drugi najwyższy w połączonej grupie 64k odsetek tokenów-bajtów ({pct("Kuba-tok64k","byt",2)}; najwyższe ma HF superbpe-64k, {pct("slayer-tokenizer-superbpe-64k","byt",2)}), czyli znaki spoza słownika (obce alfabety) rozbijane na bajty.
  Przy polskim, angielskim i kodzie nie ma to znaczenia.

**Hipek — stara wersja z katalogu `PiotrS/Hipek` (PiotrS; PR #39, NFKC).**
- Kara NFD 0% potwierdzona: normalizacja NFKC sprawia, że tekst w NFD kosztuje tyle samo tokenów.
- Bardzo równy PL/EN: {v("Hipek-256k","parytet",3)}–{v("Hipek-128k","parytet",3)} tokenu polskiego na angielski (zdania FLORES nie mają nowych linii, więc ten wynik jest czysty).
- Proste, czytelne grupowanie cyfr (do trzech, od lewej), rok zawsze 2 tokeny.
- Do poprawy: w słowniku nie ma tokenu nowej linii, więc biblioteka `tokenizers` po cichu ją pomija. Round-trip {pct("Hipek-128k","rt")} na zestawie głównym
  i {bzp_rt("Hipek-128k")} na BZP, ginie {pct("Hipek-128k","lost",2)} bajtów. W kodzie (gdzie nowe linie są wszędzie) wynik nie nadaje się do porównań, a kompresja ogólnie jest
  lekko zawyżona. README autora sam podaje round-trip 84% / 90%, więc to zgodne. NFKC dodatkowo zmienia znaki typu `²` → `2`, `…` → `...`.
  Prawdopodobnie wystarczy dodać pełny alfabet bajtów przy treningu.
- Twierdzeń „PL BPB #1, EN BPB #1" nie sprawdzaliśmy, bo dotyczą sondy modelowej, a nie kompresji. W samej kompresji, na zdaniach FLORES (bez nowych linii, więc bez zawyżenia),
  Hipek-128k ma {v("Hipek-128k","plsib")} po polsku i {v("Hipek-128k","en")} po angielsku; pozostałe tokenizery 128k z pierwotnego zestawu mają {v("Aciciapla-v0.2-128k-ns","plsib")}–{v("Slayer-v10-128k-PP","plsib")} i {v("Aciciapla-v0.2-128k-ns","en")}–{v("Slayer-v10-128k-PP","en")}.

**GregA v6.0c (PR #42).**
- Najlepszy kod C wśród kandydatów PR w obu grupach: {v("GregA-v6.0c-64k","c")} (64k) i {v("GregA-v6.0c-128k","c")} (128k); Python {v("GregA-v6.0c-64k","py")} / {v("GregA-v6.0c-128k","py")}.
- Cyfry konsekwentnie po trzy od prawej, rok zawsze 2 tokeny, round-trip 100%.
- Wobec własnego v5.2 (folder `main`) widać świadomą zamianę: kod w górę (Python {v("GregA__published__v5.2__GregA-v5.2-64k","py")} → {v("GregA-v6.0c-64k","py")}, C {v("GregA__published__v5.2__GregA-v5.2-64k","c")} → {v("GregA-v6.0c-64k","c")}), polski w dół (PL {v("GregA__published__v5.2__GregA-v5.2-64k","pl9")} → {v("GregA-v6.0c-64k","pl9")}).
- Słabsza strona: kara NFD +{pct("GregA-v6.0c-64k","nfd")}.

**Aciciapla v0.2 (dariosl; PR #43).**
- Wersje z superwordami: wysoki polski FLORES ({v("Aciciapla-v0.2-64k","plsib")} w 64k, {v("Aciciapla-v0.2-128k","plsib")} w 128k) i najniższa w grupie 64k kara NFD wśród tokenizerów bez normalizacji (+{pct("Aciciapla-v0.2-64k","nfd")}).
- Wersje `-ns`: najrówniejszy PL/EN w grupie 64k ({v("Aciciapla-v0.2-64k-ns","parytet",3)}) i najmniej tokenów-bajtów ({pct("Aciciapla-v0.2-64k-ns","byt",2)}). Kompresja niższa niż w wersjach z superwordami
  ({v("Aciciapla-v0.2-64k-ns","pl9")} wobec {v("Aciciapla-v0.2-64k","pl9")}), dokładnie tak, jak autor sam opisuje.
- Wszystkie cztery: round-trip 100% (potwierdza „lossless" z README). Cyfry pojedynczo.
- Na tekstach z wieloma liczbami (prawo, BZP) pojedyncze cyfry kosztują: PL dynaword {v("Aciciapla-v0.2-64k","pl9")} przy FLORES {v("Aciciapla-v0.2-64k","plsib")}.

**Ania tokv2 (PR #44).**
- `F3-clT` ma najwyższą polską kompresję na dynaword w całej połączonej grupie 64k: {v("Ania-tokv2-F3-clT","pl9")} (na FLORES {v("Ania-tokv2-F3-clT","plsib")}, za HF superbpe-64k {v("slayer-tokenizer-superbpe-64k","plsib")}). Wobec jej własnej kontroli `F0-cl` (zwykłe BPE, te same dane i regex) to +{f(100*(ROWS["Ania-tokv2-F3-clT"]["pl9"]/ROWS["Ania-tokv2-F0-cl"]["pl9"]-1),1)}% po polsku
  i +{f(100*(ROWS["Ania-tokv2-F3-clT"]["en"]/ROWS["Ania-tokv2-F0-cl"]["en"]-1),1)}% po angielsku przy prawie tym samym kodzie. Przycinanie z liczeniem użyć na korpusie z większym udziałem polskiego pomaga więc kompresji w obu językach.
- `F1-cl` i `F2-kur40dr` mają najwyższą angielską kompresję w grupie 64k ({v("Ania-tokv2-F1-cl","en")} i {v("Ania-tokv2-F2-kur40dr","en")}), wyższą niż większość tokenizerów 128k.
  Ceną jest polski ({v("Ania-tokv2-F1-cl","pl9")}); stosunek tokenów PL/EN {v("Ania-tokv2-F1-cl","parytet",2)}.
- Bardzo cenna jest sama konstrukcja eksperymentu: kontrola `F0` i warianty różniące się jednym elementem pozwalają zobaczyć, co skąd się bierze.
- Słabsza strona: wysoka kara NFD, od +{pct("Ania-tokv2-F1-cl","nfd")} do +{pct("Ania-tokv2-F3-clT","nfd")}.
- Autorka pisze, że w kodzie model wypada lepiej niż z v9.2; my mierzymy tylko kompresję i na naszej próbce kodu tokv2 ({v("Ania-tokv2-F1-cl","py")}–{v("Ania-tokv2-F2-kur40dr","py")} Python) nie jest powyżej v9.2 ({v("Slayer-v9.2-64k","py")}). To nie przeczy jej wynikowi, bo to inna miara.

**Oficjalne Slayer i pOnczek v4 (punkt odniesienia).**
- `Slayer-v9.2-64k`: najlepszy na BZP w grupie 64k wśród plików z pierwotnego zestawu ({v("Slayer-v9.2-64k","bzp")}; po włączeniu zgłoszeń HF wyżej jest `slayer-tokenizer-superbpe-64k` {v("slayer-tokenizer-superbpe-64k","bzp")}), kara NFD 0% (NFC), round-trip po NFC 100%.
- `Slayer-v11.1` (BPE i PathPiece): najlepszy kod C w obu grupach i najlepszy Python w grupie 64k (Python {v("Slayer-v11.1-64k-PP","py")}, C {v("Slayer-v11.1-64k-PP","c")}); po polsku niżej niż v9.x.
- `Slayer-v10-256k`: najwyższa kompresja wśród oficjalnych, przy największym słowniku; w połączonych tabelach po polsku wyżej są zgłoszenia HF `HIP-tokenizer` ({v("HIP-tokenizer","pl9")}) i `HIP-BEAT-256k` ({v("HIP-BEAT-256k","pl9")}). `pOnczek-v4-128k`: najlepszy Python wśród słowników 128k ({v("pOnczek-v4-128k","py")}), a po polsku ({v("pOnczek-v4-128k","pl9")}) wyżej są m.in. zgłoszenia HF 128k.

## Nasz TOKENIZATOREX 2.2.1 na tym tle

- Słownik 16k–32k jest celowo mały (model ok. 150M do polskich ogłoszeń). Porównanie ma sens tylko w grupie do 32k.
- W grupie do 32k po polsku jest pierwszy: {v("TOKENIZATOREX-2.2-32k","pl9")} dynaword, {v("TOKENIZATOREX-2.2-32k","plsib")} FLORES, {v("TOKENIZATOREX-2.2-32k","bzp")} BZP. Wersja 24k ({v("TOKENIZATOREX-2.2-24k","pl9")}) też jest przed tokenizerami mieszanymi 32k,
  wersja 16k ({v("TOKENIZATOREX-2.2-16k","pl9")}) jest za nimi.
- Po polsku wersja 32k jest na poziomie tokenizerów 64k (v9.1: {v("Slayer-v9.1-64k","pl9")} / {v("Slayer-v9.1-64k","plsib")}), ale poniżej najlepszych 64k ({v("Ania-tokv2-F3-clT","pl9")}, {v("pOnczek-v3-64k","pl9")}) i wyraźnie poniżej najlepszych w grupie 96k+ ({v("HIP-tokenizer","pl9")}).
  **Nie wygrywa z tokenizerami 128k i nie udajemy, że wygrywa.**
- Po angielsku ({v("TOKENIZATOREX-2.2-32k","en")}) i w kodzie ({v("TOKENIZATOREX-2.2-32k","py")} Python, {v("TOKENIZATOREX-2.2-32k","c")} C) przegrywa mniej więcej dwukrotnie z każdym tokenizerem mieszanym, także z tymi o tym samym rozmiarze
  (`pOnczek-v3-32k`: {v("pOnczek-v3-32k","en")} / {v("pOnczek-v3-32k","py")}). Słownik był uczony tylko na polskim.
- Round-trip {pct("TOKENIZATOREX-2.2-32k","rt")} na zestawie głównym i {bzp_rt("TOKENIZATOREX-2.2-32k")} na BZP: zamienia twarde spacje i inne spacje Unicode na zwykłą spację oraz normalizuje NFC.
  Każdy kandydat poza starym Hipkiem ma tu 100%. To nasza znana wada, opisana w karcie modelu.
- Ma jeden token specjalny (większość kandydatów 256) i najwyższy w tabeli do 32k odsetek tokenów-bajtów ({pct("TOKENIZATOREX-2.2-32k","byt",2)}): obce alfabety rozbija na bajty.
- BZP jest naszą dziedziną i tokenizer był pod nią strojony (słownik uczony na HPLT, nie na BZP). Mimo to oficjalny v9.2-64k ma na BZP więcej ({v("Slayer-v9.2-64k","bzp")}).

## Inne foldery autorów w `main`

Starsze i warsztatowe tokenizery, zmierzone tą samą procedurą. Wiele z nich to prace z pierwszych tygodni (mały słownik, jeden korpus),
więc niskie liczby nie są zarzutem. Kilka rzeczy wartych zauważenia:

- `Ania/tok64k` (64k–200k): najniższa kara NFD w rodzinie (ok. +7–9%), wersja 200k ma PL FLORES {v("Ania__tok64k__tokenizer-200k","plsib")}.
- `GregA v5.2`: po polsku wyżej niż v6.0c (64k: {v("GregA__published__v5.2__GregA-v5.2-64k","pl9")}), w kodzie niżej.
- `ppuzio dynaword-*`: bardzo dobry polski ({v("ppuzio__tokenizers__dynaword-64k-220mb","pl9")} przy 64k, {v("ppuzio__tokenizers__dynaword-128k-g220mb-l50mb","pl9")} przy 128k); uwaga, były uczone na polish-dynaword,
  z którego pochodzi też część naszych tekstów, więc kolumna „PL dynaword" może im sprzyjać. FLORES ({v("ppuzio__tokenizers__dynaword-64k-220mb","plsib")} / {v("ppuzio__tokenizers__dynaword-128k-g220mb-l50mb","plsib")}) jest od tego wolny.
- `KasiaMP tokenizer32k`: PL {v("KasiaMP__wyniki__tokenizer32k","pl9")} i Python {v("KasiaMP__wyniki__tokenizer32k","py")}, czyli lepszy kod niż w pozostałych polskich tokenizerach z `main` tej wielkości.
- `Janek` (8k): jedyny mały tokenizer z normalizacją NFC, kara NFD 0%.
- `dawidm/PollockBPE`: po angielsku {v("dawidm__PollockBPE","en")}, po polsku {v("dawidm__PollockBPE","pl9")}: w tym pliku polskie litery idą znak po znaku. Możliwe, że tokenizer wymaga
  przetwarzania po stronie autora, którego nie uruchamialiśmy; wynik polski traktujemy jako orientacyjny.

### Do 32k (foldery `main`)

{tb.tabela(tb.wiersze("<=32k", True))}

### 64k (foldery `main`)

{tb.tabela(tb.wiersze("64k", True))}

### 96k i więcej (foldery `main`)

{tb.tabela(tb.wiersze("96k+", True))}

Cechy techniczne tych tokenizerów (round-trip, cyfry, NFD) są w `tabele.md` i `wyniki.json`. Wszystkie mają round-trip 100% na zestawie głównym.

### Niezmierzone

{tb.niezmierzone()}

## Kontrola: drugi, niezależny przebieg

**1. Inny skrypt, inna ścieżka kodu** (`skrypty/kontrola.py`). Tokenizer ładowany przez `transformers.PreTrainedTokenizerFast`
zamiast `tokenizers.Tokenizer`, kodowanie dokument po dokumencie zamiast wsadowo, teksty czytane wprost ze źródeł (TSV, pliki CPython, JSONL),
nic wspólnego z `pomiar.py`. Pięć tokenizerów (nasz, oficjalny, kandydat BPE, kandydat z ubytkiem bajtów, PathPiece), siedem korpusów.
Wynik: **{K1["zgodne"]}/{K1["wszystkie"]} zgodnych** co do bajtów, liczby tokenów i liczby dokumentów z dokładnym round-tripem.

{kontrola_tabela()}

**2. Zgodność z opublikowanym pomiarem z PR #45** (`skrypty/kontrola_pr45.py`). Dla ośmiu tokenizerów wspólnych z PR #45 (te same pliki wg SHA-256)
i 13 wspólnych korpusów (BZP + 12 domen dynaword) liczby tokenów są identyczne: **{K2["zgodne"]}/{K2["wszystkie"]}**.

**3. Kopia HF a plik z PR.** `SlayerLab/pOnczek-v3-128k` i `Aleksander O/pOnczek/tokenizer-v3-128k.json` to ten sam plik (SHA-256), wyniki identyczne.

## Ograniczenia

- Tylko kompresja i cechy techniczne. Tokenizer o najwyższej kompresji nie musi dać najlepszego modelu (Aciciapla `-ns` i Ania tokv2 pokazują to na własnych testach modeli).
- Małe próbki: ok. 130 KB na domenę, 1,2 MB polskiego w zestawie głównym, 130 KB angielskiego, 270 KB kodu. Różnice poniżej 1–2% mogą być przypadkowe.
- Kod to tylko Python i C z jednego projektu (CPython). Brak JS, JSON, YAML, logów, sesji agentowych, matematyki — a kilku autorów optymalizowało właśnie pod nie.
- Angielski to tylko zdania FLORES (styl encyklopedyczny).
- Nie wiemy, które teksty testowe były w danych treningowych kandydatów (dynaword jest zbiorem publicznym).
- Tokeny specjalne: nie ustawialiśmy `encode_special_tokens` / `split_special_tokens`, które zalecają Kuba, Ania i dariosl. W naszych tekstach nie ma napisów w rodzaju `<|im_start|>`, więc na liczby to nie wpływa.
- Stary Hipek (`PiotrS/Hipek`, NFKC): liczby z gwiazdką są zawyżone przez zgubione nowe linie; nie korygowaliśmy ich.
- Zgodności z llama.cpp nie sprawdzaliśmy.

## Jak odtworzyć

```
python -I skrypty/pobierz.py          # pliki tokenizerów -> tokenizery/, zrodla.json
python -I skrypty/zbuduj_teksty.py    # teksty -> teksty/, teksty.json (wymaga próbki dynaword i, opcjonalnie, pliku BZP)
python -I skrypty/pomiar.py           # wyniki.json (ok. 60 min na laptopie; --bez-bzp skraca do kilku minut)
python -I skrypty/pobierz_hf.py       # zrodla_hf.json + pliki HF (rewizje z leaderboard.json)
python -I skrypty/pomiar_hf.py        # wyniki_hf.json (8 zgłoszeń konkursowych HF PiotrSty)
python -I skrypty/kontrola.py         # kontrola.json
python -I skrypty/kontrola_pr45.py    # kontrola_pr45.json
python -I skrypty/tabele.py > tabele.md
python -I skrypty/raport.py           # RAPORT.md, RAPORT_EN.md
```

Pliki: `wyniki.json` (wszystkie liczby, także per domena i zestaw dodatkowy), `wyniki_hf.json` ({NHF} zgłoszeń HF PiotrSty), `zrodla.json`, `zrodla_hf.json`, `teksty.json`, `kontrola.json`,
`kontrola_pr45.json`, `tabele.md` (pełne tabele ze wszystkimi tokenizerami), `SZKICE_ODPOWIEDZI.md` (szkice komentarzy do PR, nieopublikowane).
"""


def en_table(md):
    rep = [("tokenizer | skąd | słownik | PL dynaword (9) | PL FLORES | EN FLORES | kod Python | kod C | BZP",
            "tokenizer | source | vocab | PL dynaword (9) | PL FLORES | EN FLORES | Python code | C code | BZP notices"),
           ("nasz (HF)", "ours (HF)"),
           ("tokenizer | model | normalizacja | tokeny specjalne | round-trip dokładny | round-trip po NFC | "
            "bajty zgubione/zmienione | tokeny-bajty | cyfr na token | kara NFD | tokeny PL/EN (FLORES)",
            "tokenizer | model | normalizer | special tokens | exact round-trip | round-trip vs NFC | "
            "bytes lost/changed | raw-byte tokens | digits per token | NFD penalty | PL/EN tokens (FLORES)"),
           ("NFC + zamiana spacji Unicode", "NFC + Unicode-space folding"), ("| brak |", "| none |"),
           ("zgłoszenie konkursowe (HF, rewizja z leaderboard.json)", "contest entry (HF, revision from leaderboard.json)"),
           ("stara wersja z zajęć (NFKC)", "old class version (NFKC)")]
    for a, b in rep:
        md = md.replace(a, b)
    return md.replace(",", ".") if False else md


EN = f"""# Community tokenizers for Slayer: an independent measurement on identical texts

Measured {W["meta"]["data"]} with `tokenizers` {W["meta"]["tokenizers"]} on a laptop CPU. **{NM+NHF} tokenizer files measured**
(PR #36–#44 candidates, official Slayer v9.1/v9.2/v10/v11.1, pOnczek v4, our TOKENIZATOREX 2.2.1, older folders on `main`, and {NHF} PiotrSty HF contest entries from `wyniki_hf.json`, revisions from leaderboard.json);
**{NN} files not measured** because they are not in the `tokenizers` library format and would need the author's own code, which we did not run.
The full report is in Polish: `RAPORT.md`. Numbers use a decimal comma.

This measures **compression and technical properties only**. No model was trained; nothing here says which tokenizer gives a better model.

## Method

- Every tokenizer receives **byte-identical input** (SHA-256 of each corpus in `teksty.json`, verified before measuring), same script, `add_special_tokens=False`.
- **Bytes per token** = UTF-8 bytes of the original text / tokens (higher = fewer tokens).
- Texts with a clear licence: 9 domains of `SlayerLab/polish-dynaword` (official documents, CC BY / CC BY-SA, EU reuse policy), the 1004 FLORES/SIB-200
  sentences in Polish and the same sentences in English (CC BY-SA 4.0), CPython 3.12.10 sources in Python and C (PSF-2.0).
  BZP procurement notices (our own extracted file) are used for counting only and are not published.
- Also measured: exact round-trip (`decode(encode(x)) == x`), bytes lost after decode, share of raw-byte tokens (no tokenizer here has `<unk>`),
  digit splitting on 3000 random numbers, NFD penalty on Polish, PL/EN token ratio on parallel sentences.
- **A larger vocabulary naturally gives more bytes per token**, so results are grouped by vocabulary size. Do not compare across groups.
- Small samples (about 130 KB per domain): differences below 1–2% are not meaningful. Part of the candidates trained on polish-dynaword,
  so the FLORES column is the cleaner one.

## Results (bytes per token; bold = best in table; `*` = tokenizer drops bytes)

### Vocabulary up to 32k

{en_table(tb.tabela(tb.wiersze("<=32k", False)))}

### Vocabulary 64k

{en_table(tb.tabela(tb.wiersze("64k", False)))}

{en_table(tb.tabela_tech(tb.wiersze("64k", False)))}

### Vocabulary 96k and above

{en_table(tb.tabela(tb.wiersze("96k+", False)))}

Technical tables for all groups and the older `main` folders: `tabele.md`, `wyniki.json`.

## Correction after the authors' comments

- **Hipek (PiotrSty, PR #39):** we first measured the old version from the `PiotrS/Hipek` catalogue (NFKC, labelled "old class version" above):
  exact round-trip {pct("Hipek-128k","rt")} on the main set, {pct("Hipek-128k","lost",2)} of bytes lost/changed and NFD penalty +{pct("Hipek-128k","nfd")}.
  The tables now also include the PiotrSty HF contest entries (8 files, revisions from leaderboard.json): all have the newline token `Ċ`,
  exact round-trip {HF_RT_MIN}% on the main set and {HF_LOST_MAX}% of bytes lost/changed, but no normalizer, so the NFD penalty is
  +{HF_NFD_MIN}%…+{HF_NFD_MAX}% instead of 0,0% for the old version. In Polish (PL dynaword) the new 128k have {v("slayer-tokenizer-superbpe-128k","pl9")}–{v("HIP-tokenizer-128k","pl9")}
  vs old Hipek-128k {v("Hipek-128k","pl9")}; the new 256k {v("slayer-tokenizer-superbpe-256k","pl9")}–{v("HIP-tokenizer","pl9")} vs {v("Hipek-256k","pl9")}.
  For `HIP-tokenizer` and `HIP-tokenizer-128k` the BZP column is a dash (encoding error on 7 BZP documents; details in `RAPORT_HF_HIPEK.md`).
- **GregA v6.0c (PR #42):** this is a what-if analysis, not a result for the author's file. The author file without a normalizer has an NFD penalty of
  +{gkara("GregA-v6.0c-64k","bez")}% (64k) and +{gkara("GregA-v6.0c-128k","bez")}% (128k); a copy of the file with an added NFC normalizer
  (in memory only, author file unchanged) has an NFD penalty of +{gkara("GregA-v6.0c-64k","z_NFC")}% / +{gkara("GregA-v6.0c-128k","z_NFC")}%
  at the same vocabulary size. Token counts on already-NFC texts do not change. Details: `RAPORT_HF_HIPEK.md`.

## What each author's tokenizer does best

- **pOnczek (PR #36, #40, #41):** v3-128k is the best PR-candidate file in the 96k+ group (HF entries excluded; PL {v("pOnczek-v3-128k","pl9")}, EN {v("pOnczek-v3-128k","en")}); v3-64k is third in Polish in the combined 64k group
  and the best PR candidate on Python; v3-32k has the best Python at 32k. 100% round-trip, low NFD penalty. Note: the shipped pre-tokenizer has no digit rule
  although PR #41 describes right-to-left 3-digit grouping (`1234567` → `12345¦67`).
- **Slayer v9-64k by Arek (PR #37):** very predictable splitting (digits always in threes from the right, a year is always 2 tokens), 100% round-trip,
  NFD penalty +{pct("Slayer-v9-64k-Arek","nfd")}; clearly better than v8 on the same texts.
- **Kuba tok64k (PR #38):** third-best Polish FLORES in the combined 64k group ({v("Kuba-tok64k","plsib")}, behind HF superbpe-64k and Ania F3), balanced PL/EN ({v("Kuba-tok64k","parytet",3)}), single-digit tokens by design.
- **Old Hipek from `PiotrS/Hipek` (PR #39, NFKC):** NFD penalty 0% (NFKC) confirmed and a very balanced PL/EN ratio. Issue: the vocabulary has no newline token, so `tokenizers` silently drops `\\n`
  (round-trip {pct("Hipek-128k","rt")}, {pct("Hipek-128k","lost",2)} of bytes lost); its compression figures are therefore slightly inflated and code results are not comparable. The PiotrSty HF contest entries have the newline token and exact round-trip {pct("HIP-tokenizer","rt")} on the main set (see Correction below).
- **GregA v6.0c (PR #42):** best C code among PR candidates in both groups ({v("GregA-v6.0c-64k","c")} / {v("GregA-v6.0c-128k","c")}), consistent digit grouping; trades some Polish for code versus v5.2.
- **Aciciapla v0.2 (PR #43):** superword variants have high Polish FLORES and the lowest NFD penalty among non-normalising 64k tokenizers; `-ns` variants have the most balanced PL/EN
  ratio at 64k and the fewest raw-byte tokens, with lower compression, exactly as the author states. All four are lossless.
- **Ania tokv2 (PR #44):** F3-clT has the highest Polish compression in the whole 64k group ({v("Ania-tokv2-F3-clT","pl9")}), {f(100*(ROWS["Ania-tokv2-F3-clT"]["pl9"]/ROWS["Ania-tokv2-F0-cl"]["pl9"]-1),1)}% above her own plain-BPE control F0;
  F1/F2 have the highest English compression at 64k ({v("Ania-tokv2-F2-kur40dr","en")}). Weak spot: NFD penalty of +59–77%.
- **Official:** v9.2-64k is best on BZP at 64k among the original files with 0% NFD penalty (HF superbpe-64k is higher, {v("slayer-tokenizer-superbpe-64k","bzp")}); v11.1 is best on C code (and on Python at 64k); v10-256k has the highest compression among officials (largest vocabulary), while in the combined tables HF HIP-tokenizer ({v("HIP-tokenizer","pl9")}) and HIP-BEAT-256k ({v("HIP-BEAT-256k","pl9")}) are higher in Polish.

## Our TOKENIZATOREX 2.2.1, honestly

A Polish-only tokenizer with a deliberately small vocabulary (16k–32k). In the up-to-32k group it is first in Polish ({v("TOKENIZATOREX-2.2-32k","pl9")} dynaword, {v("TOKENIZATOREX-2.2-32k","plsib")} FLORES)
and roughly matches 64k tokenizers there (v9.1: {v("Slayer-v9.1-64k","pl9")}). It does **not** beat 128k tokenizers and is not expected to. In English ({v("TOKENIZATOREX-2.2-32k","en")}) and code ({v("TOKENIZATOREX-2.2-32k","py")})
it is about twice as bad as any mixed tokenizer, including same-size ones. Its exact round-trip is {pct("TOKENIZATOREX-2.2-32k","rt")} because it folds Unicode spaces and applies NFC;
every candidate except old Hipek has 100%.

## Verification

- A second, independent script (`skrypty/kontrola.py`: `transformers.PreTrainedTokenizerFast`, one document at a time, texts re-read from the raw sources)
  reproduced bytes, token counts and round-trip counts in **{K1["zgodne"]}/{K1["wszystkie"]}** tokenizer × corpus pairs (5 tokenizers, 7 corpora).
- Token counts match the published PR #45 measurement in **{K2["zgodne"]}/{K2["wszystkie"]}** shared tokenizer × corpus pairs.

## Limitations

Compression only; small samples; code is Python and C from one project; English is FLORES only; no agent sessions, JSON, maths or llama.cpp parity;
possible training-data overlap with polish-dynaword; special-token injection not tested.
"""

for name, text in (("RAPORT.md", PL), ("RAPORT_EN.md", EN)):
    with open(os.path.join(R, name), "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    print(name, len(text))
