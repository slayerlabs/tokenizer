# Tokenizery społeczności Slayera: niezależny pomiar na tych samych tekstach

Data pomiaru: 2026-12-12. Biblioteka `tokenizers` 0.23.3, Python 3.12.10, laptop, sam procesor.
Zmierzone: **75 plików tokenizerów** (w tym kandydaci z PR #36–#44, oficjalne Slayer v9.1/v9.2/v10/v11.1, pOnczek v4,
nasz TOKENIZATOREX 2.2.1 oraz 8 zgłoszeń konkursowych HF PiotrSty z `wyniki_hf.json`, rewizje z leaderboard.json).
Niezmierzone: **30 plików** w formacie własnym autorów (lista na końcu).

To jest pomiar **samej kompresji i cech technicznych**. Nie trenowaliśmy żadnego modelu, więc raport nie mówi,
z którym tokenizerem model będzie lepszy.

## W skrócie

- **Każdy tokenizer dostał identyczne bajty.** Teksty mają sumy SHA-256 w `teksty.json`, skrypt sprawdza je przed pomiarem.
  W PR #45 kod był w dwóch rundach liczony na różnych plikach; tu jest jeden zestaw dla wszystkich.
- **Większy słownik daje więcej bajtów na token i to jest normalne.** Dlatego porównujemy w trzech grupach:
  do 32k, 64k, 96k i więcej. Porównanie 32k z 128k wprost nie ma sensu.
- **Grupa 64k (najwięcej kandydatów):** po polsku najwięcej bajtów na token ma `Ania-tokv2-F3-clT` (4,82),
  potem zgłoszenie konkursowe HF `slayer-tokenizer-superbpe-64k` (4,79) i `pOnczek-v3-64k` (4,74).
  Oficjalny `Slayer-v9.2-64k` ma 4,64.
  Po angielsku `Ania-tokv2-F2/F1` (6,17 / 6,14), w kodzie oficjalny `Slayer-v11.1-64k`
  (4,45 Python, 4,06 C), a z kandydatów PR `pOnczek-v3-64k` (4,32 Python) i `GregA-v6.0c-64k` (3,60 C).
- **Grupa 96k+:** z kandydatów PR (bez zgłoszeń HF) najlepszy po polsku i angielsku jest `pOnczek-v3-128k` (5,31 / 6,11).
  Po polsku wyżej są oficjalne `pOnczek-v4-128k`, `Slayer-v10-128k` i `Slayer-v10-256k` (ten ostatni ma dwa razy większy słownik)
  oraz zgłoszenia konkursowe HF PiotrSty, z `HIP-tokenizer` (6,05) na czele.
- **Stara wersja Hipka z katalogu `PiotrS/Hipek` (PR #39, NFKC) gubi znaki nowej linii** przy wczytaniu biblioteką `tokenizers`: w słowniku nie ma tokenu `\n`.
  Round-trip 80,1% dokumentów, 0/800 ogłoszeń BZP. Jej liczby kompresji są przez to trochę zawyżone
  (oznaczone gwiazdką). Zaleta starej wersji potwierdzona: kara NFD 0%.
  Zgłoszenia konkursowe HF PiotrSty mają token nowej linii i round-trip 100,0% na zestawie głównym (szczegóły niżej, sekcja korekt).
- **Nasz TOKENIZATOREX 2.2-32k** jest najlepszy po polsku w grupie do 32k (4,58) i po polsku jest na poziomie
  tokenizerów 64k (v9.1: 4,57). Po angielsku i w kodzie przegrywa mniej więcej dwukrotnie z każdym tokenizerem
  mieszanym (2,71 EN, 1,77 Python). Z tokenizerami 128k po polsku też przegrywa i to jest w porządku: ma cztery razy mniejszy słownik.
  Ma też wadę, której kandydaci nie mają: round-trip 96,6% (normalizuje spacje Unicode i NFC).
- **Kontrola:** drugi skrypt (inna biblioteka wejściowa, inne wczytanie tekstów) dał te same liczby w **35/35** porównaniach,
  a liczby tokenów zgadzają się z opublikowanym pomiarem z PR #45 w **104/104** przypadkach.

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

Niezmierzone: 30 plików z `main`, które nie są w formacie biblioteki `tokenizers` (własny zapis słownika i sklejeń:
Arek/`<rozmiar>`/*.json, Jakub K., maciej, ola, patryk, ppuzio v1, jeden plik KasiaMP). Zgodnie z zasadą nie uruchamialiśmy
kodu autorów, więc mają wpis „nie zmierzono: wymaga własnego kodu". Pełna lista na końcu.

Poza zakresem tego raportu: otwarte PR #25–#30 (nie były na liście) i foldery bez pliku tokenizera (piotr).

Pliki pobrane publicznie, bez logowania: z GitHuba ze stałych commitów, z Hugging Face ze stałych rewizji.
Źródło, rewizja i SHA-256 każdego pliku: `zrodla.json` i dla zgłoszeń HF `zrodla_hf.json` (rewizje z leaderboard.json).

## Teksty

Samych tekstów w repozytorium nie ma. Jest manifest `teksty.json` (źródło, licencja, liczba dokumentów, bajty, SHA-256 korpusu)
i skrypt `skrypty/zbuduj_teksty.py`, który je odtwarza.

| korpus | zestaw | dokumenty | bajty | źródło | licencja / status |
|---|---|---:|---:|---|---|
| `PL_dynaword_dziennik_ustaw` | główny | 13 | 127 363 | SlayerLab/polish-dynaword @49a1df6e, domena dziennik_ustaw | materiały urzędowe (karta: public-domain, official documents) |
| `PL_dynaword_eurlex` | główny | 31 | 128 581 | SlayerLab/polish-dynaword @49a1df6e, domena eurlex | LicenseRef-EU-Reuse-Policy (decyzja KE 2011/833/UE o ponownym wykorzystaniu) |
| `PL_dynaword_global_voices` | główny | 24 | 133 638 | SlayerLab/polish-dynaword @49a1df6e, domena global_voices | CC-BY-3.0 |
| `PL_dynaword_govpl` | główny | 48 | 128 414 | SlayerLab/polish-dynaword @49a1df6e, domena govpl | CC-BY-SA-4.0 |
| `PL_dynaword_parliamentary` | główny | 7 | 136 685 | SlayerLab/polish-dynaword @49a1df6e, domena parliamentary | materiały urzędowe (karta: public-domain, official documents) |
| `PL_dynaword_plwiki_talk` | główny | 22 | 130 806 | SlayerLab/polish-dynaword @49a1df6e, domena plwiki_talk | CC BY-SA 3.0/4.0 (per rekord) |
| `PL_dynaword_sejm_committee_transcripts` | główny | 204 | 128 663 | SlayerLab/polish-dynaword @49a1df6e, domena sejm_committee_transcripts | materiały urzędowe (karta: public-domain, official documents) |
| `PL_dynaword_wikinews` | główny | 87 | 127 843 | SlayerLab/polish-dynaword @49a1df6e, domena wikinews | CC BY 2.5/4.0 (per rekord) |
| `PL_dynaword_wikipedia` | główny | 129 | 128 213 | SlayerLab/polish-dynaword @49a1df6e, domena wikipedia | CC BY-SA 3.0/4.0 (per rekord) |
| `PL_dynaword_biblioteka_nauki` | dodatkowy | 6 | 127 386 | SlayerLab/polish-dynaword @49a1df6e, domena biblioteka_nauki | licencja per rekord (pole license zbioru); w próbce nie zapisana - do potwierdzenia |
| `PL_dynaword_wolne_lektury` | dodatkowy | 35 | 149 480 | SlayerLab/polish-dynaword @49a1df6e, domena wolne_lektury | per rekord: domena publiczna / LAL 1.3 / CC BY-SA; w próbce nie zapisana - do potwierdzenia |
| `PL_dynaword_ted_pl` | dodatkowy | 38 | 134 703 | SlayerLab/polish-dynaword @49a1df6e, domena ted_pl | ogłoszenia TED: status ogłoszenia urzędowego, karta: 'no licence granted' |
| `PL_sib200` | główny | 1004 | 146 914 | Davlan/sib200 @38977a66, pol_Latn | CC-BY-SA-4.0 (SIB-200 / FLORES-200) |
| `EN_sib200` | główny | 1004 | 129 813 | Davlan/sib200 @38977a66, eng_Latn | CC-BY-SA-4.0 (SIB-200 / FLORES-200) |
| `KOD_python` | główny | 12 | 192 744 | python/cpython tag v3.12.10 (Python) | PSF-2.0 (Python Software Foundation License) |
| `KOD_c` | główny | 4 | 79 269 | python/cpython tag v3.12.10 (C) | PSF-2.0 (Python Software Foundation License) |
| `BZP_800` | dodatkowy | 800 | 17 529 669 | 800 ogłoszeń o zamówieniu BZP 2024-2025 | ogłoszenia BZP są publiczne (e-Zamówienia); nasz plik to tekst po własnej ekstrakcji i anonimizacji - używany wyłącznie do liczenia, w tym repozytorium go nie ma |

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

| tokenizer | skąd | słownik | PL dynaword (9) | PL FLORES | EN FLORES | kod Python | kod C | BZP |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| TOKENIZATOREX-2.2-32k | nasz (HF) | 32 000 | **4,58** | **5,35** | 2,71 | 1,77 | 1,61 | **5,00** |
| TOKENIZATOREX-2.2-24k | nasz (HF) | 24 000 | 4,37 | 5,02 | 2,61 | 1,73 | 1,58 | 4,69 |
| slayer-tokenizer-superbpe-32k | PR #39 — zgłoszenie konkursowe (HF, rewizja z leaderboard.json) | 32 732 | 4,27 | 4,87 | **4,99** | 2,50 | 2,11 | 4,68 |
| Slayer-v10-32k-PP | HF SlayerLab | 32 768 | 4,20 | 4,77 | 4,90 | 3,90 | **3,37** | 4,46 |
| pOnczek-v3-32k | PR #41 | 32 768 | 4,16 | 4,50 | 4,83 | **3,97** | 3,28 | 4,41 |
| TOKENIZATOREX-2.2-16k | nasz (HF) | 16 000 | 4,01 | 4,58 | 2,43 | 1,66 | 1,54 | 4,30 |

| tokenizer | model | normalizacja | tokeny specjalne | round-trip dokładny | round-trip po NFC | bajty zgubione/zmienione | tokeny-bajty | cyfr na token | kara NFD | tokeny PL/EN (FLORES) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| TOKENIZATOREX-2.2-32k | BPE | NFC + zamiana spacji Unicode | 1 | 96,6% | 96,6% | 0,12% | 0,98% | 2,60 | +0,0% | 0,572 |
| TOKENIZATOREX-2.2-24k | BPE | NFC + zamiana spacji Unicode | 1 | 96,6% | 96,6% | 0,12% | 0,94% | 2,60 | +0,0% | 0,589 |
| slayer-tokenizer-superbpe-32k | BPE | brak | 0 | 100,0% | 100,0% | 0,00% | 0,93% | 1,77 | +65,7% | 1,160 |
| Slayer-v10-32k-PP | Unigram/PathPiece | brak | 256 | 100,0% | 100,0% | 0,00% | 0,46% | 1,70 | +63,5% | 1,161 |
| pOnczek-v3-32k | BPE | brak | 256 | 100,0% | 100,0% | 0,00% | 0,49% | 2,22 | +9,8% | 1,213 |
| TOKENIZATOREX-2.2-16k | BPE | NFC + zamiana spacji Unicode | 1 | 96,6% | 96,6% | 0,12% | 0,94% | 2,60 | +0,0% | 0,600 |

TOKENIZATOREX jest tu jedynym tokenizerem tylko polskim, pozostałe są mieszane (PL + EN + kod), w tym nowe zgłoszenie HF superbpe-32k. Stąd obraz:
u nas najwięcej po polsku, u nich dużo więcej po angielsku i w kodzie. `pOnczek-v3-32k` ma najlepszy wynik w Pythonie w tej grupie.

### Słownik 64k

| tokenizer | skąd | słownik | PL dynaword (9) | PL FLORES | EN FLORES | kod Python | kod C | BZP |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Ania-tokv2-F3-clT | PR #44 | 65 536 | **4,82** | 5,57 | 5,60 | 4,13 | 3,48 | 4,84 |
| slayer-tokenizer-superbpe-64k | PR #39 — zgłoszenie konkursowe (HF, rewizja z leaderboard.json) | 63 964 | 4,79 | **5,61** | 5,60 | 3,26 | 2,69 | **5,30** |
| pOnczek-v3-64k | PR #41 | 65 536 | 4,74 | 5,23 | 5,47 | 4,32 | 3,51 | 5,04 |
| Slayer-v9.2-64k | HF SlayerLab | 65 536 | 4,64 | 5,32 | 5,51 | 4,27 | 3,64 | 5,08 |
| Ania-tokv2-F0-cl | PR #44 | 65 536 | 4,59 | 5,15 | 5,34 | 4,16 | 3,52 | 4,62 |
| pOnczek-v1-64k | PR #36 | 65 536 | 4,59 | 5,21 | 5,45 | 4,26 | 3,45 | 4,90 |
| Slayer-v9.1-64k | HF SlayerLab | 65 536 | 4,57 | 5,25 | 5,48 | 4,26 | 3,64 | 5,01 |
| pOnczek-v2-64k | PR #40 | 65 536 | 4,55 | 5,11 | 5,49 | 4,29 | 3,46 | 4,83 |
| Slayer-v11.1-64k-PP | HF SlayerLab | 65 536 | 4,50 | 5,18 | 5,29 | **4,45** | **4,06** | 4,60 |
| Slayer-v9-64k-Arek | PR #37 | 65 536 | 4,50 | 5,22 | 5,43 | 4,12 | 3,51 | 4,75 |
| Kuba-tok64k | PR #38 | 65 536 | 4,48 | 5,44 | 5,29 | 4,07 | 3,49 | 4,79 |
| GregA-v6.0c-64k | PR #42 | 65 536 | 4,43 | 4,98 | 5,20 | 4,21 | 3,60 | 4,57 |
| Slayer-v11.1-64k-BPE | HF SlayerLab | 65 536 | 4,42 | 5,07 | 5,20 | 4,38 | 3,99 | 4,56 |
| Aciciapla-v0.2-64k | PR #43 | 65 536 | 4,39 | 5,34 | 5,15 | 4,00 | 3,26 | 4,65 |
| Ania-tokv2-F2-kur40dr | PR #44 | 65 536 | 4,22 | 4,64 | **6,17** | 4,20 | 3,49 | 4,30 |
| Ania-tokv2-F1-cl | PR #44 | 65 536 | 4,19 | 4,62 | 6,14 | 4,09 | 3,41 | 4,18 |
| Aciciapla-v0.2-64k-ns | PR #43 | 65 536 | 4,06 | 4,91 | 4,48 | 3,58 | 3,09 | 4,34 |

| tokenizer | model | normalizacja | tokeny specjalne | round-trip dokładny | round-trip po NFC | bajty zgubione/zmienione | tokeny-bajty | cyfr na token | kara NFD | tokeny PL/EN (FLORES) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Ania-tokv2-F3-clT | Unigram/PathPiece | brak | 256 | 100,0% | 100,0% | 0,00% | 0,34% | 2,60 | +77,1% | 1,138 |
| slayer-tokenizer-superbpe-64k | BPE | brak | 0 | 100,0% | 100,0% | 0,00% | 0,88% | 2,04 | +77,2% | 1,130 |
| pOnczek-v3-64k | BPE | brak | 256 | 100,0% | 100,0% | 0,00% | 0,34% | 2,30 | +9,7% | 1,184 |
| Slayer-v9.2-64k | BPE | NFC | 256 | 100,0% | 100,0% | 0,00% | 0,27% | 2,60 | +0,0% | 1,172 |
| Ania-tokv2-F0-cl | BPE | brak | 256 | 100,0% | 100,0% | 0,00% | 0,24% | 2,60 | +70,0% | 1,173 |
| pOnczek-v1-64k | BPE | brak | 256 | 100,0% | 100,0% | 0,00% | 0,33% | 2,30 | +9,3% | 1,185 |
| Slayer-v9.1-64k | BPE | brak | 256 | 100,0% | 100,0% | 0,00% | 0,27% | 2,60 | +9,0% | 1,182 |
| pOnczek-v2-64k | BPE | brak | 256 | 100,0% | 100,0% | 0,00% | 0,27% | 2,30 | +9,5% | 1,216 |
| Slayer-v11.1-64k-PP | Unigram/PathPiece | brak | 256 | 100,0% | 100,0% | 0,00% | 0,40% | 1,96 | +23,3% | 1,156 |
| Slayer-v9-64k-Arek | BPE | brak | 256 | 100,0% | 100,0% | 0,00% | 0,26% | 2,60 | +8,9% | 1,178 |
| Kuba-tok64k | BPE | brak | 256 | 100,0% | 100,0% | 0,00% | 0,76% | 1,00 | +26,2% | 1,101 |
| GregA-v6.0c-64k | BPE | brak | 256 | 100,0% | 100,0% | 0,00% | 0,36% | 2,60 | +56,4% | 1,183 |
| Slayer-v11.1-64k-BPE | BPE | brak | 256 | 100,0% | 100,0% | 0,00% | 0,39% | 1,96 | +24,6% | 1,162 |
| Aciciapla-v0.2-64k | BPE | brak | 256 | 100,0% | 100,0% | 0,00% | 0,25% | 1,00 | +8,5% | 1,091 |
| Ania-tokv2-F2-kur40dr | Unigram/PathPiece | brak | 256 | 100,0% | 100,0% | 0,00% | 0,32% | 2,60 | +59,6% | 1,506 |
| Ania-tokv2-F1-cl | Unigram/PathPiece | brak | 256 | 100,0% | 100,0% | 0,00% | 0,32% | 2,60 | +59,4% | 1,503 |
| Aciciapla-v0.2-64k-ns | BPE | brak | 256 | 100,0% | 100,0% | 0,00% | 0,19% | 1,00 | +21,0% | 1,033 |

### Słownik 96k i więcej

W tej grupie są słowniki od 98 tys. do 262 tys. tokenów, więc i tu większy ma przewagę (kolumna „słownik").

| tokenizer | skąd | słownik | PL dynaword (9) | PL FLORES | EN FLORES | kod Python | kod C | BZP |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| HIP-tokenizer | PR #39 — zgłoszenie konkursowe (HF, rewizja z leaderboard.json) | 262 089 | **6,05** | **7,26** | 6,82 | 4,22 | 3,57 | – |
| HIP-BEAT-256k | PR #39 — zgłoszenie konkursowe (HF, rewizja z leaderboard.json) | 262 144 | 6,03 | 7,20 | **6,93** | 4,32 | 3,66 | **6,65** |
| slayer-tokenizer-superbpe-256k | PR #39 — zgłoszenie konkursowe (HF, rewizja z leaderboard.json) | 262 089 | 5,93 | 7,16 | 6,73 | 4,11 | 3,50 | 6,58 |
| Slayer-v10-256k-PP | HF SlayerLab | 262 144 | 5,82 | 7,02 | 6,67 | 4,76 | 4,20 | 6,29 |
| HIP-tokenizer-128k | PR #39 — zgłoszenie konkursowe (HF, rewizja z leaderboard.json) | 131 017 | 5,51 | 6,52 | 6,25 | 3,96 | 3,38 | – |
| HIP-BEAT | PR #39 — zgłoszenie konkursowe (HF, rewizja z leaderboard.json) | 131 072 | 5,42 | 6,41 | 6,11 | 3,66 | 3,04 | 5,66 |
| slayer-tokenizer-superbpe-128k | PR #39 — zgłoszenie konkursowe (HF, rewizja z leaderboard.json) | 131 017 | 5,40 | 6,41 | 6,15 | 3,85 | 3,32 | 6,01 |
| pOnczek-v4-128k | HF SlayerLab | 131 072 | 5,38 | 6,22 | 6,02 | **4,94** | 3,92 | 5,77 |
| Slayer-v10-128k-PP | HF SlayerLab | 131 072 | 5,32 | 6,26 | 6,12 | 4,52 | 3,92 | 5,72 |
| pOnczek-v3-128k | PR #41 | 131 072 | 5,31 | 6,01 | 6,11 | 4,61 | 3,72 | 5,68 |
| Hipek-256k* | PR #39 — stara wersja z zajęć (NFKC) | 256 000 | 5,18 | 5,89 | 5,02 | 3,65 | 3,12 | 5,40 |
| pOnczek-v1-128k | PR #36 | 131 072 | 5,16 | 6,01 | 6,10 | 4,54 | 3,63 | 5,51 |
| Slayer-v9.1-128k | HF SlayerLab | 131 072 | 5,13 | 6,06 | 6,08 | 4,52 | 3,93 | 5,62 |
| Hipek-200k* | PR #39 — stara wersja z zajęć (NFKC) | 200 000 | 5,09 | 5,77 | 4,98 | 3,56 | 3,04 | 5,33 |
| Slayer-v11.1-128k-PP | HF SlayerLab | 131 072 | 5,01 | 5,86 | 5,82 | 4,74 | **4,31** | 5,07 |
| GregA-v6.0c-128k | PR #42 | 131 072 | 4,98 | 5,74 | 5,79 | 4,46 | 3,86 | 5,14 |
| pOnczek-v1-96k | PR #36 | 98 304 | 4,93 | 5,69 | 5,83 | 4,42 | 3,56 | 5,29 |
| Slayer-v11.1-128k-BPE | HF SlayerLab | 131 072 | 4,92 | 5,76 | 5,74 | 4,67 | 4,24 | 5,03 |
| Hipek-128k* | PR #39 — stara wersja z zajęć (NFKC) | 128 000 | 4,88 | 5,52 | 4,90 | 3,43 | 2,87 | 5,19 |
| Slayer-v11.1-96k-PP | HF SlayerLab | 98 304 | 4,81 | 5,57 | 5,61 | 4,63 | 4,22 | 4,91 |
| Aciciapla-v0.2-128k | PR #43 | 131 072 | 4,81 | 6,04 | 5,74 | 4,29 | 3,48 | 5,06 |
| Slayer-v11.1-96k-BPE | HF SlayerLab | 98 304 | 4,72 | 5,47 | 5,53 | 4,55 | 4,15 | 4,87 |
| Aciciapla-v0.2-128k-ns | PR #43 | 131 072 | 4,34 | 5,37 | 4,72 | 3,71 | 3,22 | 4,63 |

| tokenizer | model | normalizacja | tokeny specjalne | round-trip dokładny | round-trip po NFC | bajty zgubione/zmienione | tokeny-bajty | cyfr na token | kara NFD | tokeny PL/EN (FLORES) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| HIP-tokenizer | Unigram/PathPiece | brak | 0 | 100,0% | 100,0% | 0,00% | 0,35% | 2,42 | +88,3% | 1,063 |
| HIP-BEAT-256k | Unigram/PathPiece | brak | 0 | 100,0% | 100,0% | 0,00% | 0,36% | 2,36 | +99,6% | 1,090 |
| slayer-tokenizer-superbpe-256k | BPE | brak | 0 | 100,0% | 100,0% | 0,00% | 0,35% | 2,32 | +87,9% | 1,063 |
| Slayer-v10-256k-PP | Unigram/PathPiece | brak | 256 | 100,0% | 100,0% | 0,00% | 0,07% | 2,39 | +73,8% | 1,075 |
| HIP-tokenizer-128k | Unigram/PathPiece | brak | 0 | 100,0% | 100,0% | 0,00% | 0,57% | 2,61 | +90,4% | 1,085 |
| HIP-BEAT | Unigram/PathPiece | brak | 0 | 100,0% | 100,0% | 0,00% | 0,72% | 2,42 | +75,2% | 1,078 |
| slayer-tokenizer-superbpe-128k | BPE | brak | 0 | 100,0% | 100,0% | 0,00% | 0,56% | 2,32 | +89,5% | 1,087 |
| pOnczek-v4-128k | BPE | brak | 256 | 100,0% | 100,0% | 0,00% | 0,23% | 2,31 | +8,5% | 1,097 |
| Slayer-v10-128k-PP | Unigram/PathPiece | brak | 256 | 100,0% | 100,0% | 0,00% | 0,16% | 2,33 | +75,5% | 1,107 |
| pOnczek-v3-128k | BPE | brak | 256 | 100,0% | 100,0% | 0,00% | 0,21% | 2,31 | +9,4% | 1,151 |
| Hipek-256k | BPE | NFKC | 1 | 80,1% | 80,1% | 1,51% | 0,32% | 2,60 | +0,0% | 0,965 |
| pOnczek-v1-128k | BPE | brak | 256 | 100,0% | 100,0% | 0,00% | 0,19% | 2,31 | +9,3% | 1,148 |
| Slayer-v9.1-128k | BPE | brak | 256 | 100,0% | 100,0% | 0,00% | 0,15% | 2,60 | +8,1% | 1,136 |
| Hipek-200k | BPE | NFKC | 1 | 80,1% | 80,1% | 1,51% | 0,44% | 2,60 | +0,0% | 0,977 |
| Slayer-v11.1-128k-PP | Unigram/PathPiece | brak | 256 | 100,0% | 100,0% | 0,00% | 0,24% | 2,36 | +24,0% | 1,123 |
| GregA-v6.0c-128k | BPE | brak | 256 | 100,0% | 100,0% | 0,00% | 0,22% | 2,60 | +57,2% | 1,141 |
| pOnczek-v1-96k | BPE | brak | 256 | 100,0% | 100,0% | 0,00% | 0,23% | 2,30 | +9,4% | 1,160 |
| Slayer-v11.1-128k-BPE | BPE | brak | 256 | 100,0% | 100,0% | 0,00% | 0,23% | 2,36 | +25,4% | 1,128 |
| Hipek-128k | BPE | NFKC | 1 | 80,1% | 80,1% | 1,51% | 0,59% | 2,56 | +0,0% | 1,004 |
| Slayer-v11.1-96k-PP | Unigram/PathPiece | brak | 256 | 100,0% | 100,0% | 0,00% | 0,31% | 2,33 | +23,9% | 1,139 |
| Aciciapla-v0.2-128k | BPE | brak | 256 | 100,0% | 100,0% | 0,00% | 0,16% | 1,00 | +8,1% | 1,075 |
| Slayer-v11.1-96k-BPE | BPE | brak | 256 | 100,0% | 100,0% | 0,00% | 0,30% | 2,33 | +25,4% | 1,144 |
| Aciciapla-v0.2-128k-ns | BPE | brak | 256 | 100,0% | 100,0% | 0,00% | 0,10% | 1,00 | +22,7% | 0,995 |

### Cyfry

Jak tokenizer dzieli liczby (`¦` = granica tokenu, `␣` = spacja).

| tokenizer | 2024 | 1234567 | 1234567890 | 1 234 567,89 zł | 2024-01-19 | rok 1900–2099 (tokeny) | losowe liczby: 4 / 7 / 10 / 12 cyfr (śr. tokenów) |
|---|---|---|---|---|---|---|---|
| pOnczek-v1-64k | `2024` | `12345¦67` | `1234567890` | `1¦␣¦234¦␣¦567¦,¦89¦␣zł` | `2024¦-01¦-19` | 1–2 | 1,98 / 2,99 / 4,28 / 5,14 |
| pOnczek-v1-96k | `2024` | `1234567` | `1234567890` | `1¦␣¦234¦␣¦567¦,¦89¦␣zł` | `2024¦-01¦-19` | 1–2 | 1,98 / 2,99 / 4,27 / 5,14 |
| pOnczek-v1-128k | `2024` | `1234567` | `1234567890` | `1¦␣¦234¦␣¦567¦,¦89¦␣zł` | `2024¦-01¦-19` | 1–2 | 1,98 / 2,99 / 4,27 / 5,14 |
| pOnczek-v2-64k | `2024` | `12345¦67` | `1234567890` | `1¦␣¦234¦␣¦567¦,¦89¦␣zł` | `2024¦-01¦-19` | 1–2 | 1,99 / 3,00 / 4,28 / 5,12 |
| pOnczek-v3-32k | `2¦024` | `12345¦67` | `123456¦7890` | `1¦␣¦234¦␣¦567¦,¦89¦␣zł` | `2¦024¦-01¦-19` | 1–2 | 2,00 / 3,12 / 4,40 / 5,32 |
| pOnczek-v3-64k | `2024` | `12345¦67` | `1234567890` | `1¦␣¦234¦␣¦567¦,¦89¦␣zł` | `2024¦-01¦-19` | 1–2 | 1,98 / 2,99 / 4,26 / 5,12 |
| pOnczek-v3-128k | `2024` | `1234567` | `1234567890` | `1¦␣¦234¦␣¦567¦,¦89¦␣zł` | `2024¦-01¦-19` | 1–2 | 1,98 / 2,99 / 4,24 / 5,11 |
| Slayer-v9-64k-Arek | `2¦024` | `1¦234¦567` | `1¦234¦567¦890` | `1¦␣¦234¦␣¦567¦,¦89¦␣zł` | `2¦024¦-¦01¦-¦19` | 2 | 2,00 / 3,00 / 4,00 / 4,00 |
| Kuba-tok64k | `2¦0¦2¦4` | `1¦2¦3¦4¦5¦6¦7` | `1¦2¦3¦4¦5¦6¦7¦8¦9¦0` | `1¦␣¦2¦3¦4¦␣¦5¦6¦7¦,¦8¦9¦␣zł` | `2¦0¦2¦4¦-¦0¦1¦-¦1¦9` | 4 | 4,00 / 7,00 / 10,00 / 12,00 |
| Hipek-128k | `202¦4` | `123¦456¦7` | `123¦456¦789¦0` | `1¦␣¦234¦␣¦567¦,¦89¦␣zł` | `202¦4¦-¦01¦-¦19` | 2 | 2,01 / 3,04 / 4,06 / 4,11 |
| Hipek-200k | `202¦4` | `123¦456¦7` | `123¦456¦789¦0` | `1¦␣¦234¦␣¦567¦,¦89¦␣zł` | `202¦4¦-¦01¦-¦19` | 2 | 2,00 / 3,00 / 4,00 / 4,00 |
| Hipek-256k | `202¦4` | `123¦456¦7` | `123¦456¦789¦0` | `1¦␣¦234¦␣¦567¦,¦89¦␣zł` | `202¦4¦-¦01¦-¦19` | 2 | 2,00 / 3,00 / 4,00 / 4,00 |
| GregA-v6.0c-64k | `2¦024` | `1¦234¦567` | `1¦234¦567¦890` | `1¦␣¦234¦␣¦567¦,¦89¦␣zł` | `2¦024¦-¦01¦-¦19` | 2 | 2,00 / 3,00 / 4,00 / 4,00 |
| GregA-v6.0c-128k | `2¦024` | `1¦234¦567` | `1¦234¦567¦890` | `1¦␣¦234¦␣¦567¦,¦89¦␣zł` | `2¦024¦-¦01¦-¦19` | 2 | 2,00 / 3,00 / 4,00 / 4,00 |
| Aciciapla-v0.2-64k | `2¦0¦2¦4` | `1¦2¦3¦4¦5¦6¦7` | `1¦2¦3¦4¦5¦6¦7¦8¦9¦0` | `1¦␣¦2¦3¦4¦␣¦5¦6¦7¦,¦8¦9¦␣zł` | `2¦0¦2¦4¦-¦0¦1¦-¦1¦9` | 4 | 4,00 / 7,00 / 10,00 / 12,00 |
| Aciciapla-v0.2-64k-ns | `2¦0¦2¦4` | `1¦2¦3¦4¦5¦6¦7` | `1¦2¦3¦4¦5¦6¦7¦8¦9¦0` | `1¦␣¦2¦3¦4¦␣¦5¦6¦7¦,¦8¦9¦␣zł` | `2¦0¦2¦4¦-¦0¦1¦-¦1¦9` | 4 | 4,00 / 7,00 / 10,00 / 12,00 |
| Aciciapla-v0.2-128k | `2¦0¦2¦4` | `1¦2¦3¦4¦5¦6¦7` | `1¦2¦3¦4¦5¦6¦7¦8¦9¦0` | `1¦␣¦2¦3¦4¦␣¦5¦6¦7¦,¦8¦9¦␣zł` | `2¦0¦2¦4¦-¦0¦1¦-¦1¦9` | 4 | 4,00 / 7,00 / 10,00 / 12,00 |
| Aciciapla-v0.2-128k-ns | `2¦0¦2¦4` | `1¦2¦3¦4¦5¦6¦7` | `1¦2¦3¦4¦5¦6¦7¦8¦9¦0` | `1¦␣¦2¦3¦4¦␣¦5¦6¦7¦,¦8¦9¦␣zł` | `2¦0¦2¦4¦-¦0¦1¦-¦1¦9` | 4 | 4,00 / 7,00 / 10,00 / 12,00 |
| Ania-tokv2-F0-cl | `2¦024` | `1¦234¦567` | `1¦234¦567¦890` | `1¦␣¦234¦␣¦567¦,¦89¦␣zł` | `2¦024¦-¦01¦-¦19` | 2 | 2,00 / 3,00 / 4,00 / 4,00 |
| Ania-tokv2-F1-cl | `2¦024` | `1¦234¦567` | `1¦234¦567¦890` | `1¦␣¦234¦␣¦567¦,¦89¦␣zł` | `2¦024¦-¦01¦-¦19` | 2 | 2,00 / 3,00 / 4,00 / 4,00 |
| Ania-tokv2-F2-kur40dr | `2¦024` | `1¦234¦567` | `1¦234¦567¦890` | `1¦␣¦234¦␣¦567¦,¦89¦␣zł` | `2¦024¦-01-¦19` | 2 | 2,00 / 3,00 / 4,00 / 4,00 |
| Ania-tokv2-F3-clT | `2¦024` | `1¦234¦567` | `1¦234¦567¦890` | `1¦␣¦234¦␣¦567¦,¦89¦␣zł` | `2¦024¦-¦01¦-¦19` | 2 | 2,00 / 3,00 / 4,00 / 4,00 |
| Slayer-v9.1-64k | `2¦024` | `1¦234¦567` | `1¦234¦567¦890` | `1¦␣¦234¦␣¦567¦,¦89¦␣zł` | `2¦024¦-01¦-19` | 2 | 2,00 / 3,00 / 4,00 / 4,00 |
| Slayer-v9.1-128k | `2¦024` | `1¦234¦567` | `1¦234¦567¦890` | `1¦␣¦234¦␣¦567¦,¦89¦␣zł` | `2¦024¦-01¦-19` | 2 | 2,00 / 3,00 / 4,00 / 4,00 |
| Slayer-v9.2-64k | `2¦024` | `1¦234¦567` | `1¦234¦567¦890` | `1¦␣¦234¦␣¦567¦,¦89¦␣zł` | `2¦024¦-01¦-19` | 2 | 2,00 / 3,00 / 4,00 / 4,00 |
| Slayer-v10-32k-PP | `2¦024` | `1¦234¦567` | `1¦234¦567¦890` | `1¦␣23¦4¦␣56¦7¦,¦89¦␣zł` | `2¦024¦-01¦-19` | 2–3 | 2,71 / 4,33 / 5,96 / 6,92 |
| Slayer-v10-128k-PP | `2¦024` | `1¦234¦567` | `1¦234¦567¦890` | `1¦␣23¦4¦␣56¦7¦,¦89¦␣zł` | `2¦024¦-01¦-19` | 2 | 2,00 / 3,00 / 4,00 / 4,86 |
| Slayer-v10-256k-PP | `2¦024` | `1¦234¦567` | `1¦234¦567¦890` | `1¦␣¦234¦␣¦567¦,¦89¦␣zł` | `2¦024¦-01-¦19` | 2 | 2,00 / 3,00 / 4,00 / 4,63 |
| Slayer-v11.1-64k-BPE | `2¦024` | `1¦234¦567` | `1¦234¦567¦890` | `1¦␣23¦4¦␣5¦67¦,¦89¦␣zł` | `2¦024¦-¦01¦-¦19` | 2–3 | 2,43 / 3,74 / 5,02 / 5,93 |
| Slayer-v11.1-64k-PP | `2¦024` | `1¦234¦567` | `1¦234¦567¦890` | `1¦␣23¦4¦␣56¦7¦,¦89¦␣zł` | `2¦024¦-¦01¦-¦19` | 2–3 | 2,43 / 3,74 / 5,02 / 5,93 |
| Slayer-v11.1-96k-BPE | `2¦024` | `1¦234¦567` | `1¦234¦567¦890` | `1¦␣23¦4¦␣5¦67¦,¦89¦␣zł` | `2¦024¦-¦01¦-¦19` | 2 | 2,00 / 3,00 / 4,00 / 4,82 |
| Slayer-v11.1-96k-PP | `2¦024` | `1¦234¦567` | `1¦234¦567¦890` | `1¦␣23¦4¦␣56¦7¦,¦89¦␣zł` | `2¦024¦-¦01¦-¦19` | 2 | 2,00 / 3,00 / 4,00 / 4,82 |
| Slayer-v11.1-128k-BPE | `2¦024` | `1¦234¦567` | `1¦234¦567¦890` | `1¦␣234¦␣5¦67¦,¦89¦␣zł` | `2¦024¦-¦01¦-¦19` | 2 | 2,00 / 3,00 / 4,00 / 4,72 |
| Slayer-v11.1-128k-PP | `2¦024` | `1¦234¦567` | `1¦234¦567¦890` | `1¦␣234¦␣56¦7¦,¦89¦␣zł` | `2¦024¦-¦01¦-¦19` | 2 | 2,00 / 3,00 / 4,00 / 4,72 |
| pOnczek-v4-128k | `2024` | `12345¦67` | `1234567890` | `1¦␣¦234¦␣¦567¦,¦89¦␣zł` | `2024¦-01¦-19` | 1–2 | 1,99 / 3,00 / 4,26 / 5,07 |
| TOKENIZATOREX-2.2-16k | `2¦024` | `1¦234¦567` | `1¦234¦567¦890` | `1¦␣234¦␣567¦,¦89¦␣zł` | `2¦024¦-01¦-19` | 2 | 2,00 / 3,00 / 4,00 / 4,00 |
| TOKENIZATOREX-2.2-24k | `2¦024` | `1¦234¦567` | `1¦234¦567¦890` | `1¦␣234¦␣567¦,¦89¦␣zł` | `2¦024¦-01¦-19` | 2 | 2,00 / 3,00 / 4,00 / 4,00 |
| TOKENIZATOREX-2.2-32k | `2¦024` | `1¦234¦567` | `1¦234¦567¦890` | `1¦␣234¦␣567¦,¦89¦␣zł` | `2¦024¦-01¦-19` | 2 | 2,00 / 3,00 / 4,00 / 4,00 |
| slayer-tokenizer-superbpe-32k | `20¦24` | `12¦3¦45¦67` | `12¦3¦45¦6¦78¦90` | `1¦␣23¦4¦␣56¦7¦,¦89¦␣zł` | `20¦24¦-01¦-19` | 1–2 | 2,25 / 3,93 / 5,56 / 6,64 |
| slayer-tokenizer-superbpe-64k | `20¦24` | `123¦45¦67` | `123¦45¦6¦78¦90` | `1¦␣¦234¦␣56¦7¦,¦89¦␣zł` | `20¦24¦-01¦-19` | 1–2 | 2,07 / 3,41 / 4,72 / 5,66 |
| slayer-tokenizer-superbpe-128k | `2¦024` | `123¦45¦67` | `123¦45¦67¦890` | `1␣¦234¦␣¦567¦,¦89¦␣zł` | `2¦024¦-01¦-19` | 1–2 | 1,98 / 3,00 / 4,25 / 5,06 |
| slayer-tokenizer-superbpe-256k | `2¦024` | `123¦45¦67` | `123¦45¦67¦890` | `1␣¦234¦␣¦567¦,¦89¦␣zł` | `2¦024¦-01¦-19` | 1–2 | 1,97 / 2,99 / 4,23 / 5,05 |
| HIP-tokenizer | `2¦024` | `1¦234¦567` | `1¦234¦567¦890` | `1␣¦234¦␣5¦67,¦89¦␣zł` | `2¦024¦-01¦-19` | 1–2 | 1,97 / 2,98 / 3,95 / 4,33 |
| HIP-tokenizer-128k | `2¦024` | `1¦234¦567` | `1¦234¦567¦890` | `1␣¦234¦␣56¦7,¦89¦␣zł` | `2¦024¦-01¦-19` | 1–2 | 1,98 / 2,99 / 3,96 / 4,00 |
| HIP-BEAT | `2¦024` | `1¦234¦567` | `1¦234¦567¦890` | `1␣¦234¦␣5¦67,¦89¦␣zł` | `2¦024¦-01¦-19` | 1–2 | 1,97 / 2,98 / 3,96 / 4,33 |
| HIP-BEAT-256k | `2¦024` | `1¦234¦567` | `1¦234¦567¦890` | `1¦␣234¦␣5¦67,¦89¦␣zł` | `2¦024¦-01¦-19` | 1–2 | 1,98 / 2,98 / 3,95 / 4,40 |

Trzy style: (1) stałe grupy po trzy cyfry od prawej (Slayer v9.x, Arek v9, GregA v6.0c, Ania tokv2, TOKENIZATOREX), rok zawsze 2 tokeny;
(2) każda cyfra osobno (Kuba, Aciciapla), rok zawsze 4 tokeny; (3) bez reguły dla cyfr, podział wynika ze statystyki BPE (pOnczek i zgłoszenia HF PiotrSty):
częste liczby jak `2024` to jeden token, ale rzadkie rozpadają się nieregularnie (`1234567` → `12345¦67`).
Hipek grupuje po trzy od lewej (`202¦4`). Kwota `1 234 567,89 zł` to 6 tokenów w TOKENIZATOREX (spacja sklejona z grupą cyfr), 7–8 w oficjalnych Slayer
i 8 lub więcej u kandydatów z PR, bo spacja między grupami jest osobnym tokenem.

## Korekta po uwagach autorów

- **Hipek (PiotrS, PR #39):** najpierw zmierzono starą wersję z katalogu `PiotrS/Hipek` (NFKC, w tabelach wyżej: „stara wersja z zajęć”):
  round-trip 80,1% na zestawie głównym, 1,51% bajtów zgubionych/zmienionych i kara NFD +0,0%.
  Teraz obok niej są zgłoszenia konkursowe HF PiotrSty (8 plików, rewizje z leaderboard.json): wszystkie mają token nowej linii `Ċ`,
  round-trip 100,0% na zestawie głównym i 0,00% bajtów zgubionych/zmienionych, ale bez normalizatora, więc kara NFD to
  +65,7%…+99,6% zamiast 0,0% starej wersji. Po polsku (PL dynaword) nowe 128k mają 5,40–5,51
  wobec starego Hipek-128k 4,88; nowe 256k 5,93–6,05 wobec 5,18.
  Dla `HIP-tokenizer` i `HIP-tokenizer-128k` kolumna BZP ma kreskę (błąd kodowania 7 dokumentów BZP; szczegóły w `RAPORT_HF_HIPEK.md`).
- **GregA v6.0c (PR #42):** to analiza „co by było”, nie wynik pliku autora. Plik autora bez normalizatora ma karę NFD
  +56,4% (64k) i +57,2% (128k); kopia tego pliku z dodanym normalizatorem NFC
  (tylko w pamięci, plik autora bez zmian) ma karę NFD +0,0% / +0,0%
  przy tym samym rozmiarze słownika. Na tekstach już w NFC liczby tokenów się nie zmieniają. Szczegóły: `RAPORT_HF_HIPEK.md`.

## Mocne strony każdego autora

Kolejność według numerów PR. Porównania zawsze w obrębie grupy słownika.

**pOnczek (Aleksander O; PR #36, #40, #41).**
- `pOnczek-v3-128k` to najlepszy kandydat z PR (bez zgłoszeń HF) w grupie 96k+: PL 5,31, EN 6,11, BZP 5,68.
- `pOnczek-v3-64k`: trzeci po polsku w połączonej grupie 64k (4,74; za Anią F3 i HF superbpe-64k), trzeci na BZP (5,04) i najlepszy z kandydatów PR w Pythonie (4,32).
- `pOnczek-v3-32k`: najlepszy Python w grupie do 32k (3,97) przy dobrym angielskim (4,83).
- Widać postęp między wersjami 64k: PL 4,59 (v1) → 4,55 (v2) → 4,74 (v3), Python 4,26 → 4,29 → 4,32.
- Wszystkie wersje: round-trip 100%, niska kara NFD (ok. +9–10%).
- Do sprawdzenia przez autora: opis PR #41 mówi o grupach po 3 cyfry od prawej, a w plikach `tokenizer.json` pre-tokenizer nie ma reguły dla cyfr
  (`1234567` → `12345¦67`, `1234567890` → jeden token; losowa liczba 12-cyfrowa to średnio 5,1 tokenu zamiast 4). To samo zauważyliśmy w PR #45 dla v4. Możliwe, że reguła jest w innym miejscu, którego nie widzimy.

**Slayer v9-64k (Arek; PR #37).**
- Bardzo przewidywalny podział: cyfry zawsze po trzy od prawej, rok zawsze 2 tokeny, round-trip 100%, kara NFD tylko +8,9%.
- Wyraźnie lepszy od poprzednika v8 na tych samych tekstach: PL 4,39 → 4,50, PL FLORES 4,96 → 5,22, EN 5,18 → 5,43. To potwierdza kierunek z opisu PR.
  W kodzie różnica jest mała (Python 4,10 → 4,12), a w C v8 ma na naszej próbce więcej (3,64 wobec 3,51).
- Kompresja w środku grupy 64k (PL 4,50); nowsze oficjalne v9.1 i v9.2 są o 1,5–3% wyżej.

**Kuba tok64k (PR #38).**
- Trzeci wynik w połączonej grupie 64k na polskim FLORES (5,44), za zgłoszeniem HF `slayer-tokenizer-superbpe-64k` (5,61) i `Ania-tokv2-F3-clT`. Nasza liczba jest bliska tej z README autora (5,47 na FLORES dev).
- Jeden z najrówniejszych PL/EN: 1,101 tokenu polskiego na angielski.
- Cyfry zawsze pojedynczo. To świadomy wybór (arytmetyka, oszczędność słownika), który kosztuje na tekstach z wieloma liczbami: BZP 4,79.
- Round-trip 100%.
- Do sprawdzenia przez autora: drugi najwyższy w połączonej grupie 64k odsetek tokenów-bajtów (0,76%; najwyższe ma HF superbpe-64k, 0,88%), czyli znaki spoza słownika (obce alfabety) rozbijane na bajty.
  Przy polskim, angielskim i kodzie nie ma to znaczenia.

**Hipek — stara wersja z katalogu `PiotrS/Hipek` (PiotrS; PR #39, NFKC).**
- Kara NFD 0% potwierdzona: normalizacja NFKC sprawia, że tekst w NFD kosztuje tyle samo tokenów.
- Bardzo równy PL/EN: 0,965–1,004 tokenu polskiego na angielski (zdania FLORES nie mają nowych linii, więc ten wynik jest czysty).
- Proste, czytelne grupowanie cyfr (do trzech, od lewej), rok zawsze 2 tokeny.
- Do poprawy: w słowniku nie ma tokenu nowej linii, więc biblioteka `tokenizers` po cichu ją pomija. Round-trip 80,1% na zestawie głównym
  i 0/800 na BZP, ginie 1,51% bajtów. W kodzie (gdzie nowe linie są wszędzie) wynik nie nadaje się do porównań, a kompresja ogólnie jest
  lekko zawyżona. README autora sam podaje round-trip 84% / 90%, więc to zgodne. NFKC dodatkowo zmienia znaki typu `²` → `2`, `…` → `...`.
  Prawdopodobnie wystarczy dodać pełny alfabet bajtów przy treningu.
- Twierdzeń „PL BPB #1, EN BPB #1" nie sprawdzaliśmy, bo dotyczą sondy modelowej, a nie kompresji. W samej kompresji, na zdaniach FLORES (bez nowych linii, więc bez zawyżenia),
  Hipek-128k ma 5,52 po polsku i 4,90 po angielsku; pozostałe tokenizery 128k z pierwotnego zestawu mają 5,37–6,26 i 4,72–6,12.

**GregA v6.0c (PR #42).**
- Najlepszy kod C wśród kandydatów PR w obu grupach: 3,60 (64k) i 3,86 (128k); Python 4,21 / 4,46.
- Cyfry konsekwentnie po trzy od prawej, rok zawsze 2 tokeny, round-trip 100%.
- Wobec własnego v5.2 (folder `main`) widać świadomą zamianę: kod w górę (Python 4,04 → 4,21, C 3,32 → 3,60), polski w dół (PL 4,63 → 4,43).
- Słabsza strona: kara NFD +56,4%.

**Aciciapla v0.2 (dariosl; PR #43).**
- Wersje z superwordami: wysoki polski FLORES (5,34 w 64k, 6,04 w 128k) i najniższa w grupie 64k kara NFD wśród tokenizerów bez normalizacji (+8,5%).
- Wersje `-ns`: najrówniejszy PL/EN w grupie 64k (1,033) i najmniej tokenów-bajtów (0,19%). Kompresja niższa niż w wersjach z superwordami
  (4,06 wobec 4,39), dokładnie tak, jak autor sam opisuje.
- Wszystkie cztery: round-trip 100% (potwierdza „lossless" z README). Cyfry pojedynczo.
- Na tekstach z wieloma liczbami (prawo, BZP) pojedyncze cyfry kosztują: PL dynaword 4,39 przy FLORES 5,34.

**Ania tokv2 (PR #44).**
- `F3-clT` ma najwyższą polską kompresję na dynaword w całej połączonej grupie 64k: 4,82 (na FLORES 5,57, za HF superbpe-64k 5,61). Wobec jej własnej kontroli `F0-cl` (zwykłe BPE, te same dane i regex) to +4,9% po polsku
  i +4,9% po angielsku przy prawie tym samym kodzie. Przycinanie z liczeniem użyć na korpusie z większym udziałem polskiego pomaga więc kompresji w obu językach.
- `F1-cl` i `F2-kur40dr` mają najwyższą angielską kompresję w grupie 64k (6,14 i 6,17), wyższą niż większość tokenizerów 128k.
  Ceną jest polski (4,19); stosunek tokenów PL/EN 1,50.
- Bardzo cenna jest sama konstrukcja eksperymentu: kontrola `F0` i warianty różniące się jednym elementem pozwalają zobaczyć, co skąd się bierze.
- Słabsza strona: wysoka kara NFD, od +59,4% do +77,1%.
- Autorka pisze, że w kodzie model wypada lepiej niż z v9.2; my mierzymy tylko kompresję i na naszej próbce kodu tokv2 (4,09–4,20 Python) nie jest powyżej v9.2 (4,27). To nie przeczy jej wynikowi, bo to inna miara.

**Oficjalne Slayer i pOnczek v4 (punkt odniesienia).**
- `Slayer-v9.2-64k`: najlepszy na BZP w grupie 64k wśród plików z pierwotnego zestawu (5,08; po włączeniu zgłoszeń HF wyżej jest `slayer-tokenizer-superbpe-64k` 5,30), kara NFD 0% (NFC), round-trip po NFC 100%.
- `Slayer-v11.1` (BPE i PathPiece): najlepszy kod C w obu grupach i najlepszy Python w grupie 64k (Python 4,45, C 4,06); po polsku niżej niż v9.x.
- `Slayer-v10-256k`: najwyższa kompresja wśród oficjalnych, przy największym słowniku; w połączonych tabelach po polsku wyżej są zgłoszenia HF `HIP-tokenizer` (6,05) i `HIP-BEAT-256k` (6,03). `pOnczek-v4-128k`: najlepszy Python wśród słowników 128k (4,94), a po polsku (5,38) wyżej są m.in. zgłoszenia HF 128k.

## Nasz TOKENIZATOREX 2.2.1 na tym tle

- Słownik 16k–32k jest celowo mały (model ok. 150M do polskich ogłoszeń). Porównanie ma sens tylko w grupie do 32k.
- W grupie do 32k po polsku jest pierwszy: 4,58 dynaword, 5,35 FLORES, 5,00 BZP. Wersja 24k (4,37) też jest przed tokenizerami mieszanymi 32k,
  wersja 16k (4,01) jest za nimi.
- Po polsku wersja 32k jest na poziomie tokenizerów 64k (v9.1: 4,57 / 5,25), ale poniżej najlepszych 64k (4,82, 4,74) i wyraźnie poniżej najlepszych w grupie 96k+ (6,05).
  **Nie wygrywa z tokenizerami 128k i nie udajemy, że wygrywa.**
- Po angielsku (2,71) i w kodzie (1,77 Python, 1,61 C) przegrywa mniej więcej dwukrotnie z każdym tokenizerem mieszanym, także z tymi o tym samym rozmiarze
  (`pOnczek-v3-32k`: 4,83 / 3,97). Słownik był uczony tylko na polskim.
- Round-trip 96,6% na zestawie głównym i 711/800 na BZP: zamienia twarde spacje i inne spacje Unicode na zwykłą spację oraz normalizuje NFC.
  Każdy kandydat poza starym Hipkiem ma tu 100%. To nasza znana wada, opisana w karcie modelu.
- Ma jeden token specjalny (większość kandydatów 256) i najwyższy w tabeli do 32k odsetek tokenów-bajtów (0,98%): obce alfabety rozbija na bajty.
- BZP jest naszą dziedziną i tokenizer był pod nią strojony (słownik uczony na HPLT, nie na BZP). Mimo to oficjalny v9.2-64k ma na BZP więcej (5,08).

## Inne foldery autorów w `main`

Starsze i warsztatowe tokenizery, zmierzone tą samą procedurą. Wiele z nich to prace z pierwszych tygodni (mały słownik, jeden korpus),
więc niskie liczby nie są zarzutem. Kilka rzeczy wartych zauważenia:

- `Ania/tok64k` (64k–200k): najniższa kara NFD w rodzinie (ok. +7–9%), wersja 200k ma PL FLORES 6,50.
- `GregA v5.2`: po polsku wyżej niż v6.0c (64k: 4,63), w kodzie niżej.
- `ppuzio dynaword-*`: bardzo dobry polski (4,72 przy 64k, 4,96 przy 128k); uwaga, były uczone na polish-dynaword,
  z którego pochodzi też część naszych tekstów, więc kolumna „PL dynaword" może im sprzyjać. FLORES (5,33 / 5,76) jest od tego wolny.
- `KasiaMP tokenizer32k`: PL 4,25 i Python 2,56, czyli lepszy kod niż w pozostałych polskich tokenizerach z `main` tej wielkości.
- `Janek` (8k): jedyny mały tokenizer z normalizacją NFC, kara NFD 0%.
- `dawidm/PollockBPE`: po angielsku 4,17, po polsku 1,96: w tym pliku polskie litery idą znak po znaku. Możliwe, że tokenizer wymaga
  przetwarzania po stronie autora, którego nie uruchamialiśmy; wynik polski traktujemy jako orientacyjny.

### Do 32k (foldery `main`)

| tokenizer | skąd | słownik | PL dynaword (9) | PL FLORES | EN FLORES | kod Python | kod C | BZP |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| ppuzio/tokenizers/dynaword-32k-220mb | main | 32 000 | **4,37** | 4,82 | 2,68 | 2,53 | 2,29 | 4,44 |
| ppuzio/tokenizers/dynaword-32k | main | 32 000 | 4,31 | 4,70 | 2,63 | 2,53 | 2,27 | 4,18 |
| KasiaMP/wyniki/tokenizer32k | main | 32 768 | 4,25 | **4,83** | 3,01 | 2,56 | 2,28 | **4,61** |
| dawidm/vocabs/wikinews_16000 | main | 16 000 | 3,96 | 4,17 | 2,36 | 2,24 | 2,04 | 3,91 |
| ppuzio/tokenizers/dynaword-14k-220mb | main | 14 000 | 3,89 | 4,19 | 2,44 | 2,19 | 2,04 | 4,02 |
| ppuzio/tokenizers/dynaword-14k | main | 14 000 | 3,88 | 4,11 | 2,36 | 2,28 | 2,08 | 3,77 |
| dawidm/vocabs/wikinews-pretok_16000 | main | 16 000 | 3,83 | 4,28 | 2,49 | 2,20 | 1,96 | 3,83 |
| ppuzio/tokenizers/dynaword-10k | main | 10 000 | 3,69 | 3,87 | 2,28 | 2,17 | 1,95 | 3,59 |
| Kuba | main | 14 000 | 3,54 | 4,12 | 2,50 | 1,62 | 1,46 | 3,43 |
| Janek | main | 8 192 | 3,35 | 3,79 | 2,38 | 1,97 | 1,80 | 3,43 |
| dawidm/vocabs/wikinews_5000 | main | 5 000 | 3,16 | 3,30 | 2,05 | 1,97 | 1,81 | 3,12 |
| dawidm/vocabs/syzyfowe-prace_16000 | main | 16 000 | 2,93 | 3,35 | 1,85 | 1,85 | 1,74 | 2,77 |
| dawidm/vocabs/syzyfowe-prace-pretok_5000 | main | 5 000 | 2,62 | 3,00 | 1,76 | 1,63 | 1,55 | 2,58 |
| dawidm/vocabs/syzyfowe-prace_5000 | main | 5 000 | 2,61 | 2,95 | 1,75 | 1,71 | 1,64 | 2,50 |
| dawidm/vocabs/dynaword-100-novels-pretok_1500 | main | 1 500 | 2,28 | 2,53 | 1,63 | 1,38 | 1,30 | 2,22 |
| dawidm/PollockBPE | main | 12 288 | 1,96 | 2,00 | **4,17** | **3,50** | **2,86** | 1,92 |
| Konrad | main | 456 | 1,65 | 1,73 | 1,29 | 1,20 | 1,16 | 1,66 |

### 64k (foldery `main`)

| tokenizer | skąd | słownik | PL dynaword (9) | PL FLORES | EN FLORES | kod Python | kod C | BZP |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| ppuzio/tokenizers/dynaword-64k-220mb | main | 64 000 | **4,72** | 5,33 | 3,01 | 2,78 | 2,51 | 4,78 |
| GregA/published/v5.2/GregA-v5.2-64k | main | 65 536 | 4,63 | 5,29 | **5,36** | 4,04 | 3,32 | **4,83** |
| Ania/tok64k | main | 65 536 | 4,45 | **5,33** | 5,21 | 4,02 | 3,44 | 4,71 |
| Arek/Slayer/slayer-v8-64k | main | 65 536 | 4,39 | 4,96 | 5,18 | **4,10** | **3,64** | 4,72 |

### 96k i więcej (foldery `main`)

| tokenizer | skąd | słownik | PL dynaword (9) | PL FLORES | EN FLORES | kod Python | kod C | BZP |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Ania/tok64k/tokenizer-200k | main | 200 704 | **5,21** | **6,50** | **6,07** | **4,37** | **3,73** | **5,44** |
| GregA/published/v5.2/GregA-v5.2-128k | main | 131 072 | 5,20 | 6,09 | 5,98 | 4,30 | 3,48 | 5,36 |
| Ania/tok64k/tokenizer-160k | main | 163 840 | 5,08 | 6,30 | 5,94 | 4,32 | 3,69 | 5,31 |
| ppuzio/tokenizers/dynaword-128k-g220mb-l50mb | main | 128 000 | 4,96 | 5,76 | 3,40 | 3,12 | 2,76 | 4,86 |
| Ania/tok64k/tokenizer-128k | main | 131 072 | 4,94 | 6,07 | 5,78 | 4,25 | 3,61 | 5,16 |
| ppuzio/tokenizers/dynaword-128k-g500mb-l50mb | main | 128 000 | 4,94 | 5,77 | 3,35 | 3,07 | 2,74 | 4,82 |
| ppuzio/tokenizers/dynaword-128k-gfull-l50mb | main | 128 000 | 4,89 | 5,76 | 3,28 | 2,94 | 2,60 | 4,77 |

Cechy techniczne tych tokenizerów (round-trip, cyfry, NFD) są w `tabele.md` i `wyniki.json`. Wszystkie mają round-trip 100% na zestawie głównym.

### Niezmierzone

| plik (main) | autor | powód |
|---|---|---|
| `Arek/32000/slayer-v1.json` | Arek | nie zmierzono: wymaga własnego kodu (plik nie jest w formacie biblioteki tokenizers: expected `,` or `}` at line 2 column 8) |
| `Arek/32000/slayer-v2.json` | Arek | nie zmierzono: wymaga własnego kodu (plik nie jest w formacie biblioteki tokenizers: expected `,` or `}` at line 2 column 8) |
| `Arek/64000/slayer-v1.json` | Arek | nie zmierzono: wymaga własnego kodu (plik nie jest w formacie biblioteki tokenizers: expected `,` or `}` at line 2 column 8) |
| `Arek/64000/slayer-v2.json` | Arek | nie zmierzono: wymaga własnego kodu (plik nie jest w formacie biblioteki tokenizers: expected `,` or `}` at line 2 column 8) |
| `Arek/115200/slayer-v2.json` | Arek | nie zmierzono: wymaga własnego kodu (plik nie jest w formacie biblioteki tokenizers: expected `,` or `}` at line 2 column 8) |
| `Arek/128000/slayer-v2.json` | Arek | nie zmierzono: wymaga własnego kodu (plik nie jest w formacie biblioteki tokenizers: expected `,` or `}` at line 2 column 8) |
| `Arek/256000/slayer-v2.json` | Arek | nie zmierzono: wymaga własnego kodu (plik nie jest w formacie biblioteki tokenizers: expected `,` or `}` at line 2 column 8) |
| `Arek/512000/slayer-v2.json` | Arek | nie zmierzono: wymaga własnego kodu (plik nie jest w formacie biblioteki tokenizers: expected `,` or `}` at line 2 column 8) |
| `Arek/15000/lektury-fast.json` | Arek | nie zmierzono: wymaga własnego kodu (plik nie jest w formacie biblioteki tokenizers: expected `,` or `}` at line 2 column 8) |
| `Arek/8192/lektury-fast.json` | Arek | nie zmierzono: wymaga własnego kodu (plik nie jest w formacie biblioteki tokenizers: expected `,` or `}` at line 2 column 8) |
| `Arek/4096/lektury-fast.json` | Arek | nie zmierzono: wymaga własnego kodu (plik nie jest w formacie biblioteki tokenizers: expected `,` or `}` at line 2 column 8) |
| `Arek/2048/lektury-fast.json` | Arek | nie zmierzono: wymaga własnego kodu (plik nie jest w formacie biblioteki tokenizers: expected `,` or `}` at line 2 column 8) |
| `Arek/2048/lektury-naive.json` | Arek | nie zmierzono: wymaga własnego kodu (plik nie jest w formacie biblioteki tokenizers: expected `,` or `}` at line 2 column 8) |
| `Arek/1024/lektury-fast.json` | Arek | nie zmierzono: wymaga własnego kodu (plik nie jest w formacie biblioteki tokenizers: expected `,` or `}` at line 2 column 8) |
| `Arek/1024/lektury-naive.json` | Arek | nie zmierzono: wymaga własnego kodu (plik nie jest w formacie biblioteki tokenizers: expected `,` or `}` at line 2 column 8) |
| `Arek/512/lektury-fast.json` | Arek | nie zmierzono: wymaga własnego kodu (plik nie jest w formacie biblioteki tokenizers: expected `,` or `}` at line 2 column 8) |
| `Arek/512/lektury-naive.json` | Arek | nie zmierzono: wymaga własnego kodu (plik nie jest w formacie biblioteki tokenizers: expected `,` or `}` at line 2 column 8) |
| `Jakub K./tokenizer_merges.json` | Jakub K. | nie zmierzono: wymaga własnego kodu (plik nie jest w formacie biblioteki tokenizers: expected `,` or `}` at line 1 column 10) |
| `KasiaMP/wyniki/tokenizer z boilerplate.json` | KasiaMP | nie zmierzono: wymaga własnego kodu (plik nie jest w formacie biblioteki tokenizers: expected `,` or `}` at line 2 column 12) |
| `maciej/tokenizers/hplt-pl-8k-pl.json` | maciej | nie zmierzono: wymaga własnego kodu (plik nie jest w formacie biblioteki tokenizers: expected `,` or `}` at line 2 column 10) |
| `maciej/tokenizers/hplt-pl-16k-pl.json` | maciej | nie zmierzono: wymaga własnego kodu (plik nie jest w formacie biblioteki tokenizers: expected `,` or `}` at line 2 column 10) |
| `maciej/tokenizers/hplt-pl-32k-gpt2.json` | maciej | nie zmierzono: wymaga własnego kodu (plik nie jest w formacie biblioteki tokenizers: expected `,` or `}` at line 2 column 10) |
| `maciej/tokenizers/hplt-pl-32k-pl.json` | maciej | nie zmierzono: wymaga własnego kodu (plik nie jest w formacie biblioteki tokenizers: expected `,` or `}` at line 2 column 10) |
| `maciej/tokenizers/hplt-pl-64k-pl.json` | maciej | nie zmierzono: wymaga własnego kodu (plik nie jest w formacie biblioteki tokenizers: expected `,` or `}` at line 2 column 10) |
| `ola/diverse_tokenizer.json` | ola | nie zmierzono: wymaga własnego kodu (plik nie jest w formacie biblioteki tokenizers: data did not match any variant of untagged enum ModelUntagged at line 2 column 4) |
| `ola/polish_bpe_8k.json` | ola | nie zmierzono: wymaga własnego kodu (plik nie jest w formacie biblioteki tokenizers: data did not match any variant of untagged enum ModelUntagged at line 2 column 7) |
| `ola/quo_vadis_tokenizer.json` | ola | nie zmierzono: wymaga własnego kodu (plik nie jest w formacie biblioteki tokenizers: data did not match any variant of untagged enum ModelUntagged at line 2 column 4) |
| `ola/quo_vadis_tokenizer_4k.json` | ola | nie zmierzono: wymaga własnego kodu (plik nie jest w formacie biblioteki tokenizers: data did not match any variant of untagged enum ModelUntagged at line 2 column 7) |
| `patryk/polish_bpe_vocab.json` | patryk | nie zmierzono: wymaga własnego kodu (plik nie jest w formacie biblioteki tokenizers: expected `,` or `}` at line 2 column 15) |
| `ppuzio/tokenizers/v1-ogniem-10k/tokenizer.json` | ppuzio | nie zmierzono: wymaga własnego kodu (plik nie jest w formacie biblioteki tokenizers: expected `,` or `}` at line 2 column 9) |

## Kontrola: drugi, niezależny przebieg

**1. Inny skrypt, inna ścieżka kodu** (`skrypty/kontrola.py`). Tokenizer ładowany przez `transformers.PreTrainedTokenizerFast`
zamiast `tokenizers.Tokenizer`, kodowanie dokument po dokumencie zamiast wsadowo, teksty czytane wprost ze źródeł (TSV, pliki CPython, JSONL),
nic wspólnego z `pomiar.py`. Pięć tokenizerów (nasz, oficjalny, kandydat BPE, kandydat z ubytkiem bajtów, PathPiece), siedem korpusów.
Wynik: **35/35 zgodnych** co do bajtów, liczby tokenów i liczby dokumentów z dokładnym round-tripem.

| tokenizer | korpus | tokeny (pomiar.py) | tokeny (kontrola.py) | round-trip (oba) | zgodne |
|---|---|---:|---:|---:|---|
| TOKENIZATOREX-2.2-32k | `PL_sib200` | 27 447 | 27 447 | 1004 / 1004 | tak |
| TOKENIZATOREX-2.2-32k | `EN_sib200` | 47 956 | 47 956 | 1004 / 1004 | tak |
| TOKENIZATOREX-2.2-32k | `PL_dynaword_dziennik_ustaw` | 30 724 | 30 724 | 0 / 0 | tak |
| TOKENIZATOREX-2.2-32k | `PL_dynaword_wikipedia` | 31 667 | 31 667 | 122 / 122 | tak |
| TOKENIZATOREX-2.2-32k | `KOD_python` | 108 769 | 108 769 | 12 / 12 | tak |
| TOKENIZATOREX-2.2-32k | `KOD_c` | 49 228 | 49 228 | 4 / 4 | tak |
| TOKENIZATOREX-2.2-32k | `BZP_800` | 3 503 083 | 3 503 083 | 711 / 711 | tak |
| Slayer-v9.1-64k | `PL_sib200` | 27 971 | 27 971 | 1004 / 1004 | tak |
| Slayer-v9.1-64k | `EN_sib200` | 23 670 | 23 670 | 1004 / 1004 | tak |
| Slayer-v9.1-64k | `PL_dynaword_dziennik_ustaw` | 31 572 | 31 572 | 13 / 13 | tak |
| Slayer-v9.1-64k | `PL_dynaword_wikipedia` | 31 252 | 31 252 | 129 / 129 | tak |
| Slayer-v9.1-64k | `KOD_python` | 45 226 | 45 226 | 12 / 12 | tak |
| Slayer-v9.1-64k | `KOD_c` | 21 760 | 21 760 | 4 / 4 | tak |
| Slayer-v9.1-64k | `BZP_800` | 3 498 175 | 3 498 175 | 800 / 800 | tak |
| pOnczek-v3-128k | `PL_sib200` | 24 458 | 24 458 | 1004 / 1004 | tak |
| pOnczek-v3-128k | `EN_sib200` | 21 243 | 21 243 | 1004 / 1004 | tak |
| pOnczek-v3-128k | `PL_dynaword_dziennik_ustaw` | 26 880 | 26 880 | 13 / 13 | tak |
| pOnczek-v3-128k | `PL_dynaword_wikipedia` | 25 516 | 25 516 | 129 / 129 | tak |
| pOnczek-v3-128k | `KOD_python` | 41 771 | 41 771 | 12 / 12 | tak |
| pOnczek-v3-128k | `KOD_c` | 21 300 | 21 300 | 4 / 4 | tak |
| pOnczek-v3-128k | `BZP_800` | 3 087 105 | 3 087 105 | 800 / 800 | tak |
| Hipek-128k | `PL_sib200` | 26 634 | 26 634 | 999 / 999 | tak |
| Hipek-128k | `EN_sib200` | 26 519 | 26 519 | 1002 / 1002 | tak |
| Hipek-128k | `PL_dynaword_dziennik_ustaw` | 28 446 | 28 446 | 0 / 0 | tak |
| Hipek-128k | `PL_dynaword_wikipedia` | 27 309 | 27 309 | 0 / 0 | tak |
| Hipek-128k | `KOD_python` | 56 193 | 56 193 | 0 / 0 | tak |
| Hipek-128k | `KOD_c` | 27 621 | 27 621 | 0 / 0 | tak |
| Hipek-128k | `BZP_800` | 3 379 786 | 3 379 786 | 0 / 0 | tak |
| Slayer-v11.1-64k-PP | `PL_sib200` | 28 354 | 28 354 | 1004 / 1004 | tak |
| Slayer-v11.1-64k-PP | `EN_sib200` | 24 521 | 24 521 | 1004 / 1004 | tak |
| Slayer-v11.1-64k-PP | `PL_dynaword_dziennik_ustaw` | 32 666 | 32 666 | 13 / 13 | tak |
| Slayer-v11.1-64k-PP | `PL_dynaword_wikipedia` | 30 869 | 30 869 | 129 / 129 | tak |
| Slayer-v11.1-64k-PP | `KOD_python` | 43 347 | 43 347 | 12 / 12 | tak |
| Slayer-v11.1-64k-PP | `KOD_c` | 19 519 | 19 519 | 4 / 4 | tak |
| Slayer-v11.1-64k-PP | `BZP_800` | 3 808 410 | 3 808 410 | 800 / 800 | tak |

**2. Zgodność z opublikowanym pomiarem z PR #45** (`skrypty/kontrola_pr45.py`). Dla ośmiu tokenizerów wspólnych z PR #45 (te same pliki wg SHA-256)
i 13 wspólnych korpusów (BZP + 12 domen dynaword) liczby tokenów są identyczne: **104/104**.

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

Pliki: `wyniki.json` (wszystkie liczby, także per domena i zestaw dodatkowy), `wyniki_hf.json` (8 zgłoszeń HF PiotrSty), `zrodla.json`, `zrodla_hf.json`, `teksty.json`, `kontrola.json`,
`kontrola_pr45.json`, `tabele.md` (pełne tabele ze wszystkimi tokenizerami), `SZKICE_ODPOWIEDZI.md` (szkice komentarzy do PR, nieopublikowane).
