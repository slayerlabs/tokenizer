# 30 wcześniej niezmierzonych tokenizerów: pomiar własnym, niezależnym czytnikiem

Data pomiaru: 2026-12-13. Biblioteka `tokenizers` 0.23.3, Python 3.12.10, laptop, sam procesor.
Teksty i miary są te same co dla 67 tokenizerów w `RAPORT.md` (te same bajty, sumy SHA-256 w `teksty.json` sprawdzane przed pomiarem; ta sama procedura `skrypty/pomiar.py`). Pliki tokenizerów zweryfikowano po SHA-256 względem `zrodla.json`. Różnica: plików w formacie własnym autorów nie da się wczytać biblioteką `tokenizers`, więc napisaliśmy własny czytnik (`skrypty/czytnik_wlasny.py`, opis formatów: `FORMATY_30.md`). Reader tylko czyta JSON autora; kodu autorów nie uruchamiano.

## W skrócie

- **Zmierzone: 30/30 plików.** Żaden nie został po drodze „nie zmierzony”. Wszystkie 30 to byte-level BPE (baza 256 bajtów); różnią się zapisem sklejeń, pre-tokenizacją i rozmiarem słownika.
- **Round-trip: 100,0% dokumentów zestawu głównego we wszystkich 30** (i 0 bajtów zgubionych/zmienionych na zestawie głównym). Wyjątek, zgodny z deklaracją w pliku: `ola/polish_bpe_8k` normalizuje NFC, więc na BZP wraca 795/800 ogłoszeń (pozostałe 29 ma tam 800/800).
- **W grupie do 32k** najlepsze z nowych jest `Arek/32000/slayer-v2`: PL dynaword 4,23 (miejsce 6/45). Wyżej są tylko tokenizery z `RAPORT.md` (grupa do 32k: TOKENIZATOREX 2.2-32k 4,58 i 2.2-24k 4,37 oraz trzy ppuzio dynaword-32k i KasiaMP tokenizer32k). Po polsku FLORES ma 4,83.
- **W grupie 64k** `Arek/64000/slayer-v2` ma PL dynaword 4,59 (miejsce 7/23) — środek stawki 64k z `RAPORT.md` (najlepszy tam: Ania-tokv2-F3-clT 4,82), a `maciej/hplt-pl-64k-pl` 4,51 (miejsce 12/23).
- **W grupie 96k+** `Arek/512000/slayer-v2` ma PL dynaword 5,35 (miejsce 3/28) — za oficjalnym `Slayer-v10-256k-PP` (5,82) i `pOnczek-v4-128k` (5,38), przed innymi 128k. Uwaga: ma 512 tys. tokenów, czyli 2–4 razy więcej niż reszta grupy, więc jest to porównanie słownika, nie tylko jakości sklejeń.
- **Wszystkie 30 są wyraźnie polskojęzyczne.** Po angielsku mają 1,35–4,57 bajtów na token (dla porównania mieszane 32k z `RAPORT.md` mają ok. 4,8–4,9), w kodzie Python 1,19–3,68. Stosunek tokenów PL/EN (FLORES) to 0,61–0,85: polska wersja zdań kosztuje mniej tokenów niż angielska — odwrotnie niż u tokenizerów mieszanych (ok. 1,1–1,2).
- **Cyfry:** w prostych próbach widać trzy style: pełny run cyfr w jednym kawałku pre-tokenizacji (Arek v1/fast i v2, np. `1234567` jako jeden kawałek), grupy 1–3 cyfry od lewej (maciej `pl`, ola `polish_bpe_8k`), oraz brak reguły/podział znak po znaku wewnątrz kawałka (ppuzio v1 i małe naiwne: 1,00 cyfry na token, rok zawsze rozbity na 4 tokeny). Liczby są w `wyniki_30.json` (`cyfry`).
- **Kara NFD** (tekst polski przepisany na NFD): od 0,0% (`ola/polish_bpe_8k`, bo plik deklaruje NFC) do ok. +72% (`maciej/hplt-pl-64k-pl`).

Miejsce w tabelach poniżej liczono wśród wszystkich 97 tokenizerów (67 z `RAPORT.md` + te 30, bez duplikatu HF pOnczek-v3-128k), osobno w grupach wielkości słownika jak w raporcie: do 33 tys., 33–70 tys. („64k”), powyżej 70 tys. („96k+”).

## Jak działa czytnik i jak sprawdzono, że nie wymyśla tokenizacji

Czytnik (`skrypty/czytnik_wlasny.py`) dla każdego pliku odtwarza: bajty każdego tokenu, listę sklejeń BPE w kolejności rang, pre-tokenizację (gdy plik ją podaje), normalizację i tokeny specjalne — a potem buduje z tego zwykły obiekt biblioteki `tokenizers` i oddaje go niezmienionej procedurze pomiarowej. Szczegóły i założenia per rodzina: `FORMATY_30.md`. Testy: `tests/test_czytnik_wlasny.py` (`python tests/test_czytnik_wlasny.py`, 6/6 OK).

Sprawdzenia wobec kodów/podanych przykładów autorów:

1. **Przykład autorki (KasiaMP, `tokenizer z boilerplate`):** plik podaje tekst i dokładne id tokenów. Czytnik odtwarza je co do jednego (25/25 id). To jest pełny test zewnętrzny ścieżki kodowania.
2. **Niezależna implementacja BPE w testach:** dla rodzin bez pre-tokenizacji (Jakub K., KasiaMP, ola `diverse`, ppuzio v1) test koduje krótkie teksty PL/EN/kod własnym naiwnym algorytmem sklejeń (czytając tylko listę sklejeń z pliku) i porównuje id z czytnikiem — zgodne we wszystkich przypadkach.
3. **Spójność wewnętrzna każdego pliku:** przy wczytaniu czytnik asercyjnie sprawdza, że każde sklejenie jest konkatenacją bajtów swoich składników i że id wynikowe są kolejne; rozmiary słowników zgadzają się z deklarowanymi w plikach (jedyny wyjątek: Jakub K. nie podaje rozmiaru — 1256 wynika ze sklejeń).
4. **Round-trip:** na tekstach PL/EN/kod/emoji wszystkie 30 wczytują się i odtwarzają tekst bajt w bajt (zbiór główny: 100,0% dla każdego; patrz wyżej wyjątek NFC na BZP).

Czego te sprawdzenia **nie** dowodzą: nie mamy przykładowej tokenizacji autorów poza KasiaMP, więc dla plików bez pola pre-tokenizacji przyjęliśmy „brak pre-tokenizacji” (cały tekst naraz). Wskazuje na to kształt sklejeń (tokeny kończące się spacją, np. `", "`), a w przypadku KasiaMP potwierdza to przykład autorki. Gdyby kod autora faktycznie dzielił tekst na słowa, sklejenia przez granicę słów w naszym pomiarze mogłyby wystąpić tam, gdzie autor by ich nie użył (efekt: co najwyżej lekko zawyżona kompresja). Dla wariantów Arek v2 plik podaje tylko słowny opis „cl100k regex + pełne runy cyfr (\p{N}+)”: przyjęliśmy standardowy regex cl100k z zamieną `\p{N}{1,3}` na `\p{N}+`. Wrażliwość tego wyboru zmierzyliśmy na `Arek/32000/slayer-v2`: z klasycznym `{1,3}` zamiast pełnych runów PL dynaword zmienia się z 4,23 na 4,20 (−0,9%), EN/Python o mniej niż 0,2% — wnioski z tabeli by się nie zmieniły.

Tokeny specjalne: maciej ma `<|endoftext|>` na ostatniej pozycji słownika — id zachowane. U patryka (id 256) i oli `polish_bpe_8k` (id 256–260) biblioteka `tokenizers` stawia tokeny specjalne na końcu słownika, więc id tokenów BPE po nich są w czytniku niższe o 1 (patryk) lub 5 (ola) — sam podział tekstu na tokeny jest ten sam. W tekstach pomiarowych napisów `<|…|>` nie ma (0 linii), więc na liczby to nie wpływa.

## Słownik do 32k

| miejsce* | tokenizer | słownik | PL dynaword (9) | PL FLORES | EN FLORES | kod Python | kod C | BZP |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 6/45 | Arek/32000/slayer-v2 | 32 000 | 4,23 | 4,83 | 2,88 | 2,63 | 2,39 | 4,58 |
| 7/45 | Arek/32000/slayer-v1 | 32 000 | 4,21 | 4,87 | 2,90 | 2,68 | 2,41 | 4,52 |
| 8/45 | maciej/tokenizers/hplt-pl-32k-gpt2 | 32 000 | 4,21 | 4,91 | 2,74 | 2,14 | 1,92 | 4,60 |
| 10/45 | maciej/tokenizers/hplt-pl-32k-pl | 32 000 | 4,18 | 4,90 | 2,73 | 2,13 | 1,92 | 4,58 |
| 13/45 | patryk/polish_bpe_vocab | 16 000 | 3,97 | 4,32 | 2,51 | 2,23 | 2,03 | 3,90 |
| 18/45 | maciej/tokenizers/hplt-pl-16k-pl | 16 000 | 3,81 | 4,36 | 2,50 | 2,00 | 1,84 | 4,16 |
| 21/45 | maciej/tokenizers/hplt-pl-8k-pl | 8 000 | 3,42 | 3,85 | 2,26 | 1,60 | 1,49 | 3,65 |
| 23/45 | ola/polish_bpe_8k | 8 000 | 3,22 | 3,66 | 2,17 | 2,03 | 1,84 | 3,09 |
| 25/45 | Arek/15000/lektury-fast | 15 000 | 3,02 | 3,57 | 1,92 | 1,91 | 1,80 | 2,96 |
| 27/45 | Arek/8192/lektury-fast | 8 192 | 2,81 | 3,27 | 1,85 | 1,86 | 1,76 | 2,78 |
| 28/45 | ppuzio/tokenizers/v1-ogniem-10k | 10 000 | 2,73 | 3,13 | 1,83 | 1,77 | 1,63 | 2,57 |
| 31/45 | Arek/4096/lektury-fast | 4 096 | 2,55 | 2,90 | 1,74 | 1,77 | 1,64 | 2,47 |
| 32/45 | ola/quo_vadis_tokenizer_4k | 4 096 | 2,48 | 2,80 | 1,69 | 1,36 | 1,28 | 2,36 |
| 33/45 | KasiaMP/wyniki/tokenizer_z_boilerplate | 2 256 | 2,38 | 2,60 | 1,61 | 1,32 | 1,25 | 2,37 |
| 34/45 | Arek/2048/lektury-naive | 2 048 | 2,31 | 2,53 | 1,58 | 1,70 | 1,59 | 2,24 |
| 35/45 | Arek/2048/lektury-fast | 2 048 | 2,31 | 2,59 | 1,63 | 1,70 | 1,57 | 2,26 |
| 37/45 | JakubK/tokenizer_merges | 1 256 | 2,11 | 2,32 | 1,51 | 1,27 | 1,21 | 2,02 |
| 38/45 | Arek/1024/lektury-fast | 1 024 | 2,07 | 2,28 | 1,53 | 1,61 | 1,52 | 2,02 |
| 39/45 | Arek/1024/lektury-naive | 1 024 | 2,06 | 2,22 | 1,49 | 1,59 | 1,53 | 1,98 |
| 41/45 | ola/diverse_tokenizer | 512 | 1,81 | 1,91 | 1,38 | 1,22 | 1,19 | 1,80 |
| 42/45 | Arek/512/lektury-fast | 512 | 1,76 | 1,89 | 1,40 | 1,49 | 1,43 | 1,74 |
| 43/45 | ola/quo_vadis_tokenizer | 512 | 1,74 | 1,87 | 1,35 | 1,19 | 1,15 | 1,71 |
| 44/45 | Arek/512/lektury-naive | 512 | 1,74 | 1,86 | 1,39 | 1,49 | 1,43 | 1,70 |

| tokenizer | round-trip dokładny (zestaw główny) | cyfr na token | kara NFD | tokeny PL/EN (FLORES) |
|---|---:|---:|---:|---:|
| Arek/32000/slayer-v2 | 100,0% | 1,88 | +63,2% | 0,676 |
| Arek/32000/slayer-v1 | 100,0% | 1,74 | +63,7% | 0,673 |
| maciej/tokenizers/hplt-pl-32k-gpt2 | 100,0% | 1,73 | +64,4% | 0,633 |
| maciej/tokenizers/hplt-pl-32k-pl | 100,0% | 1,54 | +64,3% | 0,632 |
| patryk/polish_bpe_vocab | 100,0% | 1,70 | +56,1% | 0,659 |
| maciej/tokenizers/hplt-pl-16k-pl | 100,0% | 1,43 | +56,5% | 0,647 |
| maciej/tokenizers/hplt-pl-8k-pl | 100,0% | 1,23 | +48,2% | 0,664 |
| ola/polish_bpe_8k | 100,0% | 1,17 | +0,0% | 0,671 |
| Arek/15000/lektury-fast | 100,0% | 1,01 | +44,7% | 0,610 |
| Arek/8192/lektury-fast | 100,0% | 1,01 | +40,1% | 0,639 |
| ppuzio/tokenizers/v1-ogniem-10k | 100,0% | 1,00 | +40,5% | 0,661 |
| Arek/4096/lektury-fast | 100,0% | 1,00 | +33,8% | 0,678 |
| ola/quo_vadis_tokenizer_4k | 100,0% | 1,00 | +33,7% | 0,685 |
| KasiaMP/wyniki/tokenizer_z_boilerplate | 100,0% | 1,00 | +31,7% | 0,699 |
| Arek/2048/lektury-naive | 100,0% | 1,00 | +28,5% | 0,709 |
| Arek/2048/lektury-fast | 100,0% | 1,00 | +28,4% | 0,712 |
| JakubK/tokenizer_merges | 100,0% | 1,00 | +25,3% | 0,739 |
| Arek/1024/lektury-fast | 100,0% | 1,00 | +23,1% | 0,762 |
| Arek/1024/lektury-naive | 100,0% | 1,00 | +23,5% | 0,760 |
| ola/diverse_tokenizer | 100,0% | 1,02 | +20,3% | 0,818 |
| Arek/512/lektury-fast | 100,0% | 1,00 | +17,3% | 0,839 |
| ola/quo_vadis_tokenizer | 100,0% | 1,00 | +17,9% | 0,820 |
| Arek/512/lektury-naive | 100,0% | 1,00 | +18,6% | 0,845 |

## Słownik 64k

| miejsce* | tokenizer | słownik | PL dynaword (9) | PL FLORES | EN FLORES | kod Python | kod C | BZP |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 7/23 | Arek/64000/slayer-v2 | 64 000 | 4,59 | 5,30 | 3,27 | 2,90 | 2,57 | 4,99 |
| 10/23 | Arek/64000/slayer-v1 | 64 000 | 4,55 | 5,35 | 3,28 | 2,93 | 2,58 | 4,90 |
| 12/23 | maciej/tokenizers/hplt-pl-64k-pl | 64 000 | 4,51 | 5,38 | 3,00 | 2,42 | 2,14 | 4,93 |

| tokenizer | round-trip dokładny (zestaw główny) | cyfr na token | kara NFD | tokeny PL/EN (FLORES) |
|---|---:|---:|---:|---:|
| Arek/64000/slayer-v2 | 100,0% | 2,14 | +51,0% | 0,698 |
| Arek/64000/slayer-v1 | 100,0% | 1,90 | +51,5% | 0,694 |
| maciej/tokenizers/hplt-pl-64k-pl | 100,0% | 1,60 | +71,6% | 0,631 |

## Słownik 96k i więcej

| miejsce* | tokenizer | słownik | PL dynaword (9) | PL FLORES | EN FLORES | kod Python | kod C | BZP |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 3/28 | Arek/512000/slayer-v2 | 512 000 | 5,35 | 6,23 | 4,57 | 3,68 | 3,29 | 5,46 |
| 8/28 | Arek/256000/slayer-v2 | 256 000 | 5,18 | 6,03 | 4,15 | 3,46 | 3,11 | 5,38 |
| 21/28 | Arek/128000/slayer-v2 | 128 000 | 4,92 | 5,72 | 3,70 | 3,21 | 2,86 | 5,24 |
| 24/28 | Arek/115200/slayer-v2 | 115 200 | 4,88 | 5,67 | 3,63 | 3,18 | 2,84 | 5,21 |

| tokenizer | round-trip dokładny (zestaw główny) | cyfr na token | kara NFD | tokeny PL/EN (FLORES) |
|---|---:|---:|---:|---:|
| Arek/512000/slayer-v2 | 100,0% | 2,63 | +48,8% | 0,831 |
| Arek/256000/slayer-v2 | 100,0% | 2,46 | +51,9% | 0,779 |
| Arek/128000/slayer-v2 | 100,0% | 2,40 | +51,3% | 0,732 |
| Arek/115200/slayer-v2 | 100,0% | 2,38 | +54,9% | 0,726 |

\* Miejsce wśród wszystkich tokenizerów grupy (67 z `RAPORT.md` + 30 nowych) wg kolumny „PL dynaword (9)”. Tabele pokazują wyłącznie 30 nowych.

## Ograniczenia

- To jest nadal tylko kompresja i cechy techniczne; nie trenowaliśmy żadnego modelu.
- Czytnik własny może różnić się od kodu autora tam, gdzie plik nie określa pre-tokenizacji albo określa ją słownie (Arek v2) — opisano wyżej, wraz ze zmierzoną wrażliwością dla v2. Dla pozostałych rodzin zgodność z autorskim kodowaniem potwierdzają: przykład KasiaMP (1/1), niezależny BPE w testach (rodziny naiwne), spójność sklejeń ze słownikiem w każdym pliku i round-trip 100% na zestawie głównym.
- Próby są te same co w `RAPORT.md` (ok. 130 KB na domenę dynaword); różnice poniżej 1–2% nie są rozstrzygające. Dynaword jest publicznym zbiorem treningowym — część autorów mogła na nim trenować słownik, więc kolumna PL dynaword może im sprzyjać; kolumna PL FLORES jest od tego wolna.
- Grupa „96k+” jest wewnętrznie nierówna (115 tys. do 512 tys. tokenów); miejsce w niej warto czytać razem z kolumną „słownik”.

## Jak odtworzyć

```
python -I skrypty/pomiar_30.py        # wyniki_30.json (wymaga teksty/ jak pomiar.py)
python tests/test_czytnik_wlasny.py   # testy czytnika
python -I skrypty/raport_30.py        # RAPORT_30.md, RAPORT_30_EN.md
```

Pliki: `wyniki_30.json` (pełne miary jak w `wyniki.json`, także per domena i cyfry), `FORMATY_30.md`, `skrypty/czytnik_wlasny.py`, `skrypty/pomiar_30.py`.

