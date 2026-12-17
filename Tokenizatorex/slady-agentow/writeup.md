# Tokenizery na prawdziwych śladach pracy agentów

Publiczna tablica tokenizerów mierzy teksty ogólne i syntetyczne czaty.
Tu zmierzyliśmy 81 tokenizerów na prawdziwych śladach pracy agentów:
polskich poleceniach, kodzie, JSON-ie wywołań narzędzi, wynikach narzędzi,
logach i ścieżkach plików.

Wynik główny jest prosty. Kolejność z tablicy częściowo przewiduje kolejność
na śladach. Najlepiej w klasie 32K (rho Spearmana 0,946). Słabiej w klasach
64K i 128K (odpowiednio 0,771 i 0,765). W klasie 256K tokenizery
zmieniają miejsce najwyżej o 1, w klasie 128K nawet o 10.
Nasze TOKENIZATOREX 2.2 wypadają na śladach słabo, szczególnie
w klasach 64K i 128K.

## Metoda

- Miara główna: bajty na token. Bajty liczone przed normalizacją tokenizera.
  Tokeny specjalne wyłączone. Tak jak na tablicy.
- Przedziały ufności 95%: bootstrap po sesjach, 1000 losowań.
  Porównania par podajemy tylko wtedy, gdy przedział różnicy wyklucza 0.
- Każdy segment liczony osobno, w dwóch postaciach:
  „tekst” (jednolita postać czatu, znaczniki narzędzia jako tekst)
  i „natywny” (bloki JSON tak, jak model je dostał).
- Wersja główna: z deduplikacją identycznych wyników narzędzi i promptów
  systemowych. Wersja bez deduplikacji liczona osobno, do porównania.
- Segmenty dzielimy na podzbiory (PL-DYRYGENT, PL-OPENCODE, EN-BENCH),
  role, podtypy (proza, kod, JSON, terminal, markdown, ścieżki),
  języki oraz dwie kombinacje: „polska proza” i „JSON wywołań”.
- Dokładny powrót: odsetek segmentów, dla których
  `decode(encode(x)) == x`.
- Koszt z głowicą słownika: koszt modelu 1B według wzoru z tablicy,
  z dodatkowym członem `V × 2048` za słownik o rozmiarze V.
- Zgodność z tablicą: rho Spearmana między średnią z tablicy (zestaw
  `baseline`) a wynikiem na śladach, osobno w każdej klasie.
  Tylko tokenizery wspólne dla obu rankingów (n podano w tabeli).

Pełny ranking jest w pliku `wyniki/ranking.csv` (81 tokenizerów).
Miejsca tablicy i śladów dla wszystkich wariantów są w `wyniki/zgodnosc.csv`.

## Prywatność

Śladów nie publikujemy. Zostają na komputerze, na którym powstały.
Publiczne są tylko liczby zagregowane i skróty SHA-256.

Przed pomiarem całe sesje dotykające danych prywatnych, kluczy, poczty
i innych wrażliwych źródeł wykluczono w całości. W pozostałych sesjach
klucze, adresy e-mail, dane osobowe, ścieżki domowe i adresy komputerów
zamieniono na znaczniki o tej samej długości i klasie znaków,
żeby nie zafałszować kompresji. Gotowy zbiór sprawdził drugi, niezależny
skaner. Ręcznie obejrzano fragmenty losowej próbki sesji, nie całość.
Taka kontrola zmniejsza ryzyko, ale nie daje pewności, dlatego śladów
nie publikujemy także po czyszczeniu.

## Zbiór w liczbach

Wersja główna (z deduplikacją, postać „tekst”): 319 sesji, 6903 segmenty,
12 602 098 bajtów tekstu (12,6 MB). Bez deduplikacji: 7722 segmenty
i 20 750 269 bajtów. Postać „natywny” z deduplikacją: 13 041 440 bajtów.

| Podzbiór | Sesje | Segmenty | Bajty | Udział bajtów |
|---|---:|---:|---:|---:|
| EN-BENCH | 200 | 1317 | 3 600 341 | 28,6% |
| PL-DYRYGENT | 46 | 1824 | 3 103 468 | 24,6% |
| PL-OPENCODE | 73 | 3762 | 5 898 289 | 46,8% |
| Razem | 319 | 6903 | 12 602 098 | 100% |

Dwa polskie podzbiory to razem 119 sesji i 71,4% bajtów.
Wyniki narzędzi to 75,8% bajtów. Podtyp „terminal” to 47,1% bajtów,
„json” to 39,0%. Segmenty polskie („pl”) to 51,9% bajtów,
angielskie („en”) to 43,9%. Małe grupy: kod to 54 segmenty (245 448 bajtów),
ścieżki to 33 segmenty (20 758 bajtów). Ich miejsca w rankingu są mniej stabilne.

## Wyniki

### Czy tablica przewiduje ślady?

| Klasa | n wspólnych | rho | Przedział 95% |
|---|---:|---:|---:|
| 32K | 16 | 0,946 | [0,801; 0,949] |
| 64K | 15 | 0,771 | [0,757; 0,782] |
| 128K | 21 | 0,765 | [0,739; 0,794] |
| 256K | 7 | 0,929 | [0,929; 0,964] |
| poza | 11 | 0,845 | [0,809; 0,891] |

Tablica dobrze przewiduje kolejność w klasie 32K i, przy małym n=7,
w klasie 256K. Słabiej przewiduje klasy 64K i 128K.

Największe awanse i spadki (tablica → ślady, wersja główna):

- 32K: awans `bielik-11b-v2.6` o 2 miejsca; spadek `bielik-1.5b-v3.0` o 5.
- 64K: awans `pOnczek-v1-64k` o 5; spadek `slayer-tokenizer-v11.1-64k-pathpiece` o 6.
- 128K: awans `pOnczek-early-128k` o 8; spadek `HIP-BEAT` o 10.
- 256K: tylko ruchy o 1 miejsce (`slayer-tokenizer-v10-256k-pathpiece`
  i `HIP-BEAT-256k` w górę; `CILLM-Splot-Multi-256K` i `HIP-tokenizer` w dół).
- poza: awans `pOnczek-96k` o 4; spadki o 2 (`ania-tok200k`, `polish-gpt2-medium`).

### TOKENIZATOREX 2.2 na śladach

TOKENIZATOREX 2.2 wypada na śladach słabo w klasach 64K i 128K.
W klasie 64K lossless jest ostatni: 21. miejsce na 21 tokenizerów,
2,369 bajta/token przy najlepszym wyniku 3,448. Różnica wobec 19 rywali
jest istotna statystycznie (przedział różnicy wyklucza 0).
W klasie 128K lossless jest 20. na 23, z wynikiem 2,541.
Jest istotnie gorszy od 16 rywali i istotnie lepszy tylko od jednego
(`CILLM-Splot-PL-128K`). W klasie 32K jest w środku stawki:
7. miejsce na 17. Wersje 32k i 32k-lossless mają ten sam wynik
(2,239 bajta/token), więc dzielą to miejsce.

| Wariant | Całość | Kod | Ścieżki | Polska proza |
|---|---|---|---|---|
| 2.2-32k (32K) | 7/17 | 14/17 | 14/17 | 3/17 |
| 2.2-32k-lossless | 7/17 | 14/17 | 14/17 | 3/17 |
| 2.2-64k-lossless | 21/21 | 21/21 | 21/21 | 16/21 |
| 2.2-128k-lossless | 20/23 | 23/23 | 23/23 | 14/23 |

Traci głównie na kodzie i ścieżkach. To wskazówka, a nie pewny wynik,
bo opiera się na 54 i 33 segmentach. W klasie 64K wynik na kodzie to 1,844
bajta/token, czyli 49,2% najlepszego wyniku w klasie. Na ścieżkach: 1,681,
czyli 64,7% najlepszego. Blisko czołówki jest natomiast na polskiej prozie:
klasa 32K to miejsce 3. na 17 i 95,6% najlepszego wyniku, a klasy 64K
i 128K to odpowiednio 88,4% i 86,4% najlepszego wyniku na tym rodzaju tekstu.
Względna pozycja na polskiej prozie jest wyraźnie lepsza niż na kodzie
i ścieżkach, choć w klasach 64K i 128K nadal nie jest to czołówka klasy.
Najlepsze wyniki w klasach (całość, wersja główna):
32K `pOnczek-v3-32k` 3,062; 64K `indor-tokenizer-64k-v2.4c` 3,448;
128K `indor-tokenizer-128k-v2.4c` 3,719; 256K `slayer-tokenizer-v10-256k-pathpiece` 3,716;
poza `pOnczek-96k` 3,418 bajta/token.

### Dokładny powrót

68 z 81 tokenizerów odtwarza każdy segment bez błędu (postać „tekst”,
z deduplikacją). Wśród 13 pozostałych są trzy nasze: `tokenizatorex-2.2-16k`,
`-24k` i `-32k` odtwarzają 99,86% segmentów. Wersje lossless odtwarzają wszystkie.
Dziesięć z tych 13 odtwarza co najmniej 99,69% segmentów. Wyjątkiem są trzy tokenizery Bielika:
`bielik-11b-v2.6` (50,09%), `bielik-1.5b-v3.0` (50,25%)
i `bielik-one-11b-v3.0-r1` (50,38%).

Dla tych trzech w postaci „tekst” powrót segmentów wywołań narzędzi
wynosi 0,0%. W postaci „natywny” powrót całości wynosi ok. 99%
(odpowiednio 99,36%, 99,54% i 99,54%), a wywołań narzędzi ok. 99,9%.
Przyczyna, sprawdzona na wersji v2.6: po znaczniku kończącym się `>`
i znaku nowej linii przed `{` pojawia się dodatkowa spacja
(token specjalny traktowany jest jak osobny). Opisujemy to jako cechę
plików tokenizera w naszym formacie, nie jako wadę modeli.

### Deduplikacja oraz postać „tekst” i „natywny”

Deduplikacja usuwa 819 segmentów i zmniejsza zbiór z 20 750 269
do 12 602 098 bajtów (postać „tekst”). Mediana różnicy wyników
(bez deduplikacji − z deduplikacją) dla 81 tokenizerów to −0,067 bajta/token.
TOKENIZATOREX 2.2 bez deduplikacji wypada nieco lepiej
(64K: 19. zamiast 21. miejsca; 128K: 17. zamiast 20.), ale nadal słabo.
Zgodność z tablicą bez deduplikacji spada w większości klas
(np. 32K: rho 0,946 → 0,801; poza: 0,845 → 0,718).

Postać „natywny” ma więcej bajtów niż „tekst” (13 041 440 wobec 12 602 098),
bo niesie klucze JSON i otoczki bloków. Mediana różnicy wyniku
„natywny − tekst” to −0,012 bajta/token (z deduplikacją).
Zgodność z tablicą w postaci „natywny” jest równa lub niższa:
32K rho 0,813 wobec 0,946; 64K 0,757 wobec 0,771; 128K 0,745 wobec 0,765;
256K i „poza” bez zmiany.

## Ile polskiego tekstu mieści okno modelu

Okno modelu liczy się w tokenach, a nie w znakach. Przeliczyliśmy więc
bajty na token z polskiej prozy ze śladów (grupa „polska proza”, wersja główna,
postać „tekst”) na strony. Strona to 1800 znaków ze spacjami. Jedna strona
to średnio 1889 bajtów UTF-8, bo polskie znaki mają 2 bajty
(średnia z 67 pełnych okien po 1800 znaków polskiej Wikipedii, razem
122 291 znaków i 129 dokumentów; odchylenie okien
20 bajtów). Wzór: strony = okno w tokenach × bajty na token
÷ bajty na stronę, zaokrąglone do pełnych stron. Okna to 8K = 8192,
32K = 32 768, 128K = 131 072, 512K = 524 288 i 1M = 1 048 576 tokenów.

Wiersze: wszystkie TOKENIZATOREX, Slayer1B (checkpoint), GregA v5.2 i v6.0c,
Bielik 7B v0.1 oraz Bielik 1.5B v3.0 (APT4), a do tego po 3 najlepsze
i 3 najsłabsze tokenizery w każdej klasie (według polskiej prozy).
Bielik 7B v0.1 ma ten sam tokenizer co Bieliki 11B v2.3–v3.2 (identyczny wynik),
więc jego wiersz stoi za wszystkie te modele. W klasach z remisem
o miejscu wśród najsłabszych rozstrzygnęła kolejność alfabetyczna.
Pełna lista powodów włączenia wiersza jest w `wyniki/strony_w_oknie.csv`.

| Tokenizer | Klasa | Bajty/token (polska proza) | 8K | 32K | 128K | 512K | 1M |
|---|---|---:|---:|---:|---:|---:|---:|
| pOnczek-v3-32k | 32K | 3,344 | 15 | 58 | 232 | 928 | 1 856 |
| slayer-tokenizer-v10-32k-pathpiece | 32K | 3,313 | 14 | 57 | 230 | 919 | 1 839 |
| tokenizatorex-2.2-32k | 32K | 3,196 | 14 | 55 | 222 | 887 | 1 774 |
| tokenizatorex-2.2-32k-lossless | 32K | 3,196 | 14 | 55 | 222 | 887 | 1 774 |
| Slayer1B-1.10-Instruct-08.12 | 32K | 3,051 | 13 | 53 | 212 | 847 | 1 693 |
| bielik-1.5b-v3.0 | 32K | 2,665 | 12 | 46 | 185 | 740 | 1 479 |
| bielik-11b-v3.2 | 32K | 2,155 | 9 | 37 | 150 | 598 | 1 196 |
| bielik-7b-v0.1 | 32K | 2,155 | 9 | 37 | 150 | 598 | 1 196 |
| bielik-one-11b-v3.0-r1 | 32K | 2,155 | 9 | 37 | 150 | 598 | 1 196 |
| indor-tokenizer-64k-v2.4c | 64K | 3,863 | 17 | 67 | 268 | 1 072 | 2 144 |
| ania-tokv2-F3-clT | 64K | 3,719 | 16 | 64 | 258 | 1 032 | 2 064 |
| pOnczek-v3-64k | 64K | 3,656 | 16 | 63 | 254 | 1 015 | 2 029 |
| grega-v5.2-64k | 64K | 3,652 | 16 | 63 | 253 | 1 013 | 2 027 |
| grega-multi-v6.0c-64k | 64K | 3,513 | 15 | 61 | 244 | 975 | 1 950 |
| tokenizatorex-2.2-64k-lossless | 64K | 3,416 | 15 | 59 | 237 | 948 | 1 896 |
| ania-tok64k | 64K | 3,263 | 14 | 57 | 226 | 906 | 1 811 |
| aciciapla-pl-en-code-64k | 64K | 3,217 | 14 | 56 | 223 | 893 | 1 786 |
| aciciapla-pl-en-code-64k-ns | 64K | 3,068 | 13 | 53 | 213 | 851 | 1 703 |
| indor-tokenizer-128k-v2.4c | 128K | 4,270 | 19 | 74 | 296 | 1 185 | 2 370 |
| slayer-tokenizer-v10-128k-pathpiece | 128K | 4,003 | 17 | 69 | 278 | 1 111 | 2 222 |
| pOnczek-v4-128k | 128K | 3,995 | 17 | 69 | 277 | 1 109 | 2 217 |
| grega-v5.2-128k | 128K | 3,928 | 17 | 68 | 273 | 1 090 | 2 180 |
| grega-multi-v6.0c-128k | 128K | 3,831 | 17 | 66 | 266 | 1 063 | 2 126 |
| tokenizatorex-2.2-128k-lossless | 128K | 3,687 | 16 | 64 | 256 | 1 023 | 2 047 |
| CILLM-Splot-PL-128K | 128K | 3,315 | 14 | 58 | 230 | 920 | 1 840 |
| aciciapla-pl-en-code-128k-ns | 128K | 3,212 | 14 | 56 | 223 | 891 | 1 783 |
| LFM3-1.7B | 128K | 2,739 | 12 | 48 | 190 | 760 | 1 520 |
| CILLM-Splot-Multi-256K | 256K | 4,432 | 19 | 77 | 307 | 1 230 | 2 460 |
| HIP-BEAT-256k | 256K | 4,277 | 19 | 74 | 297 | 1 187 | 2 374 |
| slayer-tokenizer-v10-256k-pathpiece | 256K | 4,276 | 19 | 74 | 297 | 1 187 | 2 373 |
| slayer-tokenizer-superbpe-256k | 256K | 4,110 | 18 | 71 | 285 | 1 141 | 2 281 |
| Qwen3.5-2B | 256K | 2,661 | 12 | 46 | 185 | 738 | 1 477 |
| gemma-4-E2B-it | 256K | 2,630 | 11 | 46 | 182 | 730 | 1 460 |
| pOnczek-96k | poza | 3,787 | 16 | 66 | 263 | 1 051 | 2 102 |
| slayer-tokenizer-v11.1-96k-pathpiece | poza | 3,709 | 16 | 64 | 257 | 1 029 | 2 058 |
| slayer-tokenizer-v11.1-96k-bpe | poza | 3,639 | 16 | 63 | 252 | 1 010 | 2 019 |
| tokenizatorex-2.2-24k | poza | 3,067 | 13 | 53 | 213 | 851 | 1 702 |
| tokenizatorex-2.2-16k | poza | 2,906 | 13 | 50 | 202 | 806 | 1 613 |
| Slayer139-1.01 | poza | 1,992 | 9 | 35 | 138 | 553 | 1 106 |
| Slayer149-balanced | poza | 1,977 | 9 | 34 | 137 | 549 | 1 097 |
| pollock-mini-lm-125m | poza | 1,875 | 8 | 33 | 130 | 520 | 1 041 |

Okno liczy się w tokenach, więc lepszy polski tokenizer = więcej stron w tym
samym oknie, mniej pamięci KV i krótsze wczytywanie.

Zastrzeżenia:

- To przeliczenie dotyczy tylko polskiej prozy. W śladach agentów (kod, JSON,
  ścieżki) ranking jest inny.
- Tokenizera nie da się podmienić w gotowym modelu: karta SlayerQ-1B pokazuje
  pogorszenie po podmianie.
- Bajty na token pochodzą ze śladów, a bajty na stronę z polskiej Wikipedii,
  więc liczba stron jest szacunkiem rzędu wielkości (przeciętna strona
  ze śladów może mieć inny udział polskich znaków).

## Ograniczenia

- Zbiór ma 319 sesji i 12,6 MB tekstu zamiast celu 50 MB.
- 200 sesji to angielskie benchmarki (EN-BENCH), mimo że to tylko 28,6% bajtów.
- Większość polskich sesji roboczych odpadła przez filtr prywatności.
  Polskie podzbiory pochodzą więc z mniejszej liczby sesji, niż wynosi
  udział ich bajtów w zbiorze.
- Jeden zespół, jedno środowisko Windows. Styl pracy i ścieżki plików
  są z jednego źródła.
- Dwa tokenizery z tablicy nie dały się zmierzyć (`brakujace` w wynikach):
  `tokenizers:polish_bpe_32k` i `indor-tokenizer-128k-v2`.
- Małe grupy (kod, ścieżki, rozumowanie) i mała klasa 256K
  (7 wspólnych tokenizerów w zgodności) dają mniej stabilne miejsca.
- Zgodność z tablicą liczymy na 7–21 tokenizerach w klasie. W klasie 32K
  wynik zależy od sposobu liczenia remisów: 0,946 ze średnimi rangami,
  0,935 bez nich. Przedziały pokazują tylko zmienność doboru sesji,
  a nie doboru tokenizerów.
- Przedziałów ufności nie da się odtworzyć z samego pakietu, bo wymagają
  śladów. Na własnych śladach można je policzyć od nowa.

## Jak powtórzyć pomiar na własnych śladach

1. Przygotuj zbiór w formacie JSONL: jedna linia = jedna sesja,
   z polami `segmenty[]`, a w każdym segmencie `tekst` i `natywny`
   oraz etykiety podzbioru, roli, podtypu i języka.
2. Pobierz tokenizery offline, w przypiętych rewizjach.
   Opis każdego tokenizera zapisz w pliku `tokenizery.json`
   (nazwa, klasa, słownik, pliki, sposób wczytania).
3. Tokenizacja i miary:
   `python kod/mierz.py tokenizuj`, a potem `python kod/mierz.py licz`.
   Drugi krok liczy miary, przedziały i zgodność z tablicą.
4. Tabele: `python kod/tabele.py` (argumenty w `README.md`).
   Wykresy: `python kod/wykresy.py`.
5. Nie publikuj śladów. Publikuj liczby, przedziały i skróty SHA-256,
   tak jak w folderze `wyniki/` w tym pakiecie.

## Pliki w pakiecie

- `wyniki/ranking.csv` — 81 tokenizerów: klasa, słownik, bajty/token
  z przedziałem, znaki/token, każdy podzbiór i podtyp, dokładny powrót,
  koszt z głowicą oraz wyniki w pozostałych wariantach.
- `wyniki/zgodnosc.csv` — miejsce na tablicy i na śladach, awans,
  rho i przedział, dla każdej klasy i każdego wariantu.
- `wyniki/statystyki_zbioru.json` — liczby zbioru i skróty SHA-256
  plików wyników, bez identyfikatorów sesji.
- `wyniki/strony_w_oknie.csv` i `wyniki/strona_bajty.json` — strony polskiego
  tekstu w oknach 8K–1M oraz bajty na stronę.
- `viz/` — wykresy rankingów, mapy cieplnej, zgodności tablicy,
  polskiej prozy wobec JSON-a, słownika i kosztu, dokładnego powrotu,
  zbioru w liczbach oraz stron w oknie 128K (PNG i SVG).
- `kod/` — `mierz.py`, `przelicz.py`, `tabele.py`, `strony.py`, `wykresy.py`
  i `requirements.txt`.

