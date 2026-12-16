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
- `viz/` — wykresy rankingów, mapy cieplnej, zgodności tablicy,
  polskiej prozy wobec JSON-a, słownika i kosztu, dokładnego powrotu
  oraz zbioru w liczbach (PNG i SVG).
- `kod/` — `mierz.py`, `przelicz.py`, `tabele.py`, `wykresy.py`
  i `requirements.txt`.

