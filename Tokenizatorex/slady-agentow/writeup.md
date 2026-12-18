# Tokenizery na śladach pracy agentów (119 sesji z prawdziwej pracy + 200 z benchmarku)

Publiczna tablica tokenizerów mierzy teksty ogólne i syntetyczne czaty.
Tu zmierzyliśmy 81 tokenizerów na śladach pracy agentów: 119 sesji z naszej
prawdziwej pracy (polskie polecenia, kod, JSON wywołań, wyniki narzędzi, ścieżki)
i 200 sesji z benchmarku Claw-Eval wygenerowanych przez jeden model.

Wynik główny jest prosty. Kolejność z tablicy częściowo przewiduje kolejność
na śladach. Gdy liczymy wszystkie bajty razem, najlepiej w klasie 32K (rho Spearmana
0,946), słabiej w klasach 64K i 128K (odpowiednio 0,771 i 0,765).
Wynik dla 32K nie jest jednak pewny: gdy każda sesja waży tyle samo,
rho spada do 0,491 (sekcja „Źródła i ich wady”). W klasie 256K tokenizery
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

![Słupki: udział sesji, segmentów i bajtów według podzbioru, roli i języka](viz/07_zbior_w_liczbach.png)

*Wykres 7. Angielskie benchmarki to 63% sesji, ale tylko 29% bajtów. Ranking liczymy z bajtów, więc najwięcej ważą długie polskie sesje. n = 319 sesji, 6903 segmenty; źródło: [viz/dane/07_zbior_w_liczbach.csv](viz/dane/07_zbior_w_liczbach.csv) (odcisk 4b33f6fd20ee). Wersja wektorowa: [SVG](viz/07_zbior_w_liczbach.svg).*

## Źródła i ich wady

Ślady są własne i nie pobieraliśmy cudzych zbiorów śladów. Zadania w EN-BENCH
pochodzą jednak z publicznego benchmarku.

| Źródło | Skąd | Okres | Główna wada |
|---|---|---|---|
| PL-DYRYGENT | 46 sesji Claude Code (w tym 30 podagentów), 4 modele Claude | 2.11–15.12.2026 | jeden zespół i jeden styl pracy |
| PL-OPENCODE | 73 sesje OpenCode, 3 modele (w 2 sesjach model nieznany) | 14–15.12.2026 | tylko dwa dni pracy tego samego zespołu |
| EN-BENCH | 200 sesji z dwóch uruchomień [Claw-Eval](https://github.com/claw-eval/claw-eval), 69 różnych zadań | 26–28.11.2026 | wszystko wygenerował jeden model, bielik-11b-v3.1; to nie jest prawdziwa praca |

- **Nierówny skład.** Kod i ścieżki pochodzą wyłącznie z polskich sesji, a 55% bajtów JSON z EN-BENCH.
  Różnica między rodzajami tekstu jest więc częściowo różnicą między źródłami.
- **Duże sesje ważą najwięcej.** Największa sesja to 6,3% bajtów, pięć największych 21,9%, a dziesięć 36,3%.
- **Powtórki.** Deduplikacja usunęła 819 segmentów, wszystkie były wynikami narzędzi.
  Zostały szablony: wiersze powtarzające się w co najmniej 3 sesjach to około 3,6% bajtów.
- **Czego brakuje.** W zbiorze nie ma promptów systemowych ani definicji narzędzi,
  a w prawdziwej pracy model dostaje je w każdej sesji.
- **Filtr prywatności** usunął większość polskich sesji roboczych, więc zbiór nie jest losową próbką naszej pracy.

![Mapa: bajty i liczba sesji w każdym źródle według rodzaju tekstu](viz/10_zrodla.png)

*Wykres 10. Kod i ścieżki pochodzą tylko z polskich sesji, a ponad połowa JSON z angielskiego benchmarku. Pusta kratka EN-BENCH przy kodzie oznacza, że wynik na kodzie opisuje tylko naszą pracę. n = 319 sesji; źródło: [viz/dane/10_zrodla.csv](viz/dane/10_zrodla.csv) (odcisk 0477dd0b54f9). Wersja wektorowa: [SVG](viz/10_zrodla.svg).*

### Czy wynik zależy od doboru źródeł

Policzyliśmy ranking jeszcze trzy razy. Próg przyjęliśmy przed liczeniem: wynik jest odporny, gdy rho
zmienia się o mniej niż 0,05, a miejsce TOKENIZATOREX najwyżej o 2.

| Wariant | rho 32K | rho 64K | rho 128K | rho 256K | TOKENIZATOREX 32K / 64K / 128K |
|---|---:|---:|---:|---:|---|
| główny (suma bajtów) | 0,946 | 0,771 | 0,765 | 0,929 | 7/17, 21/21, 20/23 |
| bez EN-BENCH | 0,940 | 0,771 | 0,790 | 0,964 | 9/17, 21/21, 21/23 |
| każda sesja waży tyle samo | 0,491 | 0,743 | 0,713 | 1,000 | 11/17, 20/21, 19/23 |
| bez EN-BENCH i równa waga | 0,967 | 0,789 | 0,829 | 0,964 | 6/17, 20/21, 17/23 |

**Usunięcie benchmarku nie zmienia wniosków. Równa waga sesji zmienia je w klasie 32K.**
Przy równej wadze EN-BENCH to 63% wyniku, bo ma 200 z 319 sesji. W krótkich angielskich
sesjach tokenizery Bielików 11B i 7B awansują, a tokenizery uczone głównie na polskim spadają.
Niezależne przeliczenie innym kodem dało ten sam obraz (0,385 wobec 0,384 na 15 tokenizerach, bez pOnczek-v3-32k).
Dlatego zgodność w 32K podajemy tylko dla długich, w większości polskich sesji.
Słaby wynik TOKENIZATOREX w klasach 64K i 128K powtarza się w każdym wariancie.

![Punkty: rho i miejsce TOKENIZATOREX w czterech wariantach liczenia](viz/09_odpornosc.png)

*Wykres 9. Bez benchmarków wynik się utrzymuje, ale przy równej wadze sesji zgodność w 32K spada z 0,95 do 0,49. Linie to przedziały 95%; pokazują tylko zmienność doboru sesji. n = 319 sesji (119 bez EN-BENCH); źródło: [viz/dane/09_odpornosc.csv](viz/dane/09_odpornosc.csv) (odcisk 5009db7ebc6e). Wersja wektorowa: [SVG](viz/09_odpornosc.svg).*

## Wyniki

### Czy tablica przewiduje ślady?

| Klasa | n wspólnych | rho | Przedział 95% |
|---|---:|---:|---:|
| 32K | 16 | 0,946 | [0,801; 0,949] |
| 64K | 15 | 0,771 | [0,757; 0,782] |
| 128K | 21 | 0,765 | [0,739; 0,794] |
| 256K | 7 | 0,929 | [0,929; 0,964] |
| poza | 11 | 0,845 | [0,809; 0,891] |

Przy liczeniu z bajtów tablica dobrze przewiduje kolejność w klasie 32K i, przy małym n=7,
w klasie 256K. Słabiej przewiduje klasy 64K i 128K. Zgodność w 32K zależy od wagi
sesji (sekcja „Źródła i ich wady”).

![Linie łączące miejsce na tablicy z miejscem na śladach, osobno w każdej klasie](viz/03_tablica_do_sladow.png)

*Wykres 3. Przy liczeniu z bajtów tablica najlepiej zgadza się ze śladami w klasie 32K, słabiej w 64K i 128K. Naszych 16k, 24k, 64k i 128k nie ma jeszcze na tablicy, więc nie ma ich na wykresie. n = 70 tokenizerów obecnych na tablicy; źródło: [viz/dane/03_tablica_do_sladow.csv](viz/dane/03_tablica_do_sladow.csv) (odcisk dda0fd1aa085). Wersja wektorowa: [SVG](viz/03_tablica_do_sladow.svg).*

Największe awanse i spadki (tablica → ślady, wersja główna):

- 32K: awans `bielik-11b-v2.6` o 2 miejsca; spadek `bielik-1.5b-v3.0` o 5.
- 64K: awans `pOnczek-v1-64k` o 5; spadek `slayer-tokenizer-v11.1-64k-pathpiece` o 6.
- 128K: awans `pOnczek-early-128k` o 8; spadek `HIP-BEAT` o 10.
- 256K: tylko ruchy o 1 miejsce (`slayer-tokenizer-v10-256k-pathpiece`
  i `HIP-BEAT-256k` w górę; `CILLM-Splot-Multi-256K` i `HIP-tokenizer` w dół).
- poza: awans `pOnczek-96k` o 4; spadki o 2 (`ania-tok200k`, `polish-gpt2-medium`).

### Ranking w klasach

![Słupki: bajty na token 81 tokenizerów w pięciu grupach według rozmiaru słownika](viz/01_ranking_klas.png)

*Wykres 1. W 64K i 128K prowadzi indor, a TOKENIZATOREX jest na końcu stawki. Przedziały pierwszych miejsc zachodzą na siebie, więc różnice w czołówce są niepewne. n = 319 sesji, 81 tokenizerów; źródło: [viz/dane/01_ranking_klas.csv](viz/dane/01_ranking_klas.csv) (odcisk c5f69a1cb349). Wersja wektorowa: [SVG](viz/01_ranking_klas.svg).*

![Mapa cieplna: bajty na token według tokenizera i rodzaju tekstu](viz/02_mapa_ciepla.png)

*Wykres 2. Największe różnice są na kodzie: najlepszy tokenizer mieści w tokenie 2,7 raza więcej bajtów niż najsłabszy. Pokazane: 5 najlepszych, 5 najsłabszych i wszystkie nasze; pełna mapa jest w [załączniku](viz/02b_mapa_ciepla_pelna.png). n = 6903 segmenty, w tym kod 54 i ścieżki 33; źródło: [viz/dane/02_mapa_ciepla.csv](viz/dane/02_mapa_ciepla.csv) (odcisk 9ea8f08bf9ed). Wersja wektorowa: [SVG](viz/02_mapa_ciepla.svg).*

### TOKENIZATOREX 2.2 na śladach

TOKENIZATOREX 2.2 wypada na śladach słabo w klasach 64K i 128K.
W klasie 64K lossless jest ostatni: 21. miejsce na 21 tokenizerów,
2,369 bajta/token przy najlepszym wyniku 3,448. Różnica wobec 19 z 20 rywali
jest istotna statystycznie (przedział różnicy wyklucza 0).
W klasie 128K lossless jest 20. na 23, z wynikiem 2,541.
Jest istotnie gorszy od 16 rywali i istotnie lepszy tylko od jednego
(`CILLM-Splot-PL-128K`). W klasie 32K jest w środku stawki:
7. miejsce na 17 (wersja 32k-lossless jest 8.). Obie wersje mają
niemal ten sam wynik (2,239 bajta/token), więc stoją obok siebie.

| Wariant | Całość | Kod | Ścieżki | Polska proza |
|---|---|---|---|---|
| 2.2-32k (32K) | 7/17 | 14/17 | 14/17 | 3/17 |
| 2.2-32k-lossless | 8/17 | 15/17 | 15/17 | 4/17 |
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

![Słupki: TOKENIZATOREX jako procent najlepszego wyniku w klasie dla sześciu rodzajów tekstu](viz/11_tokenizatorex_profil.png)

*Wykres 11. TOKENIZATOREX 2.2 jest najbliżej czołówki na prozie, a najdalej na kodzie. „Proza” obejmuje tu wszystkie języki, dlatego wynik jest niższy niż na samej polskiej prozie. n = 6903 segmenty; źródło: [viz/dane/11_tokenizatorex_profil.csv](viz/dane/11_tokenizatorex_profil.csv) (odcisk 133383ffa954). Wersja wektorowa: [SVG](viz/11_tokenizatorex_profil.svg).*

![Wykres punktowy: wynik na polskiej prozie wobec wyniku na JSON wywołań narzędzi](viz/04_proza_vs_json.png)

*Wykres 4. Dobra polska proza nie gwarantuje dobrego JSON: nasze tokenizery są mocniejsze w prozie. Punkty nad linią wypadają lepiej w prozie niż w JSON. n = 81 tokenizerów; źródło: [viz/dane/04_proza_vs_json.csv](viz/dane/04_proza_vs_json.csv) (odcisk 2c872244f47d). Wersja wektorowa: [SVG](viz/04_proza_vs_json.svg).*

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

![Mapa cieplna: odsetek segmentów odtworzonych z błędem](viz/06_roundtrip.png)

*Wykres 6. 68 z 81 tokenizerów odtwarza tekst bez błędu; trzy Bieliki psują połowę segmentów, głównie JSON. Na mapie jest tylko 13 tokenizerów, które mają błędy. n = 6903 segmenty; źródło: [viz/dane/06_roundtrip.csv](viz/dane/06_roundtrip.csv) (odcisk 2a22024cab24). Wersja wektorowa: [SVG](viz/06_roundtrip.svg).*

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

## Co działa, a co nie

Wszystkie liczby to bajty na token na śladach (wersja główna, postać „tekst”).
Porównania par i kroki słownika: `wyniki/pary.csv`. W nawiasach przedział 95% różnicy.

**Rodzaj algorytmu.** PathPiece wygrywa ze zwykłym BPE z tej samej serii
w każdej z czterech zmierzonych par (v10 32K oraz v11.1 64K, 96K i 128K),
za każdym razem o 1,6%. Przy 64K różnica to 0,049 [0,042; 0,057].
Zysk jest mały, ale powtarza się w każdym rodzaju segmentu.
SuperBPE v11.1 32K daje wynik o 5,3% niższy niż BPE v10 32K
(−0,154 [−0,174; −0,132]); na samym kodzie różnica jest w granicach rozrzutu.
Ta para różni się też wersją, więc nie jest to czyste porównanie algorytmów.
To porównanie kompresji, a nie jakości modeli (patrz „Mniej tokenów nie znaczy
lepszy model” i „Ograniczenia”).

**Rozmiar słownika.** Większy słownik pomaga, ale coraz mniej:

| Rodzina | Krok | Całe ślady | Polska proza |
|---|---|---:|---:|
| pOnczek v3 | 32K → 64K | +9,2% | +9,3% |
| pOnczek v3 | 64K → 128K | +7,0% | +8,7% |
| slayer v11.1 BPE | 64K → 96K | +4,7% | +5,9% |
| slayer v11.1 BPE | 96K → 128K | +2,4% | +3,3% |
| slayer v10 PathPiece | 32K → 128K | +18,1% | +20,8% |
| slayer v10 PathPiece | 128K → 256K | +5,9% | +6,8% |

Sam duży słownik nie wystarcza. `pOnczek-v3-32k` (3,062) wyprzedza na śladach
10 z 23 tokenizerów klasy 128K, w tym nasz TOKENIZATOREX 2.2 128K (2,541).

![Góra: różnica między algorytmami; dół: wynik rodzin tokenizerów według rozmiaru słownika](viz/12_algorytm_i_slownik.png)

*Wykres 12. PathPiece daje około 1,6% zysku nad BPE; większy słownik daje więcej, ale coraz mniej na krok. To kompresja, a nie jakość modelu (patrz „Ograniczenia”, projekt Marin). n = 319 sesji; źródło: [viz/dane/12_algorytm_i_slownik.csv](viz/dane/12_algorytm_i_slownik.csv) (odcisk a83af5df856b). Wersja wektorowa: [SVG](viz/12_algorytm_i_slownik.svg).*

![Dwa wykresy punktowe: rozmiar słownika wobec bajtów na token i wobec kosztu uczenia](viz/05_slownik_i_koszt.png)

*Wykres 5. Większy słownik zwykle pomaga, ale w tej samej klasie różnice między tokenizerami są duże. Koszt liczymy wzorem z tablicy, z głowicą rosnącą ze słownikiem; to szacunek, a nie rachunek. n = 81 tokenizerów; źródło: [viz/dane/05_slownik_i_koszt.csv](viz/dane/05_slownik_i_koszt.csv) (odcisk 2d96edb06757). Wersja wektorowa: [SVG](viz/05_slownik_i_koszt.svg).*

**Gdzie tokenizery się różnią.** W klasach 64K i 128K najbardziej na kodzie:
najlepszy wynik jest 2,03 razy wyższy od najsłabszego. W klasie 64K
na polskiej prozie ten stosunek to tylko 1,26 (`wyniki/rozrzut_segmentow.csv`).
Kod to jednak tylko 54 segmenty.

**Bezstratność.** 68 z 81 tokenizerów odtwarza wszystko. Nasze wersje
`16k`, `24k` i `32k` psują 10 z 6094 różnych tekstów. W 7 z nich jest twarda spacja
(NBSP), którą zamieniają na zwykłą. Każdy tekst z NBSP wraca zmieniony.
Tabulatory nie są tu problemem: z 52 tekstów z tabulatorem wraca bez zmian 51
(`wyniki/powrot_przyczyny.csv`).
Wersja 32k-lossless nie ma tej wady i kompresuje tak samo.

**TOKENIZATOREX 2.2.** Mocny tylko na polskiej prozie, i to w klasie 32K
(3. miejsce na 17). Na kodzie i ścieżkach jest ostatni w klasach 64K i 128K,
a w całości 21. na 21 i 20. na 23. Powiększanie słownika tego nie naprawia:
krok 32K → 64K daje 5,8%, a u pOnczka 9,2%. Możliwa przyczyna: nasz tokenizer
tnie tekst na każdej kropce i dwukropku, a tych w kodzie i ścieżkach jest dużo.
Nie zmierzyliśmy tego osobno. Do pracy agentów go nie polecamy.

**Czy wystarczy tablica.** Do wstępnego wyboru tak, do ostatecznego nie. W klasie 32K zgodność jest
wysoka (rho 0,946), ale tylko wtedy, gdy przeważają długie polskie sesje; przy równej wadze sesji spada do 0,491.
W klasach 64K i 128K (0,771 i 0,765) tablica daje tylko ogólny obraz, a pojedynczy tokenizer może zmienić
miejsce nawet o 10. Przed wyborem warto zmierzyć własne ślady.

### Mniej tokenów nie znaczy lepszy model

SlayerLab wytrenował trzy modele po ok. 250 mln parametrów, które różnią się tylko tokenizerem
(TOK-AB-250M). Zmierzyliśmy te tokenizery na śladach. Wariant A używa
pliku identycznego ze `Slayer1B-1.10` (ta sama suma SHA-256, `wyniki/tokab.csv`). B i C nie ma na tablicy,
dlatego nie wchodzą do rankingu 81. W klasie 32K zajęłyby 4. i 3. miejsce na 19.

| Wariant | Tokenizer | Ślady: bajty/token | BPB polski | BPB angielski | BPB kod | BPB agent |
|---|---|---:|---:|---:|---:|---:|
| A | Slayer1B | 2,573 | 1,0014 | 0,9660 | 1,2743 | 1,1623 |
| B | SuperBPE v11.1 32K | 2,770 | 1,0217 | 0,9868 | 1,4703 | 1,2704 |
| C | BPE v10 32K | 2,924 | 1,0187 | 0,9828 | 1,3333 | 1,2267 |

BPB (bity na bajt, mniej = lepiej) pochodzi z kart modeli SlayerLab, przy tej samej
liczbie bajtów uczących. C mieści na śladach o 13,6% więcej bajtów w tokenie
niż A, a mimo to najlepiej przewiduje tekst model A. Autorzy zaznaczają,
że to jedno ziarno losowe, małe modele i tokenizer A dopasowany do podobnych danych,
a kod i teksty agentów były poza rozkładem uczącym. Nasz ranking mówi więc o koszcie i długości
kontekstu, a nie o jakości modelu.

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

![Słupki: liczba stron polskiej prozy w oknie 128K dla wybranych tokenizerów](viz/08_strony_w_oknie.png)

*Wykres 8. W oknie 128K mieści się od 130 do 307 stron polskiej prozy, zależnie od tokenizera. Strona to 1800 znaków. W kodzie i JSON kolejność jest inna. n = 41 wybranych tokenizerów; źródło: [viz/dane/08_strony_w_oknie.csv](viz/dane/08_strony_w_oknie.csv) (odcisk 2ac71ced95ff). Wersja wektorowa: [SVG](viz/08_strony_w_oknie.svg).*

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

- Mierzymy kompresję (bajty na token), a nie jakość modelu. Mniej tokenów nie musi
  oznaczać lepszego modelu. W projekcie Marin SuperBPE zapisywał ten sam tekst
  przy użyciu o 17–21% mniej tokenów niż tokenizer Llama 3. Mimo to przy dłuższym treningu modele
  z SuperBPE 128K miały o 1,9–2,7% wyższe, czyli gorsze, bity na bajt
  w siedmiu zbiorach tekstów angielskich i kodu. Mniejszy SuperBPE 64K miał
  przy krótkim treningu wynik o 0,8% lepszy w mierze uwzględniającej koszt użycia modelu
  ([„SuperBPE w projekcie Marin”](https://huggingface.co/blog/cpral/superbpe-w-projekcie-marin-czy-mniej-tokenw-oznacz),
  17.12.2026; [opis eksperymentu](https://github.com/marin-community/marin/pull/6916)).
  Nasze wyniki mówią, ile tekstu mieści się w tokenach na śladach,
  a nie który tokenizer da lepszy model.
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
- Wynik dla klasy 32K nie jest odporny na sposób ważenia sesji (rho 0,946 wobec 0,491).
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
- `wyniki/pary.csv`, `wyniki/rozrzut_segmentow.csv`, `wyniki/powrot_przyczyny.csv`
  i `wyniki/tokab.csv` — dane do sekcji
  „Co działa, a co nie”.
- `wyniki/odpornosc_rho.csv`, `wyniki/odpornosc_miejsca.csv`, `wyniki/tkx_profil.csv`
  i `wyniki/zrodla_podtypy.csv` — dane do sekcji „Źródła i ich wady” i wykresów 9–11.
- `wyniki/licencje.csv` — licencja każdego z 81 tokenizerów; opis w `LICENSES.md`.
- `viz/` — 12 wykresów i pełna mapa cieplna (PNG i SVG). Liczby każdego wykresu
  są w `viz/dane/` pod tą samą nazwą.
- `kod/` — `mierz.py`, `co_dziala.py`, `przelicz.py`, `tabele.py`, `strony.py`, `odpornosc.py`,
  `wykresy.py`, `licencje.py`
  i `requirements.txt`.

