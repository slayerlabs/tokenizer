# Polski tokenizer BPE: koszt i korzyść specjalizacji Web3

**Eksperyment A/B | 5 grudnia 2026 | kurs LLM od zera**

Dodatek dokumentacji Ethereum do korpusu treningowego zmniejszył liczbę tokenów na odłożonych tekstach Ethereum o **5,40%** przy słowniku 4096, kosztem **1,09% więcej tokenów** na tekstach ogólnych. Zwiększył również średni koszt odejścia od ustalonej pisowni terminów Web3 o **0,33 tokena**. Obie wcześniej postawione hipotezy uzyskały wsparcie w przyjętym protokole. Wyniki opisują tokenizację i kompresję tekstu; nie są pomiarem jakości modelu językowego.

## 1. Korpus i kontrolowane porównanie

**Domena.** Badam polskie teksty encyklopedyczne, wiadomości i dokumentację Ethereum/Web3. Wikipedia oraz Wikinews zapewniają dwa różne rodzaje tekstów redagowanych. Nie traktuję ich jako reprezentacji całej polszczyzny: brakuje m.in. rozmów, forów i transkrypcji mowy. Dokumentacja Ethereum pozwala zbadać koszt specjalizacji przy niezmienionym budżecie danych.

**Źródła i licencje.** Wikipedia PL i Wikinews PL pochodzą ze zbioru [SlayerLab/polish-dynaword, wersja v0.2.6](https://huggingface.co/datasets/SlayerLab/polish-dynaword/tree/v0.2.6). Polską dokumentację pobrano z [ethereum/ethereum-org-website](https://github.com/ethereum/ethereum-org-website/tree/003088abda046e0efd476b4f137c5903bd06d5d1/public/content/translations/pl), commit `003088abda046e0efd476b4f137c5903bd06d5d1`. Metadane rekordów Wikipedii wskazują CC BY-SA 3.0/4.0, Wikinews - warianty CC BY, a dokumentacji Ethereum - CC BY 4.0. Domyślne zasady dla treści niebędących kodem podaje [ethereum.org](https://ethereum.org/terms-of-use/). Zachowano autorów, oznaczenia licencji i pochodzenie poszczególnych dokumentów; mieszanych oznaczeń nie sprowadzano do jednej licencji całego korpusu.

**Czyszczenie i podział.** Usunięto pozostałości szablonów, przypisów, mediów i znaczników wiki; odrzucono 6 dokumentów Wikipedii i 19 Wikinews z nierozwiązanym markupem. Z Markdownu Ethereum usunięto frontmatter, obrazy, adresy odsyłaczy i bloki kodu, zachowując tekst odsyłaczy oraz kod inline. Odfiltrowano puste i niespełniające heurystyki języka polskiego strony Ethereum. Tekst znormalizowano do NFC i LF, ujednolicono spacje oraz puste linie. Deduplikacja po SHA-256 oczyszczonego tekstu nie znalazła dokładnych duplikatów w zebranej próbce. Nie wykonywano pełnego usuwania bliskich duplikatów.

Przynależność całych dokumentów do treningu lub testu ustalał hash treści z seedem 42; dobór kończono według budżetów źródeł. Test zawiera **1285 dokumentów i 2 250 489 bajtów tekstu UTF-8**. Ponownie sprawdzono brak wspólnych ID oraz identycznych pełnych tekstów z treningiem.

| Źródło | Tekst w treningu A, MB | Tekst w treningu B, MB | Dokumenty testowe |
|---|---:|---:|---:|
| Wikipedia | 34,964 | 33,623 | 380 |
| Wikinews | 19,974 | 19,044 | 882 |
| Ethereum | 0 | 2,274 | 23 |

MB oznacza 1 000 000 bajtów. Wartości w tabeli dotyczą samego tekstu, bez separatorów. Każde gotowe wejście A/B ma dokładnie **54 998 923 bajty** z separatorami, a sam tekst w każdym przekracza wymagane 50 MB. Wspólny rdzeń zawiera 28 811 pełnych dokumentów. W A dodatek tworzą dalsze teksty ogólne, w B zastępują je 192 dokumenty Ethereum, bez powielania. Udział dodatku w wejściu B wynosi około **4,14%**. Dla wyrównania bajtów przycięto na granicy UTF-8 koniec jednego dokumentu w A.

**Przewidywanie przed treningiem.** Dodatek Ethereum powinien skrócić zapis nowych tekstów tej domeny (H1) i zwiększyć premię dla referencyjnej wielkości liter w terminach Web3 (H2). Kontrolowano algorytm, rozmiar słownika, wspólny rdzeń i budżet bajtów; zmieniał się skład końcowego dodatku. Źródła ogólne same mogą zawierać treści o blockchainie.

## 2. Rozmiar słownika i metryki

Użyto bajtowego BPE z `working.py`, z 256 tokenami bazowymi. Dla A i B wykonano po jednym treningu do **4096** tokenów. Słowniki **512, 1024 i 2048** odtworzono z prefiksów tej samej listy scaleń. Zakres ustalono przed pomiarami jakości, po benchmarku czasu, zachowując prostą implementację warsztatową. Czasy z logu autora: A **5,18 h**, B **4,88 h**.

Każdy dokument testowy kodowano osobno. **Fertility** to suma tokenów podzielona przez sumę słów wyznaczonych przez `str.split()`, a **kompresja** to suma bajtów UTF-8 podzielona przez sumę tokenów. Nie uśredniano bez ważenia ilorazów poszczególnych dokumentów.

| Słownik | Fertility A | Fertility B | Bajty/token A | Bajty/token B |
|---:|---:|---:|---:|---:|
| 512 | 4,274 | 4,283 | 1,826 | 1,822 |
| 1024 | 3,482 | 3,499 | 2,241 | 2,230 |
| 2048 | 2,947 | 2,957 | 2,648 | 2,639 |
| 4096 | 2,523 | 2,532 | 3,093 | 3,082 |

*Tabela: cały test, 1285 dokumentów. Mniejsza fertility i większa liczba bajtów/token oznaczają krótsze sekwencje dla tego samego tekstu.*

![Fertility A i B dla czterech rozmiarów słownika, osobno według źródła.](report_assets/fertility.png)

![Histogram długości tokenów w bajtach: liczba typów w słowniku, osobno dla A i B oraz każdego rozmiaru.](report_assets/token_lengths.png)

Najwięcej typów w obu słownikach 4096 ma długość 3 bajtów. Token jest ciągiem bajtów, więc nie musi samodzielnie tworzyć poprawnego znaku UTF-8 ani odpowiadać słowu. Sprawdzono jednak bezstratne odtworzenie każdego dokumentu testowego przez wszystkie osiem tokenizerów.

**Punkt odniesienia OpenAI.** Na tych samych dokumentach użyto `tiktoken 0.13.0`, metody `encode_ordinary`, bez narzutu czatu i tokenów BOS/EOS.

| Tokenizer | Fertility Ethereum | Fertility tekstów ogólnych |
|---|---:|---:|
| A, 4096 | 2,687 | 2,504 |
| B, 4096 | 2,541 | 2,531 |
| cl100k_base | 2,669 | 2,829 |
| o200k_base | 2,282 | 2,481 |

B zużywa na Ethereum o **4,78% mniej tokenów niż cl100k_base**, ale o **11,39% więcej niż o200k_base**. Tokenizery OpenAI mają inne dane, pretokenizację i znacznie większe słowniki. To odniesienie kompresji na wybranym teście, nie kontrolowane porównanie metod ani dowód przewagi w jakości LLM.

## 3. H1: czy dodatek Ethereum poprawia tokenizację nowych tekstów Web3?

**Hipoteza.** B osiągnie niższą fertility niż A na odłożonych dokumentach Ethereum.

**Metoda.** Główny pomiar ustalono dla słownika 4096. Poprawa to `100 × (F_A − F_B) / F_A`. Wyznaczono percentylowy 95% przedział ze sparowanego bootstrapu: 2000 losowań dokumentów z powtórzeniami, seed 42. A i B zawsze oceniano na tych samych wylosowanych dokumentach. Jednostką losowania był dokument, a nie token.

**Wynik.** Na 23 dokumentach Ethereum A wygenerował **83 037**, a B **78 550 tokenów**. Poprawa wynosi **5,40%**, z 95% CI **[4,50%; 6,30%]**. Dla pozostałych słowników poprawa wyniosła: 512 - **1,00%**, 1024 - **0,40%**, 2048 - **2,52%**; nie rośnie więc monotonicznie w całym zakresie.

**Koszt specjalizacji.** Przy 4096 B wygenerował więcej tokenów na Wikipedii o **1,07%**, na Wikinews o **1,12%**, a na obu źródłach ogólnych łącznie o **1,09%**. Na całym mieszanym teście B ma o **0,35% więcej tokenów**; przedział względnej poprawy **[−0,73%; 0,06%]** obejmuje zero.

**Wniosek.** Wynik wspiera H1 w badanej domenie i próbie. Niewielka zamiana danych wystarczyła, by poprawić kompresję dokumentacji Ethereum, ale towarzyszy jej koszt na tekstach ogólnych. Nie ma podstaw, aby uznać B za uniwersalnie lepszy tokenizer. Następny test powinien objąć niezależne polskie źródło Web3 spoza ethereum.org, aby sprawdzić przenoszenie korzyści poza styl i terminologię tego serwisu.

## 4. H2: czy dodatek zwiększa koszt wariantów wielkości liter?

**Hipoteza.** B silniej premiuje ustaloną pisownię referencyjną terminów Web3, zwiększając średni koszt innych wariantów wielkości liter.

**Metoda.** Przed treningiem zamrożono 31 terminów ASCII i trzy polskie konteksty zdaniowe w `data/case_probes.json`. Dla każdego terminu utworzono unikalne warianty referencyjny, `lower`, `upper` i `title`. Kara to liczba tokenów całego zdania z wariantem minus liczba tokenów zdania referencyjnego. Wariant referencyjny wyłączono ze średniej kary. Najpierw uśredniano po kontekstach i wariantach w terminie, następnie nadawano równą wagę terminom. Sparowany bootstrap obejmował 2000 losowań terminów, seed 42.

**Wynik.** Przy 4096 średnia kara wyniosła **0,194 tokena w A** oraz **0,527 tokena w B**. Efekt B − A to **+0,333 tokena**, 95% CI **[0,065; 0,624]**. Dla trzech mniejszych słowników przedziały efektu obejmują zero. Efekt nie jest jednakowy dla wszystkich terminów: przykładowo różnica kary dla `Ethereum` wynosi +3 tokeny, a dla `DeFi` i `NFT` - zero. To ilustracje; główny wynik uwzględnia wszystkie 31 terminów.

**Wniosek.** Wynik wspiera H2 dla słownika 4096 i zamrożonego zestawu prób. Jest zgodny z wyjaśnieniem, że częsta pisownia referencyjna zyskuje korzystniejsze scalenia, ale sam pomiar nie izoluje tego mechanizmu. Nie dowodzi też, że wszystkie warianty pisowni są droższe: kara może być zerowa albo ujemna. Następny eksperyment mógłby kontrolować częstość poszczególnych wariantów w treningu przy stałym budżecie danych. Byłoby to nowe badanie, odrębne od obecnego wyniku.

## 5. Rzetelność, ograniczenia i odtworzenie

Ocena sprawdzała sumy SHA-256 danych, zależności i ID scaleń, prefiksy słowników oraz bezstratne odtworzenie wszystkich tekstów. Kodowanie przyspieszono w skrypcie oceny bez zmiany treningu; pełne sekwencje tokenów zgodziły się z `working.encode` w **3008 porównaniach**, obejmujących próbki źródeł, wszystkie próby H2 i losowe małe modele.

Najważniejsze ograniczenia to **23 dokumenty testowe Ethereum**, jedno źródło domenowe, redagowany charakter tekstów ogólnych i brak pełnego usuwania bliskich duplikatów. Bootstrap nie usuwa tych ograniczeń. H2 jest testem syntetycznym. Główne wnioski odnoszą się do wcześniej wskazanego rozmiaru 4096; inne rozmiary i porównania źródeł są opisowe, bez korekty na wielokrotne porównania.

Plan i przewidywania zapisano w `EXPERIMENT_PLAN.md`. Pochodzenie, wersje źródeł i licencje dokumentują `data/corpus_manifest.json`, `data/*_stats.json` oraz `data/ab_documents.jsonl`; porównanie A/B opisuje `data/ab_manifest.json`. Metryki, bootstrap i wersje środowiska są w `results/evaluation/evaluation.json`; szczegółowe liczniki i próby znajdują się w CSV tego samego katalogu. Osiem tokenizerów zapisano w `artifacts/`.

Odtworzenie oceny z katalogu projektu, przy istniejących danych i tokenizerach:

```bash
python -m pip install -r requirements-evaluation.txt
python evaluate_bpe.py
```

Pomiar korzysta z istniejących artefaktów; nie uruchamia ponownie treningów. Podsumowanie generowane przez skrypt znajduje się w `results/evaluation/REPORT.md`, a niniejszy raport jest osobnym opracowaniem końcowym. Implementacja tokenizerów odniesienia: [OpenAI tiktoken](https://github.com/openai/tiktoken).

---

**Autor: Piotr Obiegły**  
**LinkedIn:** [linkedin.com/in/piotr-obiegly](https://www.linkedin.com/in/piotr-obiegly/)

**Autorstwo i udział AI.** Podstawową implementację tokenizera BPE w `working.py`, opartą na materiale warsztatowym, napisałem w około **95% ręcznie**. Jest to mój przybliżony szacunek udziału pracy własnej w tej części kodu. Pozostałe elementy projektu - przygotowanie danych, dopracowanie protokołu, skrypty oceny, walidacja, wykresy i opracowanie raportu - powstały ze **znacznym wsparciem narzędzi AI**. Deklaracja 95% dotyczy podstawowego tokenizera, nie całego projektu.
