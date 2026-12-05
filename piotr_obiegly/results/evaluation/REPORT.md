# Wyniki eksperymentu BPE A/B

Ocena UTC: 2026-12-05T09:43:56.643088+00:00

A: teksty ogólne (Wikipedia i Wikinews). B: ten sam rdzeń, z około 4,14% budżetu bajtów zastąpionym dokumentacją Ethereum.

## Główne wyniki — słownik 4096

- **H1: wsparcie hipotezy.** Względna poprawa fertility B na Ethereum: **5.404%**, 95% CI [4.503%; 6.297%]. Dodatnia wartość oznacza mniej tokenów w B.
- **H2: wsparcie hipotezy.** Różnica średniej kary za inną wielkość liter B − A: **0.333 tokena**, 95% CI [0.065; 0.624]. Kara A: 0.194; B: 0.527.

## Fertility i kompresja

Fertility = suma tokenów / suma słów (`str.split()`). Bajty/token = suma bajtów UTF-8 / suma tokenów. Dokumenty kodowane osobno, bez dodawania separatorów i tokenów specjalnych.

| Słownik | Źródło | n | Fertility A | Fertility B | Poprawa B (%) | 95% CI (%) | Bajty/token A | Bajty/token B |
|---:|---|---:|---:|---:|---:|---|---:|---:|
| 512 | ethereum | 23 | 4.3376 | 4.2943 | 0.999 | [0.722; 1.211] | 1.8594 | 1.8781 |
| 512 | wikipedia | 380 | 4.3911 | 4.4059 | -0.338 | [-0.459; -0.211] | 1.7822 | 1.7762 |
| 512 | wikinews | 882 | 4.1434 | 4.1583 | -0.359 | [-0.442; -0.282] | 1.8630 | 1.8563 |
| 512 | general | 1262 | 4.2665 | 4.2813 | -0.348 | [-0.422; -0.274] | 1.8217 | 1.8154 |
| 512 | all | 1285 | 4.2741 | 4.2827 | -0.202 | [-0.302; -0.098] | 1.8258 | 1.8221 |
| 1024 | ethereum | 23 | 3.5580 | 3.5438 | 0.398 | [0.010; 0.768] | 2.2668 | 2.2759 |
| 1024 | wikipedia | 380 | 3.5924 | 3.6168 | -0.680 | [-0.804; -0.539] | 2.1785 | 2.1637 |
| 1024 | wikinews | 882 | 3.3549 | 3.3716 | -0.497 | [-0.610; -0.388] | 2.3009 | 2.2895 |
| 1024 | general | 1262 | 3.4729 | 3.4934 | -0.591 | [-0.679; -0.502] | 2.2380 | 2.2248 |
| 1024 | all | 1285 | 3.4820 | 3.4988 | -0.483 | [-0.586; -0.378] | 2.2411 | 2.2303 |
| 2048 | ethereum | 23 | 3.0664 | 2.9890 | 2.524 | [2.029; 3.031] | 2.6302 | 2.6983 |
| 2048 | wikipedia | 380 | 3.0444 | 3.0637 | -0.636 | [-0.841; -0.461] | 2.5706 | 2.5544 |
| 2048 | wikinews | 882 | 2.8235 | 2.8439 | -0.724 | [-0.840; -0.609] | 2.7339 | 2.7143 |
| 2048 | general | 1262 | 2.9332 | 2.9531 | -0.678 | [-0.794; -0.568] | 2.6497 | 2.6319 |
| 2048 | all | 1285 | 2.9475 | 2.9570 | -0.321 | [-0.505; -0.130] | 2.6475 | 2.6391 |
| 4096 | ethereum | 23 | 2.6866 | 2.5414 | 5.404 | [4.503; 6.297] | 3.0020 | 3.1735 |
| 4096 | wikipedia | 380 | 2.6153 | 2.6432 | -1.067 | [-1.370; -0.697] | 2.9924 | 2.9608 |
| 4096 | wikinews | 882 | 2.3935 | 2.4203 | -1.118 | [-1.257; -0.974] | 3.2250 | 3.1894 |
| 4096 | general | 1262 | 2.5037 | 2.5310 | -1.091 | [-1.283; -0.872] | 3.1043 | 3.0708 |
| 4096 | all | 1285 | 2.5233 | 2.5321 | -0.350 | [-0.734; 0.058] | 3.0926 | 3.0818 |

General łączy Wikipedię i Wikinews; all obejmuje wszystkie trzy źródła. Nie są to dodatkowe niezależne zbiory.

## Wielkość liter

| Słownik | Kara A | Kara B | B − A | 95% CI | Wniosek |
|---:|---:|---:|---:|---|---|
| 512 | -0.0878 | -0.0394 | 0.0484 | [0.0000; 0.1129] | wynik nierozstrzygający |
| 1024 | 0.0269 | 0.0591 | 0.0323 | [-0.0484; 0.1129] | wynik nierozstrzygający |
| 2048 | 0.3190 | 0.2401 | -0.0789 | [-0.3280; 0.2222] | wynik nierozstrzygający |
| 4096 | 0.1935 | 0.5269 | 0.3333 | [0.0645; 0.6237] | wsparcie hipotezy |

31 terminów ASCII i trzy konteksty zamrożono przed treningiem. Usunięto powtarzające się warianty pisowni; wariant referencyjny nie wchodzi do średniej kary. Najpierw średnia wariantów i kontekstów w terminie, następnie równa waga terminów.

## Tokenizery odniesienia

- cl100k_base: wykonano na tych samych dokumentach, `encode_ordinary`, bez narzutu czatu, BOS/EOS i interpretowania znaczników specjalnych.
- o200k_base: wykonano na tych samych dokumentach, `encode_ordinary`, bez narzutu czatu, BOS/EOS i interpretowania znaczników specjalnych.

| Tokenizer | Źródło | Fertility | Bajty/token |
|---|---|---:|---:|
| cl100k_base | ethereum | 2.6690 | 3.0218 |
| cl100k_base | wikipedia | 2.9265 | 2.6742 |
| cl100k_base | wikinews | 2.7320 | 2.8255 |
| cl100k_base | general | 2.8286 | 2.7477 |
| cl100k_base | all | 2.8115 | 2.7756 |
| o200k_base | ethereum | 2.2815 | 3.5350 |
| o200k_base | wikipedia | 2.5929 | 3.0182 |
| o200k_base | wikinews | 2.3701 | 3.2569 |
| o200k_base | general | 2.4808 | 3.1330 |
| o200k_base | all | 2.4594 | 3.1729 |

Implementacja odniesienia: [OpenAI tiktoken](https://github.com/openai/tiktoken). Tokenizery OpenAI mają inne, znacznie większe słowniki, inne dane i pretokenizację; to punkt odniesienia, nie kontrolowane porównanie treningów.

## Rozmiar słownika

W badanym zakresie rekomendujemy 4096, jeśli celem jest minimalizacja liczby tokenów na tych zbiorach. Każdy większy słownik jest rozszerzeniem reguł mniejszego, więc liczba tokenów nie może wzrosnąć przy tym sposobie kodowania. Sam spadek fertility nie dowodzi optymalności 4096: nie badano większych słowników, kosztu modelu językowego ani jakości jego odpowiedzi.

Dla testów ogólnych wybór A daje krótsze sekwencje; dla odłożonego Ethereum wybór B daje krótsze sekwencje. Łączna metryka all zależy od proporcji źródeł i nie jest uniwersalnym rankingiem tych tokenizerów.

Czas treningu według logu podanego przez użytkownika: A 5,18 h, B 4,88 h, razem około 10,06 h. To wartości zaokrąglone z logu, a nie odtworzony pomiar oceny.

## Walidacja i odtwarzalność

- 3008 porównań pełnych sekwencji tokenów z `working.encode`, w tym wszystkie zdania prób wielkości liter, próbki trzech źródeł i 80 losowych treningów testowych.
- Wszystkie 1285 dokumentów odtwarzają się bajt w bajt po kodowaniu i dekodowaniu każdym z ośmiu tokenizerów A/B.
- Sprawdzono rozmiary słowników, ciągłość ID, zależności scaleń, zgodność mniejszych słowników z prefiksami większych, sumy SHA-256 wejść i rozłączność testu z treningiem po ID i pełnym tekście.
- Sparowany bootstrap: 2000 replik, seed 42, przedziały percentylowe 95%. H1: losowanie dokumentów z powtórzeniami w obrębie źródła. H2: losowanie terminów z powtórzeniami. Dla każdej komórki inicjalizujemy RNG tym samym seedem.
- Główne testy H1/H2 dotyczą 4096; inne rozmiary i źródła są opisowe, bez korekty na wielokrotne porównania.
- Czasy kodowania obejmują pełne kodowanie, dekodowanie i sprawdzenie odtworzenia; nie należy ich traktować jako czystego benchmarku szybkości ani porównywać bezpośrednio z czasem treningu.

## Ograniczenia

Test Ethereum obejmuje tylko 23 dokumenty. Źródła i dokumenty nie są niezależną reprezentacją całej polszczyzny ani całego Web3. Wspólne fragmenty i bliskie duplikaty nie zostały całkowicie wykluczone. Bootstrap nie usuwa tych ograniczeń. Test H2 to próby syntetyczne. Wyniki dotyczą kompresji tokenizacji, nie jakości wytrenowanego LLM.

## Pliki i ponowne uruchomienie

- `evaluation.json`: komplet metryk, CI, status baseline, wersje i sumy kontrolne.
- `per_document.csv`, `metrics.csv`, `h1.csv`: liczniki i agregaty dokumentów.
- `case_probes.csv`, `case_terms.csv`, `h2.csv`: próby wielkości liter i agregaty.
- `token_lengths.csv`: histogram typów słownika i częstości tokenów w teście, według długości w bajtach.
- `fertility.svg`, `token_lengths.svg`: wykresy, jeśli dostępny jest matplotlib.

Z katalogu projektu: `python evaluate_bpe.py`. Wymagany numpy; opcjonalnie tiktoken oraz matplotlib. Nie uruchamia ponownie treningów. Aby uzupełnić samo porównanie z OpenAI po pobraniu słowników: `python evaluate_bpe.py --baselines-only`.
