# Licencje

Nie publikujemy żadnych danych źródłowych; wszystkie publikowane pliki to nasze liczby zbiorcze, kod i wykresy.

| Źródło lub artefakt | Licencja | Jak użyte | Link |
|---|---|---|---|
| Nasz kod (`kod/`) | Apache-2.0 | publikowany | [LICENSE](https://www.apache.org/licenses/LICENSE-2.0) |
| Nasze wyniki, wykresy i opis (`wyniki/`, `viz/`, `writeup.md`) | Apache-2.0 | publikowane | jak wyżej |
| Ślady pracy agentów | własne, niepublikowane | tylko liczby zbiorcze | – |
| Claw-Eval (zadania w EN-BENCH) | MIT | nasze uruchomienia benchmarku; treści zadań nie publikujemy | [claw-eval/claw-eval](https://github.com/claw-eval/claw-eval) |
| 81 tokenizerów | każdy ma własną, lista w [wyniki/licencje.csv](wyniki/licencje.csv) | pobrane tylko pliki tokenizerów, bez wag i bez `trust_remote_code`; nie rozpowszechniamy ich | repozytorium i rewizja w tej samej tabeli |
| Polska Wikipedia (129 dokumentów) | CC BY-SA 4.0; tablica podaje CC-BY-SA-3.0 / GFDL | tylko średnia: bajty na stronę; tekstów nie publikujemy | [pl.wikipedia.org](https://pl.wikipedia.org), próbka przez [SlayerLab/polish-dynaword](https://huggingface.co/datasets/SlayerLab/polish-dynaword) |
| HumanEval | MIT | kontrola, czy nasz pomiar odtwarza komórki tablicy; rewizja `7dce6050` | [openai/openai_humaneval](https://huggingface.co/datasets/openai/openai_humaneval) |
| Wyniki tablicy Slayer of Tokenizers | według repozytorium Space | porównanie miejsc, rewizja `dd45860d97b7c4c1ed0d4842c23ada51ecee4b1f` | [SlayerLab/slayer-of-tokenizers-leaderboard](https://huggingface.co/spaces/SlayerLab/slayer-of-tokenizers-leaderboard) |
| Wpis o SuperBPE w projekcie Marin | prawa autora wpisu | tylko odnośnik i liczby | [wpis](https://huggingface.co/blog/cpral/superbpe-w-projekcie-marin-czy-mniej-tokenw-oznacz) |

Data zrzutu Wikipedii jest nieustalona; wersja zrzutu: nie później niż 1.11.2026 (SlayerLab/polish-dynaword). Plik próbki pochodzi z 1.11.2026 lub wcześniej,
a jego suma SHA-256 jest w `wyniki/strona_bajty.json`.

Repozytorium nie ma pliku LICENSE. Apache-2.0 dotyczy tylko tego folderu.

## Tokenizery

| Licencja | Liczba |
|---|---:|
| apache-2.0 | 46 |
| nieznana | 23 |
| mit | 6 |
| cc-by-sa-4.0 | 2 |
| other (mixed-upstream-dataset-terms) | 2 |
| other:lfm1.0 | 1 |
| lgpl-3.0 | 1 |

„Nieznana” oznacza, że repozytorium nie ma pliku LICENSE. Dotyczy to tokenizerów
pobranych z [slayerlabs/tokenizer](https://github.com/slayerlabs/tokenizer). Nie zgadujemy.
Kontrola: `python kod/licencje.py`.
