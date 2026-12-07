# Slayer v9 (64K): czysty podział, superwordy w linii, cyfry po 3 od prawej

Byte-level BPE, **65 536 ID** (48 896 tokenów bazowych + 16 384 superwordy + 256 tokenów strukturalnych na tych samych ID co Slayer v8, 65 280–65 535). Następca Slayer v8 (`Arek/Slayer/slayer-v8-64k`).

Plik: `tokenizer.json`, SHA-256 `1136fd93…` (pełny skrót w `manifests/`). Wariant wewnętrzny: `v9-math8-pl30`.

> Liczby niżej mówią, **jak oszczędnie i jak czysto** tokenizer koduje tekst, a nie jak dobry będzie model. Test na modelu (te same bajty treningu, BPB na tych samych bajtach walidacji, 3 ziarna) jest w toku; wyniki dopiszemy tutaj.

## Co jest inaczej niż w v8

| | v8 | **v9** |
|---|---|---|
| podział tekstu | `\n` doklejane do interpunkcji (np. token `):⏎`), cyfry po 3 od lewej | **czysty podział**: nowa linia nigdy nie łączy się z interpunkcją ani z wcięciem; **cyfry po 3 od prawej** (`1|234|567`) |
| superwordy | przez etap z innym podziałem niż kodowanie | **w obrębie linii** (przez spacje i interpunkcję, nigdy przez nową linię, wcięcie ani cyfry); etap 2 na całej próbce |
| tokeny nieosiągalne z tekstu | **75** (np. `·don't`, `I'm`) | **0** (bramka builda) |
| tokeny „interpunkcja + `\n`” / „`\n` + wcięcie” | 589 / 26 | **0 / 0** |
| najdłuższy token | 41 B | 32 B |
| miks korpusu (udział bajtów) | PL 30 / EN 28 / kod 23 / mat 4 / agent 15 | **PL 30 / EN 24 / kod 23 / mat 8 / agent 15** |

Metodę podziału (czyste linie + superwordy w linii) przejęliśmy z `Ania/tok64k` (Anna Sieczka); różnice v9: korpus i miks, cyfry po 3 od prawej, wybór wariantu kryterium zapisanym przed liczbami.

## Jak wybieraliśmy (żeby nie dopasować się do testu)

- **Dev** (tu wybieramy): FLORES PL i EN, kod w 10 językach, 4 pliki agentowe (wywołania narzędzi Hermes i ToolACE, JSON, diffy), matematyka (FineMath 4+, shard 40), czat (pierwsze wypowiedzi użytkowników WildChat-1M, pliki 11–13, PL i EN).
- **Kryterium (zapisane przed liczbami wariantów):** największa średnia geometryczna bajtów na token z 6 domen, przy warunkach: 0 tokenów nieosiągalnych, round-trip bajt w bajt, kod ≥ 98% v8, PL ≥ poprzedni v9, żadna domena < 99% poprzedniego v9.
- **Testy końcowe** (oglądane raz, dla zwycięzcy): FineMath shard 50, WildChat plik 10, sesje agentów z `gangel/agent-sbx-slayer-tool-calling` (`test_ood`), bench2 z `Ania/tok64k`.
- **Rozłączność:** testy z innych plików niż korpus; walidacja testu na modelu dodatkowo odfiltrowana skanem 13-gramów.

## Wyniki: dev (bajty na token, więcej = lepiej)

| tokenizer | PL | EN | kod | agent | matma | czat | **średnia 6** | nieosiągalne | Rényi (α=2,5) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Slayer v8 | 4,991 | 5,222 | **3,721** | 4,351 | 3,894 | 4,774 | 4,457 | 75 | 0,453 |
| `Ania/tok64k` | **5,379** | 5,284 | 3,664 | 4,758 | 3,848 | 4,663 | 4,552 | 0 | 0,459 |
| `Aleksander O/pOnczek` 64K | 5,258 | 5,546 | 3,632 | 4,944 | 3,981 | **4,855** | 4,651 | 83 | 0,415 |
| **Slayer v9** | 5,259 | 5,511 | 3,657 | **4,951** | **4,148** | 4,786 | **4,673** | **0** | **0,468** |

## Wyniki: testy końcowe (oglądane raz)

| tokenizer | matma (FineMath 50) | czat PL | czat EN | sesje agentów (znaki/token) |
|---|---:|---:|---:|---:|
| Slayer v8 | 3,807 | 4,079 | 4,901 | 3,42 |
| `Ania/tok64k` | 3,718 | 4,166 | 4,738 | 3,73 |
| `Aleksander O/pOnczek` 64K | 3,949 | 4,166 | **5,018** | **4,19** |
| **Slayer v9** | **4,044** | 4,160 | 4,900 | 3,94 |

Zysk na matematyce z dev (+2,1% wobec poprzedniego wariantu v9) utrzymał się na niewidzianym shardzie (+2,0%). Sesje agentów: kontrola przyrządu, czyli tokenizer Slayer1B v6 daje tu dokładnie liczby z oryginalnej analizy (3,08 / 2,89).

**bench2 z `Ania/tok64k`** (jej `bench.py`, liczby zgodne z jej niezależnym `crosscheck.py`; dla rodziny v9 oglądany w trakcie prac, więc to test pomocniczy, nie czysty):

| tokenizer | PL | EN | kod | agent | nieosiągalne | wstrzyknięcia | MB/s (1 rdzeń) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Slayer v8 | 4,569 | 5,249 | **4,149** | 3,667 | 74 | 0/268 | 2,86 |
| **Slayer v9** | **4,773** | **5,569** | 4,027 | **4,702** | **0** | 0/268 | 3,23 |

W `crosscheck.py` v9 ma 1 790 tokenów „nigdy nie użytych” na 124 MB próbki korpusu (v8: 1 902). To nie są tokeny martwe (nieosiągalnych jest 0), tylko rzadkie kawałki słów, które w praktyce zwykle wchłaniają superwordy. Do tego każdy słownik bajtowy ma 13 bajtów, które nie występują w poprawnym UTF-8.

## Czego nie wiemy (i co sprawdzamy)

- **Jakość modelu:** przesiew na małych modelach (v7, v8, v9, tok64k × 3 ziarna, ten sam tekst w bajtach, BPB na tych samych bajtach) w toku.
- **llama.cpp: zgodność potwierdzona.** Regex v9 wymaga nowego typu pretokenizacji `slayer-clean-lines-d3` (typ z `Ania/tok64k` tnie cyfry pojedynczo): łatka `llamacpp/slayer-pretypes-d3.patch`, nakładana na llama.cpp `c0bdc415` po łatce z `Ania/tok64k`. Test `llamacpp_parity.py` (Hugging Face vs `llama-tokenize`, token w token): **422/422** (13 plików × 18 dokumentów PL/EN/kod/matma/agent + 200 napisów fuzz). Jedyna różnica w próbie tokenów sterujących wynika z tego, że `llama-tokenize` domyślnie zamienia napis `<|im_start|>` w token; tekst użytkownika trzeba kodować z `parse_special = false`. Tekst NFD: llama.cpp ignoruje normalizator, ale v9 go nie ma, więc wynik jest ten sam (27 tokenów na zdaniu próbnym).
- **Kod:** v9 ma 98,3% wyniku v8 na kodzie (cena czystego podziału przy 64K). W wersji 128K tym samym przepisem kod jest +5% wobec v8.
- **Polski bez ogonków** (ok. 10% prawdziwych promptów) kosztuje ~1,23× więcej tokenów na znak, tak jak w każdym tokenizerze bez takiej augmentacji.
- **Granica promptu:** superwordy sprawiają, że prompt urwany w środku frazy tnie się inaczej niż pełny tekst; warto zaczynać generowanie od nowej linii albo stosować token healing.

## Bezpieczeństwo tokenów sterujących

Tokeny sterujące tylko w formie `<|...|>` (ChatML). Znaczniki Hermes (`<tool_call>`, `<tool_response>`) zostają zwykłym tekstem: llama.cpp zamienia napis tokenu dodanego w ten token także w niezaufanym tekście, co otwiera drogę do wstrzyknięć.

## Odtworzenie

Kod builda i pomiaru: `code/`, manifesty: `manifests/` (tokenizer, korpus z sha256 plików, zestaw `bench_agent`, domeny dodatkowe dev, testy końcowe), surowe wyniki kontroli: `checks/` i `CHECKS.md`.

Build (trener z `Ania/tok64k/code/train.py` @ `c196bb99`): `code/build_v9.sh`, dodatkowa matematyka: `code/math_extra.py`. Pomiar:

```sh
export BENCH_ROOT=bench            # bench/flores_{pl,en}.txt, bench_agent/ (code/build_agent_bench.py), dev_extra/
export V8_TOKENIZER=../slayer-v8-64k/tokenizer.json
python code/build_dev_extra.py                            # matma i czat do dev (zapis do $BENCH_ROOT/dev_extra)
python code/wybor_v9.py --dev2 v9=tokenizer.json          # dev, 6 domen + higiena (wynik: v9 4,673)
python code/porownanie_tok64k.py                          # audyt słownika (nieosiągalne, \n+interpunkcja, \n+wcięcie)
python code/pomiar_trajektorii.py v9=tokenizer.json       # sesje agentów (test_ood); kontrola v6 = 3,08 / 2,89
```
