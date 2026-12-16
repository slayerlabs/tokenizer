# GregA: tokenizery dla modelu agentowego

Tokenizery byte-level BPE dla polskiego, angielskiego, kodu i sesji agentowych (wywołania narzędzi, wyniki narzędzi,
definicje narzędzi).

| wersja | pliki | opis |
|---|---|---|
| **v6.0c** | [`published/v6.0c/`](published/v6.0c/): `grega-multi-v6.0c-64k.json`, `grega-multi-v6.0c-128k.json`, `bom-v6.json`, konfiguracja `transformers` | ten plik niżej; kod w [`code/`](code/DESIGN.md) |
| **v5.2** | [`published/v5.2/`](published/v5.2/): `GregA-v5.2-64k.json`, `GregA-v5.2-128k.json`, `bom-v5.2.json`, konfiguracja `transformers` | [`published/v5.2/README.md`](published/v5.2/README.md) |

- `published/<wersja>/`: opublikowane tokenizery, ich BOM i konfiguracja `transformers` (`tokenizer_config.json`,
  `special_tokens_map.json`) wspólna dla obu rozmiarów tej wersji.
- `code/`: kod od v6 wzwyż (korpus, mieszanka, trening, ewaluacja), opis potoku i decyzji w
  [`code/DESIGN.md`](code/DESIGN.md).
- [`chatouteval/`](chatouteval/README.md): ChatOutEval, samodzielne narzędzie do pomiaru kompresji całych sesji
  agentowych w trzech formatach czatu: jedna liczba na tokenizer i wszystkie wartości cząstkowe (formaty, definicje
  narzędzi i reszta sesji, zbiory); do uruchomienia przez każdego.
- `tokenizer-inspector/`: lokalna aplikacja do oglądania, jak różne tokenizery dzielą ten sam tekst.

> Liczby w tym pliku mierzą kompresję, czyli ile tekstu mieści się w jednym tokenie. Nie mierzą jakości modelu: to
> rozstrzygnęłyby dopiero treningi porównawcze modeli różniących się tylko tokenizerem.

## v6.0c

| nazwa | plik | słownik | z tego superwords | SHA-256 |
|---|---|---:|---:|---|
| [grega-multi-v6.0c-64k](https://huggingface.co/gangel/grega-multi-v6.0c-64k) | [`grega-multi-v6.0c-64k.json`](published/v6.0c/grega-multi-v6.0c-64k.json) | 65 536 | 16 384 | `7780523e105e2718870560a339dc9bc4e2c579bf35e55db9f08bdbbe2ab6a032` |
| [grega-multi-v6.0c-128k](https://huggingface.co/gangel/grega-multi-v6.0c-128k) | [`grega-multi-v6.0c-128k.json`](published/v6.0c/grega-multi-v6.0c-128k.json) | 131 072 | 32 768 | `77c2b3a981cea32339f8af1da94578c74549bbaf25f33d424a31067407b78c4c` |

Pliki są identyczne z `tokenizer.json` w repozytoriach na Hugging Face, a `tokenizer_config.json` i
`special_tokens_map.json` w `published/v6.0c/` z plikami tych repozytoriów (bos `<|bos|>`, eos `<|eot|>`, pad `<|pad|>`,
bez automatycznego BOS i EOS, bez szablonu czatu). Licencja Apache 2.0.

```python
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("gangel/grega-multi-v6.0c-64k")
# albo z tego repozytorium:
tok = AutoTokenizer.from_pretrained("GregA/published/v6.0c",
                                    tokenizer_file="GregA/published/v6.0c/grega-multi-v6.0c-64k.json")
```

Ostatnie 256 ID to blok tokenów specjalnych skopiowany z Slayer v9.1 Arka (te same nazwy i kolejność, wszystkie
`special: true`): 65 280–65 535 w 64k, 130 816–131 071 w 128k.

### Na czym trenowane

Około 5,1 mld znaków, wybieranych według udziału w znakach:

| domena | udział | źródła |
|---|---:|---|
| polski | 25% | FineWeb-2 pl, mC4 pl, SpeakLeash |
| angielski | 15% | C4 en, Wikipedia en |
| inne języki | 10% | FineWeb-2 de, es, fr, it, cs, uk, nl (po równo) |
| kod i Markdown | 20% | The Stack v2 (edu-filtered): Python, JS, TS, Java, C, C++, Go, Rust, Shell, Markdown |
| sesje agentowe | 29,5% | treści wiadomości użytkownika i asystenta, argumenty wywołań, wyniki narzędzi (bez rozumowania); Hermes agent, Terminal-Bench, ToolBench, MCP-Atlas, Playwright MCP, Codex i moje sesje (`gangel/agent-sbx-slayer-tool-calling`) |
| definicje narzędzi | 0,5% | schematy narzędzi MCP, naturalny rozmiar |

Zmiana względem v5.2: sesje agentowe nie są renderowane w żaden format czatu. Do treningu idą same treści wiadomości
z rozkodowanymi escape'ami JSON (`\n` to nowa linia), bo format czatu po SFT może być inny niż dziś. Każde źródło ma
wersję na Hubie i SHA-256 plików w `bom.json` korpusu.

### Jak trenowane

SuperBPE w dwóch etapach, jak w v5.2: etap 1 to zwykłe BPE wewnątrz słów, etap 2 dokłada ćwierć słownika
superwords, czyli tokenów przechodzących przez spacje i interpunkcję (` return self.`, `": "`). Superword zostaje
tylko wtedy, gdy występuje w co najmniej 10 różnych grupach (sesjach, zadaniach, serwerach), więc jedna długa sesja
nie zapełni słownika swoimi frazami. Żaden token nie przechodzi przez nową linię. Cyfry w grupach po 3 od prawej.

Wariant C wybrałem z trzech regexów etapu 2 na `val` przy 64k, regułą ustaloną przed pomiarem (wariant wymagający
łatki llama.cpp wygrywa tylko przy co najmniej +3% ważonych znaków na token i żadnej domenie gorszej niż −1%):

| wariant | regex etapu 2 | ważone znaki na token na `val` |
|---|---|---:|
| A | `raon` z llama.cpp | 3,72 |
| B | `exaone-moe` z llama.cpp | 3,68 |
| **C** | własny, styl v5.2 | **4,20** |

C jest lepszy od A w każdej domenie (+12,9% ważonej kompresji). Wagi to udziały z mieszanki treningowej. C wymaga
nowego pre-tokenizera w llama.cpp (opis łatki w kartach na Hugging Face).

### Decyzje projektowe v6

Każda decyzja z uzasadnieniem albo hipotezą, którą sprawdza. Pełna lista z numerami używanymi w kodzie:
[`code/DESIGN.md`](code/DESIGN.md).

- **Trening na treściach wiadomości, nie na wyrenderowanym czacie.** Z sesji agentowych do treningu idą tylko treści
  wiadomości (użytkownik, asystent, argumenty wywołań, wyniki narzędzi) z rozkodowanymi escape'ami JSON. Uzasadnienie:
  tokenizer ma pasować do treści, z którą model pracuje; format czatu to decyzja SFT i może się jeszcze zmienić
  (v5.2 trenował na formacie Slayer1B).
- **Mieszanka w znakach: polski 25%, angielski 15%, inne języki 10%, kod 20%, sesje agentowe i definicje narzędzi
  30%.** Hipoteza: wyniki narzędzi już zawierają kod, Markdown, JSON, logi i wyjście terminala w postaci, w jakiej
  czyta je model, więc dane agentowe idą pierwsze; polski zostaje połową języka naturalnego. Budżet to największy,
  jaki mieści się w 18 GB RAM (około 5,15 mld znaków), przy którym wchodzą wszystkie dane agentowe.
- **Siedem innych języków europejskich także w 64k.** Hipoteza: Bielik 11B ma słownik 32k i obsługuje wiele języków,
  więc 64k też je udźwignie; w najgorszym razie inne domeny będą trochę mniej wydajne.
- **Rozumowanie modelu poza treningiem.** Uzasadnienie: to tekst syntetyczny, wygenerowany z tokenów samego modelu,
  powtarza wejście i zniekształciłby rozkład. Jest mierzony z wagą 0.
- **Zmiana w llama.cpp tylko przy dużym zysku, z regułą ustaloną przed pomiarem:** wariant wymagający łatki
  wygrywa tylko przy co najmniej +3% ważonych znaków na token i żadnej domenie gorszej niż −1%. Uzasadnienie: łatkę
  łatwo napisać, ale trudno wprowadzić do `master`. Wynik: C +12,9% do A, więc C.
- **Bez kopii NFD, bez normalizatora, `\p{M}` w klasach liter.** Uzasadnienie: NFD to 0,0073% polskich liter z
  diakrytykiem w danych treningowych, kopie NFD kosztowały tokenizery zespołu 766–1 434 miejsc w słowniku, a
  normalizator w `tokenizer.json` jest ignorowany przez llama.cpp dla BPE (HF i llama.cpp dałyby różne id).
- **Cyfry w grupach po 3 od prawej, sprawdzone, nie przyjęte z góry.** Pomiar: grupy po 2 dają netto około −0,7%
  kompresji, pojedyncze cyfry około −5% (1 100 zwolnionych miejsc w słowniku daje tylko około +0,25%).
- **Ćwierć słownika na superwords, superword w co najmniej 10 grupach, żaden token przez nową linię** (z v5).
  Uzasadnienie: bez filtra jedna długa sesja zapełnia słownik swoimi frazami; reguła nowej linii z v5.2, gdzie
  chroniła granicę między nagłówkiem roli a treścią tury.
- **Blok 256 tokenów specjalnych skopiowany z Slayer v9.1.** Uzasadnienie: tokenizery zespołu zostają wymienne na
  poziomie id znaczników.
- **Ważona średnia tylko do reguły decyzyjnej, każda domena oceniana osobno.** Wagi to udziały z mieszanki
  treningowej (rozumowanie 0). Uzasadnienie: chcemy widzieć kompromis w każdej domenie, a nie oddać decyzję jednej
  liczbie.
- **Testy tylko w pomiarze końcowym.** Projekt powstawał na `train` i `val`; `test_id` i `test_ood` wymagają
  `--final`. Kontrola 13-wyrazowego nakładania się testu z `train`.
- **Bez wierszy z U+FFFD w 128k.** Uzasadnienie: znak zastępczy jest już w tekście z crawla (bajty zgubione przy
  dekodowaniu) i dawał tokeny takie jak ` si�`.
- **64k i 128k opublikowane oba.** Wybór rozmiaru czeka na model: zależy od kosztu macierzy embeddingów przy
  docelowym rozmiarze modelu.

### Jak mierzone

- Odłożony `val` każdej domeny treningowej (wybór wariantu i ustawień); `test_id` i `test_ood` są czytane tylko w
  pomiarze końcowym (`--final`).
- [eduagarcia/multilingual_tokenizer_benchmark](https://huggingface.co/datasets/eduagarcia/multilingual_tokenizer_benchmark)
  @ `74fa5907`, przez własny ewaluator Multilingual Tokenizer Leaderboard (Space @ `a2366b92`, offline,
  `run_leaderboard_space.py`). Słowo liczone jak w leaderboardzie: NLTK `word_tokenize` z modelem Punkt języka, dla
  kodu leksery pygments. Wiersz języka to suma domen `standard` (FLORES+ tylko do parity), jak w leaderboardzie.
- Higiena: round trip na `val`, martwe tokeny, tokeny z nową linią przy tekście, pokrycie grup cyfr, id zgodne z
  llama.cpp dla wariantów z pre-typem upstream, 13-wyrazowe nakładanie się testu z `train`.
- Całe sesje agentowe w trzech formatach czatu: osobne narzędzie [`chatouteval/`](chatouteval/README.md).

### Ile wyszło

Benchmark leaderboardu, wszystkie tokenizery w jednym przebiegu, każdy z własnym `tokenizer.json`:
Ania tok64k / tok128k i pOnczek v3 z tego repozytorium (`origin/main` `bb9a979`), Slayer v9.1 (Arek) z
`SlayerLab/slayer-tokenizer-v9.1-{64k,128k}`, GregA v5.2 i v6.0c z tego folderu. Ania nie ma plików konfiguracji,
więc dostała te ze Slayer v9.1 64k (blok specjalny na tych samych id). Pogrubienie to najlepszy wynik w wierszu.
Jak to powtórzyć: [`code/DESIGN.md`](code/DESIGN.md), „Comparison in the README”.

Znaki na token (więcej = lepiej):

**64k**

| język | Ania tok64k | pOnczek v3 64k | Slayer v9.1 64k | GregA v5.2 64k | GregA v6.0c 64k |
|---|---:|---:|---:|---:|---:|
| pl | 4,213 | **4,267** | 4,236 | 4,187 | 3,992 |
| en | 4,309 | 4,561 | **4,579** | 4,423 | 4,359 |
| de | 2,613 | **3,431** | 2,693 | 2,685 | 3,308 |
| es | 2,852 | 2,964 | 2,887 | 2,866 | **3,487** |
| fr | 2,803 | 3,323 | 2,841 | 2,812 | **3,409** |
| it | 2,755 | 2,887 | 2,816 | 2,773 | **3,349** |
| code | 3,341 | 3,472 | **3,524** | 3,169 | 3,473 |

**128k**

| język | Ania tok128k | pOnczek v3 128k | Slayer v9.1 128k | GregA v5.2 128k | GregA v6.0c 128k |
|---|---:|---:|---:|---:|---:|
| pl | 4,673 | **4,776** | 4,751 | 4,687 | 4,486 |
| en | 4,682 | 4,991 | **5,004** | 4,841 | 4,755 |
| de | 2,855 | **3,899** | 2,957 | 2,950 | 3,757 |
| es | 3,054 | 3,194 | 3,102 | 3,063 | **3,966** |
| fr | 2,990 | 3,773 | 3,040 | 3,011 | **3,834** |
| it | 2,945 | 3,114 | 3,007 | 2,980 | **3,760** |
| code | 3,594 | 3,770 | **3,826** | 3,407 | 3,746 |

Fertility, tokeny na słowo (mniej = lepiej):

**64k**

| język | Ania tok64k | pOnczek v3 64k | Slayer v9.1 64k | GregA v5.2 64k | GregA v6.0c 64k |
|---|---:|---:|---:|---:|---:|
| pl | 1,434 | **1,416** | 1,426 | 1,443 | 1,514 |
| en | 1,162 | 1,098 | **1,094** | 1,132 | 1,149 |
| de | 2,289 | **1,743** | 2,221 | 2,228 | 1,809 |
| es | 1,861 | 1,791 | 1,839 | 1,852 | **1,522** |
| fr | 1,856 | 1,565 | 1,831 | 1,850 | **1,526** |
| it | 1,986 | 1,896 | 1,943 | 1,973 | **1,634** |
| code | 1,433 | 1,379 | **1,359** | 1,511 | 1,379 |

**128k**

| język | Ania tok128k | pOnczek v3 128k | Slayer v9.1 128k | GregA v5.2 128k | GregA v6.0c 128k |
|---|---:|---:|---:|---:|---:|
| pl | 1,293 | **1,265** | 1,272 | 1,289 | 1,347 |
| en | 1,070 | 1,003 | **1,001** | 1,034 | 1,053 |
| de | 2,095 | **1,534** | 2,023 | 2,028 | 1,592 |
| es | 1,738 | 1,662 | 1,711 | 1,733 | **1,339** |
| fr | 1,740 | 1,379 | 1,711 | 1,728 | **1,357** |
| it | 1,858 | 1,757 | 1,820 | 1,836 | **1,455** |
| code | 1,332 | 1,270 | **1,252** | 1,405 | 1,278 |

Parity na FLORES+: tokeny tekstu w danym języku przez tokeny tego samego tekstu po angielsku, tym samym tokenizerem
(bliżej 1 = lepiej). Kolumna parity w samym leaderboardzie pokaże inne wartości, bo leaderboard dzieli przez jedną
wspólną liczbę tokenów angielskiego dla wszystkich modeli.

| tokenizer | pl | de | es | fr | it |
|---|---:|---:|---:|---:|---:|
| Ania tok64k | 1,11 | 2,25 | 2,10 | 2,11 | 2,11 |
| pOnczek v3 64k | 1,19 | 1,76 | 2,12 | 1,83 | 2,17 |
| Slayer v9.1 64k | 1,18 | 2,34 | 2,19 | 2,22 | 2,20 |
| GregA v5.2 64k | 1,15 | 2,28 | 2,15 | 2,18 | 2,20 |
| GregA v6.0c 64k | 1,18 | 1,73 | 1,66 | 1,68 | 1,68 |
| Ania tok128k | 1,08 | 2,26 | 2,16 | 2,18 | 2,19 |
| pOnczek v3 128k | 1,16 | 1,70 | 2,19 | 1,78 | 2,24 |
| Slayer v9.1 128k | 1,14 | 2,34 | 2,26 | 2,28 | 2,29 |
| GregA v5.2 128k | 1,11 | 2,29 | 2,24 | 2,26 | 2,27 |
| GregA v6.0c 128k | 1,14 | 1,66 | 1,60 | 1,62 | 1,62 |

- **Inne języki: v6 wyraźnie przodem.** Hiszpański +17,6% (64k) i +24,2% (128k), włoski +16,0% i +20,7% do
  najlepszego innego (pOnczek v3), francuski +2,6% i +1,6%. Niemiecki −3,6% do pOnczka v3. Do v5.2: +21% do +29%.
- **Polski i angielski: v6 przegrywa.** Polski −6,5% (64k) i −6,1% (128k) do pOnczka v3, −4,7% i −4,3% do v5.2;
  angielski −4,8% i −5,0% do Slayer v9.1. Hipoteza, niesprawdzona osobnym treningiem: to cena 10% innych języków
  i 30% danych agentowych w mieszance, w której polski ma 25%.
- **Kod: blisko najlepszych.** −1,5% (64k) i −2,1% (128k) do Slayer v9.1, na poziomie pOnczka v3, +9,6% i +9,9% do
  v5.2 (v5.2 nie miał osobnego źródła kodu).
- Benchmark nie ma danych agentowych, czyli domeny, pod którą v6 był projektowany; te mierzy
  [ChatOutEval](chatouteval/README.md).

### Całe sesje agentowe w formatach czatu: ChatOutEval

Kompresję całych sesji agentowych (prompt systemowy, definicje narzędzi, wywołania i wyniki narzędzi) w trzech
formatach czatu (Slayer, LFM2, LFM3) mierzy osobne narzędzie [`chatouteval/`](chatouteval/README.md). Jego README
opisuje koncepcję, zbiory sesji, formaty z przykładami i uruchomienie. Wyniki tokenizerów, w tym GregA v6.0c, będą
publikowane na leaderboardzie tokenizerów.

### Co zaskoczyło

- **Regexy upstream przegrywają na kodzie i JSON.** W `raon` i `exaone-moe` słowo to same litery (`_` i cyfry się
  odcinają), a kawałek wielowyrazowy łączy tylko litery i spacje, więc kod, JSON i wywołania narzędzi nie dostają
  superwords z interpunkcją (`", "`, `": "`).
- **Polski news w benchmarku jest w NFD.** 41% dokumentów `pl/news.jsonl.gz` ma litery rozłożone na literę i znak
  łączący. v6 nie ma kopii NFD ani normalizatora, więc tam traci; po NFC różnica do Slayer v9.1 spada o około dwie
  trzecie. Ale v6 jest też za v5.2 w każdej polskiej domenie, więc to nie jedyna przyczyna.
- **Reguła „żaden token nie przechodzi przez nową linię” nie widzi escape'owanych nowych linii.** 99% wyników
  narzędzi Hermes agent to obiekty JSON, w których nowa linia to dwa znaki `\n`, więc superwords przechodzą przez
  takie linie (`\n-rw-rw-r--`). Warianty, które to blokują, tracą na kompresji danych agentowych; czy czystsze
  granice opłacają się modelowi, rozstrzygnie dopiero BPB.
- **U+FFFD w tekście z crawla.** Część wierszy C4 i FineWeb-2 ma już w źródle znak zastępczy (bajty zgubione przy
  dekodowaniu), co dało tokeny takie jak ` si�`.

### Odtworzenie

[`bom-v6.json`](published/v6.0c/bom-v6.json): pliki, SHA-256, komendy treningu, regexy, udziały mieszanki, SHA-256 `bom.json`
korpusu v3 i wszystkie źródła z wersjami i licencjami (zapisuje go `code/bom_v6.py`). Ścieżki, kolejność kroków
(korpus v1 → v2 → v3, mieszanka, trening, pomiary) i komendy: [`code/DESIGN.md`](code/DESIGN.md). Każdy trening to
około 15 minut na CPU i 11 GB szczytu pamięci. Testy:

```sh
cd GregA
uv run code/download.py work                # tokenizery bazowe i szablony czatu
code/py.sh code/download_bench_v6.py punkt  # dane NLTK do liczenia słów; bez tych plików część testów jest pomijana
code/py.sh -m pytest code -q
```
