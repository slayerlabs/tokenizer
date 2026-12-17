# ChatOutEval: kompresja całych sesji agentowych w formatach czatu

ChatOutEval mierzy, jak dobrze tokenizer kompresuje to, co model agentowy naprawdę czyta i pisze: całe sesje agenta
(prompt systemowy, definicje narzędzi, wiadomości, wywołania i wyniki narzędzi) zapisane szablonem czatu konkretnej
rodziny modeli. Wynik to **jedna liczba na tokenizer (ChatOutEval)**. Obok niej narzędzie podaje wszystkie wartości
cząstkowe: wynik każdego formatu czatu, kompresję definicji narzędzi i reszty sesji osobno, każdą wartość także na
zbiór i grupę. Widać więc, gdzie tokenizer traci.

## Koncepcja

Typowe benchmarki tokenizerów mierzą czysty tekst: Wikipedię, kod, zdania tłumaczeń. Model agentowy przez większość
czasu czyta co innego:

- definicje narzędzi w JSON Schema, powtarzane w każdym zapytaniu;
- własne wywołania narzędzi i ich argumenty;
- wyniki narzędzi: JSON z API, wyjście terminala, fragmenty stron i plików;
- znaczniki szablonu czatu, które oddzielają tury i oznaczają wywołania.

Ta sama sesja wygląda różnie w zależności od formatu czatu. Wywołanie `get_weather(city="Kraków")` to w jednym
formacie blok JSON, w drugim wywołanie w stylu Pythona, w trzecim znaczniki XML. Tokenizer, który dobrze kompresuje
jeden zapis, może gorzej kompresować inny. Dlatego ChatOutEval renderuje każdą sesję każdym z trzech szablonów i liczy
wynik każdego formatu osobno. ChatOutEval to ich zwykła średnia, więc każdy format waży tyle samo.

Założenia pomiaru:

- **Mierzony jest tekst, nie tokeny kontrolne.** Tokeny specjalne formatu (np. `<|im_start|>`) model czyta jako
  pojedyncze tokeny ze swojego słownika. Mierzony tokenizer ich nie zna i pociąłby je na kawałki, co nie mówi nic o
  jego kompresji. Dlatego są usuwane przed pomiarem. Znaczniki, które w danym formacie są zwykłym tekstem (np.
  `<tool_call>` u Slayera), zostają, bo model czyta je jako tekst.
- **Każdy tokenizer w tych samych warunkach.** Mierzony tokenizer koduje tekst bez rozpoznawania własnych tokenów
  specjalnych (`encode_special_tokens = True`). Napis `<|im_end|>` w wyniku narzędzia jest więc dla każdego zwykłym
  tekstem. Obcinanie i dopełnianie zapisane w pliku tokenizera są wyłączone, więc kodowana jest zawsze cała sesja.
  Niektóre repozytoria modeli zapisują obcinanie do długości kontekstu (np. Bielik 1.5B v3.0 i 11B v2.6 w wersjach
  FP8: 32 768 tokenów). Bez wyłączenia reszta długiej sesji by przepadła, a BPT wyszłoby zawyżone.
- **Tylko dane spoza treningu.** Żaden z obu zbiorów nie jest źródłem korpusu treningowego tokenizerów GregA (lista
  źródeł: `../published/v6.0c/bom-v6.json`). Oba są publiczne, więc każdy może powtórzyć pomiar. Sprawdzenie
  13-wyrazowych ciągów (`../code/contamination_v6.py`) na tekście treningowym v6.0c: 4,5% dokumentów sesji (wiadomość,
  argumenty wywołania, wynik narzędzia, zestaw definicji narzędzi sesji) ma choć jeden ciąg wspólny z treningiem.
  Najczęściej trafienie mają zestawy definicji narzędzi (44% z nich), rzadziej wyniki narzędzi (8%), argumenty wywołań
  (1,5%) oraz wiadomości użytkownika i modelu (0,4%). To te same publiczne narzędzia oraz treści stron i plików, które
  są też w danych z sieci i kodu. Wyników narzędzi jest jednak najwięcej, więc to one dają 68% wszystkich trafień, a
  definicje 17%.
- **Definicje narzędzi i reszta sesji osobno, ze stałą wagą.** Definicje narzędzi to JSON Schema, które agent
  dostaje w każdym zapytaniu. Ich udział w sesji zależy od agenta i zbioru: w formacie Slayer to około 49% bajtów w
  Exgentic i 23% w Toolathlonie, a w grupach Exgentic od 11% (BrowseComp-Plus) do 88% (AppWorld). Tokenizer może
  kompresować definicje bardzo dobrze, a resztę sesji słabo, albo odwrotnie. Wynik formatu ustala więc udział
  definicji na stałe: 40% bajtów to definicje, 60% reszta sesji (prompt systemowy, wiadomości, wywołania, wyniki
  narzędzi, tekst szablonu). **Skąd 0,4:** w obu zbiorach razem definicje to 39,4% bajtów w formacie `slayer`, 40,9%
  w `lfm2` i 39,1% w `lfm3`, średnio 39,8%; 0,4 to ta wartość zaokrąglona. To wybór, nie wielkość mierzona przy
  każdym przebiegu: dzięki temu waga definicji w wyniku nie zależy od tego, ile sesji z której grupy weszło do
  próbki. Wartość opisuje skład tych dwóch zbiorów, nie typową sesję agenta: prawie połowa bajtów definicji (49%)
  pochodzi z jednego środowiska, AppWorld, w którym definicje to 88% tekstu sesji (grupy różnią się od 11% w
  BrowseComp-Plus do 88% w AppWorld). Części łączy się przez tokeny, nie przez średnią z BPT: wynik to BPT sesji złożonej w 40% z definicji i w
  60% z reszty. Średnia arytmetyczna z BPT zawyżałaby część, która już kompresuje się
  najlepiej. Przykład na 1000 bajtach: poprawa definicji z 6 do 7 BPT oszczędza 400/6 − 400/7 ≈ 9,5 tokena, a
  poprawa reszty z 4 do 4,25 BPT oszczędza 600/4 − 600/4,25 ≈ 8,8 tokena. Oszczędność jest prawie ta sama, a średnia
  arytmetyczna liczyłaby pierwszą poprawę jako +0,4, drugą jako +0,15.
- **Waga zbioru = rozmiar jego tekstu.** Każda część jest sumowana po wszystkich sesjach obu zbiorów, więc żaden mały
  zbiór nie decyduje o kolejności ponad swój udział w tekście (Exgentic około 63%, Toolathlon około 37%).
- **Odtwarzalność.** Rewizje zbiorów i szablonów są przypięte, a pliki sprawdzane po SHA-256, także plik sesji po
  konwersji. Każdy mierzy na bajt w bajt tych samych sesjach.

## Benchmark: zbiory sesji

Dwa publiczne zbiory prawdziwych przebiegów agentów, w sumie 1169 sesji i około 159 mln znaków (w formacie Slayer):

| zbiór | źródło @ rewizja | licencja | sesje | słowa | znaki (slayer) | grupy (kolumny wyników) |
|---|---|---|---:|---:|---:|---|
| `exgentic` | [Exgentic/agent-llm-traces-v2](https://huggingface.co/datasets/Exgentic/agent-llm-traces-v2) @ `a6662312` | CDLA-Permissive-2.0 | 850 | 20 223 441 | 101 070 688 | `appworld`, `browsecompplus`, `swebench`, `tau2_airline`, `tau2_retail`, `tau2_telecom` |
| `toolathlon` | [hkust-nlp/Toolathlon-Trajectories](https://huggingface.co/datasets/hkust-nlp/Toolathlon-Trajectories) @ `61940341` | CC-BY-4.0 | 319 | 11 675 246 | 58 001 257 | `toolathlon` |

- **Exgentic**: ślady agentów z sześciu benchmarków. AppWorld to zadania w aplikacjach przez API, BrowseComp-Plus
  wyszukiwanie informacji w dokumentach, SWE-bench naprawa kodu, a τ²-bench (linie lotnicze, handel, telekomunikacja)
  obsługa klienta z narzędziami. Ślady pochodzą z czterech harnessów (`claude_code`, `openai_solo`, `tool_calling`,
  `tool_calling_with_shortlisting`) i pięciu modeli (Claude Opus 4.5, GPT-5.2, Gemini 3 Pro, DeepSeek-V3.2,
  Kimi-K2.5). Do zbioru wchodzi najwyżej 10 sesji na (benchmark, harness, model), wybranych przez blake2b
  identyfikatora sesji. Pominięty jest harness `smolagents_code`, bo jego akcje to kod, a nie ustrukturyzowane
  wywołania. Mediana: 29 wiadomości i 15 narzędzi na sesję.
- **Toolathlon**: zadania na prawdziwych aplikacjach przez serwery MCP (108 zadań). Brany jest przebieg 1 każdego z
  22 modeli, najwyżej 3 modele na zadanie. Mediana: 39 wiadomości i 67 narzędzi na sesję, więc definicje narzędzi
  ważą tu najwięcej.

Każda sesja jest sprowadzana do jednego formatu: `messages` (rola, treść, wywołania `{name, arguments}`) i `tools`
(`{name, description, parameters}`). Rozumowanie modelu (thinking) jest pomijane, tak jak w treningu GregA v6
(decyzja 13 w [`../code/DESIGN.md`](../code/DESIGN.md)). Szczegóły konwersji każdego zbioru opisuje docstring
`sessions.py`.

## Jak działa pomiar

1. `prepare` pobiera źródła zbiorów, konwertuje je do jednego formatu sesji i sprawdza SHA-256 wyniku. Liczy też
   słowa treści każdej sesji i sprawdza, czy szablony w `templates/` są równe plikom na Hubie.
2. `run` renderuje każdą sesję każdym szablonem, bez promptu generacji: raz w całości i raz bez definicji narzędzi.
3. Z wyrenderowanego tekstu usuwa tokeny specjalne tokenizera danego formatu (lista w `templates/<format>/format.json`).
   Usuwane są wszystkie wystąpienia, także te w treści sesji (np. tekst `<|im_start|>` cytowany w wyniku narzędzia).
   W tych zbiorach to mniej niż 0,001% znaków treści: 476 znaków w 3 sesjach Toolathlonu i 153 znaki w 9 sesjach
   Exgentic dla LFM2.
4. Każdy mierzony tokenizer koduje oba teksty. Zliczane są znaki, bajty UTF-8 i tokeny każdej sesji. Część
   „definicje narzędzi” to różnica bajtów i tokenów między sesją z definicjami a sesją bez nich (z nagłówkiem, który
   szablon dodaje wokół listy narzędzi). Część „reszta” to wszystko inne. Bajty liczone są przed normalizacją
   tokenizera.
5. Wskaźniki dla każdej pary (format, tokenizer):
   - **BPT** = bajty UTF-8 / tokeny (więcej = lepiej; w tej jednostce liczy Slayer of Tokenizers Leaderboard),
     osobno dla definicji narzędzi (`tools_bpt`), dla reszty (`rest_bpt`) i dla całej sesji bez wag (`bpt`);
   - **wynik formatu** (`score`) = 1 / (0,4 / `tools_bpt` + 0,6 / `rest_bpt`), czyli BPT sesji, w której definicje
     narzędzi to 40% bajtów (stała `TOOLS_WEIGHT` w `chatouteval.py`);
   - **CPT** = znaki / tokeny całej sesji (więcej = lepiej);
   - **fertility** = tokeny / słowa całej sesji (mniej = lepiej). Słowa liczy się raz na sesję, na samej treści
     (prompt systemowy, wiadomości, argumenty wywołań, definicje narzędzi), więc mianownik jest ten sam dla każdego
     formatu. Liczenie słów jak w Multilingual Tokenizer Leaderboard: JSON leksemami pygments, resztę
     `word_tokenize` z NLTK.
6. Każda wartość to stosunek sum po sesjach: wartość grupy i zbioru po ich sesjach, a **wartość formatu po
   wszystkich sesjach obu zbiorów**. Każdy zbiór waży więc tyle, ile jego tekst. Grupa bez definicji narzędzi nie ma
   wyniku ani `tools_bpt` (w raporcie `–`).
7. **ChatOutEval** = zwykła średnia wyników trzech formatów. Tak samo liczone są średnie formatów pozostałych
   wskaźników (kolumna `mean of formats`).
8. **Przedział ufności 95%**: bootstrap po sesjach, 1000 powtórzeń ze stałym ziarnem (seed 0). W każdym powtórzeniu
   sesje każdego zbioru są losowane ze zwracaniem osobno w każdym zbiorze, a wszystkie wskaźniki zbiorów, formatów
   (sumy po obu zbiorach) i średnie formatów, z ChatOutEval włącznie, liczone od nowa. Wszystkie tokenizery i
   formaty dostają te same losowania, więc ich różnice są porównywane na tych samych sesjach.
9. **Sprawdzenie bezstratności**: dla każdej sesji, formatu i tokenizera sprawdzane jest, czy
   `decode(encode(tekst)) == tekst`. Jeśli dla choćby jednej sesji nie, wynik tego formatu jest oznaczony jako stratny
   (`lossy`), tak jak na leaderboardzie. Przykład: tokenizer z normalizatorem NFC (np. Qwen3.5) nie oddaje sesji,
   której tekst nie jest w NFC.

Po przebiegu narzędzie wypisuje na konsolę tabelę ChatOutEval z wynikiem każdego formatu, potem po jednej tabeli
na wskaźnik cząstkowy (`tools_bpt`, `rest_bpt`, `bpt`, `cpt`, `fertility`): tokenizer × (`slayer`, `lfm2`, `lfm3`,
`mean of formats`), i wynik sprawdzenia bezstratności. Tokenizery są ułożone od najlepszego ChatOutEval. Te same
tabele są w `RESULTS.md`, zaraz po tabeli sesji.

## Formaty czatu

Szablony leżą w `templates/<format>/` bez zmian względem oryginału, razem z licencją i plikiem `format.json`
(źródło, SHA-256 plików źródłowych, token BOS, tokeny specjalne). Pomiar czyta tylko te pliki.

| format | rodzina modeli, źródło @ rewizja | licencja | zapis wywołań | usuwane tokeny specjalne |
|---|---|---|---|---:|
| `slayer` | Slayer1B: `chatfmt.py` z [SlayerLab/Slayer1B-1.10-Instruct-30.11](https://huggingface.co/SlayerLab/Slayer1B-1.10-Instruct-30.11) @ `53d5fc64` | Apache-2.0 (karta modelu) | ChatML, bloki JSON w stylu Hermes | 3 |
| `lfm2` | LFM2: `chat_template.jinja` z [LiquidAI/LFM2-1.2B](https://huggingface.co/LiquidAI/LFM2-1.2B) @ `40f3da0d` | LFM Open License v1.0 (`templates/lfm2/LICENSE`) | ChatML, wywołania w stylu Pythona | 505 |
| `lfm3` | LFM3: `chat_template.jinja` z [LiquidAI/LFM3-1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B) @ `f382538c` | LFM Open License v1.0 (`templates/lfm3/LICENSE`) | ChatML, parametry w XML | 124 |

`chatfmt.py` Slayera renderuje od razu do id tokenów, więc `formats.render_slayer` zapisuje te same tury jako tekst.
Test sprawdza, że tury są identyczne z `chatfmt.Fmt.turns`. Szablony Jinja działają w piaskownicy z ustawieniami
`transformers` (`trim_blocks`, `lstrip_blocks`, jego `tojson`, tag `{% generation %}`). Daje to dokładnie tekst
`apply_chat_template` z `transformers` 4.57.1 (sprawdzone na 23 sesjach `val` z dataset04). Kod pobrany z Huba nigdy
nie jest uruchamiany.

### Przykład

Wejście, sesja w formacie po konwersji (skrócone):

```json
{"messages": [
  {"role": "system", "content": "Jesteś asystentem."},
  {"role": "user", "content": "Jaka jest pogoda w Krakowie?"},
  {"role": "assistant", "content": "", "tool_calls": [{"name": "get_weather", "arguments": "{\"city\": \"Kraków\"}"}]},
  {"role": "tool", "content": "{\"temp_c\": 3}"},
  {"role": "assistant", "content": "W Krakowie jest 3°C."}],
 "tools": [{"name": "get_weather", "description": "Pogoda w mieście",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}]}
```

Wyjście `slayer`: narzędzia jako linie JSON w prompcie systemowym, wywołania i wyniki w blokach `<tool_call>` i
`<tool_response>`. Usuwane są `<|endoftext|>`, `<|im_start|>` i `<|im_end|>`; z 876 znaków mierzone jest 753.

```text
<|endoftext|><|im_start|>system
Jesteś asystentem.

# Tools

You can call functions to help with the user's request. Available functions:
<tools>
{"name": "get_weather", "description": "Pogoda w mieście", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}
</tools>

To call a function, reply with one or more blocks:
<tool_call>
{"name": "<function name>", "arguments": {<arguments as JSON>}}
</tool_call>
Function results come back in a tool message inside <tool_response></tool_response>. Use them to answer the user.<|im_end|>
<|im_start|>user
Jaka jest pogoda w Krakowie?<|im_end|>
<|im_start|>assistant
<tool_call>
{"name": "get_weather", "arguments": {"city": "Kraków"}}
</tool_call><|im_end|>
<|im_start|>tool
<tool_response>
{"temp_c": 3}
</tool_response><|im_end|>
<|im_start|>assistant
W Krakowie jest 3°C.<|im_end|>
```

Wyjście `lfm2`: lista narzędzi jako JSON, wywołanie w stylu Pythona. Wszystkie znaczniki narzędzi to tu tokeny
specjalne (`<|tool_list_start|>`, `<|tool_call_start|>`, `<|tool_response_start|>` i ich końce), więc z 600 znaków
mierzone jest 359.

```text
<|startoftext|><|im_start|>system
Jesteś asystentem.
List of tools: <|tool_list_start|>[{"type": "function", "function": {"name": "get_weather", "description": "Pogoda w mieście", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]<|tool_list_end|><|im_end|>
<|im_start|>user
Jaka jest pogoda w Krakowie?<|im_end|>
<|im_start|>assistant
<|tool_call_start|>[get_weather(city='Kraków')]<|tool_call_end|><|im_end|>
<|im_start|>tool
<|tool_response_start|>{"temp_c": 3}<|tool_response_end|><|im_end|>
<|im_start|>assistant
W Krakowie jest 3°C.<|im_end|>
```

Wyjście `lfm3`: wywołanie jako znaczniki XML z wartością parametru bez cudzysłowów, pusty blok `<think></think>`
przed każdą odpowiedzią. Znaczniki narzędzi i `<think>` są tu zwykłym tekstem, usuwane są tylko `<|startoftext|>`,
`<|im_start|>` i `<|im_end|>`; z 582 znaków mierzone jest 457.

```text
<|startoftext|><|im_start|>system
Jesteś asystentem.

<tools>
{"name": "get_weather", "description": "Pogoda w mieście", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}
</tools><|im_end|>
<|im_start|>user
Jaka jest pogoda w Krakowie?<|im_end|>
<|im_start|>assistant
<think></think><tool_call>
<function=get_weather>
<parameter=city>
Kraków
</parameter>
</function>
</tool_call><|im_end|>
<|im_start|>tool
<tool_response>
{"temp_c": 3}
</tool_response><|im_end|>
<|im_start|>assistant
<think></think>W Krakowie jest 3°C.<|im_end|>
```

## Uruchomienie

Wymagania: [uv](https://docs.astral.sh/uv/) (Python 3.11 lub nowszy) i internet. Toolathlon jest na Hubie zbiorem z
bramką: trzeba raz zaakceptować jego warunki na
[stronie zbioru](https://huggingface.co/datasets/hkust-nlp/Toolathlon-Trajectories) i zalogować się (`hf auth login`).

```sh
cd GregA/chatouteval
uv run chatouteval.py prepare      # raz: zbiory sesji, liczba słów, NLTK, sprawdzenie szablonów
uv run chatouteval.py run --name moje \
    --tok v6.0c-64k=../published/v6.0c/grega-multi-v6.0c-64k.json \
    --tok slayer-v11.1-64k=SlayerLab/slayer-tokenizer-v11.1-64k-bpe \
    --tok mój-katalog=/ścieżka/do/katalogu/z/tokenizer.json
# wszystkie tokenizery z pliku danych leaderboardu, pod rewizjami, które on przypina
uv run chatouteval.py run --name board --leaderboard-tokenizers leaderboard.json
```

- `--tok NAZWA=ŹRÓDŁO`: skąd wziąć `tokenizer.json` biblioteki `tokenizers`:
  - plik albo katalog z plikiem `tokenizer.json`;
  - repozytorium na Hubie `[model:|dataset:]właściciel/nazwa[@rewizja][:ścieżka/w/repo]` (domyślnie model). Bez
    ścieżki brany jest `tokenizer.json` z głównego katalogu, a gdy go nie ma, jedyny plik `*tokenizer.json` w repo;
  - adres `https://github.com/WŁAŚCICIEL/REPO/blob/COMMIT/ŚCIEŻKA` (pobierany z raw.githubusercontent.com) albo inny
    adres https samego pliku.
- `--leaderboard-tokenizers PLIK`: tokenizery z `data/leaderboard.json` leaderboardu (schemat v0.4), każdy z repo,
  typu repo i rewizji (`measured_revision`), które tam są zapisane. Tokenizer, którego nie da się wczytać, jest
  pomijany i wymieniony w raporcie z powodem. `--only ID ...` mierzy tylko wybrane wiersze, a `--override ID=ŹRÓDŁO`
  wskazuje plik ręcznie, np. gdy repo ma kilka plików `tokenizer.json`.
- Wyniki trafiają do `results/NAZWA/` (`--out` zmienia katalog).
- `--limit N`: najwyżej N sesji na grupę, do szybkiego sprawdzenia; raport oznacza taki przebieg jako niepełny.
- `--sets`, `--formats`: tylko wybrane zbiory lub formaty.
- `prepare` pobiera źródła zbiorów (około 900 MB) do zwykłego cache Hugging Face, a wynik konwersji (około 200 MB
  razem z NLTK) zapisuje w `cache/` obok skryptu (`CHATOUTEVAL_CACHE` zmienia to miejsce). `--src ZBIÓR=KATALOG` bierze
  źródła z lokalnej kopii zamiast z Huba. Na jednym komputerze (16 rdzeni) `prepare` trwa około 1,5 min (bez
  pobierania), a pełny `run` dla dwóch tokenizerów około 2,5 min.
- Testy: `uv run pytest -q`.

## Wyniki

`results/NAZWA/RESULTS.md` zawiera kolejno:

- tabelę sesji ze znakami i udziałem definicji narzędzi w bajtach, na format;
- ChatOutEval z wynikiem każdego formatu, potem po jednej tabeli tokenizer × format (z kolumną `mean of formats`) na
  każdy wskaźnik cząstkowy; wartości po obu zbiorach razem;
- przedziały ufności 95% dla wyniku, `tools_bpt`, `rest_bpt` i `bpt`;
- wynik sprawdzenia bezstratności: które tokenizery nie oddają których sesji (liczba i pierwsza sesja na zbiór);
- dla każdego formatu wynik, `tools_bpt`, `rest_bpt` i fertility na zbiór i na grupę.

`results/NAZWA/results.json`:

- `means[tokenizer]`: `score` (to jest **ChatOutEval**) i średnie formatów pozostałych wskaźników, ich `ci` oraz
  `sets[zbiór]` (średnie formatów na zbiór);
- `scores[tokenizer][format]`: `score`, `tools_bpt`, `rest_bpt`, `bpt`, `cpt`, `fertility` (wszystkie zbiory
  razem), `ci` (przedziały ufności tych wskaźników), `lossy_sessions` oraz `sets[zbiór]` z tymi samymi polami i
  `groups[grupa]`;
- `lossy[tokenizer][format][zbiór]`: identyfikatory sesji, których tokenizer nie oddaje dokładnie;
- `counts[zbiór][grupa]`: surowe sumy (sesje, słowa, znaki, bajty, tokeny, bajty i tokeny definicji narzędzi), z
  których liczone są wskaźniki;
- `meta`: commit tego repozytorium, waga definicji narzędzi, wersje pakietów, SHA-256, rewizja i rozmiar słownika
  każdego tokenizera, pominięte tokenizery z powodem, formaty, metadane zbiorów.

`results/NAZWA/leaderboard.json`: wynik w formacie danych leaderboardu (schemat v0.4), gotowy do dołączenia:

- `datasets`: jeden benchmark `chatouteval` ze źródłem, rewizją (commit tego narzędzia) i licencjami zbiorów;
- `cells.chatouteval[tokenizer]`: `value` (ChatOutEval), `ci` (przedział 95%), `status` (`lossy`, gdy tokenizer nie
  oddaje choć jednej sesji w którymkolwiek formacie, albo `null`) i `overlap`. Narzędzie nie zna źródeł
  treningowych tokenizerów, więc `overlap` zostawia `false` do uzupełnienia przez opiekunów leaderboardu;
- `benchmark_sets.chatouteval`: propozycja zestawu z tym benchmarkiem;
- `generated_by`: commit narzędzia, czy drzewo miało niezacommitowane zmiany, nazwa przebiegu, formaty, waga
  definicji narzędzi, parametry bootstrapu.

## Pomiar dla Slayer of Tokenizers Leaderboard (HF)

[Slayer of Tokenizers Leaderboard](https://huggingface.co/spaces/SlayerLab/slayer-of-tokenizers-leaderboard) to
statyczna strona: wyniki leżą w pliku `data/leaderboard.json` Space'a (schemat v0.4), a liczy je opiekun poza Space'em.
ChatOutEval mierzy tokenizery z tego pliku i oddaje wynik w tym samym schemacie.

1. Raz przygotować zbiory (`uv run chatouteval.py prepare`, patrz wyżej).
2. Pobrać plik danych leaderboardu pod konkretną rewizją Space'a (tu `dd45860d`, stan z 2026-12-15):

   ```sh
   uv run hf download SlayerLab/slayer-of-tokenizers-leaderboard data/leaderboard.json --repo-type space \
       --revision dd45860d97b7c4c1ed0d4842c23ada51ecee4b1f --local-dir board
   ```

3. Zmierzyć wszystkie jego tokenizery, każdy pod rewizją, którą plik przypina (`measured_revision`):

   ```sh
   uv run chatouteval.py run --name board-dd45860d --leaderboard-tokenizers board/data/leaderboard.json
   ```

   Tylko wybrane wiersze: `--only ID [ID ...]` (identyfikatory z pola `id`, np. `pOnczek-v3-64k`). Wiersz, którego
   plik trzeba wskazać ręcznie: `--override ID=ŹRÓDŁO`, np.
   `--override TokenizerTest-32m-B=model:SlayerLab/TokenizerTest-32m-B@REWIZJA:step_60000/tokenizer.json`. Wiersz,
   którego nie da się wczytać (brak pliku albo rewizji na Hubie), jest pomijany, a raport podaje powód.

4. Wynik do dołączenia do tablicy: `results/board-dd45860d/leaderboard.json` (opis pól w sekcji „Wyniki”). Trzeba
   go wkleić do `data/leaderboard.json` Space'a: wpisy `datasets` i `benchmark_sets` oraz `cells`. Przy okazji trzeba
   zaktualizować SHA-256 pliku w `index.html` i w `SHA256SUMS`, bo strona go sprawdza. Kolumnę zobaczy się na stronie
   dopiero wtedy, gdy opiekun włączy nowy zestaw benchmarków albo doda benchmark do istniejącego.

Pomiar pod leaderboard liczy BPT tak jak leaderboard: bajty UTF-8 przed normalizacją, kodowanie bez tokenów
specjalnych, stosunek sum. Dochodzą do tego przedział ufności 95% i oznaczenie `lossy`. Różnice: na leaderboardzie
jednostką jest pojedynczy tekst, tu cała sesja, a wartość to ChatOutEval, czyli BPT ze stałą wagą definicji narzędzi,
uśrednione po trzech formatach.

Do decyzji z opiekunami leaderboardu zostaje: czy kolumna wchodzi do średniej rankingu i do kosztów treningu, jak
oznaczyć tokenizery autora benchmarku, kto ustawia `overlap` i czy publikować przygotowane sesje jako zbiór danych na
Hubie.

## Tokenizery GregA (v5.2, v6.0c) w ChatOutEval

Autor ChatOutEval jest też autorem tokenizerów GregA, a v6.0c i v5.2 mają w ChatOutEval dobre wyniki. W pomiarze
wszystkich 72 tokenizerów Slayer of Tokenizers Leaderboard ([`board/`](board/README.md)) v6.0c ma najwyższy wynik w
64K i w 128K, ale z minimalną przewagą: 4,569 wobec 4,567 pOnczek-v1-64k i 4,935 wobec 4,924 pOnczek-early-128k.
v5.2, którego nie ma na tablicy, ma 4,521 i 4,864. Na tablicy tokenizery GregA mają status `own benchmark`, więc
przy ChatOutEval nie zajmują miejsca w rankingu.

Pierwsze miejsce zależy od ustaleń benchmarku, nie tylko od tokenizera (przeliczone z sum zapisanych w
`results.json`, bez nowego pomiaru):

- Waga definicji narzędzi: v6.0c-64k i pOnczek-v1-64k remisują przy wadze 0,41; przy wyższej wadze prowadzi
  pOnczek-v1-64k. Przy wadze poniżej 0,15 (64K) i 0,11 (128K) prowadzi indor v2.4c, najlepszy na reszcie sesji.
- Skład zbiorów: gdy każde z 7 środowisk ma równą wagę albo gdy pominie się SWE-bench lub Toolathlon, pierwsze
  miejsce w obu rozmiarach przechodzi do pOnczka (v1-64k, early-128k). Dalsza kolejność prawie się nie zmienia.

Przedziały ufności v6.0c i jego najbliższych sąsiadów się nakładają, ale to nie rozstrzyga, czy różnica jest
prawdziwa: wszystkie tokenizery mierzone są na tych samych sesjach, a narzędzie nie liczy przedziału dla różnicy
dwóch tokenizerów. Kolejności w czołówce nie należy więc traktować jako ustalonej. Dwie sprawy wymagają komentarza.

**Wspólne fragmenty z treningiem: ich wpływ nie jest rozstrzygnięty.** Żaden z obu zbiorów sesji nie był w danych treningowych, ale
4,5% dokumentów sesji ma choć jeden 13-wyrazowy ciąg wspólny z tekstem treningowym v6.0c. Trzeba uczciwie powiedzieć,
skąd się to bierze. Najczęściej dotyczy to definicji narzędzi: trafienie ma 44% zestawów definicji, a wyników
narzędzi tylko 8%. Definicje nie są unikalne. JSON Schema ma te same klucze i tę samą budowę w każdym narzędziu, a
popularne narzędzia mają te same opisy w wielu publicznych źródłach. W samych sesjach definicje też się powtarzają:
około 63 MB definicji to 2,35 MB unikalnego tekstu, a jedna definicja występuje średnio około 24 razy. Co wiadomo
o wpływie trafień:

- Na definicjach narzędzi v6.0c nie jest najlepszy. BPT definicji w 64K (średnia formatów): v5.2 6,32,
  pOnczek-v1-64k 6,20, pOnczek-v2-64k i pOnczek-v3-64k 6,09 (9% korpusu v3 to dane agentowe), v6.0c 6,03.
- Podział sesji na te, których definicje mają trafienie (493 sesje), i te bez trafienia (623 sesje) nie rozstrzyga
  sprawy (BPT definicji w formacie `slayer`, 64K). Względem pOnczek-v3-64k v6.0c ma +1,3% z trafieniem i −0,3% bez
  trafienia, względem v5.2 −3,8% i −8,6%: w obu porównaniach v6.0c wypada relatywnie lepiej na sesjach z
  trafieniem. Względem indor-tokenizer-64k-v2.4c jest odwrotnie (+24% i +31%). Obie grupy sesji różnią się przy tym
  składem środowisk, więc różnic nie da się przypisać samym trafieniom.
- v6.0c jest w czołówce, bo jest dobry w obu częściach naraz. Na reszcie sesji w 64K lepszy jest tylko
  indor-tokenizer-64k-v2.4c (4,05 wobec 3,93), który z kolei słabo kompresuje definicje (4,83).

**Prawdopodobna przyczyna: tokenizery GregA uczyły się na sesjach agentowych w tej postaci, w jakiej czyta je
model.** Nigdy nie był to zapis całej rozmowy jako dokument JSON, w którym treść wiadomości jest napisem ze znakami
ucieczki (`{"role": "user", "content": "linia\nlinia"}`). Zawsze była to treść już wyjęta z takiego zapisu. Wyniki
narzędzi zostawały takie, jakie zwróciło narzędzie, więc JSON z API też w nich jest:

- v5.2: całe sesje wyrenderowane formatem czatu Slayera (ChatML, bloki JSON w stylu Hermes), czyli tym samym zapisem
  co format `slayer` tutaj. Tekst był cięty na 9 znacznikach czatu (`<|im_start|>`, `<tool_call>` i pozostałe), więc
  żaden wyuczony token ich nie obejmuje (`../published/v5.2/bom-v5.2.json`, `chat_sources` i `markers`).
- v6.0c: same treści wiadomości (użytkownik, model, argumenty wywołań jako zwykły JSON, wyniki narzędzi) z odkodowanymi
  znakami ucieczki, bez otoczki ChatML, a definicje narzędzi jako zwykły JSON (decyzja 10 w
  [`../code/DESIGN.md`](../code/DESIGN.md), `../published/v6.0c/bom-v6.json`).

ChatOutEval mierzy właśnie taki tekst: treść po wyrenderowaniu szablonem, bez tokenów specjalnych. Rozkład tekstu
treningowego GregA jest więc bliski rozkładowi tekstu w benchmarku. Tokenizer uczony na surowym JSON z API uczy się
między innymi ciągów ze znakami ucieczki, których model w czacie nie widzi. To hipoteza: nie sprawdzono jej
tokenizerem kontrolnym uczonym na tych samych danych w surowym JSON.

## Pliki

| plik | zawartość |
|---|---|
| `chatouteval.py` | CLI (`prepare`, `run`), `evaluate`, `measure`, wzór wyniku (`values`, `TOOLS_WEIGHT`), `scores`, `means`, raport |
| `leaderboard.py` | przedziały ufności (bootstrap) i eksport w schemacie danych leaderboardu |
| `toksource.py` | wczytywanie tokenizerów: plik, Hub, GitHub, lista tokenizerów leaderboardu |
| `formats.py` | formaty czatu: renderer Slayera, szablony Jinja, usuwanie tokenów specjalnych, sprawdzenie z Hubem |
| `templates/` | szablony czatu bez zmian względem oryginału, licencje, `format.json` |
| `sessions.py` | przypięte zbiory, konwersja do jednego formatu sesji, `prepare`, odczyt |
| `words.py` | liczba słów treści sesji (port z Multilingual Tokenizer Leaderboard) |
| `test_chatouteval.py` | testy |
| `board/` | wynik dla wszystkich tokenizerów Slayer of Tokenizers Leaderboard i dwóch spoza niej w schemacie danych tablicy, z opisem |
