# GregA v5.2: tokenizery dla modelu agentowego

Tokenizery trenowane na tekście, który model agentowy czyta w praktyce: definicjach narzędzi, wywołaniach i wynikach
narzędzi w formacie czatu Slayer1B, wymieszanym z ogólnym tekstem polskim i angielskim. To świadomy wybór pod model
agentowy: w korpusie tokenizera czaty z narzędziami to 36% tekstu, a w danych pretreningu Slayer1B 1.12 bloki
wywołań narzędzi to 6,32% tokenów. Na całym `test_id` tekstu ogólnego (C4, FineWeb-2, SpeakLeash, Wikipedia; 8–25 mln znaków
na źródło) pojawia się tylko 3,8–6,6 tys. z 16 384 superwords (patrz niżej) w 64k, choć te, które się pojawiają, dają
9–17% tokenów. Reszta embeddingów superwords będzie w ogólnym pretreningu trenowana rzadko.

> Wszystkie liczby w tym pliku mierzą kompresję, czyli ile tekstu mieści się w jednym tokenie. Nie mierzą jakości
> modelu: to rozstrzygnęłyby dopiero treningi porównawcze modeli różniących się tylko tokenizerem.

- `GregA-v5.2-64k.json`, `GregA-v5.2-128k.json` (w tym folderze): opublikowane tokenizery, [`bom-v5.2.json`](bom-v5.2.json): ich BOM.
- `tokenizer_config.json`, `special_tokens_map.json`: wspólna konfiguracja obu plików dla `transformers`.
- Kod v5.2 nie jest częścią repozytorium (wersje przed v6 to niepublikowane eksperymenty). Metodę v5.2 kontynuuje
  kod v6 w [`GregA/code/`](../../code/DESIGN.md); renderer czatu `GregA/code/chat_render.py` jest ten sam.
- [`GregA/tokenizer-inspector/`](../../tokenizer-inspector/README.md): lokalna aplikacja do oglądania, jak różne tokenizery dzielą ten sam tekst.

## Opublikowane tokenizery

| nazwa | plik | słownik | z tego superwords | SHA-256 |
|---|---|---:|---:|---|
| **GregA v5.2 64k** | [`GregA-v5.2-64k.json`](GregA-v5.2-64k.json) | 65 536 | 16 384 | `6f54d40fe79a5acaf7a8c6b2a02a07eccbac678657d7a5618c17bc470c0849b5` |
| **GregA v5.2 128k** | [`GregA-v5.2-128k.json`](GregA-v5.2-128k.json) | 131 072 | 32 768 | `b264754e0583aac971bc30e6f1a72616b1c24777d072d9a424a5923fe2c63925` |

Format: plik `tokenizer.json` biblioteki Hugging Face `tokenizers` (0.22.2), byte-level, bez normalizacji. Przy modelu
około 1B parametrów rozsądniejszym kandydatem jest 64k: 128k daje 10–15% więcej znaków na token (C4 en +10%,
FLORES+ polski +15%), ale podwaja macierz embeddingów, która przy takim modelu jest wyraźną częścią parametrów.

```python
from tokenizers import Tokenizer
tok = Tokenizer.from_file("GregA/published/v5.2/GregA-v5.2-64k.json")
tok.encode_special_tokens = True   # dla niezaufanego tekstu: napis "<|im_end|>" zostaje zwykłym tekstem
ids = tok.encode("...", add_special_tokens=False).ids
```

W `transformers` (`AutoTokenizer`) oba pliki dzielą jedną konfigurację z tego folderu. Plik tokenizera trzeba wskazać,
bo w folderze nie ma `tokenizer.json`:

```python
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("GregA/published/v5.2",
                                    tokenizer_file="GregA/published/v5.2/GregA-v5.2-64k.json")
# bos = eos <|endoftext|> = 65299, pad <|pad|> = 65282 (128k: 130835, 130818)
text = tok.apply_chat_template(messages, tools=tools, tokenize=False)   # format czatu Slayer1B
```

Wyznacznikiem konfiguracji jest format czatu Slayer1B (`chatfmt.py`): `<|endoftext|>` to BOS i EOS, a `<|im_end|>`
kończy turę. `pad_token` to `<|pad|>` z bloku zespołu. `tokenizer_config.json` zawiera `chat_template`, który przy budowie v5.2 dał znak w znak pole
`text` wszystkich 15 336 przypadków `dataset04` i `dataset05` z `gangel/agent-sbx-slayer-tool-calling` (tego
sprawdzenia nie ma w repozytorium). Narzędzia i
wywołania mogą być płaskie (`{"name", ...}`) albo w zapisie `transformers` (`{"type": "function", "function": ...}`),
a argumenty jako słownik.

- `split_special_tokens=false` (domyślne w `transformers`): dzięki temu `apply_chat_template(tokenize=True)` daje
  znaczniki jako pojedyncze tokeny. Niezaufany tekst (treść wiadomości, tekst do pretreningu) koduj z
  `split_special_tokens=True`, inaczej napis `<tools>` w zwykłym tekście zamieni się w token specjalny.
- `add_special_tokens=True` nie dodaje BOS ani EOS (tokenizer nie ma post-processora). Szablon czatu sam zaczyna
  rozmowę od `<|endoftext|>`, a separatory dokumentów w pretreningu wstawia pipeline.

Znaczniki mają ogólne nazwy (`<tools>`, `<tool_call>`), więc przy `encode_special_tokens=False` zwykły tekst
„Zobacz `<tools>` w HTML” dostaje token specjalny. Tekst do pretreningu i treści wiadomości koduj z
`encode_special_tokens=True`, a znaczniki wstawiaj po ID.

**Tokeny specjalne:** blok 256 ID na końcu słownika w układzie zespołu (tok64k, pOnczek v2, Slayer v8), czyli
65280–65535 w 64k i 130816–131071 w 128k. W 128k zespół nie ma jednego układu: pOnczek 128k też ma blok na
końcu, tok128k Ani ma go na 65280–65535, w środku słownika. 19 nazwanych tokenów zespołu (`<|eot|>`, `<|bos|>`, `<|pad|>`,
`<|im_start|>`, `<|im_end|>`, tokeny FIM, `<|think_start|>`/`<|think_end|>`, `<|tool_call_start|>`, …,
`<|file_sep|>`) ma te same pozycje co u Ani. Na pozycjach 19–25, w miejscu `<|reserved_0|>`..`<|reserved_6|>` z tok64k,
leży 7 znaczników formatu czatu Slayer1B (`chatfmt.py`), których blok zespołu nie ma: `<|endoftext|>`, `<tools>`,
`</tools>`, `<tool_call>`, `</tool_call>`, `<tool_response>`, `</tool_response>`. W 64k to ID 65299–65305. Reszta
to `<|reserved_7|>`..`<|reserved_236|>`, na tych samych ID co w tok64k. Test tokenów sterujących Arka
(`Arek/Slayer/slayer-v8-64k/code/v8_special_test.py`) przechodzi dla obu plików.

## Na czym trenowane: wyrenderowany ChatML, nie surowy JSON zbiorów

**Źródła agentowe trafiają do treningu jako gotowy tekst czatu**, czyli dokładnie to, co model dostaje na wejściu.
Nie jest to surowy JSON z plików zbiorów. Każdą rozmowę ze zbioru (wiadomości i definicje narzędzi) przepisuję do
wspólnej postaci, a [`GregA/code/chat_render.py`](../../code/chat_render.py) renderuje ją w format
czatu Slayer1B (`slayer-chatml-hermes`). Przykład, krótka sesja wyrenderowana tym kodem:

```text
<|endoftext|><|im_start|>system
Jesteś asystentem.

# Tools

You can call functions to help with the user's request. Available functions:
<tools>
{"name": "get_weather", "description": "Weather", "parameters": {"type": "object"}}
</tools>

To call a function, reply with one or more blocks:
<tool_call>
{"name": "<function name>", "arguments": {<arguments as JSON>}}
</tool_call>
Function results come back in a tool message inside <tool_response></tool_response>. Use them to answer the user.<|im_end|>
<|im_start|>user
Pogoda?<|im_end|>
<|im_start|>assistant
<tool_call>
{"name": "get_weather", "arguments": {"city": "Gliwice"}}
</tool_call><|im_end|>
<|im_start|>tool
<tool_response>
{"t": 3}
</tool_response><|im_end|>
<|im_start|>assistant
3 stopnie.<|im_end|>
```

- ChatML: tury `<|im_start|>rola ... <|im_end|>`. Definicje narzędzi to linie JSON w `<tools>` w turze systemowej,
  wywołania i wyniki to bloki `<tool_call>` i `<tool_response>` w stylu Hermes. Kolejne wiadomości narzędzia są
  scalane w jedną turę, rozumowanie (reasoning) nie jest renderowane.
- Renderer odtwarza `chatfmt.py` ze Slayer1B-1.10-Instruct: przy budowie v5.2 dał dokładnie pole `text` wszystkich 6780
  przypadków `dataset04` z [`gangel/agent-sbx-slayer-tool-calling`](https://huggingface.co/datasets/gangel/agent-sbx-slayer-tool-calling);
  test regresyjny na 2 przypadkach: `GregA/code/test_chat_render.py`.
- Przed treningiem tekst jest cięty na znacznikach, więc żaden zwykły token nie obejmuje znacznika ani jego
  fragmentu. Żaden token nie przechodzi też przez nową linię, więc nagłówek roli (`assistant`) nigdy nie skleja się
  z treścią tury, a prompt kończący się na `<|im_start|>assistant\n` koduje się tak samo jak w treningu.
- Tekst ogólny (C4, FineWeb-2, SpeakLeash, Wikipedia) idzie bez zmian, jako zwykły tekst.
- **Powtórki liczone raz:** w każdym źródle fragment tekstu między znacznikami od 200 znaków (ten sam prompt
  systemowy, ta sama lista narzędzi, ten sam dokument) trafia do treningu tylko przy pierwszym wystąpieniu.
  terminalbench, który ma około 385 przebiegów każdego z 89 zadań, bierze co 10. przebieg każdego zadania. Limit
  terminalbench usunął 869 mln znaków (967 mln → 98 mln), a deduplikacja kolejne 827 mln: etap 1 uczy się na
  3,56 mld znaków, z czego 36% to czaty ChatML (1,29 mld), a 64% tekst
  ogólny.

## Metoda: SuperBPE w dwóch etapach

1. **Etap 1:** zwykłe BPE do 48 896 tokenów (128k: 98 048), z regexem dzielącym tekst na słowa, cyfry,
   ciągi interpunkcji i białe znaki. Interpunkcja nie zabiera nowej linii za sobą, a nowa linia bierze tylko spacje
   przed sobą.
2. **Etap 2:** 1/4 słownika to superwords, czyli tokeny przechodzące przez spacje i interpunkcję, np. `", "` albo
   ` return self.`. Granice stawia już tylko regex dla cyfr, nowych linii i spacji na końcu. Etap 2 dostaje małe
   źródła agentowe w całości, a pozostałe źródła co 15. wiersz (61 866 wierszy, 373 mln znaków po deduplikacji).
3. **Cyfry:** grupy po 3 liczone od prawej: `2026` daje `2·026`, a `1000000` daje `1·000·000`. Na tych samych
   danych daje to ten sam zbiór tokenów i tę samą kompresję na `val` co grupy od lewej (`202·6`); różnią się
   miejsca cięcia, kolejność scaleń i numeracja ID. Pojedyncze cyfry, jak w tok64k, kosztowały 7,2% kompresji na
   `val`. Część ułamkowa też jest liczona od prawej (`3.14159` daje `3·.·14·159`).
4. **Filtr zapamiętanych superwords:** deduplikacja usuwa tylko dokładne kopie, a prawie identyczne wyniki narzędzi
   dalej dawały superwords, np. nazwę pliku z 363 przebiegów jednego zadania terminalbench (` my_warrior.red`) albo
   identyfikatory jednego projektu z 81 sesji codex (`-candidate-visualblockq-leanmix`). Etap 2 uczy się więc
   dłuższej listy kandydatów, a superword wchodzi do słownika tylko wtedy, gdy występuje (razem z dłuższymi tokenami
   zbudowanymi na nim) w co najmniej 10 różnych grupach wierszy etapu 2. Grupa to projekt dla codex (linia
   `Working directory:` promptu systemowego, 4 projekty w `train`), a sesja, zadanie, zapytanie albo dokument dla
   pozostałych źródeł. Odpadło 1947 kandydatów w 64k i 5423 w 128k, plus tokeny zbudowane na nich. Formaty
   wspólne dla wielu zadań zostają, np. ` [ref=e` z Playwright i szablon ToolBench. Koszt: codex jest jednym
   projektem w `train` i w `test_id`, więc na codex `test_id` kompresja spada o ok. 18% (to były zapamiętane nazwy).
5. **Znaki ucieczki w JSON-ie:** kod i listingi w argumentach i wynikach narzędzi są zapisane w napisach JSON, gdzie
   nowa linia to dosłowne `\n`. Taki znak ucieczki (`\n`, `\r`, `\t`, nie po ukośniku) razem ze spacjami przed nim jest
   osobnym kawałkiem w obu etapach, więc żaden token nie przechodzi przez nową linię zapisaną w JSON-ie (wcześniej np.
   `.py\ndrwxrwxr-x`). Kilka tokenów (6 w 64k, 18 w 128k, np. `\ntotal`) powstaje tylko po ukośniku, w podwójnie
   escapowanym JSON-ie. Surowa ścieżka Windows w zwykłym tekście (`M:\Codex\new`) dzieli się na `\n`.

Decyzje projektowe (granice na nowej linii i znakach ucieczki, deduplikacja, reguła cyfr, filtr superwords) zapadały
na zbiorze walidacyjnym `val`, wyciętym z `train` całymi sesjami i zadaniami, nie na testach. Reguły („pojedyncze
cyfry, jeśli kosztują mniej niż 1%”, „granica na znakach ucieczki, jeśli kosztuje najwyżej 1%”) ustaliłem przed
pomiarem; znaki ucieczki kosztowały 0,4%. Grupowanie codex po projekcie wybrałem po niezależnej walidacji: filtr po
sesjach zostawiał nazwy projektu. Wersja końcowa uczy się na całym `train` razem z `val`.

## BOM: co jest w `train`, `val` i testach

Pełny BOM obu tokenizerów: **[`bom-v5.2.json`](bom-v5.2.json)**. Każde źródło przypięte do rewizji (`repo@commit`) z
licencją i regułą podziału, dla każdego źródła wiersze i znaki w etapach 1 i 2 (także ile znaków powtórek
pominięto), `val`, `test_id` i `test_ood`, format tekstu (ChatML albo zwykły tekst), regexy, filtr superwords, układ tokenów
specjalnych, konfiguracja `transformers` (z szablonem czatu) oraz SHA-256 pełnego BOM-u korpusu (pliki, sumy kontrolne każdego pobranego pliku).

Korpus: *Slayer tokenizer corpus v2*, to korpus v1 plus SpeakLeash (10% dokumentów o jakości HIGH, 16 zbiorów)
i 2% angielskiej Wikipedii. `val` jest podzbiorem `train`, a nie testem: te wiersze odkładałem przy porównywaniu
wariantów, a GregA v5.2 uczył się już na nich.

## Higiena tokenizera

| tokenizer | tokeny specjalne | tokeny przez nową linię | tokeny przez `\n` w JSON-ie | rola + treść | `2026` | `1000000` | `3.14159` |
|---|---:|---:|---:|---:|---|---|---|
| GregA v5.2 64k | 256 | 0 | 0 | 0 | `2·026` | `1·000·000` | `3·.·14·159` |
| GregA v5.2 128k | 256 | 0 | 0 | 0 | `2·026` | `1·000·000` | `3·.·14·159` |
| pOnczek v2 64k | 256 | 0 | 56 | 0 | `2026` | `1000000` | `3.·14·159` |
| tok64k (Ania) | 256 | 0 | 3 | 0 | `2·0·2·6` | `1·0·0·0·0·0·0` | `3·.·1·4·1·5·9` |
| Slayer v8 64k (Arek) | 256 | 593 | 0 | 0 | `202·6` | `100·000·0` | `3·.·141·59` |

## Wyniki testów

Znaki na token, więcej = lepiej. Znaczniki czatu są wycięte przed liczeniem, parsowanie tokenów specjalnych
wyłączone. Każdy tokenizer porównuję z tokenizerami zespołu tego samego rozmiaru, pogrubienie oznacza najlepszy
wynik w wierszu. „↳” to części czatu liczone osobno: definicje narzędzi, wyniki i wywołania. Kontrole to FLORES+
devtest (polski, angielski) i kod biblioteki standardowej Pythona.

Co jest uczciwe, a co nie:

- **`test_ood`** (dataset05 z przemianowanymi narzędziami, zadania MCP-Atlas używające serwerów nieobecnych w
  treningu, ToolBench z nieznanymi narzędziami), **FLORES+** i **kod** to teksty spoza rozkładu treningowego GregA.
  Zastrzeżenie: w ToolBench i dataset05 harness (prompt systemowy, sposób zapisu narzędzi) jest ten sam co w `train`;
  nowe są tylko narzędzia. Najbliżej rozkładu spoza treningu jest MCP-Atlas: 54,5% wyników narzędzi w teście (500 z
  918) pochodzi z serwerów nieobecnych w treningu, reszta z serwerów, które w treningu są.
- **`test_id`** to inne dokumenty z tych samych źródeł co trening. GregA widział ten rozkład, tokenizery zespołu
  nie, więc tu ma przewagę. W playwright_mcp 416 z 1425 wierszy testu ma to samo zapytanie co wiersz w `train`.
- slayer-v2 128k Arka trenował na próbce SpeakLeash, więc mógł widzieć część dokumentów z `test_id · speakleash_pl`.

### 64k

| split · źródło | tekst | **GregA v5.2 64k** | pOnczek v2 64k | tok64k (Ania) | Slayer v8 64k (Arek) |
|---|---|---:|---:|---:|---:|
| test_ood · dataset05 | całość | **4,86** | 4,42 | 4,01 | 3,63 |
| test_ood · dataset05 | ↳ definicje narzędzi | **6,90** | 5,69 | 5,50 | 3,94 |
| test_ood · dataset05 | ↳ wyniki narzędzi | **3,76** | 3,63 | 3,14 | 3,33 |
| test_ood · dataset05 | ↳ wywołania narzędzi | **4,36** | 4,15 | 3,61 | 3,25 |
| test_ood · mcp_atlas | całość | **3,69** | 3,59 | 3,13 | 3,30 |
| test_ood · mcp_atlas | ↳ wyniki narzędzi | **3,62** | 3,53 | 3,07 | 3,26 |
| test_ood · mcp_atlas | ↳ wywołania narzędzi | **4,64** | 4,28 | 4,05 | 3,22 |
| test_ood · toolbench | całość | **8,59** | 6,16 | 5,77 | 4,33 |
| test_ood · toolbench | ↳ definicje narzędzi | **8,80** | 6,18 | 5,78 | 4,27 |
| test_id · c4_en | całość | 5,05 | **5,13** | 4,88 | 4,87 |
| test_id · c4_pl | całość | **4,02** | 3,96 | 3,65 | 3,78 |
| test_id · codex | całość | **3,50** | 3,09 | 2,70 | 3,00 |
| test_id · codex | ↳ wyniki narzędzi | **3,44** | 3,05 | 2,64 | 3,00 |
| test_id · codex | ↳ wywołania narzędzi | **3,70** | 3,17 | 2,88 | 2,76 |
| test_id · dataset05 | całość | **5,01** | 4,59 | 4,09 | 3,84 |
| test_id · dataset05 | ↳ definicje narzędzi | **7,74** | 5,77 | 5,61 | 4,01 |
| test_id · dataset05 | ↳ wyniki narzędzi | **4,22** | 4,13 | 3,46 | 3,70 |
| test_id · dataset05 | ↳ wywołania narzędzi | **4,77** | 4,74 | 4,48 | 4,03 |
| test_id · fineweb2_pl | całość | 4,76 | 4,60 | **4,78** | 4,58 |
| test_id · playwright_mcp | całość | **5,76** | 3,85 | 3,29 | 3,48 |
| test_id · playwright_mcp | ↳ definicje narzędzi | **8,65** | 6,87 | 6,67 | 4,19 |
| test_id · playwright_mcp | ↳ wyniki narzędzi | **5,42** | 3,51 | 2,96 | 3,36 |
| test_id · playwright_mcp | ↳ wywołania narzędzi | **4,53** | 3,99 | 3,80 | 2,93 |
| test_id · speakleash_pl | całość | **4,59** | 4,34 | 4,46 | 4,26 |
| test_id · toolbench | całość | **8,20** | 6,19 | 5,74 | 4,30 |
| test_id · toolbench | ↳ definicje narzędzi | **8,31** | 6,21 | 5,74 | 4,25 |
| test_id · wikipedia_en | całość | **4,55** | 4,39 | 4,07 | 4,17 |
| kontrola | FLORES+ polski | 4,80 | 4,65 | **4,86** | 4,66 |
| kontrola | FLORES+ angielski | 5,19 | **5,31** | 5,06 | 5,20 |
| kontrola | Python 3.13.15, kod stdlib (json, argparse) | 4,50 | **4,70** | 4,62 | 4,59 |

### 128k

| split · źródło | tekst | **GregA v5.2 128k** | pOnczek 128k | tok128k (Ania) | slayer-v2 128k (Arek)¹ |
|---|---|---:|---:|---:|---:|
| test_ood · dataset05 | całość | **5,47** | 4,81 | 4,34 | 2,98 |
| test_ood · dataset05 | ↳ definicje narzędzi | **7,92** | 6,19 | 6,06 | 2,96 |
| test_ood · dataset05 | ↳ wyniki narzędzi | **4,25** | 3,92 | 3,37 | 2,88 |
| test_ood · dataset05 | ↳ wywołania narzędzi | **4,81** | 4,62 | 3,90 | 2,74 |
| test_ood · mcp_atlas | całość | **3,94** | 3,91 | 3,34 | 2,88 |
| test_ood · mcp_atlas | ↳ wyniki narzędzi | **3,86** | 3,86 | 3,27 | 2,87 |
| test_ood · mcp_atlas | ↳ wywołania narzędzi | **5,18** | 4,74 | 4,27 | 2,56 |
| test_ood · toolbench | całość | **9,12** | 6,68 | 6,11 | 3,17 |
| test_ood · toolbench | ↳ definicje narzędzi | **9,32** | 6,70 | 6,12 | 3,13 |
| test_id · c4_en | całość | 5,58 | **5,64** | 5,36 | 3,66 |
| test_id · c4_pl | całość | **4,52** | 4,50 | 4,02 | 4,19 |
| test_id · codex | całość | **3,65** | 3,28 | 2,84 | 2,45 |
| test_id · codex | ↳ wyniki narzędzi | **3,58** | 3,23 | 2,77 | 2,45 |
| test_id · codex | ↳ wywołania narzędzi | **3,82** | 3,43 | 3,09 | 2,30 |
| test_id · dataset05 | całość | **5,58** | 5,03 | 4,40 | 3,12 |
| test_id · dataset05 | ↳ definicje narzędzi | **9,12** | 6,34 | 6,11 | 3,08 |
| test_id · dataset05 | ↳ wyniki narzędzi | **4,62** | 4,52 | 3,69 | 3,05 |
| test_id · dataset05 | ↳ wywołania narzędzi | **5,23** | 5,22 | 4,84 | 3,17 |
| test_id · fineweb2_pl | całość | **5,41** | 5,32 | 5,38 | 5,15 |
| test_id · playwright_mcp | całość | **6,05** | 4,08 | 3,46 | 3,09 |
| test_id · playwright_mcp | ↳ definicje narzędzi | **9,17** | 7,50 | 7,25 | 3,05 |
| test_id · playwright_mcp | ↳ wyniki narzędzi | **5,69** | 3,71 | 3,11 | 3,09 |
| test_id · playwright_mcp | ↳ wywołania narzędzi | **4,82** | 4,30 | 4,07 | 2,50 |
| test_id · speakleash_pl | całość | **5,21** | 4,97 | 4,99 | 4,89 |
| test_id · toolbench | całość | **8,83** | 6,70 | 6,08 | 3,17 |
| test_id · toolbench | ↳ definicje narzędzi | **8,94** | 6,71 | 6,08 | 3,14 |
| test_id · wikipedia_en | całość | **5,03** | 4,83 | 4,45 | 3,45 |
| kontrola | FLORES+ polski | **5,52** | 5,44 | 5,51 | 5,41 |
| kontrola | FLORES+ angielski | 5,78 | **5,89** | 5,60 | 3,69 |
| kontrola | Python 3.13.15, kod stdlib (json, argparse) | 4,84 | **5,01** | 4,93 | 3,41 |

¹ Arek publikuje slayer-v2 we własnym formacie JSON. Mój skrypt konwersji przepisał go do formatu
Hugging Face: wszystkie 127 744 scalenia się zgadzają, tekst testowy wraca bez zmian. Regex pre-tokenizacji
(cl100k z pełnymi ciągami cyfr) pochodzi z opisu w jego README, bo w repo nie ma kodu tej wersji. Ma 128 000
tokenów, nie 131 072.

Krótko:

- **Tekst agentowy:** GregA v5.2 prowadzi na `test_ood`. W 64k nad pOnczkiem v2: dataset05 +10%, ToolBench +39%,
  MCP-Atlas +2,8%. W 128k nad pOnczkiem 128k: +14%, +37% i +0,6%. Przewaga na ToolBench to głównie znajomość
  szablonu zbioru, nie uogólnienie: ten sam prompt systemowy ToolBench jest we wszystkich wierszach `train` i
  testu, a tura systemowa (do pierwszego `<|im_end|>`) to 93,7% znaków testu. Na turze systemowej v5.2 64k ma
  8,80 wobec 6,18 pOnczka v2, na reszcie rozmowy 6,36 wobec 5,88 (+8,2%). Najmniej znanym tokenizerowi testem
  agentowym jest MCP-Atlas, a tam przewaga jest mała.
- **Tekst ogólny:** blisko najlepszych. 64k: C4 polski najlepszy, FLORES+ polski −1,2% do tok64k, FLORES+
  angielski −2,3% do pOnczka v2. 128k: C4 polski i FLORES+ polski najlepsze, angielski −1,9%.
- **Słabość: kod.** Na kodzie Pythona GregA v5.2 jest za zespołem: 64k −4% do pOnczka v2, 128k −3,5%. Korpus nie ma
  osobnego źródła kodu, a deduplikacja usunęła powtórzony kod z codex i terminalbench.

## Odtworzenie

Kod v5.2 (trening `train_v5.py`, ewaluacja, konwersja tokenizera Arka) nie jest publikowany. Korpus v2,
na którym trenowano v5.2, budują `GregA/code/build_corpus.py`, `build_corpus_v2.py` i `make_val.py`
(kolejność w [`GregA/code/DESIGN.md`](../../code/DESIGN.md)); SHA-256 jego `bom.json` podaje `bom-v5.2.json`. Każdy trening
trwał około 7 minut na CPU, szczyt pamięci 10 GB. Ścieżki `trajectories/code/…` w `bom-v5.2.json` i w komentarzu
`tokenizer_config.json` to dawny układ repozytorium; `chat_render.py` i `build_corpus*.py` są teraz w `GregA/code/`.
