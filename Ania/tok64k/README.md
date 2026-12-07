# tok64k: tokenizer 64K dla polskiego, angielskiego, kodu i narzędzi (kandydat na przegląd 08.12)

Byte-level BPE, 65 536 ID, nowy projekt **superwordów w obrębie linii**: 48 896 tokenów bazowych (256 bajtów +
48 640 scaleń), 16 384 superwordów, które mogą łączyć słowa **razem z interpunkcją i pojedynczymi spacjami**
(`": {"type": "`, `self.assertEqual(`, `, że`, ` dla dorosłych`), oraz 256 tokenów strukturalnych na tych samych
ID co Slayer v8 (65 280–65 535). Plik: `tokenizer.json` (= `code/out/lines16p.json`, sha256 w
`code/out/lines16p_manifest.json`). Wersja 128K tym samym przepisem: `code/out/lines128p.json`.

> Liczby niżej mówią, jak oszczędnie tokenizer koduje tekst, nie jak dobry będzie model. To rozstrzygną
> miniaturki (`code/mini/`), których jeszcze nie odpaliliśmy.

## Wynik: bajty na token (↑ lepiej), 14 odłożonych plików

Pliki testowe (`bench/manifest.json`): FLORES+ devtest PL/EN, UD Polish-PDB, pliki odłożone Arka (FineWeb-2,
FinePDFs, Wolne Lektury, Dziennik Ustaw, FineWeb-Edu, FineMath, codeparrot), kod z 10 repo z lat 2024–25,
BFCL v4 w formacie Hermes/Qwen, `tools/list` z 9 serwerów MCP, odtworzony bench agentowy Arka. Żaden nie był
w korpusie tokenizera (`corpus/excluded.json`).

| tokenizer | słownik | PL | EN | kod | agent | matematyka |
|---|---:|---:|---:|---:|---:|---:|
| **tok64k (lines16p)** | 65 536 | **4,821** | **5,332** | **4,296** | **5,521** | **3,976** |
| Slayer v8 (Arek) | 65 536 | 4,515 | 5,168 | 3,926 | 4,140 | 3,844 |
| tok128k (lines128p) | 131 072 | 5,409 | 5,923 | 4,631 | 5,930 | 4,276 |
| Bielik v3 APT4 | 32 000 | 4,092 | 2,899 | 1,764 | 2,051 | 2,234 |
| EuroLLM 9B | 128 000 | 3,664 | 4,480 | 2,888 | 3,237 | 3,083 |
| Mistral Tekken = PLLuM 12B | 131 072 | 3,124 | 4,723 | 3,917 | 3,901 | 3,433 |
| Llama 3 | 128 256 | 2,798 | 4,841 | 4,213 | 4,079 | 3,610 |
| Qwen3 | 151 669 | 2,891 | 4,755 | 4,161 | 4,037 | 3,438 |

Wobec v8: PL +6,8%, EN +3,2%, kod +9,4%, agent +33%, matematyka +3,4%. Kod powyżej Llamy 3 przy słowniku 2×
mniejszym. Pełne tabele (20 tokenizerów, per plik): `results/bench.md`.

**To, co model generuje przy narzędziach** (same segmenty `<tool_call>…</tool_call>` z BFCL i benchu Arka,
173 kB): 4,65 B/token wobec v8 3,23 (+44%) i Qwen3 3,95 (+18%). **Schematy narzędzi w kontekście**
(`<tools>…</tools>`, 1,16 MB): 6,78 wobec v8 4,21 (+61%).

Część zysku na agencie to szablon promptu systemowego Hermes nauczony jako superwordy
(`" are provided with function"`): przy naszym formacie to realnie krótszy kontekst, ale zależny od tego
brzmienia szablonu.

## Drugi, nieoglądany zestaw (bench2)

Kandydata wybraliśmy spośród ~20 wariantów na plikach z tabeli wyżej, więc te liczby mogą być optymistyczne.
Drugi zestaw zbudowany po wyborze, rozłączny z korpusem i z pierwszym benchem (`bench2/manifest.json`, sprawdzone
przed pobraniem): FLORES+ dev, inny plik FineWeb-2 i FineWeb-Edu, artykuły polskiej Wikipedii nowsze niż dump
z korpusu, 7 repo z 2025 r., rozmowy APIGen-MT w formacie Hermes (licencja NC, tylko do pomiaru) i `tools/list`
z 4 innych serwerów MCP.

| bajty na token | PL | EN | kod | agent | same `<tool_call>` | MCP |
|---|---:|---:|---:|---:|---:|---:|
| **tok64k (lines16p)** | **4,926** | **5,411** | **4,583** | **5,728** | **4,602** | **7,068** |
| Slayer v8 | 4,569 | 5,249 | 4,149 | 4,053 | 3,217 | 4,824 |
| tok128k (lines128p) | 5,576 | 6,002 | 4,970 | 6,014 | 4,773 | 7,398 |
| Llama 3 | 2,848 | 4,887 | 4,497 | 3,985 | 3,272 | 4,818 |
| Qwen3 | 2,920 | 4,803 | 4,455 | 3,825 | 3,090 | 4,791 |

Na świeżych danych przewaga nad v8 jest **większa**, nie mniejsza: PL +7,8%, EN +3,1%, kod +10,5%, agent
+41%, same wywołania narzędzi +43%. Kod powyżej Llamy 3 (+1,9%). Pełne tabele: `results/bench2.md`.

## Co jest inaczej niż w v8

1. **Superwordy w obrębie linii, nie tylko między słowami.** v8 (i SuperBPE w wersji Arka) łączy tylko ciągi
   liter przez spacje. Tu etap 2 widzi całe kawałki linii: litery, interpunkcję i pojedyncze spacje, bez nowych
   linii, cyfr i ciągów 2+ spacji. Stąd skok na kodzie i JSON-ie: `": "`, `", "`, `") {`, `"type": "`.
2. **Bez martwych tokenów, z dowodem z konstrukcji.** Etap 1 dzieli tekst tak, że każda granica wewnątrz
   kawałka linii to litera|interpunkcja, interpunkcja|litera albo x|spacja+x, a żadne scalenie bazowe nie
   przechodzi przez taką granicę. Podział bazowy w kawałku = podział z etapu 1. Pomiar: 0 tokenów nieosiągalnych
   (v8: 74, `" don't"`, `" I'm"`). Wariant z jednym znakiem interpunkcji doklejanym do słowa (`lines2s8`)
   łamie tę zasadę: +1% na kodzie, ale 32 martwe tokeny i 2× wolniejsze kodowanie, więc odrzucony.
3. **Nowa linia razem z wcięciem to jeden kawałek** (`"\n        "`), więc linia kodu nie zaczyna się od dwóch
   tokenów białych znaków.
4. **Liczby w grupach po 3 od prawej** (`1·234·567`; v8: `123·456·7`). Cięcie od prawej daje lepszą arytmetykę
   niż od lewej (Singh i Strouse 2024, arXiv 2402.14903). Superwordy nie przechodzą przez cyfry.
5. **Polskie znaki rozłożone (NFD) jak w v8**: bez normalizera w pliku, 20% polskich dokumentów drugi raz w NFD.
   HF, vLLM i llama.cpp liczą tak samo (1,09×), zapis bajt w bajt. Wariant z normalizerem NFC odrzucony: llama.cpp
   go ignoruje i tam tekst NFD kosztował 2,1×.
6. **Tokeny sterujące tylko `<|...|>`.** Konwerter llama.cpp oznacza inne dodane tokeny (`<tool_call>`, `<think>`)
   jako zwykłe i llama.cpp zamienia ich napis w token nawet w niezaufanym tekście (Qwen3: 12/34 trafień w naszym
   teście). Tagi Hermes zostają zwykłym tekstem, a BPE i tak nauczyło się `<tool_call>` i `</tool_call>` jako
   pojedynczych zwykłych tokenów. Całe wywołanie `get_weather` z argumentem to 13 tokenów.
7. **Korpus agentowy w formacie docelowym**: 69% domeny agent to Hermes/Qwen (glaive, glaive-pl, xLAM, APIGen,
   Nemotron, Toucan bez CJK), schematy w 3 formatach, ślady rozumowania OpenThoughts i polskie CoT.
   Mix próbki 2,5 GB: PL 40%, EN 20%, kod 25%, matematyka 4%, agent 11%.

## Higiena i koszty

| | tok64k | Slayer v8 |
|---|---:|---:|
| tokeny, których nie da się wyprodukować z tekstu | **0** | 74 |
| `decode(encode(x)) == x`, 26 tys. dokumentów + 46 tys. napisów, bajt w bajt | 0 błędów | 0 błędów |
| polski w NFD, ile razy więcej tokenów (HF = llama.cpp) | 1,09 | 1,09 |
| najdłuższy token | 32 B | 41 B |
| napisy tokenów sterujących w tekście zamienione w token (HF) | 0 / 268 | 0 / 268 |
| llama.cpp tnie jak HF (453 próbki) | tak, z łatką pre-type (`llamacpp/`) | regex nieznany llama.cpp |
| kodowanie, MB/s (1 wątek, HF) | 6,4 | 5,8 |
| prompt urwany po słowie tnie się inaczej niż w pełnym tekście: PL / EN / kod / agent | 11 / 19 / 28 / 59% | 11 / 19 / 28 / 46% |

Ostatni wiersz to koszt superwordów (`code/boundary.py`): gdy prompt kończy się w środku superwordu, model
dostaje sekwencję rzadką w treningu. Llama 3 (bez superwordów) ma tu PL 0,7%, EN 0,8%, kod 20%, agent 34%.
Runtime z token healing (np. guidance) to omija; zwykły vLLM/llama.cpp nie.

## Warianty (te same dane, `code/out/*_manifest.json`)

| wariant | co zmienia | PL | EN | kod | agent | mat. |
|---|---|---:|---:|---:|---:|---:|
| base64 | bez superwordów, cyfry pojedynczo (`qwen35`, gotowy w llama.cpp) | 4,348 | 4,580 | 3,896 | 3,949 | 3,420 |
| super64 | superwordy tylko z liter (`exaone-moe`, gotowy) | 4,465 | 5,220 | 3,905 | 4,161 | 3,671 |
| super64xn | jw. + cyfry od prawej, NFD jak v8 (poprzedni kandydat) | 4,605 | 5,192 | 3,947 | 4,219 | 3,830 |
| lines0 | podział „lines”, bez superwordów | 4,402 | 4,535 | 3,654 | 3,821 | 3,443 |
| lines8 | + 8K superwordów w linii | 4,757 | 5,325 | 4,229 | 5,457 | 3,951 |
| lines16 | + 16K superwordów | 4,747 | 5,410 | 4,336 | 5,568 | 4,033 |
| lines24 | + 24K superwordów | 4,735 | 5,420 | 4,355 | 5,577 | 4,046 |
| **lines16p** | 16K, więcej polskiego w danych (**kandydat**) | 4,821 | 5,332 | 4,296 | 5,521 | 3,976 |
| lines2s8 | interpunkcja doklejana do słów w bazie | 4,742 | 5,342 | 4,275 | 5,528 | 3,974 |
| uni64 | Unigram (1 GB danych) | 3,469 | 3,717 | 3,112 | 3,192 | 2,885 |

Sam podział „lines” bez superwordów jest gorszy od v8 na kodzie (3,65): cały zysk daje etap 2 nad liniami.
Z 16K na 24K superwordów zysk już tylko ok. 0,5%.

## Rozmiar słownika

| | 64K (lines16p) | 128K (lines128p) |
|---|---:|---:|
| PL / EN / kod / agent | 4,82 / 5,33 / 4,30 / 5,52 | 5,41 / 5,92 / 4,63 / 5,93 |
| tokenów na ten sam tekst (mix 35/30/18/7/10) | 0 | −9,2% |
| koszt obliczeń na bajt: 4.2B / 11B* / 100B* | 0 | −4,9% / −7,0% / −8,6% |

Koszt na bajt to rachunek (`code/vocab_cost.py`), nie pomiar; *kształty 11B i 100B założone. Wg tego rachunku
128K jest tańsze na bajt tekstu także dla 4.2B. Słownik 128K w wersji superwordowej nie jest matrioszką
(pierwsze 64K ID to nie tok64k); matrioszkę daje tylko BPE bez superwordów (`code/slice.py`, krzywa w `results/`).

## Decyzje na 08.12

1. **Superwordy w obrębie linii**: zysk +3–44% zależnie od domeny za cenę częstszych rozjazdów na granicy promptu
   (agent 59% vs 46% w v8). Przyjmujemy, czy wolimy token healing w runtime, czy mniej superwordów?
2. **Regex własny** (łatka pre-type do llama.cpp w `llamacpp/`, sprawdzona na 453 próbkach) vs gotowy `exaone-moe`
   (super64: −7% PL, −9% kod, −25% agent wobec kandydata). v8 też wymaga nowego kodu w llama.cpp.
3. **64K czy 128K dla 4.2B**: wg rachunku 128K tańsze na bajt i +12% na PL; destylacja z logitów i speculative
   decoding wymagają identycznego słownika u nauczyciela i ucznia (#241).
4. **Unigram (#255)** przegrywa kompresję o 20%.

## Czego nie wiemy

- Czy to daje lepszy model: miniaturki ~60M, 5 tokenizerów × 3 ziarna, ~3–4 h na 4× RTX 5090
  (`code/mini/README.md`). Nie rozstrzygną rozmiaru słownika dla 4.2B.
- Superwordy z automatycznych stubów polskiej Wikipedii (`" Francji, w regionie Oksytania"`) i szablonów marnują
  część słownika; nie policzyliśmy ile.
- Kod testowy może pokrywać się z github-code-clean w danych tokenizera; skan 13-gramów jest poluzowany
  (`corpus/excluded.json`).

## Odtworzenie

```sh
python -m venv .venv && .venv/bin/pip install tokenizers==0.23.3 huggingface_hub pyarrow tiktoken regex numpy
python code/bench_fetch.py                      # pliki testowe + lista źródeł zakazanych w treningu
python code/corpus_build.py all                 # korpus ~4,5 GB z przypiętych rewizji + czyszczenie + skan
python code/train.py --name lines16p --regex lines --superwords 16384 --no-nfc --nfd-frac 0.2 \
  --mix pl=.40,en=.20,code=.25,math=.04,agent=.11   # ~9 min na M5 Pro, 8 GB RAM
python code/bench.py                            # results/bench.md, ~2 min
python code/boundary.py arek_v8 ours:lines16p   # koszt na granicy promptu
python code/llamacpp_parity.py code/out/lines16p.json slayer-lines   # llama.cpp z łatką z llamacpp/
```
