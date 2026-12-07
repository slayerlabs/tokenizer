# tok64k: tokenizer 64K dla polskiego, angielskiego, kodu i narzędzi (kandydat na przegląd 08.12)

Byte-level BPE, 65 536 ID: 57 088 tokenów bazowych (256 bajtów + 56 832 scalenia w obrębie słów), 8 192 superwordów (do 6 tokenów bazowych przez spacje,
wzór SuperBPE) i 256 tokenów strukturalnych na tych samych ID co Slayer v8 (65 280–65 535).
Plik: `tokenizer.json` (= `code/out/super64xc.json`), sha256 `d4edcc2ca789422f5a85705a1a0cde03ce40863323087b7dd081c2a007c4bdd3`.

> Liczby niżej mówią, jak oszczędnie tokenizer koduje tekst, nie jak dobry będzie model.
> To rozstrzygną dopiero miniaturki (`code/mini/`), których jeszcze nie odpaliliśmy.

## Wynik: bajty na token (↑ lepiej), 14 odłożonych plików

Pliki testowe (`bench/manifest.json`): FLORES+ devtest PL/EN, UD Polish-PDB, pliki odłożone Arka (FineWeb-2,
FinePDFs, Wolne Lektury, Dziennik Ustaw, FineWeb-Edu, FineMath, codeparrot), kod z 10 repo z lat 2024–25,
BFCL v4 w formacie Hermes/Qwen, prawdziwe `tools/list` z 9 serwerów MCP, odtworzony bench agentowy Arka.
Żaden z nich nie był w korpusie tokenizera (`corpus/excluded.json`, skan 13-gramów).

| tokenizer | słownik | PL | EN | kod | agent | matematyka |
|---|---:|---:|---:|---:|---:|---:|
| **tok64k (kandydat)** | 65 536 | **4,587** | **5,228** | 3,972 | **4,235** | **3,848** |
| Slayer v8 (Arek) | 65 536 | 4,515 | 5,168 | 3,926 | 4,140 | 3,844 |
| najlepszy polski 64K z warsztatu (Arek v2) | 64 000 | 4,793 | 3,257 | 2,620 | 2,823 | 2,675 |
| Bielik v3 APT4 | 32 000 | 4,092 | 2,899 | 1,764 | 2,051 | 2,234 |
| Teuken 7B | 250 680 | 4,137 | 4,451 | 3,373 | 3,674 | 3,193 |
| Salamandra 7B | 256 000 | 3,875 | 4,384 | 3,196 | 3,561 | 3,072 |
| EuroLLM 9B | 128 000 | 3,664 | 4,480 | 2,888 | 3,237 | 3,083 |
| Mistral Tekken = PLLuM 12B | 131 072 | 3,124 | 4,723 | 3,917 | 3,901 | 3,433 |
| Gemma 3 | 262 145 | 3,317 | 4,805 | 3,477 | 3,719 | 3,369 |
| Llama 3 | 128 256 | 2,798 | 4,841 | **4,213** | 4,079 | 3,610 |
| Qwen3 | 151 669 | 2,891 | 4,755 | 4,161 | 4,037 | 3,438 |

Względem v8: PL +1,6%, EN +1,2%, kod +1,2%, agent +2,3%, matematyka +0,1%. Pełne tabele (per plik, 20
tokenizerów): `results/bench.md`. Kod dalej za Llamą 3 i Qwen3 (−6%), przy słowniku 2× mniejszym.

## Higiena

| | tok64k | Slayer v8 |
|---|---:|---:|
| tokeny, których nie da się wyprodukować z tekstu | **0** | 74 (`" don't"`, `" I'm"`…) |
| `decode(encode(x)) == x`, 26 tys. dokumentów + 46 tys. napisów | 0 błędów (NFD wraca jako NFC) | 0 |
| polski w NFD, ile razy więcej tokenów (HF) | **1,00** | 1,09 |
| polski w NFD w llama.cpp | 2,1 | 1,09 |
| najdłuższy token | 32 B | 41 B |
| napisy tokenów sterujących w tekście zamienione w token (HF, rozdzielanie włączone) | 0 / 268 | 0 / 268 |
| llama.cpp tnie jak HF (453 próbki: wszystkie pliki testowe + 200 losowych napisów) | tak, z łatką 10 linii | regex nieznany llama.cpp |

## Co zmieniliśmy względem v8 i dlaczego

1. **Jeden regex na obu etapach.** v8 uczył bazy regexem o200k, a superwordy i użycie innym, stąd 74 martwe
   tokeny. Tu etap 1 to ten sam regex z literami ograniczonymi do jednego słowa.
2. **NFC w pliku zamiast 20% polskiego w NFD w danych.** v8 wydaje ok. 1 241 tokenów na formy NFD. Haczyk: llama.cpp
   ignoruje normalizer z `tokenizer.json`, więc tam tekst NFD kosztuje 2,1× (decyzja niżej).
3. **Cyfry w grupach po 3 od prawej** (`1·234·567`). Cięcie od prawej daje lepszą arytmetykę niż od lewej (Singh i Strouse
   2024, arXiv 2402.14903); v8 tnie od lewej (`123·456·7`). Wobec cyfr pojedynczo daje też +10% na Dzienniku Ustaw (super64x vs super64).
4. **Regex przyjazny kodowi**: znak przed literami dokleja się do słowa (`_weather`, `.append`), jak w exaone-moe.
5. **Tokeny sterujące tylko `<|...|>`.** Konwerter llama.cpp oznacza inne dodane tokeny (`<tool_call>`, `<think>`)
   jako zwykłe i wtedy llama.cpp zamienia ich napis w token nawet w niezaufanym tekście (sprawdzone na Qwen3:
   12/34 trafień w naszym teście). Tagi Hermes zostają zwykłym tekstem.
6. **Korpus agentowy w formacie docelowym**: 69% domeny agent to Hermes/Qwen (glaive, glaive-pl, xLAM, APIGen,
   Nemotron, Toucan bez CJK), schematy narzędzi w 3 formatach (wcięte, jednolinijkowe, zminifikowane), ślady
   rozumowania OpenThoughts i polskie CoT. Linie powtórzone ≥30 razy usunięte (szablony promptów: 111 MB).

## Warianty (każdy na tych samych danych, `code/out/*_manifest.json`)

| wariant | co zmienia | PL | EN | kod | agent | mat. | llama.cpp |
|---|---|---:|---:|---:|---:|---:|---|
| base64 | bez superwordów, cyfry pojedynczo (`qwen35`) | 4,348 | 4,580 | 3,896 | 3,949 | 3,420 | gotowe |
| super64 | + superwordy (`exaone-moe`) | 4,465 | 5,220 | 3,905 | 4,161 | 3,671 | gotowe |
| super64c | jw., więcej kodu w danych | 4,461 | 5,144 | 3,942 | 4,165 | 3,667 | gotowe |
| super64r | superwordy + cyfry od prawej (`raon`) | 4,620 | 5,288 | 3,662 | 4,107 | 3,853 | gotowe |
| aya64 | o200k + cyfry od prawej (`tiny_aya`) | 4,459 | 4,659 | 3,927 | 4,018 | 3,592 | **13 rozbieżności** |
| super64x | superwordy + cyfry od prawej, regex własny | 4,578 | 5,313 | 3,944 | 4,239 | 3,861 | łatka |
| **super64xc** | jw., więcej kodu w danych (**kandydat**) | 4,587 | 5,228 | 3,972 | 4,235 | 3,848 | łatka |
| uni64 | Unigram (1 GB danych) | 3,469 | 3,717 | 3,112 | 3,192 | 2,885 | brak ścieżki |

Mix kandydata (bajty próbki 2,5 GB): PL 34%, EN 22%, kod 27%, matematyka 5%, agent 12%.

## Rozmiar słownika: rodzina zamiast jednego rozmiaru

BPE uczy scaleń po kolei, więc pierwsze 64K ID tokenizera 256K to **dokładnie** tokenizer 64K z tych samych
danych (sprawdzone na korpusie: identyczne scalenia i ID). `code/slice.py` tnie plik do dowolnego rozmiaru.
Krzywa na wariancie bez superwordów (`nest256`):

| słownik | PL | EN | kod | agent | tokenów mniej | koszt/bajt 4.2B | 11B* | 100B* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 64K | 4,348 | 4,580 | 3,896 | 3,949 | 0 | 0 | 0 | 0 |
| 96K | 4,587 | 4,710 | 4,016 | 4,016 | −3,4% | −1,1% | −2,3% | −3,1% |
| 128K | 4,742 | 4,781 | 4,091 | 4,061 | −5,4% | −0,9% | −3,1% | −4,8% |
| 192K | 4,929 | 4,867 | 4,182 | 4,112 | −7,7% | +1,1% | −3,2% | −6,5% |
| 256K | 5,046 | 4,910 | 4,235 | 4,138 | −9,0% | +4,1% | −2,3% | −7,1% |

Koszt/bajt to rachunek (`code/vocab_cost.py`: 2·N + 2·d·V FLOP na token, podzielone przez bajty na token), nie
pomiar; *kształty 11B (d=4096) i 100B (d=10240) założone. Dla 4.2B 64K i 128K kosztują tyle samo na bajt; dla
11B i 100B większy słownik się opłaca (Tao i in. 2024: optimum rośnie z modelem, Llama2-70B ≥216K).

## Decyzje na 08.12

1. **Regex własny + łatka do llama.cpp** (`llamacpp/slayer-tok-pretype.patch`, 10 linii, sprawdzona) **czy
   gotowy `exaone-moe`** (super64c: −1,2% PL i −4,6% matematyka wobec kandydata, bez łatki)? v8 i tak wymaga nowego
   kodu w llama.cpp.
2. **NFD w llama.cpp**: zostawić 2,1× i normalizować NFC w potoku, czy dołożyć formy NFD do słownika (v8: ~1,9%
   słownika)?
3. **Rozmiar dla 4.2B**: 64K (decyzja ze spotkania o architekturze) czy 96–128K z tej samej rodziny; destylacja
   z logitów i speculative decoding wymagają identycznego rozmiaru u nauczyciela i ucznia (#241).
4. **Unigram (#255)** przegrywa kompresję o 20%; na miniaturkach tylko jako punkt kontrolny.

## Czego nie wiemy

- Czy cokolwiek z tego daje lepszy model: miniaturki ~60M, 5 tokenizerów × 3 ziarna, ~3–4 h na 4× RTX 5090
  (`code/mini/README.md`). Nie rozstrzygną rozmiaru słownika dla 4.2B.
- Kod testowy z 10 repo może pokrywać się z github-code-clean w danych tokenizera (repo z 2024–25, korpus starszy).
- Skan 13-gramów jest poluzowany (szablony ignorowane, `corpus/excluded.json`): bliskie kopie dokumentu testowego
  występujące >10 razy w korpusie mogły zostać.

## Odtworzenie

```sh
python -m venv .venv && .venv/bin/pip install tokenizers==0.23.3 huggingface_hub pyarrow tiktoken regex numpy
python code/bench_fetch.py                      # pliki testowe + manifest (z listą źródeł zakazanych w treningu)
python code/corpus_build.py all                 # korpus ~4,5 GB z przypiętych rewizji + czyszczenie + skan
python code/train.py --name super64xc --regex custom-exaone-r2l --superwords 8192 \
  --mix pl=.34,en=.22,code=.27,math=.05,agent=.12  # ~5 min na M5 Pro, 8 GB RAM
python code/bench.py                            # results/bench.md, ~2 min
python code/llamacpp_parity.py code/out/super64xc.json slayer-tok   # wymaga llama.cpp z łatką
```
